"""MuJoCo replay / forward kinematics tests, and FK fault-injection tests.

Synthetic trajectories are built from the models' own keyframes (physically sensible poses), so
these tests need the Menagerie models but not the downloaded datasets.
"""

from __future__ import annotations

import numpy as np
import pytest

from rdp.fk_checks import fk_episode_checks
from rdp.kinematics import RobotModel, reference_fk
from rdp.registry import load_registry
from rdp.validate import EpisodeData, Signal

REG = load_registry()
pytestmark = pytest.mark.skipif(
    not all(e.model_path.exists() for e in REG.values()), reason="MuJoCo Menagerie not checked out (rdp fetch-models)")


@pytest.fixture(scope="module")
def so100() -> RobotModel:
    return RobotModel(REG["so100"])


@pytest.fixture(scope="module")
def aloha() -> RobotModel:
    return RobotModel(REG["aloha"])


def qpos_to_standard(rm: RobotModel, qpos: np.ndarray) -> np.ndarray:
    """Inverse of RobotModel.to_qpos for building test trajectories from model poses."""
    std = np.zeros((len(qpos), len(rm.emb.joints)))
    for i, adr in rm.revolute:
        std[:, i] = qpos[:, adr]
    for i, adr, closed, opened in rm.grippers:
        std[:, i] = (qpos[:, adr] - closed) / (opened - closed)
    return std


def episode(rm: RobotModel, std: np.ndarray, hz: float = 30.0) -> EpisodeData:
    n = len(std)
    units = ["rad" if j.type == "revolute" else "normalized" for j in rm.emb.joints]
    return EpisodeData("test:000000", np.arange(n), np.arange(n) / hz, hz,
                       {"state": Signal(std, units, std)})


def so100_rest_to_home(rm: RobotModel, n: int = 90) -> np.ndarray:
    rest, home = rm.model.key_qpos[1], rm.model.key_qpos[0]
    a = np.linspace(0, 1, n)[:, None]
    return qpos_to_standard(rm, (1 - a) * rest + a * home)


def warnings(findings) -> set[str]:
    return {f.check for f in findings if f.severity != "info"}


# ---------------------------------------------------------------- FK correctness

@pytest.mark.parametrize("emb_id, body, point", [
    ("so100", "Fixed_Jaw", (0.0, -0.10, 0.0)),
    ("aloha", "left/gripper_link", (0.0, 0.0, 0.0)),
    ("aloha", "right/left_finger_link", (0.01, 0.0, 0.0)),
])
def test_hand_written_fk_matches_mujoco(emb_id, body, point):
    rm = RobotModel(REG[emb_id])
    m = rm.model
    rng = np.random.default_rng(0)
    bid = m.body(body).id
    for _ in range(20):
        lo, hi = m.jnt_range[:, 0], m.jnt_range[:, 1]
        q = np.empty(m.nq)
        for j in range(m.njnt):                 # random pose inside every joint's range
            q[m.jnt_qposadr[j]] = rng.uniform(lo[j], hi[j])
        rm.set_pose(q)
        mj = rm.data.xpos[bid] + rm.data.xmat[bid].reshape(3, 3) @ np.array(point)
        np.testing.assert_allclose(reference_fk(m, q, bid, np.array(point)), mj, atol=1e-12)


def test_so100_zero_pose_known_position(so100):
    """All joints at 0 = arm stretched horizontally forward (-y). The fingertip point is then the sum
    of the link offsets along -y, at the height of the shoulder axis."""
    ee = so100.forward_kinematics(np.zeros((1, so100.model.nq)))["main"][0]
    np.testing.assert_allclose(ee, [0.0, -0.4832, 0.0964], atol=5e-4)
    # straight arm: the fingertip is the furthest point from the base it can reach at this height
    assert abs(ee[0]) < 1e-9


def test_aloha_neutral_pose_is_mirror_symmetric(aloha):
    ee = aloha.forward_kinematics(aloha.model.key_qpos[:1])
    left, right = ee["left"][0], ee["right"][0]
    np.testing.assert_allclose(left[[1, 2]], right[[1, 2]], atol=1e-9)   # same y and height
    assert left[0] == pytest.approx(-right[0], abs=1e-9) and left[0] < 0  # mirrored in x
    assert left[2] > REG["aloha"].mujoco.table_height_m                  # above the table


def test_to_qpos_maps_revolute_and_gripper(aloha, so100):
    std = np.zeros((1, 14))
    std[0, 1] = -0.5          # left shoulder
    std[0, 6] = 1.0           # left gripper fully open
    std[0, 13] = 0.0          # right gripper closed
    q = aloha.to_qpos(std)[0]
    m = aloha.model
    assert q[m.jnt_qposadr[m.joint("left/shoulder").id]] == -0.5
    assert q[m.jnt_qposadr[m.joint("left/left_finger").id]] == pytest.approx(0.037)
    assert q[m.jnt_qposadr[m.joint("left/right_finger").id]] == pytest.approx(0.037)
    assert q[m.jnt_qposadr[m.joint("right/left_finger").id]] == pytest.approx(0.002)
    q = so100.to_qpos(np.array([[0, 0, 0, 0, 0, 0.5]]))[0]
    assert q[so100.model.jnt_qposadr[so100.model.joint("Jaw").id]] == pytest.approx(0.875)


def test_closed_gripper_finger_contact_is_expected_not_self_collision(aloha):
    q = aloha.model.key_qpos[0].copy()
    std = qpos_to_standard(aloha, q[None])
    std[0, 6] = std[0, 13] = -0.05                                      # squeezed shut
    kinds = {c["kind"] for c in aloha.contacts(aloha.to_qpos(std)[0])}
    assert "self" not in kinds


# ---------------------------------------------------------------- FK checks: clean and faults

def test_clean_so100_trajectory_has_no_fk_warnings(so100):
    std = so100_rest_to_home(so100)
    findings, path = fk_episode_checks(so100, episode(so100, std), std)
    assert warnings(findings) == set()
    assert set(path.columns) >= {"episode_id", "frame_index", "t", "arm", "x", "y", "z"} and len(path) == len(std)


def test_clean_aloha_trajectory_has_no_fk_warnings(aloha):
    n = 90
    q = np.tile(aloha.model.key_qpos[0], (n, 1))
    q[:, 0] = 0.2 * np.sin(np.linspace(0, np.pi, n))                # gentle waist motion
    std = qpos_to_standard(aloha, q)
    assert warnings(fk_episode_checks(aloha, episode(aloha, std), std)[0]) == set()


def test_flipped_shoulder_sign_drives_arm_through_table(so100):
    """A registry sign error: every joint value stays individually valid, but FK puts the hand
    through the table. This is the case only FK can catch."""
    std = so100_rest_to_home(so100)
    off = REG["so100"].joints[1].offset_rad
    std[:, 1] = 2 * off - std[:, 1]                                  # model = -source + offset
    found = warnings(fk_episode_checks(so100, episode(so100, std), std)[0])
    assert found & {"fk_ee_below_table", "fk_penetration"}


def test_teleport_frame_is_an_ee_speed_spike(so100):
    std = so100_rest_to_home(so100)
    std[45] = std[0]                                                  # one frame jumps back to rest
    assert "fk_ee_speed_spike" in warnings(fk_episode_checks(so100, episode(so100, std), std)[0])


def test_arms_overlapping_is_detected(aloha):
    q = np.tile(aloha.model.key_qpos[0], (30, 1))
    m = aloha.model
    for name, v in (("left/waist", -0.5), ("right/waist", 0.5), ("left/shoulder", 0.3),
                    ("right/shoulder", 0.3), ("left/elbow", 0.3), ("right/elbow", 0.3)):
        q[10:20, m.jnt_qposadr[m.joint(name).id]] = v               # both arms swing into the middle
    std = qpos_to_standard(aloha, q)
    findings = fk_episode_checks(aloha, episode(aloha, std), std)[0]
    pen = [f for f in findings if f.check == "fk_penetration"]
    assert pen and "arm_vs_arm" in pen[0].message and (pen[0].frame_start, pen[0].frame_end) == (10, 19)


def test_ee_below_table_is_detected(so100):
    std = so100_rest_to_home(so100)
    std[40:50, 1] = 0.17                       # shoulder at its forward-down limit
    std[40:50, 2] = 0.0                        # elbow straight: hand reaches down past the table
    found = warnings(fk_episode_checks(so100, episode(so100, std), std)[0])
    assert "fk_ee_below_table" in found or "fk_penetration" in found


# ---------------------------------------------------------------- render and plot (offline, tiny data)

def test_render_gif_and_plot_from_tiny_converted_dataset(tmp_path, monkeypatch, so100):
    import pandas as pd
    from PIL import Image

    from rdp import replay
    from rdp.convert import convert_dataset
    from synthetic import write_lerobot_v3
    from rdp.convert import to_source_units

    # a 1-second SO-100 episode moving from rest towards home, written as a raw LeRobot dataset
    std = so100_rest_to_home(so100, n=30)
    raw_vals = to_source_units(REG["so100"], std).astype("float32")
    ep = pd.DataFrame({"observation.state": list(raw_vals), "action": list(raw_vals),
                       "timestamp": (np.arange(30) / 30).astype("float32"), "frame_index": np.arange(30),
                       "episode_index": 0, "task_index": 0})
    raw = write_lerobot_v3(REG["so100"], tmp_path / "raw", [ep])
    convert_dataset(REG["so100"], raw, out_dir=tmp_path / "unified")
    monkeypatch.setattr(replay, "UNIFIED_DIR", tmp_path / "unified")

    try:
        gif = replay.render_gif(REG["so100"], "so100:000000", tmp_path / "x.gif", fps=10, width=64, height=48)
    except Exception as e:  # no OpenGL context on this machine (e.g. a headless CI server)
        pytest.skip(f"offscreen rendering unavailable: {e}")
    im = Image.open(gif)
    assert im.size == (64, 48) and im.n_frames >= 2

    t, std_back = replay.load_episode(REG["so100"], "0")
    path = so100.forward_kinematics(so100.to_qpos(std_back))["main"]
    df = pd.DataFrame({"episode_id": "so100:000000", "frame_index": np.arange(len(t)), "t": t, "arm": "main",
                       "x": path[:, 0], "y": path[:, 1], "z": path[:, 2]})
    png = replay.plot_ee_paths({"so100": df}, tmp_path / "p.png", n_episodes=1, table_heights={"so100": 0.0})
    assert png.exists() and png.stat().st_size > 10_000
