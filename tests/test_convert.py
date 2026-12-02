"""Converter tests: units, gripper mapping, resampling, padding/masks, traceability, end-to-end."""

from __future__ import annotations

import math

import numpy as np
import pandas as pd
import pytest

from rdp.convert import (
    PAD_DIM,
    TARGET_HZ,
    convert_dataset,
    convert_episode,
    pad,
    read_unified,
    read_unified_metadata,
    resample,
    target_grid,
    to_source_units,
    to_standard_units,
)
from rdp.registry import load_registry
from synthetic import clean_raw_episode, write_lerobot_v3

REG = load_registry()
ALOHA, SO100 = REG["aloha"], REG["so100"]


# ---------------------------------------------------------------- units

def test_degrees_become_radians_with_sign_and_offset():
    raw = np.zeros((1, 6))
    raw[0] = [90.0, -90.0, 0.0, 57.29577951, 90.0, 0.0]  # degrees
    std = to_standard_units(SO100, raw)[0]
    assert std[0] == pytest.approx(math.pi / 2)            # pan: offset 0
    assert std[1] == pytest.approx(-math.pi / 2 - math.pi / 2)  # lift: -90 deg + (-90 deg offset)
    assert std[2] == pytest.approx(math.pi / 2)            # elbow: 0 deg + 90 deg offset
    assert std[3] == pytest.approx(1.0)                    # 57.2958 deg = 1 rad
    assert std[4] == pytest.approx(0.0)                    # roll: 90 deg - 90 deg offset


def test_radians_pass_through_unchanged():
    raw = np.random.default_rng(0).uniform(-1, 1, size=(5, 14))
    std = to_standard_units(ALOHA, raw)
    revolute = [j.index for j in ALOHA.joints if j.type == "revolute"]
    np.testing.assert_allclose(std[:, revolute], raw[:, revolute])


def test_negative_sign_is_applied():
    flipped = SO100.model_copy(update={"joints": [
        j.model_copy(update={"sign": -1}) if j.index == 0 else j for j in SO100.joints]})
    std = to_standard_units(flipped, np.array([[30.0, 0, 0, 0, 0, 0]]))
    assert std[0, 0] == pytest.approx(-math.radians(30))


def test_gripper_mapping():
    # SO-100: 0 deg = closed -> 0.0; 100.27 deg (= MJCF limit 1.75 rad) -> 1.0; 34.9 deg -> ~0.35
    raw = np.zeros((3, 6))
    raw[:, 5] = [0.0, 100.27, 34.9]
    np.testing.assert_allclose(to_standard_units(SO100, raw)[:, 5], [0.0, 1.0, 0.348], atol=1e-3)
    # ALOHA is already normalised: identity, and values below 0 are kept (not clipped).
    raw = np.zeros((2, 14))
    raw[:, 6] = [-0.02, 0.95]
    np.testing.assert_allclose(to_standard_units(ALOHA, raw)[:, 6], [-0.02, 0.95])


@pytest.mark.parametrize("emb", [ALOHA, SO100], ids=["aloha", "so100"])
def test_unit_conversion_round_trip(emb):
    raw = np.random.default_rng(1).uniform(-50, 50, size=(20, len(emb.joints)))
    np.testing.assert_allclose(to_source_units(emb, to_standard_units(emb, raw)), raw, atol=1e-9)


def test_wrong_dimension_is_rejected():
    with pytest.raises(ValueError, match="expected"):
        to_standard_units(SO100, np.zeros((3, 14)))


# ---------------------------------------------------------------- resampling

def test_sine_wave_resampled_50_to_30_hz():
    """A 1 Hz sine sampled at 50 Hz, resampled to 30 Hz, should match the true sine closely."""
    t_src = np.arange(0, 10 + 1e-9, 1 / 50)
    x = np.sin(2 * np.pi * 1.0 * t_src)[:, None]
    rs = resample(t_src, {"x": x}, period_s=1 / 50)
    truth = np.sin(2 * np.pi * 1.0 * rs.t)
    # Linear interpolation error bound: (dt^2 / 8) * max|x''| = (0.02^2/8) * (2*pi)^2 ~= 2.0e-3
    assert np.max(np.abs(rs.values["x"][:, 0] - truth)) < 2.0e-3
    np.testing.assert_allclose(np.diff(rs.t), 1 / 30, atol=1e-12)
    assert len(rs.t) == 301 and rs.t[-1] == pytest.approx(10.0)


def test_same_rate_resampling_keeps_original_samples():
    t_src = (np.arange(100) / 30).astype(np.float32).astype(np.float64)  # float32 like LeRobot
    x = np.random.default_rng(2).normal(size=(100, 3))
    rs = resample(t_src, {"x": x}, period_s=1 / 30)
    assert len(rs.t) == 100
    np.testing.assert_allclose(rs.values["x"], x, atol=1e-4)
    np.testing.assert_array_equal(rs.nearest_src, np.arange(100))
    assert not rs.across_gap.any()


def test_resampling_never_extrapolates():
    t_src = np.array([0.0, 0.02, 0.04, 0.05])  # ends between 30 Hz grid points
    rs = resample(t_src, {"x": np.arange(4.0)[:, None]}, period_s=0.02)
    assert rs.t[-1] <= 0.05 + 1e-12
    np.testing.assert_allclose(rs.t, [0.0, 1 / 30])


def test_target_grid_keeps_last_frame_despite_float_error():
    assert len(target_grid(21.979999)) == len(target_grid(21.98)) == 660


def test_resample_rejects_unsorted_time():
    with pytest.raises(ValueError, match="strictly increasing"):
        resample(np.array([0.0, 0.1, 0.05]), {"x": np.zeros((3, 1))}, period_s=0.02)


def test_frames_interpolated_across_a_gap_are_marked():
    t_src = np.concatenate([np.arange(10) / 50, 0.5 + np.arange(10) / 50])  # 0.32 s hole after frame 9
    rs = resample(t_src, {"x": np.zeros((20, 1))}, period_s=1 / 50)
    inside = (rs.t > 0.18 + 1e-9) & (rs.t < 0.5 - 1e-9)
    assert rs.across_gap[inside].all() and inside.sum() > 0
    assert not rs.across_gap[~inside].any()


# ---------------------------------------------------------------- padding

def test_padding_and_masks():
    x = np.arange(12, dtype=np.float32).reshape(2, 6)
    padded, mask = pad(x)
    assert padded.shape == (2, PAD_DIM)
    np.testing.assert_array_equal(padded[:, :6], x)
    assert not padded[:, 6:].any()
    assert mask.tolist() == [True] * 6 + [False] * 8
    padded14, mask14 = pad(np.ones((1, 14), dtype=np.float32))
    assert mask14.all() and padded14.shape == (1, 14)
    with pytest.raises(ValueError):
        pad(np.ones((1, 15)))


# ---------------------------------------------------------------- one episode

def test_convert_episode_aloha_50hz_to_30hz():
    ep = clean_raw_episode(ALOHA, n_frames=101)  # 2.0 s at 50 Hz
    rows, log = convert_episode(ALOHA, ep, {0: "task"})
    assert log.status == "converted" and len(rows) == 61  # 0..2.0 s at 30 Hz
    np.testing.assert_allclose(np.diff(rows["t"]), 1 / TARGET_HZ, atol=1e-9)
    assert rows["frame_index"].tolist() == list(range(61))
    assert rows["source_frame_index"].iloc[-1] == 100 and rows["source_frame_index"].is_monotonic_increasing
    assert rows["episode_id"].iloc[0] == "aloha:000000" and rows["task"].iloc[0] == "task"
    assert all(m.all() for m in rows["state_mask"])  # 14 of 14 real


def test_convert_episode_so100_is_padded_and_masked():
    ep = clean_raw_episode(SO100, n_frames=60)
    rows, _ = convert_episode(SO100, ep, {})
    state = np.stack(rows["state"].to_numpy())
    assert state.shape == (60, 14) and not state[:, 6:].any()
    assert rows["state_mask"].iloc[0].tolist() == [True] * 6 + [False] * 8
    assert (rows["state_dim"] == 6).all() and (rows["action_dim"] == 6).all()
    # values are now radians in the model convention, so within the registry limits
    for j in SO100.joints:
        assert state[:, j.index].min() >= j.limits[0] and state[:, j.index].max() <= j.limits[1]


def test_duplicate_timestamps_are_dropped_and_logged():
    ep = clean_raw_episode(SO100, n_frames=30)
    ep.loc[10, "timestamp"] = ep.loc[9, "timestamp"]
    rows, log = convert_episode(SO100, ep, {})
    assert log.duplicate_timestamps_dropped == 1 and log.status == "converted"


def test_backwards_time_episode_is_skipped():
    ep = clean_raw_episode(SO100, n_frames=30)
    ep.loc[10, "timestamp"] = ep.loc[5, "timestamp"]
    rows, log = convert_episode(SO100, ep, {})
    assert rows is None and log.status == "skipped" and "backwards" in log.reason


# ---------------------------------------------------------------- end to end (offline fixture)

def test_end_to_end_tiny_dataset(tmp_path):
    raw = write_lerobot_v3(SO100, tmp_path / "raw", [
        clean_raw_episode(SO100, 45, episode_index=0, seed=0),
        clean_raw_episode(SO100, 30, episode_index=1, seed=1),
        clean_raw_episode(SO100, 30, episode_index=2, seed=2),
    ], task="pick the cube")
    out, logs = convert_dataset(SO100, raw, out_dir=tmp_path / "unified", max_episodes=2)
    df = read_unified(out)
    assert [lg.status for lg in logs] == ["converted", "converted"]  # max_episodes respected
    assert df.groupby("episode_id").size().to_dict() == {"so100:000000": 45, "so100:000001": 30}
    assert set(df["task"]) == {"pick the cube"}
    assert df["t"].dtype == np.float64
    meta = read_unified_metadata(out)
    assert meta["joint_names"][1] == "shoulder_lift" and meta["target_hz"] == TARGET_HZ
    assert (tmp_path / "unified" / "so100_conversion_log.json").exists()
    # raw -> converted traceability: converted state equals the raw value converted directly
    src = raw / "data" / "chunk-000" / "file-000.parquet"
    raw_df = pd.read_parquet(src)
    row = df.iloc[7]
    raw_row = raw_df[(raw_df.episode_index == row.source_episode_index) & (raw_df.frame_index == row.source_frame_index)]
    expected = to_standard_units(SO100, np.stack(raw_row["observation.state"].to_numpy()))[0]
    np.testing.assert_allclose(row["state"][:6], expected, atol=1e-5)
