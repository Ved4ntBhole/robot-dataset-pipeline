"""Watch converted episodes in MuJoCo: interactive viewer, headless GIF, end-effector path plots.

- play_in_viewer: opens the MuJoCo viewer window and replays one episode in real time, so a person
  can judge a flagged episode by eye (docs/REVIEW_CHECKLIST.md).
- render_gif:     renders the same replay offscreen (mujoco.Renderer) to an animated GIF.
- plot_ee_paths:  matplotlib figure of end-effector paths from `rdp validate` (data/fk/).
"""

from __future__ import annotations

import time
from pathlib import Path

import mujoco
import numpy as np
import pandas as pd

from rdp.convert import UNIFIED_DIR, read_unified
from rdp.kinematics import RobotModel
from rdp.registry import REPO_ROOT, Embodiment

REPORTS_DIR = REPO_ROOT / "data" / "reports"

# Free-camera framing per robot (lookat point, distance, azimuth, elevation). Chosen by eye so the
# whole workspace is in view; the SO-100 model has no cameras of its own.
CAMERAS = {
    "aloha": dict(lookat=(0.0, 0.0, 0.12), distance=1.25, azimuth=90.0, elevation=-28.0),
    "so100": dict(lookat=(0.0, -0.18, 0.08), distance=0.75, azimuth=135.0, elevation=-25.0),
}


def load_episode(emb: Embodiment, episode_id: str) -> tuple[np.ndarray, np.ndarray]:
    """(t, standard state) of one converted episode. episode_id like 'so100:000031' or just '31'."""
    if ":" not in episode_id:
        episode_id = f"{emb.id}:{int(episode_id):06d}"
    df = read_unified(UNIFIED_DIR / f"{emb.id}.parquet")
    g = df[df["episode_id"] == episode_id]
    if g.empty:
        raise KeyError(f"episode {episode_id} not found in {emb.id} (run `rdp convert`)")
    std = np.stack(g["state"].to_numpy()).astype(np.float64)[:, : emb.state_dim]
    return g["t"].to_numpy(), std


def episode_findings(emb: Embodiment, episode_id: str) -> list[str]:
    """Warning/error findings for this episode from the latest `rdp validate` run (if any)."""
    lines = []
    for stage in ("raw", "converted", "fk"):
        path = REPORTS_DIR / stage / emb.id / "findings.csv"
        if path.exists():
            f = pd.read_csv(path)
            f = f[(f["episode_id"] == episode_id) & (f["severity"] != "info")]
            lines += [f"[{stage}] {r.check}: frames {r.frame_start}-{r.frame_end}: {r.message}" for r in f.itertuples()]
    return lines


def _apply_camera(cam: mujoco.MjvCamera, emb_id: str) -> None:
    c = CAMERAS[emb_id]
    cam.type = mujoco.mjtCamera.mjCAMERA_FREE
    cam.lookat[:] = c["lookat"]
    cam.distance, cam.azimuth, cam.elevation = c["distance"], c["azimuth"], c["elevation"]


def play_in_viewer(emb: Embodiment, episode_id: str, speed: float = 1.0, loop: bool = True) -> None:
    """Replay in the interactive MuJoCo viewer. Close the window (or Ctrl+C) to stop."""
    import mujoco.viewer  # imported here: needs a display, and only this command uses it

    t, std = load_episode(emb, episode_id)
    rm = RobotModel(emb)
    qpos = rm.to_qpos(std)
    with mujoco.viewer.launch_passive(rm.model, rm.data) as viewer:
        _apply_camera(viewer.cam, emb.id)
        while viewer.is_running():
            start = time.perf_counter()
            for k in range(len(t)):
                if not viewer.is_running():
                    return
                rm.data.qpos[:] = qpos[k]
                mujoco.mj_forward(rm.model, rm.data)   # kinematics + contacts, so the scene is consistent
                viewer.sync()
                # wait until this frame's recorded time (scaled by speed) has passed
                delay = t[k] / speed - (time.perf_counter() - start)
                if delay > 0:
                    time.sleep(delay)
            if not loop:
                return
            time.sleep(0.5)


def render_gif(emb: Embodiment, episode_id: str, out: Path, fps: int = 15, width: int = 480,
               height: int = 360, max_seconds: float | None = None) -> Path:
    """Render one episode offscreen to an animated GIF (every k-th frame to reach `fps`)."""
    from PIL import Image

    t, std = load_episode(emb, episode_id)
    rm = RobotModel(emb)
    qpos = rm.to_qpos(std)
    step = max(1, round(30 / fps))
    idx = np.arange(0, len(t), step)
    if max_seconds is not None:
        idx = idx[t[idx] <= max_seconds]
    cam = mujoco.MjvCamera()
    _apply_camera(cam, emb.id)
    frames = []
    with mujoco.Renderer(rm.model, height=height, width=width) as renderer:
        for k in idx:
            rm.data.qpos[:] = qpos[k]
            mujoco.mj_forward(rm.model, rm.data)
            renderer.update_scene(rm.data, camera=cam)
            frames.append(Image.fromarray(renderer.render()))
    out = Path(out)
    out.parent.mkdir(parents=True, exist_ok=True)
    frames[0].save(out, save_all=True, append_images=frames[1:], duration=int(1000 * step / 30), loop=0,
                   optimize=True)
    return out


# ---------------------------------------------------------------- plots

# Categorical slots 1-2 of the validated palette (dataviz skill): identity = which arm.
ARM_COLORS = {"left": "#257de0", "main": "#257de0", "right": "#f47230"}
TEXT, TEXT_2, GRID = "#1f1f1f", "#6b6b6b", "#e7e7e7"


def plot_ee_paths(paths: dict[str, pd.DataFrame], out: Path, n_episodes: int = 10,
                  table_heights: dict[str, float] | None = None) -> Path:
    """Top view (x-y) and side view (y-z) of end-effector paths, one row per embodiment.

    Faint lines: the first `n_episodes` episodes; the first episode is drawn darker as an example.
    """
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    fig, axes = plt.subplots(len(paths), 2, figsize=(11, 4.6 * len(paths)), squeeze=False)
    for row, (emb_id, df) in enumerate(paths.items()):
        eps = sorted(df["episode_id"].unique())[:n_episodes]
        ax_top, ax_side = axes[row]
        for arm in df["arm"].unique():
            color = ARM_COLORS.get(arm, "#257de0")
            for i, eid in enumerate(eps):
                p = df[(df.episode_id == eid) & (df.arm == arm)]
                strong = i == 0
                kw = dict(color=color, lw=2 if strong else 1, alpha=1.0 if strong else 0.25, zorder=3 if strong else 2)
                ax_top.plot(p.x, p.y, label=f"{arm} arm" if strong else None, **kw)
                ax_side.plot(p.y, p.z, **kw)
            # direct label at the end of the example path (identity is never colour alone)
            p = df[(df.episode_id == eps[0]) & (df.arm == arm)]
            ax_top.annotate(f"{arm} arm", (p.x.iloc[len(p) // 2], p.y.iloc[len(p) // 2]), xytext=(6, 6),
                            textcoords="offset points", color=TEXT, fontsize=9)
        th = (table_heights or {}).get(emb_id)
        if th is not None:
            ax_side.axhline(th, color=TEXT_2, lw=1, ls="--", zorder=1)
            ax_side.annotate("table", (ax_side.get_xlim()[0], th), xytext=(4, 4), textcoords="offset points",
                             color=TEXT_2, fontsize=9)
        ax_top.set_title(f"{emb_id}: top view (x, y)", color=TEXT, fontsize=11, loc="left")
        ax_side.set_title(f"{emb_id}: side view (y, height z)", color=TEXT, fontsize=11, loc="left")
        ax_top.set_xlabel("x (m)")
        ax_top.set_ylabel("y (m)")
        ax_side.set_xlabel("y (m)")
        ax_side.set_ylabel("z (m)")
        ax_top.set_aspect("equal", adjustable="datalim")
        ax_side.set_aspect("equal", adjustable="datalim")
        if df["arm"].nunique() > 1:
            ax_top.legend(frameon=False, loc="upper right", fontsize=9)
        for ax in (ax_top, ax_side):
            ax.grid(color=GRID, lw=0.8)
            ax.set_axisbelow(True)
            for s in ("top", "right"):
                ax.spines[s].set_visible(False)
            for s in ("left", "bottom"):
                ax.spines[s].set_color(GRID)
            ax.tick_params(colors=TEXT_2, labelsize=8)
            ax.xaxis.label.set_color(TEXT_2)
            ax.yaxis.label.set_color(TEXT_2)
    fig.suptitle(f"End-effector paths from forward kinematics (first {n_episodes} episodes; dark line = first episode)",
                 color=TEXT, fontsize=12, x=0.01, ha="left")
    fig.tight_layout()
    out = Path(out)
    out.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out, dpi=130, facecolor="white")
    plt.close(fig)
    return out
