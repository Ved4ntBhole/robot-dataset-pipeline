"""Synthetic, clean robot episodes and tiny LeRobot-v3-style datasets for offline tests.

Clean means: smooth joint motion well inside the registry limits, exact timestamps at the
embodiment's own rate, no gaps, no NaNs. Fault-injection tests (phase 4) start from these
and break one thing at a time.
"""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd

from rdp.convert import to_source_units
from rdp.registry import Embodiment


def clean_standard_episode(emb: Embodiment, n_frames: int, seed: int = 0) -> np.ndarray:
    """(n_frames, dim) smooth trajectory in standard units, staying in the middle half of each range."""
    rng = np.random.default_rng(seed)
    t = np.arange(n_frames) / emb.control_rate_hz
    out = np.empty((n_frames, len(emb.joints)))
    for j in emb.joints:
        lo, hi = j.limits
        mid, amp = (lo + hi) / 2, (hi - lo) / 4
        freq = rng.uniform(0.2, 0.5)  # Hz: slow, like teleoperated motion
        out[:, j.index] = mid + amp * np.sin(2 * np.pi * freq * t + rng.uniform(0, 2 * np.pi))
    return out


def clean_raw_episode(emb: Embodiment, n_frames: int, episode_index: int = 0, seed: int = 0) -> pd.DataFrame:
    """One raw episode as LeRobot would store it (source units, float32 vectors and timestamps)."""
    std = clean_standard_episode(emb, n_frames, seed)
    raw = to_source_units(emb, std).astype(np.float32)
    # Actions lead the state slightly, like a commanded target the arm is following.
    raw_action = to_source_units(emb, np.vstack([std[1:], std[-1:]])).astype(np.float32)
    return pd.DataFrame({
        emb.source.state_key: list(raw),
        emb.source.action_key: list(raw_action),
        "timestamp": (np.arange(n_frames) / emb.control_rate_hz).astype(np.float32),
        "frame_index": np.arange(n_frames, dtype=np.int64),
        "episode_index": np.full(n_frames, episode_index, dtype=np.int64),
        "task_index": np.zeros(n_frames, dtype=np.int64),
    })


def write_lerobot_v3(emb: Embodiment, root: Path, episodes: list[pd.DataFrame], task: str = "synthetic task") -> Path:
    """Write episodes as a minimal LeRobot v3.0 dataset: meta/info.json, meta/tasks.parquet, one data file."""
    root = Path(root)
    (root / "meta").mkdir(parents=True, exist_ok=True)
    (root / "data" / "chunk-000").mkdir(parents=True, exist_ok=True)
    names = [j.source_name for j in emb.joints]
    feat = {"dtype": "float32", "shape": [emb.state_dim], "names": names}
    info = {
        "codebase_version": emb.source.codebase_version,
        "fps": emb.control_rate_hz,
        "total_episodes": len(episodes),
        "features": {emb.source.state_key: feat, emb.source.action_key: dict(feat)},
    }
    (root / "meta" / "info.json").write_text(json.dumps(info), encoding="utf-8")
    pd.DataFrame({"task_index": [0]}, index=pd.Index([task])).to_parquet(root / "meta" / "tasks.parquet")
    df = pd.concat(episodes, ignore_index=True)
    df["index"] = np.arange(len(df), dtype=np.int64)
    df.to_parquet(root / "data" / "chunk-000" / "file-000.parquet")
    return root
