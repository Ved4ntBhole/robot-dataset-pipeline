"""Convert raw LeRobot episodes into the unified cross-embodiment schema (see docs/SCHEMA.md).

Per episode:  raw frames
  -> units:      degrees -> radians, then the registry's sign/offset into the MuJoCo model convention;
                 gripper -> 0..1 opening
  -> time:       float32 timestamps -> float64 seconds from episode start
  -> resample:   linear interpolation onto a common 30 Hz grid
  -> pad:        state/action zero-padded to 14 values, with boolean masks marking the real ones
  -> unified Parquet, one file per embodiment, plus a per-episode conversion log.

Each function below does one of those steps and is tested on its own in tests/test_convert.py.
"""

from __future__ import annotations

import json
from dataclasses import asdict, dataclass, field
from pathlib import Path

import numpy as np
import pandas as pd
import pyarrow as pa
import pyarrow.parquet as pq

from rdp.lerobot_io import load_raw_frames, stack_vectors
from rdp.registry import REPO_ROOT, Embodiment, registry_hash

UNIFIED_DIR = REPO_ROOT / "data" / "unified"

# Common rate for every embodiment. 30 Hz is the slower of the two sources, so ALOHA (50 Hz) is
# downsampled and SO-100 keeps its own frames: nothing is upsampled, so no motion is invented
# between real samples. Joint motion in teleoperation is far slower than the 15 Hz Nyquist limit of
# a 30 Hz grid (checked in scripts/resampling_evidence.py), so downsampling loses little.
TARGET_HZ = 30.0

# Largest state/action dimension across embodiments (ALOHA = 14). Smaller robots are zero-padded.
PAD_DIM = 14

# A gap between consecutive source frames larger than this many nominal periods is a "gap".
# Output frames interpolated across such a gap are marked source_gap=True: their values are a
# straight line drawn through missing data. Same threshold as the validation check (phase 4).
GAP_FACTOR = 1.5


# ---------------------------------------------------------------- units

def to_standard_units(emb: Embodiment, raw: np.ndarray) -> np.ndarray:
    """Map raw (n, dim) values in source units to standard units.

    Revolute: radians in the MuJoCo model's convention: sign * radians(source) + offset.
    Gripper:  (source - closed) / (open - closed), so 0 = closed and 1 = open.
    Values are not clipped: anything outside the limits is left for the validation checks to report,
    rather than being silently hidden here.
    """
    raw = np.asarray(raw, dtype=np.float64)
    if raw.ndim != 2 or raw.shape[1] != len(emb.joints):
        raise ValueError(f"{emb.id}: expected (n, {len(emb.joints)}) values, got {raw.shape}")
    out = np.empty_like(raw)
    for j in emb.joints:
        col = raw[:, j.index]
        if j.type == "revolute":
            rad = np.radians(col) if j.source_unit == "deg" else col
            out[:, j.index] = j.sign * rad + j.offset_rad
        else:
            g = j.gripper
            out[:, j.index] = (col - g.closed_value) / (g.open_value - g.closed_value)
    return out


def to_source_units(emb: Embodiment, std: np.ndarray) -> np.ndarray:
    """Exact inverse of to_standard_units (used to build synthetic raw data in tests)."""
    std = np.asarray(std, dtype=np.float64)
    out = np.empty_like(std)
    for j in emb.joints:
        col = std[:, j.index]
        if j.type == "revolute":
            rad = (col - j.offset_rad) / j.sign
            out[:, j.index] = np.degrees(rad) if j.source_unit == "deg" else rad
        else:
            g = j.gripper
            out[:, j.index] = g.closed_value + col * (g.open_value - g.closed_value)
    return out


# ---------------------------------------------------------------- time

def episode_time(timestamps: np.ndarray) -> np.ndarray:
    """float32 recorded timestamps -> float64 seconds from the first frame of the episode."""
    t = np.asarray(timestamps, dtype=np.float64)
    return t - t[0]


def target_grid(duration_s: float, hz: float = TARGET_HZ) -> np.ndarray:
    """Times 0, 1/hz, 2/hz, ... up to and including duration_s (never past the last real sample).

    A tolerance of 1/1000 of a frame stops float32 rounding (3.3 s is stored as 3.2999999 s) from
    dropping the last frame. It can't add a frame past the data: np.interp holds the end value.
    """
    n = int(np.floor(duration_s * hz + 1e-3)) + 1
    return np.arange(n, dtype=np.float64) / hz


@dataclass
class Resampled:
    t: np.ndarray                  # (m,) seconds
    values: dict[str, np.ndarray]  # name -> (m, dim)
    nearest_src: np.ndarray        # (m,) position of the nearest source frame
    across_gap: np.ndarray         # (m,) True if interpolated across a source gap


def resample(t_src: np.ndarray, values: dict[str, np.ndarray], period_s: float,
             hz: float = TARGET_HZ) -> Resampled:
    """Linearly interpolate every column of each (n, dim) array from t_src onto a hz grid.

    Why linear: joint angles move continuously, so a straight line between two samples 20-33 ms
    apart is a very close approximation. It never overshoots (unlike cubic splines), so it can't
    create joint values outside the range actually recorded. Grippers are interpolated the same
    way, because both datasets record gripper *position* (a continuous servo reading), not an
    open/close command. Nearest-neighbour would be the right choice for a binary command.

    t_src must be strictly increasing; the caller removes duplicates first.
    """
    t_src = np.asarray(t_src, dtype=np.float64)
    if t_src.ndim != 1 or len(t_src) < 2:
        raise ValueError("need at least 2 source frames to resample")
    if np.any(np.diff(t_src) <= 0):
        raise ValueError("source timestamps must be strictly increasing")
    t_out = target_grid(t_src[-1] - t_src[0], hz) + t_src[0]

    out: dict[str, np.ndarray] = {}
    for name, arr in values.items():
        arr = np.asarray(arr, dtype=np.float64)
        out[name] = np.column_stack([np.interp(t_out, t_src, arr[:, k]) for k in range(arr.shape[1])])

    # Traceability: which source frames each output frame came from.
    hi = np.clip(np.searchsorted(t_src, t_out, side="left"), 1, len(t_src) - 1)
    lo = hi - 1
    nearest = np.where(t_out - t_src[lo] <= t_src[hi] - t_out, lo, hi)
    # Lands on a real sample (within 0.1 ms; float32 timestamps near 20 s are only precise to ~2 us).
    exact = np.abs(t_out - t_src[nearest]) < 1e-4
    across_gap = ~exact & ((t_src[hi] - t_src[lo]) > GAP_FACTOR * period_s)
    return Resampled(t=t_out - t_src[0], values=out, nearest_src=nearest, across_gap=across_gap)


# ---------------------------------------------------------------- padding

def pad(values: np.ndarray, pad_dim: int = PAD_DIM) -> tuple[np.ndarray, np.ndarray]:
    """Zero-pad (m, d) to (m, pad_dim); return (padded, mask) with mask True for the real d entries.

    Why pad + mask: a model or dataloader can then use one fixed tensor shape for every robot, while
    the mask says which entries are real, so padded zeros are never mistaken for a joint at 0 rad.
    """
    m, d = values.shape
    if d > pad_dim:
        raise ValueError(f"dimension {d} exceeds pad_dim {pad_dim}")
    padded = np.zeros((m, pad_dim), dtype=values.dtype)
    padded[:, :d] = values
    mask = np.zeros(pad_dim, dtype=bool)
    mask[:d] = True
    return padded, mask


# ---------------------------------------------------------------- one episode

@dataclass
class EpisodeLog:
    source_episode_index: int
    status: str                      # "converted" or "skipped"
    reason: str = ""
    n_source_frames: int = 0
    n_output_frames: int = 0
    duplicate_timestamps_dropped: int = 0
    frames_across_gap: int = 0
    notes: list[str] = field(default_factory=list)


def convert_episode(emb: Embodiment, ep: pd.DataFrame, task_names: dict[int, str],
                    hz: float = TARGET_HZ) -> tuple[pd.DataFrame | None, EpisodeLog]:
    """Convert one raw episode (rows sorted by frame_index) to unified rows."""
    ep_idx = int(ep["episode_index"].iloc[0])
    log = EpisodeLog(source_episode_index=ep_idx, status="converted", n_source_frames=len(ep))

    t = episode_time(ep["timestamp"].to_numpy())
    # Exact duplicate timestamps make interpolation undefined (two values at one instant). Keep the
    # first and record how many were dropped. The raw validation report flags them too.
    keep = np.concatenate([[True], np.diff(t) != 0])
    log.duplicate_timestamps_dropped = int((~keep).sum())
    ep, t = ep[keep], t[keep]
    if np.any(np.diff(t) < 0):
        # Time going backwards can't be repaired safely without knowing which value is wrong.
        log.status, log.reason = "skipped", "timestamps go backwards"
        return None, log
    if len(ep) < 2:
        log.status, log.reason = "skipped", "fewer than 2 usable frames"
        return None, log

    state = to_standard_units(emb, stack_vectors(ep[emb.source.state_key]))
    action = to_standard_units(emb, stack_vectors(ep[emb.source.action_key]))
    rs = resample(t, {"state": state, "action": action}, emb.period_s, hz)

    state_p, state_mask = pad(rs.values["state"].astype(np.float32))
    action_p, action_mask = pad(rs.values["action"].astype(np.float32))
    m = len(rs.t)
    src_frames = ep["frame_index"].to_numpy()[rs.nearest_src]
    task_idx = int(ep["task_index"].iloc[0]) if "task_index" in ep else -1

    rows = pd.DataFrame({
        "source_dataset": emb.source.repo_id,
        "embodiment_id": emb.id,
        "episode_id": f"{emb.id}:{ep_idx:06d}",
        "source_episode_index": np.full(m, ep_idx, dtype=np.int64),
        "frame_index": np.arange(m, dtype=np.int64),
        "t": rs.t,
        "source_frame_index": src_frames.astype(np.int64),
        "source_gap": rs.across_gap,
        "task": task_names.get(task_idx, ""),
        "state": list(state_p),
        "state_mask": [state_mask] * m,
        "state_dim": np.full(m, emb.state_dim, dtype=np.int16),
        "action": list(action_p),
        "action_mask": [action_mask] * m,
        "action_dim": np.full(m, emb.action_dim, dtype=np.int16),
    })
    log.n_output_frames = m
    log.frames_across_gap = int(rs.across_gap.sum())
    return rows, log


# ---------------------------------------------------------------- whole dataset

def unified_arrow_schema() -> pa.Schema:
    return pa.schema([
        ("source_dataset", pa.string()),
        ("embodiment_id", pa.string()),
        ("episode_id", pa.string()),
        ("source_episode_index", pa.int64()),
        ("frame_index", pa.int64()),
        ("t", pa.float64()),
        ("source_frame_index", pa.int64()),
        ("source_gap", pa.bool_()),
        ("task", pa.string()),
        ("state", pa.list_(pa.float32(), PAD_DIM)),
        ("state_mask", pa.list_(pa.bool_(), PAD_DIM)),
        ("state_dim", pa.int16()),
        ("action", pa.list_(pa.float32(), PAD_DIM)),
        ("action_mask", pa.list_(pa.bool_(), PAD_DIM)),
        ("action_dim", pa.int16()),
    ])


def _file_metadata(emb: Embodiment) -> dict[bytes, bytes]:
    """Embedded in the Parquet footer so a unified file explains itself without the registry."""
    meta = {
        "embodiment_id": emb.id,
        "source_repo_id": emb.source.repo_id,
        "source_revision": emb.source.revision,
        "registry_sha256": registry_hash(),
        "target_hz": TARGET_HZ,
        "pad_dim": PAD_DIM,
        "joint_names": emb.joint_names,
        "joint_units": ["rad (MuJoCo model convention)" if j.type == "revolute" else "normalized 0=closed 1=open"
                        for j in emb.joints],
    }
    return {b"rdp": json.dumps(meta).encode()}


def read_task_names(dataset_dir: Path) -> dict[int, str]:
    """meta/tasks.parquet (v3.0) has the task text as its index and a task_index column."""
    path = Path(dataset_dir) / "meta" / "tasks.parquet"
    if not path.exists():
        return {}
    tasks = pd.read_parquet(path)
    return {int(i): str(name) for name, i in zip(tasks.index, tasks["task_index"])}


def convert_dataset(emb: Embodiment, raw_dir: Path, out_dir: Path = UNIFIED_DIR,
                    max_episodes: int | None = None, hz: float = TARGET_HZ) -> tuple[Path, list[EpisodeLog]]:
    """Convert the first max_episodes episodes (all if None) and write <out_dir>/<id>.parquet + log."""
    frames = load_raw_frames(raw_dir)
    episodes = sorted(frames["episode_index"].unique())
    if max_episodes is not None:
        episodes = episodes[:max_episodes]
    tasks = read_task_names(raw_dir)

    parts, logs = [], []
    for ep_idx in episodes:
        rows, log = convert_episode(emb, frames[frames["episode_index"] == ep_idx], tasks, hz)
        logs.append(log)
        if rows is not None:
            parts.append(rows)

    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    schema = unified_arrow_schema().with_metadata(_file_metadata(emb))
    table = pa.Table.from_pandas(pd.concat(parts, ignore_index=True), schema=schema, preserve_index=False)
    out_path = out_dir / f"{emb.id}.parquet"
    pq.write_table(table, out_path)
    with open(out_dir / f"{emb.id}_conversion_log.json", "w", encoding="utf-8", newline="\n") as f:
        json.dump([asdict(lg) for lg in logs], f, indent=1)
    return out_path, logs


def read_unified(path: str | Path) -> pd.DataFrame:
    """Read a unified file back; state/action become (14,) float32 arrays per row."""
    return pq.read_table(path).to_pandas()


def read_unified_metadata(path: str | Path) -> dict:
    return json.loads(pq.read_schema(path).metadata[b"rdp"])
