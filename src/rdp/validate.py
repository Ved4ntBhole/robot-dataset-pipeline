"""Automated data-quality checks, run on raw episodes and on converted (unified) episodes.

Every check is a small function `check_x(ep, ctx) -> list[Finding]` that can be tested on its own
(tests/test_validate.py injects one fault at a time). An episode is *flagged* if it has at least one
finding of severity "warning" or "error".

Severity scale:
  error   - the data cannot be right as recorded (NaN, time going backwards, duplicate timestamps,
            a value impossible in its declared unit, broken padding). Must be fixed or dropped.
  warning - suspicious; review before training (gaps, missing frames, fps off, joint past its limit,
            speed/acceleration spike, frozen joint, very short episode, range ~57x off).
  info    - worth recording but not a problem (a limit exceeded only within tolerance, frames
            interpolated across a source gap).

Thresholds come from the registry (per-robot: speeds, accelerations, limit tolerances) or are
module constants below; docs/VALIDATION.md explains each one.
"""

from __future__ import annotations

import math
from collections import Counter
from dataclasses import asdict, dataclass, field
from typing import Callable

import numpy as np
import pandas as pd

from rdp.convert import GAP_FACTOR, PAD_DIM, TARGET_HZ, to_standard_units
from rdp.lerobot_io import stack_vectors
from rdp.registry import Embodiment

SEVERITY_RANK = {"info": 0, "warning": 1, "error": 2}
FLAG_SEVERITY = "warning"          # flagged = at least one finding at or above this

FPS_TOLERANCE = 0.05               # measured rate may differ from the registry by 5%
MIN_DURATION_S = 2.0               # shorter episodes are too short to learn a task from
FROZEN_EPS = 1e-6                  # max - min below this (standard units) = signal never changed
# Range ratio beyond which a unit mix-up is suspected. Degrees and radians differ by 57.3x; the
# geometric midpoint between "same unit" (1x) and "swapped" (57.3x) is sqrt(57.3) = 7.57x, which gives
# equal safety margin on both sides. Clean episodes vary between 0.17x and 3.2x the median.
UNIT_RATIO = math.sqrt(math.degrees(1.0))
MIN_EPISODES_FOR_RATIO = 5         # need a few episodes before a "dataset median" means anything
MAX_FINDINGS_PER_CHECK = 20        # per episode; a broken joint shouldn't produce 1000 rows


@dataclass
class Finding:
    check: str
    severity: str
    episode_id: str
    frame_start: int | None
    frame_end: int | None
    message: str
    signal: str = ""     # "state" / "action" / ""
    joint: str = ""


@dataclass
class Signal:
    """One recorded vector (state or action) of an episode, in source units and in standard units."""
    source: np.ndarray            # (n, d) as recorded
    source_units: list[str]       # declared unit per joint ("rad", "deg", "normalized")
    standard: np.ndarray          # (n, d) radians (model convention) / gripper 0..1


@dataclass
class EpisodeData:
    episode_id: str
    frame_index: np.ndarray       # (n,) int
    t: np.ndarray                 # (n,) float64 seconds
    expected_hz: float
    signals: dict[str, Signal]


@dataclass
class Context:
    emb: Embodiment
    # dataset median of each joint's per-episode range (standard units), per signal; None = skip ratio check
    reference_range: dict[str, np.ndarray] | None = None


# ---------------------------------------------------------------- helpers

def _runs(mask: np.ndarray) -> list[tuple[int, int]]:
    """Positions of consecutive True runs in a boolean array, as inclusive (start, end) pairs."""
    if not mask.any():
        return []
    padded = np.concatenate([[False], mask, [False]]).astype(np.int8)
    d = np.diff(padded)
    return list(zip(np.flatnonzero(d == 1), np.flatnonzero(d == -1) - 1))


def _run_findings(ep: EpisodeData, mask: np.ndarray, make: Callable[[int, int], Finding]) -> list[Finding]:
    """One finding per run of consecutive bad frames (capped), with frame_index values as the range."""
    out = [make(int(ep.frame_index[a]), int(ep.frame_index[b])) for a, b in _runs(mask)]
    if len(out) > MAX_FINDINGS_PER_CHECK:
        extra = len(out) - MAX_FINDINGS_PER_CHECK
        out = out[:MAX_FINDINGS_PER_CHECK]
        out[-1].message += f" (+{extra} more runs not listed)"
    return out


def _dt(ep: EpisodeData) -> np.ndarray:
    return np.diff(ep.t)


# ---------------------------------------------------------------- checks

def check_nan_inf(ep: EpisodeData, ctx: Context) -> list[Finding]:
    out = []
    for sname, sig in ep.signals.items():
        bad = ~np.isfinite(sig.source)
        for j in ctx.emb.joints:
            col = bad[:, j.index]
            out += _run_findings(ep, col, lambda a, b, j=j, s=sname: Finding(
                "nan_inf", "error", ep.episode_id, a, b, f"{s}.{j.name} is NaN/inf", s, j.name))
    if not np.isfinite(ep.t).all():
        out += _run_findings(ep, ~np.isfinite(ep.t), lambda a, b: Finding(
            "nan_inf", "error", ep.episode_id, a, b, "timestamp is NaN/inf"))
    return out


def check_missing_frames(ep: EpisodeData, ctx: Context) -> list[Finding]:
    """frame_index should go 0, 1, 2, ... with no holes."""
    out = []
    step = np.diff(ep.frame_index)
    for k in np.flatnonzero(step > 1):
        a, b = int(ep.frame_index[k]), int(ep.frame_index[k + 1])
        out.append(Finding("missing_frames", "warning", ep.episode_id, a + 1, b - 1,
                           f"{b - a - 1} frame(s) missing between frame {a} and {b}"))
    for k in np.flatnonzero(step <= 0):
        a, b = int(ep.frame_index[k]), int(ep.frame_index[k + 1])
        out.append(Finding("missing_frames", "warning", ep.episode_id, a, b,
                           f"frame_index not increasing ({a} then {b})"))
    if len(ep.frame_index) and ep.frame_index[0] != 0:
        out.append(Finding("missing_frames", "warning", ep.episode_id, 0, int(ep.frame_index[0]) - 1,
                           f"episode starts at frame {int(ep.frame_index[0])}, not 0"))
    return out[:MAX_FINDINGS_PER_CHECK]


def check_timestamps(ep: EpisodeData, ctx: Context) -> list[Finding]:
    """Gaps (> 1.5 periods), duplicates (dt == 0) and time going backwards (dt < 0)."""
    dt = _dt(ep)
    period = 1.0 / ep.expected_hz
    out = []
    pos_fi = ep.frame_index
    for k in np.flatnonzero(dt < 0)[:MAX_FINDINGS_PER_CHECK]:
        out.append(Finding("timestamp_backwards", "error", ep.episode_id, int(pos_fi[k]), int(pos_fi[k + 1]),
                           f"time goes backwards by {-dt[k] * 1000:.1f} ms"))
    for k in np.flatnonzero(dt == 0)[:MAX_FINDINGS_PER_CHECK]:
        out.append(Finding("timestamp_duplicate", "error", ep.episode_id, int(pos_fi[k]), int(pos_fi[k + 1]),
                           f"duplicate timestamp {ep.t[k]:.4f} s"))
    for k in np.flatnonzero(dt > GAP_FACTOR * period)[:MAX_FINDINGS_PER_CHECK]:
        out.append(Finding("timestamp_gap", "warning", ep.episode_id, int(pos_fi[k]), int(pos_fi[k + 1]),
                           f"gap of {dt[k] * 1000:.1f} ms ({dt[k] / period:.1f}x the {period * 1000:.1f} ms period)"))
    return out


def measured_hz(ep: EpisodeData) -> float:
    """1 / median of the positive frame-to-frame gaps; robust to a few gaps or duplicates."""
    dt = _dt(ep)
    dt = dt[dt > 0]
    return float(1.0 / np.median(dt)) if len(dt) else float("nan")


def check_fps(ep: EpisodeData, ctx: Context) -> list[Finding]:
    hz = measured_hz(ep)
    if math.isfinite(hz) and abs(hz / ep.expected_hz - 1) > FPS_TOLERANCE:
        return [Finding("fps_mismatch", "warning", ep.episode_id, None, None,
                        f"measured {hz:.2f} Hz but registry says {ep.expected_hz:g} Hz")]
    return []


def check_limits(ep: EpisodeData, ctx: Context) -> list[Finding]:
    """Standard-unit values vs registry limits. Past the limit by more than the tolerance -> warning;
    past it but within tolerance -> info (kept visible so the tolerance itself can be reviewed)."""
    v = ctx.emb.validation
    out = []
    for sname, sig in ep.signals.items():
        for j in ctx.emb.joints:
            x = sig.standard[:, j.index]
            lo, hi = j.limits
            tol = v.limit_tolerance_rad if j.type == "revolute" else v.limit_tolerance_gripper
            unit = "rad" if j.type == "revolute" else ""
            with np.errstate(invalid="ignore"):
                over = np.maximum(lo - x, x - hi)         # > 0 means outside the limits
            # NaN/inf are reported by check_nan_inf only; don't report them twice as limit violations
            over[~np.isfinite(x)] = np.nan
            hard = over > tol
            soft = (over > 0) & ~hard
            out += _run_findings(ep, hard, lambda a, b, j=j, s=sname, m=hard: Finding(
                "out_of_limits", "warning", ep.episode_id, a, b,
                f"{s}.{j.name} outside [{lo:.3f}, {hi:.3f}]{unit} by up to "
                f"{np.nanmax(over[m]):.3f}{unit} (tolerance {tol}{unit})", s, j.name))
            out += _run_findings(ep, soft, lambda a, b, j=j, s=sname, m=soft: Finding(
                "out_of_limits_within_tolerance", "info", ep.episode_id, a, b,
                f"{s}.{j.name} outside [{lo:.3f}, {hi:.3f}] by at most {np.nanmax(over[m]):.4f} (within tolerance)",
                s, j.name))
    return out


def check_units(ep: EpisodeData, ctx: Context) -> list[Finding]:
    """Unit-mismatch heuristics.

    1. A joint declared in radians whose |value| exceeds 2*pi is impossible for these arms: no joint
       turns more than a full circle. Almost certainly degrees -> error.
    2. A joint whose range of motion in this episode is ~57x larger or smaller than its usual range
       across the dataset (ratio beyond UNIT_RATIO): degrees and radians differ by 57.3x -> warning.
       Skipped when there's no dataset reference (fewer than MIN_EPISODES_FOR_RATIO episodes).
    """
    out = []
    for sname, sig in ep.signals.items():
        for j in ctx.emb.joints:
            if j.type != "revolute":
                continue
            if sig.source_units[j.index] == "rad":
                with np.errstate(invalid="ignore"):
                    bad = np.abs(sig.source[:, j.index]) > 2 * np.pi
                if bad.any():
                    peak = float(np.nanmax(np.abs(sig.source[:, j.index])))
                    out.append(Finding("unit_mismatch", "error", ep.episode_id,
                                       int(ep.frame_index[bad.argmax()]), int(ep.frame_index[len(bad) - 1 - bad[::-1].argmax()]),
                                       f"{sname}.{j.name} declared radians but reaches |{peak:.1f}| > 2*pi: "
                                       f"looks like degrees ({peak:.1f} deg = {math.radians(peak):.2f} rad)", sname, j.name))
                    continue
            ref = (ctx.reference_range or {}).get(sname)
            if ref is None or not ref[j.index] > 0:
                continue
            x = sig.standard[:, j.index]
            rng = float(np.nanmax(x) - np.nanmin(x)) if np.isfinite(x).any() else 0.0
            ratio = rng / ref[j.index]
            if ratio > UNIT_RATIO or (rng > FROZEN_EPS and ratio < 1 / UNIT_RATIO):
                out.append(Finding("unit_mismatch", "warning", ep.episode_id, None, None,
                                   f"{sname}.{j.name} range {rng:.3f} rad is {ratio:.3g}x the dataset median "
                                   f"({ref[j.index]:.3f} rad); 1 rad = 57.3 deg, so a unit mix-up is suspected",
                                   sname, j.name))
    return out


def _speed(ep: EpisodeData, x: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Finite-difference speed |dx/dt| between consecutive frames; frames with dt <= 0 are skipped
    (they are already reported by check_timestamps, and would divide by zero)."""
    dt = _dt(ep)
    ok = dt > 0
    v = np.full((len(dt),) + x.shape[1:], np.nan)
    v[ok] = np.diff(x, axis=0)[ok] / dt[ok][:, None]
    return v, ok


def check_spikes(ep: EpisodeData, ctx: Context) -> list[Finding]:
    """Speed and acceleration spikes on the measured state, using the registry thresholds."""
    sig = ep.signals.get("state")
    if sig is None or len(ep.t) < 3:
        return []
    th = ctx.emb.validation
    v, ok = _speed(ep, sig.standard)
    dt = _dt(ep)
    # acceleration between consecutive speed samples, over the mean of the two frame gaps
    dtm = (dt[1:] + dt[:-1]) / 2
    a = np.full((len(dt) - 1, v.shape[1]), np.nan)
    good = ok[1:] & ok[:-1]
    a[good] = np.diff(v, axis=0)[good] / dtm[good][:, None]
    out = []
    for j in ctx.emb.joints:
        limit = th.max_joint_speed_rad_s if j.type == "revolute" else th.max_gripper_speed_per_s
        unit = "rad/s" if j.type == "revolute" else "/s"
        with np.errstate(invalid="ignore"):
            fast = np.abs(v[:, j.index]) > limit
        # speed sample k sits between frames k and k+1
        out += _run_findings(ep, np.append(fast, False), lambda s, e, j=j, m=fast, lim=limit, u=unit: Finding(
            "velocity_spike", "warning", ep.episode_id, s, e + 1,
            f"state.{j.name} speed up to {np.nanmax(np.abs(v[m, j.index])):.2f} {u} (limit {lim:g} {u})",
            "state", j.name))
        if j.type == "revolute":
            with np.errstate(invalid="ignore"):
                jerk = np.abs(a[:, j.index]) > th.max_joint_accel_rad_s2
            out += _run_findings(ep, np.concatenate([[False], jerk, [False]]), lambda s, e, j=j, m=jerk: Finding(
                "accel_spike", "warning", ep.episode_id, s - 1, e + 1,
                f"state.{j.name} acceleration up to {np.nanmax(np.abs(a[m, j.index])):.0f} rad/s^2 "
                f"(limit {th.max_joint_accel_rad_s2:g})", "state", j.name))
    return out


def check_frozen(ep: EpisodeData, ctx: Context) -> list[Finding]:
    """A revolute joint whose measured value never changes during the whole episode.

    Real encoders always show some movement or noise over seconds of manipulation; a perfectly
    constant value usually means a dead sensor or a stale data stream. Grippers are excluded:
    a gripper may legitimately stay shut for a whole episode.
    """
    sig = ep.signals.get("state")
    if sig is None or len(ep.t) < 2:
        return []
    out = []
    for j in ctx.emb.joints:
        x = sig.standard[:, j.index]
        if j.type == "revolute" and np.isfinite(x).all() and (x.max() - x.min()) < FROZEN_EPS:
            out.append(Finding("frozen_joint", "warning", ep.episode_id, int(ep.frame_index[0]),
                               int(ep.frame_index[-1]), f"state.{j.name} constant at {x[0]:.4f} for the whole episode",
                               "state", j.name))
    return out


def check_length(ep: EpisodeData, ctx: Context) -> list[Finding]:
    duration = float(ep.t[-1] - ep.t[0]) if len(ep.t) > 1 else 0.0
    if duration < MIN_DURATION_S:
        return [Finding("too_short", "warning", ep.episode_id, None, None,
                        f"episode lasts {duration:.2f} s ({len(ep.t)} frames); minimum is {MIN_DURATION_S:g} s")]
    return []


ALL_CHECKS: list[Callable[[EpisodeData, Context], list[Finding]]] = [
    check_nan_inf, check_missing_frames, check_timestamps, check_fps, check_limits,
    check_units, check_spikes, check_frozen, check_length,
]


def run_checks(ep: EpisodeData, ctx: Context) -> list[Finding]:
    findings: list[Finding] = []
    for check in ALL_CHECKS:
        findings += check(ep, ctx)
    return findings


# ---------------------------------------------------------------- building episodes

def raw_episode(emb: Embodiment, ep: pd.DataFrame) -> EpisodeData:
    """Raw LeRobot rows of one episode -> EpisodeData (source units + registry-converted values)."""
    units = [j.source_unit for j in emb.joints]
    signals = {}
    for name, key in (("state", emb.source.state_key), ("action", emb.source.action_key)):
        src = stack_vectors(ep[key])
        signals[name] = Signal(source=src, source_units=units, standard=to_standard_units(emb, src))
    t = ep["timestamp"].to_numpy(np.float64)
    return EpisodeData(
        episode_id=f"{emb.id}:{int(ep['episode_index'].iloc[0]):06d}",
        frame_index=ep["frame_index"].to_numpy(np.int64),
        t=t - t[0] if len(t) else t,
        expected_hz=emb.control_rate_hz,
        signals=signals,
    )


def converted_episode(emb: Embodiment, rows: pd.DataFrame) -> EpisodeData:
    """Unified rows of one episode -> EpisodeData. Values are already standard units."""
    units = ["rad" if j.type == "revolute" else "normalized" for j in emb.joints]
    signals = {}
    for name in ("state", "action"):
        x = np.stack(rows[name].to_numpy()).astype(np.float64)[:, : len(emb.joints)]
        signals[name] = Signal(source=x, source_units=units, standard=x)
    return EpisodeData(
        episode_id=str(rows["episode_id"].iloc[0]),
        frame_index=rows["frame_index"].to_numpy(np.int64),
        t=rows["t"].to_numpy(np.float64),
        expected_hz=TARGET_HZ,
        signals=signals,
    )


def check_padding(emb: Embodiment, rows: pd.DataFrame) -> list[Finding]:
    """Converted data only: dims, masks and zero padding must agree with the registry."""
    eid = str(rows["episode_id"].iloc[0])
    out = []
    for name, dim in (("state", emb.state_dim), ("action", emb.action_dim)):
        x = np.stack(rows[name].to_numpy())
        mask = np.stack(rows[f"{name}_mask"].to_numpy())
        expected = np.arange(PAD_DIM) < dim
        if x.shape[1] != PAD_DIM:
            out.append(Finding("schema", "error", eid, None, None, f"{name} has width {x.shape[1]}, expected {PAD_DIM}", name))
            continue
        if not (mask == expected).all():
            out.append(Finding("schema", "error", eid, None, None, f"{name}_mask does not mark exactly the first {dim} entries", name))
        if (rows[f"{name}_dim"] != dim).any():
            out.append(Finding("schema", "error", eid, None, None, f"{name}_dim differs from registry ({dim})", name))
        if np.any(x[:, dim:] != 0):
            out.append(Finding("schema", "error", eid, None, None, f"{name} padding beyond index {dim - 1} is not zero", name))
    gap = rows["source_gap"].to_numpy(bool)
    fi = rows["frame_index"].to_numpy()
    for a, b in _runs(gap)[:MAX_FINDINGS_PER_CHECK]:
        out.append(Finding("interpolated_across_gap", "info", eid, int(fi[a]), int(fi[b]),
                           "frames interpolated across a gap in the source data"))
    return out


# ---------------------------------------------------------------- whole dataset

@dataclass
class EpisodeReport:
    episode_id: str
    n_frames: int
    duration_s: float
    measured_hz: float
    max_joint_speed_rad_s: float
    findings: list[Finding] = field(default_factory=list)

    @property
    def worst_severity(self) -> str | None:
        return max((f.severity for f in self.findings), key=SEVERITY_RANK.get, default=None)

    @property
    def flagged(self) -> bool:
        return any(SEVERITY_RANK[f.severity] >= SEVERITY_RANK[FLAG_SEVERITY] for f in self.findings)

    def to_dict(self) -> dict:
        d = asdict(self)
        d["flagged"] = self.flagged
        d["worst_severity"] = self.worst_severity
        d["checks"] = sorted({f.check for f in self.findings})
        return d


@dataclass
class DatasetReport:
    embodiment_id: str
    stage: str                  # "raw" or "converted"
    source_dataset: str
    episodes: list[EpisodeReport]

    @property
    def n_flagged(self) -> int:
        return sum(e.flagged for e in self.episodes)

    def episodes_by_check(self) -> Counter:
        """Number of episodes in which each check fired (not number of findings)."""
        return Counter(c for e in self.episodes for c in {f.check for f in e.findings})

    def findings_by_check(self) -> Counter:
        return Counter(f.check for e in self.episodes for f in e.findings)


def reference_ranges(episodes: list[EpisodeData]) -> dict[str, np.ndarray] | None:
    """Median over episodes of each joint's range of motion, per signal (input to the unit-ratio check)."""
    if len(episodes) < MIN_EPISODES_FOR_RATIO:
        return None
    out = {}
    for name in episodes[0].signals:
        ranges = np.array([np.nanmax(e.signals[name].standard, 0) - np.nanmin(e.signals[name].standard, 0)
                           for e in episodes if np.isfinite(e.signals[name].standard).any()])
        out[name] = np.median(ranges, axis=0)
    return out


def _episode_report(ep: EpisodeData, findings: list[Finding], emb: Embodiment) -> EpisodeReport:
    rev = [j.index for j in emb.joints if j.type == "revolute"]
    v, _ = _speed(ep, ep.signals["state"].standard[:, rev]) if len(ep.t) > 1 else (np.array([[np.nan]]), None)
    return EpisodeReport(
        episode_id=ep.episode_id,
        n_frames=len(ep.t),
        duration_s=float(ep.t[-1] - ep.t[0]) if len(ep.t) > 1 else 0.0,
        measured_hz=measured_hz(ep),
        max_joint_speed_rad_s=float(np.nanmax(np.abs(v))) if np.isfinite(v).any() else float("nan"),
        findings=findings,
    )


def validate_raw(emb: Embodiment, frames: pd.DataFrame, max_episodes: int | None = None) -> DatasetReport:
    groups = [g for _, g in frames.groupby("episode_index", sort=True)]
    if max_episodes is not None:
        groups = groups[:max_episodes]
    eps = [raw_episode(emb, g) for g in groups]
    ctx = Context(emb, reference_ranges(eps))
    reports = [_episode_report(ep, run_checks(ep, ctx), emb) for ep in eps]
    return DatasetReport(emb.id, "raw", emb.source.repo_id, reports)


def validate_converted(emb: Embodiment, unified: pd.DataFrame) -> DatasetReport:
    groups = [g for _, g in unified.groupby("episode_id", sort=True)]
    eps = [converted_episode(emb, g) for g in groups]
    ctx = Context(emb, reference_ranges(eps))
    reports = [_episode_report(ep, run_checks(ep, ctx) + check_padding(emb, g), emb) for ep, g in zip(eps, groups)]
    return DatasetReport(emb.id, "converted", emb.source.repo_id, reports)
