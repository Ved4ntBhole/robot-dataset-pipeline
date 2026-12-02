"""Evidence for the validation thresholds, and a fault-injection benchmark on the REAL episodes.

Run after `rdp download`:
    python scripts/validation_evidence.py
Writes docs/VALIDATION_EVIDENCE.md (generated; do not edit by hand).

Part 1, clean-data statistics: joint speeds, accelerations and per-episode ranges measured on the
real recordings, in standard units at the source rate. The registry thresholds are set at about 2x
these maxima, so normal teleoperation doesn't trigger them.

Part 2, fault-injection benchmark: synthetic tests (tests/test_validate.py) prove each check works
on idealised data. Here each fault is injected into every real episode, one at a time, at a random
place (fixed seed), and we count how often the intended check catches it. This measures detection
on realistic motion, including the cases where a check can't see a fault, which is where
heuristics really get tested.
"""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from rdp.convert import to_source_units, to_standard_units  # noqa: E402
from rdp.download import raw_path  # noqa: E402
from rdp.lerobot_io import load_raw_frames, stack_vectors  # noqa: E402
from rdp.registry import REPO_ROOT, Embodiment, load_registry  # noqa: E402
from rdp.validate import Context, raw_episode, reference_ranges, run_checks  # noqa: E402

OUT = REPO_ROOT / "docs" / "VALIDATION_EVIDENCE.md"
SEED = 0


# ---------------------------------------------------------------- part 1

def clean_stats(emb: Embodiment, frames: pd.DataFrame) -> list[str]:
    speeds, accels, ranges = [], [], []
    for _, g in frames.groupby("episode_index"):
        q = to_standard_units(emb, stack_vectors(g[emb.source.state_key]))
        t = g["timestamp"].to_numpy(np.float64)
        v = np.diff(q, axis=0) / np.diff(t)[:, None]
        a = np.diff(v, axis=0) / np.diff(t)[1:, None]
        speeds.append(np.abs(v))
        accels.append(np.abs(a))
        ranges.append(q.max(0) - q.min(0))
    sp, ac, rg = np.vstack(speeds), np.vstack(accels), np.array(ranges)
    med = np.median(rg, 0)
    th = emb.validation
    lines = [
        "| joint | unit | speed p99.9 | speed max | accel p99.9 | accel max | range: min/median | range: max/median |",
        "|---|---|---:|---:|---:|---:|---:|---:|",
    ]
    for j in emb.joints:
        i = j.index
        u = "rad" if j.type == "revolute" else "0..1"
        lines.append(f"| {j.name} | {u} | {np.percentile(sp[:, i], 99.9):.2f} | {sp[:, i].max():.2f} | "
                     f"{np.percentile(ac[:, i], 99.9):.0f} | {ac[:, i].max():.0f} | {rg[:, i].min() / med[i]:.2f} | "
                     f"{rg[:, i].max() / med[i]:.2f} |")
    rev = [j.index for j in emb.joints if j.type == "revolute"]
    grp = [j.index for j in emb.joints if j.type == "gripper"]
    lines += [
        "",
        f"- fastest revolute joint: **{sp[:, rev].max():.2f} rad/s** (threshold {th.max_joint_speed_rad_s:g}); "
        f"fastest gripper: **{sp[:, grp].max():.2f} /s** (threshold {th.max_gripper_speed_per_s:g})",
        f"- largest revolute acceleration: **{ac[:, rev].max():.0f} rad/s^2** (threshold {th.max_joint_accel_rad_s2:g})",
        f"- per-episode range vs dataset median: {(rg[:, rev] / med[rev]).min():.2f}x to {(rg[:, rev] / med[rev]).max():.2f}x "
        "(unit-ratio threshold 7.57x / 0.13x)",
        f"- joints exactly constant for a whole episode: {int((rg == 0).sum())}",
    ]
    return lines


# ---------------------------------------------------------------- part 2

def _with_state(emb: Embodiment, ep: pd.DataFrame, state_src: np.ndarray) -> pd.DataFrame:
    ep = ep.copy()
    ep[emb.source.state_key] = list(state_src.astype(np.float32))
    return ep


def inject(name: str, emb: Embodiment, ep: pd.DataFrame, rng: np.random.Generator) -> tuple[pd.DataFrame, str]:
    """Return (faulty episode, check expected to catch it). One fault, random place and joint."""
    ep = ep.reset_index(drop=True)
    n = len(ep)
    k = int(rng.integers(n // 4, 3 * n // 4))
    rev = [j.index for j in emb.joints if j.type == "revolute"]
    j = int(rng.choice(rev))
    src = stack_vectors(ep[emb.source.state_key])
    std = to_standard_units(emb, src)
    lo, hi = emb.joints[j].limits

    def set_std(col_values: np.ndarray, rows) -> pd.DataFrame:
        s = std.copy()
        s[rows, j] = col_values
        new_src = src.copy()
        new_src[:, j] = to_source_units(emb, s)[:, j]
        return _with_state(emb, ep, new_src)

    t = ep["timestamp"].to_numpy(np.float64)
    if name == "dropped_frame":
        return ep.drop(index=k).reset_index(drop=True), "missing_frames"
    if name == "timestamp_gap_100ms":
        return ep.assign(timestamp=np.where(ep.index >= k, t + 0.1, t).astype(np.float32)), "timestamp_gap"
    if name == "backwards_time":
        return ep.assign(timestamp=np.where(ep.index == k, t[k - 5], t).astype(np.float32)), "timestamp_backwards"
    if name == "duplicate_timestamp":
        return ep.assign(timestamp=np.where(ep.index == k, t[k - 1], t).astype(np.float32)), "timestamp_duplicate"
    if name == "unit_swap":
        # ALOHA (declared rad): one joint recorded in degrees. SO-100 (declared deg): one joint in radians.
        s = src.copy()
        s[:, j] = np.degrees(s[:, j]) if emb.joints[j].source_unit == "rad" else np.radians(s[:, j])
        return _with_state(emb, ep, s), "unit_mismatch"
    if name == "past_limit_0.1rad":
        return set_std(np.full(10, hi + 0.1), slice(k, k + 10)), "out_of_limits"
    if name == "nan":
        s = src.copy()
        s[k, j] = np.nan
        return _with_state(emb, ep, s), "nan_inf"
    if name == "frozen_joint":
        s = src.copy()
        s[:, j] = s[0, j]
        return _with_state(emb, ep, s), "frozen_joint"
    if name == "spike_0.5rad":
        return set_std(std[k, j] + 0.5, k), "velocity_spike"
    if name == "glitch_0.08rad":
        return set_std(std[k, j] + 0.08, k), "accel_spike"
    if name == "truncated_1.5s":
        return ep.iloc[: int(1.5 * emb.control_rate_hz)].copy(), "too_short"
    if name == "wrong_fps_label":
        # recorded at 0.6x the registry rate (e.g. 30 Hz data labelled 50 Hz)
        return ep.assign(timestamp=(t / 0.6).astype(np.float32)), "fps_mismatch"
    raise ValueError(name)


FAULTS = ["dropped_frame", "timestamp_gap_100ms", "backwards_time", "duplicate_timestamp", "unit_swap",
          "past_limit_0.1rad", "nan", "frozen_joint", "spike_0.5rad", "glitch_0.08rad", "truncated_1.5s",
          "wrong_fps_label"]


def benchmark(emb: Embodiment, frames: pd.DataFrame) -> tuple[dict, list[str], int, int]:
    rng = np.random.default_rng(SEED)
    episodes = [g for _, g in frames.groupby("episode_index")]
    clean_eps = [raw_episode(emb, g) for g in episodes]
    ref = reference_ranges(clean_eps)
    ctx = Context(emb, ref)
    clean_flagged = sum(any(f.severity != "info" for f in run_checks(e, ctx)) for e in clean_eps)
    results, misses = {}, []
    for fault in FAULTS:
        hit = 0
        for g in episodes:
            bad, expected = inject(fault, emb, g, rng)
            fired = {f.check for f in run_checks(raw_episode(emb, bad), ctx)}
            if expected in fired:
                hit += 1
            elif len(misses) < 40:
                misses.append(f"{fault} in {emb.id}:{int(g.episode_index.iloc[0]):06d}: "
                              f"{expected} did not fire (fired: {', '.join(sorted(fired)) or 'nothing'})")
        results[fault] = hit
    return results, misses, clean_flagged, len(episodes)


def main() -> None:
    reg = load_registry()
    lines = ["# Validation evidence (generated)", "",
             "Generated by `python scripts/validation_evidence.py`. Do not edit by hand.", "",
             "## Part 1: clean real data vs thresholds", "",
             "Standard units, source rate, observation.state, all episodes.", ""]
    data = {e: load_raw_frames(raw_path(emb)) for e, emb in reg.items()}
    for e, emb in reg.items():
        lines += [f"### {e}", "", *clean_stats(emb, data[e]), ""]

    lines += ["## Part 2: fault-injection benchmark on real episodes", "",
              f"Each fault injected once into every real episode (random frame in the middle half, random arm joint, seed {SEED}).",
              "A detection counts if the intended check fires. Raw stage.", ""]
    res = {e: benchmark(emb, data[e]) for e, emb in reg.items()}
    ids = list(reg)
    lines += ["| fault | expected check | " + " | ".join(ids) + " |", "|---|---|" + "---:|" * len(ids)]
    expected = {f: inject(f, reg[ids[0]], data[ids[0]][data[ids[0]].episode_index == 0], np.random.default_rng(0))[1]
                for f in FAULTS}
    for f in FAULTS:
        lines.append(f"| {f} | `{expected[f]}` | " +
                     " | ".join(f"{res[e][0][f]}/{res[e][3]}" for e in ids) + " |")
    lines += ["", "Baseline (no fault injected): episodes flagged by any warning/error check: " +
              ", ".join(f"{e} {res[e][2]}/{res[e][3]}" for e in ids), ""]
    misses = [m for e in ids for m in res[e][1]]
    if misses:
        lines += ["### Missed detections (first 40)", ""] + [f"- {m}" for m in misses] + [""]
    OUT.write_text("\n".join(lines) + "\n", encoding="utf-8", newline="\n")
    print(f"wrote {OUT}")


if __name__ == "__main__":
    main()
