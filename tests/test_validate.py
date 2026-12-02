"""Fault-injection tests: start from a clean synthetic episode, break one thing, check it is caught.

For every fault we assert (a) the intended check fires, and (b) nothing fires outside a small,
explicitly listed set of checks the fault *also* legitimately triggers (e.g. a dropped frame is
also a timestamp gap). The clean episodes must produce no findings at all: no false positives.
"""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from rdp import validate as V
from rdp.convert import convert_episode
from rdp.registry import load_registry
from rdp.validate import (
    Context,
    check_padding,
    converted_episode,
    raw_episode,
    reference_ranges,
    run_checks,
    validate_converted,
    validate_raw,
)
from synthetic import clean_raw_episode

REG = load_registry()
ALOHA, SO100 = REG["aloha"], REG["so100"]
N = 200  # 4 s of ALOHA at 50 Hz, 6.7 s of SO-100 at 30 Hz


def fired(emb, df: pd.DataFrame, reference=None) -> dict[str, list[V.Finding]]:
    ep = raw_episode(emb, df)
    out: dict[str, list[V.Finding]] = {}
    for f in run_checks(ep, Context(emb, reference)):
        out.setdefault(f.check, []).append(f)
    return out


def set_value(df: pd.DataFrame, key: str, rows, col: int, value) -> pd.DataFrame:
    """Return a copy of df with df[key][row][col] = value for the given rows (vectors are stored per row)."""
    df = df.copy()
    vecs = [v.copy() for v in df[key]]
    for r in np.atleast_1d(rows):
        vecs[r][col] = value(vecs[r][col]) if callable(value) else value
    df[key] = vecs
    return df


# ---------------------------------------------------------------- no false positives

@pytest.mark.parametrize("emb", [ALOHA, SO100], ids=["aloha", "so100"])
def test_clean_raw_episode_has_no_findings(emb):
    assert fired(emb, clean_raw_episode(emb, N)) == {}


@pytest.mark.parametrize("emb", [ALOHA, SO100], ids=["aloha", "so100"])
def test_clean_dataset_has_no_findings_raw_and_converted(emb):
    raw = pd.concat([clean_raw_episode(emb, N, episode_index=i, seed=i) for i in range(6)], ignore_index=True)
    rep = validate_raw(emb, raw)
    assert rep.n_flagged == 0 and all(not e.findings for e in rep.episodes)
    unified = pd.concat([convert_episode(emb, g, {})[0] for _, g in raw.groupby("episode_index")], ignore_index=True)
    rep_c = validate_converted(emb, unified)
    assert rep_c.n_flagged == 0 and all(not e.findings for e in rep_c.episodes)


# ---------------------------------------------------------------- one fault at a time

FAULTS = {
    # name: (embodiment, mutate(df) -> df, expected check, other checks this fault may also trigger)
    "dropped_frame": (ALOHA, lambda d: d.drop(index=100).reset_index(drop=True),
                      "missing_frames", {"timestamp_gap"}),
    "timestamp_gap": (ALOHA, lambda d: d.assign(timestamp=np.where(d.index >= 100, d.timestamp + 0.2, d.timestamp).astype(np.float32)),
                      "timestamp_gap", set()),
    "backwards_time": (ALOHA, lambda d: d.assign(timestamp=d.timestamp.where(d.index != 100, d.timestamp[95])),
                       "timestamp_backwards", {"timestamp_gap", "velocity_spike", "accel_spike"}),  # also a gap to the next frame
    "duplicate_timestamp": (SO100, lambda d: d.assign(timestamp=d.timestamp.where(d.index != 100, d.timestamp[99])),
                            "timestamp_duplicate", {"timestamp_gap"}),
    "degrees_instead_of_radians": (ALOHA, lambda d: set_value(d, "observation.state", range(len(d)), 1, np.degrees),
                                   "unit_mismatch", {"out_of_limits", "out_of_limits_within_tolerance", "velocity_spike", "accel_spike"}),
    "value_past_limit": (SO100, lambda d: set_value(d, "observation.state", range(80, 90), 3, 110.0),  # wrist_flex limit 95.1 deg
                         "out_of_limits", {"velocity_spike", "accel_spike"}),
    "nan_value": (ALOHA, lambda d: set_value(d, "observation.state", 50, 2, np.nan),
                  "nan_inf", set()),
    "frozen_joint": (SO100, lambda d: set_value(d, "observation.state", range(len(d)), 0, 12.5),
                     "frozen_joint", set()),
    "velocity_spike": (ALOHA, lambda d: set_value(d, "observation.state", 120, 4, lambda x: x + 0.5),
                       "velocity_spike", {"accel_spike"}),
    "accel_glitch_below_speed_limit": (ALOHA, lambda d: set_value(d, "observation.state", 120, 4, lambda x: x + 0.08),
                                       "accel_spike", set()),
    "too_short": (SO100, lambda d: d.iloc[:30].copy(), "too_short", set()),
    "wrong_fps": (ALOHA, lambda d: d.assign(timestamp=(d.timestamp * 50 / 30).astype(np.float32)),  # really 30 Hz
                  "fps_mismatch", {"timestamp_gap"}),
    "nan_in_action": (SO100, lambda d: set_value(d, "action", 10, 5, np.inf),
                      "nan_inf", set()),
}


@pytest.mark.parametrize("name", list(FAULTS))
def test_injected_fault_is_caught(name):
    emb, mutate, expected, allowed = FAULTS[name]
    found = fired(emb, mutate(clean_raw_episode(emb, N)))
    assert expected in found, f"{name}: expected {expected}, got {sorted(found)}"
    unexpected = set(found) - {expected} - allowed
    assert not unexpected, f"{name}: unexpected checks fired: {sorted(unexpected)}"


def test_fault_location_is_reported():
    df = set_value(clean_raw_episode(ALOHA, N), "observation.state", 50, 2, np.nan)
    (f,) = fired(ALOHA, df)["nan_inf"]
    assert (f.frame_start, f.frame_end, f.joint, f.severity) == (50, 50, "left_elbow", "error")

    df = clean_raw_episode(ALOHA, N).drop(index=100).reset_index(drop=True)
    (f,) = fired(ALOHA, df)["missing_frames"]
    assert (f.frame_start, f.frame_end) == (100, 100)


def test_unit_mismatch_names_the_joint_and_says_degrees():
    df = set_value(clean_raw_episode(ALOHA, N), "observation.state", range(N), 1, np.degrees)
    (f,) = fired(ALOHA, df)["unit_mismatch"]
    assert f.joint == "left_shoulder" and f.severity == "error" and "degrees" in f.message


def test_unit_ratio_catches_radians_stored_in_a_degrees_dataset():
    """SO-100 is declared in degrees; an episode whose wrist_flex was recorded in radians has a range
    57x too small. No absolute rule can catch this (small numbers are valid degrees), but the
    comparison with the dataset's typical range can."""
    eps = [raw_episode(SO100, clean_raw_episode(SO100, N, episode_index=i, seed=i)) for i in range(6)]
    ref = reference_ranges(eps)
    bad = set_value(clean_raw_episode(SO100, N, seed=0), "observation.state", range(N), 3, np.radians)
    found = fired(SO100, bad, ref)
    assert "unit_mismatch" in found and found["unit_mismatch"][0].joint == "wrist_flex"
    assert "57" in found["unit_mismatch"][0].message or "x the dataset median" in found["unit_mismatch"][0].message
    assert fired(SO100, clean_raw_episode(SO100, N, seed=0), ref) == {}  # reference itself causes no alarm


def test_limit_overshoot_within_tolerance_is_only_info():
    # wrist_flex limit is 1.66 rad = 95.11 deg; 96.0 deg is 0.0155 rad over, below the 0.035 tolerance
    df = set_value(clean_raw_episode(SO100, N), "observation.state", 60, 3, 96.0)
    found = fired(SO100, df)
    assert "out_of_limits" not in found
    assert [f.severity for f in found["out_of_limits_within_tolerance"]] == ["info"]


def test_episode_flagging_uses_severity_threshold():
    rep = V.EpisodeReport("x", 10, 1.0, 30.0, 1.0, [V.Finding("out_of_limits_within_tolerance", "info", "x", 1, 1, "")])
    assert not rep.flagged
    rep.findings.append(V.Finding("timestamp_gap", "warning", "x", 1, 2, ""))
    assert rep.flagged and rep.worst_severity == "warning"


# ---------------------------------------------------------------- converted-data checks

def test_converted_episode_catches_unit_error_that_survived_conversion():
    """Degrees mislabelled as radians in raw ALOHA pass through conversion unchanged, and the
    converted check still sees |value| > 2 pi."""
    raw = set_value(clean_raw_episode(ALOHA, N), "observation.state", range(N), 1, np.degrees)
    rows, _ = convert_episode(ALOHA, raw, {})
    checks = {f.check for f in run_checks(converted_episode(ALOHA, rows), Context(ALOHA))}
    assert "unit_mismatch" in checks


def test_padding_check_catches_bad_mask_and_nonzero_padding():
    rows, _ = convert_episode(SO100, clean_raw_episode(SO100, 60), {})
    assert check_padding(SO100, rows) == []
    broken = rows.copy()
    broken["state_mask"] = [np.ones(14, dtype=bool)] * len(rows)
    vecs = [v.copy() for v in broken["action"]]
    vecs[3][10] = 0.5
    broken["action"] = vecs
    msgs = [f.message for f in check_padding(SO100, broken)]
    assert any("state_mask" in m for m in msgs) and any("padding" in m for m in msgs)


def test_converted_gap_frames_reported_as_info():
    raw = clean_raw_episode(ALOHA, N)
    raw = raw.drop(index=range(100, 110)).reset_index(drop=True)  # 0.2 s hole
    rows, _ = convert_episode(ALOHA, raw, {})
    info = [f for f in check_padding(ALOHA, rows) if f.check == "interpolated_across_gap"]
    assert len(info) == 1 and info[0].severity == "info"
