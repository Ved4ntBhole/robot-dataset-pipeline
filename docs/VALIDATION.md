# Validation checks

Code: `src/rdp/validate.py` (checks), `src/rdp/report.py` (reports). Run: `rdp validate`.
Tests: `tests/test_validate.py`. Evidence and benchmark: `python scripts/validation_evidence.py` →
[VALIDATION_EVIDENCE.md](VALIDATION_EVIDENCE.md).

The checks run twice:
- on **raw** data: source units, source rate. This catches problems before conversion can hide or
  spread them, for example a degrees column that conversion would turn into wrong radians;
- on **converted** data: standard units, 30 Hz. This confirms the converter didn't introduce problems,
  and adds padding/mask checks.

## Severity and "flagged"

| severity | meaning | examples |
|---|---|---|
| `error` | can't be right as recorded; fix or drop | NaN/inf, time backwards, duplicate timestamp, value impossible in its unit, broken padding |
| `warning` | suspicious; review before training | gap, missing frames, fps off, joint past limit, speed/acceleration spike, frozen joint, too short, range ~57× off |
| `info` | recorded, not a problem | limit exceeded only within tolerance; frames interpolated across a source gap |

An episode is **flagged** if it has at least one `warning` or `error`.

## The checks

| check | fires when | severity | threshold and why |
|---|---|---|---|
| `nan_inf` | any value or timestamp is NaN/inf | error | none needed |
| `missing_frames` | `frame_index` has a hole, isn't increasing, or doesn't start at 0 | warning | exact |
| `timestamp_gap` | consecutive frames more than 1.5 periods apart | warning | 1.5×: halfway between "on time" (1×) and "one frame lost" (2×). Clean data's worst gap is 1.0000× |
| `timestamp_duplicate` | two consecutive frames share a timestamp | error | exact |
| `timestamp_backwards` | a timestamp is earlier than the previous one | error | exact |
| `fps_mismatch` | 1 / median(frame gap) differs from registry fps by > 5% | warning | median is robust to a few gaps; 5% allows clock drift |
| `out_of_limits` | value past registry limit by more than the tolerance | warning | tolerance 0.035 rad (2°) / 0.05 for grippers (see tuning log) |
| `out_of_limits_within_tolerance` | past the limit but within tolerance | info | kept visible so the tolerance itself can be audited |
| `unit_mismatch` (absolute) | a joint declared in radians exceeds 2π | error | no joint here turns more than a full circle; 2π rad = 360° |
| `unit_mismatch` (ratio) | episode range > 7.57× or < 1/7.57 of the dataset median range for that joint | warning | √57.3 = 7.57, the geometric midpoint between same unit (1×) and swapped (57.3×). Clean episodes vary 0.17×–3.2×. Needs ≥ 5 episodes |
| `velocity_spike` | \|Δq/Δt\| above registry max speed | warning | about 2× the clean maximum (ALOHA 3.07, SO-100 2.95 rad/s → 6 rad/s) |
| `accel_spike` | \|Δv/Δt\| above registry max acceleration | warning | about 2× the clean maximum (ALOHA 88 → 200; SO-100 35 → 80 rad/s²) |
| `frozen_joint` | a revolute joint never changes during the whole episode (range < 1e-6) | warning | real encoders always move or show noise; grippers excluded (they may legitimately stay shut) |
| `too_short` | episode shorter than 2 s | warning | shortest real episode is 10.9 s; under 2 s is likely an aborted recording |
| `schema` (converted) | mask/dim/padding disagree with registry | error | exact |
| `interpolated_across_gap` (converted) | converter interpolated across a source gap | info | marks invented-in-between frames |

Design rules: each check is one function with the same signature, so it's testable alone.
Speed and acceleration skip frames with Δt ≤ 0 (already reported as timestamp errors), so one
duplicate doesn't cascade into infinite speeds. NaN/inf values are reported only by `nan_inf`, not
again as limit violations. A run of consecutive bad frames gives one finding with a frame range,
capped at 20 per check per episode.

## What the checks can't see (honest limits)

- **Glitches below the acceleration threshold.** A one-frame glitch of size δ gives a jolt of
  about 2δ·fps². The smallest detectable glitch is δ > threshold / (2·fps²): **0.04 rad at 50 Hz
  (ALOHA), 0.044 rad at 30 Hz (SO-100)**. Smaller glitches look like normal fast motion.
- **The ratio unit check needs a dataset of ≥ 5 episodes** of the same embodiment, and assumes most
  of them are in the right unit (it compares with the median).
- **Calibration offsets** (a joint consistently a few degrees off) are invisible to every check here.
  The FK replay in phase 5 can catch large ones, such as an arm going through the table.
- **Synthetic timestamps.** LeRobot writes `timestamp = frame_index / fps`, so real timing jitter
  or dropped camera frames during recording may not be visible in these files at all.

## Tuning log

Every change made after looking at real data, with the reason:

1. **Limit tolerances (before the first run).** Converted real data showed grippers reading
   slightly below "closed" (ALOHA state down to −0.017, action to −0.053) and SO-100 wrist_flex up to
   0.011 rad past the model limit. I set the tolerance to 0.035 rad (2°, comparable to the
   uncertainty of the SO-100 calibration offsets and the ALOHA vs ALOHA 2 model difference) and 0.05
   for grippers. Excursions within tolerance are still reported as `info`, not hidden.
2. **SO-100 thresholds (after the benchmark).** I had first copied ALOHA's values to SO-100
   (accel 200, gripper speed 10). The real-data benchmark caught 0/50 one-frame glitches on SO-100,
   because at 30 Hz a 0.08 rad glitch gives only 144 rad/s². The registry's stated rule is "about 2×
   the robot's own clean maximum". For SO-100 that means accel 80 (clean max 35) and gripper speed
   1.5 (clean max 0.7). After the fix: glitch detection 50/50, clean SO-100 flagged still 0/50.
3. **Unit-ratio threshold 20× → 7.57× (after the benchmark).** One SO-100 unit swap was missed: that
   episode's joint range was 3.2× the median, so the swapped ratio was 0.056, just above 1/20.
   √57.3 is the principled midpoint. After the fix: 50/50, and clean episodes (0.17–3.2×) stay
   well inside.

Caveat: changes 2 and 3 were checked on the same episodes they were tuned on, so the 100%
benchmark figures are optimistic. Neither change was fitted to the benchmark numbers; each
follows a rule stated in advance (2× the clean maximum; geometric midpoint).

## Results on the real data

Regenerate with `rdp validate`; the full summary is in `data/reports/summary.md`.

| stage | embodiment | episodes | flagged | with an error |
|---|---|---:|---:|---:|
| raw | ALOHA | 50 | 1 | 0 |
| raw | SO-100 | 50 | 0 | 0 |
| converted | ALOHA | 50 | 1 | 0 |
| converted | SO-100 | 50 | 0 | 0 |

- The one flagged episode, `aloha:000039`: the right gripper **action** (command) goes down to −0.053,
  0.003 past the 0.05 tolerance, during a grasp (raw frames 942–1024). The measured state only
  reaches −0.017. That's most likely the operator squeezing the gripper shut on an object, not
  corrupt data. It stays flagged for manual review rather than tuning the tolerance until it
  disappears.
- Info-only: 5 ALOHA and 5 SO-100 episodes have small within-tolerance excursions (grippers ≤ 0.017
  below closed; SO-100 episode 31 wrist_flex 0.011 rad past the model limit).
- No timestamp, frame, NaN, spike, frozen or unit findings in either dataset. That's expected for
  curated public datasets with synthetic timestamps. The fault-injection benchmark (1,200 injected
  faults, all caught) shows the checks would catch these problems if they were present.
