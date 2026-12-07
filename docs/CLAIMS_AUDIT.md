# Claims audit

Every sentence already written on the resume and the Miko application form, checked against the
code and the results. Status: ✅ true · ⚠️ partly true (rewording suggested) · ❌ not true yet.
Numbers come from snapshot v3 ([RESULTS.md](RESULTS.md)).

**Summary: 37 claims; 32 ✅, 4 ⚠️, 1 ❌.** The ❌ item is one only you can make true: doing the MuJoCo
review yourself. None of the ⚠️ items is false; each overstates
something slightly, and a one-line rewording fixes it.

> **A note on "I".** The form uses "I wrote" and "I built". The code was written with Claude Code
> under your direction. Interviewers increasingly ask how candidates use AI tools. Decide in advance
> how you'll describe it, and make sure you can explain every file
> ([INTERVIEW_PREP.md](INTERVIEW_PREP.md), [LEARNING.md](LEARNING.md)).

## Resume: project entry

| # | Claim | Status | Evidence | Suggested rewording / note |
|---:|---|:-:|---|---|
| R0 | GitHub: `github.com/Ved4ntBhole/robot-dataset-pipeline` | ✅ | Public repo, MIT licence; GitHub Actions runs the 107 tests on Linux on every push | |
| R1 | Built a pipeline that ingests public LeRobot manipulation datasets from two embodiments, the bimanual ALOHA (14-dim actions) and the single-arm SO-100 (6-dim), | ✅ | `rdp download` ([download.py](../src/rdp/download.py)); dims checked against `info.json` and the data ([RESULTS.md](RESULTS.md): 14/14 and 6/6) | |
| R2 | into one standard schema backed by an embodiment registry of joint names, limits, action dimensions, units and control rates. | ✅ | [SCHEMA.md](SCHEMA.md), [registry/](../registry/), [registry.py](../src/rdp/registry.py) (pydantic schema), [test_registry.py](../tests/test_registry.py) | |
| R3 | Harmonised units (degrees vs radians), timestamps and sampling rates; | ✅ | `to_standard_units`, `episode_time`, `resample` (50→30 Hz) in [convert.py](../src/rdp/convert.py); [test_convert.py](../tests/test_convert.py) (sine-wave resampling, unit round trips) | |
| R4 | automated checks flag missing frames, timestamp gaps, out-of-limit joints and unit mismatches, | ✅ | `check_missing_frames`, `check_timestamps`, `check_limits`, `check_units` in [validate.py](../src/rdp/validate.py); fault-injection tests; 1,200/1,200 injected faults caught on real episodes | |
| R5 | writing per-episode quality reports | ✅ | [report.py](../src/rdp/report.py): `episodes.json/csv`, `findings.csv`, `summary.html` per stage | |
| R6 | and versioned, tested snapshots. | ✅ | [snapshot.py](../src/rdp/snapshot.py): manifest, hashes, `rdp verify --reproduce`, release gate; [test_snapshot.py](../tests/test_snapshot.py); v1 rejected, v2 and v3 released; a fresh clone + `run_all.ps1` reproduces everything | |
| R7 | Replayed recorded joint trajectories on MuJoCo Menagerie models of both arms | ✅ | [kinematics.py](../src/rdp/kinematics.py), `rdp replay`, `rdp render`; README GIFs | |
| R8 | and computed end-effector paths with forward kinematics | ✅ | `RobotModel.forward_kinematics`; hand-written `reference_fk` matches MuJoCo to 1e-12 m ([test_kinematics.py](../tests/test_kinematics.py)); `assets/ee_paths.png` | |
| R9 | to catch physically implausible episodes before they reach training. | ⚠️ | FK checks exist, are tested on injected faults and feed the release gate, but on the real data they flagged **0** episodes. | "…and computed end-effector paths with forward kinematics, adding plausibility checks (hand below the table, collisions, speed spikes) to the release gate." |
| R10 | Skills: MuJoCo, forward kinematics, | ✅ | as R7–R8 | |
| R11 | coordinate-frame and unit conventions, | ✅ | Joint zero/sign conventions per robot (registry `sign`/`offset_rad`), model world frame (z up, −y forward), body-frame end-effector offset composed into world coordinates (`reference_fk`) | Be ready to say which frames: joint conventions and the model's body/world frames, not camera or calibration frames. |
| R12 | LeRobot datasets; schema harmonisation, automated data validation, dataset versioning. | ✅ | as R1–R6 | |

## Application form: project answer

| # | Claim | Status | Evidence | Suggested rewording / note |
|---:|---|:-:|---|---|
| F1 | Robot learning teams often train on data from more than one arm, but each dataset records things differently. | ✅ | Context; demonstrated concretely: different dims, units, rates, zero positions, gripper conventions ([README](../README.md) table) | |
| F2 | I picked two public LeRobot datasets: ALOHA, a two-armed setup with 14-dimensional actions, and SO-100, a single arm with 6. | ✅ | `lerobot/aloha_static_coffee`, `lerobot/svla_so100_pickplace` | |
| F3 | First, an embodiment registry: one config per robot listing joint names, joint limits, action dimension, units and control rate. | ✅ | [registry/aloha.yaml](../registry/aloha.yaml), [registry/so100.yaml](../registry/so100.yaml) | It also holds the MuJoCo mapping and validation thresholds; worth mentioning. |
| F4 | Second, a converter that maps both datasets (stored as Parquet) into one shared format using pandas and NumPy. | ✅ | [convert.py](../src/rdp/convert.py) (pandas, NumPy, pyarrow) | |
| F5 | ALOHA records joint angles in radians and SO-100 in degrees, and they run at different frame rates, | ✅ | 50 Hz vs 30 Hz measured; value ranges ±1.4 vs up to 123 ([REGISTRY_EVIDENCE.md](REGISTRY_EVIDENCE.md)) | |
| F6 | so the converter fixes units and resamples to a common rate. | ✅ | radians in the model convention; ALOHA 50→30 Hz (SO-100 already 30 Hz) | |
| F7 | Third, validation checks that flag missing frames, timestamp gaps, joints outside their limits and likely unit mismatches, and write a quality report for each episode. | ✅ | as R4–R5 | |
| F8 | Finally, I loaded both arms from MuJoCo Menagerie, replayed recorded trajectories, and computed end-effector paths with forward kinematics to catch motion that isn't physically possible. | ✅ | as R7–R8; FK checks catch injected impossible motion (tests; [FK_EVIDENCE.md](FK_EVIDENCE.md)) | True as a description of the method. Don't imply it found impossible motion in the real data (it found none). |
| F9 | I wrote pytest tests that feed in episodes with deliberately injected faults (a dropped frame, a joint in degrees instead of radians, a value past its limit) and check that each one gets caught. | ✅ | `FAULTS` in [test_validate.py](../tests/test_validate.py) (13 faults incl. exactly these three) + no-false-positive tests | See the note on "I" above. |
| F10 | On the real data, the checks flagged **[N] of [M]** episodes. | ✅ | **N = 1, M = 100** (`aloha:000039`) | "On the real data, the checks flagged 1 of 100 episodes." |
| F11 | I opened a sample in MuJoCo to confirm they were real problems, not false alarms. | ❌ | (a) Your review in [REVIEW_CHECKLIST.md](REVIEW_CHECKLIST.md) isn't done yet. (b) The one flagged episode is borderline (a gripper command 0.003 past tolerance) and probably *not* a real problem. | After you've done the review, something like: "The single flagged episode was a borderline gripper command; I replayed it and a sample of unflagged controls in MuJoCo and judged it **[your verdict]**. Because the public data turned out to be clean, I also injected 12 fault types into all 100 real episodes: all 1,200 were caught." |
| F12 | Each dataset snapshot is versioned with a manifest so results can be reproduced. | ✅ | `rdp verify v3 --reproduce` rebuilds byte-identical data from pinned raw files | |
| F13 | Tools: Python, pandas, NumPy, MuJoCo, pytest, Git. | ✅ | requirements.txt | Also pyarrow, pydantic, Typer, matplotlib; optional to add. |

## Application form: units answer

| # | Claim | Status | Evidence | Suggested rewording / note |
|---:|---|:-:|---|---|
| U1 | ALOHA logs joints in radians and SO-100 in degrees. | ✅ | [REGISTRY_EVIDENCE.md](REGISTRY_EVIDENCE.md) | Grippers differ too: ALOHA already 0..1, SO-100 degrees. |
| U2 | I found this from value ranges, not only from metadata. | ✅ | `info.json` has no units at all; decided from per-joint min/max and the start pose matching the MuJoCo keyframe ([REGISTRY.md](REGISTRY.md)) | Stronger and still true: "…from value ranges, because the metadata doesn't record units". |
| U3 | A mislabelled unit makes joint velocities wrong by a factor of about 57 (1 rad ≈ 57.3°). | ✅ | arithmetic; used by the unit-ratio check (threshold √57.3) | |
| U4 | Timestamp checks: compute the real frame rate from frame-to-frame gaps; detect gaps, duplicates and time going backwards. | ✅ | `measured_hz`, `check_fps`, `check_timestamps`; tests + benchmark | Real data had none of these problems (LeRobot timestamps are effectively frame_index/fps). |
| U5 | Replaying episodes with forward kinematics reveals flipped axes or signs, such as an arm moving the wrong way or passing through the table. | ⚠️ | [FK_EVIDENCE.md](FK_EVIDENCE.md): of 51 injected sign/offset errors, FK noticed 13 (those that push the hand into the table). Mirror-image errors (e.g. a waist sign flip, arm swinging the other way) stay physically possible and were **not** caught. | "Replaying episodes with forward kinematics reveals sign or offset errors that make motion physically impossible, such as the hand passing through the table. Mirror-image errors that stay possible need a comparison with the camera video." |
| U6 | Prevention: record units, frames and rates explicitly per robot, convert once at ingestion, and run the checks as automated tests on every new dataset. | ⚠️ | Registry ✅, convert once ✅, `rdp validate` + release gate ✅. GitHub Actions now runs the test suite (including the fault-injection tests) on every push. Running the *data* checks on a new dataset is still a command (`rdp validate` / `rdp snapshot`), not triggered automatically. | "…and run the checks automatically: fault-injection tests in CI on every change, and validation plus a release gate on every new dataset." |

## Familiarity answers ("used in a project")

| # | Claim | Status | Evidence | Note |
|---:|---|:-:|---|---|
| A1 | Physics simulator (MuJoCo) | ✅ | models, FK, contacts, viewer, offscreen rendering | Kinematics and collision only; no dynamics or control simulation. Be precise if asked. |
| A2 | Data handling (NumPy, pandas, Parquet) | ✅ | throughout | |
| A3 | Statistics | ✅ | percentiles/medians for thresholds, robust frame-rate estimate, FFT power above Nyquist, detection-rate benchmark | Modest, but real. |
| A4 | Git | ✅ | one commit per working step with explanatory messages; `.gitattributes` for byte-exact snapshots | |
| A5 | Linux / command line | ⚠️ | Command-line tool (`rdp`), PowerShell + Git Bash; a Makefile for Linux/macOS. Developed on Windows; the test suite passes on Linux in GitHub Actions (CI runs it, not you; the Makefile isn't exercised there). | Not yet run on Linux: your WSL Ubuntu lacks `make` and `python3-venv` (installing needs your sudo password). Running `make all` there yourself makes this fully true: `sudo apt install make python3-venv`, clone, `make all`. |

## Not claimed, but worth knowing

- SO-100 shoulder-pan and wrist-roll **signs are unverified** (a video check is in the review checklist).
- The SO-100 ±90° offsets are an inferred calibration (the table fit pins only their sum).
- Thresholds were tuned on the data they're benchmarked on (rules fixed in advance; logged).
