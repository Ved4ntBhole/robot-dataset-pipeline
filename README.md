# Cross-Embodiment Robot Dataset Pipeline & MuJoCo Replay

[![tests](https://github.com/Ved4ntBhole/robot-dataset-pipeline/actions/workflows/tests.yml/badge.svg)](https://github.com/Ved4ntBhole/robot-dataset-pipeline/actions/workflows/tests.yml) ![license: MIT](https://img.shields.io/badge/license-MIT-blue.svg)

Ingests two public LeRobot manipulation datasets recorded on different robots, the bimanual
**ALOHA** and the single-arm **SO-100**, and turns them into one validated, versioned dataset in a
shared schema. Then it replays every episode through **MuJoCo Menagerie** models with forward
kinematics, to catch motion that isn't physically possible before it reaches training.

| ALOHA (`aloha:000000`, first 12 s) | SO-100 (`so100:000000`) |
|---|---|
| ![ALOHA replay](assets/aloha_000000.gif) | ![SO-100 replay](assets/so100_000000.gif) |

*Recorded joint angles replayed on the MuJoCo models (rendered offscreen with `rdp render`).*

## The problem

Robot-learning teams want to train on data from many robots, but every dataset records things its
own way: different joint counts, units, zero positions, frame rates and gripper conventions. Mixing
them naively gives silent errors, such as a joint in degrees read as radians (every speed 57× too
large), a shoulder with the wrong sign, or a 50 Hz and a 30 Hz stream treated as the same clock.
This project makes those conventions explicit, converts once, and checks automatically.

```mermaid
flowchart LR
    HUB[(Hugging Face Hub<br/>pinned revisions)] -->|rdp download<br/>Parquet + meta only| RAW[raw LeRobot v3.0]
    REG[[Embodiment registry<br/>registry/*.yaml]] -.-> CONV
    REG -.-> VAL
    REG -.-> FK
    RAW -->|rdp convert<br/>units, sign/offset, 30 Hz, pad+mask| UNI[unified Parquet]
    RAW --> VAL{{validation checks}}
    UNI --> VAL
    UNI -->|MuJoCo Menagerie| FK{{FK replay checks}}
    VAL --> REP[per-episode reports<br/>JSON / CSV / HTML]
    FK --> REP
    UNI --> SNAP[(snapshots/vN<br/>manifest + hashes<br/>release gate)]
    REP --> SNAP
```

## The two embodiments

Everything here was determined from the data, not assumed: units from value ranges, rates from
frame timestamps ([docs/REGISTRY.md](docs/REGISTRY.md), [docs/RESULTS.md](docs/RESULTS.md)).

| | ALOHA | SO-100 |
|---|---|---|
| Dataset (pinned) | `lerobot/aloha_static_coffee` @ `b144896f` | `lerobot/svla_so100_pickplace` @ `728583b5` |
| Arms / arm DoF | 2 / 12 (6 per arm) | 1 / 5 |
| State / action dim | 14 / 14 | 6 / 6 |
| Joint units in the data | radians (all values within ±1.4) | **degrees** (values up to 123) |
| Frame rate | 50 Hz | 30 Hz |
| Gripper | already normalised 0..1 | degrees, 0–35° used |
| Zero position vs MuJoCo model | identical | shoulder −90°, elbow +90°, wrist roll −90° offsets |
| MuJoCo model (Menagerie) | `aloha/` (ALOHA 2) | `trs_so_arm100/` |

## What it does

1. **Embodiment registry** ([registry/](registry/), [src/rdp/registry.py](src/rdp/registry.py)): one YAML per robot
   with per-index joint names, source units, limits (with provenance), MuJoCo joint mapping with
   sign/offset corrections, gripper mapping, end-effector point, control rate, and validation
   thresholds. Validated by a strict pydantic schema and cross-checked against the MuJoCo model and
   each dataset's `info.json`.
2. **Converter** ([src/rdp/convert.py](src/rdp/convert.py), [docs/SCHEMA.md](docs/SCHEMA.md)): radians in each
   model's convention, gripper 0 = closed / 1 = open, float64 seconds, linear resampling to a common
   **30 Hz**, zero-padding to 14 with `state_mask`/`action_mask`. Keeps source episode/frame indices
   for traceability.
3. **Validation** ([src/rdp/validate.py](src/rdp/validate.py), [docs/VALIDATION.md](docs/VALIDATION.md)): missing
   frames, timestamp gaps/duplicates/backwards time, fps mismatch, out-of-limit joints, unit
   mismatch (|rad| > 2π, or a range ~57× off the dataset norm), speed and acceleration spikes,
   NaN/inf, frozen joints, too-short episodes. Runs on raw **and** converted data; writes
   per-episode JSON/CSV and an HTML summary.
4. **MuJoCo replay + forward kinematics** ([src/rdp/kinematics.py](src/rdp/kinematics.py),
   [src/rdp/fk_checks.py](src/rdp/fk_checks.py), [docs/FK.md](docs/FK.md)): end-effector paths per arm; flags
   hands below the table, end-effector speed spikes, joints outside the model's range, and robot
   geometry passing through the table, itself or the other arm. Interactive viewer (`rdp replay`)
   for manual review.
5. **Versioned snapshots** ([src/rdp/snapshot.py](src/rdp/snapshot.py), [docs/SNAPSHOTS.md](docs/SNAPSHOTS.md)):
   immutable `snapshots/vN` with a manifest (raw-file hashes, registry hash, code commit, library
   versions, counts, validation summary), SHA-256 for every file, `rdp verify` (tamper detection) and
   `rdp verify --reproduce` (rebuild from raw data and compare), and a **release gate**.

## Results

From snapshot `v3` ([docs/RESULTS.md](docs/RESULTS.md); regenerate with `scripts/run_all.ps1`):

- **100 episodes** processed (50 per robot): 55,000 + 19,631 raw frames → 33,000 + 19,631 frames at 30 Hz.
- **1 of 100 episodes flagged**: `aloha:000039`, where the right gripper's *commanded* value goes
  0.003 past the gripper tolerance during a grasp. Borderline, kept flagged for manual review rather
  than tuning it away. The public datasets are clean: no timestamp, frame, NaN, spike or unit problems.
- **Fault injection on the real episodes**: 12 fault types × 100 episodes, **1,200 of 1,200** caught by
  the intended check; clean episodes give no false positives beyond the one above. (Two threshold
  fixes made after the first benchmark run are logged in [docs/VALIDATION.md](docs/VALIDATION.md).)
- **FK replay adds real coverage, within limits**: of deliberately injected registry errors (one joint's
  sign flipped or offset ±30°), FK noticed 13 of 51, 7 of them invisible to the joint-level checks.
  It catches errors that put the hand into the table; it can't catch mirror-image errors that are
  still physically possible.
- **Release gate**: `v1` was rejected (data had been converted with an older registry); `v2` and `v3` (final code) released;
  `rdp verify v3 --reproduce` rebuilds byte-identical data from the pinned raw files.

![End-effector paths](assets/ee_paths.png)

*End-effector paths from forward kinematics. SO-100 picks near (0, −0.25) m and places near
(0.12, −0.10) m in every episode; ALOHA's arms stay on their own sides and never come closer than
3.8 cm to the table.*

## Run it

Requirements: Python 3.10+ (tested on 3.13.1, Windows 11), git, about 550 MB of disk (mostly the Python environment). No GPU. Videos are
never downloaded; the Parquet data is about 5 MB.

```powershell
git clone https://github.com/Ved4ntBhole/robot-dataset-pipeline
cd robot-dataset-pipeline
powershell -ExecutionPolicy Bypass -File scripts\run_all.ps1      # Windows: everything, about 6 min (measured from a fresh clone)
# make all                                                        # Linux/macOS equivalent
```

Or step by step (after `python -m venv .venv`, activating it, `pip install -r requirements.txt` and `pip install -e .`):

```powershell
rdp fetch-models          # sparse-clone the two Menagerie models at the pinned commit
rdp download              # pinned Parquet + metadata; checks info.json against the registry
rdp registry              # validate registry + cross-check with MuJoCo models
rdp convert               # -> data/unified/{aloha,so100}.parquet
rdp validate              # raw + converted + FK checks -> data/reports/summary.html
rdp replay aloha:000039   # watch an episode in the MuJoCo viewer
rdp snapshot              # -> snapshots/vN (+ release gate)
rdp verify v3 --reproduce
pytest -q                 # 107 tests, offline (synthetic fixtures + the MuJoCo models)
```

## Repository layout

```
registry/        embodiment registry (one YAML per robot)
src/rdp/         registry, download, convert, validate, kinematics, fk_checks, replay, report, snapshot, cli
tests/           pytest: units, resampling, padding, registry, fault injection, FK, snapshots, CLI
scripts/         run_all.ps1, evidence generators, review checklist, results
docs/            SCHEMA, REGISTRY, VALIDATION, FK, SNAPSHOTS, RESULTS, LEARNING, REVIEW_CHECKLIST (+ generated evidence)
snapshots/       manifests and reports per version (data files are not in git; rebuild with --reproduce)
assets/          README GIFs and plot
```

## Limitations (honest)

- **Plausibility, not accuracy.** The datasets record joint angles, not where the gripper actually was.
  FK shows a motion is impossible, not that a possible motion is the wrong one.
- **SO-100 calibration is inferred.** The ±90° shoulder/elbow offsets come from rest poses, joint
  ranges and a table-contact fit that pins their sum to within a few degrees, not their split. The
  shoulder-pan and wrist-roll signs could not be determined from joint data
  ([docs/REVIEW_CHECKLIST.md](docs/REVIEW_CHECKLIST.md) has the manual video check).
- **Model mismatch.** The Menagerie ALOHA model is ALOHA 2; the data comes from the original static ALOHA.
- **Clean inputs.** LeRobot timestamps are effectively `frame_index / fps`, so real timing faults during
  recording may not be visible in these files. The checks are proven on injected faults instead.
- **Thresholds tuned on the same data they're benchmarked on** (with rules fixed in advance; see the tuning log).
- Two datasets, 50 episodes each; scene contacts only cover robot vs table/robot (no task objects).
- Developed on Windows (`run_all.ps1` tested end to end from a fresh clone); the test suite also runs on Linux in
  GitHub Actions. `make all` (Linux/macOS) mirrors `run_all.ps1` but hasn't been run end to end.

## Credits and licences

- This project's code: MIT ([LICENSE](LICENSE)). The datasets and models below keep their own licences.

- Datasets: [LeRobot](https://github.com/huggingface/lerobot) on the Hugging Face Hub:
  [`lerobot/aloha_static_coffee`](https://huggingface.co/datasets/lerobot/aloha_static_coffee) (MIT) and
  [`lerobot/svla_so100_pickplace`](https://huggingface.co/datasets/lerobot/svla_so100_pickplace) (Apache-2.0).
- Robot models: [MuJoCo Menagerie](https://github.com/google-deepmind/mujoco_menagerie) by Google DeepMind:
  `aloha` (BSD-3-Clause, Trossen Robotics) and `trs_so_arm100` (Apache-2.0). Downloaded by
  `rdp fetch-models`, not redistributed here; their licence files stay with them.
- Physics and rendering: [MuJoCo](https://mujoco.org).
