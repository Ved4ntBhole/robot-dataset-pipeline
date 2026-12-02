# Learning notes

Concepts I needed for this project, written up phase by phase.

## Phase 1: Datasets, the LeRobot format, and finding the units

**What is an embodiment?** The physical robot body that produced the data: how many arms, which
joints, what each number in a state vector means. ALOHA (two 6-joint arms + two grippers = 14
numbers) and SO-100 (one 5-joint arm + gripper = 6 numbers) are two different embodiments. A model
trained on both has to know which number means what, so we keep an *embodiment registry*.

**LeRobot dataset format (v3.0).** On the Hugging Face Hub, a dataset is a git repo with:
- `meta/info.json`: fps, `codebase_version`, and `features` (column names, shapes, joint names).
- `meta/episodes/.../*.parquet`: one row per episode (length, where it sits in the data files).
- `meta/stats.json`: per-feature min/max/mean/std.
- `data/chunk-XXX/file-XXX.parquet`: the frames. In v3.0 **many episodes are packed into one file**
  (v2.x had one file per episode), so we split by `episode_index` ourselves.
- `videos/`: camera streams as MP4. We skip them: our checks only need joint values.

**Finding units from value ranges, not metadata.** `info.json` gives joint names but no units.
Evidence (all frames, `observation.state`):
- ALOHA (`aloha_static_coffee`): every arm joint stays within about ±1.4. A shoulder moving
  between -0.97 and +0.40 is plausible as radians (-55° to +23°); as degrees it would mean the
  shoulder barely moved 1.4° during a whole coffee-making task, which is implausible.
- SO-100 (`svla_so100_pickplace`): values reach -89.8 (shoulder lift) and 123.1 (wrist roll).
  No revolute joint can be at 123 *radians*. They aren't normalised to -100..100 either, because
  123 is outside that range. So they're degrees.

**Why 1 rad ≈ 57.3°.** A radian is the angle whose arc length equals the radius. A full circle is
2π rad = 360°, so 1 rad = 360/(2π) ≈ 57.2958°. If you read degrees as radians, every angle and every
velocity becomes about 57× too big.

**Frame rate.** Each frame has a `timestamp`. The real rate is 1 / median(time between consecutive
frames): ALOHA 0.02 s → 50 Hz, SO-100 0.0333 s → 30 Hz, matching `info.json`.
