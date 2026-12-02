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

## Phase 2: Embodiment registry, joint conventions, and MuJoCo models

**Why a registry?** Without one, facts like "index 4 of SO-100 is wrist roll, in degrees, with
zero 90° away from the model's zero" end up scattered as magic numbers in code. A registry puts them
in one validated file per robot. Adding robot number 3 means adding a YAML file, not editing the
converter.

**Joint conventions: zero and direction.** A joint angle only means something relative to a chosen
zero position and a positive direction. Two systems describing the *same* physical pose can
disagree by a constant (an **offset**, for example where the calibration put zero) and by a
**sign** (which way counts as positive). The registry stores
`model = sign * source + offset` per joint.

**MJCF and MuJoCo basics.** A MuJoCo model (an MJCF XML file) is a tree of *bodies*, connected by
*joints*. `qpos` is the vector of all joint positions; each joint owns a slot (`jnt_qposadr`) and
has a `jnt_range`. *Sites* are named marker points attached to bodies, handy as end-effector
points. *Keyframes* are saved poses (ALOHA's `neutral_pose`, SO-100's `rest`), useful as
reference poses to compare with real data.

**Forward kinematics (preview).** Given joint angles, FK computes where every body ends up in
the world by chaining each joint's rotation along the tree. MuJoCo does this in
`mujoco.mj_kinematics(model, data)`; afterwards `data.xpos` and `data.site_xpos` hold world
positions. Phase 2 already used it to fit the SO-100 offsets: "with these offsets, do the
fingertips touch the table without going through it?"

**Why an end-effector point *on the roll axis*?** Rotating about an axis doesn't move points that
lie on that axis. Putting the SO-100 fingertip point on the wrist-roll axis makes the FK checks
independent of the one sign we couldn't verify.

**Identifiability (an honest-science point).** The table-contact fit pinned down the *sum* of the
shoulder and elbow offsets, not each one. When data can't separate two parameters, say so and use
outside knowledge (calibration poses are 90° poses) to choose, rather than claiming the data
proved it.

**Pinning revisions.** A Hub dataset can change. Downloading by commit sha (`revision=`) means
the same bytes every time, which is the first step towards reproducibility.

## Phase 3: Converting to one schema: units, resampling, padding

**Converting units once, at ingestion.** Everything downstream (validation, FK, training) sees one
convention: radians in the model's convention, gripper 0..1, seconds. If each consumer converted
for itself, one of them would eventually forget, and that's exactly the "57× too fast" bug.

**Resampling = putting samples on a new time grid.** ALOHA has a sample every 20 ms, SO-100 every
33.3 ms. To mix them, both go onto a 33.3 ms (30 Hz) grid. For a grid time that falls between two
real samples, linear interpolation draws a straight line between them:
`x(t) = x0 + (x1 - x0) * (t - t0) / (t1 - t0)`. Error bound for a smooth signal:
`dt^2 / 8 * max|x''|`. The sine-wave test checks this.

**Nyquist and aliasing.** A grid at rate *f* can only represent motion slower than *f*/2 (15 Hz for
30 Hz). Faster motion doesn't vanish when you downsample: it shows up as fake slow motion
(aliasing, like wagon wheels spinning backwards on film). The usual fix is a low-pass filter before
downsampling. We measured that over 99% of ALOHA's joint motion is below 15 Hz, so the filter
isn't needed here. That's measured, not assumed (`scripts/resampling_evidence.py`).

**Why not upsample to 50 Hz?** SO-100 would gain 2 interpolated frames for every 3 real ones. They
look like data but contain no new information, and they'd inflate SO-100's apparent size.

**float32 vs float64 time.** float32 has about 7 significant digits, so at t = 20 s it can only
resolve about 2 µs. 3.3 s is stored as 3.2999999 s. That's harmless on its own, but code like
`floor(duration * 30)` then lands on 98 instead of 99 and drops a frame. A unit test caught this
during development; the fix is a tolerance measured in fractions of a frame.

**Padding with masks.** ALOHA has 14 numbers per frame, SO-100 has 6. Pad SO-100 with 8 zeros to
get a fixed shape of 14, plus a boolean mask `[T,T,T,T,T,T,F,F,...]`. The mask matters: without it a
model would learn that SO-100 has 8 joints permanently sitting at 0 rad.

**Traceability.** Every converted row keeps `source_episode_index` and `source_frame_index`, so a
suspicious converted frame can be traced back to the exact raw frame (and video frame).
