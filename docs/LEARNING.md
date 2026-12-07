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

## Phase 4: Validation checks, fault injection, and not fooling yourself

**Finite differences.** Speed is not recorded, so it's estimated from positions:
`v ≈ (q[k+1] - q[k]) / (t[k+1] - t[k])`, and acceleration is the same applied to `v`. Differencing
amplifies noise and glitches. A single bad sample of size δ shows up as a speed of δ·fps and an
acceleration of about 2δ·fps². That's why acceleration is the most sensitive glitch detector, and
why the same glitch is harder to see at 30 Hz than at 50 Hz (fps² is 900 vs 2500).

**Why 57× matters for unit checks.** If degrees are read as radians, every angle, speed and range is
57.3× too large. That gives two independent tests: an absolute one (more than 2π rad is impossible
for these joints) and a relative one (this episode's range compared with the usual range for that
joint). The relative test also catches the opposite mistake, radians stored in a degrees dataset,
where every value is small but valid.

**Choosing a threshold between two hypotheses.** "Same unit" gives a ratio near 1×; "swapped" gives
57×. On a log scale the fair midpoint is √57.3 ≈ 7.6×, the same factor away from both. The same
idea gives the timestamp-gap threshold: 1.5× sits between "on time" (1×) and "one frame lost" (2×).

**Severity levels.** Not every finding means the same thing. A NaN is definitely wrong (error); a
joint 0.003 past its limit during a grasp might be fine (warning: look at it); a within-tolerance
excursion is just recorded (info). Separating them stops reviewers drowning in noise while keeping
everything visible.

**Fault injection = testing the tests.** A check that never fires on clean data might be correct, or
it might be broken. To tell the difference, take known-good data, break exactly one thing, and
confirm the right check fires (and nothing unrelated). Then check that the clean data produces no
findings: that's the false-positive test.

**Synthetic vs real benchmarks.** Synthetic sine-wave episodes prove the logic. Injecting the same
faults into the 100 *real* episodes measures detection on realistic motion, and it found two real
weaknesses that the synthetic tests missed (SO-100 thresholds copied from ALOHA; a ratio cut-off
with too little margin).

**Tuning without cheating.** Thresholds were changed after seeing data, which is normal, but each
change follows a rule written down in advance (2× the clean maximum; geometric midpoint), is logged
with its reason in docs/VALIDATION.md, and keeps clean false alarms at the same level. Changing
thresholds until the numbers look good would be overfitting the checks to one dataset.

## Phase 5: MuJoCo replay and forward kinematics

**Forward kinematics (FK).** Joint angles in, positions out. Each link is a rigid body attached to
its parent at a fixed offset; each joint rotates (hinge) or slides (slide) the child relative to the
parent. Starting at the world and composing "fixed offset, then joint rotation" link by link gives
every body's position and orientation. `reference_fk()` in `kinematics.py` does exactly this in
about 20 lines, and a test checks it against MuJoCo. The opposite problem, inverse kinematics
(which angles put the hand *here*?), is much harder and isn't needed here.

**Rotation matrices and quaternions.** A body's orientation is a 3×3 rotation matrix R. A point p
fixed in the body is at `position + R @ p` in the world. MuJoCo stores fixed orientations as
quaternions (w, x, y, z), a compact 4-number form that converts to R. A joint rotation by angle q
about axis a is Rodrigues' formula: `I + sin(q)·K + (1 − cos(q))·K²`, where K is the cross-product
matrix of a.

**qpos.** MuJoCo's vector of all joint positions. Replay = for each frame, write qpos, call
`mj_kinematics` (positions only) or `mj_forward` (positions plus everything else, for drawing),
read positions. No physics simulation is needed: we're not asking what the robot *would* do, just
where its parts *are* for recorded angles.

**Sites.** Named points attached to bodies. ALOHA's model has a `gripper` site between the
fingers; SO-100's doesn't, so the registry defines a point in the jaw's body frame instead.

**Contacts and penetration.** `mj_collision` finds overlapping collision shapes. A contact's `dist`
is negative when shapes overlap; −dist is the penetration depth. Small overlaps are normal
(collision meshes are approximations; calibration is imperfect); deep ones mean the recorded motion
is impossible ("the arm passed through the table").

**Plausibility vs accuracy.** FK shows where the hand *would be* given the angles and the model.
The datasets don't record where the hand really was, so FK can show a motion is impossible (under
the table, teleporting, arms intersecting), but not that a possible motion is wrong. The sensitivity
study measured this: errors that push the hand down are caught; mirror-image errors that swing it
sideways are not. To go further you'd need ground truth: camera frames, motion capture, or a
recorded end-effector pose.

**Offscreen rendering.** `mujoco.Renderer` draws the scene into an image without opening a window
(an OpenGL context). That's how the README GIFs are made. The interactive `mujoco.viewer` is for
people.

## Phase 6: Versioning, hashing and release gates

**Why version datasets?** A model trained in March on "the dataset" can't be reproduced in June if
the dataset changed in between. A version names one exact, frozen set of bytes, so a training
run, a bug report or a paper can say "v2" and everyone means the same thing.

**Cryptographic hashes (SHA-256).** A function that turns any file into a 64-hex-character
fingerprint. Change a single bit and the fingerprint changes completely; two different files
practically never share one. Comparing fingerprints is a cheap way to prove two files are
identical without comparing them byte by byte.

**Manifest = the recipe plus the receipt.** The receipt is the hash of every file (what's in the
box). The recipe is everything needed to make it again: input revisions and their hashes, the
registry, the code commit, library versions, parameters. With both, you can check a snapshot
(`verify`) and rebuild it (`--reproduce`).

**Determinism.** Reproducing only works if the same inputs always give the same outputs. Our
conversion has no randomness and writes no timestamps into the data, so a re-run gives
byte-identical Parquet files. That was tested before relying on it.

**Bytes vs content.** The same table can be written to different bytes (compression, footer
metadata, library version). Hashing the *values* separately tells "same data, different
packaging" apart from "different data".

**Immutability and atomic writes.** Never edit a released version; make a new one. Build in a
temporary folder and rename it at the end, so a crash never leaves a half-written snapshot that
looks complete.

**Release gates.** Automated rules that decide whether a candidate becomes a release, like CI
for data. Here the gate caught a real mistake on its first run (data converted with an older
registry), and `v1` is kept, marked rejected, as a record of that.

## Phase 7: Putting it together, and keeping claims honest

**End-to-end reproducibility means "from a fresh clone".** It's easy to have a pipeline that only
works on the machine that built it: files that exist only locally, a `.gitignore` that hides too
much, line endings that change in git. The test is to clone into an empty folder, run
`scripts/run_all.ps1`, and get the same snapshot. That run found problems no unit test did.

**Generated documentation.** RESULTS.md, the evidence files and the review checklist are produced by
scripts from the data and the manifest. Numbers typed by hand into a README drift out of date;
generated numbers can always be regenerated and checked.

**A claims audit.** Write down every claim, find the file or test that backs it, and mark it true,
partly true or not true. Most claims here were fully true; the useful ones were the partly-true ones,
where the honest version ("FK catches errors that make motion impossible, not mirror-image ones") is
also the more impressive answer in an interview, because it shows you measured the limits of your
own tool.

**Negative results are results.** The public data turned out clean (1 of 100 flagged). Rather than
loosening checks until they find something, the pipeline proves its checks work by injecting
faults into the real episodes, and reports the clean result as it is.

## After release: running it on Linux

**WSL networking.** WSL 2 normally gives Linux its own virtual network behind NAT. VPN software (here,
Cloudflare WARP's driver, even when disconnected) can break that, so Windows is online but Ubuntu isn't.
`networkingMode=mirrored` in `%USERPROFILE%\.wslconfig` makes WSL share Windows' network instead.

**"Reproducible" has a scope.** The same code and raw data on Linux gave byte-identical converted
data and reports, but FK coordinates differed by up to 4e-16 m. Floating-point maths isn't
associative, and different compilers and maths libraries (`sin`, `cos`) round differently in the last bit.
That's why the manifest records the platform and library versions. Bit-exact claims hold per
platform; across platforms you compare with a tolerance (as the FK test does against `reference_fk`).
Pure data movement (unit conversion, resampling) happened to match exactly on both platforms.
