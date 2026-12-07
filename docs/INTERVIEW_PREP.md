# Interview prep

Questions a Miko interviewer (Data, Simulation & Evaluation team) is likely to ask, answered from
what this code actually does. Numbers are from snapshot v3 ([RESULTS.md](RESULTS.md)). For each
answer, know where the code is: the file pointers are there so you can open it during a screen share.

---

### 1. Walk me through the pipeline in two minutes.

Five stages, one CLI (`rdp`). **Registry**: one YAML per robot saying what each number in the
state/action vector means: joint name, unit, limits, MuJoCo joint, sign/offset, gripper mapping,
rate, thresholds. **Convert**: degrees→radians in the MuJoCo model's joint convention, gripper to
0..1, timestamps to float64 seconds, linear resampling to 30 Hz, pad to 14 with masks.
**Validate**: about ten checks on raw and converted data, with per-episode reports. **FK replay**: put
the joint angles into the MuJoCo model, compute end-effector paths, flag hands under the table,
collisions and speed spikes. **Snapshot**: freeze data + reports with a manifest of hashes and
provenance, and a release gate. `rdp verify --reproduce` rebuilds it byte for byte from the raw data.

### 2. How did you detect degrees vs radians?

From value ranges, because `info.json` lists joint names and shapes but no units. ALOHA's arm joints
stay within ±1.4 over 55,000 frames, and every episode starts at exactly `[0, -0.96, 1.16, 0, -0.3, 0]`,
the Menagerie ALOHA `neutral_pose` keyframe in radians. SO-100 reaches −89.8 and 123.1: impossible in
radians, and outside the −100..100 range newer LeRobot recordings use for normalised joints. In the
pipeline, the same idea is automated twice: a joint declared in radians exceeding 2π is an error,
and an episode whose range is more than √57.3 ≈ 7.6× off the dataset median for that joint is
flagged ([validate.py](../src/rdp/validate.py) `check_units`).

### 3. Why does a unit mix-up matter so much?

1 rad = 57.3°. Read degrees as radians and every angle, speed and acceleration is 57× too large. A
policy trained on it learns violent, impossible motions; one mixed into a normalised dataset also
squashes all the correct data. And it's silent: no crash, just wrong numbers.

### 4. Why 30 Hz?

It's the slower of the two rates, so SO-100 keeps every real frame and ALOHA is downsampled.
Upsampling SO-100 to 50 Hz would add interpolated frames that look like data but carry no new
information. I checked downsampling was safe instead of assuming it: under 1% of any ALOHA joint's
signal power is above 15 Hz (the Nyquist limit of 30 Hz), and interpolating the 30 Hz output back
to 50 Hz loses at most 0.94° ([RESAMPLING_EVIDENCE.md](RESAMPLING_EVIDENCE.md)).

### 5. Why linear interpolation? What about the gripper?

Joints move smoothly over 20–33 ms, so linear is accurate (error ≤ dt²/8 · max|x''|, tested on a sine
wave) and, unlike a spline, it never overshoots beyond recorded values. Both datasets record gripper
*position*, which is continuous, so it's interpolated the same way; nearest-neighbour would be
right for a binary open/close command.

### 6. Why pad to 14 with masks?

One tensor shape for every robot, so batches can mix embodiments. The mask says which entries are
real, so padded zeros aren't mistaken for joints at 0 rad (excluded from the loss, normalisation
stats, etc.). Alternatives: per-robot heads, or a semantic layout ("left arm joint 1…") that forces
judgement calls on which joints correspond. Padding + masks is the simple, common baseline.

### 7. How did you pick the timestamp-gap threshold?

1.5× the frame period: halfway between "on time" (1×) and "one frame lost" (2×). In clean data the
largest gap is 1.0000× the period, so there's a wide margin. The same "midpoint between hypotheses"
idea gives the unit-ratio threshold, √57.3 (geometric midpoint between 1× and 57×).

### 8. How do you know your checks don't produce false alarms?

Three ways. Every fault-injection test also asserts nothing *unrelated* fires, and clean synthetic
episodes must give zero findings, raw and converted. On the real data, only 1 of 100 episodes is
flagged, and it's a borderline case I left visible rather than tuning away. Speed/acceleration
thresholds are about 2× the largest values in the clean recordings
([VALIDATION_EVIDENCE.md](VALIDATION_EVIDENCE.md)). And I replayed the flagged episode plus unflagged
controls in the MuJoCo viewer ([REVIEW_CHECKLIST.md](REVIEW_CHECKLIST.md)). *(Only say this once
you've done it.)*

### 9. Only 1 of 100 flagged: so do your checks even work?

The public datasets are clean, and LeRobot timestamps are effectively `frame_index / fps`, so
timing faults can't even appear. So I tested the checks the other way: inject each of 12 fault types
into every one of the 100 real episodes. The first run found two real weaknesses: SO-100 thresholds
I'd copied from ALOHA missed all one-frame glitches at 30 Hz (a glitch of size δ gives acceleration
≈ 2δ·fps², and fps² is 900 vs 2500), and one unit swap slipped through. I fixed both using
rules written down in advance, logged them, and now 1,200 of 1,200 are caught. The caveat is that
it's tuned and benchmarked on the same episodes, so it's optimistic.

### 10. What does FK give you, and what can't it tell you?

It turns joint angles into where the hand *would be* according to the model. That catches impossible
motion: the hand under the table, arms intersecting, teleporting. I measured its reach: of 51
deliberately injected sign/offset errors, FK caught 13, and 7 of those were invisible to the joint
checks. What it can't do: the datasets don't record where the hand really was, so a mirror-image
error (e.g. waist sign flipped, arm swings left instead of right) is still physically possible and
goes unnoticed. That needs ground truth: comparing the replay with the camera video, motion
capture, or a recorded end-effector pose.

### 11. How did you find the SO-100 sign and offset corrections?

Joint by joint ([REGISTRY.md](REGISTRY.md)). Every episode starts and ends at a folded rest pose,
which the Menagerie model also has as a keyframe. Matching the rest pose and which *end* of each
joint's range it sits at fixes the signs of shoulder, elbow and wrist flex. For the offsets, I ran FK
over the data for a grid of shoulder/elbow offsets and scored how the fingertips sit relative to the
table: in pick-and-place they should touch it but not go through. Honest result: that pins the *sum*
of the two offsets to about −4°, not each one, so I chose ±90° because calibration poses are
90° poses, and I documented that it's a hypothesis. Pan and wrist-roll signs can't be determined from
joint data, so they're marked unverified with a manual video check.

### 12. What's in your manifest, and why?

The receipt and the recipe. Receipt: SHA-256 of every file (plus a content hash for Parquet that
ignores encoding). Recipe: source repos at pinned revisions plus hashes of every raw file, registry
hash, Menagerie commit, code commit and whether the tree was clean, library versions, conversion
parameters. Plus counts, the full validation summary and the gate decision. With it, `verify` proves
nothing changed and `--reproduce` proves it can be rebuilt ([SNAPSHOTS.md](SNAPSHOTS.md)).

### 13. What's your release gate?

Five rules: no error-severity findings in released data; ≤ 5% of each robot's episodes flagged (a few
borderline ones are normal, a systematic bug flags most); registry consistent with models and
`info.json`; data converted with the *current* registry; code committed. It earned its keep on the first
run: v1 was rejected because the data had been converted with an older registry. Flagged episodes are
released but listed, not silently dropped.

### 14. Tell me about a bug you found.

Three good ones. (1) float32 stores 3.3 s as 3.2999999 s, so `floor(duration × 30)` dropped the last
frame of SO-100 episodes; a unit test caught it, and the fix is a tolerance measured in fractions of a
frame. (2) The `.gitignore` rule `data/` also matched `snapshots/v2/data/`, and Windows line endings
would have changed hashed files in git; a fresh-clone simulation caught both. (3) A syntax error in
the CLI passed all 94 tests because no test imported the CLI; now there are smoke tests for every
command.

### 15. How would this scale to 50 robots?

The architecture already isolates robot-specific facts in the registry, so robot #3 is a YAML file
plus evidence, not code changes. What would need work: registry onboarding tooling (auto-propose
units and offsets from data, like `registry_evidence.py`, for a human to confirm); validation in
parallel per episode (embarrassingly parallel; Ray, Dask or Spark); per-robot thresholds learned
from clean reference data with a fixed rule (like 2× max); storage partitioned by embodiment and
episode instead of one file per robot; and a semantic joint layout or learned embodiment tokens
instead of plain padding once robots differ a lot. The snapshot/gate idea stays the same, but it
becomes a CI job.

### 16. How would you bring in Isaac Sim?

The same registry mapping would drive a USD robot asset instead of an MJCF. Replay is the same
idea: set joint positions, read link poses. FK results should agree between simulators, which is
itself a useful consistency check (the hand-written FK here already cross-checks MuJoCo). For
sim-vs-real, run recorded actions open-loop in simulation and compare the resulting joint states with
the recorded states, which this project doesn't do yet (it only does kinematics).

### 17. What would you do differently?

Settle the SO-100 calibration with ground truth: compare replay frames with the camera video,
or get the actual calibration file for the robot. Validate with a held-out set of episodes instead of
tuning and benchmarking on the same ones. Store the converted dataset partitioned per episode. Extend CI
(GitHub Actions already runs the tests on every push) to run the gate as well. Add a dynamics check: replay actions through
the simulator, not just kinematics.

### 18. Why the MuJoCo model's convention as the standard, not the dataset's?

It gives "zero" a concrete physical meaning per robot (the model's pose), and replay becomes a
direct copy into `qpos`. The cost is coupling to the model version, which is why the Menagerie commit
is pinned and recorded in every manifest.

### 19. Why both raw and converted validation?

Raw checks catch problems before conversion can hide or spread them. A degrees column read as
radians becomes "valid-looking" wrong radians, and duplicate timestamps get dropped during
conversion. Converted checks prove the converter didn't introduce anything, and check
padding/masks. Both found exactly the same single episode, which is itself a consistency check.

### 20. What does `mj_kinematics` actually compute?

Starting at the world body, for each body: apply its fixed offset and rotation from the parent
(`body_pos`, `body_quat`), then each joint's motion (a rotation about the joint axis through its
anchor, or a slide). Composing these gives every body's world pose. `reference_fk()` in
[kinematics.py](../src/rdp/kinematics.py) is that algorithm in about 20 lines, and a test shows it
matches MuJoCo to 1e-12 m.
