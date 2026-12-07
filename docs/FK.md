# MuJoCo replay and forward-kinematics checks

Code: `src/rdp/kinematics.py` (model loading, mapping, FK, contacts, a hand-written reference FK),
`src/rdp/fk_checks.py` (plausibility checks), `src/rdp/replay.py` (viewer, GIF, plots).
Tests: `tests/test_kinematics.py`. Evidence: `python scripts/fk_evidence.py` →
[FK_EVIDENCE.md](FK_EVIDENCE.md).

## Models

MuJoCo Menagerie, commit `79a68d43`, sparse checkout of `aloha/` and `trs_so_arm100/` via
`rdp fetch-models`. Licences: ALOHA model BSD-3-Clause (Trossen Robotics), SO-100 model Apache-2.0; the licence files stay in `third_party/mujoco_menagerie/<model>/LICENSE`, and the models are downloaded, not redistributed in this repo.
Each scene's `scene.xml` (robot + table/floor) is loaded.

## Replay = copying converted values into qpos

Converted joint values are already radians in each model's own convention (docs/SCHEMA.md), so:

- revolute index *i* → `qpos[jnt_qposadr[registry mjcf_joint]]`;
- gripper *g* (0..1) → every finger/jaw joint listed in the registry: `closed + g·(open − closed)`
  (ALOHA: both finger slides, 0.002–0.037 m; SO-100: `Jaw`, 0–1.75 rad);
- joints the dataset doesn't drive keep the model's first keyframe value.

Then `mujoco.mj_kinematics` computes every body's world pose.

## End-effector points (one per arm)

| robot | point | why |
|---|---|---|
| ALOHA | sites `left/gripper`, `right/gripper` | defined by Menagerie, between the fingers |
| SO-100 | `(0, −0.10, 0)` in the `Fixed_Jaw` body frame | no site in the model; near the fingertips (mesh ends at −0.106) and on the wrist-roll axis, so the unverified roll sign can't move it |

`reference_fk()` recomputes these positions by hand (compose each body's fixed offset with each
joint's rotation, from the world down the chain). A test checks it against MuJoCo at 20 random
poses per body, agreeing to 1e-12 m. It documents exactly what FK is.

## Checks (stage `fk` in `rdp validate`)

| check | severity | fires when | threshold (registry `validation`) |
|---|---|---|---|
| `fk_ee_below_table` | warning | EE point below the table by more than the margin | 3 cm |
| `fk_ee_near_table` | info | EE below the table, within the margin | |
| `fk_ee_speed_spike` | warning | EE moves faster than the max between frames | ALOHA 1.6 m/s, SO-100 0.75 m/s (2× clean max) |
| `fk_model_joint_range` | warning | any qpos outside the model's own `jnt_range` + tolerance | 0.035 rad; grippers 5% of travel |
| `fk_penetration` | warning | robot geometry overlaps table/floor, itself, or the other arm by more than the max | 3 cm |
| `fk_shallow_contact` | info | overlap between 5 mm and the max | |

Contacts come from `mj_collision` on the robot's collision geoms. Two fingers of the same gripper
touching is expected (that's what closing means) and is never reported.

**Why 3 cm for table margin and penetration?** The SO-100 shoulder/elbow offsets are known only to
about ±4° (docs/REGISTRY.md). Over a reach of about 0.3 m that's about ±2 cm of fingertip height. In
clean data the SO-100 jaw overlaps the table by up to 1.6 cm while picking cubes, and the fingertip
point dips 5 mm below it. 3 cm sits above that uncertainty; shallower contacts stay visible as `info`.
ALOHA never comes within 3.8 cm of the table and has no contacts at all, so the same value is
conservative there.

## Results on the real data

- **0 of 100 episodes flagged by FK.** No end-effector below the margin, no speed spikes, no arm
  passing through the table, itself or the other arm.
- Info only: 41 SO-100 episodes have a shallow jaw-table overlap (5–16 mm) and 11 have the fingertip
  point slightly below the table, consistent with picking a cube off the table plus calibration
  error. ALOHA has none.
- End-effector paths (`rdp plot` → `assets/ee_paths.png`) are consistent across episodes: SO-100
  always picks near (0, −0.25) m and places near (0.12, −0.10) m. ALOHA's two arms stay on their
  own sides and never come closer than 3.8 cm to the table. Consistent, sensible paths are further (qualitative) evidence
  that the registry's units, signs and offsets are right.

## What FK can and can't tell you (sensitivity study)

`scripts/fk_evidence.py` deliberately breaks one joint's registry mapping at a time (sign flipped,
offset ±30°) and counts how often the checks notice, over 10 real episodes per robot:

- **Caught:** errors that drive the hand down, into or below the table, or past a joint limit:
  shoulder sign flips and +30° shoulder/elbow offsets on both robots, the SO-100 elbow sign flip
  (9/10), and several SO-100 cases. In many of these the joint-limit check sees **nothing** and only
  FK notices.
- **Not caught:** errors that move the arm sideways or upward, or only rotate the wrist (waist/pan
  sign flips, wrist rotations, −30° shoulder offsets on ALOHA). The arm ends up somewhere else
  that is still physically possible.

So FK replay is a **plausibility** check, not an accuracy check. The datasets record joint angles
but not where the gripper actually was, so FK can show that a motion is impossible, but not that a
possible motion is the *wrong* one. Catching those needs ground truth: camera frames (compare the
replay with the video), motion capture, or a recorded end-effector pose. Other limits:

- The ALOHA model is ALOHA 2; the data comes from the original static ALOHA. Same joint layout,
  but link lengths may differ by a few cm.
- The scene has no task objects (cups, cubes), so contact checks only cover robot vs table and robot
  vs robot.
- SO-100 pan and wrist-roll signs are unverified (docs/REGISTRY.md); a mirrored pan would mirror every
  path left/right without changing any check result.

## Commands

```powershell
rdp validate --stage fk                # FK checks only (all = raw + converted + fk)
rdp replay aloha:000039 --speed 0.5    # interactive viewer, prints the episode's findings first
rdp render so100:000000                # GIF -> assets/so100_000000.gif
rdp plot                               # assets/ee_paths.png
python scripts/fk_evidence.py          # docs/FK_EVIDENCE.md
python scripts/make_review_checklist.py
```
