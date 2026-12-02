# Unified dataset schema

Produced by `rdp convert` (code: `src/rdp/convert.py`). One Parquet file per embodiment,
`data/unified/<embodiment_id>.parquet`, all with the same columns. Concatenate them to train
across embodiments. One row = one frame at **30 Hz**.

## Columns

| Column | Arrow type | Units | Meaning |
|---|---|---|---|
| `source_dataset` | string | | Hub repo id the frame came from, e.g. `lerobot/aloha_static_coffee` |
| `embodiment_id` | string | | Registry id: `aloha` or `so100`. Look up joint meanings in `registry/<id>.yaml` |
| `episode_id` | string | | Unique across datasets: `<embodiment_id>:<source episode, 6 digits>`, e.g. `so100:000007` |
| `source_episode_index` | int64 | | `episode_index` in the source dataset |
| `frame_index` | int64 | | 0, 1, 2, … within the episode, on the 30 Hz grid |
| `t` | float64 | seconds | Time since the episode's first frame. Exactly `frame_index / 30` |
| `source_frame_index` | int64 | | Nearest source frame (source `frame_index`), for tracing back to raw data and video |
| `source_gap` | bool | | True if this frame was interpolated across a gap in the source (> 1.5 source periods between the two real frames around it) |
| `task` | string | | Natural-language task from the source's `meta/tasks.parquet` |
| `state` | fixed_size_list<float32>[14] | rad / 0..1 | Measured joint positions, zero-padded to 14 |
| `state_mask` | fixed_size_list<bool>[14] | | True where `state` holds a real value |
| `state_dim` | int16 | | Number of real values (14 for ALOHA, 6 for SO-100) |
| `action` | fixed_size_list<float32>[14] | rad / 0..1 | Commanded joint positions, zero-padded to 14 |
| `action_mask` | fixed_size_list<bool>[14] | | True where `action` holds a real value |
| `action_dim` | int16 | | Number of real values |

Each file's Parquet footer also stores (key `rdp`, JSON): embodiment id, source repo and revision,
registry SHA-256, target rate, pad size, and the joint name and unit for every index. Read it with
`rdp.convert.read_unified_metadata(path)`.

## Units ("standard units")

- **Revolute joints: radians, in the MuJoCo Menagerie model's joint convention** (its zero position
  and positive direction). Raw degrees are converted, then the registry's `sign`/`offset_rad` is
  applied. So `state[:dim]` can be copied straight into the model's joint positions.
- **Grippers: 0 = fully closed, 1 = fully open.** ALOHA is already recorded this way. SO-100's
  degrees are divided by 100.27° (the model's mechanical limit). Values are **not clipped**:
  slightly negative values (a gripper squeezing past "closed") are kept and reported by validation.
- **Time: seconds, float64.** Source timestamps are float32 (about 2 µs precision at 20 s); float64
  avoids building up more error.

## Vector layout

Index `i` of `state`/`action` is joint `i` of that embodiment's registry entry:

| idx | ALOHA | SO-100 |
|---:|---|---|
| 0–5 | left waist, shoulder, elbow, forearm_roll, wrist_angle, wrist_rotate | shoulder_pan, shoulder_lift, elbow_flex, wrist_flex, wrist_roll, gripper |
| 6 | left gripper | padding (0, mask False) |
| 7–12 | right waist … wrist_rotate | padding |
| 13 | right gripper | padding |

The positions are embodiment-specific: index 5 is a wrist rotation for ALOHA and the gripper for
SO-100. The mask says which entries are real, and `embodiment_id` plus the registry say what
each one means.

## Design choices and trade-offs

**Why pad to a fixed size with masks?** A cross-embodiment model sees robots with different numbers
of joints. Padding everything to the largest size (14) gives one tensor shape, so batches can mix
robots without special cases. The mask stops padded zeros from being read as "joint at 0 rad", for
example by excluding them from the loss or normalisation statistics. The alternatives are separate
heads per robot (no shared shape at all) or mapping every robot onto a shared semantic layout
("left arm joint 1", …). The semantic layout is attractive but forces a judgement about which joints
correspond across very different arms. Padding + masks is the common, simple baseline.

**Why 30 Hz?** It's the slower of the two source rates. ALOHA is downsampled; SO-100 keeps every
original frame. Upsampling SO-100 to 50 Hz would only add interpolated frames, which look like data
but carry no new information. `scripts/resampling_evidence.py` shows that at most 0.9% of any
ALOHA joint's signal power is above 15 Hz (the 30 Hz Nyquist limit). Interpolating the 30 Hz output
back to 50 Hz loses at most 0.94°.

**Why linear interpolation?** Joint positions change smoothly over 20–33 ms. A straight line
between neighbours is accurate, and unlike splines it never overshoots, so it can't create values
beyond what was recorded. Grippers use the same method because both datasets record gripper
*position*, which is continuous. Nearest-neighbour would suit a binary open/close command.

**Why the model's joint convention as the standard?** It gives "zero" a concrete physical meaning
(the model's pose), and replay in MuJoCo becomes a direct copy. The cost is that the canonical
values depend on the Menagerie model version. That's why the registry pins the Menagerie commit
and the snapshot manifest records the registry hash.

**What gets skipped or changed during conversion** (logged per episode in
`data/unified/<id>_conversion_log.json`):
- exact duplicate timestamps: the later copy is dropped (two values at one instant can't be interpolated);
- time going backwards: the episode is skipped (it isn't safe to guess which value is wrong);
- fewer than 2 frames: skipped;
- gaps: interpolated across, but the affected output frames get `source_gap = True`.
