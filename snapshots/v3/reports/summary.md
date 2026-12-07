# Validation summary

An episode is **flagged** if it has at least one finding of severity `warning` or `error`.

## Overall (an episode counts once, whichever stage flagged it)

| embodiment | episodes | flagged | flagged per stage | flagged episodes |
|---|---:|---:|---|---|
| aloha | 50 | 1 | raw 1, converted 1, fk 0 | aloha:000039 |
| so100 | 50 | 0 | raw 0, converted 0, fk 0 | - |

**Total: 1 of 100 episodes flagged.**

## By stage

| stage | embodiment | episodes | flagged | with an error |
|---|---|---:|---:|---:|
| raw | aloha | 50 | 1 | 0 |
| converted | aloha | 50 | 1 | 0 |
| fk | aloha | 50 | 0 | 0 |
| raw | so100 | 50 | 0 | 0 |
| converted | so100 | 50 | 0 | 0 |
| fk | so100 | 50 | 0 | 0 |

## Raw data: episodes affected per check

| check | meaning | aloha | so100 |
|---|---|---:|---:|
| `out_of_limits` | joint past its registry limit by more than the tolerance | 1 (1 findings) | 0 (0 findings) |
| `out_of_limits_within_tolerance` | joint past its limit, but within tolerance | 5 (8 findings) | 5 (9 findings) |

Flagged aloha episodes (raw):

- `aloha:000039` (warning): out_of_limits

## Converted data: episodes affected per check

| check | meaning | aloha | so100 |
|---|---|---:|---:|
| `out_of_limits` | joint past its registry limit by more than the tolerance | 1 (1 findings) | 0 (0 findings) |
| `out_of_limits_within_tolerance` | joint past its limit, but within tolerance | 5 (8 findings) | 5 (9 findings) |

Flagged aloha episodes (converted):

- `aloha:000039` (warning): out_of_limits

## MuJoCo FK replay: episodes affected per check

| check | meaning | aloha | so100 |
|---|---|---:|---:|
| `fk_ee_near_table` | end-effector slightly below the table, within margin (FK) | 0 (0 findings) | 11 (13 findings) |
| `fk_shallow_contact` | robot overlap of 5 mm up to the limit (FK) | 0 (0 findings) | 41 (44 findings) |

## Thresholds used

- frame gap: > 1.5x the period; fps tolerance 5%; minimum duration 2 s
- frozen: range < 1e-06; unit ratio: > 7.57x or < 1/7.57 of the dataset median range (needs >= 5 episodes)
- aloha: max_joint_speed_rad_s = 6.0, max_joint_accel_rad_s2 = 200.0, max_gripper_speed_per_s = 10.0, limit_tolerance_rad = 0.035, limit_tolerance_gripper = 0.05, max_ee_speed_m_s = 1.6, ee_below_table_margin_m = 0.03, max_penetration_m = 0.03
- so100: max_joint_speed_rad_s = 6.0, max_joint_accel_rad_s2 = 80.0, max_gripper_speed_per_s = 1.5, limit_tolerance_rad = 0.035, limit_tolerance_gripper = 0.05, max_ee_speed_m_s = 0.75, ee_below_table_margin_m = 0.03, max_penetration_m = 0.03
- FK contacts: overlaps under 5 mm are ignored; fingers of the same gripper touching is expected

Per-episode details: `<stage>/<embodiment>/episodes.csv`, `findings.csv`, `episodes.json`.
