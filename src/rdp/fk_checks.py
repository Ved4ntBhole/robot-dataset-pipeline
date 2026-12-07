"""Physical-plausibility checks from replaying converted episodes through the MuJoCo model.

Findings use the same format, severities and reports as rdp.validate (stage "fk"):

  fk_ee_below_table     warning  end-effector point more than `ee_below_table_margin_m` below the table
  fk_ee_near_table      info     end-effector point below the table, but within that margin
  fk_ee_speed_spike     warning  end-effector moves faster than `max_ee_speed_m_s` between two frames
  fk_model_joint_range  warning  a qpos value outside the MJCF jnt_range by more than the limit tolerance
  fk_penetration        warning  robot geometry overlaps the table/floor, itself or the other arm by more
                                 than `max_penetration_m` (the arm "passes through" something)
  fk_shallow_contact    info     overlap between 5 mm and `max_penetration_m`

Why both joint checks and FK checks? Joint checks look at one number at a time. FK combines all
joints through the model's geometry, so it catches combinations that are individually fine but
physically impossible together: every joint within its limits, yet the hand under the table. It's
also the check that exposes a wrong sign or offset in the registry. Flip the shoulder's sign and
every joint value is still "valid", but the arm swings down through the table.
"""

from __future__ import annotations

import numpy as np
import pandas as pd

from rdp.kinematics import RobotModel
from rdp.registry import Embodiment
from rdp.validate import (
    DatasetReport,
    EpisodeData,
    Finding,
    _episode_report,
    _run_findings,
    converted_episode,
)

SHALLOW_CONTACT_M = 0.005  # overlaps shallower than 5 mm are mesh/contact-margin noise, not recorded


def fk_episode_checks(rm: RobotModel, ep: EpisodeData, std: np.ndarray) -> tuple[list[Finding], pd.DataFrame]:
    """Replay one converted episode; return findings and its end-effector path."""
    emb, m = rm.emb, rm.model
    th = emb.validation
    table = emb.mujoco.table_height_m
    qpos = rm.to_qpos(std)
    ee = rm.forward_kinematics(qpos)
    out: list[Finding] = []

    for arm, p in ee.items():
        z = p[:, 2]
        deep = z < table - th.ee_below_table_margin_m
        near = (z < table) & ~deep
        out += _run_findings(ep, deep, lambda a, b, arm=arm, msk=deep: Finding(
            "fk_ee_below_table", "warning", ep.episode_id, a, b,
            f"{arm} end-effector {(table - z[msk].min()) * 100:.1f} cm below the table "
            f"(margin {th.ee_below_table_margin_m * 100:g} cm)", "state", arm))
        out += _run_findings(ep, near, lambda a, b, arm=arm, msk=near: Finding(
            "fk_ee_near_table", "info", ep.episode_id, a, b,
            f"{arm} end-effector up to {(table - z[msk].min()) * 1000:.1f} mm below the table (within margin)",
            "state", arm))
        dt = np.diff(ep.t)
        speed = np.full(len(z) - 1, np.nan)
        ok = dt > 0
        speed[ok] = np.linalg.norm(np.diff(p, axis=0)[ok], axis=1) / dt[ok]
        with np.errstate(invalid="ignore"):
            fast = speed > th.max_ee_speed_m_s
        out += _run_findings(ep, np.append(fast, False), lambda a, b, arm=arm, msk=fast: Finding(
            "fk_ee_speed_spike", "warning", ep.episode_id, a, b + 1,
            f"{arm} end-effector speed up to {np.nanmax(speed[msk]):.2f} m/s (limit {th.max_ee_speed_m_s:g})",
            "state", arm))

    # qpos against the model's own joint ranges (independent of what the registry says)
    for jid in range(m.njnt):
        if not m.jnt_limited[jid]:
            continue
        adr = int(m.jnt_qposadr[jid])
        lo, hi = m.jnt_range[jid]
        is_slide = m.jnt_type[jid] == 2
        tol = th.limit_tolerance_gripper * (hi - lo) if is_slide else th.limit_tolerance_rad
        x = qpos[:, adr]
        with np.errstate(invalid="ignore"):
            bad = (x < lo - tol) | (x > hi + tol)
        name = m.joint(jid).name
        out += _run_findings(ep, bad, lambda a, b, name=name, lo=lo, hi=hi: Finding(
            "fk_model_joint_range", "warning", ep.episode_id, a, b,
            f"MJCF joint {name} outside its range [{lo:.3f}, {hi:.3f}]", "state", name))

    # contacts: deepest overlap per frame and kind (gripper fingers touching each other is expected)
    kinds = ("environment", "self", "arm_vs_arm")
    depth = {k: np.zeros(len(qpos)) for k in kinds}
    where = {k: [""] * len(qpos) for k in kinds}
    for i, q in enumerate(qpos):
        if not np.isfinite(q).all():
            continue
        for c in rm.contacts(q):
            k = c["kind"]
            if k in depth and c["depth"] > depth[k][i]:
                depth[k][i] = c["depth"]
                where[k][i] = f"{c['body1']} / {c['body2']}"
    for k in kinds:
        d = depth[k]
        deep = d > th.max_penetration_m
        shallow = (d > SHALLOW_CONTACT_M) & ~deep
        out += _run_findings(ep, deep, lambda a, b, k=k, d=d, msk=deep: Finding(
            "fk_penetration", "warning", ep.episode_id, a, b,
            f"{k} overlap up to {d[msk].max() * 100:.1f} cm ({where[k][int(np.flatnonzero(msk)[d[msk].argmax()])]})"))
        out += _run_findings(ep, shallow, lambda a, b, k=k, d=d, msk=shallow: Finding(
            "fk_shallow_contact", "info", ep.episode_id, a, b,
            f"{k} overlap up to {d[msk].max() * 1000:.0f} mm "
            f"({where[k][int(np.flatnonzero(msk)[d[msk].argmax()])]}), within {th.max_penetration_m * 100:g} cm"))

    rows = [pd.DataFrame({"episode_id": ep.episode_id, "frame_index": ep.frame_index, "t": ep.t, "arm": arm,
                          "x": p[:, 0], "y": p[:, 1], "z": p[:, 2]}) for arm, p in ee.items()]
    return out, pd.concat(rows, ignore_index=True)


def validate_fk(emb: Embodiment, unified: pd.DataFrame) -> tuple[DatasetReport, pd.DataFrame]:
    """Run FK checks on every converted episode. Returns the report and all end-effector paths."""
    rm = RobotModel(emb)
    reports, paths = [], []
    for _, g in unified.groupby("episode_id", sort=True):
        ep = converted_episode(emb, g)
        findings, path = fk_episode_checks(rm, ep, ep.signals["state"].standard)
        reports.append(_episode_report(ep, findings, emb))
        paths.append(path)
    return DatasetReport(emb.id, "fk", emb.source.repo_id, reports), pd.concat(paths, ignore_index=True)
