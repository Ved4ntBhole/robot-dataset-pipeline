"""Write validation results as files people (and the snapshot manifest) can read.

Per dataset and stage (<out>/<stage>/<embodiment>/):
  episodes.json  - one object per episode: metrics, flagged, and every finding
  episodes.csv   - one row per episode (easy to sort in a spreadsheet)
  findings.csv   - one row per finding
Across everything (<out>/):
  summary.json, summary.md, summary.html - counts by check, flagged episodes, thresholds used
"""

from __future__ import annotations

import html
import json
from dataclasses import asdict
from pathlib import Path

import pandas as pd

from rdp import validate as V
from rdp.validate import DatasetReport

CHECK_DESCRIPTIONS = {
    "nan_inf": "NaN or infinite value",
    "missing_frames": "hole in frame_index",
    "timestamp_gap": f"gap > {V.GAP_FACTOR}x the frame period",
    "timestamp_duplicate": "two frames with the same timestamp",
    "timestamp_backwards": "time goes backwards",
    "fps_mismatch": f"measured rate differs from registry by > {V.FPS_TOLERANCE:.0%}",
    "out_of_limits": "joint past its registry limit by more than the tolerance",
    "out_of_limits_within_tolerance": "joint past its limit, but within tolerance",
    "unit_mismatch": "value impossible in declared unit, or range ~57x off",
    "velocity_spike": "joint speed above registry maximum",
    "accel_spike": "joint acceleration above registry maximum",
    "frozen_joint": "joint never changes during the episode",
    "too_short": f"episode shorter than {V.MIN_DURATION_S:g} s",
    "schema": "padding / mask / dim inconsistent (converted only)",
    "interpolated_across_gap": "converted frames interpolated across a source gap",
    "fk_ee_below_table": "end-effector below the table by more than the margin (FK)",
    "fk_ee_near_table": "end-effector slightly below the table, within margin (FK)",
    "fk_ee_speed_spike": "end-effector speed above registry maximum (FK)",
    "fk_model_joint_range": "qpos outside the MuJoCo model's joint range (FK)",
    "fk_penetration": "robot overlaps table, itself or the other arm beyond the limit (FK)",
    "fk_shallow_contact": "robot overlap of 5 mm up to the limit (FK)",
}

STAGES = ("raw", "converted", "fk")


def write_dataset_report(rep: DatasetReport, out_dir: Path) -> Path:
    d = Path(out_dir) / rep.stage / rep.embodiment_id
    d.mkdir(parents=True, exist_ok=True)
    with open(d / "episodes.json", "w", encoding="utf-8", newline="\n") as f:
        json.dump({"embodiment_id": rep.embodiment_id, "stage": rep.stage, "source_dataset": rep.source_dataset,
                   "episodes": [e.to_dict() for e in rep.episodes]}, f, indent=1)
    rows = []
    for e in rep.episodes:
        c = pd.Series([x.severity for x in e.findings], dtype=object).value_counts()
        rows.append({"episode_id": e.episode_id, "n_frames": e.n_frames, "duration_s": round(e.duration_s, 3),
                     "measured_hz": round(e.measured_hz, 3), "max_joint_speed_rad_s": round(e.max_joint_speed_rad_s, 3),
                     "n_error": int(c.get("error", 0)), "n_warning": int(c.get("warning", 0)), "n_info": int(c.get("info", 0)),
                     "flagged": e.flagged, "checks": ";".join(sorted({x.check for x in e.findings}))})
    pd.DataFrame(rows).to_csv(d / "episodes.csv", index=False, lineterminator="\n")
    cols = ["episode_id", "check", "severity", "frame_start", "frame_end", "signal", "joint", "message"]
    pd.DataFrame([asdict(f) for e in rep.episodes for f in e.findings], columns=cols).to_csv(
        d / "findings.csv", index=False, lineterminator="\n")
    return d


def overall(reports: list[DatasetReport]) -> list[dict]:
    """Per embodiment: episodes flagged in ANY stage (an episode is counted once)."""
    out = []
    for emb_id in dict.fromkeys(r.embodiment_id for r in reports):
        reps = [r for r in reports if r.embodiment_id == emb_id]
        episodes = sorted({e.episode_id for r in reps for e in r.episodes})
        by_stage = {r.stage: {e.episode_id for e in r.episodes if e.flagged} for r in reps}
        flagged = sorted(set().union(*by_stage.values()))
        out.append({"embodiment_id": emb_id, "episodes": len(episodes), "flagged": len(flagged),
                    "flagged_by_stage": {k: len(v) for k, v in by_stage.items()},
                    "flagged_episodes": flagged})
    return out


def summarize(reports: list[DatasetReport]) -> dict:
    out = {"flag_severity": V.FLAG_SEVERITY, "overall": overall(reports), "datasets": []}
    for r in reports:
        out["datasets"].append({
            "embodiment_id": r.embodiment_id, "stage": r.stage, "source_dataset": r.source_dataset,
            "episodes": len(r.episodes), "flagged": r.n_flagged,
            "episodes_with_error": sum(e.worst_severity == "error" for e in r.episodes),
            "episodes_by_check": dict(sorted(r.episodes_by_check().items())),
            "findings_by_check": dict(sorted(r.findings_by_check().items())),
            "flagged_episodes": [{"episode_id": e.episode_id, "worst": e.worst_severity,
                                  "checks": sorted({f.check for f in e.findings
                                                    if V.SEVERITY_RANK[f.severity] >= V.SEVERITY_RANK[V.FLAG_SEVERITY]})}
                                 for e in r.episodes if e.flagged],
        })
    return out


def _md(summary: dict, thresholds: dict[str, dict]) -> str:
    lines = ["# Validation summary", "",
             f"An episode is **flagged** if it has at least one finding of severity `{summary['flag_severity']}` or `error`.", "",
             "## Overall (an episode counts once, whichever stage flagged it)", "",
             "| embodiment | episodes | flagged | flagged per stage | flagged episodes |", "|---|---:|---:|---|---|"]
    for o in summary["overall"]:
        per = ", ".join(f"{k} {v}" for k, v in o["flagged_by_stage"].items())
        lines.append(f"| {o['embodiment_id']} | {o['episodes']} | {o['flagged']} | {per} | "
                     f"{', '.join(o['flagged_episodes']) or '-'} |")
    total_e = sum(o["episodes"] for o in summary["overall"])
    total_f = sum(o["flagged"] for o in summary["overall"])
    lines += ["", f"**Total: {total_f} of {total_e} episodes flagged.**", "", "## By stage", "",
              "| stage | embodiment | episodes | flagged | with an error |", "|---|---|---:|---:|---:|"]
    for d in summary["datasets"]:
        lines.append(f"| {d['stage']} | {d['embodiment_id']} | {d['episodes']} | {d['flagged']} | {d['episodes_with_error']} |")
    for stage in STAGES:
        ds = [d for d in summary["datasets"] if d["stage"] == stage]
        if not ds:
            continue
        title = {"raw": "Raw data", "converted": "Converted data", "fk": "MuJoCo FK replay"}[stage]
        lines += ["", f"## {title}: episodes affected per check", "",
                  "| check | meaning | " + " | ".join(d["embodiment_id"] for d in ds) + " |",
                  "|---|---|" + "---:|" * len(ds)]
        checks = sorted({c for d in ds for c in d["episodes_by_check"]})
        for c in checks:
            lines.append(f"| `{c}` | {CHECK_DESCRIPTIONS.get(c, '')} | " +
                         " | ".join(f"{d['episodes_by_check'].get(c, 0)} ({d['findings_by_check'].get(c, 0)} findings)" for d in ds) + " |")
        if not checks:
            lines.append("| (none) | no findings | " + " | ".join("0" for _ in ds) + " |")
        for d in ds:
            if d["flagged_episodes"]:
                lines += ["", f"Flagged {d['embodiment_id']} episodes ({stage}):", ""]
                lines += [f"- `{e['episode_id']}` ({e['worst']}): {', '.join(e['checks'])}" for e in d["flagged_episodes"]]
    lines += ["", "## Thresholds used", "",
              f"- frame gap: > {V.GAP_FACTOR}x the period; fps tolerance {V.FPS_TOLERANCE:.0%}; minimum duration {V.MIN_DURATION_S:g} s",
              f"- frozen: range < {V.FROZEN_EPS:g}; unit ratio: > {V.UNIT_RATIO:.2f}x or < 1/{V.UNIT_RATIO:.2f} of the dataset median range"
              f" (needs >= {V.MIN_EPISODES_FOR_RATIO} episodes)"]
    for emb_id, t in thresholds.items():
        lines.append(f"- {emb_id}: " + ", ".join(f"{k} = {v}" for k, v in t.items() if k != "provenance"))
    lines.append("- FK contacts: overlaps under 5 mm are ignored; fingers of the same gripper touching is expected")
    lines += ["", "Per-episode details: `<stage>/<embodiment>/episodes.csv`, `findings.csv`, `episodes.json`."]
    return "\n".join(lines) + "\n"


def _html(md_text: str) -> str:
    """A minimal standalone HTML rendering of the Markdown summary (tables, headings, lists)."""
    body, in_table, in_list = [], False, False
    for line in md_text.splitlines():
        if line.startswith("|"):
            cells = [html.escape(c.strip()).replace("`", "") for c in line.strip("|").split("|")]
            if set("".join(cells)) <= set("-: "):
                continue
            if not in_table:
                body.append("<table>")
                in_table = True
                body.append("<tr>" + "".join(f"<th>{c}</th>" for c in cells) + "</tr>")
            else:
                body.append("<tr>" + "".join(f"<td>{c}</td>" for c in cells) + "</tr>")
            continue
        if in_table:
            body.append("</table>")
            in_table = False
        if line.startswith("- "):
            if not in_list:
                body.append("<ul>")
                in_list = True
            body.append(f"<li>{html.escape(line[2:]).replace('`', '')}</li>")
            continue
        if in_list:
            body.append("</ul>")
            in_list = False
        if line.startswith("#"):
            level = len(line) - len(line.lstrip("#"))
            body.append(f"<h{level}>{html.escape(line.lstrip('# '))}</h{level}>")
        elif line.strip():
            body.append(f"<p>{html.escape(line).replace('**', '').replace('`', '')}</p>")
    if in_table:
        body.append("</table>")
    if in_list:
        body.append("</ul>")
    style = ("body{font-family:system-ui,sans-serif;max-width:1000px;margin:2em auto;padding:0 1em;color:#222}"
             "table{border-collapse:collapse;margin:1em 0}td,th{border:1px solid #ccc;padding:4px 8px;text-align:left}"
             "th{background:#f3f3f3}")
    return f"<!DOCTYPE html><html><head><meta charset='utf-8'><title>Validation summary</title><style>{style}</style></head><body>{''.join(body)}</body></html>\n"


def write_summary(reports: list[DatasetReport], out_dir: Path, thresholds: dict[str, dict]) -> dict:
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    summary = summarize(reports)
    summary["thresholds"] = thresholds
    (out_dir / "summary.json").write_text(json.dumps(summary, indent=1), encoding="utf-8", newline="\n")
    md = _md(summary, thresholds)
    (out_dir / "summary.md").write_text(md, encoding="utf-8", newline="\n")
    (out_dir / "summary.html").write_text(_html(md), encoding="utf-8", newline="\n")
    return summary
