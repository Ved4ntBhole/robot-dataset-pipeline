"""Command-line interface: `rdp <command>`. Each pipeline phase adds a command here."""

from __future__ import annotations

import typer

from rdp import download as dl
from rdp.registry import check_against_model, load_registry, registry_hash

app = typer.Typer(help="Cross-embodiment robot dataset pipeline.", no_args_is_help=True)


@app.command()
def registry() -> None:
    """Validate every registry file, cross-check it against its MuJoCo model, and print a summary."""
    regs = load_registry()  # raises with a clear message if any YAML breaks the schema
    failed = False
    for emb in regs.values():
        typer.echo(
            f"[{emb.id}] {emb.display_name}: arms={emb.num_arms} dof={emb.dof} "
            f"state_dim={emb.state_dim} action_dim={emb.action_dim} rate={emb.control_rate_hz:g} Hz"
        )
        for j in emb.joints:
            target = j.mjcf_joint or ",".join(j.gripper.mjcf_joints)
            flag = "" if j.mapping_verified else "   <-- mapping not verified"
            typer.echo(
                f"   {j.index:2d} {j.name:20s} {j.type:8s} src={j.source_unit:10s} "
                f"limits=({j.limits[0]:+.3f},{j.limits[1]:+.3f}) sign={j.sign:+d} "
                f"offset={j.offset_rad:+.4f} -> {target}{flag}"
            )
        if not emb.model_path.exists():
            typer.echo(f"   ! MuJoCo model not found at {emb.model_path} (see README: get Menagerie)")
            failed = True
            continue
        problems = check_against_model(emb)
        for p in problems:
            typer.echo(f"   ! {p}")
        failed |= bool(problems)
        typer.echo("   model cross-check: " + ("FAILED" if problems else "ok"))
    typer.echo(f"registry sha256: {registry_hash()}")
    raise typer.Exit(code=1 if failed else 0)


@app.command()
def download() -> None:
    """Download each registry dataset (pinned revision, no videos) and check info.json against the registry."""
    failed = False
    for emb in load_registry().values():
        typer.echo(f"[{emb.id}] downloading {emb.source.repo_id}@{emb.source.revision[:8]} ...")
        path = dl.download(emb)
        problems = dl.check_info_against_registry(emb, dl.read_info(path))
        for p in problems:
            typer.echo(f"   ! {p}")
        failed |= bool(problems)
        typer.echo(f"   -> {path}  info.json check: " + ("FAILED" if problems else "ok"))
    raise typer.Exit(code=1 if failed else 0)


@app.command()
def convert(
    max_episodes: int = typer.Option(None, help="Convert only the first N episodes per dataset (default: all)."),
) -> None:
    """Convert raw datasets to the unified schema: radians/0..1 gripper, 30 Hz, padded to 14 with masks."""
    from rdp.convert import TARGET_HZ, convert_dataset, read_unified

    for emb in load_registry().values():
        out, logs = convert_dataset(emb, dl.raw_path(emb), max_episodes=max_episodes)
        done = [lg for lg in logs if lg.status == "converted"]
        skipped = [lg for lg in logs if lg.status != "converted"]
        df = read_unified(out)
        typer.echo(
            f"[{emb.id}] {len(done)} episodes converted, {len(skipped)} skipped; "
            f"{sum(lg.n_source_frames for lg in logs)} source frames @ {emb.control_rate_hz:g} Hz -> "
            f"{len(df)} frames @ {TARGET_HZ:g} Hz; duplicates dropped: "
            f"{sum(lg.duplicate_timestamps_dropped for lg in logs)}, frames across gaps: "
            f"{sum(lg.frames_across_gap for lg in logs)}"
        )
        for lg in skipped:
            typer.echo(f"   skipped episode {lg.source_episode_index}: {lg.reason}")
        typer.echo(f"   -> {out}")


@app.command()
def validate(
    stage: str = typer.Option("both", help="raw, converted, or both"),
    max_episodes: int = typer.Option(None, help="Validate only the first N raw episodes per dataset."),
    out: str = typer.Option("data/reports", help="Output folder for reports."),
) -> None:
    """Run all quality checks; write per-episode JSON/CSV reports and a summary (md + html)."""
    from pathlib import Path

    from rdp.convert import UNIFIED_DIR, read_unified
    from rdp.lerobot_io import load_raw_frames
    from rdp.registry import REPO_ROOT
    from rdp.report import write_dataset_report, write_summary
    from rdp.validate import validate_converted, validate_raw

    if stage not in ("raw", "converted", "both"):
        raise typer.BadParameter("stage must be raw, converted or both")
    out_dir = Path(out) if Path(out).is_absolute() else REPO_ROOT / out
    regs = load_registry()
    reports = []
    for emb in regs.values():
        if stage in ("raw", "both"):
            reports.append(validate_raw(emb, load_raw_frames(dl.raw_path(emb)), max_episodes))
        if stage in ("converted", "both"):
            reports.append(validate_converted(emb, read_unified(UNIFIED_DIR / f"{emb.id}.parquet")))
    for rep in reports:
        write_dataset_report(rep, out_dir)
        checks = ", ".join(f"{c}={n}" for c, n in sorted(rep.episodes_by_check().items())) or "none"
        typer.echo(f"[{rep.stage:9s} {rep.embodiment_id:5s}] flagged {rep.n_flagged} of {len(rep.episodes)} episodes; "
                   f"episodes per check: {checks}")
    write_summary(reports, out_dir, {k: e.validation.model_dump() for k, e in regs.items()})
    typer.echo(f"reports -> {out_dir} (summary.md, summary.html)")


if __name__ == "__main__":
    app()
