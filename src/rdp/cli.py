"""Command-line interface: `rdp <command>`. Each pipeline phase adds a command here."""

from __future__ import annotations

import typer

from rdp import download as dl
from rdp.registry import REPO_ROOT, check_against_model, load_registry, registry_hash

FK_DIR = REPO_ROOT / "data" / "fk"  # end-effector paths from replay (used by `rdp plot`)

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
    stage: str = typer.Option("all", help="raw, converted, fk, or all"),
    max_episodes: int = typer.Option(None, help="Validate only the first N raw episodes per dataset."),
    out: str = typer.Option("data/reports", help="Output folder for reports."),
) -> None:
    """Run quality checks (raw, converted, and MuJoCo FK replay); write per-episode reports and a summary."""
    from pathlib import Path

    from rdp.convert import UNIFIED_DIR, read_unified
    from rdp.lerobot_io import load_raw_frames
    from rdp.report import write_dataset_report, write_summary
    from rdp.fk_checks import validate_fk
    from rdp.validate import validate_converted, validate_raw

    if stage not in ("raw", "converted", "fk", "all"):
        raise typer.BadParameter("stage must be raw, converted, fk or all")
    out_dir = Path(out) if Path(out).is_absolute() else REPO_ROOT / out
    regs = load_registry()
    reports = []
    for emb in regs.values():
        if stage in ("raw", "all"):
            reports.append(validate_raw(emb, load_raw_frames(dl.raw_path(emb)), max_episodes))
        if stage in ("converted", "fk", "all"):
            unified = read_unified(UNIFIED_DIR / f"{emb.id}.parquet")
        if stage in ("converted", "all"):
            reports.append(validate_converted(emb, unified))
        if stage in ("fk", "all"):
            rep, paths = validate_fk(emb, unified)
            reports.append(rep)
            FK_DIR.mkdir(parents=True, exist_ok=True)
            paths.to_parquet(FK_DIR / f"{emb.id}_ee_paths.parquet", index=False)
    for rep in reports:
        write_dataset_report(rep, out_dir)
        checks = ", ".join(f"{c}={n}" for c, n in sorted(rep.episodes_by_check().items())) or "none"
        typer.echo(f"[{rep.stage:9s} {rep.embodiment_id:5s}] flagged {rep.n_flagged} of {len(rep.episodes)} episodes; "
                   f"episodes per check: {checks}")
    write_summary(reports, out_dir, {k: e.validation.model_dump() for k, e in regs.items()})
    typer.echo(f"reports -> {out_dir} (summary.md, summary.html)")


def _emb_for(episode_id: str, embodiment: str | None):
    regs = load_registry()
    emb_id = embodiment or (episode_id.split(":")[0] if ":" in episode_id else None)
    if emb_id not in regs:
        raise typer.BadParameter("give a full episode id like so100:000031, or --embodiment")
    return regs[emb_id]


@app.command()
def replay(
    episode_id: str = typer.Argument(..., help="e.g. aloha:000039"),
    embodiment: str = typer.Option(None, help="needed only if episode_id is a bare number"),
    speed: float = typer.Option(1.0, help="playback speed (0.5 = half speed)"),
    once: bool = typer.Option(False, help="play once instead of looping"),
) -> None:
    """Open the MuJoCo viewer and replay one converted episode (close the window to stop)."""
    from rdp.replay import episode_findings, play_in_viewer

    emb = _emb_for(episode_id, embodiment)
    eid = episode_id if ":" in episode_id else f"{emb.id}:{int(episode_id):06d}"
    findings = episode_findings(emb, eid)
    typer.echo(f"{eid}: " + (f"{len(findings)} warning/error finding(s):" if findings else "no warnings or errors"))
    for line in findings:
        typer.echo(f"   {line}")
    typer.echo("frame numbers above are source frames for [raw], 30 Hz frames for [converted]/[fk] (t = frame / 30 s)")
    play_in_viewer(emb, eid, speed=speed, loop=not once)


@app.command()
def render(
    episode_id: str = typer.Argument(..., help="e.g. so100:000000"),
    out: str = typer.Option(None, help="output .gif (default assets/<episode>.gif)"),
    embodiment: str = typer.Option(None),
    fps: int = typer.Option(15),
    width: int = typer.Option(480),
    height: int = typer.Option(360),
    max_seconds: float = typer.Option(None, help="only render the first N seconds"),
) -> None:
    """Render one episode headlessly to an animated GIF."""
    from pathlib import Path

    from rdp.replay import render_gif

    emb = _emb_for(episode_id, embodiment)
    eid = episode_id if ":" in episode_id else f"{emb.id}:{int(episode_id):06d}"
    path = Path(out) if out else REPO_ROOT / "assets" / f"{eid.replace(':', '_')}.gif"
    typer.echo(f"wrote {render_gif(emb, eid, path, fps, width, height, max_seconds)}")


@app.command()
def plot(n_episodes: int = typer.Option(10, help="episodes per embodiment to draw")) -> None:
    """Plot end-effector paths (needs `rdp validate` to have run the fk stage) -> assets/ee_paths.png."""
    import pandas as pd

    from rdp.replay import plot_ee_paths

    regs = load_registry()
    paths = {}
    for e in regs:
        f = FK_DIR / f"{e}_ee_paths.parquet"
        if not f.exists():
            raise typer.BadParameter(f"{f} missing: run `rdp validate` first")
        paths[e] = pd.read_parquet(f)
    out = plot_ee_paths(paths, REPO_ROOT / "assets" / "ee_paths.png", n_episodes,
                        {e: emb.mujoco.table_height_m for e, emb in regs.items()})
    typer.echo(f"wrote {out}")


MENAGERIE_URL = "https://github.com/google-deepmind/mujoco_menagerie.git"


@app.command("fetch-models")
def fetch_models() -> None:
    """Sparse-clone the MuJoCo Menagerie folders the registry uses, at the pinned commit (needs git)."""
    import subprocess

    regs = load_registry()
    commits = {e.mujoco.menagerie_commit for e in regs.values()}
    if len(commits) != 1:
        raise typer.BadParameter("registry entries pin different Menagerie commits")
    commit = commits.pop()
    folders = sorted({e.mujoco.model_path.split("/")[2] for e in regs.values()})  # third_party/mujoco_menagerie/<folder>/...
    dest = REPO_ROOT / "third_party" / "mujoco_menagerie"

    def git(*args: str) -> None:
        subprocess.run(["git", *args], check=True, cwd=dest if dest.exists() else REPO_ROOT)

    if not dest.exists():
        dest.parent.mkdir(parents=True, exist_ok=True)
        git("clone", "--filter=blob:none", "--no-checkout", MENAGERIE_URL, str(dest))
    git("sparse-checkout", "set", "--cone", *folders)
    git("fetch", "--quiet", "origin", commit)
    git("checkout", "--quiet", commit)
    typer.echo(f"Menagerie {commit[:8]} checked out with {', '.join(folders)} -> {dest}")


if __name__ == "__main__":
    app()
