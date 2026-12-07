"""CLI smoke tests: every command loads and shows help, and `verify` runs end to end.

Added after a syntax error in cli.py passed the whole test suite, because no test imported the CLI.
"""

from __future__ import annotations

import pytest
from typer.testing import CliRunner

from rdp import snapshot as snap
from rdp.cli import app
from rdp.convert import convert_dataset
from rdp.registry import load_registry
from synthetic import clean_raw_episode, write_lerobot_v3

runner = CliRunner()
COMMANDS = ["registry", "download", "convert", "validate", "replay", "render", "plot", "fetch-models",
            "snapshot", "verify"]


@pytest.mark.parametrize("command", COMMANDS)
def test_every_command_shows_help(command):
    result = runner.invoke(app, [command, "--help"])
    assert result.exit_code == 0, result.output
    assert "Usage" in result.output


def test_registry_command():
    if not all(e.model_path.exists() for e in load_registry().values()):
        pytest.skip("MuJoCo Menagerie not checked out")
    result = runner.invoke(app, ["registry"])
    assert result.exit_code == 0, result.output
    assert result.output.count("model cross-check: ok") == 2


def test_verify_command_ok_then_missing_parquet_hint(tmp_path, monkeypatch):
    so100 = load_registry()["so100"]
    raw = write_lerobot_v3(so100, tmp_path / "raw", [clean_raw_episode(so100, 60)])
    convert_dataset(so100, raw, out_dir=tmp_path / "u")
    (tmp_path / "r").mkdir()
    git = {"commit": "a" * 40, "dirty": False, "dirty_files": []}
    summary = {"overall": [], "datasets": []}
    gate = snap.evaluate_gate(summary, git=git, registry_problems=[], stale_data=[])
    snap.create_snapshot(embodiments={"so100": so100}, unified_dir=tmp_path / "u", fk_dir=tmp_path / "f",
                         reports_dir=tmp_path / "r", raw_dirs={"so100": raw}, summary=summary, gate=gate,
                         git=git, out_root=tmp_path / "snaps", version="v1")
    monkeypatch.setattr(snap, "SNAPSHOTS_DIR", tmp_path / "snaps")

    ok = runner.invoke(app, ["verify", "v1"])
    assert ok.exit_code == 0 and "verify: OK" in ok.output, ok.output

    (tmp_path / "snaps" / "v1" / "data" / "so100.parquet").unlink()      # like a fresh git clone
    bad = runner.invoke(app, ["verify", "v1"])
    assert bad.exit_code == 1
    assert "missing: data/so100.parquet" in bad.output and "--reproduce" in bad.output
