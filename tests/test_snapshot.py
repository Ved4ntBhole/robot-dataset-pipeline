"""Snapshot tests: hashing, manifest, verify (tamper detection), immutability, release gate, reproduce."""

from __future__ import annotations

import hashlib
import json

import pandas as pd
import pyarrow as pa
import pyarrow.parquet as pq
import pytest

from rdp import snapshot as snap
from rdp.convert import convert_dataset
from rdp.registry import load_registry
from synthetic import clean_raw_episode, write_lerobot_v3

REG = load_registry()
SO100 = REG["so100"]


def summary(flagged: int = 0, episodes: int = 3, errors: int = 0) -> dict:
    return {"overall": [{"embodiment_id": "so100", "episodes": episodes, "flagged": flagged,
                         "flagged_by_stage": {}, "flagged_episodes": []}],
            "datasets": [{"stage": "converted", "embodiment_id": "so100", "episodes": episodes, "flagged": flagged,
                          "episodes_with_error": errors}]}


CLEAN_GIT = {"commit": "a" * 40, "dirty": False, "dirty_files": []}


@pytest.fixture
def built(tmp_path):
    """A tiny real pipeline output: raw synthetic SO-100 dataset -> unified -> snapshot v1."""
    raw = write_lerobot_v3(SO100, tmp_path / "raw" / "so100",
                           [clean_raw_episode(SO100, 60, episode_index=i, seed=i) for i in range(3)])
    unified = tmp_path / "unified"
    convert_dataset(SO100, raw, out_dir=unified)
    reports = tmp_path / "reports"
    reports.mkdir()
    (reports / "summary.md").write_text("# test\n", encoding="utf-8")
    gate = snap.evaluate_gate(summary(), git=CLEAN_GIT, registry_problems=[], stale_data=[])
    path = snap.create_snapshot(embodiments={"so100": SO100}, unified_dir=unified, fk_dir=tmp_path / "nofk",
                                reports_dir=reports, raw_dirs={"so100": raw}, summary=summary(), gate=gate,
                                git=CLEAN_GIT, out_root=tmp_path / "snapshots")
    return path, raw


# ---------------------------------------------------------------- hashing

def test_sha256_file_matches_known_value(tmp_path):
    f = tmp_path / "abc.txt"
    f.write_bytes(b"abc")
    assert snap.sha256_file(f) == hashlib.sha256(b"abc").hexdigest() == \
        "ba7816bf8f01cfea414140de5dae2223b00361a396177a9cb410ff61f20015ad"


def test_content_hash_ignores_file_encoding_but_not_values(tmp_path):
    t = pa.table({"a": [1, 2, 3], "b": [0.5, 1.5, 2.5]})
    pq.write_table(t, tmp_path / "x.parquet", compression="snappy")
    pq.write_table(t.replace_schema_metadata({"note": "different footer"}), tmp_path / "y.parquet", compression="gzip")
    pq.write_table(pa.table({"a": [1, 2, 3], "b": [0.5, 1.5, 2.6]}), tmp_path / "z.parquet")
    assert snap.sha256_file(tmp_path / "x.parquet") != snap.sha256_file(tmp_path / "y.parquet")
    assert snap.content_sha256(tmp_path / "x.parquet") == snap.content_sha256(tmp_path / "y.parquet")
    assert snap.content_sha256(tmp_path / "x.parquet") != snap.content_sha256(tmp_path / "z.parquet")


# ---------------------------------------------------------------- manifest + verify

def test_manifest_contents(built):
    path, _ = built
    m = snap.load_manifest(path)
    assert m["snapshot"] == "v1" and m["status"] == "released"
    assert m["sources"]["so100"]["revision"] == SO100.source.revision
    assert "data/chunk-000/file-000.parquet" in m["sources"]["so100"]["raw_files"]
    assert m["counts"]["so100"] == {"episodes": 3, "rows": 180, "source_frames": 180, "skipped_episodes": []}
    assert set(m["files"]) >= {"data/so100.parquet", "data/so100_conversion_log.json", "reports/summary.md"}
    assert "content_sha256" in m["files"]["data/so100.parquet"]
    assert len(m["registry"]["sha256"]) == 64 and m["code"]["commit"] == "a" * 40
    assert m["gate"]["passed"] is True


def test_verify_passes_on_untouched_snapshot(built):
    assert snap.verify(built[0]) == []


def test_verify_detects_changed_file(built):
    path, _ = built
    f = path / "data" / "so100_conversion_log.json"
    f.write_text(f.read_text(encoding="utf-8").replace('"converted"', '"CONVERTED"', 1), encoding="utf-8")
    assert snap.verify(path) == ["changed: data/so100_conversion_log.json"]


def test_verify_detects_missing_and_extra_files(built):
    path, _ = built
    (path / "reports" / "summary.md").unlink()
    (path / "data" / "sneaky.csv").write_text("x", encoding="utf-8")
    assert snap.verify(path) == ["missing: reports/summary.md", "unexpected extra file: data/sneaky.csv"]


def test_verify_detects_edited_manifest(built):
    path, _ = built
    m = json.loads((path / snap.MANIFEST).read_text(encoding="utf-8"))
    m["status"] = "released"
    m["counts"]["so100"]["rows"] = 999
    (path / snap.MANIFEST).write_text(json.dumps(m), encoding="utf-8")
    assert any("manifest.json changed" in p for p in snap.verify(path))


def test_snapshots_are_immutable_and_numbered(built, tmp_path):
    path, _ = built
    assert snap.next_version(path.parent) == "v2"
    with pytest.raises(FileExistsError):
        snap.create_snapshot(embodiments={}, unified_dir=tmp_path, fk_dir=tmp_path, reports_dir=tmp_path,
                             raw_dirs={}, summary=summary(), gate=[], git=CLEAN_GIT, out_root=path.parent, version="v1")
    assert not any(p.name.startswith("_building_") for p in path.parent.iterdir())


# ---------------------------------------------------------------- gate

def rules(**kw) -> dict[str, bool]:
    args = dict(git=CLEAN_GIT, registry_problems=[], stale_data=[])
    s = kw.pop("summary", summary())
    args.update(kw)
    return {r.rule: r.passed for r in snap.evaluate_gate(s, **args)}


def test_gate_passes_clean():
    assert all(rules().values())


def test_gate_allows_a_few_flagged_episodes_but_not_many():
    assert rules(summary=summary(flagged=1, episodes=50))["flagged_fraction"]          # 2%
    assert not rules(summary=summary(flagged=10, episodes=50))["flagged_fraction"]     # 20%: systematic problem


def test_gate_blocks_errors_stale_data_registry_problems_and_dirty_code():
    assert not rules(summary=summary(errors=1))["no_errors_in_released_data"]
    assert not rules(stale_data=["so100: made with old registry"])["data_matches_registry"]
    assert not rules(registry_problems=["MJCF has no joint 'X'"])["registry_consistent"]
    assert not rules(git={"commit": "b" * 40, "dirty": True, "dirty_files": ["src/rdp/convert.py"]})["code_committed"]


def test_rejected_snapshot_is_marked_rejected(tmp_path):
    raw = write_lerobot_v3(SO100, tmp_path / "raw", [clean_raw_episode(SO100, 60)])
    convert_dataset(SO100, raw, out_dir=tmp_path / "u")
    (tmp_path / "r").mkdir()
    gate = snap.evaluate_gate(summary(errors=1), git=CLEAN_GIT, registry_problems=[], stale_data=[])
    path = snap.create_snapshot(embodiments={"so100": SO100}, unified_dir=tmp_path / "u", fk_dir=tmp_path / "f",
                                reports_dir=tmp_path / "r", raw_dirs={"so100": raw}, summary=summary(errors=1),
                                gate=gate, git=CLEAN_GIT, out_root=tmp_path / "s")
    m = snap.load_manifest(path)
    assert m["status"] == "rejected" and not m["gate"]["passed"]


# ---------------------------------------------------------------- reproduce

def test_reproduce_matches_then_detects_changed_raw_data(built, monkeypatch):
    path, raw = built
    monkeypatch.setattr(snap, "git_state", lambda: CLEAN_GIT)
    assert [p for p in snap.reproduce(path, {"so100": SO100}, {"so100": raw}) if not p.startswith("note:")] == []

    f = raw / "data" / "chunk-000" / "file-000.parquet"
    df = pd.read_parquet(f)
    vec = [v.copy() for v in df["observation.state"]]
    vec[5][0] += 1.0                                       # one raw value changes by 1 degree
    df["observation.state"] = vec
    df.to_parquet(f)
    problems = snap.reproduce(path, {"so100": SO100}, {"so100": raw})
    assert any("raw file differs" in p for p in problems)
    assert any("re-converted data differs" in p for p in problems)


# ---------------------------------------------------------------- git state (code_committed rule)

def test_git_state_dirty_rules(tmp_path):
    import subprocess

    def git(*a):
        subprocess.run(["git", *a], cwd=tmp_path, check=True, capture_output=True)
    git("init", "-q")
    git("config", "user.email", "test@example.com")
    git("config", "user.name", "test")
    (tmp_path / "src").mkdir()
    (tmp_path / "src" / "a.py").write_text("x = 1\n", encoding="utf-8")
    git("add", "-A")
    git("commit", "-q", "-m", "init")
    assert snap.git_state(tmp_path)["dirty"] is False

    (tmp_path / "notes.txt").write_text("my notes", encoding="utf-8")       # stray untracked file: fine
    (tmp_path / "data").mkdir()
    (tmp_path / "data" / "x.parquet").write_text("big", encoding="utf-8")   # data/ never counts
    assert snap.git_state(tmp_path)["dirty"] is False

    (tmp_path / "src" / "new_check.py").write_text("y = 2\n", encoding="utf-8")  # untracked code: blocks
    s = snap.git_state(tmp_path)
    assert s["dirty"] and s["dirty_files"] == ["src/new_check.py"]

    (tmp_path / "src" / "new_check.py").unlink()
    (tmp_path / "src" / "a.py").write_text("x = 2\n", encoding="utf-8")      # modified tracked file: blocks
    assert snap.git_state(tmp_path)["dirty_files"] == ["src/a.py"]
