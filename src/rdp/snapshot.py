"""Versioned, verifiable dataset snapshots and the release gate.

A snapshot is an immutable folder snapshots/vN/:
  data/<id>.parquet, data/<id>_conversion_log.json   unified data (copied from data/unified)
  fk/<id>_ee_paths.parquet                           end-effector paths from FK replay
  reports/...                                        validation reports, freshly run on this data
  manifest.json                                      everything needed to trust and reproduce it
  manifest.sha256                                    hash of manifest.json itself

`verify()` recomputes every hash and compares with the manifest: any changed, missing or extra file
fails. Hashes protect against accidental change (a re-run overwriting a file, a partial copy, a
hand edit). They are not a security signature: someone who edits both a file and the manifest
would not be caught.

Two hashes per Parquet file:
  sha256          the exact bytes; changes if the file is rewritten in any way
  content_sha256  the table's values only (Arrow IPC bytes, schema metadata removed); stays the
                  same if the same data is written with a different compression or footer, so
                  `--reproduce` can tell "same data, different file" from "different data".

The release gate (evaluate_gate) decides whether a snapshot is "released" or "rejected"; see
docs/SNAPSHOTS.md for the rules and why each exists.
"""

from __future__ import annotations

import hashlib
import io
import json
import platform
import shutil
import subprocess
import tempfile
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path

import pyarrow as pa
import pyarrow.parquet as pq

import rdp
from rdp.registry import REGISTRY_DIR, REPO_ROOT, Embodiment, registry_hash

SNAPSHOTS_DIR = REPO_ROOT / "snapshots"
MANIFEST = "manifest.json"
MANIFEST_HASH = "manifest.sha256"

# Gate threshold: at most this fraction of an embodiment's episodes may be flagged (warning).
# A few flagged episodes are normal and get listed for review; a systematic problem (a unit or sign
# bug, a broken converter) flags most episodes and must block the release.
MAX_FLAGGED_FRACTION = 0.05


# ---------------------------------------------------------------- hashing

def sha256_file(path: Path, chunk: int = 1 << 20) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        while block := f.read(chunk):
            h.update(block)
    return h.hexdigest()


def content_sha256(parquet_path: Path) -> str:
    """Hash of a Parquet table's values, independent of file encoding and footer metadata."""
    table = pq.read_table(parquet_path).replace_schema_metadata(None).combine_chunks()
    sink = io.BytesIO()
    with pa.ipc.new_stream(sink, table.schema) as writer:
        writer.write_table(table)
    return hashlib.sha256(sink.getvalue()).hexdigest()


def hash_tree(root: Path, exclude: set[str] = frozenset({MANIFEST, MANIFEST_HASH})) -> dict[str, dict]:
    """{relative posix path: {sha256, bytes[, content_sha256]}} for every file under root."""
    out = {}
    for p in sorted(Path(root).rglob("*")):
        if not p.is_file():
            continue
        rel = p.relative_to(root).as_posix()
        if rel in exclude:
            continue
        entry = {"sha256": sha256_file(p), "bytes": p.stat().st_size}
        if p.suffix == ".parquet":
            entry["content_sha256"] = content_sha256(p)
        out[rel] = entry
    return out


# ---------------------------------------------------------------- provenance

# Untracked files here could change the output (new code, config, scripts), so they count as "dirty".
# Untracked files elsewhere (a log, personal notes) can't affect results and don't block a release.
OUTPUT_AFFECTING = ("src/", "registry/", "scripts/", "tests/", "pyproject.toml", "requirements.txt")


def git_state(repo: Path = REPO_ROOT) -> dict:
    """Current commit and whether the code that produces the data differs from it.

    Dirty = any modified/deleted/staged tracked file (outside snapshots/ and data/), or any untracked
    file in an output-affecting location (OUTPUT_AFFECTING).
    """
    def run(*args: str) -> str:
        return subprocess.run(["git", *args], cwd=repo, capture_output=True, text=True, check=True).stdout
    try:
        commit = run("rev-parse", "HEAD").strip()
        status = run("status", "--porcelain", "--untracked-files=all", "--", ".",
                     ":(exclude)snapshots", ":(exclude)data")
    except (subprocess.CalledProcessError, FileNotFoundError):
        return {"commit": None, "dirty": True, "dirty_files": ["(not a git repository)"]}
    files = []
    for line in status.splitlines():
        code, path = line[:2], line[3:]
        if code == "??" and not path.startswith(OUTPUT_AFFECTING):
            continue
        files.append(path)
    return {"commit": commit, "dirty": bool(files), "dirty_files": files}


def environment() -> dict:
    import huggingface_hub
    import mujoco
    import numpy
    import pandas
    return {"python": platform.python_version(), "platform": platform.platform(), "rdp": rdp.__version__,
            "numpy": numpy.__version__, "pandas": pandas.__version__, "pyarrow": pa.__version__,
            "mujoco": mujoco.__version__, "huggingface_hub": huggingface_hub.__version__}


def next_version(root: Path = SNAPSHOTS_DIR) -> str:
    nums = [int(p.name[1:]) for p in Path(root).glob("v*") if p.is_dir() and p.name[1:].isdigit()]
    return f"v{max(nums, default=0) + 1}"


# ---------------------------------------------------------------- gate

@dataclass
class GateRule:
    rule: str
    passed: bool
    detail: str


def evaluate_gate(summary: dict, *, git: dict, registry_problems: list[str],
                  stale_data: list[str], max_flagged_fraction: float = MAX_FLAGGED_FRACTION) -> list[GateRule]:
    """Release rules. All must pass for the snapshot to be "released"."""
    rules = []
    errors = [f"{d['stage']}/{d['embodiment_id']}: {d['episodes_with_error']} episode(s)"
              for d in summary["datasets"] if d["stage"] in ("converted", "fk") and d["episodes_with_error"]]
    rules.append(GateRule("no_errors_in_released_data", not errors,
                          "no error-severity findings in converted or FK checks" if not errors else "; ".join(errors)))
    too_many = []
    for o in summary["overall"]:
        frac = o["flagged"] / o["episodes"] if o["episodes"] else 1.0
        if frac > max_flagged_fraction:
            too_many.append(f"{o['embodiment_id']}: {o['flagged']}/{o['episodes']} = {frac:.0%}")
    rules.append(GateRule("flagged_fraction", not too_many,
                          f"flagged episodes <= {max_flagged_fraction:.0%} per embodiment"
                          + ("" if not too_many else ": " + "; ".join(too_many))))
    rules.append(GateRule("registry_consistent", not registry_problems,
                          "registry matches MuJoCo models and dataset info.json" if not registry_problems
                          else "; ".join(registry_problems)))
    rules.append(GateRule("data_matches_registry", not stale_data,
                          "unified data was converted with the current registry" if not stale_data
                          else "; ".join(stale_data)))
    rules.append(GateRule("code_committed", not git["dirty"] and git["commit"] is not None,
                          f"code at commit {str(git['commit'])[:12]}, no uncommitted changes" if not git["dirty"]
                          else "uncommitted changes: " + ", ".join(git["dirty_files"][:10])))
    return rules


# ---------------------------------------------------------------- create

def create_snapshot(*, embodiments: dict[str, Embodiment], unified_dir: Path, fk_dir: Path, reports_dir: Path,
                    raw_dirs: dict[str, Path], summary: dict, gate: list[GateRule], git: dict,
                    out_root: Path = SNAPSHOTS_DIR, version: str | None = None,
                    registry_dir: Path = REGISTRY_DIR) -> Path:
    """Copy data + reports into snapshots/<version>/ and write the manifest. Never overwrites."""
    version = version or next_version(out_root)
    target = Path(out_root) / version
    if target.exists():
        raise FileExistsError(f"{target} already exists; snapshots are immutable, use a new version")
    # build in a temporary folder next to the target, then rename: rename is atomic on one drive
    Path(out_root).mkdir(parents=True, exist_ok=True)
    tmp = Path(tempfile.mkdtemp(prefix=f"_building_{version}_", dir=out_root))
    try:
        (tmp / "data").mkdir()
        (tmp / "fk").mkdir()
        for e in embodiments:
            for name in (f"{e}.parquet", f"{e}_conversion_log.json"):
                shutil.copy2(Path(unified_dir) / name, tmp / "data" / name)
            ee = Path(fk_dir) / f"{e}_ee_paths.parquet"
            if ee.exists():
                shutil.copy2(ee, tmp / "fk" / ee.name)
        shutil.copytree(reports_dir, tmp / "reports")

        counts = {}
        for e in embodiments:
            t = pq.read_table(tmp / "data" / f"{e}.parquet", columns=["episode_id"])
            log = json.loads((tmp / "data" / f"{e}_conversion_log.json").read_text(encoding="utf-8"))
            counts[e] = {"episodes": len(set(t.column("episode_id").to_pylist())), "rows": t.num_rows,
                         "source_frames": sum(x["n_source_frames"] for x in log),
                         "skipped_episodes": [x["source_episode_index"] for x in log if x["status"] != "converted"]}
        sources = {}
        for e, emb in embodiments.items():
            raw_files = hash_tree(raw_dirs[e], exclude=frozenset()) if Path(raw_dirs[e]).exists() else {}
            raw_files = {k: v for k, v in raw_files.items() if not k.startswith(".cache/")}
            sources[e] = {"repo_id": emb.source.repo_id, "revision": emb.source.revision,
                          "codebase_version": emb.source.codebase_version, "raw_files": raw_files}
        from rdp.convert import PAD_DIM, TARGET_HZ
        released = all(r.passed for r in gate)
        manifest = {
            "snapshot": version,
            "status": "released" if released else "rejected",
            "created_utc": datetime.now(timezone.utc).isoformat(timespec="seconds"),
            "code": git,
            "environment": environment(),
            "sources": sources,
            "registry": {"sha256": registry_hash(registry_dir),
                         "files": {p.name: sha256_file(p) for p in sorted(Path(registry_dir).glob("*.yaml"))}},
            "menagerie_commit": sorted({emb.mujoco.menagerie_commit for emb in embodiments.values()}),
            "conversion": {"target_hz": TARGET_HZ, "pad_dim": PAD_DIM},
            "counts": counts,
            "validation": summary,
            "gate": {"max_flagged_fraction": MAX_FLAGGED_FRACTION, "passed": released,
                     "rules": [r.__dict__ for r in gate]},
            "files": hash_tree(tmp),
        }
        text = json.dumps(manifest, indent=1, sort_keys=False)
        (tmp / MANIFEST).write_text(text, encoding="utf-8", newline="\n")
        (tmp / MANIFEST_HASH).write_text(sha256_file(tmp / MANIFEST) + "  " + MANIFEST + "\n", encoding="utf-8",
                                         newline="\n")
        tmp.rename(target)  # appears all at once: no half-written snapshot is ever visible as vN
    except BaseException:
        shutil.rmtree(tmp, ignore_errors=True)
        raise
    return target


# ---------------------------------------------------------------- verify

def load_manifest(snapshot: Path) -> dict:
    return json.loads((Path(snapshot) / MANIFEST).read_text(encoding="utf-8"))


def verify(snapshot: Path) -> list[str]:
    """Recompute every hash. Returns problems; an empty list means the snapshot is intact."""
    snapshot = Path(snapshot)
    problems = []
    if not (snapshot / MANIFEST).exists():
        return [f"no {MANIFEST} in {snapshot}"]
    recorded = (snapshot / MANIFEST_HASH).read_text(encoding="utf-8").split()[0] if (snapshot / MANIFEST_HASH).exists() else None
    if recorded != sha256_file(snapshot / MANIFEST):
        problems.append(f"{MANIFEST} changed since it was written (hash differs from {MANIFEST_HASH})")
    manifest = load_manifest(snapshot)
    expected = manifest["files"]
    actual = hash_tree(snapshot)
    for rel, entry in expected.items():
        if rel not in actual:
            problems.append(f"missing: {rel}")
        elif actual[rel]["sha256"] != entry["sha256"]:
            problems.append(f"changed: {rel}")
    for rel in sorted(set(actual) - set(expected)):
        problems.append(f"unexpected extra file: {rel}")
    return problems


def reproduce(snapshot: Path, embodiments: dict[str, Embodiment], raw_dirs: dict[str, Path]) -> list[str]:
    """Re-run conversion from the raw data with the current code and compare with the snapshot.

    Checks: raw files are the ones the snapshot was built from; the registry is the same; and
    the freshly converted tables have the same content hash as the snapshot's.
    """
    from rdp.convert import convert_dataset

    manifest = load_manifest(snapshot)
    problems = []
    if registry_hash() != manifest["registry"]["sha256"]:
        problems.append("registry differs from the one the snapshot was made with")
    current = git_state()
    if current["commit"] != manifest["code"]["commit"]:
        problems.append(f"note: code is at {str(current['commit'])[:12]}, snapshot was made at "
                        f"{str(manifest['code']['commit'])[:12]} (results may still match)")
    with tempfile.TemporaryDirectory() as tmp:
        for e, emb in embodiments.items():
            want_raw = manifest["sources"][e]["raw_files"]
            have_raw = {k: v for k, v in hash_tree(raw_dirs[e], exclude=frozenset()).items() if not k.startswith(".cache/")}
            for rel, entry in want_raw.items():
                if rel not in have_raw:
                    problems.append(f"{e}: raw file missing: {rel} (run `rdp download`)")
                elif have_raw[rel]["sha256"] != entry["sha256"]:
                    problems.append(f"{e}: raw file differs: {rel}")
            out, _ = convert_dataset(emb, raw_dirs[e], out_dir=Path(tmp))
            want = manifest["files"][f"data/{e}.parquet"]
            got = content_sha256(out)
            if got != want["content_sha256"]:
                problems.append(f"{e}: re-converted data differs from snapshot (content hash)")
            elif sha256_file(out) != want["sha256"]:
                problems.append(f"note: {e}: same table content, but file bytes differ (e.g. another pyarrow version)")
    return problems
