"""Download the raw LeRobot datasets named in the registry (metadata + Parquet only, no videos).

After downloading, the dataset's own meta/info.json is cross-checked against the registry, so a
registry that disagrees with the data (wrong fps, wrong joint order, wrong dimension) fails here,
before any conversion happens.
"""

from __future__ import annotations

import json
from pathlib import Path

from huggingface_hub import snapshot_download

from rdp.registry import REPO_ROOT, Embodiment

RAW_DIR = REPO_ROOT / "data" / "raw"

# Only what the pipeline needs. Videos are the bulk of each repo (hundreds of MB) and are skipped.
ALLOW_PATTERNS = ["meta/info.json", "meta/stats.json", "meta/tasks.parquet", "meta/episodes/**", "data/**"]


def raw_path(emb: Embodiment, raw_dir: Path = RAW_DIR) -> Path:
    return Path(raw_dir) / emb.id


def download(emb: Embodiment, raw_dir: Path = RAW_DIR) -> Path:
    """Fetch the pinned revision of the embodiment's source dataset into data/raw/<id>/."""
    target = raw_path(emb, raw_dir)
    snapshot_download(
        repo_id=emb.source.repo_id,
        repo_type="dataset",
        revision=emb.source.revision,  # pinned commit: the same bytes every time
        allow_patterns=ALLOW_PATTERNS,
        local_dir=target,
    )
    return target


def read_info(dataset_dir: Path) -> dict:
    with open(Path(dataset_dir) / "meta" / "info.json", encoding="utf-8") as f:
        return json.load(f)


def _feature_names(feature: dict) -> list[str]:
    # LeRobot stores names either as a plain list or as {"motors": [...]}, depending on the dataset.
    names = feature.get("names")
    if isinstance(names, dict):
        names = next(iter(names.values()))
    return list(names or [])


def check_info_against_registry(emb: Embodiment, info: dict) -> list[str]:
    """Compare a dataset's meta/info.json with its registry entry. Returns problems (empty = ok)."""
    problems: list[str] = []
    if info.get("codebase_version") != emb.source.codebase_version:
        problems.append(f"codebase_version {info.get('codebase_version')} != registry {emb.source.codebase_version}")
    if float(info.get("fps", -1)) != emb.control_rate_hz:
        problems.append(f"fps {info.get('fps')} != registry control_rate_hz {emb.control_rate_hz}")
    expected = [j.source_name for j in emb.joints]
    for key, dim in ((emb.source.state_key, emb.state_dim), (emb.source.action_key, emb.action_dim)):
        feat = info.get("features", {}).get(key)
        if feat is None:
            problems.append(f"feature {key!r} missing from info.json")
            continue
        if list(feat.get("shape", [])) != [dim]:
            problems.append(f"{key} shape {feat.get('shape')} != registry dim {dim}")
        if _feature_names(feat) != expected:
            problems.append(f"{key} joint names {_feature_names(feat)} != registry source_names {expected}")
    return problems
