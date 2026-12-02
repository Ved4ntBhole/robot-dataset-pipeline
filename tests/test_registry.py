"""Registry tests: the real registry loads, and broken registries fail loudly."""

from __future__ import annotations

import copy

import pytest
import yaml
from pydantic import ValidationError

from rdp.download import check_info_against_registry
from rdp.registry import REGISTRY_DIR, Embodiment, check_against_model, load_registry, registry_hash


@pytest.fixture(scope="module")
def raw_so100() -> dict:
    with open(REGISTRY_DIR / "so100.yaml", encoding="utf-8") as f:
        return yaml.safe_load(f)


def test_real_registry_loads():
    regs = load_registry()
    assert set(regs) == {"aloha", "so100"}
    assert (regs["aloha"].state_dim, regs["aloha"].action_dim, regs["aloha"].num_arms) == (14, 14, 2)
    assert (regs["so100"].state_dim, regs["so100"].action_dim, regs["so100"].num_arms) == (6, 6, 1)
    assert regs["aloha"].control_rate_hz == 50 and regs["so100"].control_rate_hz == 30


def test_source_units_recorded():
    regs = load_registry()
    assert {j.source_unit for j in regs["aloha"].joints if j.type == "revolute"} == {"rad"}
    assert {j.source_unit for j in regs["so100"].joints if j.type == "revolute"} == {"deg"}


@pytest.mark.parametrize("emb_id", ["aloha", "so100"])
def test_registry_matches_mujoco_model(emb_id):
    emb = load_registry()[emb_id]
    if not emb.model_path.exists():
        pytest.skip("MuJoCo Menagerie not checked out (see README)")
    assert check_against_model(emb) == []


def _broken(raw: dict, mutate) -> dict:
    data = copy.deepcopy(raw)
    mutate(data)
    return data


@pytest.mark.parametrize(
    "mutate, message",
    [
        (lambda d: d["joints"][1].__setitem__("limits", [0.5, -0.5]), "low < high"),
        (lambda d: d.__setitem__("state_dim", 7), "state_dim"),
        (lambda d: d["joints"].pop(), "joints listed"),
        (lambda d: d["joints"][2].__setitem__("index", 7), "indices"),
        (lambda d: d["joints"][0].__setitem__("arm", "left"), "unknown arm"),
        (lambda d: d["joints"][0].__setitem__("source_unit", "furlongs"), "source_unit"),
        (lambda d: d["joints"][0].__setitem__("sign", 2), "sign"),
        (lambda d: d["joints"][0].pop("mjcf_joint"), "needs mjcf_joint"),
        (lambda d: d["joints"][5].pop("gripper"), "needs a gripper mapping"),
        (lambda d: d["joints"][1].__setitem__("name", "shoulder_pan"), "unique"),
        (lambda d: d["joints"][1].__setitem__("mjcf_joint", "Rotation"), "only one dataset index"),
        (lambda d: d["source"].__setitem__("revision", "main"), "revision"),
        (lambda d: d["joints"][0].__setitem__("limts", [0, 1]), "limts"),  # typo'd key
        (lambda d: d.__setitem__("dof", 6), "dof"),
    ],
)
def test_broken_registry_fails_loudly(raw_so100, mutate, message):
    with pytest.raises(ValidationError, match=message):
        Embodiment.model_validate(_broken(raw_so100, mutate))


def test_model_crosscheck_catches_wrong_joint_name(raw_so100):
    data = _broken(raw_so100, lambda d: d["joints"][0].__setitem__("mjcf_joint", "Shoulder"))
    emb = Embodiment.model_validate(data)
    if not emb.model_path.exists():
        pytest.skip("MuJoCo Menagerie not checked out")
    assert any("no joint named 'Shoulder'" in p for p in check_against_model(emb))


def test_model_crosscheck_catches_wrong_limit(raw_so100):
    data = _broken(raw_so100, lambda d: d["joints"][0].__setitem__("limits", [-3.0, 3.0]))
    emb = Embodiment.model_validate(data)
    if not emb.model_path.exists():
        pytest.skip("MuJoCo Menagerie not checked out")
    assert any("!= MJCF range" in p for p in check_against_model(emb))


def _info_for(emb: Embodiment) -> dict:
    names = [j.source_name for j in emb.joints]
    feat = {"dtype": "float32", "shape": [emb.state_dim], "names": names}
    return {
        "codebase_version": emb.source.codebase_version,
        "fps": emb.control_rate_hz,
        "features": {emb.source.state_key: feat, emb.source.action_key: dict(feat)},
    }


def test_info_check_passes_for_matching_info():
    emb = load_registry()["so100"]
    assert check_info_against_registry(emb, _info_for(emb)) == []


def test_info_check_catches_fps_and_order_mismatch():
    emb = load_registry()["so100"]
    info = _info_for(emb)
    info["fps"] = 50
    info["features"]["action"]["names"] = list(reversed(info["features"]["action"]["names"]))
    problems = check_info_against_registry(emb, info)
    assert any("fps" in p for p in problems)
    assert any("action joint names" in p for p in problems)


def test_registry_hash_is_stable_and_sensitive(tmp_path):
    for p in REGISTRY_DIR.glob("*.yaml"):
        (tmp_path / p.name).write_bytes(p.read_bytes())
    h1 = registry_hash(tmp_path)
    assert h1 == registry_hash(tmp_path)
    f = tmp_path / "so100.yaml"
    f.write_text(f.read_text(encoding="utf-8").replace("control_rate_hz: 30", "control_rate_hz: 31"), encoding="utf-8")
    assert registry_hash(tmp_path) != h1
