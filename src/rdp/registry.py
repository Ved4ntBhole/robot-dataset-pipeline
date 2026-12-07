"""Embodiment registry: one YAML file per robot, validated against a strict schema.

The registry is the single place that says what each number in a dataset's state/action vector
means: joint name, unit, limits, and how it maps onto the MuJoCo model. Every other module reads
these facts from here instead of hard-coding them, so adding a robot means adding a YAML file,
not editing code.

Conventions used throughout the project ("standard units"):
- revolute joints: radians, in the *MuJoCo model's* joint convention (its zero and direction)
- gripper: normalised 0..1, where 0 = fully closed and 1 = fully open
- time: seconds

Why pydantic: a typo in a YAML file (a missing limit, a swapped min/max, a duplicated index)
should fail loudly when the registry is loaded, not silently corrupt a converted dataset later.
"""

from __future__ import annotations

import hashlib
import math
from pathlib import Path
from typing import Literal

import yaml
from pydantic import BaseModel, ConfigDict, Field, model_validator

# The registry folder sits at the repo root, next to src/.
REPO_ROOT = Path(__file__).resolve().parents[2]
REGISTRY_DIR = REPO_ROOT / "registry"


class _Strict(BaseModel):
    # forbid unknown keys, so a misspelt field ("limts_rad") is an error, not silently ignored
    model_config = ConfigDict(extra="forbid", frozen=True)


class SourceDataset(_Strict):
    """Where the raw data comes from, pinned to an exact Hub commit for reproducibility."""

    repo_id: str
    revision: str = Field(min_length=40, max_length=40, description="full git commit sha")
    codebase_version: str
    state_key: str = "observation.state"
    action_key: str = "action"


class GripperMapping(_Strict):
    """How a gripper value in source units becomes the standard 0..1 opening, and back to MuJoCo.

    standard = (source - closed_value) / (open_value - closed_value)
    mjcf_qpos = mjcf_closed + standard * (mjcf_open - mjcf_closed)
    """

    closed_value: float = Field(description="source value meaning fully closed")
    open_value: float = Field(description="source value meaning fully open")
    provenance: str
    mjcf_joints: list[str] = Field(min_length=1, description="model joints driven by this gripper")
    mjcf_closed: float
    mjcf_open: float

    @model_validator(mode="after")
    def _distinct(self) -> "GripperMapping":
        if self.open_value == self.closed_value:
            raise ValueError("gripper open_value and closed_value must differ")
        return self


class Joint(_Strict):
    """One index of the state/action vector."""

    index: int = Field(ge=0)
    name: str = Field(description="standard joint name used in the unified dataset")
    source_name: str = Field(description="name as written in the dataset's meta/info.json")
    arm: str
    type: Literal["revolute", "gripper"]
    source_unit: Literal["rad", "deg", "normalized"]
    # Limits in standard units (radians for revolute, 0..1 for gripper).
    limits: tuple[float, float]
    limits_source: Literal["mjcf", "dataset", "manufacturer", "definition"]
    # MuJoCo mapping for revolute joints: model_rad = sign * source_rad + offset_rad
    mjcf_joint: str | None = None
    sign: Literal[-1, 1] = 1
    offset_rad: float = 0.0
    mapping_verified: bool = Field(
        description="True if the sign/offset was confirmed by evidence (see docs/REGISTRY.md)"
    )
    gripper: GripperMapping | None = None
    notes: str = ""

    @model_validator(mode="after")
    def _consistent(self) -> "Joint":
        lo, hi = self.limits
        if not lo < hi:
            raise ValueError(f"joint {self.name}: limits must be (low, high) with low < high")
        if self.type == "revolute":
            if self.mjcf_joint is None:
                raise ValueError(f"revolute joint {self.name} needs mjcf_joint")
            if self.gripper is not None:
                raise ValueError(f"revolute joint {self.name} must not have a gripper mapping")
            if self.source_unit == "normalized":
                raise ValueError(f"revolute joint {self.name} cannot have a normalized unit")
        else:
            if self.gripper is None:
                raise ValueError(f"gripper joint {self.name} needs a gripper mapping")
            if (lo, hi) != (0.0, 1.0):
                raise ValueError(f"gripper joint {self.name}: standard limits must be (0, 1)")
        return self


class EndEffector(_Strict):
    """A point rigidly attached to a model body, used as the end-effector for forward kinematics."""

    arm: str
    body: str | None = None
    site: str | None = None
    offset: tuple[float, float, float] = (0.0, 0.0, 0.0)
    notes: str = ""

    @model_validator(mode="after")
    def _one_of(self) -> "EndEffector":
        if (self.body is None) == (self.site is None):
            raise ValueError("end effector needs exactly one of body or site")
        return self


class MujocoConfig(_Strict):
    model_path: str = Field(description="path relative to the repo root")
    menagerie_commit: str
    end_effectors: list[EndEffector] = Field(min_length=1)
    table_height_m: float = Field(description="z of the work surface in the model's world frame")


class ValidationThresholds(_Strict):
    """Per-robot thresholds for the validation checks (rdp.validate), in standard units.

    They are set well above what clean data from the robot shows (measured by
    scripts/validation_evidence.py) and well below what the faults they target produce. A unit mix-up
    makes speeds about 57x too large, and a one-frame glitch makes a huge acceleration.
    """

    max_joint_speed_rad_s: float = Field(gt=0)
    max_joint_accel_rad_s2: float = Field(gt=0)
    max_gripper_speed_per_s: float = Field(gt=0, description="gripper opening fraction per second")
    limit_tolerance_rad: float = Field(ge=0)
    limit_tolerance_gripper: float = Field(ge=0)
    # Forward-kinematics plausibility (rdp.fk_checks), metres and m/s
    max_ee_speed_m_s: float = Field(gt=0)
    ee_below_table_margin_m: float = Field(ge=0, description="EE may dip this far below the table (calibration error)")
    max_penetration_m: float = Field(gt=0, description="deeper geometry overlap than this is flagged")
    provenance: str


class Embodiment(_Strict):
    id: str
    display_name: str
    source: SourceDataset
    num_arms: int = Field(ge=1)
    arms: list[str] = Field(min_length=1)
    dof: int = Field(ge=1, description="number of revolute (arm) joints, grippers excluded")
    state_dim: int = Field(ge=1)
    action_dim: int = Field(ge=1)
    control_rate_hz: float = Field(gt=0)
    joints: list[Joint]
    mujoco: MujocoConfig
    validation: ValidationThresholds
    unit_evidence: str = Field(description="how source units were determined (short summary)")

    @model_validator(mode="after")
    def _consistent(self) -> "Embodiment":
        n = len(self.joints)
        if [j.index for j in self.joints] != list(range(n)):
            raise ValueError("joint indices must be 0..N-1 in order")
        # Both datasets use the same joint order for state and action (checked against
        # meta/info.json by rdp.download), so one joint list describes both vectors.
        if not (n == self.state_dim == self.action_dim):
            raise ValueError(
                f"{n} joints listed but state_dim={self.state_dim}, action_dim={self.action_dim}"
            )
        if len(self.arms) != self.num_arms or len(set(self.arms)) != self.num_arms:
            raise ValueError("arms must list num_arms distinct names")
        for j in self.joints:
            if j.arm not in self.arms:
                raise ValueError(f"joint {j.name} refers to unknown arm {j.arm!r}")
        if sum(j.type == "revolute" for j in self.joints) != self.dof:
            raise ValueError("dof must equal the number of revolute joints")
        for field in ("name", "source_name"):
            values = [getattr(j, field) for j in self.joints]
            if len(set(values)) != len(values):
                raise ValueError(f"joint {field}s must be unique")
        mjcf = [j.mjcf_joint for j in self.joints if j.mjcf_joint] + [
            mj for j in self.joints if j.gripper for mj in j.gripper.mjcf_joints
        ]
        if len(set(mjcf)) != len(mjcf):
            raise ValueError("each MuJoCo joint may be driven by only one dataset index")
        if {ee.arm for ee in self.mujoco.end_effectors} != set(self.arms):
            raise ValueError("every arm needs exactly one end effector")
        return self

    # --- convenience accessors used by the rest of the pipeline ---

    @property
    def joint_names(self) -> list[str]:
        return [j.name for j in self.joints]

    @property
    def model_path(self) -> Path:
        return REPO_ROOT / self.mujoco.model_path

    @property
    def period_s(self) -> float:
        return 1.0 / self.control_rate_hz


def load_embodiment(path: str | Path) -> Embodiment:
    """Load and validate one registry YAML file. Raises pydantic.ValidationError if invalid."""
    with open(path, encoding="utf-8") as f:
        data = yaml.safe_load(f)
    return Embodiment.model_validate(data)


def load_registry(registry_dir: str | Path = REGISTRY_DIR) -> dict[str, Embodiment]:
    """Load every *.yaml in the registry folder, keyed by embodiment id."""
    out: dict[str, Embodiment] = {}
    for path in sorted(Path(registry_dir).glob("*.yaml")):
        emb = load_embodiment(path)
        if emb.id in out:
            raise ValueError(f"duplicate embodiment id {emb.id!r} in {path}")
        out[emb.id] = emb
    if not out:
        raise FileNotFoundError(f"no registry files in {registry_dir}")
    return out


def registry_hash(registry_dir: str | Path = REGISTRY_DIR) -> str:
    """SHA-256 over all registry files (name + bytes), so a snapshot records which registry made it."""
    h = hashlib.sha256()
    for path in sorted(Path(registry_dir).glob("*.yaml")):
        h.update(path.name.encode())
        # normalise line endings so the hash is the same on Windows and Linux checkouts
        h.update(path.read_bytes().replace(b"\r\n", b"\n"))
    return h.hexdigest()


def check_against_model(emb: Embodiment) -> list[str]:
    """Cross-check the registry against the MuJoCo model file. Returns a list of problems (empty = ok).

    Catches: joints or bodies that don't exist in the model, gripper targets outside the model's
    joint range, and registry limits that disagree with the model's jnt_range when we claim the
    limit came from the MJCF.
    """
    import mujoco  # imported here so registry loading doesn't need MuJoCo

    problems: list[str] = []
    model = mujoco.MjModel.from_xml_path(str(emb.model_path))

    def joint_id(name: str) -> int | None:
        jid = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_JOINT, name)
        if jid < 0:
            problems.append(f"MJCF has no joint named {name!r}")
            return None
        return jid

    for j in emb.joints:
        if j.type == "revolute":
            jid = joint_id(j.mjcf_joint)
            if jid is None:
                continue
            if j.limits_source == "mjcf":
                lo, hi = model.jnt_range[jid]
                if not (math.isclose(j.limits[0], lo, abs_tol=1e-3) and math.isclose(j.limits[1], hi, abs_tol=1e-3)):
                    problems.append(f"{j.name}: registry limits {j.limits} != MJCF range ({lo:.4f}, {hi:.4f})")
        else:
            for name in j.gripper.mjcf_joints:
                jid = joint_id(name)
                if jid is None:
                    continue
                lo, hi = model.jnt_range[jid]
                for v in (j.gripper.mjcf_closed, j.gripper.mjcf_open):
                    if not lo - 1e-9 <= v <= hi + 1e-9:
                        problems.append(f"{j.name}: gripper target {v} outside MJCF range of {name}")

    for ee in emb.mujoco.end_effectors:
        kind, name = (mujoco.mjtObj.mjOBJ_SITE, ee.site) if ee.site else (mujoco.mjtObj.mjOBJ_BODY, ee.body)
        if mujoco.mj_name2id(model, kind, name) < 0:
            problems.append(f"MJCF has no end-effector {('site' if ee.site else 'body')} {name!r}")
    return problems
