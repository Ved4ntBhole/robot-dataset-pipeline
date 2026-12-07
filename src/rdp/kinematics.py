"""MuJoCo replay and forward kinematics (FK) for converted episodes.

Converted joint values are already in each MuJoCo model's own convention (radians, the model's zero
and direction; see docs/SCHEMA.md), so replay is mostly copying them into `qpos`:
- revolute joint i  -> qpos[address of registry joints[i].mjcf_joint]
- gripper (0..1)    -> every finger/jaw joint listed in the registry:
                       closed + g * (open - closed), in that joint's own units (m or rad)

Then `mujoco.mj_kinematics` computes where every body is (that's forward kinematics), and we read the
end-effector point of each arm. `mj_collision` additionally finds geometry that overlaps (contacts).

What FK can and can't tell us: the datasets don't record where the gripper actually was, so FK
gives the position *implied by the joint values and the model*. That checks physical plausibility
(not below the table, no teleporting, no arm inside the other arm), not accuracy.
"""

from __future__ import annotations

from dataclasses import dataclass

import mujoco
import numpy as np

from rdp.registry import Embodiment


def _quat_to_mat(q: np.ndarray) -> np.ndarray:
    """Unit quaternion (w, x, y, z), MuJoCo's order, -> 3x3 rotation matrix."""
    w, x, y, z = q / np.linalg.norm(q)
    return np.array([
        [1 - 2 * (y * y + z * z), 2 * (x * y - z * w), 2 * (x * z + y * w)],
        [2 * (x * y + z * w), 1 - 2 * (x * x + z * z), 2 * (y * z - x * w)],
        [2 * (x * z - y * w), 2 * (y * z + x * w), 1 - 2 * (x * x + y * y)],
    ])


def _axis_angle_to_mat(axis: np.ndarray, angle: float) -> np.ndarray:
    """Rotation by `angle` radians about unit `axis` (Rodrigues' formula)."""
    a = axis / np.linalg.norm(axis)
    k = np.array([[0, -a[2], a[1]], [a[2], 0, -a[0]], [-a[1], a[0], 0]])
    return np.eye(3) + np.sin(angle) * k + (1 - np.cos(angle)) * (k @ k)


def reference_fk(model: mujoco.MjModel, qpos: np.ndarray, body_id: int,
                 point: np.ndarray = np.zeros(3)) -> np.ndarray:
    """Forward kinematics written out by hand, as a check on (and explanation of) MuJoCo's.

    Walk from the world down to the body. At each body:
      1. its fixed placement in the parent frame: translate by body_pos, rotate by body_quat;
      2. for each hinge joint on the body: rotate by qpos about the joint axis, around the joint's
         anchor point (shift to the anchor, rotate, shift back).
    Composing these rigid transforms gives the body's pose in the world; the point is then
    position + rotation @ point. Supports hinge and slide joints, which is all these arms use.
    """
    chain = []
    b = body_id
    while b != 0:
        chain.append(b)
        b = int(model.body_parentid[b])
    R, p = np.eye(3), np.zeros(3)                     # world frame
    for b in reversed(chain):                          # from the root down to the body
        p = p + R @ model.body_pos[b]                  # fixed offset from the parent
        R = R @ _quat_to_mat(model.body_quat[b])       # fixed rotation from the parent
        for j in range(model.body_jntadr[b], model.body_jntadr[b] + model.body_jntnum[b]):
            q = qpos[model.jnt_qposadr[j]]
            anchor = model.jnt_pos[j]
            if model.jnt_type[j] == mujoco.mjtJoint.mjJNT_HINGE:
                Rj = _axis_angle_to_mat(model.jnt_axis[j], q)
                p = p + R @ (anchor - Rj @ anchor)     # rotate about the anchor, not the body origin
                R = R @ Rj
            elif model.jnt_type[j] == mujoco.mjtJoint.mjJNT_SLIDE:
                p = p + R @ (model.jnt_axis[j] * q)
            else:
                raise NotImplementedError("only hinge and slide joints are supported")
    return p + R @ point


@dataclass
class EndEffectorRef:
    arm: str
    kind: str           # "site" or "body"
    obj_id: int
    offset: np.ndarray  # point in the body frame (bodies only)


class RobotModel:
    """A loaded MuJoCo model plus the registry mapping from dataset indices to qpos."""

    def __init__(self, emb: Embodiment):
        self.emb = emb
        self.model = mujoco.MjModel.from_xml_path(str(emb.model_path))
        self.data = mujoco.MjData(self.model)
        m = self.model

        def qadr(name: str) -> int:
            return int(m.jnt_qposadr[m.joint(name).id])

        # (dataset index, qpos address) for revolute joints
        self.revolute = [(j.index, qadr(j.mjcf_joint)) for j in emb.joints if j.type == "revolute"]
        # (dataset index, qpos address, closed, open) for every gripper-driven model joint
        self.grippers = [(j.index, qadr(name), j.gripper.mjcf_closed, j.gripper.mjcf_open)
                         for j in emb.joints if j.type == "gripper" for name in j.gripper.mjcf_joints]

        self.end_effectors: list[EndEffectorRef] = []
        for ee in emb.mujoco.end_effectors:
            if ee.site:
                self.end_effectors.append(EndEffectorRef(ee.arm, "site", m.site(ee.site).id, np.zeros(3)))
            else:
                self.end_effectors.append(EndEffectorRef(ee.arm, "body", m.body(ee.body).id, np.array(ee.offset)))

        # qpos for joints the dataset doesn't drive: the first keyframe if there is one, else the model default
        self.qpos_default = m.key_qpos[0].copy() if m.nkey else m.qpos0.copy()

        # Which bodies belong to which arm (for telling self-collision apart from arm-vs-arm collision)
        self.body_arm = {b: self._arm_of_body(b) for b in range(m.nbody)}
        # Finger bodies of each gripper. Two fingers of the same gripper touching is expected (it's what
        # "closed" means), so those contacts are labelled "gripper_fingers", not self-collision.
        self.finger_of = {}
        for j in emb.joints:
            if j.type == "gripper":
                for name in j.gripper.mjcf_joints:
                    self.finger_of[int(m.jnt_bodyid[m.joint(name).id])] = j.index

    def _arm_of_body(self, body_id: int) -> str | None:
        """Arm a body belongs to: ALOHA bodies are prefixed 'left/' or 'right/'; single-arm robots own all."""
        if body_id == 0:
            return None
        name = self.model.body(body_id).name
        for arm in self.emb.arms:
            if name.startswith(arm + "/"):
                return arm
        return self.emb.arms[0] if self.emb.num_arms == 1 else None

    # ------------------------------------------------------------ mapping

    def to_qpos(self, std: np.ndarray) -> np.ndarray:
        """(n, dim) standard-unit values -> (n, nq) MuJoCo qpos."""
        std = np.atleast_2d(std)
        q = np.tile(self.qpos_default, (len(std), 1))
        for i, adr in self.revolute:
            q[:, adr] = std[:, i]
        for i, adr, closed, opened in self.grippers:
            q[:, adr] = closed + std[:, i] * (opened - closed)
        return q

    # ------------------------------------------------------------ FK

    def _ee_position(self, ref: EndEffectorRef) -> np.ndarray:
        d = self.data
        if ref.kind == "site":
            return d.site_xpos[ref.obj_id].copy()
        # body frame origin + rotation @ offset: the offset point expressed in world coordinates
        return d.xpos[ref.obj_id] + d.xmat[ref.obj_id].reshape(3, 3) @ ref.offset

    def set_pose(self, qpos: np.ndarray) -> None:
        self.data.qpos[:] = qpos
        mujoco.mj_kinematics(self.model, self.data)

    def forward_kinematics(self, qpos: np.ndarray) -> dict[str, np.ndarray]:
        """End-effector world position for each frame and arm: {arm: (n, 3)} in metres."""
        out = {ref.arm: np.empty((len(qpos), 3)) for ref in self.end_effectors}
        for k, q in enumerate(qpos):
            self.set_pose(q)
            for ref in self.end_effectors:
                out[ref.arm][k] = self._ee_position(ref)
        return out

    def contacts(self, qpos: np.ndarray) -> list[dict]:
        """Overlapping geometry at one pose, robot geoms only.

        Returns dicts with: kind ("environment" = robot vs world/table/floor, "self" = two bodies of
        the same arm, "arm_vs_arm" = left vs right, "gripper_fingers" = the fingers of one gripper
        touching, which is expected), the two body names, and penetration depth (m).
        MuJoCo reports contact distance `dist` < 0 when geoms overlap; depth = -dist.
        """
        m, d = self.model, self.data
        d.qpos[:] = qpos
        mujoco.mj_kinematics(m, d)
        mujoco.mj_collision(m, d)   # needs body positions from mj_kinematics; fills d.contact
        out = []
        for c in d.contact[: d.ncon]:
            b1, b2 = int(m.geom_bodyid[c.geom1]), int(m.geom_bodyid[c.geom2])
            a1, a2 = self.body_arm[b1], self.body_arm[b2]
            if a1 is None and a2 is None:
                continue                    # world vs world, not about the robot
            if a1 is None or a2 is None:
                kind = "environment"
            elif b1 in self.finger_of and self.finger_of.get(b1) == self.finger_of.get(b2):
                kind = "gripper_fingers"
            elif a1 == a2:
                kind = "self"
            else:
                kind = "arm_vs_arm"
            out.append({"kind": kind, "body1": m.body(b1).name, "body2": m.body(b2).name,
                        "depth": float(-c.dist)})
        return out
