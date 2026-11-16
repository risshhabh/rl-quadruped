"""Unitree A1 in PyBullet: motors mapped by name, explicit PD control, body-frame state."""

import numpy as np
import pybullet as p
import pybullet_data

LEGS = ("FR", "FL", "RR", "RL")
PARTS = ("hip", "upper", "lower")
MOTOR_NAMES = tuple(f"{leg}_{part}_joint" for leg in LEGS for part in PARTS)
TOE_LINKS = tuple(f"{leg}_toe" for leg in LEGS)
TOE_RADIUS = 0.02  # toe collision sphere in a1.urdf

STANDING_POSE = np.tile([0.0, 0.9, -1.8], 4)
ACTION_SCALE = 0.3
KP = 100.0
KD = 2.0
PHYSICS_HZ = 500
SUBSTEPS = 10  # physics steps per action -> 50 Hz policy


class A1:
    def __init__(self, bullet_client, kp: float = KP, kd: float = KD):
        self.bc = bullet_client
        self.kp, self.kd = kp, kd
        self.bc.setAdditionalSearchPath(pybullet_data.getDataPath())
        self.bc.setGravity(0, 0, -9.81)
        self.bc.setTimeStep(1 / PHYSICS_HZ)
        self.plane = self.bc.loadURDF("plane.urdf")
        self.id = self.bc.loadURDF("a1/a1.urdf", [0, 0, 0.5])

        joints, links = {}, {}
        for i in range(self.bc.getNumJoints(self.id)):
            info = self.bc.getJointInfo(self.id, i)
            joints[info[1].decode()] = info
            links[info[12].decode()] = i
        missing = [n for n in MOTOR_NAMES if n not in joints]
        if missing:
            raise RuntimeError(f"a1.urdf has no joints named {missing}")
        self.motor_ids = [joints[n][0] for n in MOTOR_NAMES]
        self.toe_ids = [links[n] for n in TOE_LINKS]
        self.q_low = np.array([joints[n][8] for n in MOTOR_NAMES])
        self.q_high = np.array([joints[n][9] for n in MOTOR_NAMES])
        self.torque_limit = np.array([joints[n][10] for n in MOTOR_NAMES])

        # Nominal physics, kept so set_physics() can restore it exactly.
        trunk = self.bc.getDynamicsInfo(self.id, -1)
        self.trunk_mass, self.trunk_inertia = trunk[0], trunk[2]
        self.ground_friction = self.bc.getDynamicsInfo(self.plane, -1)[1]
        self.motor_strength = np.ones(12)

        self.standing_height = self._measure_standing_height()
        self.reset()

    def _measure_standing_height(self) -> float:
        """Base height at which the toes just touch the ground in the standing pose."""
        z0 = 1.0
        self.bc.resetBasePositionAndOrientation(self.id, [0, 0, z0], [0, 0, 0, 1])
        self._set_joints(STANDING_POSE)
        toe_z = min(self.bc.getLinkState(self.id, t)[0][2] for t in self.toe_ids)
        return z0 - toe_z + TOE_RADIUS

    def _set_joints(self, q: np.ndarray) -> None:
        for j, qi in zip(self.motor_ids, q, strict=True):
            self.bc.resetJointState(self.id, j, qi, 0.0)

    def reset(self, joint_noise: float = 0.0, rng: np.random.Generator | None = None) -> None:
        q = STANDING_POSE.copy()
        if joint_noise > 0:
            q += (rng or np.random.default_rng()).uniform(-joint_noise, joint_noise, 12)
        self.bc.resetBasePositionAndOrientation(self.id, [0, 0, self.standing_height], [0, 0, 0, 1])
        self.bc.resetBaseVelocity(self.id, [0, 0, 0], [0, 0, 0])
        self._set_joints(np.clip(q, self.q_low, self.q_high))
        # Default velocity motors would fight our torques: turn them off.
        self.bc.setJointMotorControlArray(
            self.id, self.motor_ids, p.VELOCITY_CONTROL, forces=np.zeros(12)
        )

    def set_base_yaw(self, yaw: float) -> None:
        """Turn the base in place to face `yaw` (rad about world z), keeping its position."""
        pos = self.bc.getBasePositionAndOrientation(self.id)[0]
        self.bc.resetBasePositionAndOrientation(
            self.id, pos, self.bc.getQuaternionFromEuler([0, 0, yaw])
        )

    def set_physics(
        self,
        friction_scale: float = 1.0,
        payload: float = 0.0,
        motor_strength: float | np.ndarray = 1.0,
    ) -> None:
        """Change the physics the policy can't observe. Defaults restore the nominal robot.

        friction_scale multiplies the ground's friction coefficient, payload (kg) is added to
        the trunk, and motor_strength scales each motor's PD torque before the effort-limit
        clip (one value or one per motor).
        """
        self.bc.changeDynamics(
            self.plane, -1, lateralFriction=self.ground_friction * friction_scale
        )
        mass = self.trunk_mass + payload
        inertia = np.array(self.trunk_inertia) * mass / self.trunk_mass
        self.bc.changeDynamics(self.id, -1, mass=mass, localInertiaDiagonal=inertia)
        self.motor_strength = np.broadcast_to(np.asarray(motor_strength, dtype=float), (12,))

    def step(self, action: np.ndarray) -> np.ndarray:
        """Hold action for SUBSTEPS physics steps of PD control. Returns mean torque^2 per joint."""
        target = STANDING_POSE + ACTION_SCALE * np.clip(action, -1.0, 1.0)
        torque_sq = np.zeros(12)
        for _ in range(SUBSTEPS):
            q, qd = self.joint_state()
            # A weak or strong motor delivers a scaled torque, but never beyond the URDF limit.
            torque = np.clip(
                self.motor_strength * (self.kp * (target - q) - self.kd * qd),
                -self.torque_limit,
                self.torque_limit,
            )
            self.bc.setJointMotorControlArray(
                self.id, self.motor_ids, p.TORQUE_CONTROL, forces=torque
            )
            self.bc.stepSimulation()
            torque_sq += torque**2
        return torque_sq / SUBSTEPS

    # --- state ---
    def joint_state(self) -> tuple[np.ndarray, np.ndarray]:
        """(angles, velocities) of the 12 motors from one getJointStates call."""
        states = self.bc.getJointStates(self.id, self.motor_ids)
        return np.array([s[0] for s in states]), np.array([s[1] for s in states])

    def joint_angles(self) -> np.ndarray:
        return np.array([s[0] for s in self.bc.getJointStates(self.id, self.motor_ids)])

    def joint_velocities(self) -> np.ndarray:
        return np.array([s[1] for s in self.bc.getJointStates(self.id, self.motor_ids)])

    def base_position(self) -> np.ndarray:
        return np.array(self.bc.getBasePositionAndOrientation(self.id)[0])

    def _rotation(self) -> np.ndarray:
        """Body-to-world rotation matrix. World vector v -> body frame: R.T @ v."""
        orn = self.bc.getBasePositionAndOrientation(self.id)[1]
        return np.array(self.bc.getMatrixFromQuaternion(orn)).reshape(3, 3)

    def gravity_body(self) -> np.ndarray:
        return self._rotation().T @ np.array([0.0, 0.0, -1.0])

    def base_velocity_body(self) -> tuple[np.ndarray, np.ndarray]:
        """(linear, angular) base velocity expressed in the body frame."""
        lin, ang = self.bc.getBaseVelocity(self.id)
        rot_t = self._rotation().T
        return rot_t @ np.array(lin), rot_t @ np.array(ang)

    def tilt(self) -> float:
        """Angle between body z-axis and world z-axis, in radians."""
        return float(np.arccos(np.clip(self._rotation()[2, 2], -1.0, 1.0)))

    def yaw(self) -> float:
        """Heading: rotation about world z, in radians (0 = facing world +x)."""
        orn = self.bc.getBasePositionAndOrientation(self.id)[1]
        return float(self.bc.getEulerFromQuaternion(orn)[2])

    def trunk_touches_ground(self) -> bool:
        return bool(self.bc.getContactPoints(self.id, self.plane, linkIndexA=-1))

    def foot_contacts(self) -> np.ndarray:
        """Which toes touch the ground, in LEGS order (FR, FL, RR, RL)."""
        touching = {c[3] for c in self.bc.getContactPoints(self.id, self.plane)}
        return np.array([toe in touching for toe in self.toe_ids])

    # --- rendering ---
    def camera_image(
        self,
        width: int = 480,
        height: int = 320,
        distance: float = 1.1,
        yaw: float = 40.0,
        pitch: float = -15.0,
    ) -> np.ndarray:
        """RGB frame (height, width, 3) uint8 from a camera that follows the base.

        Works without a window: DIRECT mode uses PyBullet's software renderer (~30 ms/frame).
        """
        x, y, _ = self.base_position()
        view = self.bc.computeViewMatrixFromYawPitchRoll([x, y, 0.2], distance, yaw, pitch, 0, 2)
        proj = self.bc.computeProjectionMatrixFOV(50, width / height, 0.05, 30)
        gui = self.bc.getConnectionInfo()["connectionMethod"] == p.GUI
        renderer = p.ER_BULLET_HARDWARE_OPENGL if gui else p.ER_TINY_RENDERER
        _, _, rgba, _, _ = self.bc.getCameraImage(width, height, view, proj, renderer=renderer)
        return np.asarray(rgba, dtype=np.uint8).reshape(height, width, 4)[:, :, :3].copy()
