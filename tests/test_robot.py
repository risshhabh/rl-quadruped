"""Stage 2 checks for the A1 wrapper. The last test is the Stage 2 exit check."""

import numpy as np
import pybullet as p
import pytest
from pybullet_utils.bullet_client import BulletClient

from quadruped.robot import A1, MOTOR_NAMES, PHYSICS_HZ, STANDING_POSE, SUBSTEPS


@pytest.fixture
def robot():
    bc = BulletClient(connection_mode=p.DIRECT)
    yield A1(bc)
    bc.disconnect()


def test_motors_mapped_by_name(robot):
    names = [robot.bc.getJointInfo(robot.id, j)[1].decode() for j in robot.motor_ids]
    assert names == list(MOTOR_NAMES)
    assert robot.motor_ids != list(range(12))  # fixed joints sit between motors


def test_reset_spawns_toes_on_ground(robot):
    toe_z = [robot.bc.getLinkState(robot.id, t)[0][2] for t in robot.toe_ids]
    assert np.allclose(toe_z, 0.02, atol=0.005)
    assert np.allclose(robot.joint_angles(), STANDING_POSE)


def test_torques_respect_limits(robot):
    torque_sq = robot.step(np.ones(12))
    assert np.all(np.sqrt(torque_sq) <= robot.torque_limit + 1e-6)


def test_holds_standing_pose_for_10s(robot):
    """Stage 2 exit check: zero action keeps the robot standing for 10 s of sim time."""
    steps = 10 * PHYSICS_HZ // SUBSTEPS
    heights, tilts = [], []
    for _ in range(steps):
        robot.step(np.zeros(12))
        heights.append(robot.base_position()[2])
        tilts.append(robot.tilt())
        assert not robot.trunk_touches_ground()
    print(f"\nstanding_height {robot.standing_height:.3f}  final {heights[-1]:.3f}")
    print(f"min/max height {min(heights):.3f}/{max(heights):.3f}")
    print(f"max tilt {np.degrees(max(tilts)):.2f} deg")
    print(f"max joint error {np.abs(robot.joint_angles() - STANDING_POSE).max():.3f} rad")
    assert min(heights) > 0.2
    assert np.degrees(max(tilts)) < 5
    assert np.abs(robot.joint_angles() - STANDING_POSE).max() < 0.15
    assert np.linalg.norm(robot.base_position()[:2]) < 0.05  # didn't drift away
