"""Stage 0: check that the env imports everything and can load and step the Unitree A1."""

import argparse
import random
import sys

LEGS = ["FR", "FL", "RR", "RL"]
PARTS = ["hip", "upper", "lower"]
MOTOR_NAMES = [f"{leg}_{part}_joint" for leg in LEGS for part in PARTS]


def fail(msg: str) -> None:
    print(f"FAIL: {msg}")
    sys.exit(1)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--seed", type=int, default=0)
    args = parser.parse_args()

    print(f"python: {sys.executable} ({sys.version.split()[0]})")
    if "envs/quadruped" not in sys.executable:
        fail("not running in the 'quadruped' conda env (run: conda activate quadruped)")

    import gymnasium
    import matplotlib
    import numpy as np
    import PIL
    import pybullet as p
    import pybullet_data
    import stable_baselines3
    import tensorboard
    import torch

    for mod in (gymnasium, stable_baselines3, torch, tensorboard, np, matplotlib, PIL):
        print(f"{mod.__name__:18s} {mod.__version__}")
    try:
        import quadruped.robot
    except ImportError:
        fail("package 'quadruped' is not installed (run: pip3 install -e . --no-deps)")
    if tuple(MOTOR_NAMES) != quadruped.robot.MOTOR_NAMES:
        fail("motor names in quadruped/robot.py differ from this script's")
    print(f"{'torch device':18s} cpu (threads={torch.get_num_threads()})")

    random.seed(args.seed)
    np.random.seed(args.seed)
    torch.manual_seed(args.seed)

    client = p.connect(p.DIRECT)
    p.setAdditionalSearchPath(pybullet_data.getDataPath())
    p.setGravity(0, 0, -9.81)
    p.setTimeStep(1 / 500)
    p.loadURDF("plane.urdf")
    robot = p.loadURDF("a1/a1.urdf", [0, 0, 0.32])

    # Map motor joints by name; the URDF interleaves fixed joints, so indices have gaps.
    name_to_index = {}
    print(f"\n{'idx':>3}  {'joint':16s} {'lower':>7} {'upper':>7} {'effort':>6}")
    for i in range(p.getNumJoints(robot)):
        info = p.getJointInfo(robot, i)
        if info[2] == p.JOINT_REVOLUTE:
            name = info[1].decode()
            name_to_index[name] = i
            print(f"{i:3d}  {name:16s} {info[8]:7.2f} {info[9]:7.2f} {info[10]:6.1f}")

    missing = set(MOTOR_NAMES) - set(name_to_index)
    if missing or len(name_to_index) != 12:
        fail(f"expected 12 motors {MOTOR_NAMES}, got {sorted(name_to_index)}")
    motor_ids = [name_to_index[n] for n in MOTOR_NAMES]

    for _ in range(500):
        p.stepSimulation()
    pos, orn = p.getBasePositionAndOrientation(robot)
    joint_q = [s[0] for s in p.getJointStates(robot, motor_ids)]
    if not np.all(np.isfinite([*pos, *orn, *joint_q])):
        fail("NaN/inf in robot state after stepping")
    print(f"\nbase position after 1 s of sim: {np.round(pos, 3)}")

    p.disconnect(client)
    print("ALL CHECKS PASSED")


if __name__ == "__main__":
    main()
