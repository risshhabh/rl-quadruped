"""Stage 2: drive each A1 joint with a GUI slider (action units, -1..1) and watch PD control."""

import argparse
import time

import numpy as np
import pybullet as p
from pybullet_utils.bullet_client import BulletClient

from quadruped.robot import A1, MOTOR_NAMES, PHYSICS_HZ, STANDING_POSE, SUBSTEPS


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--duration", type=float, default=float("inf"), help="sim seconds")
    parser.add_argument("--headless", action="store_true", help="DIRECT mode (smoke test)")
    args = parser.parse_args()
    np.random.seed(args.seed)

    bc = BulletClient(connection_mode=p.DIRECT if args.headless else p.GUI)
    robot = A1(bc)
    if not args.headless:
        bc.configureDebugVisualizer(p.COV_ENABLE_GUI, 1)
        bc.resetDebugVisualizerCamera(1.0, 45, -25, [0, 0, 0.2])
        sliders = [bc.addUserDebugParameter(n, -1, 1, 0) for n in MOTOR_NAMES]
        reset_button = bc.addUserDebugParameter("reset", 1, 0, 0)
    resets = 0

    dt = SUBSTEPS / PHYSICS_HZ
    sim_time = 0.0
    while sim_time < args.duration:
        start = time.time()
        if args.headless:  # debug sliders only exist in GUI mode
            action = np.zeros(12)
        else:
            if bc.readUserDebugParameter(reset_button) > resets:
                resets += 1
                robot.reset()
            action = np.array([bc.readUserDebugParameter(s) for s in sliders])
        robot.step(action)
        sim_time += dt
        if round(sim_time / dt) % 50 == 0:  # once per sim second
            err = np.abs(robot.joint_angles() - STANDING_POSE - 0.3 * action).max()
            print(
                f"t={sim_time:5.1f}s  height={robot.base_position()[2]:.3f} m  "
                f"tilt={np.degrees(robot.tilt()):5.2f} deg  max joint err={err:.3f} rad  "
                f"trunk contact={robot.trunk_touches_ground()}"
            )
        if not args.headless:
            time.sleep(max(0.0, dt - (time.time() - start)))  # real-time
    bc.disconnect()


if __name__ == "__main__":
    main()
