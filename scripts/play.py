"""Drive a trained policy live in the PyBullet window.

Keys (click the window first):
  up / down      speed target +- 0.1 m/s
  left / right   turn the heading target 15 degrees (models trained with --heading-hold)
  space          shove the robot sideways
  r              reset          p   pause
  c              next camera (chase, side, front, top)
  f              free camera: drag with the mouse; f again to follow
  s              slow motion on/off

Examples:
  python3 scripts/play.py --policy runs/<run_id>
  python3 scripts/play.py --policy zero              # just the PD controller standing
  python3 scripts/play.py --policy runs/<run_id> --headless --duration 3   # smoke test
"""

import argparse

import numpy as np
import pybullet as p

from quadruped.evaluation import BASELINES
from quadruped.play import Session
from quadruped.runs import env_kwargs_from_config, load_config, resolve_model


def main() -> None:
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    parser.add_argument("--policy", default="zero", help="zero | random | run dir | model.zip")
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--kick", type=float, default=1.1, help="m/s added by the space bar")
    parser.add_argument("--duration", type=float, help="stop after this many sim seconds")
    parser.add_argument("--headless", action="store_true", help="no window (smoke test)")
    args = parser.parse_args()

    try:
        config = {} if args.policy in BASELINES else load_config(resolve_model(args.policy))
    except FileNotFoundError as err:
        parser.exit(1, f"error: {err}\n")
    np.random.seed(args.seed)
    session = Session(
        args.policy, env_kwargs_from_config(config), args.seed, args.kick, args.headless
    )
    try:
        session.run(args.duration, args.headless)
    except (KeyboardInterrupt, p.error):  # Ctrl-C, or the window was closed mid-step
        pass
    print(f"falls: {session.falls}")
    if session.env.bc is not None and session.env.bc.isConnected():
        session.env.close()


if __name__ == "__main__":
    main()
