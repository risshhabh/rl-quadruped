"""Command-line pieces shared by the scripts: the env flags and how they become A1Env kwargs."""

import argparse


def add_env_args(
    parser: argparse.ArgumentParser,
    v_cmd: list[float] | None = None,
    reset_noise: float | None = None,
    push_speed: float | None = None,
) -> None:
    """Add the A1Env flags. A default of None means "not given": the caller fills it in."""
    group = parser.add_argument_group("environment")
    group.add_argument(
        "--v-cmd",
        type=float,
        nargs="+",
        default=v_cmd,
        metavar="V",
        help="speed command in m/s: one value, or LOW HIGH to draw one per episode",
    )
    group.add_argument(
        "--cmd-interval",
        type=float,
        nargs=2,
        metavar=("LOW", "HIGH"),
        help="with a --v-cmd range: also re-draw the command every LOW..HIGH seconds",
    )
    group.add_argument("--reset-noise", type=float, default=reset_noise, help="rad, at reset")
    group.add_argument("--push-speed", type=float, default=push_speed, help="m/s; 0 = no pushes")
    group.add_argument(
        "--randomize-physics",
        action=argparse.BooleanOptionalAction,
        help="re-draw friction, payload, and motor strength every episode",
    )
    group.add_argument(
        "--heading-hold",
        action=argparse.BooleanOptionalAction,
        help="observe and reward the heading error (47-D observation)",
    )


def env_kwargs_from_args(
    parser: argparse.ArgumentParser, args: argparse.Namespace, base: dict | None = None
) -> dict:
    """A1Env kwargs: `base` (e.g. the env a model was trained in) overridden by given flags."""
    kwargs = dict(base or {})
    if args.v_cmd is not None:
        if len(args.v_cmd) > 2:
            parser.error("--v-cmd takes one value or LOW HIGH")
        kwargs["v_cmd"] = args.v_cmd[0] if len(args.v_cmd) == 1 else args.v_cmd
        if len(args.v_cmd) == 1:
            kwargs.pop("cmd_interval_s", None)  # a fixed command has nothing to re-draw
    if args.cmd_interval is not None:
        kwargs["cmd_interval_s"] = args.cmd_interval
    if args.reset_noise is not None:
        kwargs["reset_noise"] = args.reset_noise
    if args.push_speed is not None:
        kwargs["push_speed"] = args.push_speed
    # Newer options are only stored when on, so plain runs keep Stage 3-4's config shape.
    if args.randomize_physics:
        kwargs["randomize_physics"] = True
    elif args.randomize_physics is False:
        kwargs.pop("randomize_physics", None)
    if args.heading_hold:
        kwargs["heading_hold"] = True
    elif args.heading_hold is False:
        kwargs.pop("heading_hold", None)
    if "cmd_interval_s" in kwargs and isinstance(kwargs.get("v_cmd", 0.0), int | float):
        parser.error("--cmd-interval needs a --v-cmd range (LOW HIGH)")
    return kwargs


def parse_schedule(text: str) -> list[tuple[float, float]]:
    """ "0:0,4:0.5,10:0.8" -> [(0.0, 0.0), (4.0, 0.5), (10.0, 0.8)] as (time_s, value)."""
    try:
        return [tuple(float(x) for x in item.split(":")) for item in text.split(",")]
    except ValueError:
        raise argparse.ArgumentTypeError(
            f"expected TIME:SPEED pairs like 0:0,4:0.5,10:0.8, got {text!r}"
        ) from None
