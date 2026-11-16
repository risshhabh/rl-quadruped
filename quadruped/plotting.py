"""Figures for training runs and eval rollouts. Files only (Agg backend), never a window."""

from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402

from quadruped.robot import LEGS  # noqa: E402
from quadruped.runs import load_eval_history, load_scalars  # noqa: E402

SURFACE, INK, INK_SOFT, MUTED = "#fcfcfb", "#0b0b0b", "#52514e", "#898781"
GRID, AXIS = "#e1e0d9", "#c3c2b7"
# Fixed categorical order: a series keeps its color whatever else is on the chart.
SERIES = ("#2a78d6", "#eb6834", "#1baf7a", "#eda100", "#e87ba4", "#008300", "#6250d6", "#e34948")
POSITIVE_TERMS = ("velocity", "straight", "heading")
PENALTY_TERMS = ("tilt", "height", "bounce", "torque", "action_rate")
TERM_COLORS = dict(zip(POSITIVE_TERMS + PENALTY_TERMS, SERIES, strict=False))

plt.rcParams.update(
    {
        "figure.facecolor": SURFACE,
        "axes.facecolor": SURFACE,
        "savefig.facecolor": SURFACE,
        "font.family": "sans-serif",
        "font.size": 9,
        "text.color": INK,
        "axes.edgecolor": AXIS,
        "axes.labelcolor": INK_SOFT,
        "axes.titlesize": 10,
        "axes.titleweight": "bold",
        "axes.titlelocation": "left",
        "axes.spines.top": False,
        "axes.spines.right": False,
        "axes.grid": True,
        "axes.axisbelow": True,
        "grid.color": GRID,
        "grid.linewidth": 0.8,
        "xtick.color": MUTED,
        "ytick.color": MUTED,
        "xtick.labelcolor": INK_SOFT,
        "ytick.labelcolor": INK_SOFT,
        "lines.linewidth": 2,
        "lines.solid_capstyle": "round",
        "legend.frameon": False,
        "legend.fontsize": 8,
    }
)


def _save(fig, out: Path) -> Path:
    out = Path(out)
    out.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out, dpi=150, bbox_inches="tight")
    plt.close(fig)
    return out


def _compact(value: float, _pos=None) -> str:
    if abs(value) >= 1e6:
        return f"{value / 1e6:g}M"
    if abs(value) >= 1e3:
        return f"{value / 1e3:g}K"
    return f"{value:g}"


def _smooth(values: np.ndarray, window: int) -> np.ndarray:
    """Trailing mean: point i averages the `window` values up to and including i."""
    if window <= 1 or len(values) < 2:
        return values
    sums = np.cumsum(np.insert(values, 0, 0.0))
    idx = np.arange(1, len(values) + 1)
    start = np.maximum(idx - window, 0)
    return (sums[idx] - sums[start]) / (idx - start)


# --- training curves ---


def plot_training(
    run_dirs: list[Path], out: Path, x: str = "steps", labels: list[str] | None = None
) -> Path:
    """Training curves from TensorBoard scalars and eval_history.json.

    One run: episode return and length, every reward term, and the periodic eval.
    Several runs: one line per run in each panel. x is "steps" or "minutes" (wall-clock).
    """
    scalars = [load_scalars(Path(d)) for d in run_dirs]
    histories = [load_eval_history(Path(d)) for d in run_dirs]
    labels = labels or [Path(d).name for d in run_dirs]
    if not any(scalars) and not any(histories):
        raise ValueError(f"no training logs under {', '.join(map(str, run_dirs))}")
    single = len(run_dirs) == 1

    # (title, TensorBoard tags, eval_history key)
    panels = [
        ("Episode return (training, exploring policy)", ["rollout/ep_rew_mean"], None),
        ("Episode length (steps; 1000 = no fall)", ["rollout/ep_len_mean"], None),
    ]
    if single:
        tracking = [f"reward_terms/{t}" for t in POSITIVE_TERMS]
        penalties = [f"reward_terms/{t}" for t in PENALTY_TERMS]
        panels += [
            ("Reward per step: tracking terms", tracking, None),
            ("Reward per step: penalties", penalties, None),
        ]
    else:
        title = "Velocity reward per step (1 = on command)"
        panels.append((title, ["reward_terms/velocity"], None))
    if any(histories):
        panels += [
            ("Eval: forward speed (m/s)", [], "mean_forward_speed"),
            ("Eval: episodes survived (fraction)", [], "survival_rate"),
        ]

    cols = 2
    rows = -(-len(panels) // cols)
    fig, axes = plt.subplots(rows, cols, figsize=(11, 2.9 * rows), squeeze=False)
    for ax, (title, tags, eval_key) in zip(axes.flat, panels, strict=False):
        ax.set_title(title)
        for run_idx, (run_scalars, history) in enumerate(zip(scalars, histories, strict=True)):
            run_color = SERIES[run_idx % len(SERIES)]
            for tag in tags:
                if tag not in run_scalars:
                    continue
                series = run_scalars[tag]
                term = tag.split("/")[-1]
                values = series["values"]
                if tag.startswith("reward_terms/"):
                    values = _smooth(values, 10)
                ax.plot(
                    series[x],
                    values,
                    color=TERM_COLORS.get(term, SERIES[0]) if single else run_color,
                    label=(term if len(tags) > 1 else None) if single else labels[run_idx],
                )
            if eval_key and history:
                points = [h for h in history if h.get(x) is not None]
                ax.plot(
                    [h[x] for h in points],
                    [h[eval_key] for h in points],
                    color=run_color,
                    marker="o",
                    markersize=5,
                    markeredgecolor=SURFACE,
                    label="measured" if single else labels[run_idx],
                )
                if single and eval_key == "mean_forward_speed":
                    ax.plot(
                        [h[x] for h in points],
                        [h["mean_v_cmd"] for h in points],
                        color=MUTED,
                        linewidth=1,
                        label="command",
                    )
        if eval_key == "survival_rate":
            ax.set_ylim(-0.05, 1.05)
        elif eval_key:
            ax.set_ylim(bottom=min(0.0, ax.get_ylim()[0]))  # speed reads against zero
        if eval_key:
            ax.set_xlim(left=0)
        if len(ax.get_legend_handles_labels()[0]) > 1:
            ax.legend(loc="best")
        ax.set_xlabel("environment steps" if x == "steps" else "wall-clock minutes")
        if x == "steps":
            ax.xaxis.set_major_formatter(_compact)
    for ax in axes.flat[len(panels) :]:
        ax.set_visible(False)
    fig.suptitle(labels[0] if single else "Run comparison", x=0.01, ha="left", fontweight="bold")
    fig.tight_layout()
    return _save(fig, out)


# --- one rollout ---


def _contact_spans(contact: np.ndarray, t: np.ndarray, dt: float) -> list[tuple[float, float]]:
    """(start, duration) of each stretch where a foot is on the ground."""
    padded = np.concatenate([[False], contact, [False]]).astype(int)
    edges = np.flatnonzero(np.diff(padded))
    return [(t[a] - dt, (b - a) * dt) for a, b in zip(edges[::2], edges[1::2], strict=True)]


def plot_rollout(trace: dict, out: Path, title: str = "") -> Path:
    """One episode over time: speed vs command, base height, gait diagram, top-down path."""
    t = trace["t"]
    dt = float(t[0])
    fig = plt.figure(figsize=(11, 8.8))
    ratios = [1.3, 0.8, 0.8, 1]
    grid = fig.add_gridspec(4, 2, width_ratios=[2.4, 1], height_ratios=ratios)
    ax_speed = fig.add_subplot(grid[0, 0])
    ax_heading = fig.add_subplot(grid[1, 0], sharex=ax_speed)
    ax_height = fig.add_subplot(grid[2, 0], sharex=ax_speed)
    ax_gait = fig.add_subplot(grid[3, 0], sharex=ax_speed)
    ax_path = fig.add_subplot(grid[:, 1])

    ax_speed.set_title("Forward speed in the body frame (m/s)")
    ax_speed.plot(t, trace["forward_speed"], color=SERIES[0], label="measured")
    ax_speed.step(t, trace["v_cmd"], color=INK_SOFT, linewidth=1.2, where="post", label="target")

    ax_heading.set_title("Heading (degrees; 0 = the world x axis)")
    ax_heading.plot(t, np.degrees(trace["yaw"]), color=SERIES[0], label="measured")
    target = np.degrees(trace["heading_cmd"])
    ax_heading.step(t, target, color=INK_SOFT, linewidth=1.2, where="post", label="target")

    ax_height.set_title("Base height (m)")
    ax_height.plot(t, trace["height"], color=SERIES[0])
    ax_height.axhline(trace["standing_height"], color=MUTED, linewidth=1)
    ax_height.annotate(
        "standing height",
        (t[-1], trace["standing_height"]),
        xytext=(-4, 4),
        textcoords="offset points",
        ha="right",
        color=INK_SOFT,
        fontsize=8,
    )

    ax_gait.set_title("Gait: foot on the ground")
    for row in range(len(LEGS)):
        spans = _contact_spans(trace["foot_contacts"][:, row], t, dt)
        ax_gait.broken_barh(spans, (row - 0.3, 0.6), color=SERIES[0], linewidth=0)
    ax_gait.set_yticks(range(len(LEGS)), LEGS)
    ax_gait.invert_yaxis()
    ax_gait.grid(axis="y", visible=False)
    ax_gait.set_xlabel("time (s)")
    for ax in (ax_speed, ax_heading, ax_height):
        ax.tick_params(labelbottom=False)

    pushes = t[trace["pushed"]]
    for ax in (ax_speed, ax_heading, ax_height, ax_gait):
        for push_t in pushes:
            ax.axvline(push_t, color=SERIES[1], linewidth=1, alpha=0.7)
    if len(pushes):
        ax_speed.plot([], [], color=SERIES[1], linewidth=1, label="push")
    # Legend on the title line, clear of the data.
    ax_speed.legend(loc="lower right", bbox_to_anchor=(1.0, 1.0), ncols=3, borderaxespad=0.2)

    ax_path.set_title("Path from above (m)")
    ax_path.plot(trace["x"], trace["y"], color=SERIES[0])
    ax_path.plot(trace["x"][0], trace["y"][0], "o", color=INK_SOFT, markersize=7, label="start")
    ax_path.plot(
        trace["x"][-1],
        trace["y"][-1],
        "X" if trace["fell"] else "o",
        color=SERIES[1],
        markersize=8,
        markeredgecolor=SURFACE,
        markeredgewidth=1.5,
        label="fell here" if trace["fell"] else "end",
    )
    ax_path.set_aspect("equal", adjustable="datalim")
    ax_path.set_xlabel("x (m), initial heading")
    ax_path.set_ylabel("y (m)")
    ax_path.legend(loc="best")

    if title:
        fig.suptitle(title, x=0.01, ha="left", fontweight="bold")
    fig.tight_layout()
    return _save(fig, out)


# --- sweeps ---


def plot_sweep(param: str, values: list[float], results: dict[str, list[dict]], out: Path) -> Path:
    """Eval results against one swept env setting, one line per policy.

    Left: forward speed (with the y = x target when sweeping v_cmd). Right: survival rate.
    """
    names = {"v_cmd": "commanded speed (m/s)", "push_speed": "push speed (m/s)"}
    fig, (ax_speed, ax_survive) = plt.subplots(1, 2, figsize=(10, 3.6))
    ax_speed.set_title("Forward speed (m/s)")
    ax_survive.set_title("Episodes survived (fraction)")
    if param == "v_cmd":
        ax_speed.plot(values, values, color=MUTED, linewidth=1, label="target (speed = command)")
    for idx, (label, rows) in enumerate(results.items()):
        color = SERIES[idx % len(SERIES)]
        style = {"color": color, "marker": "o", "markersize": 6, "markeredgecolor": SURFACE}
        ax_speed.plot(values, [r["mean_forward_speed"] for r in rows], label=label, **style)
        ax_survive.plot(values, [r["survived"] / r["episodes"] for r in rows], label=label, **style)
    ax_survive.set_ylim(-0.05, 1.05)
    for ax in (ax_speed, ax_survive):
        ax.set_xlabel(names.get(param, param))
        ax.set_xticks(values)
    # One legend for both panels, below them.
    handles, labels = ax_speed.get_legend_handles_labels()
    fig.legend(handles, labels, loc="upper center", bbox_to_anchor=(0.5, 0.02), ncols=len(labels))
    fig.tight_layout()
    return _save(fig, out)
