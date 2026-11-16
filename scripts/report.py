"""Build runs/report.html: every run on one page, with numbers, training curves, and replays.

For each finished run this evaluates one episode (rollout plot), plots the training curves,
and with --gifs records a short clip. Images go to runs/report/<run_id>/; open the page in a
browser. Runs that already have their images are skipped unless --refresh is given.

Examples:
  python3 scripts/report.py                 # tables and plots
  python3 scripts/report.py --gifs          # also a 6 s clip per run (~10 s each)
"""

import argparse
import html
import time
from pathlib import Path

from quadruped.evaluation import trace_episode
from quadruped.plotting import plot_rollout, plot_training
from quadruped.runs import RUNS_DIR, list_runs

EVAL_SEED = 10_000
CLIP_SECONDS = 6.0

CSS = """
:root { --ink:#0b0b0b; --soft:#52514e; --muted:#898781; --line:#e1e0d9; --page:#f9f9f7;
        --card:#fcfcfb; --blue:#2a78d6; --orange:#eb6834; --good:#006300; }
* { box-sizing: border-box; }
body { margin:0; background:var(--page); color:var(--ink);
       font:15px/1.5 system-ui,-apple-system,"Segoe UI",sans-serif; }
main { max-width:1120px; margin:0 auto; padding:32px 16px 64px; }
h1 { font-size:28px; margin:0 0 4px; } h2 { font-size:18px; margin:40px 0 12px; }
.sub { color:var(--soft); margin:0 0 24px; }
.tiles { display:grid; grid-template-columns:repeat(auto-fit,minmax(170px,1fr)); gap:12px; }
.tile, .card { background:var(--card); border:1px solid var(--line); border-radius:12px; }
.tile { padding:14px 16px; } .tile b { display:block; font-size:26px; font-weight:600; }
.tile span { color:var(--soft); font-size:13px; }
.scroll { overflow-x:auto; border:1px solid var(--line); border-radius:12px;
          background:var(--card); }
table { border-collapse:collapse; width:100%; font-size:14px; }
th, td { padding:9px 12px; text-align:right; white-space:nowrap;
         border-bottom:1px solid var(--line); }
th { color:var(--soft); font-weight:500; } th:first-child, td:first-child { text-align:left; }
tr:last-child td { border-bottom:0; } td.num { font-variant-numeric:tabular-nums; }
th:nth-child(4), td.text { text-align:left; }
.media { align-items:start; }
a { color:var(--blue); text-decoration:none; } a:hover { text-decoration:underline; }
.card { padding:18px; margin:16px 0; } .card h3 { margin:0; font-size:16px; }
.card p { margin:4px 0 14px; color:var(--soft); }
.media { display:grid; grid-template-columns:repeat(auto-fit,minmax(320px,1fr)); gap:12px; }
.media img { width:100%; border:1px solid var(--line); border-radius:8px; display:block; }
.media figure { margin:0; } figcaption { color:var(--muted); font-size:12px; margin-top:4px; }
.pill { display:inline-block; padding:1px 8px; border-radius:99px; font-size:12px;
        background:#eef4fc; color:#184f95; margin-left:6px; vertical-align:2px; }
"""


def describe_env(env: dict, short: bool = False) -> str:
    v_cmd = env.get("v_cmd", 0.0)
    speed = f"{v_cmd[0]:g} to {v_cmd[1]:g} m/s" if isinstance(v_cmd, list) else f"{v_cmd:g} m/s"
    push = env.get("push_speed", 0.0)
    if short:
        parts = [speed, f"push {push:g}" if push else "no pushes"]
    else:
        parts = [f"speed target {speed}", f"pushes {push:g} m/s" if push else "no pushes"]
    if env.get("heading_hold"):
        parts.append("heading hold")
    if env.get("randomize_physics"):
        parts.append("physics rand." if short else "randomized physics")
    return (" · " if short else ", ").join(parts)


def number(value, fmt: str) -> str:
    return "–" if value is None else format(value, fmt)


def table_row(row: dict) -> str:
    policy, heldout = row.get("policy") or {}, row.get("heldout") or {}
    survived = f"{policy['survived']}/{policy['episodes']}" if policy else row["status"]
    held = f"{heldout['survived']}/{heldout['episodes']}" if heldout else "–"
    name = html.escape(row["run"])
    link = f'<a href="#{name}">{name}</a>' if policy else name
    cells = [
        (link, ""),
        (row["algo"].upper(), ""),
        (number(row["steps"], ",d"), "num"),
        (html.escape(describe_env(row["env"], short=True)), "text"),
        (survived, "num"),
        (number(policy.get("mean_forward_speed", policy.get("mean_speed")), "+.2f"), "num"),
        (number(policy.get("speed_rmse"), ".2f"), "num"),
        (number(policy.get("mean_heading_error_deg"), ".0f"), "num"),
        (number(policy.get("mean_return"), ".0f"), "num"),
        (held, "num"),
    ]
    return "<tr>" + "".join(f'<td class="{cls}">{text}</td>' for text, cls in cells) + "</tr>"


def build_media(row: dict, runs_dir: Path, out_dir: Path, gifs: bool, refresh: bool) -> dict:
    """Make (or reuse) the images for one run. Returns {kind: path relative to runs_dir}."""
    run_dir = runs_dir / row["run"]
    media_dir = out_dir / row["run"]
    media_dir.mkdir(parents=True, exist_ok=True)
    media = {}
    training = media_dir / "training.png"
    if refresh or not training.exists():
        try:
            plot_training([run_dir], training)
        except ValueError:  # no logs
            pass
    if training.exists():
        media["training"] = training
    rollout, clip = media_dir / "rollout.png", media_dir / "demo.gif"
    if refresh or not rollout.exists():
        episode = trace_episode(str(run_dir), EVAL_SEED, row["env"])
        plot_rollout(episode["trace"], rollout, f"{row['run']}  (seed {EVAL_SEED})")
    if gifs and (refresh or not clip.exists()):
        trace_episode(str(run_dir), EVAL_SEED, row["env"], gif=clip, seconds=CLIP_SECONDS)
    if rollout.exists():
        media["rollout"] = rollout
    if clip.exists():
        media["clip"] = clip
    return {kind: path.relative_to(runs_dir) for kind, path in media.items()}


def card(row: dict, media: dict) -> str:
    policy = row["policy"]
    legs = "  ".join(f"{leg} {duty:.2f}" for leg, duty in policy.get("leg_duty", {}).items())
    facts = [
        f"survived {policy['survived']}/{policy['episodes']}",
        f"forward {policy.get('mean_forward_speed', policy['mean_speed']):+.2f} m/s",
        f"return {policy['mean_return']:.0f}",
    ]
    if legs:
        facts.append(f"time on the ground per foot: {legs}")
    captions = {
        "clip": "Replay of the first 6 s of an eval episode",
        "rollout": "One eval episode: speed, heading, height, gait, path",
        "training": "Training curves",
    }
    figures = "".join(
        f'<figure><a href="{media[kind]}"><img src="{media[kind]}" alt="{captions[kind]}" '
        f'loading="lazy"></a><figcaption>{captions[kind]}</figcaption></figure>'
        for kind in ("clip", "rollout", "training")
        if kind in media
    )
    name = html.escape(row["run"])
    return (
        f'<section class="card" id="{name}"><h3>{name}'
        f'<span class="pill">{row["algo"].upper()}</span></h3>'
        f"<p>Trained on: {html.escape(describe_env(row['env']))}. "
        f"Eval: {html.escape('; '.join(facts))}.</p>"
        f'<div class="media">{figures}</div></section>'
    )


def build(runs_dir: Path, gifs: bool, refresh: bool) -> Path:
    rows = list_runs(runs_dir)
    finished = [r for r in rows if r.get("policy")]
    out_dir = runs_dir / "report"
    cards = []
    for row in finished:
        print(f"{row['run']} ...", flush=True)
        cards.append(card(row, build_media(row, runs_dir, out_dir, gifs, refresh)))

    tiles = [
        (len(rows), "runs logged"),
        (len(finished), "finished with an eval"),
        (f"{sum(r['steps'] or 0 for r in rows) / 1e6:.1f}M", "environment steps trained"),
    ]
    walkers = [r for r in finished if "mean_forward_speed" in r["policy"]]
    if walkers:
        best = max(walkers, key=lambda r: r["policy"]["mean_forward_speed"])
        tiles.append((f"{best['policy']['mean_forward_speed']:.2f} m/s", "fastest forward speed"))
    tile_html = "".join(f'<div class="tile"><b>{v}</b><span>{k}</span></div>' for v, k in tiles)
    header = (
        "<tr><th>Run</th><th>Algo</th><th>Steps</th><th>Trained on</th><th>Survived</th>"
        "<th>Forward m/s</th><th>Speed error</th><th>Off heading (deg)</th><th>Return</th>"
        "<th>Held-out</th></tr>"
    )
    page = f"""<!doctype html>
<html lang="en"><head><meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<title>Quadruped runs</title><style>{CSS}</style></head>
<body><main>
<h1>Quadruped runs</h1>
<p class="sub">Unitree A1 in PyBullet, trained with Stable-Baselines3. Built
{time.strftime("%Y-%m-%d %H:%M")} from <code>{html.escape(str(runs_dir))}/</code>. Eval numbers
are the final model on seeds 10000-10009, in the env each run was trained in.</p>
<div class="tiles">{tile_html}</div>
<h2>All runs</h2>
<div class="scroll"><table>{header}{"".join(table_row(r) for r in rows)}</table></div>
<h2>Finished runs</h2>
{"".join(cards) or "<p class='sub'>No finished runs yet.</p>"}
</main></body></html>
"""
    out = runs_dir / "report.html"
    out.write_text(page)
    return out


def main() -> None:
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    parser.add_argument("--runs-dir", type=Path, default=RUNS_DIR)
    parser.add_argument("--gifs", action="store_true", help="also record a 6 s clip per run")
    parser.add_argument("--refresh", action="store_true", help="redo images that already exist")
    args = parser.parse_args()
    if not args.runs_dir.is_dir():
        parser.exit(1, f"error: no directory {args.runs_dir}\n")
    print(f"wrote {build(args.runs_dir, args.gifs, args.refresh)}")


if __name__ == "__main__":
    main()
