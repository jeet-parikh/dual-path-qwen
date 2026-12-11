"""Figures for the 2026-12-10 results: realistic staleness router and serving benchmark.

  router_calls.png     planner calls per push episode, split into calls that changed the subtask and
                       calls that repeated the previous answer, for each planner trigger (+ success)
  router_offline.png   old vs. new staleness router on held-out states: catches vs. false alarms
  serve_throughput.png instructions per minute, 1 robot vs. 16 robots, for the four serving setups
  serve_stall.png      longest wait between two actions of one robot with 16 robots (log scale)

Reads outputs/rollouts/*, outputs/routers/Qwen3-1.7B-realistic/results.json, outputs/serve_bench/*.json.
Usage: python src/plot_router_serve.py [--figures figures]
"""

import argparse
import glob
import json
import os

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

BLUE, ORANGE = "#2a78d6", "#eb6834"  # validated pair (dataviz validator, light surface)
INK, INK2, SURFACE = "#0b0b0b", "#52514e", "#fcfcfb"
plt.rcParams.update({"font.size": 10, "axes.edgecolor": INK2, "axes.labelcolor": INK, "xtick.color": INK2,
                     "ytick.color": INK2, "figure.facecolor": SURFACE, "axes.facecolor": SURFACE,
                     "savefig.facecolor": SURFACE})

TRIGGERS = [  # label, rollout dirs (seeds 10000-10019 together)
    ("Every 25 steps", ["Qwen3-1.7B-planner-every25-thrNone", "r2_every25"]),
    ("Old staleness\nrouter", ["Qwen3-1.7B-planner-every0-thrNone-stale", "r2_stale"]),
    ("Hybrid: old router\n+ every 50", ["r2_hybrid"]),
    ("New staleness\nrouter", ["Qwen3-1.7B-realistic-push-v3-thr0.8"]),
]
SETUPS = [("hf_shared", "HF, one shared\nmodel (today)"), ("hf_split", "HF, two models"),
          ("vllm_dup", "vLLM, shared design\n(duplicate copy)"), ("vllm_split", "vLLM, two models")]


def clean(ax, axis="y"):
    ax.spines[["top", "right"]].set_visible(False)
    ax.grid(axis=axis, alpha=0.25, lw=0.8)
    ax.set_axisbelow(True)


def episodes(dirs, rollouts):
    eps = []
    for d in dirs:
        for f in glob.glob(os.path.join(rollouts, d, "mlp_layer16_*.jsonl")):
            eps += [json.loads(line) for line in open(f)]
    return eps


def router_calls(rollouts, out):
    rows = []
    for label, dirs in TRIGGERS:
        eps = episodes(dirs, rollouts)
        n = len(eps)
        repeated = sum(c["answer"] == p["answer"] for e in eps
                       for p, c in zip(e["planner_log"], e["planner_log"][1:]))
        total = sum(len(e["planner_log"]) for e in eps)
        rows.append((label, (total - repeated) / n, repeated / n, sum(e["success"] for e in eps), n))
    fig, ax = plt.subplots(figsize=(7.2, 4.0))
    x = range(len(rows))
    changed = [r[1] for r in rows]
    same = [r[2] for r in rows]
    ax.bar(x, changed, width=0.55, color=BLUE, label="changed the subtask (or first call)")
    ax.bar(x, same, width=0.55, bottom=[c + 0.08 for c in changed], color=ORANGE,
           label="repeated the previous answer (wasted)")
    for i, (_, c, s, succ, n) in enumerate(rows):
        ax.text(i, c + s + 0.35, f"{c + s:.1f}", ha="center", fontsize=10, color=INK, fontweight="bold")
        ax.text(i, c / 2, f"{c:.1f}", ha="center", va="center", fontsize=8.5, color="white")
        ax.text(i, c + 0.08 + s / 2, f"{s:.1f}", ha="center", va="center", fontsize=8.5, color="white")
    ax.set_xticks(list(x), [f"{r[0]}\n{r[3]}/{r[4]} succeed" for r in rows], fontsize=9)
    ax.set_ylabel("Planner calls per episode")
    ax.set_ylim(0, max(c + s for _, c, s, _, _ in rows) * 1.15)
    clean(ax)
    ax.legend(frameon=False, fontsize=8.5, loc="upper right")
    ax.set_title("Planner calls per push episode, by planner trigger (20 episodes each)",
                 fontsize=10.5, loc="left", color=INK)
    fig.text(0.01, -0.1, "About 5 calls per episode change the subtask under every trigger; the triggers differ "
             "mainly in wasted calls.\nSuccess differences of 1–3 episodes out of 20 are within noise.",
             fontsize=8, color=INK2)
    fig.savefig(out, dpi=200, bbox_inches="tight")
    plt.close(fig)


def router_offline(results_path, out):
    res = json.load(open(results_path))["results"]
    fig, ax = plt.subplots(figsize=(5.4, 4.0))
    for key, label, color, marker in [("old_layer16", "Old router (random wrong subtask)", ORANGE, "s"),
                                      ("new_layer16", "New router (previous subtask)", BLUE, "o")]:
        pts = [(res[key][t]["false_alarm_fresh"] * 100, res[key][t]["catches_prev_subtask"] * 100, t[3:])
               for t in ("thr0.5", "thr0.8")]
        ax.plot([p[0] for p in pts], [p[1] for p in pts], color=color, lw=2, marker=marker, ms=8,
                label=label, markeredgecolor=SURFACE, markeredgewidth=1.5)
        for fa, catch, thr in pts:
            ax.annotate(f"threshold {thr}", (fa, catch), textcoords="offset points", xytext=(8, -4),
                        fontsize=8.5, color=INK2)
    ax.set_xlabel("False alarms on correct subtasks (%)  ← better")
    ax.set_ylabel("Stale subtasks caught (%)  ↑ better")
    ax.set_xlim(0, 6.5)
    ax.set_ylim(78, 98)
    clean(ax, axis="both")
    ax.legend(frameon=False, fontsize=8.5, loc="lower right")
    ax.set_title("Staleness routers on held-out push/pick-place states", fontsize=10.5, loc="left", color=INK)
    fig.text(0.01, -0.03, "Stale = the subtask the robot just finished. The closed loop uses threshold 0.8.",
             fontsize=8, color=INK2)
    fig.savefig(out, dpi=200, bbox_inches="tight")
    plt.close(fig)


def load_serve(serve_dir):
    return {(r["setup"], r["robots"]): r for r in
            (json.load(open(p)) for p in glob.glob(os.path.join(serve_dir, "*_r*.json")))}


def serve_throughput(runs, out):
    fig, ax = plt.subplots(figsize=(7.2, 3.9))
    w = 0.36
    for j, (robots, color) in enumerate([(1, ORANGE), (16, BLUE)]):
        vals = [runs[(s, robots)]["stats"]["instructions_per_min"] for s, _ in SETUPS]
        xs = [i + (j - 0.5) * (w + 0.02) for i in range(len(SETUPS))]
        ax.bar(xs, vals, width=w, color=color, label=f"{robots} robot{'s' if robots > 1 else ''}")
        for xx, v in zip(xs, vals):
            ax.text(xx, v + 0.2, f"{v:.1f}", ha="center", fontsize=9, color=INK)
    ax.set_xticks(range(len(SETUPS)), [lab for _, lab in SETUPS], fontsize=9)
    ax.set_ylabel("Instructions completed per minute")
    clean(ax)
    ax.legend(frameon=False, fontsize=9, loc="upper left")
    ax.set_title("Serving throughput, one GPU (RTX 5000 Ada), Qwen3-1.7B planner + 16-layer executor",
                 fontsize=10.5, loc="left", color=INK)
    fig.text(0.01, -0.09, "Replayed multi-step instructions: 2.5 reasoning planner calls + 93 fast-path steps "
             "per instruction.\nHF = Hugging Face, one request at a time; vLLM batches requests.",
             fontsize=8, color=INK2)
    fig.savefig(out, dpi=200, bbox_inches="tight")
    plt.close(fig)


def fmt_ms(ms):
    return f"{ms / 1000:.0f} s" if ms >= 1000 else f"{ms:.0f} ms"


def serve_stall(runs, out):
    fig, ax = plt.subplots(figsize=(7.2, 3.0))
    vals = [runs[(s, 16)]["stats"]["reflex_stall_ms_max"] for s, _ in SETUPS]
    ys = list(range(len(SETUPS)))[::-1]
    ax.barh(ys, vals, height=0.55, color=BLUE)
    for y, v in zip(ys, vals):
        ax.text(v * 1.3, y, fmt_ms(v), va="center", fontsize=9.5, color=INK, fontweight="bold")
    ax.set_yticks(ys, [lab.replace("\n", " ") for _, lab in SETUPS], fontsize=9)
    ax.set_xscale("log")
    ax.set_xlim(1, 3e6)
    ax.set_xticks([1, 10, 100, 1e3, 1e4, 1e5, 1e6], ["1 ms", "10 ms", "100 ms", "1 s", "10 s", "100 s", "1000 s"])
    ax.set_xlabel("Longest wait between two consecutive actions of one robot (log scale)")
    clean(ax, axis="x")
    ax.set_title("Robot reaction gap with 16 robots sharing one GPU", fontsize=10.5, loc="left", color=INK)
    fig.text(0.01, -0.12, "With one shared Hugging Face model, a robot's 20 s planner call blocks every other "
             "robot's next move.", fontsize=8, color=INK2)
    fig.savefig(out, dpi=200, bbox_inches="tight")
    plt.close(fig)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--rollouts", default="outputs/rollouts")
    parser.add_argument("--router-results", default="outputs/routers/Qwen3-1.7B-realistic/results.json")
    parser.add_argument("--serve", default="outputs/serve_bench")
    parser.add_argument("--figures", default="figures")
    args = parser.parse_args()
    os.makedirs(args.figures, exist_ok=True)
    router_calls(args.rollouts, os.path.join(args.figures, "router_calls.png"))
    router_offline(args.router_results, os.path.join(args.figures, "router_offline.png"))
    runs = load_serve(args.serve)
    serve_throughput(runs, os.path.join(args.figures, "serve_throughput.png"))
    serve_stall(runs, os.path.join(args.figures, "serve_stall.png"))
    print(f"Saved router_calls, router_offline, serve_throughput, serve_stall to {args.figures}/")


if __name__ == "__main__":
    main()
