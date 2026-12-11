"""Staleness router trained on realistic stale examples (fewer false alarms, fewer planner calls).

The original router (stale_router.py) learns from a state + a RANDOM wrong subtask, half the time.
In a real rollout a stale prompt is almost always the subtask the robot JUST FINISHED, right at a
subtask change, and stale steps are rare. This script changes only the training examples:

  1. Stale example = the previous subtask (prob --p-prev); otherwise a random other subtask
     (covers planner mistakes and the puck slipping back to an earlier stage).
  2. (Optional, off by default) realistic base rate: --prior below 0.5 down-weights stale examples.
     Careful: combined with rollout.py's fixed --stale-threshold 0.8 this can stop the router from
     ever firing (seen in a CPU test on fake features), so it is off for the main comparison.
  3. States within a hair of the expert's switch thresholds (2 cm, 4/5 cm, gripper 0.73) get
     weight --boundary-weight: their label flips on tiny noise, and they are where the old router
     keeps firing.

Same features (layer-k, computed every step anyway), same head (make_stale_head), same split by
episode, same checkpoint format, so rollout.py --stale-router loads it unchanged.

If --compare points at the old router's checkpoint, both routers are scored on the same
realistic test set (fresh prompts vs. previous-subtask prompts).

Outputs: <out>/stale_layer<k>.pt and results.json.
Usage: python src/stale_router_realistic.py [--model Qwen/Qwen3-1.7B] [--layers 16] [--states 40000]
Needs a GPU.
"""

import argparse
import json
import os
import warnings

import numpy as np
import torch
from torch import nn

from common import obs_to_prompt
from planner import SUBTASKS
from qwen import layer_features_bucketed, load_qwen
from stale_router import make_stale_head
from train_heads import split_episodes

warnings.filterwarnings("ignore")
TASKS_WITH_STAGES = ["push-v3", "pick-place-v3"]


def near_boundary(task, obs):
    """True if the state sits within a small margin of one of the expert's subtask thresholds
    (same quantities as expert_subtask in common.py)."""
    obs = np.asarray(obs)
    hand, gripper, puck = obs[0:3], obs[3], obs[4:7] + np.array([-0.005, 0, 0])
    if abs(np.linalg.norm(hand[:2] - puck[:2]) - 0.02) < 0.005:
        return True
    z_thr = 0.04 if task == "push-v3" else 0.05
    if abs(abs(hand[2] - puck[2]) - z_thr) < 0.01:
        return True
    return task == "pick-place-v3" and abs(gripper - 0.73) < 0.05


def stale_subtask(task, truth, rng, p_prev):
    order = SUBTASKS[task]
    i = order.index(truth)
    if i > 0 and rng.random() < p_prev:
        return order[i - 1], True
    return str(rng.choice([s for s in order if s != truth])), False


def train(x, y, w, train_m, val_m, device, epochs=30, seed=0):
    """Weighted BCE, keep the epoch with the lowest weighted val loss. Returns (head, mean, std)."""
    torch.manual_seed(seed)
    mean, std = x[train_m].mean(0), x[train_m].std(0)
    std[std < 1e-6] = 1.0
    xs = torch.tensor((x - mean) / std, dtype=torch.float32, device=device)
    ys = torch.tensor(y, dtype=torch.float32, device=device)
    ws = torch.tensor(w, dtype=torch.float32, device=device)
    tr = torch.tensor(np.where(train_m)[0], device=device)
    va = torch.tensor(np.where(val_m)[0], device=device)
    head = make_stale_head(x.shape[1]).to(device)
    opt = torch.optim.AdamW(head.parameters(), lr=1e-3, weight_decay=1e-4)
    bce = nn.functional.binary_cross_entropy_with_logits
    best, best_state = float("inf"), None
    for _ in range(epochs):
        head.train()
        for idx in tr[torch.randperm(len(tr), device=device)].split(512):
            loss = (bce(head(xs[idx])[:, 0], ys[idx], reduction="none") * ws[idx]).sum() / ws[idx].sum()
            opt.zero_grad()
            loss.backward()
            opt.step()
        head.eval()
        with torch.no_grad():
            v = (bce(head(xs[va])[:, 0], ys[va], reduction="none") * ws[va]).sum().item() / ws[va].sum().item()
        if v < best:
            best, best_state = v, {k: t.clone() for k, t in head.state_dict().items()}
    head.load_state_dict(best_state)
    return head, mean, std


@torch.no_grad()
def predict(head, mean, std, x, device):
    xs = torch.tensor((x - mean) / std, dtype=torch.float32, device=device)
    return torch.sigmoid(head(xs)[:, 0]).cpu().numpy()


def score(p, y, prev, test):
    """Rates on the realistic test set: fresh prompts vs. previous-subtask prompts."""
    out = {}
    for thr in (0.5, 0.8):
        fire = p > thr
        out[f"thr{thr}"] = {"false_alarm_fresh": float(fire[test & (y == 0)].mean()),
                            "catches_prev_subtask": float(fire[test & (y == 1) & prev].mean())}
    return out


def load_old(path, device):
    ckpt = torch.load(path, weights_only=False)
    head = make_stale_head(len(ckpt["mean"])).to(device).eval()
    head.load_state_dict(ckpt["state_dict"])
    return ckpt["layer"], head, ckpt["mean"], ckpt["std"]


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--model", default="Qwen/Qwen3-1.7B")
    parser.add_argument("--data", default="outputs/data_d1")
    parser.add_argument("--layers", nargs="+", type=int, default=[16])
    parser.add_argument("--states", type=int, default=40000, help="states sampled (x2 prompts)")
    parser.add_argument("--p-prev", type=float, default=0.8, help="chance a stale example is the previous subtask")
    parser.add_argument("--prior", type=float, default=0.5, help="share of stale examples the router should expect (0.5 = no reweighting)")
    parser.add_argument("--boundary-weight", type=float, default=0.3)
    parser.add_argument("--compare", default=None, help="old router checkpoint to score on the same test set")
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--out", default=None, help="default: outputs/routers/<model>-realistic")
    args = parser.parse_args()
    args.out = args.out or os.path.join("outputs/routers", args.model.split("/")[-1] + "-realistic")
    os.makedirs(args.out, exist_ok=True)
    device = "cuda"
    rng = np.random.default_rng(args.seed)

    rows = [json.loads(line) for t in TASKS_WITH_STAGES for line in open(os.path.join(args.data, f"{t}.jsonl"))]
    rows = [rows[i] for i in rng.choice(len(rows), size=min(args.states, len(rows)), replace=False)]
    prompts, labels, weights, prev, episodes, tasks = [], [], [], [], [], []
    w_stale = args.prior / (1 - args.prior)  # 1:1 pairs reweighted to the target prior
    for r in rows:
        wb = args.boundary_weight if near_boundary(r["task"], r["obs"]) else 1.0
        wrong, is_prev = stale_subtask(r["task"], r["subtask"], rng, args.p_prev)
        for subtask, label, w, p in [(r["subtask"], 0, wb, False), (wrong, 1, wb * w_stale, is_prev)]:
            prompts.append(obs_to_prompt(r["obs"], r["task"], subtask))
            labels.append(label)
            weights.append(w)
            prev.append(p)
            episodes.append(r["episode_id"])
            tasks.append(r["task"])
    y, w, prev = np.array(labels), np.array(weights), np.array(prev)
    episodes, tasks = np.array(episodes), np.array(tasks)
    train_m, val_m, test_m = split_episodes(episodes, tasks, args.seed)
    print(f"{len(prompts)} prompts ({train_m.sum()} train / {val_m.sum()} val / {test_m.sum()} test); "
          f"{prev[y == 1].mean():.0%} of stale examples are the previous subtask; "
          f"{(w < 1).mean():.0%} of prompts near a switch threshold")

    old = load_old(args.compare, device) if args.compare else None
    layers = sorted(set(args.layers) | ({old[0]} if old else set()))
    tok, model = load_qwen(args.model)
    feats = layer_features_bucketed(model, tok, prompts, layers)

    results = {}
    for k in args.layers:
        x = feats[k].cpu().numpy()
        head, mean, std = train(x, y, w, train_m, val_m, device, seed=args.seed)
        results[f"new_layer{k}"] = score(predict(head, mean, std, x, device), y, prev, test_m)
        torch.save({"layer": k, "state_dict": head.state_dict(), "mean": mean, "std": std,
                    "trained_by": "stale_router_realistic.py", "args": vars(args)},
                   os.path.join(args.out, f"stale_layer{k}.pt"))
    if old:
        k, head, mean, std = old
        results[f"old_layer{k}"] = score(predict(head, mean, std, feats[k].cpu().numpy(), device), y, prev, test_m)

    print("\nRealistic test set (held-out episodes): fresh prompts vs. previous-subtask prompts")
    for name, r in results.items():
        for thr, s in r.items():
            print(f"  {name:<14} {thr}: false alarms on fresh {s['false_alarm_fresh']:.1%}, "
                  f"catches previous-subtask {s['catches_prev_subtask']:.1%}")
    with open(os.path.join(args.out, "results.json"), "w") as f:
        json.dump({"args": vars(args), "results": results}, f, indent=2)
    print(f"Saved router(s) and results.json to {args.out}")


if __name__ == "__main__":
    main()
