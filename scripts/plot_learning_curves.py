#!/usr/bin/env python3
"""Learning curves from train_hydronaut's CSV logs.

    scripts/plot_learning_curves.py RUN_DIR [RUN_DIR ...] [--out curves.png] [--smooth 25]

Each RUN_DIR holds training_log.csv and eval_log.csv (train_hydronaut --log-dir RUN_DIR).
With several run directories (e.g. one per training seed) the evaluation panels show the
mean +- standard deviation across runs, so a curve is never presented as evidence from a
single seed. Needs numpy and matplotlib.

Panels
  1. training reward per episode (smoothed), coloured by the level being trained
  2. training survival (frames) and treasure collections
  3. value diagnostics: mean Q, max |Q|, mean |TD error|, loss (log scale)
  4. frozen-policy evaluation reward on EVERY level during training (curriculum retention)
  5. frozen-policy evaluation survival (frames) on every level
  6. frozen-policy evaluation completion rate (reached the time limit alive)
"""
import argparse
import csv
import sys
from pathlib import Path

import numpy as np

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt


def read_csv(path):
    with open(path, newline="") as f:
        rows = list(csv.DictReader(f))
    cols = {}
    for key in rows[0].keys():
        try:
            cols[key] = np.array([float(r[key]) for r in rows])
        except ValueError:
            cols[key] = np.array([r[key] for r in rows])
    return cols


def smooth(y, k):
    if k <= 1 or len(y) < 2:
        return y
    k = min(k, len(y))
    kernel = np.ones(k) / k
    pad = np.pad(y, (k // 2, k - 1 - k // 2), mode="edge")
    return np.convolve(pad, kernel, mode="valid")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("runs", nargs="+")
    ap.add_argument("--out", default="learning_curves.png")
    ap.add_argument("--smooth", type=int, default=25)
    args = ap.parse_args()

    train = [read_csv(Path(r) / "training_log.csv") for r in args.runs]
    evals = []
    for r in args.runs:
        p = Path(r) / "eval_log.csv"
        evals.append(read_csv(p) if p.exists() and p.stat().st_size > 60 else None)

    colors = {1: "tab:blue", 2: "tab:orange", 3: "tab:green"}
    fig, ax = plt.subplots(2, 3, figsize=(18, 9))
    title = f"Hydronaut DQN learning curves ({len(args.runs)} run{'s' if len(args.runs) > 1 else ''}: " \
            + ", ".join(Path(r).name for r in args.runs) + ")"
    fig.suptitle(title)

    # 1. training reward, coloured by level (first run in colour; others thin grey)
    for i, t in enumerate(train):
        ep = t["episode"]
        y = smooth(t["reward"], args.smooth)
        if i == 0:
            for lvl in (1, 2, 3):
                m = t["level"] == lvl
                if m.any():
                    ax[0, 0].plot(ep[m], y[m], color=colors[lvl], label=f"level {lvl}")
        else:
            ax[0, 0].plot(ep, y, color="grey", alpha=0.5, lw=0.8)
    ax[0, 0].set(title=f"training episode reward (moving avg {args.smooth})", xlabel="episode", ylabel="reward")
    ax[0, 0].legend()

    # 2. survival + treasures
    for i, t in enumerate(train):
        ep = t["episode"]
        ax[0, 1].plot(ep, smooth(t["frames"], args.smooth), color="tab:purple", alpha=1 if i == 0 else 0.4)
    ax[0, 1].set(title="training survival (frames)", xlabel="episode", ylabel="frames")
    tr = ax[0, 1].twinx()
    for i, t in enumerate(train):
        tr.plot(t["episode"], smooth(t["treasures"], args.smooth), color="tab:red", alpha=1 if i == 0 else 0.4)
    tr.set_ylabel("treasures / episode", color="tab:red")

    # 3. value diagnostics
    t = train[0]
    ep = t["episode"]
    ax[0, 2].plot(ep, smooth(t["mean_q"], args.smooth), label="mean Q")
    ax[0, 2].plot(ep, smooth(t["max_abs_q"], args.smooth), label="max |Q|")
    ax[0, 2].plot(ep, smooth(t["mean_abs_td"], args.smooth), label="mean |TD|")
    ax[0, 2].plot(ep, smooth(t["mean_loss"], args.smooth), label="loss")
    ax[0, 2].set(title="value diagnostics (first run)", xlabel="episode", yscale="symlog")
    ax[0, 2].legend()

    # 4-6. frozen-policy evaluation per level
    def eval_panel(a, key, ylabel, title):
        any_data = False
        for lvl in (1, 2, 3):
            series = []
            xs = None
            for e in evals:
                if e is None:
                    continue
                m = e["level"] == lvl
                series.append(e[key][m])
                xs = e["train_episode"][m]
            if not series:
                continue
            n = min(len(s) for s in series)
            arr = np.array([s[:n] for s in series])
            mean, sd = arr.mean(0), arr.std(0)
            a.plot(xs[:n], mean, "-o", color=colors[lvl], ms=3, label=f"level {lvl}")
            if len(series) > 1:
                a.fill_between(xs[:n], mean - sd, mean + sd, color=colors[lvl], alpha=0.2)
            any_data = True
        a.set(title=title, xlabel="training episode", ylabel=ylabel)
        if any_data:
            a.legend()

    eval_panel(ax[1, 0], "mean_reward", "reward", "frozen-policy eval reward, ALL levels")
    eval_panel(ax[1, 1], "mean_frames", "frames survived", "frozen-policy eval survival")
    eval_panel(ax[1, 2], "completion_rate", "completion rate", "eval completion rate (alive at time limit)")

    fig.tight_layout(rect=(0, 0, 1, 0.96))
    fig.savefig(args.out, dpi=110)
    print(f"wrote {args.out}")


if __name__ == "__main__":
    sys.exit(main())
