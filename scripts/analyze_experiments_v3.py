#!/usr/bin/env python3
"""Analysis of the experiments_v3 runs (numpy/scipy/matplotlib).

  analyze_experiments_v3.py select  RUN_DIR...                    best checkpoint of every run (validation)
  analyze_experiments_v3.py curves  --out FIG.png  CONFIG=RUN_DIR... [CONFIG=RUN_DIR...]
                                    validation learning curves, mean +- sd over the seeds of each CONFIG
                                    (a CONFIG may be given several times: its runs are pooled)
  analyze_experiments_v3.py diag    RUN_DIR...                    Q / target / TD / gradient / batch diagnostics
  analyze_experiments_v3.py test    --out DIR --episodes N [--seed S] [--idle-timeout]
                                    LABEL=MODEL.bin ...           frozen-policy evaluation on the HELD-OUT test
                                    seeds against random, heuristic and the schema-2 baseline model, with paired
                                    statistics against the heuristic

Nothing here selects anything on the test seeds: checkpoints are chosen by train_hydronaut on its validation
seeds; `test` only reports.
"""
import argparse, csv, glob, math, os, subprocess, sys
from collections import defaultdict
from pathlib import Path
import numpy as np

ROOT = Path(__file__).resolve().parent.parent
BUILD = Path(os.environ.get("BUILD_DIR", ROOT / "build-train"))
LEVELS = (1, 2, 3)
TEST_SEED = 9_000_001


def read_csv(path):
    with open(path, newline="") as f:
        return list(csv.DictReader(f))


# ───────────────────────────────── validation / selection ─────────────────────────────────
def validation(run):
    rows = read_csv(Path(run) / "validation_log.csv")
    by_ep = defaultdict(dict)
    for r in rows:
        by_ep[int(r["episode"])][int(r["level"])] = r
    return dict(sorted(by_ep.items()))


def cmd_select(a):
    print("| run | best episode | score (weakest level) | L1 norm | L2 norm | L3 norm | final-episode score |")
    print("|---|---|---|---|---|---|---|")
    for run in a.runs:
        v = validation(run)
        best = max(v, key=lambda e: float(v[e][1]["score"]))
        last = max(v)
        n = [float(v[best][l]["norm_improvement"]) for l in LEVELS]
        print(f"| {Path(run).name} | {best} | {float(v[best][1]['score']):.3f} | {n[0]:.2f} | {n[1]:.2f} | {n[2]:.2f} | {float(v[last][1]['score']):.3f} |")


def cmd_curves(a):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    groups = defaultdict(list)
    for item in a.groups:
        name, _, run = item.partition("=")
        groups[name].append(run)
    rows = [("norm_improvement", "paired improvement over the heuristic\n(units of the heuristic's reward std)"),
            ("dqn_reward", "mean reward"), ("dqn_frames", "mean survival (frames)"), ("dqn_treasures", "treasures per episode")]
    fig, axes = plt.subplots(len(rows), 4, figsize=(22, 14))
    for name, runs in groups.items():
        curves = defaultdict(lambda: defaultdict(list))   # (metric, level) -> episode -> values over runs
        score = defaultdict(list)
        for run in runs:
            for ep, lv in validation(run).items():
                score[ep].append(float(lv[1]["score"]))
                for l in LEVELS:
                    for m, _ in rows:
                        curves[(m, l)][ep].append(float(lv[l][m]))
        eps = sorted(score)
        for ri, (m, title) in enumerate(rows):
            for l in LEVELS:
                if m == "dqn_treasures" and l == 1:
                    continue
                ax = axes[ri][l - 1]
                mean = np.array([np.mean(curves[(m, l)][e]) for e in eps]); sd = np.array([np.std(curves[(m, l)][e]) for e in eps])
                ax.plot(eps, mean, label=f"{name} (n={len(runs)})"); ax.fill_between(eps, mean - sd, mean + sd, alpha=0.15)
                ax.set_title(f"level {l}: {title}", fontsize=9)
        ax = axes[0][3]
        mean = np.array([np.mean(score[e]) for e in eps]); sd = np.array([np.std(score[e]) for e in eps])
        ax.plot(eps, mean, label=name); ax.fill_between(eps, mean - sd, mean + sd, alpha=0.15)
        ax.set_title("checkpoint score = weakest level's normalised paired improvement", fontsize=9)
    for ax in axes.flat:
        ax.grid(alpha=0.3); ax.set_xlabel("training episode", fontsize=8)
    for l in LEVELS:
        axes[0][l - 1].axhline(0, color="k", lw=0.7)
    axes[0][3].axhline(0, color="k", lw=0.7)
    axes[3][0].axis("off"); axes[1][3].axis("off"); axes[2][3].axis("off"); axes[3][3].axis("off")
    axes[0][0].legend(fontsize=8)
    fig.suptitle("validation of the frozen policy on identical validation seeds (mean +- sd over training seeds)")
    fig.tight_layout()
    fig.savefig(a.out, dpi=100)
    print("wrote", a.out)


# ───────────────────────────────── diagnostics ─────────────────────────────────
def cmd_diag(a):
    for run in a.runs:
        run = Path(run)
        rows = read_csv(run / "diag_log.csv")
        by = defaultdict(list)
        for r in rows:
            by[int(r["level"])].append(r)
        print(f"\n### {run.name}")
        summ = {r["key"]: r["value"] for r in read_csv(run / "run_summary.csv")} if (run / "run_summary.csv").exists() else {}
        if summ:
            print("batch share L1/L2/L3: " + " / ".join(f"{100 * float(summ.get(f'batch_fraction_L{l}', 0)):.1f}%" for l in LEVELS)
                  + "   decisions L1/L2/L3: " + " / ".join(summ.get(f"decisions_L{l}", "?") for l in LEVELS))
        print("| level | window | q mean | q p99 | |q| max | target mean | target p99 | stored R mean | |TD| mean | |TD| p50 | |TD| p90 | |TD| p99 | mse | level grad norm | grad norm (all, pre-clip) | post-clip | clipped |")
        print("|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|")
        for l in LEVELS:
            rs = by[l]
            if not rs:
                continue
            third = max(1, len(rs) // 3)
            for name, sel in (("first third", rs[:third]), ("middle", rs[third:2 * third]), ("last third", rs[2 * third:])):
                if not sel:
                    continue
                f = lambda k: np.nanmean([float(r[k]) for r in sel])
                print(f"| {l} | {name} | {f('q_mean'):.1f} | {f('q_p99'):.1f} | {f('q_max_abs'):.0f} | {f('target_mean'):.1f} | {f('target_p99'):.1f} | "
                      f"{f('stored_return_mean'):.3f} | {f('td_abs_mean'):.2f} | {f('td_abs_p50'):.2f} | {f('td_abs_p90'):.2f} | {f('td_abs_p99'):.1f} | "
                      f"{f('mse'):.0f} | {f('level_grad_norm_mean'):.0f} | {f('grad_norm_mean'):.0f} | {f('clipped_grad_norm_mean'):.1f} | {100 * f('clip_fraction'):.0f}% |")
        rp = run / "replay_summary.csv"
        if rp.exists():
            print("\nstored returns in the replay at the end: level, size/capacity, mean, std, p01, p50, p99, min, max, mean duration, terminal fraction")
            for r in read_csv(rp):
                print(f"  L{r['level']}: {r['size']}/{r['capacity']}  {float(r['return_mean']):.3f} {float(r['return_std']):.3f} {float(r['return_p01']):.2f} "
                      f"{float(r['return_p50']):.3f} {float(r['return_p99']):.2f} {float(r['return_min']):.1f} {float(r['return_max']):.1f}  k={float(r['duration_mean']):.2f} term={float(r['terminal_fraction']):.3f}")
        tl = read_csv(run / "training_log.csv")
        for l in LEVELS:
            sel = [r for r in tl if int(r["level"]) == l]
            if not sel:
                continue
            last = sel[-len(sel) // 4:]
            act = np.array([[float(r[f"act{k}"]) for k in range(15)] for r in last]).sum(0)
            act /= act.sum()
            dirs = act.reshape(3, 5).sum(0); abil = act.reshape(3, 5).sum(1)
            print(f"  L{l} last quarter of training: reward {np.mean([float(r['reward']) for r in last]):.1f}, frames {np.mean([float(r['frames']) for r in last]):.0f}, "
                  f"treasures {np.mean([float(r['treasures']) for r in last]):.2f}, eps {float(last[-1]['epsilon']):.3f}; "
                  f"actions up/down/left/right/none {np.round(dirs, 2).tolist()}; none/dash/sonar {np.round(abil, 2).tolist()}")


# ───────────────────────────────── held-out test evaluation ─────────────────────────────────
def paired_ci(d, n_boot=10000, seed=1):
    d = np.asarray(d, float)
    n = len(d)
    mean = d.mean()
    se = d.std(ddof=1) / math.sqrt(n) if n > 1 else float("nan")
    from scipy import stats
    t = stats.t.ppf(0.975, n - 1) if n > 1 else float("nan")
    rng = np.random.default_rng(seed)
    idx = rng.integers(0, n, size=(n_boot, n))
    bs = d[idx].mean(1)
    return mean, se, (mean - t * se, mean + t * se), (float(np.percentile(bs, 2.5)), float(np.percentile(bs, 97.5)))


def load_eval(dirpath):
    rows = read_csv(Path(dirpath) / "eval_episodes.csv")
    out = defaultdict(lambda: defaultdict(list))   # policy -> level -> rows
    for r in rows:
        out[r["policy"]][int(r["level"])].append(r)
    return out


def run_eval(label_args, outdir, episodes, seed, idle):
    outdir.mkdir(parents=True, exist_ok=True)
    cmd = [str(BUILD / "evaluate_hydronaut"), "--episodes", str(episodes), "--seed", str(seed), "--csv-dir", str(outdir)] + label_args
    if idle:
        cmd.append("--idle-timeout")
    r = subprocess.run(cmd, cwd=ROOT, capture_output=True, text=True)
    if r.returncode != 0:
        raise SystemExit(f"evaluate_hydronaut failed: {r.stderr}\n{r.stdout}")
    (outdir / "stdout.txt").write_text(r.stdout)


def cmd_test(a):
    out = Path(a.out)
    if a.seed in range(1, 100000) and a.seed != TEST_SEED:
        print(f"note: test master seed {a.seed} (default {TEST_SEED})")
    models = dict(m.split("=", 1) for m in a.models)
    base = out / "_reference"
    ref_args = ["--policies", "random,heuristic"]
    if a.baseline_model:
        ref_args = ["--policies", "random,heuristic,baseline", "--baseline-model", a.baseline_model]
    run_eval(ref_args, base, a.episodes, a.seed, a.idle_timeout)
    data = {}
    ref = load_eval(base)
    for k in ref:
        data[k] = ref[k]
    for label, path in models.items():
        d = out / label
        if label.startswith(("A_", "A0_", "B_", "C_")) or path.endswith("#schema2"):   # schema-2 (55-input) models: explicit legacy path
            run_eval(["--policies", "baseline", "--baseline-model", path.replace("#schema2", ""), "--baseline-label", label], d, a.episodes, a.seed, a.idle_timeout)
        else:
            run_eval(["--policies", "dqn", "--model", path, "--label", label], d, a.episodes, a.seed, a.idle_timeout)
        data.update(load_eval(d))
    write_test_report(data, out, a.episodes, a.seed, a.idle_timeout)


def col(rows, name, cast=float):
    return np.array([cast(r[name]) for r in rows])


def action_split(rows):
    acts = np.array([[float(r[f"act{k}"]) for k in range(15)] for r in rows]).sum(0)
    acts /= max(acts.sum(), 1)
    dirs = acts.reshape(3, 5).sum(0); abil = acts.reshape(3, 5).sum(1)
    return dirs, abil


def write_test_report(data, out, episodes, seed, idle):
    heur = data["heuristic"]
    lines_csv = ["policy,level,episodes,reward_mean,reward_sd,diff_mean,diff_se,diff_ci_t_lo,diff_ci_t_hi,diff_ci_boot_lo,diff_ci_boot_hi,"
                 "frames_mean,frames_diff_mean,frames_diff_boot_lo,frames_diff_boot_hi,treasures_mean,treasures_diff_mean,treasures_diff_boot_lo,treasures_diff_boot_hi,"
                 "completion,death_rate,dash_share,sonar_share,up,down,left,right,none"]
    md = [f"Held-out test: {episodes} episodes per level, master seed {seed}, idle timeout {'ON' if idle else 'off'}; every policy sees the same environment seeds, "
          "the same action holds (4-8 frames) and the same 8,000-frame limit. Differences are paired against the heuristic (same episode seed); "
          "CI = 95 % (t interval | bootstrap percentile interval, 10,000 resamples).\n"]
    stats = {}
    for pol in sorted(data, key=lambda p: (p not in ("random", "heuristic", "dqn_v2"), p)):
        for l in LEVELS:
            rows = sorted(data[pol][l], key=lambda r: int(r["episode"]))
            hrows = sorted(heur[l], key=lambda r: int(r["episode"]))
            assert [r["env_seed"] for r in rows] == [r["env_seed"] for r in hrows], "episodes are not paired"
            R = col(rows, "reward"); H = col(hrows, "reward")
            F = col(rows, "frames"); FH = col(hrows, "frames"); T = col(rows, "treasures"); TH = col(hrows, "treasures")
            mean, se, ct, cb = paired_ci(R - H) if pol != "heuristic" else (0, 0, (0, 0), (0, 0))
            fm, _, _, fb = paired_ci(F - FH) if pol != "heuristic" else (0, 0, (0, 0), (0, 0))
            tm, _, _, tb = paired_ci(T - TH) if pol != "heuristic" else (0, 0, (0, 0), (0, 0))
            dirs, abil = action_split(rows)
            comp = float(np.mean(col(rows, "truncated"))); dead = float(np.mean(col(rows, "terminated")))
            s = dict(n=len(R), R=R.mean(), Rsd=R.std(ddof=1), d=mean, se=se, ct=ct, cb=cb, F=F.mean(), fd=fm, fb=fb, T=T.mean(), td=tm, tb=tb,
                     comp=comp, dead=dead, dash=abil[1], sonar=abil[2], dirs=dirs)
            stats[(pol, l)] = s
            lines_csv.append(",".join(str(x) for x in [pol, l, len(R), R.mean(), R.std(ddof=1), mean, se, ct[0], ct[1], cb[0], cb[1], F.mean(), fm, fb[0], fb[1],
                                                       T.mean(), tm, tb[0], tb[1], comp, dead, abil[1], abil[2], *dirs]))
    (out / "test_summary.csv").write_text("\n".join(lines_csv) + "\n")
    # per-level tables
    for l in LEVELS:
        md.append(f"\n### Level {l}\n")
        md.append("| policy | reward mean ± sd | paired Δ reward vs heuristic [95 % t] [95 % boot] | survival frames (Δ boot CI) | treasures (Δ boot CI) | completed | died | dash / sonar share | moves up/down/left/right/none |")
        md.append("|---|---|---|---|---|---|---|---|---|")
        for pol in sorted({p for p, _ in stats}, key=lambda p: (p not in ("random", "heuristic", "dqn_v2"), p)):
            s = stats[(pol, l)]
            if pol == "heuristic":
                diff = "(reference)"; fr = f"{s['F']:.0f}"; tr = f"{s['T']:.2f}"
            else:
                diff = f"{s['d']:+.1f} [{s['ct'][0]:+.1f}, {s['ct'][1]:+.1f}] [{s['cb'][0]:+.1f}, {s['cb'][1]:+.1f}]"
                fr = f"{s['F']:.0f} ({s['fd']:+.0f}; [{s['fb'][0]:+.0f}, {s['fb'][1]:+.0f}])"
                tr = f"{s['T']:.2f} ({s['td']:+.2f}; [{s['tb'][0]:+.2f}, {s['tb'][1]:+.2f}])"
            md.append(f"| {pol} | {s['R']:.1f} ± {s['Rsd']:.1f} | {diff} | {fr} | {tr} | {100 * s['comp']:.0f}% | {100 * s['dead']:.0f}% | "
                      f"{100 * s['dash']:.1f}% / {100 * s['sonar']:.1f}% | " + "/".join(f"{100 * x:.0f}" for x in s['dirs']) + " |")
    (out / "test_report.md").write_text("\n".join(md) + "\n")
    print("\n".join(md))


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)
    p = sub.add_parser("select"); p.add_argument("runs", nargs="+"); p.set_defaults(fn=cmd_select)
    p = sub.add_parser("curves"); p.add_argument("--out", required=True); p.add_argument("groups", nargs="+"); p.set_defaults(fn=cmd_curves)
    p = sub.add_parser("diag"); p.add_argument("runs", nargs="+"); p.set_defaults(fn=cmd_diag)
    p = sub.add_parser("test"); p.add_argument("--out", required=True); p.add_argument("--episodes", type=int, default=300)
    p.add_argument("--seed", type=int, default=TEST_SEED); p.add_argument("--idle-timeout", action="store_true")
    p.add_argument("--baseline-model", default=str(ROOT / "hydronaut_dqn_v2.bin")); p.add_argument("models", nargs="*"); p.set_defaults(fn=cmd_test)
    a = ap.parse_args()
    a.fn(a)


if __name__ == "__main__":
    main()
