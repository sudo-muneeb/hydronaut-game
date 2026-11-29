#!/usr/bin/env python3
"""Controlled DQN experiments for Hydronaut (experiments_v3).

One train_hydronaut process per (configuration, seed), one LibTorch thread each, at most --jobs of
them at a time. Every run writes into its own directory

    results/experiments_v3/<phase>/<config>_s<seed>/
        train_stdout.txt  command.txt  training_log.csv  validation_log.csv  diag_log.csv
        replay_summary.csv  run_summary.csv  batches.csv.gz  ckpt/ckpt_epNNNNN.pt
        model.pt model.bin            <- best VALIDATION checkpoint (weakest-level paired score)
        model_final.pt model_final.bin  <- the final-episode model, for reference only
        DONE                           <- written when the run finished successfully

Finished runs are skipped, so the script can be restarted. It never writes outside its output tree
and never touches hydronaut_dqn*.pt/.bin.

    scripts/run_experiments_v3.py PHASE --configs A_baseline,B_balanced --seeds 1 2 3 4 5 --jobs 5
    scripts/run_experiments_v3.py pilot --define "l1only_orig=--schedule level1 --episodes 800" ...

Configurations are the named argument sets below; --define NAME="ARGS" adds or overrides one.
"""
import argparse, concurrent.futures as cf, gzip, os, shlex, shutil, subprocess, sys, time
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
BUILD = Path(os.environ.get("BUILD_DIR", ROOT / "build-train"))
OUTROOT = ROOT / "results" / "experiments_v3"

COMMON = ["--schedule", "mixed", "--episodes", "2000", "--eval-every", "100", "--eval-episodes", "50"]

# The ablation ladder. Every configuration plays the official game (no idle timeout).
CONFIGS = {
    # A: the algorithm of commit 589de8a (uniform shared replay, per-episode epsilon, 55-feature schema 2,
    #    original rewards), played under the official rules. Validation selects its checkpoint like the others.
    "A_baseline":      "--baseline-589de8a",
    # A0: the same, but with the old training-time idle timeout: must reproduce the schema-2 runs mixed_mse_s* exactly
    "A0_repro_idle":   "--baseline-589de8a --idle-timeout",
    # B: + level-balanced replay
    "B_balanced":      "--baseline-589de8a --replay level-balanced",
    # C: + per-level, decision-count epsilon schedule
    "C_balanced_eps":  "--baseline-589de8a --replay level-balanced --eps-schedule decisions",
    # D1: + schema-3 observation (level-1 difficulty progress); original reward
    "D1_obs3":         "--replay level-balanced --eps-schedule decisions --obs-schema 3",
    # D2: D1 + level-1 potential-based danger shaping (beta from the level-1 pilot, results/experiments_v3/pilot_beta)
    "D2_shaping":      "--replay level-balanced --eps-schedule decisions --obs-schema 3 --l1-danger-beta 2",
    # E1: D1 + per-level reward scale so that the targets of the three levels have comparable magnitude
    "E1_scale":        "--replay level-balanced --eps-schedule decisions --obs-schema 3 --reward-scale 1 0.1 0.1",
    # E2: E1 with a 10x larger gradient-norm clip (the scaled gradients are no longer always clipped)
    "E2_scale_clip":   "--replay level-balanced --eps-schedule decisions --obs-schema 3 --reward-scale 1 0.1 0.1 --grad-clip 100",
    # F: D1 + more level-1/level-3 episodes (levels 1 and 3 have 4x fewer frames per episode than level 2)
    # G: D1 + Double DQN, Adam lr 3e-4, gradient clip 1000 (fixes the level-1 Q overestimation, pilot_l1fix)
    "G_ddqn":          "--replay level-balanced --eps-schedule decisions --obs-schema 3 --double-dqn --lr 3e-4 --grad-clip 1000",
    # H: G + level 1 gets 60 % of the episodes (3:1:1), 3,000 episodes, level-1 epsilon horizon 75 k decisions
    "H_ddqn_l1w":      "--replay level-balanced --eps-schedule decisions --obs-schema 3 --double-dqn --lr 3e-4 --grad-clip 1000 "
                       "--level-weights 3 1 1 --episodes 3000 --eps-horizons 75000 90000 30000",
    # H2: H + level-1 potential-based danger shaping (beta 2)
    "H2_ddqn_l1w_shape": "--replay level-balanced --eps-schedule decisions --obs-schema 3 --double-dqn --lr 3e-4 --grad-clip 1000 "
                       "--level-weights 3 1 1 --episodes 3000 --eps-horizons 75000 90000 30000 --l1-danger-beta 2",
    # H3: H + level-1 STORED reward x10 (levels 2/3 unchanged): level-1 TD errors were ~50x smaller than levels 2/3,
    #     so level 1 got a tiny share of every shared-network update (per-level gradient norms in diag_log.csv)
    "H3_ddqn_l1w_l1x10": "--replay level-balanced --eps-schedule decisions --obs-schema 3 --double-dqn --lr 3e-4 --grad-clip 1000 "
                       "--level-weights 3 1 1 --episodes 3000 --eps-horizons 75000 90000 30000 --reward-scale 10 1 1",
    # I*: single changes on top of H3, aimed at level 1
    "I1_eps002":   "--replay level-balanced --eps-schedule decisions --obs-schema 3 --double-dqn --lr 3e-4 --grad-clip 1000 --episodes 3000 --eps-horizons 75000 90000 30000 --level-weights 3 1 1 --reward-scale 10 1 1 --eps-min 0.02",
    "I2_l1x30":    "--replay level-balanced --eps-schedule decisions --obs-schema 3 --double-dqn --lr 3e-4 --grad-clip 1000 --episodes 3000 --eps-horizons 75000 90000 30000 --level-weights 3 1 1 --reward-scale 30 1 1",
    "I4_w511":     "--replay level-balanced --eps-schedule decisions --obs-schema 3 --double-dqn --lr 3e-4 --grad-clip 1000 --episodes 3000 --eps-horizons 75000 90000 30000 --level-weights 5 1 1 --reward-scale 10 1 1",
    # J: H3 trained for 5,000 episodes (H3's level-1 validation curve was still rising at 3,000)
    "J_h3_5k":     "--replay level-balanced --eps-schedule decisions --obs-schema 3 --double-dqn --lr 3e-4 --grad-clip 1000 "
                   "--eps-horizons 75000 90000 30000 --level-weights 3 1 1 --reward-scale 10 1 1 --episodes 5000",
    "F_weights":       "--replay level-balanced --eps-schedule decisions --obs-schema 3 --level-weights 3 1 2",
}


def parse_define(s):
    name, _, args = s.partition("=")
    if not name or not _:
        raise SystemExit(f"--define needs NAME=ARGS, got {s!r}")
    return name, args


def run_one(phase, config, args, seed, episodes, force):
    run = OUTROOT / phase / f"{config}_s{seed}"
    if (run / "DONE").exists() and not force:
        return run, 0, "skipped (done)"
    if run.exists():
        shutil.rmtree(run)
    (run / "ckpt").mkdir(parents=True)
    cmd = [str(BUILD / "train_hydronaut"), "--seed", str(seed), "--log-dir", str(run), "--ckpt-dir", str(run / "ckpt"),
           "--out", str(run / "model.pt"), "--batch-log", "--threads", "1", "--quiet"] + COMMON + shlex.split(args)
    if episodes is not None:
        cmd += ["--episodes", str(episodes)]          # later occurrence wins in train_hydronaut
    (run / "command.txt").write_text(" ".join(shlex.quote(c) for c in cmd) + "\n")
    t0 = time.time()
    env = dict(os.environ, OMP_NUM_THREADS="1", MKL_NUM_THREADS="1")
    env.pop("DISPLAY", None)
    with open(run / "train_stdout.txt", "w") as out:
        rc = subprocess.run(cmd, cwd=ROOT, stdout=out, stderr=subprocess.STDOUT, env=env).returncode
    if rc == 0:
        b = run / "batches.csv"
        if b.exists():
            with open(b, "rb") as f, gzip.open(str(b) + ".gz", "wb", compresslevel=6) as g:
                shutil.copyfileobj(f, g)
            b.unlink()
        (run / "DONE").write_text(f"{time.time() - t0:.1f} s\n")
    return run, rc, f"{time.time() - t0:.0f} s"


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("phase")
    ap.add_argument("--configs", default="")
    ap.add_argument("--seeds", nargs="+", type=int, default=[1, 2, 3, 4, 5])
    ap.add_argument("--jobs", type=int, default=5)
    ap.add_argument("--episodes", type=int, default=None, help="override the episode count of every run")
    ap.add_argument("--define", action="append", default=[], help='NAME="ARGS": add/override a configuration')
    ap.add_argument("--force", action="store_true")
    a = ap.parse_args()
    cfg = dict(CONFIGS)
    for d in a.define:
        n, v = parse_define(d)
        cfg[n] = v
    names = [c for c in a.configs.split(",") if c] or [parse_define(d)[0] for d in a.define]
    unknown = [n for n in names if n not in cfg]
    if unknown:
        raise SystemExit(f"unknown configuration(s): {unknown}; known: {sorted(cfg)}")
    if not (BUILD / "train_hydronaut").exists():
        raise SystemExit(f"{BUILD}/train_hydronaut not built")
    for s in a.seeds:
        if s in (5_000_001, 9_000_001):
            raise SystemExit("seed collides with the validation/test master seed")
    jobs = [(a.phase, n, cfg[n], s, a.episodes, a.force) for n in names for s in a.seeds]
    print(f"{len(jobs)} runs, {a.jobs} at a time -> {OUTROOT / a.phase}", flush=True)
    failed = 0
    with cf.ThreadPoolExecutor(max_workers=a.jobs) as ex:
        futs = {ex.submit(run_one, *j): j for j in jobs}
        for f in cf.as_completed(futs):
            run, rc, msg = f.result()
            print(f"[{'ok' if rc == 0 else 'FAILED rc=' + str(rc)}] {run.relative_to(ROOT)}  {msg}", flush=True)
            failed += rc != 0
    print(f"finished, {failed} failure(s)")
    sys.exit(1 if failed else 0)


if __name__ == "__main__":
    main()
