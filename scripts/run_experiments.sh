#!/usr/bin/env bash
# Multi-seed training + evaluation experiment, one process per run (1 LibTorch thread each).
#
#   scripts/run_experiments.sh OUT_DIR [--episodes N] [--seeds "1 2 3"] [--variants "mse huber"] \
#                              [--schedule sequential|mixed] [--eval-episodes K]
#
# For every (variant, seed) it runs train_hydronaut (headless, logs in OUT_DIR/<variant>_s<seed>/)
# and then evaluate_hydronaut on the final model with FIXED evaluation seeds that differ from
# the training seeds, comparing random, heuristic and the trained DQN on all three levels.
# Needs the Torch build (build-train/) with train_hydronaut and evaluate_hydronaut built.
set -euo pipefail
ROOT="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.." && pwd)"
BUILD="${BUILD_DIR:-$ROOT/build-train}"
OUT="${1:?usage: run_experiments.sh OUT_DIR [options]}"; shift
EPISODES=2000; SEEDS="1 2 3"; VARIANTS="mse huber"; SCHEDULE=sequential; EVAL_EPISODES=40; EVAL_SEED=9000
while [[ $# -gt 0 ]]; do
    case "$1" in
        --episodes) EPISODES="$2"; shift ;;
        --seeds) SEEDS="$2"; shift ;;
        --variants) VARIANTS="$2"; shift ;;
        --schedule) SCHEDULE="$2"; shift ;;
        --eval-episodes) EVAL_EPISODES="$2"; shift ;;
        *) echo "unknown option $1" >&2; exit 2 ;;
    esac
    shift
done
mkdir -p "$OUT"
cd "$ROOT"
unset DISPLAY

pids=()
for variant in $VARIANTS; do
    for seed in $SEEDS; do
        run="$OUT/${variant}_s${seed}"
        mkdir -p "$run"
        (
            "$BUILD/train_hydronaut" --episodes "$EPISODES" --seed "$seed" --loss "$variant" --schedule "$SCHEDULE" \
                --eval-every 100 --eval-episodes 5 --log-dir "$run" --out "$run/model.pt" > "$run/train_stdout.txt" 2>&1
            "$BUILD/evaluate_hydronaut" --model "$run/model.bin" --episodes "$EVAL_EPISODES" --seed "$EVAL_SEED" \
                --csv-dir "$run/eval" > "$run/eval_stdout.txt" 2>&1
        ) &
        pids+=($!)
    done
done
fail=0
for p in "${pids[@]}"; do wait "$p" || fail=1; done
echo "experiments finished (failures: $fail) -> $OUT"
exit $fail
