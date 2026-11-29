> **Superseded.** This file documents the schema-2 system (`hydronaut_dqn_v2.*`). The current experiments,
> including a bit-exact reproduction of the runs below, are in [experiments_v3/README.md](experiments_v3/README.md).

# Results

Everything here was produced by the commands at the bottom, on one shared 12-core desktop, CPU only,
LibTorch 2.10.0, one LibTorch thread per run. Evidence type is stated for every block; unit tests and
smoke runs are listed separately from performance evidence.

## 1. Evidence by type

| Type | What it shows | What it does NOT show |
|---|---|---|
| Unit / regression tests (CTest, 14 Torch-off, 20 Torch-on) | rules, maths, determinism, formats, schema protection | that the agent plays well |
| Smoke runs (30-episode training, 1-episode playback, package run) | the pipeline runs end to end | learning |
| Multi-seed evaluation (3 training seeds × 40 fixed-seed episodes per level) | policy strength with seed-to-seed spread | anything beyond this small sample |
| Single-model evaluation (50 episodes per level) | the shipped model vs baselines | seed variance of training |

## 2. Q values: original checkpoint vs corrected training

The original `hydronaut_dqn.pt` on **its own game**, greedy, 4–8 frame holds (`before_original_checkpoint_q_values.txt`),
max over actions of Q at each decision:

| Level | mean | median | p99 | max |
|---|---|---|---|---|
| 1 | 4,145 | 3,959 | 7,295 | 8,062 |
| 2 | 1,391 | 1,383 | 1,716 | 1,824 |
| 3 | 324 | 324 | 466 | 510 |

Level 1 pays at most 0.07 per frame, so the largest possible value is about 0.07 × 8 frames / (1 − 0.99) ≈ 56
under the old (per-decision γ, undiscounted k-frame sum) rule. 4,145 is about 70× above that: the old
training had diverged. Causes found and fixed: (a) k-frame rewards summed without discounting while γ was
applied once per decision, so the horizon and the targets were wrong for every action held more than one frame;
(b) terminal handling was right but a time-limit stop dropped the last (partial) transition and truncation could
not be told from termination; (c) level 2 never reset its previous treasure distance, so the first step of an
episode could pay a large bogus shaping reward; (d) human-play transitions were one-frame transitions mixed
with 4–8 frame ones under the same γ.

Corrected training (`training_log.csv`, per-episode mean of the per-update statistics): mean Q ≈ 300 and max |Q|
≈ 460 (peak 826) in the mixed run after episode 500 (levels 2/3 pay +100 per treasure plus shaping, so values of
that order are expected), mean |TD error| ≈ 10, and global gradient norms with a median of ~2,500–3,000 (peaks
above 3×10⁴) before the clip at 10: nearly every update is clipped. That points at the reward scale
(±100 treasure/death, unscaled MSE) as the next thing to examine; I did not change it. In level-1-only training mean Q
≈ 14, max |Q| ≈ 70 against a ceiling of 0.07 / (1 − 0.99) = 7: **still overestimating there**. Nothing was tuned
to hide this.

## 3. Evaluation of policies (3 levels, fixed environment seeds, identical 4–8 frame holds)

### 3a. Multi-seed: 3 training seeds (1, 2, 3), 2,000 episodes, evaluated on seed 9000, 40 episodes per level

Mean episode reward; ± is the standard deviation of the 3 per-seed means (random and heuristic are not trained).
`frames` = mean survival in ticks (60 per second), `tres` = mean treasures per episode.
Source: `experiments/*/eval/eval_summary.csv`.

| Level | random | heuristic | DQN sequential curriculum, MSE | DQN sequential, Huber | DQN mixed levels, MSE |
|---|---|---|---|---|---|
| 1 | −25.2 (348 f) | −4.9 (795 f) | −23.6 ± 2.6 (415 f) | −26.7 ± 2.3 (397 f) | −23.2 ± 2.9 (434 f) |
| 2 | −47.6 (664 f, 0.2 tres) | 1,491 (648 f, 7.0 tres) | 2,515 ± 439 (1,070 f, 12.0 tres) | 1,259 ± 401 (447 f, 5.8 tres) | **5,449 ± 1,241** (1,801 f, 26.6 tres) |
| 3 | −23.6 (519 f, 0.3 tres) | 688 (345 f, 3.5 tres) | 1,523 ± 222 (578 f, 7.6 tres) | 664 ± 86 (228 f, 3.5 tres) | 1,306 ± 210 (518 f, 6.7 tres) |

Reading it honestly:
- **Level 2:** the DQN beats random and the heuristic with every seed; mixed scheduling roughly doubles the sequential result.
- **Level 3:** beats random; against the heuristic the sequential-MSE and mixed runs are ahead, with modest margins; Huber is not.
- **Level 1: not learned.** The DQN is within noise of random and far below the heuristic.
- **Huber** (a change I tested, not the default) was worse here, so the original MSE loss stays.
- Completion rate (alive at the 8,000-frame limit) is 0–2 % for every policy, so it does not discriminate.

### 3b. Level-1-only training (2 seeds, 1,500 episodes) — is level 1 learnable at all?

DQN −17.9 ± 1.4 (476 frames) vs random −25.2 (348) vs heuristic −4.9 (795). Better than random, unstable
(`curves_level1only_2seeds.png`: eval reward swings between −25 and +50 between checkpoints), far from the heuristic.
So the task is learnable in principle; this algorithm with these hyperparameters and budget does not get there.

### 3c. Curriculum retention (sequential schedule, frozen-policy evaluation of all levels every 100 episodes)

Level 2 evaluation reward, peak (episode) → at episode 2,000: seed 1 9,024 (1,200) → 4,442; seed 2 6,938 (1,200) → 3,140;
seed 3 9,843 (1,000) → 3,138. Level 2 is trained in episodes 600–1,200; after the switch to level 3 it is
lost by 40–70 % in every seed (`curves_sequential_mse_3seeds.png`). The fixed milestones do not guarantee learning
or retention. With `--schedule mixed` no such collapse occurs (`curves_mixed_mse_3seeds.png`), but the mixed
level-3 result stays modest.

### 3d. The shipped model (`hydronaut_dqn_v2.pt/.bin` = mixed schedule, seed 1, chosen by seed order, not by score)

Evaluated on seed 31337, 50 episodes per level (`eval_final/`):

| Level | random | heuristic | DQN |
|---|---|---|---|
| 1 | −22.2 ± 10.5 (390 f) | −7.1 ± 28.4 (753 f) | −22.1 ± 13.8 (487 f) |
| 2 | −72.1 ± 102.4 (484 f) | 1,425 ± 1,253 (587 f, 6.9 tres) | **6,067 ± 5,442** (1,945 f, 29.6 tres, 2 % completed) |
| 3 | −29.4 ± 98.8 (487 f) | 921 ± 901 (476 f, 4.4 tres) | 1,254 ± 1,251 (511 f, 6.3 tres) |

(± is the standard deviation across episodes.) Level 3 vs heuristic: within noise for this single model.

## 4. Native vs LibTorch

- `eval_native_vs_torch` on the new simulation, shipped model, 6 settings × 8 episodes: **0 action mismatches**, every float32 Q-value inside the rigorous rounding bound, native-vs-native repeats identical (`eval_native_vs_torch_v2.txt`; max |ΔQ| 1.2e-4 … 2.6e-4 at |Q| ≈ 200–465).
- The same on the original checkpoint (inference only, schema-1 weights, new observations): 0 mismatches, max |ΔQ| 2.9e-3 at |Q| ≈ 8,900 (`eval_native_vs_torch_original_ckpt.txt`).
- `test_native_parity` on the original checkpoint: 100,168 inputs, 0 action mismatches, exported weights bit-identical. The strict 1e-5 absolute criterion is **not** met on that checkpoint (max 6.25e-2, on out-of-domain stress inputs; one float32 ULP at |Q| ~ 1e4 is ~1e-3) and **is** met on a synthetic network (max 9.5e-7). On the shipped v2 model it is not the limiting factor (|ΔQ| ≈ 1e-4).

## 5. Benchmarks (`benchmarks/`)

Absolute speed on this machine drifts by up to 2× between minutes (the same binary measured 1.56 M and 0.77 M steps/s
within 15 minutes). Therefore the comparison below uses **interleaved** runs (old, new, old, new, …;
`interleaved_ab.txt`); round 1 is a slow-phase outlier and is excluded. Rounds 2–6:

| Measurement | Original code | New code | Ratio |
|---|---|---|---|
| Environment steps/s, level 1 / 2 / 3 | ~135 k / 149 k / 148 k (`step`, random actions, incl. `getState`) | ~1.56 M / 2.1 M / 2.0 M (`step` + `observe`) | 11.5× / 14× / 13.5× |
| Replay `sample(64)` from a 50 k buffer | ~4,200 /s (240 µs) | ~160,000 /s (6 µs) | 38–39× |
| `sample(64)` + one DQN update | ~1,230 /s | ~1,690 /s | 1.37–1.43× |
| End-to-end training, 30 level-1 episodes, same seed (3 interleaved runs) | 2.2–3.7 s | 1.9–4.0 s | 0.9–1.4× |

(The two trainers use different environments and RNGs, so equal episode counts are not equal frame counts, and
the old run's frame count was not recorded; treat this row as "no large end-to-end change", not as a precise ratio.)
The simulation got much faster, but **training time is dominated by the network update**, so end-to-end training is
only slightly faster. Also not measured as a speed-up: nothing here claims the new training learns faster per episode.
The original code additionally wrote every command to `telemetry.log` (flushed) and printed `[TELEMETRY]` lines to
stdout during training.

Original-code probe sources are in `benchmarks/baseline_probe_sources/` (they link the original code, which is not in this tree; build it from `git archive HEAD`).

## 6. Observation limit (8 threat slots, level 1)

`bench_hydronaut` (`threat_slots[...]`), 40 episodes each: with random play 2.2 % of 15,154 frames, with the heuristic
1.4 % of 32,471 frames have more than 8 starfish alive (peak 12), and in **0** of those frames was a hidden starfish
inside the player's danger zone (|dy| < 230 px, −160 < dx < 600 px). Hidden starfish are by construction farther than
all eight visible ones. Eight slots do not remove decision-relevant information, so the limit was kept.

## Reproduce

```bash
# builds (see ../README.md)
ctest --test-dir build-lite  --output-on-failure
ctest --test-dir build-train --output-on-failure
scripts/run_experiments.sh out/seq   --episodes 2000 --seeds "1 2 3" --variants "mse huber"      # 3a (about 7 min with 6 parallel runs)
scripts/run_experiments.sh out/mixed --episodes 2000 --seeds "1 2 3" --variants mse --schedule mixed
scripts/run_experiments.sh out/l1    --episodes 1500 --seeds "1 2"   --variants mse --schedule level1   # 3b
python3 scripts/plot_learning_curves.py out/mixed/mse_s1 out/mixed/mse_s2 out/mixed/mse_s3 --out curves.png
build-lite/evaluate_hydronaut --model hydronaut_dqn_v2.bin --episodes 50 --seed 31337 --csv-dir results/eval_final   # 3d
build-train/eval_native_vs_torch --checkpoint hydronaut_dqn_v2.pt --episodes 8 --max-frames 4000                    # 4
build-train/bench_hydronaut --steps 200000 --episodes 40 --repeats 7                                              # 5 (run it several times)
```
Only the per-run result summaries (`experiments/*/eval/eval_summary.csv`, `eval_final/eval_summary.csv`) are in git.
The raw training and evaluation logs are kept locally, not versioned, and are regenerated exactly by the commands above
(`experiments_v3/README.md` shows the reproduction is bit-exact).
