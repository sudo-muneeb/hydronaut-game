# experiments_v3: one DQN for all three levels

All runs use one shared 56-128-128-15 network, `--schedule mixed`, one LibTorch thread per process and the
official game rules (no idle timeout). Each run's checkpoint is chosen on **validation** seeds (master seed
5,000,001, 50 episodes per level). The score is the weakest level's paired improvement over the heuristic,
divided by the heuristic's reward standard deviation. All numbers below are from the **held-out test** seeds
(master seed 9,000,001, 300 episodes per level). Every policy plays the same episodes with the same 4–8 frame
action holds and the same 8,000-frame limit. Test seeds were never used for selection.

## Configurations (cumulative unless noted)

| id | change | episodes |
|---|---|---|
| A | algorithm of commit 589de8a (shared uniform replay, per-episode ε, 55-feature schema 2) | 2,000 |
| B | + level-balanced replay (64 = 22/21/21 per batch) | 2,000 |
| C | + per-level ε, linear over that level's decisions (25k / 90k / 30k) | 2,000 |
| D1 | + observation schema 3 (level-1 difficulty progress) | 2,000 |
| D2 | D1 + level-1 potential-based danger shaping, β = 2 | 2,000 |
| E1 | D1 + stored-reward scale 1 / 0.1 / 0.1 (levels 2 and 3 scaled down) | 2,000 |
| G | D1 + Double DQN, Adam lr 3e-4, gradient clip 1000 | 2,000 |
| H | G + level weights 3:1:1, level-1 ε horizon 75k | 3,000 |
| H2 | H + danger shaping β = 2 (3 seeds) | 3,000 |
| **H3** | **H + level-1 stored reward × 10** | 3,000 |

A0 (`--baseline-589de8a --idle-timeout`) reproduces the training logs of the schema-2 runs `mixed_mse_s{1,2,3}`
exactly: 2,000 episodes × 38 columns, 0 differences. The old `eval_final` (random, heuristic, v2 model)
also reproduces exactly: 450 episodes, 0 differences.

## Held-out test: paired reward difference vs the heuristic, mean over 5 training seeds (sd over seeds)

"CI>0" counts the seeds whose 95 % bootstrap CI of the paired difference lies entirely above 0.

| config | L1 Δ reward | CI>0 | L2 Δ reward | CI>0 | L3 Δ reward | CI>0 |
|---|---|---|---|---|---|---|
| A | −13.8 (1.5) | 0/5 | +3,903 (1,003) | 5/5 | +391 (165) | 4/5 |
| B | −12.9 (1.2) | 0/5 | +2,662 (1,612) | 5/5 | +479 (309) | 4/5 |
| C | −11.1 (1.3) | 0/5 | +1,945 (1,581) | 4/5 | +482 (378) | 4/5 |
| D1 | −10.9 (1.3) | 0/5 | +3,085 (1,776) | 4/5 | +617 (238) | 4/5 |
| D2 | −10.1 (2.6) | 0/5 | +4,063 (2,015) | 5/5 | +632 (271) | 5/5 |
| E1 | −15.9 (3.3) | 0/5 | −937 (1,295) | 1/5 | −572 (379) | 1/5 |
| G | −5.4 (1.6) | 0/5 | +4,769 (1,989) | 5/5 | +797 (355) | 5/5 |
| H | −3.0 (0.7) | 0/5 | +3,974 (961) | 5/5 | +787 (337) | 5/5 |
| H2 (3 seeds) | −2.8 (1.8) | 0/3 | +6,009 (1,288) | 3/3 | +877 (89) | 3/3 |
| **H3** | **+18.6 (4.5)** | **5/5** | **+5,720 (1,168)** | **5/5** | **+935 (226)** | **5/5** |

Heuristic on the test set: L1 −5.5 reward / 778 frames; L2 1,710 reward / 8.3 treasures; L3 863 reward / 4.1 treasures.
The schema-2 model shipped before (`hydronaut_dqn_v2.bin`) scores L1 −17.4, L2 +3,429 and L3 +584 against the heuristic on the same set.

### H3 per seed (test, 300 paired episodes per level; 95 % bootstrap CI)

| seed | L1 Δ reward | L1 Δ survival frames | L2 Δ reward | L2 Δ treasures | L3 Δ reward | L3 Δ treasures |
|---|---|---|---|---|---|---|
| 1 | +26.3 [+18.5, +34.6] | +251 [+136, +373] | +4,104 [+3,439, +4,777] | +20.4 [+17.1, +23.7] | +907 [+701, +1,123] | +4.6 [+3.5, +5.7] |
| 2 | +16.3 [+9.4, +23.9] | +115 [+10, +226] | +4,957 [+4,216, +5,719] | +24.8 [+21.1, +28.7] | +510 [+316, +709] | +2.6 [+1.6, +3.6] |
| 3 | +18.4 [+11.9, +25.1] | +139 [+40, +238] | +7,471 [+6,581, +8,402] | +37.2 [+32.8, +41.8] | +1,030 [+798, +1,267] | +5.1 [+4.0, +6.3] |
| 4 | +12.7 [+7.4, +17.9] | +54 [−26, +135] | +5,609 [+4,822, +6,436] | +28.2 [+24.3, +32.4] | +1,117 [+878, +1,370] | +5.5 [+4.4, +6.8] |
| 5 | +19.2 [+12.6, +26.0] | +160 [+58, +262] | +6,461 [+5,636, +7,318] | +32.0 [+27.9, +36.3] | +1,110 [+874, +1,352] | +5.5 [+4.3, +6.7] |

Full tables, including completion and death rates, action distribution and dash/sonar share:
`test_H3/test_report.md`, `test_H3/test_summary.csv`. The other configurations are in `test_ABC/`,
`test_DE/`, `test_G/` and `test_H/`.

## What the experiments show

- **Level 1 failed because of Q overestimation, not missing information.** The largest possible level-1 value is
  0.07 / (1 − 0.99) ≈ 7. Measured mean Q was 14–80 (`diag_A_s1.md`), so estimation noise was far larger
  than the gaps between actions. Double DQN together with a lower learning rate (G) halved the level-1 gap.
  Level-1-only pilots: `pilot_l1fix` (3 seeds × 1,000 episodes).
- **Level 1 is also out-voted inside the shared network.** Its mean |TD error| is about 1/3 of that of levels 2 and 3 (3–8 vs 10–15),
  and its own gradient norm is about 1/3–1/10 of theirs (`diag_A_s1.md`). Balancing the batches (B) does not fix that,
  because the loss is still dominated by the large level-2/3 errors. Raising level 1's *stored* reward by 10× (H3)
  makes its TD errors comparable. That step moved level 1 from −3 to +18.6. Scaling levels 2/3 *down* instead (E1)
  broke those levels: with clip 10 every update is clipped, and the tiny targets learned slowly.
- **Level-balanced replay (B) and the per-level ε (C)** each changed little on their own (within seed noise).
  C explores longer, so it learns more slowly early and catches up by episode ~1,500 (`curves_ladder.png`).
- **The schema-3 difficulty feature (D1)** changed level 1 by +0.2, within noise.
- **Danger shaping** (D2, H2): no measurable level-1 gain in level-1-only pilots (`pilot_beta`, β = 0/2/5/10) or mixed runs.
  It is implemented, tested to be exactly potential-based and bounded, and **off by default**.
- **Gradient norms**: before clipping they are still 10³–10⁴ (MSE on returns of order 100). With clip 1000
  most updates are still clipped. The loss stays plain MSE; Huber was not retried.
- **Remaining level-1 weakness:** survival time beats the heuristic with a positive CI in 3/5 H3 seeds (seed 2 is
  just above zero, seed 4 is not significant). About a third of all level-1 episodes end within 500 frames, for the
  DQN and the heuristic alike.
- **Checkpoint selection matters.** The final-episode H3 models score 0.27–0.80 on validation; the selected
  checkpoints score 0.30–1.22.

## Further level-1 attempts on top of H3 (3 seeds each, validation only, not test-evaluated)

Each changes one thing relative to H3. The table shows the best validation checkpoint's weakest-level score;
H3 seeds 1–3 score 1.22 / 0.75 / 1.00 (mean 0.99).

| id | change | seed 1 | seed 2 | seed 3 | mean |
|---|---|---|---|---|---|
| I1 | ε minimum 0.02 instead of 0.08 | 0.54 | 0.56 | 1.00 | 0.70 |
| I2 | level-1 stored reward × 30 instead of × 10 | 0.77 | 0.89 | 0.65 | 0.77 |
| I4 | level weights 5:1:1 instead of 3:1:1 | 0.69 | 0.54 | 0.65 | 0.63 |

None beats H3, so H3 stays the shipped recipe. J (H3 for 5,000 episodes) was stopped unfinished at about
3,000 episodes and is excluded from the commit. Its first 3,000 episodes are identical to H3 by construction.

## Shipped model

`hydronaut_dqn_v3.pt` / `.bin` (repository root, git-ignored) is H3 seed 1. It was chosen because it had the
highest validation score of the 5 seeds (1.217, at episode 2,800), not by test results.
sha256 `9808b465…` (.pt) and `f8161942…` (.bin).

**What is in git:** this README, `curves_ladder.png`, the two `diag_*.md` files, `native_vs_torch_H3_s1.txt`, and
`test_*/test_report.md` + `test_summary.csv`. Everything else stays local and is not versioned: per-run training,
validation and diagnostics logs, per-batch level logs, per-episode test CSVs, checkpoints and models (about 630 MB).
All of it is regenerated by the commands below. The model is in the release tarball.

The export is bit-exact, and
`native_vs_torch_H3_s1.txt` shows 0 action mismatches over 6 settings.

## Reproduce

```bash
scripts/run_experiments_v3.py ladder --configs H3_ddqn_l1w_l1x10 --seeds 1 2 3 4 5 --jobs 5
python3 scripts/analyze_experiments_v3.py test --out results/experiments_v3/test_H3 --episodes 300 \
    H3_ddqn_l1w_l1x10_s1=results/experiments_v3/ladder/H3_ddqn_l1w_l1x10_s1/model.bin   # ... s2..s5
python3 scripts/summarize_test_v3.py results/experiments_v3/test_H3/test_summary.csv
```
