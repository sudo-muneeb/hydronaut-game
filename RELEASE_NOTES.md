# Hydronaut v3: one DQN that beats the heuristic on all three levels

## Download

`hydronaut-linux-x86_64.tar.gz` (Linux x86-64, no LibTorch needed), built by `scripts/package-linux.sh`.
It contains the game, the AI viewer (`./play-ai.sh 1|2|3`), headless evaluation (`./evaluate.sh`) and the model
`hydronaut_dqn_v3.bin` (state schema 3, sha256 `f81619429f5f6ab90b513ab1b769e399fdbd2924520fe9fecb5f76fd3f69d2db`).

## Results

300 held-out episodes per level. Random, the rule-based heuristic and both DQNs play the same episodes with the
same rules (4–8 frame action holds, 8,000-frame limit, no idle timeout).

| Level | heuristic | previous model (v2) | **v3** |
|---|---|---|---|
| 1 | reward −5.5, survival 778 frames | −22.8, 472 frames | **20.9, 1,029 frames** |
| 2 | reward 1,710, 8.3 treasures | 5,139, 25.1 treasures | **5,814, 28.7 treasures** |
| 3 | reward 863, 4.1 treasures | 1,448, 6.9 treasures | **1,770, 8.7 treasures** |

Across 5 independently trained seeds of the v3 recipe, the paired reward difference against the heuristic has a
positive 95 % CI on every level in every seed (level 1 +18.6, level 2 +5,720, level 3 +935 on average). The
v3 model was chosen among the seeds by validation score, never by test results.

Known weakness: on level 1 the survival-time gain is significant in 3 of 5 seeds; the reward gain is significant in all 5.

## What changed

- **Same rules everywhere.** Training and evaluation no longer apply the idle timeout that the real game does not
  have. Human play, AI playback, evaluation and training produce identical trajectories for the same seed and
  actions (tested).
- **Observation schema 3** (56 inputs): adds level-1 difficulty progress. Older models are rejected for play and
  can only be read through explicit legacy options; `hydronaut_dqn.*` and `hydronaut_dqn_v2.*` are never written.
- **Training:** level-balanced replay, per-level ε by decision count, Double DQN (lr 3e-4, clip 1000), more
  level-1 episodes (3:1:1) with a 10× level-1 training reward, and checkpoint selection on validation seeds by the
  weakest level's paired improvement over the heuristic.
- **Diagnostics:** per-level Q, target, TD-error and gradient-norm logs, the level mix of every training batch,
  replay contents, validation curves.
- **Tests:** 19 (Torch-free) and 25 (Torch) CTest cases, all passing.

Full experiment report: `results/experiments_v3/README.md`.
