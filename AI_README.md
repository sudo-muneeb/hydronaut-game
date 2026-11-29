# Hydronaut: the DQN agent

What is implemented, how it is trained, and what was measured. Current results: [results/experiments_v3/README.md](results/experiments_v3/README.md).
The current model (schema 3, `hydronaut_dqn_v3.*`) beats the rule-based heuristic on all three levels on held-out
test episodes in 5/5 training seeds. Its weakest point is level-1 survival time (significant in 3/5 seeds). The sections
below up to "State schema 3" describe the schema-2 system this builds on. Where they differ, the last section is current.

## Components

| File | Role |
|---|---|
| `include/RLConfig.hpp` | network shape, schema version, hyperparameters, default file names |
| `include/ObservationSchema.hpp` | meaning of each of the 55 inputs (schema 2) |
| `include/Simulation.hpp` | the environment: `reset(seed)`, `step(action) -> {reward, terminated, truncated, events}`, `observe()` |
| `include/SemiMdp.hpp` | `HoldAccumulator`, `HoldRecorder`, `ActionHolder`, `smdpTarget` |
| `include/ReplayBuffer.hpp` | ring buffer, uniform sampling without replacement in O(batch) |
| `include/DQNAgent.hpp` | LibTorch MLP 55→128→128→15, ε-greedy, target network, `learn()` with diagnostics, schema-tagged checkpoints |
| `include/NativeDQN.hpp` | framework-free inference + model format v2 |
| `src/train.cpp`, `src/evaluate.cpp`, `src/bench.cpp` | headless trainer, frozen-policy evaluator, benchmarks |

## Actions

15 discrete actions: `direction (up, down, left, right, none) + 5 × ability (none, dash, sonar)`.
Dash gives 10 collision-immune ticks and a 180-tick cooldown; sonar slows every obstacle to 30 % for 96 ticks,
then a 300-tick cooldown, and pays +1.0 reward the moment it actually fires.

## Observation (state schema 2)

See [README](README.md#observation-55-floats-state-schema-2). The standardisation, relative to schema 1:

- the level is a one-hot (it was 0 / 0.5 / 1) and the useless viewport-size features are gone (the world is a fixed 1920×1080);
- the player block is the same in every level; ability state is explicit (invulnerability left, both cooldowns, sonar slow-down left) instead of two booleans;
- the treasure block is relative to the player in both treasure levels and all zero in level 1;
- every threat slot is `(present, dx, dy, vx, vy)` relative to the player; schema 1 gave level 1 absolute positions + relative positions and no velocity, levels 2/3 absolute positions + velocity;
- the "steps since reward" feature (whose meaning differed per level) is removed; idle time is normalised by the idle-timeout length;
- obstacle speeds are normalised by 24 px/tick, because the old divisor 10 saturated for starfish (6 to 22 px/tick).

Because the semantics changed, `RLConfig::STATE_SCHEMA_VERSION = 2`. A model records its schema (`.pt`: archive key
`hydronaut_state_schema`, `.bin`: header field); the original checkpoint has neither and is schema 1. `NativeDQN`,
`DQNAgent::load_model`, `export_hydronaut_model`, `train_hydronaut` and `HumanTrainer` reject or refuse to overwrite
any other schema; `--allow-legacy-schema` exists only to inspect the old checkpoint.

### Is eight threat slots enough?
Only level 1 can have more than 2 obstacles. Measured on 47,625 level-1 frames: more than 8 starfish exist in
1.4–2.2 % of frames (peak 12), and a hidden one (always farther than the 8 shown) was in the player's danger zone in
0 of them. Kept at 8. (`bench_hydronaut`, `threat_slots[...]`; the danger zone definition is in `results/README.md`.)

## Rewards

| Level | per tick | terminal |
|---|---|---|
| 1 | +0.05, +0.02 more if speed > 1 px/tick | collision −50 |
| 2, 3 | +0.3 × (previous − current distance to treasure); +100 on a treasure | collision −100; > 200 idle ticks −50 (RL protocol only) |
| all | +1.0 when the sonar actually fires | |

A lethal hit on the same tick as a treasure pick-up wins. Shaping is not potential-based with γ < 1 (it is the
raw distance change), so moving back and forth is very slightly positive; it is small next to the +100.

## Semi-Markov transitions

An action is held for k ∈ [4, 8] frames (`ActionHolder`, the same in training, evaluation and playback by default;
`--hold 15 60` reproduces the old slow playback). With **γ per frame**:

```
R_t = Σ_{i<k} γ^i r_{t+i}
Y_t = R_t                                   if the episode terminated within the hold
Y_t = R_t + γ^k · max_a Q_target(s_{t+k},a) otherwise
```

- **Terminal:** a collision/idle timeout stores `terminated = 1`; the target never bootstraps.
- **Truncation:** hitting the 8,000-frame limit stores `terminated = 0` and the final observation, so the value is bootstrapped.
- **Partial hold:** if an episode ends mid-hold, that hold is stored with its true duration k' < k. No frame is lost;
  the stored durations add up to the episode length (`test_rl_core`).
- The original code summed raw rewards, applied γ once per decision (so the effective horizon was ~6× longer than
  intended and inconsistent with the actual hold lengths), dropped the final partial hold and could not tell
  truncation from termination.

`DQNAgent::compute_targets` is the code path used by `learn()` and is tested against the formula using the target
network (`test_dqn_math`), including a two-step chain whose Q values are known analytically (converges to 10.0 and
1 + γ³·10).

## Diagnostics

`train_hydronaut --log-dir D` writes `training_log.csv` (one row per episode: level, env seed, frames, decisions,
reward, terminated/truncated and end reason, treasures, score, ε, buffer size, updates, mean loss, mean/max |Q|,
mean/max |target|, mean/max |TD error|, mean/max gradient norm before clipping, seconds, and the 15 action
counts) and `eval_log.csv` (frozen greedy policy on all three levels every `--eval-every` episodes: mean/std
reward, frames, treasures, completion rate). `scripts/plot_learning_curves.py` plots them, with mean ± std over
several runs.

## Reproducibility

One master seed derives independent streams: environment (per episode, `episodeSeed(master, level, episode)`),
exploration, replay sampling, hold durations, level schedule, and LibTorch weight initialisation
(`torch::manual_seed` before the networks are built). All generators are PCG32 (`Rng.hpp`) with fully specified
algorithms; `std::rand` and the standard distributions are not used. With one LibTorch thread, two runs with the
same seed produce byte-identical `.bin` files and identical logs (CTest `TrainHeadlessReproducible`); a different
seed gives a different model. Replay sampling is uniform without replacement (Floyd's algorithm) and its cost does
not depend on the buffer size.

## Curriculum and evaluation protocol

`--schedule sequential` trains level 1 for the first 30 % of the episodes, level 2 up to 60 %, level 3 after
(fractions of `--episodes`; the old code used fixed episode numbers 600 and 1,200 whatever the total). That
schedule **does not retain** earlier levels: see the retention curves. Every `--eval-every` episodes the frozen
greedy policy is evaluated on all three levels, and `evaluate_hydronaut` compares random, the rule-based heuristic
and a trained model on identical seeds, identical holds and identical episode rules. Completion = alive at the
time limit.

## Hyperparameters (unchanged from the original)

γ 0.99 (now per frame), Adam lr 1e-3, soft target update τ 0.005 every update, batch 64, replay 50,000 transitions,
one update per 4 frames after 64 transitions, ε 1.0 → 0.08 (× 0.995 per episode), gradient clip 10, MSE loss.
`--loss huber` exists and was tested: worse on levels 2/3, so MSE stays the default.

## Open problems of the schema-2 system (most addressed in schema 3, see the last section)

1. Level 1 is not learned (see results). The obstacle layout is sparse-signal: ~60 decisions per episode and one
   −50 event, with the reward almost constant otherwise.
2. Catastrophic forgetting under the sequential schedule; partial fix with `--schedule mixed`.
3. Gradient norms are 2–3 orders of magnitude above the clip threshold, so updates are effectively normalised;
   reward scaling or a smaller target scale is the first thing to examine.
4. Q overestimation remains in level 1 (mean Q ≈ 14 against a ceiling of ≈ 7).
5. Evidence is 1–3 training seeds.

## State schema 3 / DQN v3 (current)

- Observation: 56 floats = schema 2 (indices 0..54 unchanged) + index 55, level-1 difficulty progress
  min(tick, 499)/499 (the spawn speed is 6·1.3^(min(tick,499)/100)). Format version 2 files are 103,024 bytes.
  Schema-2 (55-input) models load only with `allowLegacySchema` and read the first 55 features.
  `hydronaut_dqn.*` and `hydronaut_dqn_v2.*` are protected names that no tool will write.
- Rules: `gameplayConfig()` is the only SimConfig factory. The idle timeout is off everywhere unless `--idle-timeout` is passed.
- Training (`train_hydronaut`): `--replay level-balanced` (default), `--eps-schedule decisions` (default),
  `--double-dqn`, `--lr`, `--grad-clip`, `--level-weights`, `--reward-scale` (stored reward only), `--l1-danger-beta`
  (potential-based shaping, off by default), validation-based checkpoint selection (`model.pt` = best, `model_final.pt` = last),
  `--baseline-589de8a` (the old algorithm; plus `--idle-timeout` it reproduces the old logs exactly).
- Learning additions (`DQNAgent::Options`): `doubleDqn` (online argmax, target value), `lr`, `gradClip`, `schema`
  (2 = 55-input legacy network). `learn(batch, &diag)` reports per-level Q, target, return and TD statistics and,
  optionally, each level's own gradient norm. `train_hydronaut` writes `diag_log.csv`, `validation_log.csv`,
  `replay_summary.csv`, `run_summary.csv` and, with `--batch-log`, `batches.csv`.
- New Torch-free headers: `LevelReplay.hpp` (one buffer and one sampling stream per level, 22/21/21 batches with a
  rotating remainder, safe warm-up), `Exploration.hpp` (per-episode vs per-level-decision ε), `TrainEpisode.hpp` (the
  training episode loop and the stored-reward transform: per-level scale and potential-based level-1 shaping
  F = γΦ(s') − Φ(s), Φ = −β·danger ∈ [−β, 0], Φ(terminal) = 0).
- Shipped configuration: `H3_ddqn_l1w_l1x10` in `scripts/run_experiments_v3.py` (Double DQN, lr 3e-4, clip 1000,
  level weights 3:1:1, level-1 stored reward × 10, level-1 ε horizon 75 k decisions, 3,000 episodes). The
  `train_hydronaut` defaults are NOT this recipe; pass the flags. Results: `results/experiments_v3/README.md`.
- Still open: level-1 survival significant in 3/5 seeds; gradient norms 10³–10⁴ before the clip at 1000.
