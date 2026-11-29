# Hydronaut: architecture and technical reference

The short project overview is in the [main README](../README.md). This file keeps the full technical description.

A 2D submarine survival / treasure game in C++17 (SFML 2.5+) with a Deep Q-Network agent. The game
rules live in one deterministic, display-independent simulation that the human game, AI playback,
headless training and evaluation all drive.

> **Current model: `hydronaut_dqn_v3.bin` (state schema 3).** One network plays all three levels. On 300
> held-out episodes per level it beats the rule-based heuristic on **every** level, with positive paired 95 %
> confidence intervals in all 5 independently trained seeds (see [Results](#results)). The older models are
> kept byte-for-byte and are only readable through explicit legacy options: `hydronaut_dqn.pt/.bin`
> (schema 1, the original) and `hydronaut_dqn_v2.pt/.bin` (schema 2, which did not learn level 1).

## Layout

```
include/ src/            sources            tests/        C++ tests, CTest drivers, format checker
assets/                  sprites, font, music
scripts/                 export-model.sh, package-linux.sh, run_experiments_v3.py, analyze_experiments_v3.py,
                         summarize_test_v3.py (and the schema-2 era run_experiments.sh, plot_learning_curves.py)
results/                 experiments_v3/ (current), experiments/ + eval_final/ (schema 2), benchmarks
.github/workflows/ci.yml GitHub Actions
```

Libraries (CMake targets), from the bottom up:

| Target | Depends on | Contents |
|---|---|---|
| `hydronaut_native` | standard C++ | `NativeDQN`: model format v2 + CPU inference |
| `hydronaut_sim` | `hydronaut_native` | **`Simulation`**, `Submarine` (State pattern), obstacles, `IRewardStrategy`, policies, `runEpisode`, replay buffers (uniform and level-balanced), ε schedules, semi-MDP helpers. No SFML. |
| `hydronaut_masks` | `hydronaut_sim`, sfml-graphics/system | `loadMaskLibrary()`: `sf::Image` used only as a PNG decoder |
| `hydronaut_lib` | all of the above + SFML window/audio | `GameView` (renderer), `GameSession` (human loop), `Menu`, `AssetManager`, `InputHandler`/`CommandQueue` |

Executables: `hydronaut` (human game), `play_hydronaut` (AI viewer), `evaluate_hydronaut`,
`bench_hydronaut`; with LibTorch also `train_hydronaut`, `export_hydronaut_model`, `eval_native_vs_torch`.

## One simulation, many controllers

`Simulation::step(action)` is the only place game rules are executed. A human (keyboard → `Command`s →
`ActionCollector`), the AI viewer, training and evaluation all just choose the 15-way action
(`direction + 5 * {none, dash, sonar}`). Fixed 60 Hz tick, fixed 1920×1080 logical world (the window
letterboxes it), seeded RNG, no wall clock, no file I/O, no globals. Tick order:

1. movement input (acceleration; ¼ strength while dashing)
2. ability input: sonar fire **or** dash start (+1.0 reward only if the sonar actually fired)
3. player physics: drag, speed cap (not while dashing), integration, wall clamp (zeroes that axis' velocity)
4. obstacles move, scaled by this tick's sonar factor (**all** obstacles in all levels, including starfish already on screen)
5. sonar timers: active for 96 ticks, then a 300-tick cooldown; dash cooldown 180 ticks from the dash start
6. collision (pixel-perfect), **ignored for exactly 10 ticks after a dash starts**, in every level
7. levels 2/3: graze score; treasure pick-up (a lethal hit on the same tick wins)
8. reward + termination from the level's `IRewardStrategy`
9. time limit (`maxSteps`) ends the episode as **truncated**, never as terminated

`Simulation` is a value type: copying it snapshots the complete state including the RNG, so restoring
is assignment. This replaced the old `SimulationMemento`, which only saved a subset of the state (see
"Removed").

Rewards (`src/RewardStrategy.cpp`): level 1 `+0.05` per tick, `+0.02` more while moving, `-50` on
collision. Levels 2/3 `0.3 * (previous − current distance to treasure)` per tick, `+100` per treasure,
`-100` on collision. An optional, **non-official** idle-timeout rule (`-50` and termination after more than 200
idle ticks) exists only behind `--idle-timeout`. The human game, AI playback, evaluation and training all play
without it by default. Every tool builds its rules with `gameplayConfig()`, and CTest checks that evaluation,
training, playback and the human loop produce identical trajectories for the same seed and actions.

### Observation (56 floats, state schema 3)

Identical meaning in every level (`include/ObservationSchema.hpp`):

| Index | Feature |
|---|---|
| 0–2 | level one-hot |
| 3–4 | player centre x/y (world-normalised) |
| 5–6 | player velocity / 9 (clamped to ±1) |
| 7, 8 | dash invulnerability left, dash cooldown left |
| 9, 10 | sonar slow-down left, sonar cooldown (1 while active) |
| 11 | idle ticks / 200 |
| 12–14 | treasure present, treasure − player (dx, dy) |
| 15–54 | 8 threat slots × (present, dx, dy, vx, vy), nearest first, relative to the player |
| 55 | level-1 difficulty progress `min(tick, 499) / 499` (0 in levels 2/3) |

The level-1 spawn speed is `6 · 1.3^(min(tick, 499)/100)` px/tick, so `log(speed)` is linear in index 55. Schema 3
only appends index 55; indices 0–54 are exactly schema 2. Schema 1 (the original) had a different meaning for
several indices per level and no obstacle velocities in level 1. Models record their schema. Loaders, the exporter
and `play_hydronaut` reject any other schema. `hydronaut_dqn.*` and `hydronaut_dqn_v2.*` are protected names
that no tool writes. Why 8
threat slots are enough: [AI_README.md](../AI_README.md#is-eight-threat-slots-enough).

## Headless execution

`train_hydronaut`, `evaluate_hydronaut`, `bench_hydronaut` never create a window, OpenGL context,
texture, audio device or frame limiter, and run with no display server (`env -u DISPLAY …`; this is a
CTest case). **Remaining limitation:** they still link `libsfml-graphics`/`libsfml-system`, because the
sprite PNGs are decoded with `sf::Image`. That needs the shared libraries installed, not a display.
Only `hydronaut` and `play_hydronaut` need a display.

## Build

```bash
sudo apt-get install -y build-essential cmake libsfml-dev        # + xvfb for window tests on a headless box

# Torch disabled (default): game, AI playback, evaluation, benchmarks, tests. No LibTorch anywhere.
cmake -S . -B build-lite -DCMAKE_BUILD_TYPE=Release && cmake --build build-lite -j$(nproc)
ctest --test-dir build-lite --output-on-failure                  # 19 tests

# Torch enabled: adds training, export, DQN-maths and parity tests, real "Train on My Play"
cmake -S . -B build-train -DCMAKE_BUILD_TYPE=Release -DHYDRONAUT_WITH_TORCH=ON -DCMAKE_PREFIX_PATH=$PWD/libtorch
cmake --build build-train -j$(nproc)
ctest --test-dir build-train --output-on-failure                 # 25 tests
```

LibTorch 2.10.0 CPU: <https://download.pytorch.org/libtorch/cpu/libtorch-shared-with-deps-2.10.0%2Bcpu.zip>.
Run binaries from the repository root (assets are loaded relative to it). `./run.sh` builds and starts the game.

## Use

```bash
./build-lite/hydronaut                                           # play (arrows, Space dash, X sonar, P pause, F3/F4 debug)
./build-lite/play_hydronaut 2 42                                 # watch the AI, level 2, seed 42 (hold 4-8 frames, like training)
./build-lite/play_hydronaut 2 42 --hold 15 60                    # the original, slower cadence (explicit)
./build-lite/play_hydronaut 1 --policy heuristic                 # no model needed

./build-lite/evaluate_hydronaut --model hydronaut_dqn_v3.bin --episodes 50 --csv-dir out        # random vs heuristic vs DQN
./build-train/bench_hydronaut                                    # benchmarks (median/best of repeats)
scripts/package-linux.sh                                         # dist/hydronaut-linux-x86_64.tar.gz (no LibTorch)
```

Training the shipped configuration (Torch build; one LibTorch thread per run; about 25 min per seed here):

```bash
./build-train/train_hydronaut --schedule mixed --episodes 3000 --seed 1 \
    --double-dqn --lr 3e-4 --grad-clip 1000 --level-weights 3 1 1 --reward-scale 10 1 1 \
    --eps-horizons 75000 90000 30000 --eval-every 100 --eval-episodes 50 \
    --log-dir run1 --ckpt-dir run1/ckpt --out run1/model.pt
# or: scripts/run_experiments_v3.py myrun --configs H3_ddqn_l1w_l1x10 --seeds 1 2 3 4 5 --jobs 5
```

`run1/model.pt/.bin` is the checkpoint with the best **validation** score, `run1/model_final.*` the last
episode. Other options: `--replay uniform|level-balanced`, `--eps-schedule episode|decisions`, `--eps-min`,
`--obs-schema 2|3`, `--l1-danger-beta` (potential-based level-1 shaping, off by default), `--loss mse|huber`,
`--baseline-589de8a` (the previous algorithm), `--idle-timeout`, `--batch-log`. `train_hydronaut` defaults
are not the shipped recipe: Double DQN, lr, clip, level weights and reward scale must be passed as above.
Details: [AI_README.md](../AI_README.md), [NATIVE_INFERENCE.md](../NATIVE_INFERENCE.md).

## Tests

Unit/regression tests (not evidence of learning): native format and schema checks; simulation rules
(determinism, copy-restore, reset of all timers, dash immunity in all levels, sonar slow-down and tick timers,
boundaries, terminated vs truncated, treasure precedence, observation schema); replay sampling (distinct,
uniform, O(batch)); semi-MDP returns, variable-duration and partial-hold transitions; collision parity with
the original SFML code on the real sprites (72,000 randomised trials, bit-identical); DQN targets against the
written formula (terminal never bootstraps, truncation does, γ^k); seeded reproducibility of training down
to the bytes of the model; checkpoint schema protection; native-vs-LibTorch parity; headless CLI runs.
`tests/verify_format.py` re-implements the model format in numpy as an independent check.

## Removed

| Removed | Why |
|---|---|
| `Level1/2/3`, `SimulationEnvironment` (two update paths: `update()` for humans, `step()` for RL) | replaced by `Simulation`; the two paths differed in dash immunity, sonar, ordering, input handling (human acceleration was applied twice per tick) |
| `SimulationMemento`, per-class `Snapshot`s, `mock_memento` | incomplete (no RNG, rotation, cooldowns; restored clocks could not be set), no consumer besides its own demo. Replaced by copy-by-value, which is complete and tested |
| `EventBus`, `GameObservers` | string-typed `std::any` bus allocating per event; one observer printed to stdout on every event. Replaced by typed events in `StepResult` |
| always-on `telemetry.log` | `CommandQueue` wrote and flushed every command, also during training (the repository dir held a 97 MB log). Now opt-in via `HYDRONAUT_TELEMETRY=file` |
| invisible-window "headless" mode, wall-clock sonar/dash timers, `std::rand()` | replaced as described above |
| duplicate `Level2RewardStrategy`/`Level3RewardStrategy` | one `TreasureHuntRewardStrategy` |

Kept on purpose: Strategy (rewards), State (submarine), Command (input), Adapter/DI (`GameApp`, `IInterfaces`), Singleton (`AssetManager`, `Settings`).

## Results

Held-out test: 300 episodes per level on seeds used neither for training nor for checkpoint selection. Every
policy plays the same episodes with the same 4–8 frame holds and 8,000-frame limit. The table shows the paired
difference against the heuristic, mean over **5 training seeds** (sd over seeds). "CI>0" counts the seeds whose
95 % bootstrap CI is above zero. Full tables, per-seed results, learning curves and diagnostics:
[results/experiments_v3/README.md](../results/experiments_v3/README.md).

| | Level 1 Δ reward | CI>0 | Level 2 Δ reward | CI>0 | Level 3 Δ reward | CI>0 |
|---|---|---|---|---|---|---|
| previous algorithm (589de8a), 5 seeds | −13.8 (1.5) | 0/5 | +3,903 (1,003) | 5/5 | +391 (165) | 4/5 |
| **current (v3 recipe), 5 seeds** | **+18.6 (4.5)** | **5/5** | **+5,720 (1,168)** | **5/5** | **+935 (226)** | **5/5** |

Absolute numbers on the test set (shipped model `hydronaut_dqn_v3.bin` = seed 1, chosen by validation score):

| Level | random | heuristic | old `hydronaut_dqn_v2` | **`hydronaut_dqn_v3`** |
|---|---|---|---|---|
| 1 reward / survival frames | −21.1 / 405 | −5.5 / 778 | −22.8 / 472 | **20.9 / 1,029** |
| 2 reward / treasures | −48 / 0.2 | 1,710 / 8.3 | 5,139 / 25.1 | **5,814 / 28.7** |
| 3 reward / treasures | −46 / 0.2 | 863 / 4.1 | 1,448 / 6.9 | **1,770 / 8.7** |

What made the difference (ablations, each with 5 seeds, all on the same test set):

- **Double DQN, Adam lr 3e-4, gradient clip 1000.** Level-1 Q values were 2–10× above their theoretical maximum
  (≈ 7). That noise was larger than the gaps between actions. Level 1 went from −10.9 to −5.4.
- **More level-1 training and a 10× level-1 training reward.** Level 1 had a small share of every update in the
  shared network, because its TD errors are about 3× smaller than those of levels 2 and 3. Raising its stored
  reward (evaluation still uses the raw game reward) took level 1 from −3.0 to +18.6.
- **Level-balanced replay** (one third of every batch per level) and **per-level ε** each changed little alone.
  The **schema-3 difficulty feature** and **potential-based danger shaping** gave no measurable gain. Shrinking the
  level-2/3 rewards instead broke those levels. All of this is reported in the results README.
- Selecting the checkpoint on validation seeds by the **weakest level** (not the last episode, not total reward)
  matters: the final-episode models score 0.27–0.80 on validation, the selected ones 0.30–1.22.

## Limitations

- **Level-1 survival:** reward beats the heuristic in 5/5 seeds, but the survival-time CI is above zero in only 3/5
  (seed 4: +54 frames, CI −26…+135). About a third of level-1 episodes still end in the first 500 frames,
  for the DQN and the heuristic alike. Completion (alive at the 8,000-frame limit) stays near 0 % for every policy.
- Most updates are still gradient-clipped (global norms 10³–10⁴ before the clip at 1000); the MSE loss on returns
  of order 100 was not changed.
- Further level-1 variants (ε minimum 0.02, level-1 reward × 30, level weights 5:1:1) did not beat the shipped
  recipe on validation (3 seeds each). A 5,000-episode run was stopped unfinished.
- **Forgetting:** with the sequential curriculum level 2 collapses after the switch to level 3; use `--schedule mixed`.
- Results are CPU only, 5 training seeds, 300 test episodes per level. Network size is unchanged (128-128).
- "Train on My Play" is tested with synthetic transitions, not by a person at a keyboard. The human window was checked by screenshots under Xvfb.
- The GitHub workflow is written and YAML-validated but has not been run on GitHub; its commands were run locally.
- Linux x86-64 only; the package needs a desktop session with OpenGL and an audio server.

