# Hydronaut

A 2D submarine game in C++17 (SFML) with a Deep Q-Network player. Dodge sea creatures, dash, fire sonar and,
on levels 2 and 3, collect treasure. The same deterministic simulation runs the human game, the AI player, headless
training and evaluation, so the AI plays exactly the game you do.

![Main menu](docs/images/menu.png)

| Level 1: survive the starfish | Level 2: treasure and urchins | Level 3: treasure and sharks |
|---|---|---|
| ![Level 1, AI playing](docs/images/ai_level1.png) | ![Level 2, AI playing](docs/images/ai_level2.png) | ![Level 3, AI playing](docs/images/ai_level3.png) |

*Screenshots show the bundled AI (`hydronaut_dqn_v3.bin`) playing. The bar at the bottom right is the action it chose.*

## Results

One 56-128-128-15 network plays all three levels. On 300 held-out episodes per level (seeds never used for
training or for choosing the checkpoint; every policy plays the same episodes with the same rules) it beats the
hand-written heuristic everywhere, with a positive paired 95 % confidence interval in **5 of 5 independently trained
seeds**:

| | random | heuristic | previous model (v2) | **v3 (shipped)** | v3 vs heuristic, mean of 5 seeds |
|---|---|---|---|---|---|
| Level 1 reward / survival | −21.1 / 405 frames | −5.5 / 778 | −22.8 / 472 | **20.9 / 1,029** | **+18.6** reward |
| Level 2 reward / treasures | −48 / 0.2 | 1,710 / 8.3 | 5,139 / 25.1 | **5,814 / 28.7** | **+5,720** reward |
| Level 3 reward / treasures | −46 / 0.2 | 863 / 4.1 | 1,448 / 6.9 | **1,770 / 8.7** | **+935** reward |

What made level 1 work: Double DQN with a lower learning rate (level-1 Q values were 2–10× above their possible
maximum), more level-1 episodes, and a 10× level-1 training reward so the shared network does not ignore it.
Level-balanced replay, per-level exploration, the new difficulty feature and reward shaping each changed little on
their own. The full ablation (A–H3, 5 seeds each), per-seed intervals, learning curves and Q/gradient diagnostics are in
[results/experiments_v3/README.md](results/experiments_v3/README.md).

**Known weakness:** level-1 *survival time* is significantly longer than the heuristic's in 3 of 5 seeds
(the reward gain is significant in all 5).

## Quick start

Download `hydronaut-linux-x86_64.tar.gz` from the [releases page](https://github.com/sudo-muneeb/hydronaut-game/releases)
(Linux x86-64, needs a desktop session with OpenGL and audio; SFML is bundled, no LibTorch):

```bash
tar xzf hydronaut-linux-x86_64.tar.gz && cd hydronaut-linux-x86_64
./run.sh                       # play: arrows move, Space dash, X sonar, P pause, Esc menu
./play-ai.sh 2                 # watch the AI on level 1, 2 or 3 (add a seed: ./play-ai.sh 2 42)
./evaluate.sh --model hydronaut_dqn_v3.bin --episodes 30      # headless: random vs heuristic vs DQN
```

## Build from source

```bash
sudo apt-get install -y build-essential cmake libsfml-dev      # + xvfb for the window tests on a headless box

# game, AI playback, evaluation, benchmarks (no LibTorch)
cmake -S . -B build-lite -DCMAKE_BUILD_TYPE=Release && cmake --build build-lite -j$(nproc)
ctest --test-dir build-lite --output-on-failure                # 19 tests
./build-lite/hydronaut                                         # play
./build-lite/play_hydronaut 1 7 --model hydronaut_dqn_v3.bin   # watch the AI, level 1, seed 7

# training and export (LibTorch 2.10 CPU unpacked in ./libtorch)
cmake -S . -B build-train -DCMAKE_BUILD_TYPE=Release -DHYDRONAUT_WITH_TORCH=ON -DCMAKE_PREFIX_PATH=$PWD/libtorch
cmake --build build-train -j$(nproc) && ctest --test-dir build-train --output-on-failure    # 25 tests
```

Run binaries from the repository root (assets are loaded relative to it). LibTorch:
<https://download.pytorch.org/libtorch/cpu/libtorch-shared-with-deps-2.10.0%2Bcpu.zip>.
The model files `hydronaut_dqn_v3.pt/.bin` are not in git; they are in the release archive, or train them as below.

## Train and evaluate

The shipped recipe (about 25 minutes per seed on one CPU thread; the flags are **not** the defaults):

```bash
./build-train/train_hydronaut --schedule mixed --episodes 3000 --seed 1 \
    --double-dqn --lr 3e-4 --grad-clip 1000 --level-weights 3 1 1 --reward-scale 10 1 1 \
    --eps-horizons 75000 90000 30000 --eval-every 100 --eval-episodes 50 \
    --log-dir run1 --ckpt-dir run1/ckpt --out run1/model.pt
./build-lite/evaluate_hydronaut --model run1/model.bin --episodes 300 --seed 9000001 --csv-dir run1/eval
# five seeds in parallel, with the full ablation ladder:  scripts/run_experiments_v3.py --help
```

`run1/model.pt/.bin` is the checkpoint with the best **validation** score (the weakest level's paired improvement over
the heuristic), not the last episode. Training, evaluation and playback use identical rules: same 4–8 frame action
holds and no idle timeout (opt in with `--idle-timeout`). Everything is seeded and reproducible; `--baseline-589de8a
--idle-timeout` reproduces the previous trainer's logs exactly.

## How it works

- **One simulation.** `Simulation::step(action)` is the only place the rules run: fixed 60 Hz tick, 1920×1080 world,
  seeded RNG, no wall clock. Humans, the AI viewer, training and evaluation only choose one of 15 actions
  (5 directions × {none, dash, sonar}).
- **Observation (56 floats, schema 3):** level one-hot, player state, ability cooldowns, treasure offset, the 8
  nearest threats (relative position and velocity), and the level-1 difficulty progress. Models record their schema and
  loaders reject any other, so an old model is never silently misread.
- **Semi-Markov DQN:** an action is held 4–8 frames and stored as one transition with a per-frame discount γ^k;
  collisions are terminal, the 8,000-frame limit is a truncation that still bootstraps.
- **Native inference:** `hydronaut_dqn_v3.bin` runs in plain C++ with no ML runtime and reproduces the LibTorch
  model's actions exactly (tested).

More: [docs/ARCHITECTURE.md](docs/ARCHITECTURE.md) (layout, tick order, rewards, observation table, tests),
[AI_README.md](AI_README.md) (agent and training details), [NATIVE_INFERENCE.md](NATIVE_INFERENCE.md) (model format),
[results/experiments_v3/README.md](results/experiments_v3/README.md) (experiments),
[RELEASE_NOTES.md](RELEASE_NOTES.md).

