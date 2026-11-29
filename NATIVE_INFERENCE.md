# Native C++ inference, model export and release builds

Hydronaut runs its trained DQN **without LibTorch**. Training and export need LibTorch (development build); the
game, `play_hydronaut` and `evaluate_hydronaut` use a small standard-C++17 engine (`NativeDQN`).

| CMake option | Builds | Needs LibTorch |
|---|---|---|
| `HYDRONAUT_WITH_TORCH=OFF` (default) | `hydronaut`, `play_hydronaut`, `evaluate_hydronaut`, `bench_hydronaut` and the Torch-free tests | no (`find_package(Torch)` is never called) |
| `HYDRONAUT_WITH_TORCH=ON` | all of the above + `train_hydronaut`, `export_hydronaut_model`, `eval_native_vs_torch`, more tests | yes |

Target layout: `hydronaut_native` <- `hydronaut_sim` <- `hydronaut_masks` <- `hydronaut_lib` <- executables
(see [README](README.md)). The former "Train on My Play" backend (no longer reachable from the menu) lives in one of two interchangeable backends chosen per executable
(`hydronaut_trainer_torch` for `hydronaut` in a Torch build, otherwise the inert stub). `play_hydronaut` never
links LibTorch.

## Commands
```bash
# Torch build: train, export
cmake -S . -B build-train -DHYDRONAUT_WITH_TORCH=ON -DCMAKE_PREFIX_PATH=$PWD/libtorch -DCMAKE_BUILD_TYPE=Release
cmake --build build-train -j$(nproc)
build-train/train_hydronaut --episodes 2000 --seed 1 --schedule mixed --out hydronaut_dqn_v2.pt   # also writes hydronaut_dqn_v2.bin
scripts/export-model.sh [in.pt] [out.bin]       # read-only on the .pt; rejects other state schemas

# Torch-free build: play, evaluate
cmake -S . -B build-lite -DCMAKE_BUILD_TYPE=Release && cmake --build build-lite -j$(nproc)
build-lite/play_hydronaut 2 42 [--model F] [--hold MIN MAX] [--episodes N] [--max-frames N] [--policy dqn|heuristic|random]
build-lite/evaluate_hydronaut --model hydronaut_dqn_v2.bin --episodes 50 --csv-dir out

ctest --test-dir build-lite  --output-on-failure     # window tests use xvfb-run when DISPLAY is unset
ctest --test-dir build-train --output-on-failure
scripts/package-linux.sh [--model PATH] [--model-note TEXT]    # dist/hydronaut-linux-x86_64.tar.gz, no LibTorch
```
`play_hydronaut` holds each action 4-8 frames, as training does. The original slower cadence is `--hold 15 60`.

## Binary model format v2 (`HYDNDQN`)
Little-endian. Specified in `include/NativeDQN.hpp`; implemented once (reader and writer) in `src/NativeDQN.cpp`.

| Offset | Size | Field |
|---|---|---|
| 0 | 8 | magic `"HYDNDQN\0"` |
| 8 | 4 | format version (2) |
| 12 | 4 | dtype (1 = float32) |
| 16 | 4 | layer count (3) |
| 20 | 16 | dims: 55, 128, 128, 15 |
| 36 | 8 | payload bytes (102,460) |
| 44 | 4 | CRC-32 of payload |
| **48** | **4** | **state schema (observation layout the network was trained on; this build requires 2)** |
| 52 | 102,460 | float32: fc1.W[128][55], fc1.b, fc2.W[128][128], fc2.b, fc3.W[15][128], fc3.b |

Weights use PyTorch `nn.Linear` layout `W[out][in]`. File size is exactly 102,512 bytes.

**Version 1** (the original files, e.g. `hydronaut_dqn.bin`) is the same without the schema field (48-byte header,
102,508 bytes) and is schema 1 by definition. It is readable only with `LoadOptions::allowLegacySchema` (parity
tools); `play_hydronaut`, `evaluate_hydronaut` and the game reject it with
`incompatible state schema: ... schema 1 ... this build uses schema 2`.

The loader rejects bad magic, unknown version/dtype, wrong layer count or dimensions, a state schema other than the
build's, wrong size (truncation/trailing bytes), CRC mismatch, and NaN/Inf weights; a failed load never replaces a
loaded model. Inference rejects wrong-length or non-finite states and non-finite outputs.
`tests/verify_format.py` re-implements the format and network in numpy from this specification and cross-checks the
C++ engine.

## Checkpoints (.pt) and the schema
`DQNAgent::save_model` writes the module archive plus the int64 key `hydronaut_state_schema`. Files written by the
original code have no key and count as schema 1. `export_hydronaut_model` rejects them (exit 1, explanation) unless
`--allow-legacy-schema` is given, in which case the output header says schema 1. `DQNAgent::save_model`,
`export_native_model`, `train_hydronaut` and `HumanTrainer` refuse to overwrite an existing file of another schema,
so `hydronaut_dqn.pt` and `hydronaut_dqn.bin` cannot be clobbered by a training run (tested; their SHA-256 is the
same before and after the whole test suite: `4a32b14e...` / `91f5530d...`).

## What "parity with LibTorch" means here
Measured (`results/README.md` section 4), not assumed:

* Exported weights are **bit-identical** to the LibTorch weights; the float64 function of the exported weights equals
  LibTorch's own float64 forward pass (relative difference <= 1e-13).
* **Actions identical** in every comparison: 100,168 inputs on the original checkpoint (random, valid, boundary and
  real observations from the new simulation) and complete games on all three levels with 4-8 and 15-60 frame holds,
  native vs LibTorch: same actions, same outcomes; native vs native repeats are identical.
* float32 Q-values do **not** agree to 1e-5 absolute on the original checkpoint (max 6.25e-2 on out-of-domain stress
  inputs, ~2.9e-3 on real states) because its activations reach ~1e4, where one float32 ULP is ~1e-3; both engines lie
  within the rigorous worst-case rounding bound of the exact value. On a network with O(1) Q-values the engine meets
  1e-5 (synthetic network, `ctest -R NativeParitySynthetic`: 9.5e-7). On the shipped v2 model |dQ| <= 2.6e-4 at |Q| <= 465.
  `test_native_parity` therefore requires identical actions, the float64 equality and the rounding bound, and reports the
  strict criterion (`--strict` makes it mandatory).
