#!/usr/bin/env bash
# Convert a trained LibTorch checkpoint (.pt) into the framework-free native model (.bin)
# that play_hydronaut and the Linux release use. Needs LibTorch (export only).
#
#   scripts/export-model.sh [input.pt] [output.bin]
#   LIBTORCH_DIR=/path/to/libtorch scripts/export-model.sh
#
# The .pt is only read, never modified. Default paths: ./hydronaut_dqn_v3.pt -> ./hydronaut_dqn_v3.bin
# A checkpoint trained on an older observation layout (state schema 1 or 2, e.g. the original
# hydronaut_dqn.pt) is rejected; pass --allow-legacy-schema as a 3rd+ argument only to
# inspect it (the result is tagged schema 1 and play_hydronaut will refuse it).
set -euo pipefail
ROOT="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.." && pwd)"
LIBTORCH_DIR="${LIBTORCH_DIR:-$ROOT/libtorch}"
INPUT="${1:-$ROOT/hydronaut_dqn_v3.pt}"
OUTPUT="${2:-$ROOT/hydronaut_dqn_v3.bin}"
EXTRA=("${@:3}")
BUILD="${BUILD_DIR:-$ROOT/build-train}"

[[ -f "$INPUT" ]] || { echo "Checkpoint not found: $INPUT (train one with train_hydronaut first)" >&2; exit 1; }
[[ -d "$LIBTORCH_DIR" ]] || { echo "LibTorch not found at $LIBTORCH_DIR (set LIBTORCH_DIR)" >&2; exit 1; }

cmake -S "$ROOT" -B "$BUILD" -DCMAKE_BUILD_TYPE=Release \
      -DHYDRONAUT_WITH_TORCH=ON -DCMAKE_PREFIX_PATH="$LIBTORCH_DIR" >/dev/null
cmake --build "$BUILD" --target export_hydronaut_model -j"$(nproc)"
BEFORE="$(sha256sum "$INPUT" | cut -d' ' -f1)"
"$BUILD/export_hydronaut_model" "${EXTRA[@]}" "$INPUT" "$OUTPUT"
AFTER="$(sha256sum "$INPUT" | cut -d' ' -f1)"
[[ "$BEFORE" == "$AFTER" ]] || { echo "ERROR: checkpoint changed during export!" >&2; exit 1; }
echo "Checkpoint untouched (sha256 $BEFORE)"
