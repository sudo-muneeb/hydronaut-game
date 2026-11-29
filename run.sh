#!/bin/bash
# Build and run the human-playable game.
#   • With ./libtorch present (development checkout): full build (adds training tools).
#   • Without it (or HYDRONAUT_WITH_TORCH=OFF): lightweight build, no LibTorch needed.
# Override:  HYDRONAUT_WITH_TORCH=ON|OFF ./run.sh
set -e
ROOT="$(cd "$(dirname "$0")" && pwd)"
OUT="$ROOT/hydronaut"
if [ -z "${HYDRONAUT_WITH_TORCH:-}" ]; then
    if [ -d "$ROOT/libtorch" ]; then HYDRONAUT_WITH_TORCH=ON; else HYDRONAUT_WITH_TORCH=OFF; fi
fi
echo "═══════════════════════════════════════"
echo "  Building Hydronaut (HYDRONAUT_WITH_TORCH=$HYDRONAUT_WITH_TORCH)"
echo "═══════════════════════════════════════"
cmake -S "$ROOT" -B "$ROOT/build" -DCMAKE_BUILD_TYPE=Release \
      -DHYDRONAUT_WITH_TORCH="$HYDRONAUT_WITH_TORCH" \
      -DCMAKE_PREFIX_PATH="$ROOT/libtorch"
cmake --build "$ROOT/build" --target hydronaut -j"$(nproc)"
cp "$ROOT/build/hydronaut" "$OUT"
echo "Build successful → $OUT"
echo ""
echo "Running Hydronaut..."
cd "$ROOT"   # assets are loaded relative to the repository root
"$OUT"
