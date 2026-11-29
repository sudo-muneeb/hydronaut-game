#!/usr/bin/env bash
# Build the lightweight (no-LibTorch) Linux release and pack it as a .tar.gz.
#
#   scripts/package-linux.sh [--model PATH] [--allow-no-model] [--keep-stage]
#
# Output : dist/hydronaut-linux-x86_64.tar.gz   (and dist/hydronaut-linux-x86_64/)
# Contents: bin/hydronaut, bin/play_hydronaut, bin/evaluate_hydronaut, hydronaut_dqn_v3.bin,
#           assets/, lib/ (bundled non-system shared libraries: SFML, OpenAL, codecs, ...),
#           run.sh, play-ai.sh, evaluate.sh, README.txt, SHA256SUMS
# Never contains LibTorch. The configuration is forced to HYDRONAUT_WITH_TORCH=OFF
# in a clean build directory, so find_package(Torch) is not even invoked.
#
# The model must be a native model of the CURRENT state schema (the loader rejects others).
# Default: ./hydronaut_dqn_v3.bin. If it is missing but a trained hydronaut_dqn_v3.pt and
# ./libtorch exist, scripts/export-model.sh is run first. --model PATH packages another
# schema-3 model (CI uses an untrained smoke-test model and says so in the package README).
set -euo pipefail

ROOT="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.." && pwd)"
BUILD="$ROOT/build-release"
NAME="hydronaut-linux-x86_64"
OUT="$ROOT/dist/$NAME"
ARCHIVE="$ROOT/dist/$NAME.tar.gz"
ALLOW_NO_MODEL=0
MODEL="$ROOT/hydronaut_dqn_v3.bin"
MODEL_NOTE=""
while [[ $# -gt 0 ]]; do
    case "$1" in
        --allow-no-model) ALLOW_NO_MODEL=1 ;;
        --model) MODEL="$(cd -- "$(dirname -- "$2")" && pwd)/$(basename -- "$2")"; shift ;;
        --model-note) MODEL_NOTE="$2"; shift ;;
        --keep-stage) ;;   # accepted for compatibility: the stage dir is always kept
        -h|--help) sed -n '2,16p' "${BASH_SOURCE[0]}"; exit 0 ;;
        *) echo "Unknown option: $1" >&2; exit 2 ;;
    esac
    shift
done

for cmd in cmake ldd tar awk readelf sha256sum gzip; do
    command -v "$cmd" >/dev/null || { echo "Missing required tool: $cmd" >&2; exit 1; }
done

# ── 1. The model ──────────────────────────────────────────────────────────────
if [[ ! -f "$MODEL" && "$MODEL" == "$ROOT/hydronaut_dqn_v3.bin" && -f "$ROOT/hydronaut_dqn_v3.pt" && -d "$ROOT/libtorch" ]]; then
    echo "==> hydronaut_dqn_v3.bin missing: exporting from hydronaut_dqn_v3.pt"
    "$ROOT/scripts/export-model.sh"
fi
if [[ ! -f "$MODEL" ]]; then
    if [[ $ALLOW_NO_MODEL -eq 1 ]]; then
        echo "WARNING: no hydronaut_dqn_v3.bin: the release will have NO AI playback model" >&2
        MODEL=""
    else
        echo "ERROR: $MODEL not found. Train one (train_hydronaut) or run scripts/export-model.sh," >&2
        echo "       or pass --allow-no-model to package the human game only." >&2
        exit 1
    fi
fi

# ── 2. Clean, Torch-free build ────────────────────────────────────────────────
echo "==> Configuring lightweight build (HYDRONAUT_WITH_TORCH=OFF)"
rm -rf -- "$BUILD"
# --disable-new-dtags => DT_RPATH, which (unlike DT_RUNPATH) also applies to the
# dependencies of bundled libraries, so the archive works without LD_LIBRARY_PATH.
cmake -S "$ROOT" -B "$BUILD" -DCMAKE_BUILD_TYPE=Release \
      -DHYDRONAUT_WITH_TORCH=OFF -DBUILD_TESTING=ON \
      -DCMAKE_INSTALL_RPATH='$ORIGIN/../lib' \
      -DCMAKE_EXE_LINKER_FLAGS='-Wl,--disable-new-dtags' >/dev/null
if grep -qi 'Torch_DIR\|TORCH_INSTALL_PREFIX' "$BUILD/CMakeCache.txt"; then
    echo "ERROR: Torch leaked into the release configuration" >&2; exit 1
fi
cmake --build "$BUILD" -j"$(nproc)"

echo "==> Running tests that need no display"
ctest --test-dir "$BUILD" --output-on-failure -R 'NativeDQN|RlCore|SimulationLogic|^Simulation$|CollisionParity|EvaluateHeadless|PlayModel_|ExecutionPaths'

# ── 3. Stage ──────────────────────────────────────────────────────────────────
rm -rf -- "$OUT"
mkdir -p "$OUT/lib"
cmake --install "$BUILD" --prefix "$OUT" --strip >/dev/null     # bin/hydronaut, bin/play_hydronaut, assets/
if [[ -n "$MODEL" ]]; then
    # Prove the model is loadable by the engine we ship (this also checks its state schema).
    printf '%s\n' "$(printf '0 %.0s' $(seq 56))" | "$BUILD/native_infer_cli" "$MODEL" >/dev/null
    cp "$MODEL" "$OUT/hydronaut_dqn_v3.bin"
fi

# Bundle every shared library the executables need EXCEPT the host-provided
# ones: glibc, libstdc++/libgcc, GPU/windowing/audio-server/desktop stacks.
is_host_lib() {
    case "$1" in
        ld-linux*|libc.so.*|libm.so.*|libdl.so.*|libpthread.so.*|librt.so.*|\
        libresolv.so.*|libnss_*|libutil.so.*|libgcc_s.so.*|libstdc++.so.*|\
        libGL*|libEGL*|libGLES*|libGLX*|libOpenGL*|libdrm*|libvulkan*|libgbm*|\
        libX*|libxcb*|libwayland*|libxkbcommon*|libudev*|libdbus*|libsystemd*|\
        libasound*|libpulse*|libpipewire*|libjack*|libcap.so.*|libbsd.so.*|libmd.so.*|\
        linux-vdso*) return 0 ;;
        *) return 1 ;;
    esac
}
bundle() {   # bundle <path-of-library>: copy once, by file name, following symlinks
    local name; name="$(basename "$1")"
    [[ -e "$OUT/lib/$name" ]] || cp -L "$1" "$OUT/lib/$name"
}
for exe in "$BUILD/hydronaut" "$BUILD/play_hydronaut" "$BUILD/evaluate_hydronaut"; do
    deps="$(ldd "$exe")"
    if grep -q 'not found' <<<"$deps"; then
        printf '%s\n' "$deps" >&2; echo "ERROR: unresolved runtime dependency" >&2; exit 1
    fi
    while IFS= read -r lib; do
        [[ -f "$lib" ]] || continue
        name="$(basename "$lib")"
        is_host_lib "$name" || bundle "$lib"
    done < <(awk '$2 == "=>" && $3 ~ /^\// {print $3}' <<<"$deps" | sort -u)
done
# Dependencies of the bundled libraries themselves (e.g. libsfml-audio -> libopenal -> libsndio).
for pass in 1 2 3; do
    for lib in "$OUT"/lib/*.so*; do
        [[ -f "$lib" ]] || continue
        while IFS= read -r dep; do
            [[ -f "$dep" ]] || continue
            name="$(basename "$dep")"
            is_host_lib "$name" || bundle "$dep"
        done < <(ldd "$lib" 2>/dev/null | awk '$2 == "=>" && $3 ~ /^\// {print $3}')
    done
done

cat > "$OUT/run.sh" <<'SH'
#!/usr/bin/env bash
# Human-playable game. Run from anywhere; assets are found next to this script.
set -euo pipefail
DIR="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
export LD_LIBRARY_PATH="$DIR/lib${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}"
cd "$DIR"
exec "$DIR/bin/hydronaut" "$@"
SH
cat > "$OUT/play-ai.sh" <<'SH'
#!/usr/bin/env bash
# Watch the trained AI play:  ./play-ai.sh [level 1|2|3] [seed] [--hold MIN MAX] ...
set -euo pipefail
DIR="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
if [[ ! -f "$DIR/hydronaut_dqn_v3.bin" && " $* " != *" --policy "* ]]; then
    echo "No hydronaut_dqn_v3.bin in this package: AI playback needs --policy heuristic|random." >&2
    exit 1
fi
export LD_LIBRARY_PATH="$DIR/lib${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}"
cd "$DIR"
exec "$DIR/bin/play_hydronaut" "$@"
SH
cat > "$OUT/evaluate.sh" <<'SH'
#!/usr/bin/env bash
# Headless evaluation (no display needed):  ./evaluate.sh --model hydronaut_dqn_v3.bin --episodes 30
set -euo pipefail
DIR="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
export LD_LIBRARY_PATH="$DIR/lib${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}"
cd "$DIR"
exec "$DIR/bin/evaluate_hydronaut" "$@"
SH
chmod +x "$OUT/run.sh" "$OUT/play-ai.sh" "$OUT/evaluate.sh"

cat > "$OUT/README.txt" <<'TXT'
Hydronaut - Linux x86_64 release (no LibTorch / PyTorch required)

  ./run.sh               play the game yourself
  ./play-ai.sh 2         watch the AI on level 1, 2 or 3 (action hold 4-8 frames, like training)
  ./play-ai.sh 2 42 --hold 15 60      seed 42, slower human-like action cadence
  ./play-ai.sh 2 --policy heuristic   built-in rule-based player (needs no model)
  ./evaluate.sh --model hydronaut_dqn_v3.bin --episodes 30 --csv-dir out
                         headless evaluation of random / heuristic / DQN policies, no display needed

Needs: a desktop session with OpenGL and an audio server (ALSA/PulseAudio) for the game and
the AI viewer; glibc and libstdc++ at least as new as the build machine's. SFML, OpenAL and
the audio/image codec libraries are bundled in lib/.

hydronaut_dqn_v3.bin is a network in the native Hydronaut model format (state schema 3, see
NativeDQN.hpp / ObservationSchema.hpp in the source repository). Models trained on the old
observation layouts (schema 1 and 2) are rejected on purpose. SHA256SUMS lists a checksum of every file.

Measured (300 held-out episodes per level, same seeds and rules for every policy; see
results/experiments_v3/README.md in the source repository):
  level 1  reward 20.9 (heuristic -5.5), survival 1,029 frames (heuristic 778)
  level 2  reward 5,814 (heuristic 1,710), 28.7 treasures per episode (heuristic 8.3)
  level 3  reward 1,770 (heuristic 863), 8.7 treasures per episode (heuristic 4.1)
TXT
if [[ -n "$MODEL_NOTE" ]]; then
    printf '\nMODEL NOTE: %s\n' "$MODEL_NOTE" >> "$OUT/README.txt"
fi

# ── 4. Verify the staged tree ─────────────────────────────────────────────────
echo "==> Verifying dependencies of the staged executables (no LD_LIBRARY_PATH)"
status=0
for exe in "$OUT/bin/hydronaut" "$OUT/bin/play_hydronaut" "$OUT/bin/evaluate_hydronaut"; do
    deps="$(env -u LD_LIBRARY_PATH ldd "$exe")"
    if grep -q 'not found' <<<"$deps"; then
        printf '%s\n' "$deps" | grep 'not found' >&2; echo "ERROR: $exe has unresolved libraries" >&2; status=1
    fi
    if grep -Eiq 'libtorch|libc10|libgomp|libcaffe2|torch_cpu|libprotobuf' <<<"$deps"; then
        echo "ERROR: LibTorch-related dependency in $exe" >&2; status=1
    fi
    readelf -d "$exe" | grep -E 'RPATH|RUNPATH' || true
done
if find "$OUT" \( -iname '*torch*' -o -iname 'libc10*' \) | grep -q .; then
    echo "ERROR: LibTorch files found in the package" >&2; status=1
fi
[[ $status -eq 0 ]] || exit 1

( cd "$OUT" && find . -type f ! -name SHA256SUMS -print0 | sort -z | xargs -0 sha256sum > SHA256SUMS )

# ── 5. Archive ────────────────────────────────────────────────────────────────
mkdir -p "$ROOT/dist"
rm -f -- "$ARCHIVE"
tar --sort=name --owner=0 --group=0 --numeric-owner -C "$ROOT/dist" -cf - "$NAME" | gzip -9n > "$ARCHIVE"

echo "==> Release: $ARCHIVE"
du -sh "$ARCHIVE" | awk '{print "    compressed:  " $1}'
du -sh "$OUT"     | awk '{print "    extracted:   " $1}'
printf '    bytes:       %s (archive), %s (extracted)\n' \
    "$(stat -c %s "$ARCHIVE")" "$(du -sb "$OUT" | cut -f1)"
echo "    bundled libs: $(ls "$OUT/lib" | wc -l)"
