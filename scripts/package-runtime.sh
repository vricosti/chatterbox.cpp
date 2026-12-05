#!/usr/bin/env bash
# Builds and packages the macOS runtime of chatterbox-server: the server
# (ggml linked statically, so the folder holds one binary), the dictionary
# that reads Japanese kanji, the licences and a manifest.json (file names, sizes, SHA-256, commit, backend), as a folder
# and a zip under dist/.
#
#   ./scripts/setup-ggml.sh                 # once: the pinned ggml and its patches
#   ./scripts/package-runtime.sh arm64      # Apple Silicon, Metal
#   ./scripts/package-runtime.sh x64        # Intel, CPU only
#
# Both targets build on either kind of Mac (Apple's toolchain cross-compiles).
#
# - GGML_NATIVE=OFF: never tuned for the build machine. arm64 is the ARMv8
#   baseline (NEON); x64 has the explicit floor AVX2, FMA, F16C, BMI2, the
#   same as the Windows runtime (every Intel Mac that runs macOS 13 has it).
# - arm64 uses Metal with the shader library embedded in the binary. x64 is
#   CPU only: ggml's Metal backend is not reliable on Intel graphics.
# - No OpenMP: Apple's toolchain ships none, and Homebrew's libomp would be
#   a library to carry. ggml uses its own threads and Accelerate.
# - The binary is signed ad hoc (required on arm64). It is not notarised.
#
# The build must be of a clean checkout: the manifest records HEAD.

set -euo pipefail

ARCH="${1:-}"
case "$ARCH" in
    arm64) OSX_ARCH=arm64;  TARGET=aarch64-apple-darwin; BACKEND=metal ;;
    x64)   OSX_ARCH=x86_64; TARGET=x86_64-apple-darwin;  BACKEND=cpu ;;
    *) echo "usage: $0 arm64|x64" >&2; exit 2 ;;
esac
# The oldest macOS the binary runs on: ggml's BLAS backend calls the
# Accelerate interface introduced with macOS 13.3 (ACCELERATE_NEW_LAPACK).
DEPLOYMENT_TARGET=13.3

SRC="$(cd "$(dirname "$0")/.." && pwd)"
cd "$SRC"

if [ -n "$(git status --porcelain --untracked-files=no)" ]; then
    echo "the checkout has changes: commit them first, the manifest records HEAD" >&2
    exit 1
fi
[ -f ggml/CMakeLists.txt ] || { echo "run scripts/setup-ggml.sh first" >&2; exit 1; }
COMMIT="$(git rev-parse HEAD)"
REPO="$(git remote get-url origin)"

BUILD="$SRC/build-macos-$ARCH"
FLAGS=(
    -DCMAKE_BUILD_TYPE=Release
    -DCMAKE_OSX_ARCHITECTURES="$OSX_ARCH"
    -DCMAKE_OSX_DEPLOYMENT_TARGET="$DEPLOYMENT_TARGET"
    -DBUILD_SHARED_LIBS=OFF
    -DGGML_NATIVE=OFF
    -DGGML_OPENMP=OFF
    -DCMAKE_DISABLE_FIND_PACKAGE_OpenMP=ON
    -DGGML_ACCELERATE=ON
    -DTTS_CPP_BUILD_TESTS=OFF
)
if [ "$BACKEND" = metal ]; then
    FLAGS+=(-DGGML_METAL=ON -DGGML_METAL_EMBED_LIBRARY=ON)
else
    FLAGS+=(-DGGML_METAL=OFF)
fi
if [ "$ARCH" = x64 ]; then
    FLAGS+=(-DGGML_AVX=ON -DGGML_AVX2=ON -DGGML_FMA=ON -DGGML_F16C=ON -DGGML_BMI2=ON)
fi

rm -rf "$BUILD"
cmake -S "$SRC" -B "$BUILD" "${FLAGS[@]}"
cmake --build "$BUILD" --target chatterbox-server -j"$(sysctl -n hw.ncpu)"

NAME="chatterbox-runtime-macos-$ARCH-$BACKEND"
OUT="$SRC/dist"
DIR="$OUT/$NAME"
rm -rf "$DIR"
mkdir -p "$DIR"

BIN="$DIR/chatterbox-server"
cp "$BUILD/chatterbox-server" "$BIN"
strip -x "$BIN"
codesign --force --sign - "$BIN"

# The package must run on a Mac with nothing installed: system libraries
# and frameworks only.
if otool -L "$BIN" | tail -n +2 | awk '{print $1}' | grep -Ev '^(/usr/lib/|/System/Library/)'; then
    echo "chatterbox-server depends on the libraries above, which macOS does not ship" >&2
    exit 1
fi
[ "$(lipo -archs "$BIN")" = "$OSX_ARCH" ] || { echo "wrong architecture: $(lipo -archs "$BIN")" >&2; exit 1; }

# The dictionary that reads Japanese kanji, built from the pinned IPAdic
# sources (downloaded once into build-ja-dict/, the result checked by hash).
# The server loads it from beside itself.
DICT="$SRC/build-ja-dict/chatterbox-ja.dict"
python3 "$SRC/scripts/build-ja-dict.py" --fetch "$DICT"
cp "$DICT" "$DIR/"

# Licences: this project's, then one notices file with each dependency's.
cp "$SRC/LICENSE" "$DIR/LICENSE-chatterbox.cpp.txt"
notice() {
    printf '%s\n%s\n%s\n' "$(printf '=%.0s' {1..78})" "$1" "$(printf '=%.0s' {1..78})"
    cat "$2"
    printf '\n\n'
}
{
    notice ggml "$SRC/ggml/LICENSE"
    for d in "$SRC"/third_party/*/; do
        lic="$(find "$d" -maxdepth 1 -type f \( -name 'LICENSE*' -o -name 'COPYING*' \) | sort | head -n 1)"
        [ -n "$lic" ] && notice "$(basename "$d")" "$lic"
    done
} > "$DIR/THIRD-PARTY-NOTICES.txt"

python3 - "$DIR" "$REPO" "$COMMIT" "$TARGET" "$BACKEND" "$DEPLOYMENT_TARGET" <<'PY'
import hashlib, json, os, sys
d, repo, commit, target, backend, min_macos = sys.argv[1:]
files = []
for name in sorted(os.listdir(d)):
    data = open(os.path.join(d, name), 'rb').read()
    files.append({'name': name, 'size': len(data), 'sha256': hashlib.sha256(data).hexdigest()})
manifest = {
    'upstream': {'repo': repo, 'commit': commit},
    'target': target,
    'backend': backend,
    'openmp': False,
    'min_macos': min_macos,
    'files': files,
}
with open(os.path.join(d, 'manifest.json'), 'w') as f:
    json.dump(manifest, f, indent=4)
    f.write('\n')
PY

ZIP="$OUT/$NAME-${COMMIT:0:7}.zip"
rm -f "$ZIP"
# -X: no extended attributes, so the archive holds the listed files only.
(cd "$DIR" && zip -q -X -9 "$ZIP" ./*)
printf '%s  %s bytes  sha256 %s\n' "$ZIP" "$(stat -f %z "$ZIP")" "$(shasum -a 256 "$ZIP" | cut -d' ' -f1)"
