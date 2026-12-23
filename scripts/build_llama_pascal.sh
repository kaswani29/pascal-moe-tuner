#!/usr/bin/env bash
# Ubuntu 24.04, CUDA 12.8, native NVIDIA Pascal (compute capability 6.1).
set -euo pipefail

die() { printf 'ERROR: %s\n' "$*" >&2; exit 1; }
require_tool() { command -v "$1" >/dev/null 2>&1 || die "Missing tool: $1"; }

openmp=OFF
for arg in "$@"; do
    case "$arg" in
        --with-openmp) openmp=ON ;;
        *) die "Unknown option: $arg" ;;
    esac
done

if [[ -n ${CUDA_HOME:-} ]]; then
    export PATH="$CUDA_HOME/bin:$PATH"
    nvcc="$CUDA_HOME/bin/nvcc"
    [[ -x "$nvcc" ]] || die "No executable nvcc in CUDA_HOME/bin"
else
    require_tool nvcc
    nvcc=$(command -v nvcc)
fi
version=$("$nvcc" --version)
if [[ $version =~ release[[:space:]]+([0-9]+)\.([0-9]+) ]]; then
    major=${BASH_REMATCH[1]}
    minor=${BASH_REMATCH[2]}
else
    die "Cannot parse nvcc release from: $version"
fi
printf 'Using CUDA %s.%s at %s\n' "$major" "$minor" "$nvcc"
if (( major >= 13 )); then
    echo "WARNING: CUDA 13 dropped offline sm_61 (Pascal) compilation support." >&2
    echo "Install CUDA 12.8 on Ubuntu 24.04 and set CUDA_HOME=/usr/local/cuda-12.8." >&2
    [[ ${ALLOW_UNSUPPORTED_CUDA:-0} == 1 ]] || die "Unsupported CUDA. Only ALLOW_UNSUPPORTED_CUDA=1 bypasses this check."
elif (( major < 12 )); then
    echo "Warning: CUDA < 12.0 may be too old. CUDA 12.8 is recommended." >&2
fi

require_tool cmake
require_tool git
if command -v ninja >/dev/null 2>&1; then
    generator=Ninja
else
    require_tool make
    generator='Unix Makefiles'
fi
if command -v nvidia-smi >/dev/null 2>&1; then
    nvidia-smi --query-gpu=name,compute_cap --format=csv || echo "GPU check unavailable" >&2
fi

LLAMA_DIR=${LLAMA_DIR:-"$PWD/llama.cpp"}
BUILD_DIR=${BUILD_DIR:-"$LLAMA_DIR/build-sm61"}
JOBS=${JOBS:-$(getconf _NPROCESSORS_ONLN 2>/dev/null || echo 4)}
export CUDA_CACHE_PATH=${CUDA_CACHE_PATH:-/var/cache/llama-cuda}
[[ $JOBS =~ ^[1-9][0-9]*$ ]] || die "JOBS must be a positive integer"

if [[ ! -d "$LLAMA_DIR" ]]; then
    git clone -- https://github.com/ggml-org/llama.cpp.git "$LLAMA_DIR"
elif [[ ${UPDATE_LLAMA:-0} == 1 || -n ${LLAMA_REF:-} ]]; then
    llama_real=$(cd "$LLAMA_DIR" && pwd -P)
    git_top=$(git -C "$LLAMA_DIR" rev-parse --show-toplevel 2>/dev/null) || die "LLAMA_DIR is not a git repository"
    [[ "$git_top" == "$llama_real" ]] || die "LLAMA_DIR must be its own git repository root, not nested inside $git_top"
    if [[ ${UPDATE_LLAMA:-0} == 1 ]]; then
        git -C "$LLAMA_DIR" pull --ff-only
    fi
fi
if [[ -n ${LLAMA_REF:-} ]]; then
    [[ "$LLAMA_REF" != -* ]] || die "LLAMA_REF must not start with '-'"
    commit=$(git -C "$LLAMA_DIR" rev-parse --verify --end-of-options "${LLAMA_REF}^{commit}") || die "Unknown LLAMA_REF: $LLAMA_REF"
    git -C "$LLAMA_DIR" checkout --detach "$commit"
fi
[[ -f "$LLAMA_DIR/CMakeLists.txt" ]] || die "LLAMA_DIR must contain llama.cpp sources"
if [[ -e "$LLAMA_DIR/.git" ]]; then
    git -C "$LLAMA_DIR" rev-parse HEAD
fi

cmake -S "$LLAMA_DIR" -B "$BUILD_DIR" -G "$generator" \
    -DCMAKE_CUDA_COMPILER="$nvcc" \
    -DGGML_CUDA=ON \
    -DCMAKE_CUDA_ARCHITECTURES=61 \
    -DGGML_CUDA_FA_ALL_QUANTS=ON \
    -DGGML_OPENMP="$openmp" \
    -DGGML_NATIVE=ON \
    -DCMAKE_BUILD_TYPE=Release
cmake --build "$BUILD_DIR" --config Release --target llama-server --parallel "$JOBS"
printf '\nVerify the server with\n  %q --version\n' "$BUILD_DIR/bin/llama-server"
printf 'Create a persistent directory writable by the service account, then configure\n'
printf '  export CUDA_CACHE_PATH=%q\n  export CUDA_CACHE_MAXSIZE=2147483648\n' "$CUDA_CACHE_PATH"
