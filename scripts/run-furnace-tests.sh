#!/usr/bin/env bash
# Fast regression runner for fork-specific AMD HIP / shortlist / MoE-cache tests.
#
# Usage:
#   ROCR_VISIBLE_DEVICES=0 ./scripts/run-furnace-tests.sh [options]
#
# Options:
#   --build-dir DIR        CMake build directory (default: <repo>/build)
#   --skip-build           Do not rebuild test binaries before running
#   --skip-backend-ops     Skip targeted test-backend-ops GPU op checks
#   --mtp-model PATH       Run real-model MTP mixed top-k / catch-up graph test
#   --dspark-target PATH   Target GGUF for real-model DSpark graph test
#   --dspark-draft PATH    DSpark draft GGUF for real-model DSpark graph test
#   -h, --help             Show this help

set -euo pipefail

REPO_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
BUILD_DIR="$REPO_ROOT/build"
SKIP_BUILD=0
SKIP_BACKEND_OPS=0
MTP_MODEL=""
DSPARK_TARGET=""
DSPARK_DRAFT=""

require_arg() {
    if [[ "$2" -lt 2 ]]; then
        echo "Missing value for option: $1" >&2
        exit 1
    fi
}

while [[ $# -gt 0 ]]; do
    case "$1" in
        --build-dir)        require_arg "$1" "$#"; BUILD_DIR="$2"; shift 2 ;;
        --skip-build)       SKIP_BUILD=1; shift ;;
        --skip-backend-ops) SKIP_BACKEND_OPS=1; shift ;;
        --mtp-model)        require_arg "$1" "$#"; MTP_MODEL="$2"; shift 2 ;;
        --dspark-target)    require_arg "$1" "$#"; DSPARK_TARGET="$2"; shift 2 ;;
        --dspark-draft)     require_arg "$1" "$#"; DSPARK_DRAFT="$2"; shift 2 ;;
        -h|--help)
            sed -n '2,15p' "$0"
            exit 0
            ;;
        *)
            echo "Unknown option: $1" >&2
            exit 1
            ;;
    esac
done

if [[ ! -d "$BUILD_DIR" ]]; then
    echo "Build directory does not exist: $BUILD_DIR" >&2
    exit 1
fi
if [[ "$SKIP_BUILD" -eq 0 && ! -f "$BUILD_DIR/CMakeCache.txt" ]]; then
    echo "CMakeCache.txt not found in $BUILD_DIR (configure CMake first or pass --skip-build)." >&2
    exit 1
fi
if [[ -n "$MTP_MODEL" && ! -f "$MTP_MODEL" ]]; then
    echo "MTP model file not found: $MTP_MODEL" >&2
    exit 1
fi
if [[ -n "$DSPARK_TARGET" || -n "$DSPARK_DRAFT" ]]; then
    if [[ -z "$DSPARK_TARGET" || -z "$DSPARK_DRAFT" ]]; then
        echo "Both --dspark-target and --dspark-draft are required together." >&2
        exit 1
    fi
    if [[ ! -f "$DSPARK_TARGET" ]]; then
        echo "DSpark target model file not found: $DSPARK_TARGET" >&2
        exit 1
    fi
    if [[ ! -f "$DSPARK_DRAFT" ]]; then
        echo "DSpark draft model file not found: $DSPARK_DRAFT" >&2
        exit 1
    fi
fi

# Refresh CMake build files first so newly added test targets are visible to ctest/cmake --build
if [[ "$SKIP_BUILD" -eq 0 ]]; then
    (
        unset ROCM_PATH HIP_PATH
        cmake "$BUILD_DIR"
    )
fi

HAS_REPACK_HOST=0
if command -v ctest >/dev/null 2>&1; then
    CTEST_LIST=$(ctest --test-dir "$BUILD_DIR" -N 2>/dev/null || true)
    if printf '%s\n' "$CTEST_LIST" | grep -E '(^|: )test-repack-host$' >/dev/null; then
        HAS_REPACK_HOST=1
    fi
fi

TARGETS=(
    test-mtp-shortlist
    test-moe-cache-ops
    test-kv-cache
)

if [[ "$HAS_REPACK_HOST" -eq 1 ]]; then
    TARGETS+=(test-repack-host)
fi
if [[ "$SKIP_BACKEND_OPS" -eq 0 ]]; then
    TARGETS+=(test-backend-ops)
fi
if [[ -n "$MTP_MODEL" || -n "$DSPARK_TARGET" ]]; then
    TARGETS+=(test-shortlist-graph)
fi

if [[ "$SKIP_BUILD" -eq 0 ]]; then
    echo "=== Building test targets in $BUILD_DIR ==="
    CPUS=$(nproc 2>/dev/null || getconf _NPROCESSORS_ONLN 2>/dev/null || echo 4)
    JOBS=$(( CPUS / 2 ))
    [[ "$JOBS" -lt 1 ]] && JOBS=1
    (
        unset ROCM_PATH HIP_PATH
        cmake --build "$BUILD_DIR" --target "${TARGETS[@]}" -j"$JOBS"
    )
fi

BIN_DIR="$BUILD_DIR/bin"
for t in "${TARGETS[@]}"; do
    if [[ ! -x "$BIN_DIR/$t" ]]; then
        echo "Expected test binary missing or not executable: $BIN_DIR/$t" >&2
        exit 1
    fi
done

echo "=== Running model-free fork unit tests ==="
for t in test-mtp-shortlist test-moe-cache-ops test-kv-cache; do
    echo "--- $t ---"
    "$BIN_DIR/$t"
done

if [[ "$HAS_REPACK_HOST" -eq 1 ]]; then
    echo "--- test-repack-host ---"
    "$BIN_DIR/test-repack-host"
    echo "--- test-mtp-shortlist (GGML_CUDA_REPACK_Q8_0=1) ---"
    GGML_CUDA_REPACK_Q8_0=1 "$BIN_DIR/test-mtp-shortlist"
fi

if [[ "$SKIP_BACKEND_OPS" -eq 0 ]]; then
    echo "=== Running targeted test-backend-ops checks ==="
    for op in SSM_CONV GATED_DELTA_NET TOP_K ARGSORT; do
        echo "--- test-backend-ops -o $op ---"
        "$BIN_DIR/test-backend-ops" test -o "$op"
    done
fi

run_limited() {
    if command -v systemd-run >/dev/null 2>&1 && systemd-run --user --scope -q -p MemoryMax=24G true 2>/dev/null; then
        systemd-run --user --scope -q -p MemoryMax=24G "$@"
    else
        "$@"
    fi
}

if [[ -n "$MTP_MODEL" ]]; then
    echo "=== Running real-model MTP shortlist graph test ==="
    run_limited "$BIN_DIR/test-shortlist-graph" mtp "$MTP_MODEL"
fi

if [[ -n "$DSPARK_TARGET" ]]; then
    echo "=== Running real-model DSpark shortlist graph test ==="
    run_limited "$BIN_DIR/test-shortlist-graph" dspark "$DSPARK_TARGET" "$DSPARK_DRAFT"
fi

echo "=== ALL FURNACE TESTS PASSED ==="
