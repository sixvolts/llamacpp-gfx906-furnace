#!/usr/bin/env bash
# Three-tier regression runner for AMD HIP furnace forks (V620 gfx1030 & MI50 gfx906).
#
# Usage:
#   ROCR_VISIBLE_DEVICES=1 ./scripts/run-furnace-tests.sh [--tier 1|2|3] [options]
#
# Tiers:
#   --tier 1   Fast pre-commit gate (~45-75s, offline & model-free):
#              core CPU/GPU CTests + shortlist/MoE-cache/furnace-core/Python tests
#              + MI50 repacked unit tests (default + Q8_0/Q5_1 opt-in)
#   --tier 2   Pre-push gate (~3-5m, offline + synthetic fixtures):
#              Tier 1 + expanded test-backend-ops (-j 4, all fork-modified ops)
#              + MI50 Q3K_RELABEL=0 & test-repack-bench --check
#              + synthetic model fixtures (test-llama-context, fp8, speculative, opt, tiled-mulmat)
#   --tier 3   Pre-deploy E2E gate (real GGUF models + live llama-server):
#              Tier 2 (unless --only-tier3) + scripts/run-furnace-e2e.py
#
# Options:
#   --tier N               Test tier: 1 (default), 2, or 3
#   --only-tier3           With --tier 3, run only Tier 3 E2E without re-running Tiers 1-2
#   --build-dir DIR        CMake build directory (default: <repo>/build)
#   --skip-build           Do not rebuild test binaries before running
#   --skip-backend-ops     Skip test-backend-ops in Tier 2
#   --auto-models          Auto-discover real models in --models-dir (implies --tier 3 if tier not set)
#   --models-dir DIR       Model root for Tier 3 auto-discovery (default: /home/sixvolts/models)
#   --mtp-model PATH       Override MTP model for Tier 3 (implies --tier 3 if tier not set)
#   --dspark-target PATH   Override DSpark target for Tier 3
#   --dspark-draft PATH    Override DSpark draft for Tier 3
#   --dflash2-target PATH  Override DFlash2 target for Tier 3
#   --dflash2-draft PATH   Override DFlash2 draft for Tier 3
#   -h, --help             Show this help

set -euo pipefail

REPO_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
BUILD_DIR="$REPO_ROOT/build"
TIER=""
ONLY_TIER3=0
SKIP_BUILD=0
SKIP_BACKEND_OPS=0
AUTO_MODELS=0
MODELS_DIR="/home/sixvolts/models"
MTP_MODEL=""
DSPARK_TARGET=""
DSPARK_DRAFT=""
DFLASH2_TARGET=""
DFLASH2_DRAFT=""

require_arg() {
    if [[ "$2" -lt 2 ]]; then
        echo "Missing value for option: $1" >&2
        exit 1
    fi
}

while [[ $# -gt 0 ]]; do
    case "$1" in
        --tier)             require_arg "$1" "$#"; TIER="$2"; shift 2 ;;
        --only-tier3)       ONLY_TIER3=1; shift ;;
        --build-dir)        require_arg "$1" "$#"; BUILD_DIR="$2"; shift 2 ;;
        --skip-build)       SKIP_BUILD=1; shift ;;
        --skip-backend-ops) SKIP_BACKEND_OPS=1; shift ;;
        --auto-models)      AUTO_MODELS=1; shift ;;
        --models-dir)       require_arg "$1" "$#"; MODELS_DIR="$2"; shift 2 ;;
        --mtp-model)        require_arg "$1" "$#"; MTP_MODEL="$2"; shift 2 ;;
        --dspark-target)    require_arg "$1" "$#"; DSPARK_TARGET="$2"; shift 2 ;;
        --dspark-draft)     require_arg "$1" "$#"; DSPARK_DRAFT="$2"; shift 2 ;;
        --dflash2-target)   require_arg "$1" "$#"; DFLASH2_TARGET="$2"; shift 2 ;;
        --dflash2-draft)    require_arg "$1" "$#"; DFLASH2_DRAFT="$2"; shift 2 ;;
        -h|--help)
            sed -n '2,33p' "$0"
            exit 0
            ;;
        *)
            echo "Unknown option: $1" >&2
            exit 1
            ;;
    esac
done

if [[ -z "$TIER" ]]; then
    if [[ "$ONLY_TIER3" -eq 1 || "$AUTO_MODELS" -eq 1 || -n "$MTP_MODEL" || -n "$DSPARK_TARGET" || -n "$DSPARK_DRAFT" || -n "$DFLASH2_TARGET" || -n "$DFLASH2_DRAFT" ]]; then
        TIER=3
    else
        TIER=1
    fi
fi
if [[ "$TIER" != "1" && "$TIER" != "2" && "$TIER" != "3" ]]; then
    echo "Invalid --tier value: $TIER (must be 1, 2, or 3)" >&2
    exit 1
fi
if [[ "$ONLY_TIER3" -eq 1 && "$TIER" != "3" ]]; then
    echo "--only-tier3 requires --tier 3 (got --tier $TIER)" >&2
    exit 1
fi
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
if [[ -n "$DFLASH2_TARGET" || -n "$DFLASH2_DRAFT" ]]; then
    if [[ -z "$DFLASH2_TARGET" || -z "$DFLASH2_DRAFT" ]]; then
        echo "Both --dflash2-target and --dflash2-draft are required together." >&2
        exit 1
    fi
    if [[ ! -f "$DFLASH2_TARGET" ]]; then
        echo "DFlash2 target model file not found: $DFLASH2_TARGET" >&2
        exit 1
    fi
    if [[ ! -f "$DFLASH2_DRAFT" ]]; then
        echo "DFlash2 draft model file not found: $DFLASH2_DRAFT" >&2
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

CTEST_LIST=""
if command -v ctest >/dev/null 2>&1; then
    CTEST_LIST=$(ctest --test-dir "$BUILD_DIR" -N 2>/dev/null || true)
elif [[ "$ONLY_TIER3" -eq 0 ]]; then
    echo "ctest is required for Tier 1/2 tests but was not found in PATH." >&2
    exit 1
fi
has_ctest() {
    printf '%s\n' "$CTEST_LIST" | grep -E "(^|: )$1$" >/dev/null
}

IS_MI50_FORK=0
if has_ctest test-repack-host || [[ -f "$REPO_ROOT/tests/test-repack-gcn.cpp" ]]; then
    IS_MI50_FORK=1
fi

# ---------------------------------------------------------------------------
# Assemble CMake targets to build for the selected tier
# ---------------------------------------------------------------------------
TIER1_BIN_TESTS=(
    test-mtp-shortlist
    test-moe-cache-ops
    test-furnace-core
    test-kv-cache
    test-sampling
    test-reasoning-budget
    test-batch-alloc
    test-llama-mmap
    test-gguf
    test-alloc
    test-backend-tensor
    test-backend-sched
    test-grammar-parser
    test-grammar-integration
    test-llama-grammar
    test-json-schema-to-grammar
    test-chat
    test-chat-auto-parser
    test-chat-template
    test-server-component
    test-mtmd-c-api
    test-mtmd-impl
)

TIER1_TOK_TESTS=(
    test-tokenizer-0-qwen35
    test-tokenizer-0-llama-bpe
    test-tokenizer-0-gemma-4
    test-tokenizer-0-command-r
    test-tokenizer-0-deepseek-llm
)

TARGETS=()
if [[ "$ONLY_TIER3" -eq 0 ]]; then
    TARGETS+=("${TIER1_BIN_TESTS[@]}" test-tokenizer-0)
    if [[ "$IS_MI50_FORK" -eq 1 ]]; then
        TARGETS+=(test-repack-host test-repack-gcn)
    fi
fi

if [[ "$TIER" -ge 2 && "$ONLY_TIER3" -eq 0 ]]; then
    if [[ "$SKIP_BACKEND_OPS" -eq 0 ]]; then
        TARGETS+=(test-backend-ops)
    fi
    if [[ "$IS_MI50_FORK" -eq 1 ]]; then
        TARGETS+=(test-repack-bench)
    fi
    TARGETS+=(
        test-llama-archs
        test-llama-context
        test-fp8
        test-speculative-rejection-sampling
        test-opt
        test-tiled-mulmat
    )
fi

if [[ "$TIER" -ge 3 ]]; then
    TARGETS+=(test-shortlist-graph llama-server llama-completion llama-mtmd-cli)
fi

if [[ "$SKIP_BUILD" -eq 0 && "${#TARGETS[@]}" -gt 0 ]]; then
    echo "=== Building Tier $TIER targets in $BUILD_DIR ==="
    CPUS=$(nproc 2>/dev/null || getconf _NPROCESSORS_ONLN 2>/dev/null || echo 4)
    JOBS=$(( CPUS / 2 ))
    [[ "$JOBS" -lt 1 ]] && JOBS=1
    (
        unset ROCM_PATH HIP_PATH
        cmake --build "$BUILD_DIR" --target "${TARGETS[@]}" -j"$JOBS"
    )
fi

BIN_DIR="$BUILD_DIR/bin"

# ---------------------------------------------------------------------------
# TIER 1: Fast offline pre-commit suite
# ---------------------------------------------------------------------------
if [[ "$ONLY_TIER3" -eq 0 ]]; then
    echo "=== [Tier 1] Core fork unit tests & fast offline CTests ==="
    for t in test-mtp-shortlist test-moe-cache-ops test-furnace-core; do
        echo "--- $t ---"
        "$BIN_DIR/$t"
    done

    if [[ "$IS_MI50_FORK" -eq 1 ]]; then
        echo "--- test-repack-host ---"
        "$BIN_DIR/test-repack-host"
        echo "--- test-repack-gcn (default) ---"
        "$BIN_DIR/test-repack-gcn"
        echo "--- test-mtp-shortlist (GGML_CUDA_REPACK_Q8_0=1) ---"
        GGML_CUDA_REPACK_Q8_0=1 "$BIN_DIR/test-mtp-shortlist"
        echo "--- test-repack-gcn (GGML_CUDA_REPACK_Q8_0=1 GGML_CUDA_REPACK_Q5_1=1) ---"
        GGML_CUDA_REPACK_Q8_0=1 GGML_CUDA_REPACK_Q5_1=1 "$BIN_DIR/test-repack-gcn"
    fi

    echo "--- Python fork unit tests ---"
    python3 "$REPO_ROOT/tests/test-furnace-python.py"

    echo "--- Offline CTest suite (runtime/chat/grammar/tokenizer/mtmd) ---"
    TIER1_CTEST_NAMES=(
        test-kv-cache
        test-sampling
        test-reasoning-budget
        test-batch-alloc
        test-llama-mmap
        test-gguf
        test-alloc
        test-backend-tensor
        test-backend-sched
        test-grammar-parser
        test-grammar-integration
        test-llama-grammar
        test-json-schema-to-grammar
        test-chat
        test-chat-auto-parser
        test-chat-template
        test-server-component
        test-mtmd-c-api
        test-mtmd-impl
        "${TIER1_TOK_TESTS[@]}"
    )
    REGEX="^($(IFS='|'; echo "${TIER1_CTEST_NAMES[*]}"))$"
    ctest --test-dir "$BUILD_DIR" --output-on-failure -j4 -R "$REGEX"
fi

# ---------------------------------------------------------------------------
# TIER 2: Expanded GPU backend ops + MI50 repack extras + synthetic fixtures
# ---------------------------------------------------------------------------
if [[ "$TIER" -ge 2 && "$ONLY_TIER3" -eq 0 ]]; then
    echo "=== [Tier 2] Expanded GPU backend ops & synthetic model fixtures ==="

    if [[ "$SKIP_BACKEND_OPS" -eq 0 ]]; then
        COMMON_OPS="MUL_MAT_ID.*,ADD_ID,FLASH_ATTN_EXT,SSM_CONV.*,SSM_SCAN.*,GATED_DELTA_NET.*,TOP_K.*,TOPK_.*,ARGSORT,ARGMAX,CONCAT,UNARY,CPY,GET_ROWS.*,SET_ROWS,RMS_NORM.*,ROPE.*,IM2COL.*,CONV_2D.*,CONV_3D,SOLVE_TRI,COUNT_EQUAL,LIGHTNING_INDEXER,RWKV_WKV7,DSV4_HC.*,INTERNAL_SAXPY,GLU_SPLIT,NORM_MUL_ADD,ADD_RMS_NORM.*,ADD_UNARY_MUL,GROUP_NORM_MUL_ADD"
        if [[ "$IS_MI50_FORK" -eq 1 ]]; then
            ARCH_OPS="QSA_POOL,QSA_SCORE,HC_POST_NORM,GATE_NORM,NORM_SCALE_CHAIN,SIGMOID_MUL_ADD"
        else
            ARCH_OPS="Q8_1_EPILOGUE,ADD_SOFTPLUS_MUL,GDN_PROLOGUE"
        fi
        echo "--- test-backend-ops test -j 4 (all fork-modified ops) ---"
        "$BIN_DIR/test-backend-ops" test -j 4 -o "${COMMON_OPS},${ARCH_OPS}"
    fi

    if [[ "$IS_MI50_FORK" -eq 1 ]]; then
        echo "--- test-repack-gcn (GGML_CUDA_Q3K_RELABEL=0) ---"
        GGML_CUDA_Q3K_RELABEL=0 "$BIN_DIR/test-repack-gcn"
        echo "--- test-repack-bench --check --dead 0.2 --ids-view ---"
        "$BIN_DIR/test-repack-bench" --check --dead 0.2 --ids-view -r 1 -w 0
    fi

    echo "--- Synthetic model fixture CTests (llama-context, fp8, speculative, opt, tiled-mulmat) ---"
    # Run sequentially (-j1) so GPU contexts & fixture generation do not contend for VRAM
    TIER2_FIXTURE_REGEX="^(test-generate-models|test-llama-context|test-generate-fp8-models|test-fp8-requantize|test-fp8-kv|test-generate-speculative-target|test-speculative-rejection-sampling|test-opt|test-tiled-mulmat)$"
    ctest --test-dir "$BUILD_DIR" --output-on-failure -j1 -R "$TIER2_FIXTURE_REGEX"
fi

# ---------------------------------------------------------------------------
# TIER 3: Real multi-family GGUF models & live concurrent llama-server E2E
# ---------------------------------------------------------------------------
if [[ "$TIER" -ge 3 ]]; then
    echo "=== [Tier 3] Multi-model & live llama-server E2E ==="
    E2E_ARGS=(--build-dir "$BUILD_DIR" --models-dir "$MODELS_DIR")
    [[ -n "$MTP_MODEL" ]]      && E2E_ARGS+=(--mtp-model "$MTP_MODEL")
    [[ -n "$DSPARK_TARGET" ]]  && E2E_ARGS+=(--dspark-target "$DSPARK_TARGET")
    [[ -n "$DSPARK_DRAFT" ]]   && E2E_ARGS+=(--dspark-draft "$DSPARK_DRAFT")
    [[ -n "$DFLASH2_TARGET" ]] && E2E_ARGS+=(--dflash2-target "$DFLASH2_TARGET")
    [[ -n "$DFLASH2_DRAFT" ]]  && E2E_ARGS+=(--dflash2-draft "$DFLASH2_DRAFT")
    python3 "$REPO_ROOT/scripts/run-furnace-e2e.py" "${E2E_ARGS[@]}"
fi

echo "=== ALL FURNACE TIER $TIER TESTS PASSED ==="
