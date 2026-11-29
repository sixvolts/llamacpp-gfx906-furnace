#pragma once

#include "common.cuh"

// inkling2 / recurrent short convolution input: CONCAT(past, x) along dim 0 and the CPY of its last columns to the state
struct ggml_cuda_conv_store_args {
    const ggml_tensor * a     = nullptr; // [n_a, C, S] f32, any strides
    const ggml_tensor * b     = nullptr; // [n_b, C, S] f32, any strides
    ggml_tensor       * cat   = nullptr; // [n_a + n_b, C, S] f32, contiguous
    ggml_tensor       * state = nullptr; // CPY destination, f32, the columns [col0, col0 + n_cols) of cat in order
    int64_t col0   = 0;
    int64_t n_cols = 0;
    // rollback slots (build_conv_state_store with n_rs_seq > 0) instead of the CPY: SET_ROWS of the kw overlapping
    // windows [win0 + w, win0 + w + n_cols) of cat to slot kw - 1 - w of slots ([n_cols, K, C, S], any strides)
    ggml_tensor * slots = nullptr;
    int64_t win0 = 0;
    int     kw   = 0;
};

void ggml_cuda_op_conv_store(ggml_backend_cuda_context & ctx, const ggml_cuda_conv_store_args & args);

// the rollback slots written from a CONCAT cat (build_conv_state_store with n_rs_seq > 0)
struct ggml_cuda_conv_slots {
    ggml_tensor * dst    = nullptr; // the SET_ROWS: [n_cols, K, C, S] view of the state, nb[0] == sizeof(float)
    int64_t       win0   = 0;       // window w covers the cat columns [win0 + w, win0 + w + n_cols) and goes to slot kw - 1 - w
    int64_t       n_cols = 0;
    int           kw     = 0;
};

// ARANGE(0, K, 1) -> SCALE(-1, K - 1) -> CPY to I32 (the slot order {K - 1, ..., 0}) -> SET_ROWS of the kw overlapping
// column windows of cat to the tail {kw - 1, ..., 0} of that order, as the next compute nodes from node i on; the slot
// order is used by nothing else, so it need not be computed. Returns the index of the SET_ROWS or -1.
int ggml_cuda_match_conv_slots(const ggml_cgraph * cgraph, int i, const ggml_tensor * cat, ggml_cuda_conv_slots & s);

// build_rs: FILL of one state row in place, then GET_ROWS of the states (rows read from the filled row get the fill value)
struct ggml_cuda_rs_gather_args {
    float         * states = nullptr; // [state_size, n_rows_total], row stride state_size
    int64_t         state_size = 0;
    int64_t         fill_row   = 0;
    float           fill_val   = 0.0f;
    const int32_t * ids  = nullptr;   // [n_out]
    int64_t         n_out = 0;
    float         * dst  = nullptr;   // [state_size, n_out], contiguous
};

void ggml_cuda_op_rs_gather(ggml_backend_cuda_context & ctx, const ggml_cuda_rs_gather_args & args);
