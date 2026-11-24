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
};

void ggml_cuda_op_conv_store(ggml_backend_cuda_context & ctx, const ggml_cuda_conv_store_args & args);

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
