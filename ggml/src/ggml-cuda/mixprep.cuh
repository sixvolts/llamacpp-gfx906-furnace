#pragma once

#include "common.cuh"

#define GGML_CUDA_MIX_PREP_MAX_STATES 8

struct ggml_cuda_mix_prep_srcs {
    const float * ptr[GGML_CUDA_MIX_PREP_MAX_STATES];
    int64_t       stride[GGML_CUDA_MIX_PREP_MAX_STATES]; // floats per token
    float       * raw[GGML_CUDA_MIX_PREP_MAX_STATES];    // optional contiguous copy of the input (a fused CONT)
    bool          copy[GGML_CUDA_MIX_PREP_MAX_STATES];   // already normalized: copied, not normalized
};

// n_states rows of n_cols per token, each normalized like RMS_NORM, written to [n_cols, n_states, n_tok]
// (the CONCAT layout) and optionally transposed to [n_states, n_cols, n_tok]
struct ggml_cuda_mix_prep_args {
    ggml_cuda_mix_prep_srcs srcs = {};  // state j, in order
    float * norm  = nullptr;
    float * trans = nullptr;            // optional
    int64_t ncols   = 0;
    int64_t nstates = 0;
    int64_t ntok    = 0;
    float eps = 0.0f;
    bool  vec = false;                  // the RMS_NORM would take the vectorized path
};

void ggml_cuda_op_mix_prep(ggml_backend_cuda_context & ctx, const ggml_cuda_mix_prep_args & args);
