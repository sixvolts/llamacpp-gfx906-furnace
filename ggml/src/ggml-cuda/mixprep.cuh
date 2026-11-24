#pragma once

#include "common.cuh"

#define GGML_CUDA_MIX_PREP_MAX_STATES 8

struct ggml_cuda_mix_prep_srcs {
    const float * ptr[GGML_CUDA_MIX_PREP_MAX_STATES];
    int64_t       stride[GGML_CUDA_MIX_PREP_MAX_STATES]; // floats per token
};

struct ggml_cuda_mix_prep_args {
    ggml_cuda_mix_prep_srcs srcs = {};  // state j of the RMS_NORM input, in order
    ggml_tensor * norm  = nullptr;      // RMS_NORM output, [n_embd, n_states, T]
    ggml_tensor * trans = nullptr;      // CONT of its transpose, [n_states, n_embd, T]
    float eps = 0.0f;
    bool  vec = false;                  // the RMS_NORM would take the vectorized path
};

void ggml_cuda_op_mix_prep(ggml_backend_cuda_context & ctx, const ggml_cuda_mix_prep_args & args);
