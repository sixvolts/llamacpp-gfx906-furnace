#pragma once

#include "common.cuh"

struct ggml_cuda_l2_clip_args {
    const ggml_tensor * x     = nullptr;
    const ggml_tensor * scale = nullptr; // optional, broadcast over rows
    const ggml_tensor * tau   = nullptr; // optional, one value per nrows/nelements(tau) rows
    ggml_tensor       * dst   = nullptr;
    float n_scale   = 1.0f;
    float n_bias    = 0.0f;
    float threshold = 0.0f;
    float cmin      = 0.0f;
    float cmax      = 1.0f;
};

void ggml_cuda_op_l2_clip(ggml_backend_cuda_context & ctx, const ggml_cuda_l2_clip_args & args);
