#pragma once

#include "common.cuh"

// inputs and output of the inkling2_loop controller mix, all contiguous F32 of one shape
struct ggml_cuda_loop_ctl_args {
    const ggml_tensor * forget = nullptr; // before tanh
    const ggml_tensor * gain   = nullptr; // before tanh
    const ggml_tensor * cur    = nullptr;
    const ggml_tensor * msg    = nullptr;
    ggml_tensor       * dst    = nullptr;
};

void ggml_cuda_op_loop_ctl_mix(ggml_backend_cuda_context & ctx, const ggml_cuda_loop_ctl_args & args);

// the controller tail with both of its F32 matmuls: forget = W_f gate, gain = W_g gate (mul_mat_vec_f, one warp per row)
struct ggml_cuda_loop_ctl_mm_args {
    const float * wf   = nullptr; // [K, E]
    const float * wg   = nullptr; // [K, E]
    const float * gate = nullptr; // [K, T]
    const float * cur  = nullptr; // [E, T]
    const float * msg  = nullptr; // [E, T]
    float       * dst  = nullptr; // [E, T]
    int64_t K = 0;
    int64_t E = 0;
    int64_t T = 0;                // <= 8
    int64_t gate_stride = 0;      // floats per token
};

void ggml_cuda_op_loop_ctl_mm(ggml_backend_cuda_context & ctx, const ggml_cuda_loop_ctl_mm_args & args);
