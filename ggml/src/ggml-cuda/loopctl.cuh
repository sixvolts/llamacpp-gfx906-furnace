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
