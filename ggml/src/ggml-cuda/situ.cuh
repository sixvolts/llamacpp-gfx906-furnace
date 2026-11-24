#pragma once

#include "common.cuh"

struct ggml_cuda_situ_args {
    const ggml_tensor * gate = nullptr;
    const ggml_tensor * up   = nullptr;
    ggml_tensor       * dst  = nullptr; // contiguous
    float s[8] = {}; // scale, bias of the 4 SCALE ops: gate in, gate out, up in, up out
};

void ggml_cuda_op_situ(ggml_backend_cuda_context & ctx, const ggml_cuda_situ_args & args);
