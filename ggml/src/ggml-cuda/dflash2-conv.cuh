#pragma once

#include "common.cuh"

void ggml_cuda_op_dflash2_conv(
        ggml_backend_cuda_context & ctx,
        const ggml_tensor * hidden,
        const ggml_tensor * dynamic,
        const ggml_tensor * base,
        ggml_tensor * dst,
        int64_t block_size,
        int64_t group_size,
        int side);
