#pragma once

#include "common.cuh"

#define CUDA_SET_ROWS_BLOCK_SIZE 256

void ggml_cuda_op_set_rows(ggml_backend_cuda_context & ctx, ggml_tensor * dst);

// SET_ROWS of K and of RMS_NORM(V) (no weight) into f16 caches, rows of nh heads of d values per token.
// The norm is that of rms_norm_f32's vector path with one 32-thread block per row (d <= 128), the f16
// conversion that of SET_ROWS, so the caches get the bytes of the three separate ops.
struct ggml_cuda_set_rows_kv_rms_args {
    const float * k   = nullptr;  // [d*nh] per token
    const float * v   = nullptr;  // the RMS_NORM input, [d] per (head, token)
    const void  * k_idx = nullptr;
    const void  * v_idx = nullptr;
    char        * k_dst = nullptr;
    char        * v_dst = nullptr;
    int64_t k_s1 = 0;             // floats per token
    int64_t v_s1 = 0;             // floats per head
    int64_t v_s2 = 0;             // floats per token
    int64_t k_idx_s = 0;          // indices per token
    int64_t v_idx_s = 0;
    int64_t k_dst_nb1 = 0;        // bytes per cache row
    int64_t v_dst_nb1 = 0;
    int     d   = 0;
    int     nh  = 0;
    int     ntok = 0;
    float   eps = 0.0f;
    bool    idx_i64 = false;
};

void ggml_cuda_op_set_rows_kv_rms(ggml_backend_cuda_context & ctx, const ggml_cuda_set_rows_kv_rms_args & a);
