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

// the whole inkling2 mix(): the mix prep norms, then scores = MUL_MAT(norm, queries), SOFT_MAX, and
// out = MUL_MAT(CONT(TRANSPOSE(norm)), probs), each reduced like the kernel upstream would launch
struct ggml_cuda_mix_attn_args {
    ggml_cuda_mix_prep_srcs srcs = {};
    const float * query = nullptr;  // [ncols, nq] per token
    int64_t query_stride = 0;       // floats per token, 0 when repeated
    float * out = nullptr;          // [ncols, nq, ntok]
    int64_t ncols   = 0;
    int64_t nstates = 0;
    int64_t nq      = 0;
    int64_t ntok    = 0;
    float eps   = 0.0f;
    float scale = 1.0f;             // the SOFT_MAX scale
    int   score_block = 0;          // mul_mat_vec_f block size of the scores
    bool  out_seq_fma = false;      // odd nstates: the output GEMM accumulates by sequential fma (rocBLAS)
};

#define GGML_CUDA_MIX_ATTN_MAX_Q 8
// the staged states, beside ~8.5 KB of static buffers: AMD has 64 KB of LDS per block, CUDA 48 KB without opt-in
#ifdef GGML_USE_HIP
#define GGML_CUDA_MIX_ATTN_MAX_SMEM (48*1024)
#else
#define GGML_CUDA_MIX_ATTN_MAX_SMEM (36*1024)
#endif

void ggml_cuda_op_mix_attn(ggml_backend_cuda_context & ctx, const ggml_cuda_mix_attn_args & args);
