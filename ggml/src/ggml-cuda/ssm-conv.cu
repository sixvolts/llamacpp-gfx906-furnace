#include "common.cuh"
#include "ssm-conv.cuh"
#include "convstore.cuh"
#include "unary.cuh"

// the MUL by a tap and the ADD to the running sum round separately, as the separate kernels do
// (nvcc ignores the pragma, so CUDA uses the _rn intrinsics; on HIP those are header functions that can still be
// contracted once inlined, so HIP uses plain operators under the pragma)
static __device__ __forceinline__ float ssm_conv_add_tap(const float y, const float x, const float tap) {
#pragma clang fp contract(off)
#ifdef GGML_USE_HIP
    const float term = x * tap;
    return y + term;
#else
    return __fadd_rn(y, __fmul_rn(x, tap));
#endif
}

template <bool apply_silu, size_t split_d_inner, size_t d_conv, bool resid = false>
static __global__ void ssm_conv_f32(const float * src0_ptr, const float * src1_ptr,
                                    const float * bias_ptr,
                                    const int64_t src0_nb0, const int64_t src0_nb1, const int64_t src0_nb2, const int64_t src1_nb1,
                                    float * dst_ptr, const int64_t dst_nb0, const int64_t dst_nb1, const int64_t dst_nb2,
                                    const int64_t n_t, const ggml_cuda_ssm_conv_resid r = {}) {
    ggml_cuda_pdl_lc();
    const float * GGML_CUDA_RESTRICT src0 = src0_ptr;
    const float * GGML_CUDA_RESTRICT src1 = src1_ptr;
    const float * GGML_CUDA_RESTRICT bias = bias_ptr;
    float       * dst                     = dst_ptr;
    GGML_UNUSED(src0_nb0);
    const int tid  = threadIdx.x;
    const int bidx = blockIdx.x;
    const int bidy = blockIdx.y;

    const float * x_block = (const float *) ((const char *) src0 + (int64_t) bidx * src0_nb2 + (int64_t) bidy * split_d_inner * src0_nb1);
    const float * w_block = (const float *) ((const char *) src1 + (int64_t) bidy * split_d_inner * src1_nb1);
    float *       y_block = (float *) ((char *) dst + (int64_t) bidx * dst_nb2 + (int64_t) bidy * split_d_inner * dst_nb0);

    const int64_t stride_x = src0_nb1 / sizeof(float);
    const int64_t stride_w = src1_nb1 / sizeof(float);
    const int64_t stride_y = dst_nb1 / sizeof(float);

    float x[d_conv] = { 0.0f };
    float w[d_conv] = { 0.0f };

    ggml_cuda_pdl_sync();
#pragma unroll
    for (size_t j = 0; j < d_conv; j++) {
        w[j] = w_block[tid * stride_w + j];
    }

    float b = bias != nullptr ? bias[bidy * split_d_inner + tid] : 0.0f;

    for (int64_t i = 0; i < n_t; i++) {
        float sumf = 0.0f;

        if (i == 0) {
            for (size_t j = 0; j < d_conv; j++) {
                x[j] = x_block[tid * stride_x + j];
            }
        } else {
            x[(i - 1) % d_conv] = x_block[tid * stride_x + i + d_conv - 1];
        }

#pragma unroll
        for (size_t j = 0; j < d_conv; j++) {
            sumf += x[(i + j) % d_conv] * w[j];
        }
        sumf += b;
        float y = apply_silu ? ggml_cuda_op_silu_single(sumf) : sumf;
        if constexpr (resid) {
            if (r.taps) {
                const int     c     = bidy*split_d_inner + tid;
                const int64_t token = (int64_t) bidx*n_t + i;
                const float * tp    = r.taps + d_conv*(c/r.head_dim + r.n_heads*token);
#pragma unroll
                for (size_t lag = 0; lag < d_conv; lag++) {
                    y = ssm_conv_add_tap(y, x_block[tid * stride_x + i + d_conv - 1 - lag], tp[lag]);
                }
            }
            // the ADD(res, conv) and SCALE that follow, as their kernels compute them
            const float s = r.res[((int64_t) bidx*n_t + i)*r.res_stride + (int64_t) bidy*split_d_inner + tid] + y;
            y = r.scale * s + r.bias;
            if (r.res2) {
                y = r.res2[((int64_t) bidx*n_t + i)*r.res_stride + (int64_t) bidy*split_d_inner + tid] + y;
            }
        }
        y_block[i * stride_y + tid] = y;
    }
}

template <bool apply_silu, size_t split_d_inner, size_t d_conv, int64_t split_n_t, bool resid = false>
static __global__ void ssm_conv_long_token_f32(const float * __restrict__ src0, const float * __restrict__ src1,
                                               const float * __restrict__ bias,
                                               const int64_t src0_nb0, const int64_t src0_nb1, const int64_t src0_nb2,
                                               const int64_t src1_nb1, float * dst, const int64_t dst_nb0,
                                               const int64_t dst_nb1, const int64_t dst_nb2, const int64_t n_t,
                                               const ggml_cuda_ssm_conv_resid r = {}) {
    const int tid  = threadIdx.x;
    const int bidx = blockIdx.x;
    const int bidy = blockIdx.y;
    const int bidz = blockIdx.z;

    const float * x_block = (const float *) ((const char *) src0 + (int64_t) bidx * src0_nb2 + (int64_t) bidy * split_d_inner * src0_nb1 +
                                             (int64_t) bidz * split_n_t * src0_nb0);
    const float * w_block = (const float *) ((const char *) src1 + (int64_t) bidy * split_d_inner * src1_nb1);
    float *       y_block =
        (float *) ((char *) dst + (int64_t) bidx * dst_nb2 + (int64_t) bidz * split_n_t * dst_nb1 + (int64_t) bidy * split_d_inner * dst_nb0);

    const int64_t stride_x = src0_nb1 / sizeof(float);
    const int64_t stride_w = src1_nb1 / sizeof(float);
    const int64_t stride_y = dst_nb1 / sizeof(float);

    const int64_t local_n_t = min(split_n_t, n_t - bidz * split_n_t);
    const int     n_cols    = d_conv - 1 + split_n_t;

    extern __shared__ float smem[];

    constexpr int load_cols   = d_conv - 1 + split_n_t;
    constexpr int total_elems = split_d_inner * load_cols;
    int row = tid / load_cols;
    int col = tid % load_cols;
#pragma unroll
    for (int idx = 0; idx < total_elems; idx += split_d_inner) {
        if (row < (int)split_d_inner) {
            smem[row * n_cols + col] = x_block[row * stride_x + col];
        }

        col += split_d_inner;
        row += col / load_cols;
        col  = col % load_cols;
        if (idx >= total_elems - tid - split_d_inner) {
            break;
        }
    }
    __syncthreads();

    // Load weights into registers (done once, small)
    float w[d_conv] = { 0.0f };
#pragma unroll
    for (size_t j = 0; j < d_conv; j++) {
        w[j] = w_block[tid * stride_w + j];
    }

    float b = bias != nullptr ? bias[bidy * split_d_inner + tid] : 0.0f;

    // Compute from shared memory
    for (int64_t i = 0; i < local_n_t; i++) {
        float sumf = 0.0f;
#pragma unroll
        for (size_t j = 0; j < d_conv; j++) {
            sumf += smem[tid * n_cols + i + j] * w[j];
        }
        sumf += b;
        float y = apply_silu ? ggml_cuda_op_silu_single(sumf) : sumf;
        if constexpr (resid) {
            // the epilogue of ssm_conv_f32<..., true>, on the same values
            const int64_t token = (int64_t) bidx*n_t + bidz*split_n_t + i;
            const int     c     = bidy*split_d_inner + tid;
            if (r.taps) {
                const float * tp = r.taps + d_conv*(c/r.head_dim + r.n_heads*token);
#pragma unroll
                for (size_t lag = 0; lag < d_conv; lag++) {
                    y = ssm_conv_add_tap(y, smem[tid * n_cols + i + d_conv - 1 - lag], tp[lag]);
                }
            }
            const float s = r.res[token*r.res_stride + c] + y;
            y = r.scale * s + r.bias;
            if (r.res2) {
                y = r.res2[token*r.res_stride + c] + y;
            }
        }
        y_block[i * stride_y + tid] = y;
    }
}

template <bool apply_silu>
static void ssm_conv_f32_cuda(const float * src0, const float * src1, const float * bias, const int64_t src0_nb0, const int64_t src0_nb1,
                              const int64_t src0_nb2, const int64_t src1_nb1, float * dst, const int64_t dst_nb0, const int64_t dst_nb1,
                              const int64_t dst_nb2, const int64_t nc, const int64_t nr, const int64_t n_t,
                              const int64_t n_s, cudaStream_t stream, const ggml_cuda_ssm_conv_resid * resid = nullptr) {
    const int threads = 128;
    GGML_ASSERT(nr % threads == 0);

    auto launch_kernel = [&](auto NC) {
        constexpr int kNC = decltype(NC)::value;
        if (resid && n_t > 32) {
            const int64_t split_n_t = 32;
            dim3          blocks(n_s, (nr + threads - 1) / threads, (n_t + split_n_t - 1) / split_n_t);
            const size_t  smem_size = threads * (kNC - 1 + split_n_t) * sizeof(float);
            ssm_conv_long_token_f32<apply_silu, threads, kNC, split_n_t, true><<<blocks, threads, smem_size, stream>>>(
                src0, src1, bias, src0_nb0, src0_nb1, src0_nb2, src1_nb1, dst, dst_nb0, dst_nb1, dst_nb2, n_t, *resid);
        } else if (resid) {
            const dim3 blocks(n_s, (nr + threads - 1) / threads, 1);
            ssm_conv_f32<apply_silu, threads, kNC, true><<<blocks, threads, 0, stream>>>(src0, src1, bias, src0_nb0, src0_nb1,
                src0_nb2, src1_nb1, dst, dst_nb0, dst_nb1, dst_nb2, n_t, *resid);
        } else if (n_t <= 32) {
            const dim3 blocks(n_s, (nr + threads - 1) / threads, 1);
            const ggml_cuda_kernel_launch_params launch_params = ggml_cuda_kernel_launch_params(blocks, threads, 0, stream);
            ggml_cuda_kernel_launch(ssm_conv_f32<apply_silu, threads, kNC>, launch_params, src0, src1, bias, src0_nb0, src0_nb1,
                                                                        src0_nb2, src1_nb1, dst, dst_nb0, dst_nb1, dst_nb2, n_t, ggml_cuda_ssm_conv_resid{});
        } else {
            const int64_t split_n_t = 32;
            dim3          blocks(n_s, (nr + threads - 1) / threads, (n_t + split_n_t - 1) / split_n_t);
            const size_t  smem_size = threads * (kNC - 1 + split_n_t) * sizeof(float);
            ssm_conv_long_token_f32<apply_silu, threads, kNC, split_n_t><<<blocks, threads, smem_size, stream>>>(
                src0, src1, bias, src0_nb0, src0_nb1, src0_nb2, src1_nb1, dst, dst_nb0, dst_nb1, dst_nb2, n_t);
        }
    };

    switch (nc) {
        case 2:  launch_kernel(std::integral_constant<int, 2 >{}); break;
        case 3:  launch_kernel(std::integral_constant<int, 3 >{}); break;
        case 4:  launch_kernel(std::integral_constant<int, 4 >{}); break;
        case 5:  launch_kernel(std::integral_constant<int, 5 >{}); break;
        case 7:  launch_kernel(std::integral_constant<int, 7 >{}); break;
        case 9:  launch_kernel(std::integral_constant<int, 9 >{}); break;
        case 15: launch_kernel(std::integral_constant<int, 15>{}); break;
        default: GGML_ABORT("Only support kernel sizes 2, 3, 4, 5, 7, 9, 15 right now.");
    }
    CUDA_CHECK(cudaGetLastError());
}

void ggml_cuda_op_ssm_conv(ggml_backend_cuda_context & ctx, ggml_tensor * dst, ggml_tensor * bias_add_node, ggml_tensor * silu_dst) {
    const struct ggml_tensor * src0 = dst->src[0];  // conv_x
    const struct ggml_tensor * src1 = dst->src[1];  // conv1d.weight
    const bool fuse_bias = bias_add_node != nullptr;
    const bool fuse_silu = silu_dst != nullptr;

    // bias always comes with silu.
    GGML_ASSERT(!fuse_bias || fuse_silu);

    // The bias (when fused) is the non-conv operand of the ADD node.
    const struct ggml_tensor * bias = fuse_bias ? (bias_add_node->src[0] == dst ? bias_add_node->src[1] : bias_add_node->src[0]) : nullptr;

    // When fusing, write to silu_dst (the node downstream references).
    const struct ggml_tensor * out = fuse_silu ? silu_dst : dst;

    const int64_t nc  = src1->ne[0];                // d_conv
    const int64_t nr  = src0->ne[1];                // d_inner
    const int64_t n_t = out->ne[1];                 // tokens per sequence
    const int64_t n_s = out->ne[2];                 // number of sequences in the batch

    GGML_ASSERT(out->ne[0] == nr);
    GGML_ASSERT(src0->nb[0] == sizeof(float));
    GGML_ASSERT(src1->nb[0] == sizeof(float));
    GGML_ASSERT(src0->nb[1] == src0->ne[0] * sizeof(float));

    const float * src0_d = (const float *) src0->data;
    const float * src1_d = (const float *) src1->data;
    const float * bias_d = fuse_bias ? (const float *) bias->data : nullptr;
    float *       dst_d  = (float *) out->data;
    cudaStream_t  stream = ctx.stream();

    GGML_ASSERT(src0->type == GGML_TYPE_F32);
    GGML_ASSERT(out->type == GGML_TYPE_F32);
    if (fuse_bias) {
        GGML_ASSERT(bias->type == GGML_TYPE_F32);
        GGML_ASSERT(ggml_is_contiguous(bias));
        GGML_ASSERT(ggml_nelements(bias) == nr);
    }

    if (fuse_silu) {
        ssm_conv_f32_cuda<true>(src0_d, src1_d, bias_d, src0->nb[0], src0->nb[1], src0->nb[2], src1->nb[1], dst_d, out->nb[0], out->nb[1],
                          out->nb[2], nc, nr, n_t, n_s, stream);
    } else {
        ssm_conv_f32_cuda<false>(src0_d, src1_d, bias_d, src0->nb[0], src0->nb[1], src0->nb[2], src1->nb[1], dst_d, out->nb[0], out->nb[1],
                          out->nb[2], nc, nr, n_t, n_s, stream);
    }
}

// ---------------------------------------------------------------------------------------------
// Recurrent conv step, decode / verify: GET_ROWS(conv cache) -> RESHAPE -> CONCAT(state, x^T) and the
// CPYs that write the new state tail(s) back into the cache, in one launch. The GET_ROWS is elided (the
// kernel reads the cache rows through the row indices) when nothing between it and the CONCAT can
// disturb the rows or the indices; the CONCAT output is still produced for the SSM_CONV that follows.
// One thread per channel handles every sequence and reads all of them before writing any, so a write
// to sequence a's row can never land under another sequence's read (the multi-sequence hazard the GDN
// state fusion had to exclude).
// ---------------------------------------------------------------------------------------------

#define CONV_STEP_MAX_SEQS 8
#define CONV_STEP_MAX_T    16
#define CONV_STEP_MAX_CPY  4

struct conv_step_cpy {
    char *   dst;      // destination row of sequence 0
    int64_t  dst_nb1;  // bytes between sequences in the destination
    int      col0;     // first concat column of the tail
};

struct conv_step_args {
    const char *    cache;     // elided gather: cache base; else nullptr
    int64_t         cache_nb1; // bytes per cache row
    const int32_t * ids;       // elided gather: row index per sequence
    int64_t         ids_nb0;
    const char *    s0;        // not elided: the gathered state, [state_cols, C, n_seqs]
    int64_t         s0_nb1, s0_nb2;
    const char *    x;         // [T, C, n_seqs] (a transposed view)
    int64_t         x_nb0, x_nb1, x_nb2;
    float *         out;       // concat, contiguous [state_cols + T, C, n_seqs]
    int             C, T, n_seqs, n_cpy;
    conv_step_cpy   cpy[CONV_STEP_MAX_CPY];
    char *          sl;        // rollback slots (ggml_cuda_match_conv_slots): [SC, K, C, n_seqs] view; else nullptr
    int64_t         sl_nb1, sl_nb2, sl_nb3;
    int             sl_win0, sl_kw;
    const float *   conv_w;    // fused SSM_CONV -> SILU: weights [SC + 1, C] (row stride conv_w_nb1); else nullptr
    int64_t         conv_w_nb1;
    float *         y;         // silu(conv) output, contiguous [C, T, n_seqs]
};

template <int SC>
static __global__ void __launch_bounds__(256) conv_step_concat_f32(const conv_step_args a) {
    const int c = blockIdx.x * blockDim.x + threadIdx.x;
    if (c >= a.C) {
        return;
    }
    float st[CONV_STEP_MAX_SEQS][SC];
#pragma unroll
    for (int b = 0; b < CONV_STEP_MAX_SEQS; b++) {
        if (b < a.n_seqs) {
            const float * src = a.cache != nullptr
                ? (const float *) (a.cache + (int64_t) *(const int32_t *) ((const char *) a.ids + b * a.ids_nb0) * a.cache_nb1) + (int64_t) c * SC
                : (const float *) (a.s0 + b * a.s0_nb2 + (int64_t) c * a.s0_nb1);
#pragma unroll
            for (int k = 0; k < SC; k++) {
                st[b][k] = src[k];
            }
        }
    }
    const int W = SC + a.T;
#pragma unroll
    for (int b = 0; b < CONV_STEP_MAX_SEQS; b++) {
        if (b >= a.n_seqs) {
            break;
        }
        // no per-thread arrays with runtime indices (they would live in scratch): write the concat row
        // straight to global memory and copy the tails back out of it (same thread, program order)
        float * o = a.out + ((int64_t) b * a.C + c) * W;
#pragma unroll
        for (int k = 0; k < SC; k++) {
            o[k] = st[b][k];
        }
        for (int t = 0; t < a.T; t++) {
            o[SC + t] = *(const float *) (a.x + b * a.x_nb2 + (int64_t) c * a.x_nb1 + t * a.x_nb0);
        }
        for (int j = 0; j < a.n_cpy; j++) {
            float * d = (float *) (a.cpy[j].dst + b * a.cpy[j].dst_nb1) + (int64_t) c * SC;
            const float * from = o + a.cpy[j].col0;
#pragma unroll
            for (int k = 0; k < SC; k++) {
                d[k] = from[k];
            }
        }
        if (a.sl != nullptr) {
            // window w (columns sl_win0 + w ..) to slot sl_kw - 1 - w
            for (int w = 0; w < a.sl_kw; w++) {
                float * d = (float *) (a.sl + (int64_t) (a.sl_kw - 1 - w) * a.sl_nb1 + b * a.sl_nb3 + (int64_t) c * a.sl_nb2);
                const float * from = o + a.sl_win0 + w;
#pragma unroll
                for (int k = 0; k < SC; k++) {
                    d[k] = from[k];
                }
            }
        }
        if (a.conv_w != nullptr) {
            // ssm_conv_f32<true> arithmetic: sum over the window in tap order, + 0 bias, silu
            const float * w = (const float *) ((const char *) a.conv_w + (int64_t) c * a.conv_w_nb1);
            float wr[SC + 1];
#pragma unroll
            for (int k = 0; k <= SC; k++) {
                wr[k] = w[k];
            }
            for (int t = 0; t < a.T; t++) {
                float sumf = 0.0f;
#pragma unroll
                for (int k = 0; k <= SC; k++) {
                    sumf += o[t + k] * wr[k];
                }
                sumf += 0.0f; // the zero bias of ssm_conv_f32 (keeps the sign of a zero sum the same)
                a.y[((int64_t) b * a.T + t) * a.C + c] = ggml_cuda_op_silu_single(sumf);
            }
        }
    }
}

static const ggml_tensor * conv_step_root(const ggml_tensor * t) {
    while (t->view_src != nullptr) {
        t = t->view_src;
    }
    return t;
}

// the CONCAT the gather feeds, when the pair qualifies for the fused step (nullptr otherwise)
static const ggml_tensor * conv_step_concat_of(const ggml_cgraph * cgraph, const ggml_tensor * gr, int * gr_idx, int * cat_idx) {
    if (gr->op != GGML_OP_GET_ROWS || (gr->flags & GGML_TENSOR_FLAG_OUTPUT) || gr->type != GGML_TYPE_F32 ||
            gr->src[0]->type != GGML_TYPE_F32 || gr->src[1]->type != GGML_TYPE_I32 || !ggml_is_contiguous(gr) ||
            gr->src[0]->nb[0] != sizeof(float) || gr->src[0]->ne[0] != gr->ne[0] || gr->ne[2] != 1 || gr->ne[3] != 1 ||
            gr->src[1]->ne[0] != gr->ne[1] || gr->ne[1] < 1 || gr->ne[1] > CONV_STEP_MAX_SEQS) {
        return nullptr;
    }
    const ggml_tensor * cat = nullptr;
    int gi = -1, ci = -1;
    for (int i = 0; i < cgraph->n_nodes; i++) {
        const ggml_tensor * n = cgraph->nodes[i];
        if (n == gr) {
            gi = i;
            continue;
        }
        if (ggml_is_empty(n) || n->op == GGML_OP_VIEW || n->op == GGML_OP_RESHAPE || n->op == GGML_OP_PERMUTE ||
                n->op == GGML_OP_TRANSPOSE || n->op == GGML_OP_NONE) {
            continue; // pure views are transparent; anything else that reads the gather is a consumer
        }
        for (int j = 0; j < GGML_MAX_SRC; j++) {
            if (n->src[j] && conv_step_root(n->src[j]) == gr) {
                if (cat != nullptr || n->op != GGML_OP_CONCAT || j != 0 || ggml_get_op_params_i32(n, 0) != 0) {
                    return nullptr;
                }
                cat = n;
                ci = i;
            }
        }
    }
    if (cat == nullptr || gi < 0 || ci < gi || ggml_nelements(cat->src[0]) != ggml_nelements(gr) ||
            !ggml_is_contiguous(cat->src[0])) {
        return nullptr;
    }
    // nothing between the gather and the concat may write the cache rows or reuse the row indices' memory
    const ggml_tensor * cache = conv_step_root(gr->src[0]);
    const char * i0 = (const char *) gr->src[1]->data;
    const char * i1 = i0 + ggml_nbytes(gr->src[1]);
    for (int i = gi + 1; i < ci; i++) {
        const ggml_tensor * n = cgraph->nodes[i];
        if (ggml_is_empty(n) || ggml_cuda_is_view_or_noop_public(n)) {
            continue;
        }
        if (conv_step_root(n) == cache) {
            return nullptr;
        }
        if (n->view_src == nullptr && n->data != nullptr) {
            const char * a0 = (const char *) n->data;
            const char * a1 = a0 + ggml_nbytes(n);
            if (a0 < i1 && i0 < a1) {
                return nullptr;
            }
        }
    }
    if (gr_idx) { *gr_idx = gi; }
    if (cat_idx) { *cat_idx = ci; }
    return cat;
}

// structural part (graph_optimize grouping; independent of token/seq count so pp->tg keeps
// identical node order and avoids spurious graph reallocations under GGML_SCHED_DEBUG_REALLOC)
static bool conv_step_concat_structural_ok(const ggml_tensor * cat) {
    if (cat->op != GGML_OP_CONCAT || ggml_get_op_params_i32(cat, 0) != 0 || cat->type != GGML_TYPE_F32 ||
            !ggml_is_contiguous(cat) || cat->src[0]->type != GGML_TYPE_F32 || cat->src[1]->type != GGML_TYPE_F32) {
        return false;
    }
    const ggml_tensor * s0 = cat->src[0];
    const ggml_tensor * x  = cat->src[1];
    const int64_t C = s0->ne[1], ns = s0->ne[2];
    return s0->ne[0] == 3 && x->ne[0] >= 1 && ns >= 1 &&
        s0->ne[3] == 1 && x->ne[1] == C && x->ne[2] == ns && x->ne[3] == 1 && s0->nb[0] == sizeof(float) &&
        x->nb[0] % sizeof(float) == 0 && ggml_is_contiguous(s0);
}

static bool conv_step_concat_ok(const ggml_tensor * cat) {
    return conv_step_concat_structural_ok(cat) &&
        cat->src[1]->ne[0] <= CONV_STEP_MAX_T && cat->src[0]->ne[2] <= CONV_STEP_MAX_SEQS;
}

bool ggml_cuda_conv_state_gather_elidable(const ggml_cgraph * cgraph, const ggml_tensor * gr) {
    static const bool disabled = getenv("GGML_CUDA_NO_CONV_STEP_FUSION") != nullptr;
    if (disabled || cgraph == nullptr) {
        return false;
    }
    // the gather is skipped only for a step that will run fused: unfused, the CONCAT reads the gather's output
    const ggml_tensor * cat = conv_step_concat_of(cgraph, gr, nullptr, nullptr);
    return cat != nullptr && conv_step_concat_ok(cat) && !ggml_cuda_fusion_off_at(cat);
}

int ggml_cuda_try_conv_step_fusion(ggml_backend_cuda_context & ctx, const ggml_cgraph * cgraph, int i) {
    static const bool disabled = getenv("GGML_CUDA_NO_CONV_STEP_FUSION") != nullptr;
    ggml_tensor * cat = cgraph->nodes[i];
    if (disabled || !conv_step_concat_ok(cat)) {
        return -1;
    }
    const ggml_tensor * s0 = cat->src[0];
    const ggml_tensor * x  = cat->src[1];
    const int SC = (int) s0->ne[0];
    const int T  = (int) x->ne[0];
    const int C  = (int) s0->ne[1];
    const int ns = (int) s0->ne[2];
    conv_step_args a = {};
    const ggml_tensor * gr = conv_step_root(s0);
    if (gr->op == GGML_OP_GET_ROWS && ggml_cuda_conv_state_gather_elidable(cgraph, gr) &&
            conv_step_concat_of(cgraph, gr, nullptr, nullptr) == cat) {
        a.cache     = (const char *) gr->src[0]->data;
        a.cache_nb1 = gr->src[0]->nb[1];
        a.ids       = (const int32_t *) gr->src[1]->data;
        a.ids_nb0   = gr->src[1]->nb[0];
    } else {
        a.s0 = (const char *) s0->data; a.s0_nb1 = s0->nb[1]; a.s0_nb2 = s0->nb[2];
    }
    a.x = (const char *) x->data; a.x_nb0 = x->nb[0]; a.x_nb1 = x->nb[1]; a.x_nb2 = x->nb[2];
    a.out = (float *) cat->data;
    a.C = C; a.T = T; a.n_seqs = ns;

    // the CPYs right after the concat that write state tails of it into the cache
    int last = i;
    const ggml_tensor * cache = gr->op == GGML_OP_GET_ROWS ? conv_step_root(gr->src[0]) : nullptr;
    for (int k = i + 1; k < cgraph->n_nodes && a.n_cpy < CONV_STEP_MAX_CPY; k++) {
        const ggml_tensor * n = cgraph->nodes[k];
        if (ggml_cuda_is_view_or_noop_public(n) || ggml_is_empty(n)) {
            continue;
        }
        if (n->op != GGML_OP_CPY || cache == nullptr) {
            break;
        }
        const ggml_tensor * src = n->src[0];
        const ggml_tensor * dst = n->src[1];
        if (src->view_src != cat || conv_step_root(dst) != cache || src->type != GGML_TYPE_F32 || dst->type != GGML_TYPE_F32 ||
                src->ne[0] != SC || src->ne[1] != C || src->ne[2] != ns || src->nb[1] != cat->nb[1] || src->nb[2] != cat->nb[2] ||
                src->view_offs % sizeof(float) != 0 || (int) (src->view_offs / sizeof(float)) + SC > SC + T ||
                dst->ne[0] != (int64_t) SC * C || dst->ne[1] != ns || dst->nb[0] != sizeof(float) ||
                (n->flags & GGML_TENSOR_FLAG_COMPUTE) == 0) {
            break;
        }
        a.cpy[a.n_cpy].dst     = (char *) dst->data;
        a.cpy[a.n_cpy].dst_nb1 = dst->nb[1];
        a.cpy[a.n_cpy].col0    = (int) (src->view_offs / sizeof(float));
        a.n_cpy++;
        last = k;
    }
    // the rollback slots of the concat (n_rs_seq > 0) after the tail CPYs; thread c writes channel c of every slot
    // after reading channel c of the cache, as for the CPYs
    static const bool no_slots = getenv("GGML_CUDA_NO_CONV_SLOTS_FUSION") != nullptr;
    const ggml_tensor * sl_dst = nullptr;
    auto tensor_span = [](const ggml_tensor * t) -> size_t {
        size_t span = ggml_type_size(t->type);
        for (int d = 0; d < GGML_MAX_DIMS; ++d) {
            if (t->ne[d] > 1) {
                span += (size_t) (t->ne[d] - 1) * t->nb[d];
            }
        }
        return std::max(span, ggml_nbytes(t));
    };
    if (!no_slots) {
        ggml_cuda_conv_slots sl;
        const int l2 = ggml_cuda_match_conv_slots(cgraph, last + 1, cat, sl);
        const ggml_tensor * d = sl.dst;
        auto ovl = [&](const ggml_tensor * p, const ggml_tensor * q) {
            const char * p0 = (const char *) p->data; const char * p1 = p0 + tensor_span(p);
            const char * q0 = (const char *) q->data; const char * q1 = q0 + tensor_span(q);
            return p0 < q1 && q0 < p1;
        };
        if (l2 > 0 && sl.n_cols == SC && d->nb[2] == (size_t) SC * sizeof(float) && d->ne[2] == C && d->ne[3] == ns &&
                !ovl(d, cat) && !ovl(d, x) && (a.cache != nullptr ? !ovl(d, gr->src[1]) : !ovl(d, s0))) {
            a.sl      = (char *) d->data;
            a.sl_nb1  = d->nb[1];
            a.sl_nb2  = d->nb[2];
            a.sl_nb3  = d->nb[3];
            a.sl_win0 = (int) sl.win0;
            a.sl_kw   = sl.kw;
            sl_dst    = d;
            last      = l2;
        }
    }
    // the SSM_CONV -> SILU that reads the concat, when only views sit between it and the last CPY
    static const bool no_conv = getenv("GGML_CUDA_NO_CONV_STEP_CONV") != nullptr;
    int k = last + 1;
    while (k < cgraph->n_nodes && (ggml_cuda_is_view_or_noop_public(cgraph->nodes[k]) || ggml_is_empty(cgraph->nodes[k]))) {
        k++;
    }
    if (!no_conv && k + 1 < cgraph->n_nodes) {
        const ggml_tensor * conv = cgraph->nodes[k];
        const ggml_tensor * silu = cgraph->nodes[k + 1];
        const ggml_tensor * w    = conv->src[1];
        if (conv->op == GGML_OP_SSM_CONV && conv->src[0] == cat && w->type == GGML_TYPE_F32 && w->ne[0] == SC + 1 &&
                w->ne[1] == C && w->nb[0] == sizeof(float) && conv->type == GGML_TYPE_F32 && ggml_is_contiguous(conv) &&
                conv->ne[0] == C && conv->ne[1] == T && conv->ne[2] == ns &&
                silu->op == GGML_OP_UNARY && ggml_get_unary_op(silu) == GGML_UNARY_OP_SILU && silu->src[0] == conv &&
                ggml_is_contiguous(silu) && silu->type == GGML_TYPE_F32 && ggml_node_has_n_uses(cgraph, k, 1) &&
                (conv->flags & GGML_TENSOR_FLAG_COMPUTE) && (silu->flags & GGML_TENSOR_FLAG_COMPUTE)) {
            // other threads still read x, the state and the concat while one writes y: no overlap allowed
            auto ovl = [&](const ggml_tensor * t) {
                const char * a0 = (const char *) silu->data; const char * a1 = a0 + ggml_nbytes(silu);
                const char * b0 = (const char *) t->data;    const char * b1 = b0 + tensor_span(t);
                return a0 < b1 && b0 < a1;
            };
            // y on top of x is fine when the layouts match: each thread then overwrites only elements it has read
            const bool x_alias = silu->data == x->data && x->nb[0] == (size_t) C * sizeof(float) && x->nb[1] == sizeof(float) &&
                x->nb[2] == (size_t) T * C * sizeof(float);
            bool clash = (ovl(x) && !x_alias) || ovl(cat) || ovl(w) || (a.cache == nullptr && ovl(s0));
            if (sl_dst != nullptr) {
                clash = clash || ovl(sl_dst);
            }
            if (a.cache != nullptr) {
                clash = clash || ovl(gr->src[0]) || ovl(gr->src[1]);
            }
            for (int c = 0; c < a.n_cpy && !clash; ++c) {
                const char * d0 = a.cpy[c].dst;
                const size_t d_span = (ns > 1 ? (size_t) (ns - 1) * a.cpy[c].dst_nb1 : 0) + (size_t) SC * C * sizeof(float);
                const char * a0 = (const char *) silu->data;
                clash = clash || (a0 < d0 + d_span && d0 < a0 + ggml_nbytes(silu));
            }
            if (!clash) {
                a.conv_w     = (const float *) w->data;
                a.conv_w_nb1 = w->nb[1];
                a.y          = (float *) silu->data;
                last         = k + 1;
            }
        }
    }
    const int nt = 256;
    conv_step_concat_f32<3><<<(C + nt - 1) / nt, nt, 0, ctx.stream()>>>(a);
    CUDA_CHECK(cudaGetLastError());
    return last - i;
}

// graph_optimize part of the fused conv step: the SSM_CONV -> SILU that reads the step's CONCAT comes a few nodes
// later (the recurrent-state gather and reset sit between). Move it right behind the CONCAT's state-tail CPYs so
// ggml_cuda_try_conv_step_fusion sees it (which checks the SILU output against what the step reads). Runs before
// allocation; the moved nodes need only the CONCAT and the conv weights, both ready at the new position.
void ggml_cuda_conv_step_graph_optimize(ggml_cgraph * cgraph) {
    static const bool disabled = getenv("GGML_CUDA_NO_CONV_STEP_FUSION") != nullptr || getenv("GGML_CUDA_NO_CONV_STEP_CONV") != nullptr;
    if (disabled) {
        return;
    }
    for (int i = 0; i < cgraph->n_nodes; i++) {
        ggml_tensor * cat = cgraph->nodes[i];
        if (!conv_step_concat_structural_ok(cat)) {
            continue;
        }
        int last = i;
        for (int k = i + 1; k < cgraph->n_nodes; k++) {
            const ggml_tensor * n = cgraph->nodes[k];
            if (ggml_cuda_is_view_or_noop_public(n) || ggml_is_empty(n)) {
                continue;
            }
            if (n->op != GGML_OP_CPY || n->src[0]->view_src != cat) {
                break;
            }
            last = k;
        }
        // the conv and its SILU within a short window, nothing between them
        int ic = -1;
        for (int k = last + 1; k < cgraph->n_nodes && k <= last + 32; k++) {
            if (cgraph->nodes[k]->op == GGML_OP_SSM_CONV && cgraph->nodes[k]->src[0] == cat) {
                ic = k;
                break;
            }
        }
        if (ic < 0 || ic + 1 >= cgraph->n_nodes) {
            continue;
        }
        ggml_tensor * conv = cgraph->nodes[ic];
        ggml_tensor * silu = cgraph->nodes[ic + 1];
        if (silu->op != GGML_OP_UNARY || ggml_get_unary_op(silu) != GGML_UNARY_OP_SILU || silu->src[0] != conv) {
            continue;
        }
        // ensure nothing between last+1 and ic-1 produces or mutates conv->src[1] or cat
        const ggml_tensor * w_root   = conv_step_root(conv->src[1]);
        const ggml_tensor * cat_root = conv_step_root(cat);
        bool dep = false;
        for (int k = last + 1; k < ic; k++) {
            const ggml_tensor * n = cgraph->nodes[k];
            if (n == conv->src[1] || conv_step_root(n) == w_root ||
                    (!ggml_cuda_is_view_or_noop_public(n) && conv_step_root(n) == cat_root)) {
                dep = true;
                break;
            }
        }
        if (dep) {
            continue;
        }
        for (int k = ic + 1; k > last + 2; k--) {
            cgraph->nodes[k] = cgraph->nodes[k - 2];
        }
        cgraph->nodes[last + 1] = conv;
        cgraph->nodes[last + 2] = silu;
        i = last + 2;
    }
}

void ggml_cuda_op_ssm_conv_resid(ggml_backend_cuda_context & ctx, ggml_tensor * conv, const ggml_tensor * res, ggml_tensor * scale,
        const float * taps, int n_heads, const ggml_tensor * res2, ggml_tensor * dst) {
    const ggml_tensor * src0 = conv->src[0];
    const ggml_tensor * src1 = conv->src[1];

    const int64_t nc  = src1->ne[0];
    const int64_t nr  = src0->ne[1];
    const int64_t n_t = conv->ne[1];
    const int64_t n_s = conv->ne[2];

    GGML_ASSERT(src0->type == GGML_TYPE_F32 && src1->type == GGML_TYPE_F32);
    GGML_ASSERT(src0->nb[0] == sizeof(float) && src1->nb[0] == sizeof(float) && src0->nb[1] == src0->ne[0] * sizeof(float));
    GGML_ASSERT(ggml_is_contiguous(res) && ggml_is_contiguous(scale) && ggml_nelements(res) == nr*n_t*n_s);

    ggml_cuda_ssm_conv_resid r;
    r.res        = (const float *) res->data;
    r.res_stride = nr;
    r.scale      = ggml_get_op_params_f32(scale, 0);
    r.bias       = ggml_get_op_params_f32(scale, 1);
    r.taps       = taps;
    r.n_heads    = n_heads;
    r.head_dim   = taps ? (int) (nr / n_heads) : 0;
    r.res2       = res2 ? (const float *) res2->data : nullptr;
    if (!dst) {
        dst = scale;
    }
    GGML_ASSERT(ggml_is_contiguous(dst) && ggml_nelements(dst) == nr*n_t*n_s);

    // the output is the SCALE node, contiguous [nr, n_t, n_s]
    ssm_conv_f32_cuda<false>((const float *) src0->data, (const float *) src1->data, nullptr, src0->nb[0], src0->nb[1], src0->nb[2],
        src1->nb[1], (float *) dst->data, sizeof(float), nr*sizeof(float), nr*n_t*sizeof(float), nc, nr, n_t, n_s, ctx.stream(), &r);
}

// ssm_conv_f32<false, 128, 4, true> with the window read from a and b and the state store of conv_store_f32: the same
// expressions in the same order for the output, the same values for the state
static __global__ void __launch_bounds__(128) ssm_conv_fold_f32(const ggml_cuda_ssm_conv_fold_args p) {
    constexpr int d_conv = 4;
    const int c = blockIdx.y*blockDim.x + threadIdx.x;
    const int s = blockIdx.x;

    const float3 h  = *(const float3 *) (p.a + c*p.a_s1 + s*p.a_s2);
    const float4 w4 = *(const float4 *) (p.w + c*p.w_s1);
    const float  w[d_conv] = { w4.x, w4.y, w4.z, w4.w };
    const float * bc = p.b + c*p.b_s1 + s*p.b_s2;
    float * stc = p.st + c*(d_conv - 1) + s*p.st_s;

    // the input columns: 0..2 the history, 3.. the tokens; the last 3 go to the state
    float x[d_conv] = { h.x, h.y, h.z, bc[0] };
    const int n_t = p.n_t;
#pragma unroll
    for (int j = 0; j < d_conv; j++) {
        if (j >= n_t) {
            stc[j - n_t] = x[j];
        }
    }

    for (int i = 0; i < n_t; i++) {
        if (i > 0) {
            const int col = i + d_conv - 1;
            x[(i - 1) % d_conv] = bc[i*p.b_s0];
            if (col >= n_t) {
                stc[col - n_t] = x[(i - 1) % d_conv];
            }
        }
        float sumf = 0.0f;
#pragma unroll
        for (int j = 0; j < d_conv; j++) {
            sumf += x[(i + j) % d_conv] * w[j];
        }
        sumf += 0.0f; // the absent bias
        const int64_t k = ((int64_t) s*n_t + i)*p.nch + c;
        const float sr = p.res[k] + sumf;
        float y = p.scale * sr + p.bias;
        if (p.res2) {
            y = p.res2[k] + y;
        }
        p.dst[k] = y;
    }
}

void ggml_cuda_op_ssm_conv_fold(ggml_backend_cuda_context & ctx, const ggml_cuda_ssm_conv_fold_args & p) {
    GGML_ASSERT(p.nch % 128 == 0 && p.n_t >= 1 && p.n_t <= 32);
    const dim3 blocks(p.n_s, p.nch/128, 1);
    ssm_conv_fold_f32<<<blocks, 128, 0, ctx.stream()>>>(p);
    CUDA_CHECK(cudaGetLastError());
}
