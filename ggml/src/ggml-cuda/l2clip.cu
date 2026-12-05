#include "l2clip.cuh"

// fused row L2-norm clip: MUL(scale) -> SQR -> SUM_ROWS -> SQRT -> SCALE -> FILL/DIV -> CLAMP -> MUL [-> MUL(tau)]
// bit-identical to the separate ops: no contraction (each op rounds on its own) and the row sum follows reduce_row_f32
// nvcc ignores the clang pragma, so CUDA keeps the square out of the sum with the _rn intrinsics (on HIP they
// are header functions that may still be contracted once inlined, so HIP uses plain operators under the pragma)
#ifdef GGML_USE_HIP
#define L2_MUL(a, b) ((a) * (b))
#define L2_ADD(a, b) ((a) + (b))
#else
#define L2_MUL(a, b) __fmul_rn(a, b)
#define L2_ADD(a, b) __fadd_rn(a, b)
#endif

template <bool has_scale, bool has_tau>
static __global__ void __launch_bounds__(512) l2_clip_f32(
        const float * __restrict__ x, const float * __restrict__ s, const float * __restrict__ tau, float * __restrict__ dst,
        const int ncols, const uint3 s_nrows, const int s_stride, const uint3 tau_div,
        const float n_scale, const float n_bias, const float threshold, const float cmin, const float cmax) {
#pragma clang fp contract(off)
    const int64_t row = blockIdx.x;
    const int     col = threadIdx.x;

    const float * xr = x   + row*ncols;
    float       * dr = dst + row*ncols;
    [[maybe_unused]] const float * sr = nullptr;
    if constexpr (has_scale) {
        sr = s + (int64_t) fastmodulo((uint32_t) row, s_nrows)*s_stride;
    }

    auto load_y = [&](const int i) -> float {
        if constexpr (has_scale) {
            return xr[i] * sr[i];
        } else {
            return xr[i];
        }
    };

    // same loop as reduce_row_f32, on y*y
    float     sum        = 0.0f;
    const int num_unroll = 8;
    float     temp[num_unroll];
    float     sum_temp[num_unroll] = { 0.0f };

    for (int i = col; i < ncols;) {
        for (int j = 0; j < num_unroll; ++j) {
            if (i < ncols) {
                const float y = load_y(i);
                temp[j] = L2_MUL(y, y);
            } else {
                temp[j] = 0;
            }
            i += blockDim.x;
        }
        for (int j = 0; j < num_unroll; ++j) {
            sum_temp[j] = L2_ADD(sum_temp[j], temp[j]);
        }
    }
    for (int j = 0; j < num_unroll; ++j) {
        sum += sum_temp[j];
    }

    __shared__ float shared_vals[32];
    sum = block_reduce<block_reduce_method::SUM>(sum, shared_vals);

    float n = sqrtf(sum);
    n = n_scale * n + n_bias;
    float f = threshold / n;
    f = fminf(fmaxf(f, cmin), cmax);

    [[maybe_unused]] float t = 1.0f;
    if constexpr (has_tau) {
        t = tau[fastdiv((uint32_t) row, tau_div)];
    }

    for (int i = col; i < ncols; i += blockDim.x) {
        float out = load_y(i) * f;
        if constexpr (has_tau) {
            out = out * t;
        }
        dr[i] = out;
    }
}

void ggml_cuda_op_l2_clip(ggml_backend_cuda_context & ctx, const ggml_cuda_l2_clip_args & a) {
    const int64_t ncols = a.x->ne[0];
    const int64_t nrows = ggml_nrows(a.x);

    GGML_ASSERT(ggml_is_contiguous(a.x) && ggml_is_contiguous(a.dst));
    GGML_ASSERT(ncols <= INT32_MAX && nrows <= INT32_MAX);

    // same block size as sum_rows_f32_cuda
    const int nsm = ggml_cuda_info().devices[ctx.device].nsm;
    const int block = (nrows / nsm) < 2 ? 512 : (ncols < 1024 ? 32 : 128);

    const uint3 s_nrows  = init_fastdiv_values(a.scale ? (uint32_t) ggml_nrows(a.scale) : 1u);
    const int   s_stride = a.scale ? (int) (a.scale->nb[1] / sizeof(float)) : 0;
    const uint3 tau_div  = init_fastdiv_values(a.tau ? (uint32_t) (nrows / ggml_nelements(a.tau)) : 1u);

    const float * x   = (const float *) a.x->data;
    const float * s   = a.scale ? (const float *) a.scale->data : nullptr;
    const float * tau = a.tau   ? (const float *) a.tau->data   : nullptr;
    float       * dst = (float *) a.dst->data;

    cudaStream_t stream = ctx.stream();
    const dim3 grid(nrows, 1, 1);

#define L2CLIP_LAUNCH(HS, HT) \
    l2_clip_f32<HS, HT><<<grid, block, 0, stream>>>(x, s, tau, dst, (int) ncols, s_nrows, s_stride, tau_div, \
        a.n_scale, a.n_bias, a.threshold, a.cmin, a.cmax)

    if (s && tau)       { L2CLIP_LAUNCH(true,  true);  }
    else if (s)         { L2CLIP_LAUNCH(true,  false); }
    else if (tau)       { L2CLIP_LAUNCH(false, true);  }
    else                { L2CLIP_LAUNCH(false, false); }
#undef L2CLIP_LAUNCH
    CUDA_CHECK(cudaGetLastError());
}
