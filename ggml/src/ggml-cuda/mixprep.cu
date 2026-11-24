#include "mixprep.cuh"

// inkling2 depth mix inputs: CONCAT chain of [n_embd, 1, T] states -> RMS_NORM -> CONT(TRANSPOSE)
// one block per (token, state): normalizes the state with the reduction of rms_norm_f32 (vector or
// scalar path, as upstream would launch it) and writes it to both layouts
template <bool vec>
static __global__ void mix_prep_f32(const ggml_cuda_mix_prep_srcs srcs, float * __restrict__ dst, float * __restrict__ dst_t,
        const int ncols, const int nstates, const float eps) {
    const int t   = blockIdx.x;
    const int j   = blockIdx.y;
    const int tid = threadIdx.x;

    const float * x = srcs.ptr[j] + (int64_t) t*srcs.stride[j];

    extern __shared__ float s_sum[];

    float tmp = 0.0f;
    if constexpr (vec) {
        // rms_norm_f32 with do_vec and vpt 1: thread i holds columns 4i..4i+3, the other lanes add zeros
        if (tid < ncols/4) {
            const float4 xs = ((const float4 *) x)[tid];
            tmp += xs.x*xs.x + xs.y*xs.y + xs.z*xs.z + xs.w*xs.w;
        }
        tmp = block_reduce<block_reduce_method::SUM, 1024>(tmp, s_sum);
    } else {
        for (int col = tid; col < ncols; col += blockDim.x) {
            const float xi = x[col];
            tmp += xi * xi;
        }
        tmp = block_reduce<block_reduce_method::SUM>(tmp, s_sum);
    }
    const float scale = rsqrtf(tmp / ncols + eps);

    float * d  = dst   + ((int64_t) t*nstates + j)*ncols;
    float * dt = dst_t + (int64_t) t*ncols*nstates + j;
    for (int col = tid; col < ncols; col += blockDim.x) {
        const float v = scale * x[col];
        d[col]             = v;
        dt[col*nstates]    = v;
    }
}

void ggml_cuda_op_mix_prep(ggml_backend_cuda_context & ctx, const ggml_cuda_mix_prep_args & a) {
    const int64_t ncols   = a.norm->ne[0];
    const int64_t nstates = a.norm->ne[1];
    const int64_t ntok    = a.norm->ne[2];

    const dim3 grid(ntok, nstates, 1);
    cudaStream_t stream = ctx.stream();
    if (a.vec) {
        mix_prep_f32<true><<<grid, 1024, 32*sizeof(float), stream>>>(a.srcs, (float *) a.norm->data, (float *) a.trans->data,
            ncols, nstates, a.eps);
    } else {
        const int block = ncols < 1024 ? 256 : 1024;
        mix_prep_f32<false><<<grid, block, 32*sizeof(float), stream>>>(a.srcs, (float *) a.norm->data, (float *) a.trans->data,
            ncols, nstates, a.eps);
    }
    CUDA_CHECK(cudaGetLastError());
}
