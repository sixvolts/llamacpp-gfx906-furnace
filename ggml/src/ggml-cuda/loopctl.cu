#include "loopctl.cuh"

// (cur - tanh(f)*cur) + tanh(g)*msg, rounded op by op like the separate kernels.
// nvcc ignores the clang pragma, so CUDA uses the _rn intrinsics. On HIP those are header functions whose
// operators may still be contracted once inlined, so HIP uses plain operators under the pragma.
#ifdef GGML_USE_HIP
#define LC_MUL(a, b) ((a) * (b))
#define LC_ADD(a, b) ((a) + (b))
#define LC_SUB(a, b) ((a) - (b))
#else
#define LC_MUL(a, b) __fmul_rn(a, b)
#define LC_ADD(a, b) __fadd_rn(a, b)
#define LC_SUB(a, b) __fsub_rn(a, b)
#endif

static __device__ __forceinline__ void loop_ctl_mix_one(const float f, const float g, const float * cur, const float * msg,
        float * dst, const int64_t i) {
#pragma clang fp contract(off)
    const float c  = cur[i];
    const float d  = LC_SUB(c, LC_MUL(tanhf(f), c));
    const float gm = LC_MUL(tanhf(g), msg[i]);
    dst[i] = LC_ADD(d, gm);
}

static __global__ void loop_ctl_mix_f32(
        const float * __restrict__ f, const float * __restrict__ g, const float * __restrict__ cur,
        const float * __restrict__ msg, float * __restrict__ dst, const int64_t k) {
    const int64_t i = (int64_t) blockDim.x*blockIdx.x + threadIdx.x;
    if (i >= k) {
        return;
    }
    loop_ctl_mix_one(f[i], g[i], cur, msg, dst, i);
}

void ggml_cuda_op_loop_ctl_mix(ggml_backend_cuda_context & ctx, const ggml_cuda_loop_ctl_args & a) {
    const int64_t k = ggml_nelements(a.dst);
    const int block = 256;
    loop_ctl_mix_f32<<<(k + block - 1)/block, block, 0, ctx.stream()>>>(
        (const float *) a.forget->data, (const float *) a.gain->data, (const float *) a.cur->data,
        (const float *) a.msg->data, (float *) a.dst->data, k);
    CUDA_CHECK(cudaGetLastError());
}

// one 32-lane (logical) warp per output row: the dot products are those of mul_mat_vec_f<float, float, T, 32>
template <int T>
static __global__ void loop_ctl_mm_f32(const ggml_cuda_loop_ctl_mm_args a) {
    const int row  = blockIdx.x*(blockDim.x/WARP_SIZE) + threadIdx.x/WARP_SIZE;
    const int lane = threadIdx.x % WARP_SIZE;
    if (row >= a.E) {
        return;
    }
    const float2 * xf = (const float2 *) (a.wf + row*a.K);
    const float2 * xg = (const float2 *) (a.wg + row*a.K);
    float sf[T] = {0.0f};
    float sg[T] = {0.0f};
    for (int col2 = lane; col2 < a.K/2; col2 += WARP_SIZE) {
        const float2 tf = xf[col2];
        const float2 tg = xg[col2];
#pragma unroll
        for (int j = 0; j < T; ++j) {
            const float2 ty = ((const float2 *) (a.gate + j*a.gate_stride))[col2];
            ggml_cuda_mad(sf[j], tf.x, ty.x);
            ggml_cuda_mad(sf[j], tf.y, ty.y);
            ggml_cuda_mad(sg[j], tg.x, ty.x);
            ggml_cuda_mad(sg[j], tg.y, ty.y);
        }
    }
#pragma unroll
    for (int j = 0; j < T; ++j) {
        sf[j] = warp_reduce_sum<WARP_SIZE>(sf[j]);
        sg[j] = warp_reduce_sum<WARP_SIZE>(sg[j]);
    }
    if (lane >= T) {
        return;
    }
    float f = 0.0f, g = 0.0f;
#pragma unroll
    for (int j = 0; j < T; ++j) {
        if (j == lane) {
            f = sf[j];
            g = sg[j];
        }
    }
    const int64_t i = (int64_t) lane*a.E + row;
    loop_ctl_mix_one(f, g, a.cur, a.msg, a.dst, i);
}

void ggml_cuda_op_loop_ctl_mm(ggml_backend_cuda_context & ctx, const ggml_cuda_loop_ctl_mm_args & a) {
    GGML_ASSERT(a.K % 2 == 0 && a.T >= 1 && a.T <= 8 && WARP_SIZE == 32);
    const int rows_per_block = 8;
    const dim3 grid((a.E + rows_per_block - 1)/rows_per_block, 1, 1);
    const dim3 block(rows_per_block*WARP_SIZE, 1, 1);
    cudaStream_t stream = ctx.stream();
    switch (a.T) {
        case 1: loop_ctl_mm_f32<1><<<grid, block, 0, stream>>>(a); break;
        case 2: loop_ctl_mm_f32<2><<<grid, block, 0, stream>>>(a); break;
        case 3: loop_ctl_mm_f32<3><<<grid, block, 0, stream>>>(a); break;
        case 4: loop_ctl_mm_f32<4><<<grid, block, 0, stream>>>(a); break;
        case 5: loop_ctl_mm_f32<5><<<grid, block, 0, stream>>>(a); break;
        case 6: loop_ctl_mm_f32<6><<<grid, block, 0, stream>>>(a); break;
        case 7: loop_ctl_mm_f32<7><<<grid, block, 0, stream>>>(a); break;
        case 8: loop_ctl_mm_f32<8><<<grid, block, 0, stream>>>(a); break;
    }
    CUDA_CHECK(cudaGetLastError());
}
