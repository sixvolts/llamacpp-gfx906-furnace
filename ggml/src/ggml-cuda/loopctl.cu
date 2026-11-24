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

static __global__ void loop_ctl_mix_f32(
        const float * __restrict__ f, const float * __restrict__ g, const float * __restrict__ cur,
        const float * __restrict__ msg, float * __restrict__ dst, const int64_t k) {
#pragma clang fp contract(off)
    const int64_t i = (int64_t) blockDim.x*blockIdx.x + threadIdx.x;
    if (i >= k) {
        return;
    }
    const float c  = cur[i];
    const float d  = LC_SUB(c, LC_MUL(tanhf(f[i]), c));
    const float gm = LC_MUL(tanhf(g[i]), msg[i]);
    dst[i] = LC_ADD(d, gm);
}

void ggml_cuda_op_loop_ctl_mix(ggml_backend_cuda_context & ctx, const ggml_cuda_loop_ctl_args & a) {
    const int64_t k = ggml_nelements(a.dst);
    const int block = 256;
    loop_ctl_mix_f32<<<(k + block - 1)/block, block, 0, ctx.stream()>>>(
        (const float *) a.forget->data, (const float *) a.gain->data, (const float *) a.cur->data,
        (const float *) a.msg->data, (float *) a.dst->data, k);
    CUDA_CHECK(cudaGetLastError());
}
