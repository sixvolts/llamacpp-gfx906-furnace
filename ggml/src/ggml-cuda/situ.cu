#include "situ.cuh"

// situ(g, u) = b*tanh(g/b)*sigmoid(g) * lb*tanh(u/lb), with the expressions of scale_f32, op_tanh,
// op_sigmoid and op_mul and no contraction, so the result matches the 9 separate ops (the SCALE ops have
// bias 0, where scale*x + bias rounds the same with or without contraction)
static __global__ void __launch_bounds__(256) situ_f32(
        const char * __restrict__ g, const char * __restrict__ u, float * __restrict__ dst, const int64_t k,
        const uint3 ne0, const uint3 ne1, const uint3 ne2,
        const int64_t g_nb1, const int64_t g_nb2, const int64_t g_nb3,
        const int64_t u_nb1, const int64_t u_nb2, const int64_t u_nb3,
        const float g_in, const float g_in_b, const float g_out, const float g_out_b,
        const float u_in, const float u_in_b, const float u_out, const float u_out_b) {
#pragma clang fp contract(off)
    const int64_t i = (int64_t) blockDim.x*blockIdx.x + threadIdx.x;
    if (i >= k) {
        return;
    }

    const uint2 d0 = fast_div_modulo((uint32_t) i, ne0);
    const uint2 d1 = fast_div_modulo(d0.x, ne1);
    const uint2 d2 = fast_div_modulo(d1.x, ne2);

    const float x = *(const float *) (g + d0.y*sizeof(float) + d1.y*g_nb1 + d2.y*g_nb2 + d2.x*g_nb3);
    const float y = *(const float *) (u + d0.y*sizeof(float) + d1.y*u_nb1 + d2.y*u_nb2 + d2.x*u_nb3);

    const float a   = g_out * tanhf(g_in * x + g_in_b) + g_out_b;
    const float sig = 1.0f / (1.0f + expf(-x));
    const float b   = u_out * tanhf(u_in * y + u_in_b) + u_out_b;

    dst[i] = (a * sig) * b;
}

void ggml_cuda_op_situ(ggml_backend_cuda_context & ctx, const ggml_cuda_situ_args & a) {
    const ggml_tensor * g = a.gate;
    const ggml_tensor * u = a.up;

    const int64_t k = ggml_nelements(a.dst);
    GGML_ASSERT(k <= INT32_MAX);

    const int block = 256;
    const int64_t nblocks = (k + block - 1) / block;

    situ_f32<<<nblocks, block, 0, ctx.stream()>>>(
        (const char *) g->data, (const char *) u->data, (float *) a.dst->data, k,
        init_fastdiv_values(g->ne[0]), init_fastdiv_values(g->ne[1]), init_fastdiv_values(g->ne[2]),
        g->nb[1], g->nb[2], g->nb[3], u->nb[1], u->nb[2], u->nb[3],
        a.s[0], a.s[1], a.s[2], a.s[3], a.s[4], a.s[5], a.s[6], a.s[7]);
    CUDA_CHECK(cudaGetLastError());
}
