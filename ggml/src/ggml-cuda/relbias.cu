#include "relbias.cuh"
#include "convert.cuh"

// dst[kv, tq, h, s] = cvt((table[pos[kv, t], h, t] - sink[h, t]) + mask[kv, tq, s]), t = s*n_tq + tq:
// the SUB, permuted CONT, GET_ROWS, permuted CONT, mask cast, ADD and output cast of the separate ops
template <typename T_mask, typename T_dst>
static __global__ void rel_bias_f32(
        const char * __restrict__ table, const char * __restrict__ sink, const char * __restrict__ pos,
        const char * __restrict__ mask, T_dst * __restrict__ dst, const int64_t k,
        const uint3 ne0, const uint3 ne1, const uint3 ne2, const int n_tq,
        const int64_t t_nb0, const int64_t t_nb1, const int64_t t_nb2,
        const int64_t s_nb1, const int64_t s_nb2,
        const int64_t p_nb0, const int64_t p_nb1,
        const int m_ne1, const int m_ne3, const int64_t m_nb0, const int64_t m_nb1, const int64_t m_nb3,
        float * __restrict__ fill, const int64_t n_fill, const float fill_val) {
#pragma clang fp contract(off)
    const int64_t i = (int64_t) blockDim.x*blockIdx.x + threadIdx.x;
    if (i < n_fill) {
        fill[i] = fill_val;
    }
    if (i >= k) {
        return;
    }
    const uint2 d0 = fast_div_modulo((uint32_t) i, ne0);   // kv
    const uint2 d1 = fast_div_modulo(d0.x, ne1);            // tq
    const uint2 d2 = fast_div_modulo(d1.x, ne2);            // h, s
    const int kv = d0.y;
    const int tq = d1.y;
    const int h  = d2.y;
    const int s  = d2.x;
    const int t  = s*n_tq + tq;

    const int   d  = *(const int32_t *) (pos + kv*p_nb0 + t*p_nb1);
    const float tb = *(const float *) (table + d*t_nb0 + h*t_nb1 + t*t_nb2);
    const float sk = *(const float *) (sink + h*s_nb1 + t*s_nb2);
    const float m  = ggml_cuda_cast<float>(*(const T_mask *) (mask + kv*m_nb0 + (tq % m_ne1)*m_nb1 + (s % m_ne3)*m_nb3));

    const float b = tb - sk;
    dst[i] = ggml_cuda_cast<T_dst>(b + m);
}

template <typename T_mask, typename T_dst>
static void rel_bias_launch(ggml_backend_cuda_context & ctx, const ggml_cuda_rel_bias_args & a) {
    const ggml_tensor * dst = a.dst;
    const int64_t k = ggml_nelements(dst);
    ggml_cuda_pool_alloc<char> scratch(ctx.pool());
    char * out = (char *) dst->data;
    if (a.via_scratch) {
        out = scratch.alloc(ggml_nbytes(dst));
    }
    GGML_ASSERT(k <= UINT32_MAX && a.n_fill <= k);
    const int block = 256;
    rel_bias_f32<T_mask, T_dst><<<(k + block - 1)/block, block, 0, ctx.stream()>>>(
        (const char *) a.table->data, (const char *) a.sink->data, (const char *) a.pos->data, (const char *) a.mask->data,
        (T_dst *) out, k,
        init_fastdiv_values(dst->ne[0]), init_fastdiv_values(dst->ne[1]), init_fastdiv_values(dst->ne[2]), (int) dst->ne[1],
        a.table->nb[0], a.table->nb[1], a.table->nb[2],
        a.sink->nb[1], a.sink->nb[2],
        a.pos->nb[0], a.pos->nb[1],
        (int) a.mask->ne[1], (int) a.mask->ne[3], a.mask->nb[0], a.mask->nb[1], a.mask->nb[3],
        a.fill, a.n_fill, a.fill_val);
    CUDA_CHECK(cudaGetLastError());
    if (a.via_scratch) {
        CUDA_CHECK(cudaMemcpyAsync(dst->data, out, ggml_nbytes(dst), cudaMemcpyDeviceToDevice, ctx.stream()));
    }
}

void ggml_cuda_op_rel_bias(ggml_backend_cuda_context & ctx, const ggml_cuda_rel_bias_args & a) {
    const bool mask_f16 = a.mask->type == GGML_TYPE_F16;
    const bool dst_f16  = a.dst->type  == GGML_TYPE_F16;
    if (mask_f16 && dst_f16) {
        rel_bias_launch<half, half>(ctx, a);
    } else if (mask_f16) {
        rel_bias_launch<half, float>(ctx, a);
    } else if (dst_f16) {
        rel_bias_launch<float, half>(ctx, a);
    } else {
        rel_bias_launch<float, float>(ctx, a);
    }
}
