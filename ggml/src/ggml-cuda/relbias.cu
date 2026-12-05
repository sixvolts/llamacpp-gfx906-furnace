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

// 8 consecutive kv positions per thread (one 16-byte store of f16), same per-element math
template <typename T_mask>
static __global__ void rel_bias_x8_f32(
        const char * __restrict__ table, const char * __restrict__ sink, const char * __restrict__ pos,
        const char * __restrict__ mask, half * __restrict__ dst, const int64_t k8,
        const uint3 ne0_8, const uint3 ne1, const uint3 ne2, const int n_tq,
        const int64_t t_nb0, const int64_t t_nb1, const int64_t t_nb2,
        const int64_t s_nb1, const int64_t s_nb2,
        const int64_t p_nb1,
        const int m_ne1, const int m_ne3, const int64_t m_nb1, const int64_t m_nb3,
        float * __restrict__ fill, const int64_t n_fill, const float fill_val) {
#pragma clang fp contract(off)
    const int64_t i = (int64_t) blockDim.x*blockIdx.x + threadIdx.x;
    if (i < n_fill) {
        fill[i] = fill_val;
    }
    if (i >= k8) {
        return;
    }
    const uint2 d0 = fast_div_modulo((uint32_t) i, ne0_8);  // kv/8
    const uint2 d1 = fast_div_modulo(d0.x, ne1);            // tq
    const uint2 d2 = fast_div_modulo(d1.x, ne2);            // h, s
    const int kv0 = d0.y*8;
    const int tq  = d1.y;
    const int h   = d2.y;
    const int s   = d2.x;
    const int t   = s*n_tq + tq;

    const int4    pa = *(const int4 *) (pos + kv0*sizeof(int32_t) + t*p_nb1);
    const int4    pb = *(const int4 *) (pos + (kv0 + 4)*sizeof(int32_t) + t*p_nb1);
    const int     pv[8] = { pa.x, pa.y, pa.z, pa.w, pb.x, pb.y, pb.z, pb.w };
    const char  * tr = table + h*t_nb1 + t*t_nb2;
    const float   sk = *(const float *) (sink + h*s_nb1 + t*s_nb2);
    const T_mask * mr = (const T_mask *) (mask + (tq % m_ne1)*m_nb1 + (s % m_ne3)*m_nb3) + kv0;

    __align__(16) half out[8];
#pragma unroll
    for (int e = 0; e < 8; ++e) {
        const float tb = *(const float *) (tr + pv[e]*t_nb0);
        const float m  = ggml_cuda_cast<float>(mr[e]);
        const float b  = tb - sk;
        out[e] = ggml_cuda_cast<half>(b + m);
    }
    *(int4 *) (dst + (int64_t) i*8) = *(const int4 *) out;
}

// the same with table = MUL_MAT(PAD(w), r) folded in: one block per (kv chunk, head, token) projects the n_dist rows
// into LDS by sequential fma over k from 0, the order of the rocBLAS F32 GEMM on RDNA2 for K = 16 (the padded row
// is fma(0, r[k], s), like the GEMM over the zero row), then gathers like rel_bias_f32
template <typename T_mask, typename T_dst, bool vec>
static __global__ void __launch_bounds__(256) rel_bias_gemm_f32(
        const char * __restrict__ w, const int64_t w_nb1, const int n_w,
        const char * __restrict__ r, const int64_t r_nb1, const int64_t r_nb2, const int n_dist,
        const char * __restrict__ sink, const char * __restrict__ pos, const char * __restrict__ mask, T_dst * __restrict__ dst,
        const int n_kv, const int n_tq, const int n_head, const int chunk,
        const int64_t s_nb1, const int64_t s_nb2, const int64_t p_nb0, const int64_t p_nb1,
        const int m_ne1, const int m_ne3, const int64_t m_nb0, const int64_t m_nb1, const int64_t m_nb3,
        float * __restrict__ fill, const int n_fill, const float fill_val) {
#pragma clang fp contract(off)
    constexpr int K = GGML_CUDA_REL_BIAS_GEMM_K;
    extern __shared__ float tbl[];
    const int c   = blockIdx.x;
    const int h   = blockIdx.y;
    const int t   = blockIdx.z;
    const int tid = threadIdx.x;
    if (c == 0 && h == 0 && t == 0 && tid < n_fill) {
        fill[tid] = fill_val;
    }

    float rk[K];
    const float * rr = (const float *) (r + h*r_nb1 + t*r_nb2);
#pragma unroll
    for (int k = 0; k < K; ++k) {
        rk[k] = rr[k];
    }
    for (int d = tid; d < n_dist; d += blockDim.x) {
        float s = 0.0f;
        if (d < n_w) {
            const float * wr = (const float *) (w + d*w_nb1);
#pragma unroll
            for (int k = 0; k < K; ++k) {
                s = fmaf(wr[k], rk[k], s);
            }
        } else {
#pragma unroll
            for (int k = 0; k < K; ++k) {
                s = fmaf(0.0f, rk[k], s);
            }
        }
        tbl[d] = s;
    }
    __syncthreads();

    const int tq  = t % n_tq;
    const int st  = t / n_tq;
    const float sk = *(const float *) (sink + h*s_nb1 + t*s_nb2);
    const char * pr = pos + t*p_nb1;
    const char * mr = mask + (tq % m_ne1)*m_nb1 + (st % m_ne3)*m_nb3;
    T_dst * dr = dst + ((int64_t) (st*n_head + h)*n_tq + tq)*n_kv;
    const int kv0 = c*chunk;
    const int kv1 = min(n_kv, kv0 + chunk);
    if constexpr (vec) {
        // 8 consecutive kv per thread, one 16-byte store of f16
        for (int kv = kv0 + 8*tid; kv < kv1; kv += 8*blockDim.x) {
            const int4 pa = *(const int4 *) (pr + kv*sizeof(int32_t));
            const int4 pb = *(const int4 *) (pr + (kv + 4)*sizeof(int32_t));
            const int  pv[8] = { pa.x, pa.y, pa.z, pa.w, pb.x, pb.y, pb.z, pb.w };
            __align__(16) half out[8];
#pragma unroll
            for (int e = 0; e < 8; ++e) {
                const float m = ggml_cuda_cast<float>(((const T_mask *) mr)[kv + e]);
                const float b = tbl[pv[e]] - sk;
                out[e] = ggml_cuda_cast<half>(b + m);
            }
            *(int4 *) (dr + kv) = *(const int4 *) out;
        }
    } else {
        for (int kv = kv0 + tid; kv < kv1; kv += blockDim.x) {
            const int   d = *(const int32_t *) (pr + kv*p_nb0);
            const float m = ggml_cuda_cast<float>(*(const T_mask *) (mr + kv*m_nb0));
            const float b = tbl[d] - sk;
            dr[kv] = ggml_cuda_cast<T_dst>(b + m);
        }
    }
}

template <typename T_mask, typename T_dst>
static void rel_bias_gemm_launch(ggml_backend_cuda_context & ctx, const ggml_cuda_rel_bias_args & a, char * out) {
    const ggml_tensor * dst = a.dst;
    const ggml_tensor * w   = a.gemm_w;
    const ggml_tensor * r   = a.gemm_r;
    const int n_dist = a.table->ne[0];
    const int n_head = a.table->ne[1];
    const int n_tok  = a.table->ne[2];
    const int n_kv   = dst->ne[0];
    const int n_tq   = dst->ne[1];
    const int block  = 256;
    GGML_ASSERT(ggml_cuda_rel_bias_supported(a) && a.n_fill <= block);
    // split the kv range when there are few (head, token) blocks, so that decode still fills the GPU
    const int n_ht    = n_head*n_tok;
    const int n_chunk = std::max(1, std::min((n_kv + 511)/512, (256 + n_ht - 1)/n_ht));
    const int chunk   = (((n_kv + n_chunk - 1)/n_chunk) + 7)/8*8;
    const dim3 grid((n_kv + chunk - 1)/chunk, n_head, n_tok);
    const size_t smem = n_dist*sizeof(float);
    bool vec = false;
    if constexpr (std::is_same_v<T_dst, half>) {
        vec = n_kv % 8 == 0 && a.pos->nb[0] == sizeof(int32_t) && a.pos->nb[1] % 16 == 0 && ((uintptr_t) a.pos->data % 16) == 0 &&
            a.mask->nb[1] % 16 == 0 && a.mask->nb[3] % 16 == 0 && ((uintptr_t) a.mask->data % 16) == 0 && ((uintptr_t) out % 16) == 0;
    }
#define REL_BIAS_GEMM_ARGS \
        (const char *) w->data, w->nb[1], (int) w->ne[1], (const char *) r->data, r->nb[1], r->nb[2], n_dist, \
        (const char *) a.sink->data, (const char *) a.pos->data, (const char *) a.mask->data, (T_dst *) out, \
        n_kv, n_tq, n_head, chunk, a.sink->nb[1], a.sink->nb[2], a.pos->nb[0], a.pos->nb[1], \
        (int) a.mask->ne[1], (int) a.mask->ne[3], a.mask->nb[0], a.mask->nb[1], a.mask->nb[3], a.fill, (int) a.n_fill, a.fill_val
    if (vec) {
        rel_bias_gemm_f32<T_mask, T_dst, true><<<grid, block, smem, ctx.stream()>>>(REL_BIAS_GEMM_ARGS);
    } else {
        rel_bias_gemm_f32<T_mask, T_dst, false><<<grid, block, smem, ctx.stream()>>>(REL_BIAS_GEMM_ARGS);
    }
#undef REL_BIAS_GEMM_ARGS
    CUDA_CHECK(cudaGetLastError());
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
    if (a.gemm_w) {
        rel_bias_gemm_launch<T_mask, T_dst>(ctx, a, out);
        if (a.via_scratch) {
            CUDA_CHECK(cudaMemcpyAsync(dst->data, out, ggml_nbytes(dst), cudaMemcpyDeviceToDevice, ctx.stream()));
        }
        return;
    }
    GGML_ASSERT(ggml_cuda_rel_bias_supported(a));
    const int block = 256;
    // the vector path: f16 output, rows of a multiple of 8, aligned pos rows and mask rows
    if constexpr (std::is_same_v<T_dst, half>) {
        const int64_t n0 = dst->ne[0];
        const bool vec = n0 % 8 == 0 && a.pos->nb[0] == sizeof(int32_t) && a.pos->nb[1] % 16 == 0 && ((uintptr_t) a.pos->data % 16) == 0 &&
            a.mask->nb[1] % 16 == 0 && a.mask->nb[3] % 16 == 0 && ((uintptr_t) a.mask->data % 16) == 0 && ((uintptr_t) out % 16) == 0;
        if (vec) {
            const int64_t k8 = k/8;
            const int64_t nthr = std::max<int64_t>(k8, a.n_fill);
            rel_bias_x8_f32<T_mask><<<(nthr + block - 1)/block, block, 0, ctx.stream()>>>(
                (const char *) a.table->data, (const char *) a.sink->data, (const char *) a.pos->data, (const char *) a.mask->data,
                (half *) out, k8,
                init_fastdiv_values(n0/8), init_fastdiv_values(dst->ne[1]), init_fastdiv_values(dst->ne[2]), (int) dst->ne[1],
                a.table->nb[0], a.table->nb[1], a.table->nb[2],
                a.sink->nb[1], a.sink->nb[2],
                a.pos->nb[1],
                (int) a.mask->ne[1], (int) a.mask->ne[3], a.mask->nb[1], a.mask->nb[3],
                a.fill, a.n_fill, a.fill_val);
            CUDA_CHECK(cudaGetLastError());
            if (a.via_scratch) {
                CUDA_CHECK(cudaMemcpyAsync(dst->data, out, ggml_nbytes(dst), cudaMemcpyDeviceToDevice, ctx.stream()));
            }
            return;
        }
    }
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

bool ggml_cuda_rel_bias_supported(const ggml_cuda_rel_bias_args & a) {
    if (a.gemm_w) {
        // grid y/z, and the fill written by the first block
        return a.table->ne[1] <= 65535 && a.table->ne[2] <= 65535 && a.n_fill <= 256;
    }
    // the flat kernels index elements through fastdiv, which is exact below 2^31
    const int64_t k = ggml_nelements(a.dst);
    return k <= INT32_MAX && a.n_fill <= k;
}

void ggml_cuda_op_rel_bias(ggml_backend_cuda_context & ctx, const ggml_cuda_rel_bias_args & a_in) {
    // inputs that the output overlaps are read from a copy (cheaper than staging the much larger output)
    ggml_cuda_rel_bias_args a = a_in;
    ggml_cuda_pool_alloc<char> copies[4] = { ggml_cuda_pool_alloc<char>(ctx.pool()), ggml_cuda_pool_alloc<char>(ctx.pool()),
                                             ggml_cuda_pool_alloc<char>(ctx.pool()), ggml_cuda_pool_alloc<char>(ctx.pool()) };
    ggml_tensor tmp[4];
    const ggml_tensor ** ins[4] = { a.gemm_w ? &a.gemm_r : &a.table, &a.sink, &a.pos, &a.mask };
    for (int q = 0; q < 4; ++q) {
        if (!a.in_scratch[q]) {
            continue;
        }
        const ggml_tensor * t = *ins[q];
        // a view's bytes run from its data pointer over its strided extent
        size_t extent = ggml_type_size(t->type);
        for (int d = 0; d < GGML_MAX_DIMS; ++d) {
            extent += (t->ne[d] - 1)*t->nb[d];
        }
        char * buf = copies[q].alloc(extent);
        CUDA_CHECK(cudaMemcpyAsync(buf, t->data, extent, cudaMemcpyDeviceToDevice, ctx.stream()));
        tmp[q] = *t;
        tmp[q].data = buf;
        *ins[q] = &tmp[q];
    }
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
