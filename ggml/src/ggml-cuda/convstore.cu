#include "convstore.cuh"

static int32_t conv_slots_use_count(const ggml_cgraph * cgraph, const ggml_tensor * t) {
    const size_t pos = ggml_hash_find(&cgraph->visited_hash_set, t);
    if (!ggml_bitset_get(cgraph->visited_hash_set.used, pos)) {
        return 0;
    }
    return cgraph->use_counts[pos];
}

int ggml_cuda_match_conv_slots(const ggml_cgraph * cgraph, int i, const ggml_tensor * cat, ggml_cuda_conv_slots & s) {
    const ggml_tensor * n[4];
    int found = 0;
    int last  = -1;
    for (int k = i; k < cgraph->n_nodes && found < 4; ++k) {
        const ggml_tensor * t = cgraph->nodes[k];
        if (ggml_is_empty(t) || t->op == GGML_OP_NONE || t->op == GGML_OP_VIEW || t->op == GGML_OP_RESHAPE ||
                t->op == GGML_OP_PERMUTE || t->op == GGML_OP_TRANSPOSE) {
            continue;
        }
        n[found++] = t;
        last = k;
    }
    if (found < 4) {
        return -1;
    }
    const ggml_tensor * ar = n[0];
    const ggml_tensor * sc = n[1];
    const ggml_tensor * cv = n[2];
    const ggml_tensor * sr = n[3];
    if (ar->op != GGML_OP_ARANGE || sc->op != GGML_OP_SCALE || cv->op != GGML_OP_CPY || sr->op != GGML_OP_SET_ROWS) {
        return -1;
    }
    const int64_t K = ar->ne[0];
    if (ar->type != GGML_TYPE_F32 || K < 1 || K > 64 || ggml_nelements(ar) != K ||
            ggml_get_op_params_f32(ar, 0) != 0.0f || ggml_get_op_params_f32(ar, 1) != (float) K ||
            ggml_get_op_params_f32(ar, 2) != 1.0f ||
            sc->src[0] != ar || sc->type != GGML_TYPE_F32 || ggml_nelements(sc) != K ||
            ggml_get_op_params_f32(sc, 0) != -1.0f || ggml_get_op_params_f32(sc, 1) != (float) (K - 1) ||
            cv->src[0] != sc || cv->type != GGML_TYPE_I32 || ggml_nelements(cv) != K || !ggml_is_contiguous(cv)) {
        return -1;
    }
    // SET_ROWS: src[0] the rows (the windows), src[1] the indices (the tail of the slot order)
    const ggml_tensor * win = sr->src[0];
    const ggml_tensor * ord = sr->src[1];
    if (!win || !ord || ord->view_src != cv || ord->type != GGML_TYPE_I32 || ord->ne[1] != 1 || ord->ne[2] != 1 ||
            ord->ne[3] != 1) {
        return -1;
    }
    const int64_t kw = ord->ne[0];
    if (kw < 1 || kw > K || ord->view_offs != (size_t) (K - kw)*sizeof(int32_t)) {
        return -1;
    }
    for (const ggml_tensor * t : { ar, sc, cv, ord }) {
        // the CPY lists itself as src[1]
        const int32_t self = t == cv && cv->src[1] == cv ? 1 : 0;
        if (conv_slots_use_count(cgraph, t) - self != 1 || (t->flags & GGML_TENSOR_FLAG_OUTPUT)) {
            return -1;
        }
    }
    // the windows: [n_cols, kw, C, S] view of cat, window w from column win0 + w
    const int64_t n_cols = win->ne[0];
    if (win->view_src != cat || win->type != GGML_TYPE_F32 || win->ne[1] != kw || win->ne[2] != cat->ne[1] ||
            win->ne[3] != cat->ne[2] || cat->ne[3] != 1 || win->nb[0] != sizeof(float) || win->nb[1] != sizeof(float) ||
            win->nb[2] != cat->nb[1] || win->nb[3] != cat->nb[2] || win->view_offs % sizeof(float) != 0) {
        return -1;
    }
    const int64_t win0 = win->view_offs / sizeof(float);
    if (n_cols < 1 || win0 + kw - 1 + n_cols > cat->ne[0]) {
        return -1;
    }
    // the slots: [n_cols, >= kw, C, S] f32, rows 0 .. kw - 1 of dim 1 written
    if (sr->type != GGML_TYPE_F32 || sr->ne[0] != n_cols || sr->ne[1] < kw || sr->ne[2] != cat->ne[1] ||
            sr->ne[3] != cat->ne[2] || sr->nb[0] != sizeof(float) || !(sr->flags & GGML_TENSOR_FLAG_COMPUTE)) {
        return -1;
    }
    s.dst    = (ggml_tensor *) sr;
    s.win0   = win0;
    s.n_cols = n_cols;
    s.kw     = (int) kw;
    return last;
}

// rollback slots of the state: kw windows of n_cols columns from column win0 on, window w to slot kw - 1 - w
struct conv_store_slots {
    char *  p;
    int64_t nb0, nb1, nb2, nb3;
    int     win0, kw;
};

template <bool slots>
static __device__ __forceinline__ void conv_store_put(char * state, const conv_store_slots & sl, const float v,
        const int i0, const int c, const int i2, const int col0, const int n_cols, const int nch,
        const uint3 s_ne0, const uint3 s_ne1, const int64_t s_nb0, const int64_t s_nb1, const int64_t s_nb2) {
    if constexpr (slots) {
        for (int w = 0; w < sl.kw; ++w) {
            const int j0 = i0 - (sl.win0 + w);
            if (j0 >= 0 && j0 < n_cols) {
                *(float *) (sl.p + j0*sl.nb0 + (sl.kw - 1 - w)*sl.nb1 + c*sl.nb2 + i2*sl.nb3) = v;
            }
        }
    } else {
        const int j0 = i0 - col0;
        if (j0 >= 0 && j0 < n_cols) {
            // element order of the copied view, unravelled over the state view
            const uint32_t l  = (uint32_t) ((int64_t) j0 + (int64_t) n_cols*((int64_t) c + (int64_t) nch*i2));
            const uint2    e0 = fast_div_modulo(l, s_ne0);
            const uint2    e1 = fast_div_modulo(e0.x, s_ne1);
            *(float *) (state + e0.y*s_nb0 + e1.y*s_nb1 + e1.x*s_nb2) = v;
        }
    }
}

template <bool slots>
static __global__ void __launch_bounds__(256) conv_store_f32(
        const char * __restrict__ a, const char * __restrict__ b, float * __restrict__ cat, char * __restrict__ state,
        const int64_t k, const uint3 ne0, const uint3 ne1, const int n_a,
        const int64_t a_nb0, const int64_t a_nb1, const int64_t a_nb2,
        const int64_t b_nb0, const int64_t b_nb1, const int64_t b_nb2,
        const int col0, const int n_cols, const int nch, const uint3 s_ne0, const uint3 s_ne1,
        const int64_t s_nb0, const int64_t s_nb1, const int64_t s_nb2, const conv_store_slots sl) {
    const int64_t i = (int64_t) blockDim.x*blockIdx.x + threadIdx.x;
    if (i >= k) {
        return;
    }
    const uint2 d0 = fast_div_modulo((uint32_t) i, ne0);
    const uint2 d1 = fast_div_modulo(d0.x, ne1);
    const int i0 = d0.y;
    const int i1 = d1.y;
    const int i2 = d1.x;

    const float v = i0 < n_a ? *(const float *) (a + i0*a_nb0 + i1*a_nb1 + i2*a_nb2)
                             : *(const float *) (b + (i0 - n_a)*b_nb0 + i1*b_nb1 + i2*b_nb2);
    cat[i] = v;

    conv_store_put<slots>(state, sl, v, i0, i1, i2, col0, n_cols, nch, s_ne0, s_ne1, s_nb0, s_nb1, s_nb2);
}

// the same copy for long inputs, in 32x32 (column, channel) tiles: read along the channels (b is a transpose,
// contiguous in the channels), write along the columns
template <bool slots>
static __global__ void __launch_bounds__(256) conv_store_tiled_f32(
        const char * __restrict__ a, const char * __restrict__ b, float * __restrict__ cat, char * __restrict__ state,
        const int ne0, const int nch, const int n_a,
        const int64_t a_nb0, const int64_t a_nb1, const int64_t a_nb2,
        const int64_t b_nb0, const int64_t b_nb1, const int64_t b_nb2,
        const int col0, const int n_cols, const uint3 s_ne0, const uint3 s_ne1,
        const int64_t s_nb0, const int64_t s_nb1, const int64_t s_nb2, const conv_store_slots sl) {
    __shared__ float tile[32][33];
    const int i0b = blockIdx.x*32;
    const int c0b = blockIdx.y*32;
    const int i2  = blockIdx.z;
    const int tx  = threadIdx.x;
    const int ty  = threadIdx.y;
#pragma unroll
    for (int k = 0; k < 32; k += 8) {
        const int i0 = i0b + ty + k;
        const int c  = c0b + tx;
        if (i0 < ne0 && c < nch) {
            tile[ty + k][tx] = i0 < n_a ? *(const float *) (a + i0*a_nb0 + c*a_nb1 + i2*a_nb2)
                                        : *(const float *) (b + (i0 - n_a)*b_nb0 + c*b_nb1 + i2*b_nb2);
        }
    }
    __syncthreads();
#pragma unroll
    for (int k = 0; k < 32; k += 8) {
        const int i0 = i0b + tx;
        const int c  = c0b + ty + k;
        if (i0 < ne0 && c < nch) {
            const float v = tile[tx][ty + k];
            cat[((int64_t) i2*nch + c)*ne0 + i0] = v;
            conv_store_put<slots>(state, sl, v, i0, c, i2, col0, n_cols, nch, s_ne0, s_ne1, s_nb0, s_nb1, s_nb2);
        }
    }
}

void ggml_cuda_op_conv_store(ggml_backend_cuda_context & ctx, const ggml_cuda_conv_store_args & p) {
    const ggml_tensor * cat = p.cat;
    conv_store_slots sl = {};
    // in slot mode the state strides are unused: any tensor for the fast-division setup
    const ggml_tensor * st  = p.slots ? p.slots : p.state;
    if (p.slots) {
        sl.p    = (char *) p.slots->data;
        sl.nb0  = p.slots->nb[0];
        sl.nb1  = p.slots->nb[1];
        sl.nb2  = p.slots->nb[2];
        sl.nb3  = p.slots->nb[3];
        sl.win0 = (int) p.win0;
        sl.kw   = p.kw;
    }
    char * state = p.slots ? nullptr : (char *) st->data;
    if (cat->ne[0] >= 32 && (cat->ne[1] + 31)/32 <= 65535 && cat->ne[2] <= 65535) {
        const dim3 grid((cat->ne[0] + 31)/32, (cat->ne[1] + 31)/32, cat->ne[2]);
        auto * kern = p.slots ? conv_store_tiled_f32<true> : conv_store_tiled_f32<false>;
        kern<<<grid, dim3(32, 8, 1), 0, ctx.stream()>>>(
            (const char *) p.a->data, (const char *) p.b->data, (float *) cat->data, state,
            (int) cat->ne[0], (int) cat->ne[1], (int) p.a->ne[0],
            p.a->nb[0], p.a->nb[1], p.a->nb[2], p.b->nb[0], p.b->nb[1], p.b->nb[2],
            (int) p.col0, (int) p.n_cols, init_fastdiv_values(st->ne[0]), init_fastdiv_values(st->ne[1]),
            st->nb[0], st->nb[1], st->nb[2], sl);
        CUDA_CHECK(cudaGetLastError());
        return;
    }
    const int64_t k = ggml_nelements(cat);
    GGML_ASSERT(k <= INT32_MAX);
    const int block = 256;
    auto * kern = p.slots ? conv_store_f32<true> : conv_store_f32<false>;
    kern<<<(k + block - 1)/block, block, 0, ctx.stream()>>>(
        (const char *) p.a->data, (const char *) p.b->data, (float *) cat->data, state, k,
        init_fastdiv_values(cat->ne[0]), init_fastdiv_values(cat->ne[1]), (int) p.a->ne[0],
        p.a->nb[0], p.a->nb[1], p.a->nb[2], p.b->nb[0], p.b->nb[1], p.b->nb[2],
        (int) p.col0, (int) p.n_cols, (int) cat->ne[1], init_fastdiv_values(st->ne[0]), init_fastdiv_values(st->ne[1]),
        st->nb[0], st->nb[1], st->nb[2], sl);
    CUDA_CHECK(cudaGetLastError());
}

static __global__ void rs_gather_f32(const ggml_cuda_rs_gather_args a) {
    const int64_t col = (int64_t) blockIdx.x*blockDim.x + threadIdx.x;
    if (col >= a.state_size) {
        return;
    }
    for (int64_t r = 0; r < a.n_out; ++r) {
        const int64_t src = a.ids[r];
        a.dst[r*a.state_size + col] = src == a.fill_row ? a.fill_val : a.states[src*a.state_size + col];
    }
    a.states[a.fill_row*a.state_size + col] = a.fill_val;
}

void ggml_cuda_op_rs_gather(ggml_backend_cuda_context & ctx, const ggml_cuda_rs_gather_args & a) {
    const int block = 256;
    rs_gather_f32<<<(a.state_size + block - 1)/block, block, 0, ctx.stream()>>>(a);
    CUDA_CHECK(cudaGetLastError());
}
