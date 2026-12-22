#include "mtp-shortlist.cuh"
#include "repack-gcn.cuh"

#include <algorithm>
#include <climits>
#include <cmath>
#include <cstdint>
#include <cstring>

// ============================================================================
// MTP 1-bit Sign-Shortlist + Exact Stage-2 Rerank (Q6_K / Q8_0, canonical & GCN-repacked)
//
// Table layout (mtp_sign_table):
//   GGML_TYPE_I32, ne[0] = V_pad, ne[1] = n_words + 1
//   where n_waves = (V + 255) / 256, V_pad = n_waves * 256, n_words = K / 32.
//   Slot s = wave * 256 + local  <->  original vocab row = local * n_waves + wave.
//   Words 0..n_words-1 store 1-bit signs (>= 0) word-major: table[w * V_pad + s].
//   Word n_words stores float scale = mean(|W[orig_row, 0..K-1]|) bitcast to I32.
// ============================================================================

static constexpr int MTP_ROWS_PER_WAVE = 256;
static constexpr int MTP_MAX_K         = 65504; // keeps normalized FP16 sum bounded below FP16_MAX

static __host__ __device__ inline int64_t mtp_repack_nsp(const int64_t K) {
    const int64_t n_sub = K / 32;
    return (n_sub & (n_sub - 1)) == 0 ? n_sub + 1 : n_sub;
}

__device__ __forceinline__ ggml_cuda_thread_mask_t mtp_subwarp_mask() {
    if constexpr (sizeof(ggml_cuda_thread_mask_t) == 8 && WARP_SIZE == 32) {
        return (threadIdx.x & 32) ? 0xffffffff00000000ULL : 0x00000000ffffffffULL;
    } else {
        return GGML_CUDA_FULL_THREAD_MASK;
    }
}

template <typename T>
__device__ __forceinline__ T mtp_shfl_xor(T val, int off) {
    return ggml_cuda_shfl_xor(val, off, WARP_SIZE, mtp_subwarp_mask());
}

__device__ __forceinline__ float mtp_dequant_q6_K_elem(const block_q6_K & blk, int idx) {
    const int half_n = idx >> 7;
    const int rem    = idx & 127;
    const int q_grp  = rem >> 5;
    const int l      = rem & 31;
    const int is     = l >> 4;
    const uint8_t * ql = blk.ql + half_n * 64;
    const uint8_t * qh = blk.qh + half_n * 32;
    const int8_t  * sc = blk.scales + half_n * 8;
    int q, s_idx;
    if (q_grp == 0) {
        q = (int)((ql[l] & 0xF) | (((qh[l] >> 0) & 3) << 4)) - 32;
        s_idx = is + 0;
    } else if (q_grp == 1) {
        q = (int)((ql[l + 32] & 0xF) | (((qh[l] >> 2) & 3) << 4)) - 32;
        s_idx = is + 2;
    } else if (q_grp == 2) {
        q = (int)((ql[l] >> 4) | (((qh[l] >> 4) & 3) << 4)) - 32;
        s_idx = is + 4;
    } else {
        q = (int)((ql[l + 32] >> 4) | (((qh[l] >> 6) & 3) << 4)) - 32;
        s_idx = is + 6;
    }
    return __half2float(blk.d) * (float) sc[s_idx] * (float) q;
}

// ----------------------------------------------------------------------------
// Op 1: mtp_sign_build
//   src[0]: W (Q6_K or Q8_0, canonical or GCN-repacked, [K, V])
//   dst:    I32 [V_pad, K/32 + 1]
// ----------------------------------------------------------------------------
template <int kMode> // 0=Q6_K canon, 1=Q8_0 canon, 2=Q6_K repacked, 3=Q8_0 repacked
static __global__ void mtp_sign_build_kernel(
        const void * __restrict__ W_raw,
        int V, int K, int n_waves, int V_pad,
        uint32_t * __restrict__ table) {
    const int slot = blockIdx.x * blockDim.x + threadIdx.x;
    if (slot >= V_pad) {
        return;
    }
    const int wave    = slot >> 8;
    const int local   = slot & 255;
    const int row     = local * n_waves + wave;
    const int n_words = K >> 5;

    if (row >= V) {
        for (int w = 0; w < n_words; ++w) {
            table[(size_t) w * V_pad + slot] = 0u;
        }
        reinterpret_cast<float *>(table + (size_t) n_words * V_pad)[slot] = 0.0f;
        return;
    }

    float abs_sum = 0.0f;
    if constexpr (kMode == 0) {
        const int nb = K / QK_K;
        const block_q6_K * wrow = reinterpret_cast<const block_q6_K *>(W_raw) + (size_t) row * nb;
        for (int w = 0; w < n_words; ++w) {
            uint32_t word = 0u;
            const int c_base = w << 5;
            const block_q6_K & blk = wrow[c_base / QK_K];
            const int off_base = c_base % QK_K;
            #pragma unroll
            for (int i = 0; i < 32; ++i) {
                const float v = mtp_dequant_q6_K_elem(blk, off_base + i);
                if (v >= 0.0f) {
                    word |= (1u << i);
                }
                abs_sum += fabsf(v);
            }
            table[(size_t) w * V_pad + slot] = word;
        }
    } else if constexpr (kMode == 1) {
        const int nb = K / QK8_0;
        const block_q8_0 * wrow = reinterpret_cast<const block_q8_0 *>(W_raw) + (size_t) row * nb;
        for (int w = 0; w < n_words; ++w) {
            const block_q8_0 & blk = wrow[w];
            const float d = __half2float(blk.d);
            uint32_t word = 0u;
            #pragma unroll
            for (int i = 0; i < 32; ++i) {
                const float v = d * (float) blk.qs[i];
                if (v >= 0.0f) {
                    word |= (1u << i);
                }
                abs_sum += fabsf(v);
            }
            table[(size_t) w * V_pad + slot] = word;
        }
    } else if constexpr (kMode == 2) {
        // GCN-repacked Q6_K: nib [V, nsp, 16], h2 [V, nsp, 8], sm [V, nsp, 2], d [V, K/256]
        const uint8_t * base   = reinterpret_cast<const uint8_t *>(W_raw);
        const int64_t n_blocks = K / QK_K;
        const int64_t nsp      = mtp_repack_nsp(K);
        const size_t  nib_len  = (size_t) V * nsp * 16;
        const size_t  h2_len   = (size_t) V * nsp * 8;
        const size_t  sm_len   = (size_t) V * nsp * 2;
        const half * d_plane   = reinterpret_cast<const half *>(base + nib_len + h2_len + sm_len) + (size_t) row * n_blocks;
        for (int gsb = 0; gsb < n_words; ++gsb) {
            const float d = __half2float(d_plane[gsb >> 3]);
            const int8_t * sm = reinterpret_cast<const int8_t *>(base + nib_len + h2_len) + ((size_t) row * nsp + gsb) * 2;
            const float d0 = d * (float) sm[0];
            const float d1 = d * (float) sm[1];
            const uint8_t * nib = base + ((size_t) row * nsp + gsb) * 16;
            const uint8_t * h2  = base + nib_len + ((size_t) row * nsp + gsb) * 8;
            uint32_t word = 0u;
            #pragma unroll
            for (int i = 0; i < 16; ++i) {
                const int j  = i >> 2;
                const int bb = i & 3;
                const uint8_t nb_byte = nib[i];
                const int q0 = (int)((nb_byte & 0x0Fu) | (((h2[2 * j]     >> (2 * bb)) & 3u) << 4)) - 32;
                const int q1 = (int)((nb_byte >> 4)    | (((h2[2 * j + 1] >> (2 * bb)) & 3u) << 4)) - 32;
                const float v0 = d0 * (float) q0;
                const float v1 = d1 * (float) q1;
                if (v0 >= 0.0f) word |= (1u << i);
                if (v1 >= 0.0f) word |= (1u << (16 + i));
                abs_sum += fabsf(v0) + fabsf(v1);
            }
            table[(size_t) gsb * V_pad + slot] = word;
        }
    } else {
        // GCN-repacked Q8_0: qs [V, nsp, 32], d [V, nsp]
        const uint8_t * base = reinterpret_cast<const uint8_t *>(W_raw);
        const int64_t nsp    = mtp_repack_nsp(K);
        const size_t  qs_len = (size_t) V * nsp * 32;
        const half * d_plane = reinterpret_cast<const half *>(base + qs_len) + (size_t) row * nsp;
        for (int gsb = 0; gsb < n_words; ++gsb) {
            const float d = __half2float(d_plane[gsb]);
            const int8_t * qs = reinterpret_cast<const int8_t *>(base) + ((size_t) row * nsp + gsb) * 32;
            uint32_t word = 0u;
            #pragma unroll
            for (int i = 0; i < 32; ++i) {
                const float v = d * (float) qs[i];
                if (v >= 0.0f) word |= (1u << i);
                abs_sum += fabsf(v);
            }
            table[(size_t) gsb * V_pad + slot] = word;
        }
    }
    reinterpret_cast<float *>(table + (size_t) n_words * V_pad)[slot] = abs_sum / (float) K;
}

bool ggml_cuda_internal_mtp_sign_build_supported(const ggml_tensor * op) {
    const ggml_tensor * w = op->src[0];
    if (w == nullptr || op->type != GGML_TYPE_I32) {
        return false;
    }
    if (w->type != GGML_TYPE_Q6_K && w->type != GGML_TYPE_Q8_0) {
        return false;
    }
    if (w->view_src != nullptr || !ggml_is_contiguous(w) || !ggml_is_contiguous(op)) {
        return false;
    }
    if (ggml_n_dims(w) != 2 || op->ne[2] != 1 || op->ne[3] != 1) {
        return false;
    }
    const int64_t K = w->ne[0];
    const int64_t V = w->ne[1];
    if (K < 32 || K > MTP_MAX_K || (K % 32 != 0)) {
        return false;
    }
    if (w->type == GGML_TYPE_Q6_K && (K % QK_K != 0)) {
        return false;
    }
    if (V < MTP_ROWS_PER_WAVE || V > INT32_MAX - MTP_ROWS_PER_WAVE) {
        return false;
    }
    const int64_t n_waves = (V + MTP_ROWS_PER_WAVE - 1) / MTP_ROWS_PER_WAVE;
    return op->ne[0] == n_waves * MTP_ROWS_PER_WAVE &&
           op->ne[1] == (K / 32) + 1;
}

void ggml_cuda_internal_mtp_sign_build(ggml_backend_cuda_context & ctx, ggml_tensor * dst) {
    const ggml_tensor * w = dst->src[0];
    const int K = (int) w->ne[0];
    const int V = (int) w->ne[1];
    const int n_waves = (V + MTP_ROWS_PER_WAVE - 1) / MTP_ROWS_PER_WAVE;
    const int V_pad   = n_waves * MTP_ROWS_PER_WAVE;
    const int blocks  = (V_pad + 255) / 256;
    const bool is_repacked = w->buffer != nullptr && ggml_backend_buft_is_cuda_repack(ggml_backend_buffer_get_type(w->buffer));

    if (w->type == GGML_TYPE_Q6_K) {
        if (is_repacked) {
            mtp_sign_build_kernel<2><<<blocks, 256, 0, ctx.stream()>>>(
                w->data, V, K, n_waves, V_pad, (uint32_t *) dst->data);
        } else {
            mtp_sign_build_kernel<0><<<blocks, 256, 0, ctx.stream()>>>(
                w->data, V, K, n_waves, V_pad, (uint32_t *) dst->data);
        }
    } else {
        if (is_repacked) {
            mtp_sign_build_kernel<3><<<blocks, 256, 0, ctx.stream()>>>(
                w->data, V, K, n_waves, V_pad, (uint32_t *) dst->data);
        } else {
            mtp_sign_build_kernel<1><<<blocks, 256, 0, ctx.stream()>>>(
                w->data, V, K, n_waves, V_pad, (uint32_t *) dst->data);
        }
    }
}

// ----------------------------------------------------------------------------
// Op 2: mtp_sign_shortlist
// ----------------------------------------------------------------------------
template <int kR>
struct MtpHalfVec;

template <> struct MtpHalfVec<1> {
    half v;
    __device__ __forceinline__ void zero() { v = __float2half(0.0f); }
    __device__ __forceinline__ void add_from(const void * lut, int e) {
        v = __hadd(v, reinterpret_cast<const half *>(lut)[e]);
    }
    __device__ __forceinline__ float get(int) const { return __half2float(v); }
};

template <> struct MtpHalfVec<2> {
    half2 v;
    __device__ __forceinline__ void zero() { v = __float2half2_rn(0.0f); }
    __device__ __forceinline__ void add_from(const void * lut, int e) {
        v = __hadd2(v, reinterpret_cast<const half2 *>(lut)[e]);
    }
    __device__ __forceinline__ float get(int r) const { return r == 0 ? __low2float(v) : __high2float(v); }
};

template <> struct MtpHalfVec<4> {
    half2 v0, v1;
    __device__ __forceinline__ void zero() { v0 = __float2half2_rn(0.0f); v1 = v0; }
    __device__ __forceinline__ void add_from(const void * lut, int e) {
        const uint2 raw = reinterpret_cast<const uint2 *>(lut)[e];
        half2 h0, h1;
        memcpy(&h0, &raw.x, sizeof(half2));
        memcpy(&h1, &raw.y, sizeof(half2));
        v0 = __hadd2(v0, h0);
        v1 = __hadd2(v1, h1);
    }
    __device__ __forceinline__ float get(int r) const {
        if (r == 0) return __low2float(v0);
        if (r == 1) return __high2float(v0);
        if (r == 2) return __low2float(v1);
        return __high2float(v1);
    }
};

template <> struct MtpHalfVec<8> {
    half2 v0, v1, v2, v3;
    __device__ __forceinline__ void zero() {
        v0 = __float2half2_rn(0.0f); v1 = v0; v2 = v0; v3 = v0;
    }
    __device__ __forceinline__ void add_from(const void * lut, int e) {
        const uint4 raw = reinterpret_cast<const uint4 *>(lut)[e];
        half2 h0, h1, h2, h3;
        memcpy(&h0, &raw.x, sizeof(half2));
        memcpy(&h1, &raw.y, sizeof(half2));
        memcpy(&h2, &raw.z, sizeof(half2));
        memcpy(&h3, &raw.w, sizeof(half2));
        v0 = __hadd2(v0, h0);
        v1 = __hadd2(v1, h1);
        v2 = __hadd2(v2, h2);
        v3 = __hadd2(v3, h3);
    }
    __device__ __forceinline__ float get(int r) const {
        switch (r) {
            case 0: return __low2float(v0);
            case 1: return __high2float(v0);
            case 2: return __low2float(v1);
            case 3: return __high2float(v1);
            case 4: return __low2float(v2);
            case 5: return __high2float(v2);
            case 6: return __low2float(v3);
            default: return __high2float(v3);
        }
    }
};

template <int kR, int kPerWave, int kFixedWords>
static __global__ __launch_bounds__(256, 2) void mtp_sign_fp16_interl_wavetop_kernel(
        const uint32_t * __restrict__ table,
        int V, int K, int n_waves, int V_pad,
        const float    * __restrict__ x,
        int rows,
        int32_t        * __restrict__ ids,
        int ld_ids) {
    constexpr int kThreads     = 256;
    constexpr int kWavesPerBlk = kThreads / WARP_SIZE;
    constexpr int kRowsPerThr  = MTP_ROWS_PER_WAVE / WARP_SIZE;
    constexpr int kRowsPerBlk  = kWavesPerBlk * MTP_ROWS_PER_WAVE;
    constexpr int kMaxLutHalfs = 128 * 128; // 32 KiB LDS -> 2 blocks/CU
    constexpr int kMaxSlice    = kMaxLutHalfs / 128 / kR;
    constexpr int kLutWords    = (kFixedWords > 0 && kFixedWords < kMaxSlice) ? kFixedWords : kMaxSlice;
    static_assert(kLutWords >= 1, "kLutWords >= 1");
    static_assert(kRowsPerThr % 4 == 0, "kRowsPerThr must be a multiple of 4 for uint4 loads");

    __shared__ __align__(16) half lut[kLutWords * 128 * kR];

    const int tid     = threadIdx.x;
    const int lane    = tid & (WARP_SIZE - 1);
    const int wave    = tid / WARP_SIZE;
    const int n_words = (kFixedWords > 0) ? kFixedWords : (K >> 5);

    // Reuse first floats of lut as scratch (<= 256 B <= sizeof(lut)) so total LDS stays <= 32 KiB
    float * s_wmax = reinterpret_cast<float *>(lut);
    float inv_max[kR];
    #pragma unroll
    for (int r = 0; r < kR; ++r) {
        const float * xp = x + (size_t)(r < rows ? r : 0) * K;
        float lm = 1e-8f;
        for (int c = tid; c < K; c += kThreads) {
            const float v = xp[c];
            if (isfinite(v)) {
                lm = fmaxf(lm, fabsf(v));
            }
        }
        #pragma unroll
        for (int off = WARP_SIZE / 2; off > 0; off >>= 1) {
            lm = fmaxf(lm, mtp_shfl_xor(lm, off));
        }
        if (lane == 0) {
            s_wmax[r * kWavesPerBlk + wave] = lm;
        }
    }
    __syncthreads();
    #pragma unroll
    for (int r = 0; r < kR; ++r) {
        float m = s_wmax[r * kWavesPerBlk];
        #pragma unroll
        for (int w = 1; w < kWavesPerBlk; ++w) {
            m = fmaxf(m, s_wmax[r * kWavesPerBlk + w]);
        }
        inv_max[r] = 1.0f / m;
    }
    __syncthreads();

    auto fill_lut = [&](int w0, int nw) {
        const int nEntries = nw * 128;
        for (int e = tid; e < nEntries; e += kThreads) {
            const int g  = e >> 4;
            const int v  = e & 15;
            const int c0 = (w0 * 8 + g) * 4;
            #pragma unroll
            for (int r = 0; r < kR; ++r) {
                const float * xp = x + (size_t)(r < rows ? r : 0) * K + c0;
                const float im = inv_max[r];
                const float x0 = isfinite(xp[0]) ? xp[0] * im : 0.0f;
                const float x1 = isfinite(xp[1]) ? xp[1] * im : 0.0f;
                const float x2 = isfinite(xp[2]) ? xp[2] * im : 0.0f;
                const float x3 = isfinite(xp[3]) ? xp[3] * im : 0.0f;
                float t = (v & 1) ? x0 : -x0;
                t +=      (v & 2) ? x1 : -x1;
                t +=      (v & 4) ? x2 : -x2;
                t +=      (v & 8) ? x3 : -x3;
                lut[e * kR + r] = __float2half(t);
            }
        }
    };

    const bool single_slice = (n_words <= kLutWords);
    if (single_slice) {
        fill_lut(0, n_words);
        __syncthreads();
    }

    const float * scale  = reinterpret_cast<const float *>(table + (size_t) n_words * V_pad);
    const int num_chunks = (V_pad + kRowsPerBlk - 1) / kRowsPerBlk;

    for (int chunk = blockIdx.x; chunk < num_chunks; chunk += gridDim.x) {
        const int  wave_global = chunk * kWavesPerBlk + wave;
        const bool wave_active = (wave_global < n_waves);
        const int  sbase       = wave_global * MTP_ROWS_PER_WAVE + lane * kRowsPerThr;

        MtpHalfVec<kR> acc[kRowsPerThr];
        if (wave_active) {
            #pragma unroll
            for (int u = 0; u < kRowsPerThr; ++u) {
                acc[u].zero();
            }
        }

        auto process_words = [&](int w0, int nw) {
            for (int w = 0; w < nw; ++w) {
                const size_t woff = (size_t)(w0 + w) * V_pad;
                const int lbase = w * 128;
                #pragma unroll
                for (int u = 0; u < kRowsPerThr; u += 4) {
                    const uint4 p4 = *reinterpret_cast<const uint4 *>(table + woff + sbase + u);
                    const uint32_t ws[4] = { p4.x, p4.y, p4.z, p4.w };
                    #pragma unroll
                    for (int s = 0; s < 4; ++s) {
                        const uint32_t word = ws[s];
                        #pragma unroll
                        for (int j = 0; j < 8; ++j) {
                            acc[u + s].add_from(lut, lbase + j * 16 + ((word >> (4 * j)) & 15u));
                        }
                    }
                }
            }
        };

        // Keep all 256 threads participating in multi-slice barriers and fill_lut()
        if (single_slice) {
            if (wave_active) {
                process_words(0, n_words);
            }
        } else {
            for (int w0 = 0; w0 < n_words; w0 += kLutWords) {
                const int nw = (w0 + kLutWords <= n_words) ? kLutWords : (n_words - w0);
                __syncthreads();
                fill_lut(w0, nw);
                __syncthreads();
                if (wave_active) {
                    process_words(w0, nw);
                }
            }
        }

        if (!wave_active) {
            continue;
        }

        float sc[kRowsPerThr];
        int orig[kRowsPerThr];
        #pragma unroll
        for (int u = 0; u < kRowsPerThr; ++u) {
            const int slot = sbase + u;
            orig[u] = (slot & 255) * n_waves + wave_global;
            sc[u]   = (orig[u] < V) ? scale[slot] : 0.0f;
        }

        #pragma unroll
        for (int r = 0; r < kR; ++r) {
            if (r >= rows) {
                break;
            }
            float vals[kRowsPerThr];
            int   cur_id[kRowsPerThr];
            #pragma unroll
            for (int u = 0; u < kRowsPerThr; ++u) {
                const float v = (orig[u] < V) ? sc[u] * acc[u].get(r) : -INFINITY;
                vals[u]   = isnan(v) ? -INFINITY : v;
                cur_id[u] = (orig[u] < V) ? orig[u] : 0x7fffffff;
            }

            #pragma unroll
            for (int round = 0; round < kPerWave; ++round) {
                float bv = vals[0];
                int   bi = cur_id[0];
                #pragma unroll
                for (int u = 1; u < kRowsPerThr; ++u) {
                    if (vals[u] > bv || (vals[u] == bv && cur_id[u] < bi)) {
                        bv = vals[u];
                        bi = cur_id[u];
                    }
                }
                #pragma unroll
                for (int off = WARP_SIZE / 2; off > 0; off >>= 1) {
                    const float ov = mtp_shfl_xor(bv, off);
                    const int   oi = mtp_shfl_xor(bi, off);
                    if (ov > bv || (ov == bv && oi < bi)) {
                        bv = ov;
                        bi = oi;
                    }
                }
                if (lane == 0) {
                    ids[(size_t) r * ld_ids + wave_global * kPerWave + round] = (bi < V) ? bi : wave_global;
                }
                if constexpr (kPerWave > 1) {
                    #pragma unroll
                    for (int u = 0; u < kRowsPerThr; ++u) {
                        if (cur_id[u] == bi) {
                            vals[u]   = -INFINITY;
                            cur_id[u] = 0x7fffffff;
                        }
                    }
                }
            }
        }
    }
}

template <int kR, int kPerWave>
static void dispatch_shortlist_words(
        cudaStream_t stream, int grid,
        const uint32_t * table, int V, int K, int n_waves, int V_pad,
        const float * x, int rows, int32_t * ids, int ld_ids) {
    const int n_words = K / 32;
    switch (n_words) {
        case 64:
            mtp_sign_fp16_interl_wavetop_kernel<kR, kPerWave, 64><<<grid, 256, 0, stream>>>(
                table, V, K, n_waves, V_pad, x, rows, ids, ld_ids);
            break;
        case 128:
            mtp_sign_fp16_interl_wavetop_kernel<kR, kPerWave, 128><<<grid, 256, 0, stream>>>(
                table, V, K, n_waves, V_pad, x, rows, ids, ld_ids);
            break;
        case 160:
            mtp_sign_fp16_interl_wavetop_kernel<kR, kPerWave, 160><<<grid, 256, 0, stream>>>(
                table, V, K, n_waves, V_pad, x, rows, ids, ld_ids);
            break;
        default:
            mtp_sign_fp16_interl_wavetop_kernel<kR, kPerWave, 0><<<grid, 256, 0, stream>>>(
                table, V, K, n_waves, V_pad, x, rows, ids, ld_ids);
            break;
    }
}

template <int kPerWave>
static void dispatch_shortlist_rows(
        cudaStream_t stream, int grid,
        const uint32_t * table, int V, int K, int n_waves, int V_pad,
        const float * x, int N, int32_t * ids, int ld_ids) {
    for (int q0 = 0; q0 < N; q0 += 8) {
        const int rows = std::min(8, N - q0);
        const float * xq = x + (size_t) q0 * K;
        int32_t * idsq   = ids + (size_t) q0 * ld_ids;
        if (rows == 1) {
            dispatch_shortlist_words<1, kPerWave>(stream, grid, table, V, K, n_waves, V_pad, xq, rows, idsq, ld_ids);
        } else if (rows == 2) {
            dispatch_shortlist_words<2, kPerWave>(stream, grid, table, V, K, n_waves, V_pad, xq, rows, idsq, ld_ids);
        } else if (rows <= 4) {
            dispatch_shortlist_words<4, kPerWave>(stream, grid, table, V, K, n_waves, V_pad, xq, rows, idsq, ld_ids);
        } else {
            dispatch_shortlist_words<8, kPerWave>(stream, grid, table, V, K, n_waves, V_pad, xq, rows, idsq, ld_ids);
        }
    }
}

bool ggml_cuda_internal_mtp_sign_shortlist_supported(const ggml_tensor * op) {
    const ggml_tensor * table = op->src[0];
    const ggml_tensor * x     = op->src[1];
    if (table == nullptr || x == nullptr) {
        return false;
    }
    if (table->type != GGML_TYPE_I32 || x->type != GGML_TYPE_F32 || op->type != GGML_TYPE_I32) {
        return false;
    }
    if (!ggml_is_contiguous(table) || !ggml_is_contiguous(x) || !ggml_is_contiguous(op)) {
        return false;
    }
    if (ggml_n_dims(table) != 2 || ggml_n_dims(x) > 2 || op->ne[2] != 1 || op->ne[3] != 1) {
        return false;
    }
    const int32_t V          = op->op_params[GGML_INTERNAL_OP_PARAMS + 0];
    const int32_t k_per_wave = op->op_params[GGML_INTERNAL_OP_PARAMS + 1];
    const int64_t K          = x->ne[0];
    const int64_t N          = x->ne[1];
    if (V < MTP_ROWS_PER_WAVE || V > INT32_MAX - MTP_ROWS_PER_WAVE) {
        return false;
    }
    if (K < 32 || K > MTP_MAX_K || (K % 32 != 0)) {
        return false;
    }
    if (N < 1 || N > 65535) {
        return false;
    }
    const int64_t n_waves = (V + MTP_ROWS_PER_WAVE - 1) / MTP_ROWS_PER_WAVE;
    return (k_per_wave == 1 || k_per_wave == 2) &&
           table->ne[0] == n_waves * MTP_ROWS_PER_WAVE &&
           table->ne[1] == (K / 32) + 1 &&
           op->ne[0] == n_waves * k_per_wave &&
           op->ne[1] == N;
}

void ggml_cuda_internal_mtp_sign_shortlist(ggml_backend_cuda_context & ctx, ggml_tensor * dst) {
    const ggml_tensor * table = dst->src[0];
    const ggml_tensor * x     = dst->src[1];
    const int V          = dst->op_params[GGML_INTERNAL_OP_PARAMS + 0];
    const int k_per_wave = dst->op_params[GGML_INTERNAL_OP_PARAMS + 1];
    const int K          = (int) x->ne[0];
    const int N          = (int) x->ne[1];
    const int n_waves    = (V + MTP_ROWS_PER_WAVE - 1) / MTP_ROWS_PER_WAVE;
    const int V_pad      = n_waves * MTP_ROWS_PER_WAVE;
    const int M          = n_waves * k_per_wave;

    const int nsm = ggml_cuda_info().devices[ctx.device].nsm;
    const int rows_per_blk = (256 / WARP_SIZE) * MTP_ROWS_PER_WAVE;
    const int n_blks = (V_pad + rows_per_blk - 1) / rows_per_blk;
    const int target = std::max(1, nsm * 2);
    const int per    = std::max(1, (n_blks + target - 1) / target);
    const int grid   = (n_blks + per - 1) / per;

    if (k_per_wave == 1) {
        dispatch_shortlist_rows<1>(ctx.stream(), grid, (const uint32_t *) table->data,
                                   V, K, n_waves, V_pad, (const float *) x->data, N,
                                   (int32_t *) dst->data, M);
    } else {
        dispatch_shortlist_rows<2>(ctx.stream(), grid, (const uint32_t *) table->data,
                                   V, K, n_waves, V_pad, (const float *) x->data, N,
                                   (int32_t *) dst->data, M);
    }
}

// ----------------------------------------------------------------------------
// Op 3: mtp_gather_gemv (canonical + GCN-repacked Q6_K / Q8_0)
// ----------------------------------------------------------------------------
static __global__ __launch_bounds__(256) void mtp_gather_gemv_q6_K_kernel(
        const block_q6_K * __restrict__ W, int K,
        const int32_t    * __restrict__ rows, int M,
        const float      * __restrict__ X,
        float            * __restrict__ Y) {
    const int  lane   = threadIdx.x & (WARP_SIZE - 1);
    const int  j      = blockIdx.x * (blockDim.x / WARP_SIZE) + (threadIdx.x / WARP_SIZE);
    const bool active = (j < M);
    const int  q      = blockIdx.y;

    float acc = 0.0f;
    if (active) {
        const int row = rows[(size_t) q * M + j];
        const float * xq = X + (size_t) q * K;
        const int nb = K / QK_K;
        const block_q6_K * wrow = W + (size_t) row * nb;

        if constexpr (WARP_SIZE == 32) {
            for (int b = 0; b < nb; ++b) {
                const block_q6_K & blk = wrow[b];
                const float d = __half2float(blk.d);
                const int base_k = b * QK_K;
                #pragma unroll
                for (int half_n = 0; half_n < 2; ++half_n) {
                    const uint8_t * ql = blk.ql + half_n * 64;
                    const uint8_t * qh = blk.qh + half_n * 32;
                    const int8_t  * sc = blk.scales + half_n * 8;
                    const int l  = lane;
                    const int is = l >> 4;
                    const int q1 = (int)((ql[l] & 0xF) | (((qh[l] >> 0) & 3) << 4)) - 32;
                    const int q2 = (int)((ql[l + 32] & 0xF) | (((qh[l] >> 2) & 3) << 4)) - 32;
                    const int q3 = (int)((ql[l] >> 4) | (((qh[l] >> 4) & 3) << 4)) - 32;
                    const int q4 = (int)((ql[l + 32] >> 4) | (((qh[l] >> 6) & 3) << 4)) - 32;
                    const int k0 = base_k + half_n * 128 + l;
                    float s = (float)(sc[is + 0] * q1) * xq[k0 +  0]
                            + (float)(sc[is + 2] * q2) * xq[k0 + 32]
                            + (float)(sc[is + 4] * q3) * xq[k0 + 64]
                            + (float)(sc[is + 6] * q4) * xq[k0 + 96];
                    acc = fmaf(d, s, acc);
                }
            }
        } else {
            const int half_n = lane >> 5;
            const int l      = lane & 31;
            const int is     = l >> 4;
            for (int b = 0; b < nb; ++b) {
                const block_q6_K & blk = wrow[b];
                const float d = __half2float(blk.d);
                const uint8_t * ql = blk.ql + half_n * 64;
                const uint8_t * qh = blk.qh + half_n * 32;
                const int8_t  * sc = blk.scales + half_n * 8;
                const int q1 = (int)((ql[l] & 0xF) | (((qh[l] >> 0) & 3) << 4)) - 32;
                const int q2 = (int)((ql[l + 32] & 0xF) | (((qh[l] >> 2) & 3) << 4)) - 32;
                const int q3 = (int)((ql[l] >> 4) | (((qh[l] >> 4) & 3) << 4)) - 32;
                const int q4 = (int)((ql[l + 32] >> 4) | (((qh[l] >> 6) & 3) << 4)) - 32;
                const int k0 = b * QK_K + half_n * 128 + l;
                float s = (float)(sc[is + 0] * q1) * xq[k0 +  0]
                        + (float)(sc[is + 2] * q2) * xq[k0 + 32]
                        + (float)(sc[is + 4] * q3) * xq[k0 + 64]
                        + (float)(sc[is + 6] * q4) * xq[k0 + 96];
                acc = fmaf(d, s, acc);
            }
        }
    }
    #pragma unroll
    for (int off = WARP_SIZE / 2; off > 0; off >>= 1) {
        acc += mtp_shfl_xor(acc, off);
    }
    if (active && lane == 0) {
        Y[(size_t) q * M + j] = acc;
    }
}

// GCN-repacked Q6_K gathered GEMV: each lane processes 1 sub-block (32 contiguous weights) per stride
static __global__ __launch_bounds__(256) void mtp_gather_gemv_q6_K_repacked_kernel(
        const uint8_t * __restrict__ base, int K, int V,
        const int32_t * __restrict__ rows, int M,
        const float   * __restrict__ X,
        float         * __restrict__ Y) {
    const int  lane   = threadIdx.x & (WARP_SIZE - 1);
    const int  j      = blockIdx.x * (blockDim.x / WARP_SIZE) + (threadIdx.x / WARP_SIZE);
    const bool active = (j < M);
    const int  q      = blockIdx.y;

    float acc = 0.0f;
    if (active) {
        const int row = rows[(size_t) q * M + j];
        const float * xq = X + (size_t) q * K;

        const int n_sub      = K >> 5;
        const int n_blocks   = K / QK_K;
        const int64_t nsp    = mtp_repack_nsp(K);
        const size_t nib_len = (size_t) V * nsp * 16;
        const size_t h2_len  = (size_t) V * nsp * 8;
        const size_t sm_len  = (size_t) V * nsp * 2;
        const half * d_row   = reinterpret_cast<const half *>(base + nib_len + h2_len + sm_len) + (size_t) row * n_blocks;

        for (int gsb = lane; gsb < n_sub; gsb += WARP_SIZE) {
            const float d = __half2float(d_row[gsb >> 3]);
            const int8_t * sm = reinterpret_cast<const int8_t *>(base + nib_len + h2_len) + ((size_t) row * nsp + gsb) * 2;
            const float sc0 = (float) sm[0];
            const float sc1 = (float) sm[1];
            const uint8_t * nib = base + ((size_t) row * nsp + gsb) * 16;
            const uint8_t * h2  = base + nib_len + ((size_t) row * nsp + gsb) * 8;
            const float * xb    = xq + gsb * 32;

            float s0 = 0.0f, s1 = 0.0f;
            #pragma unroll
            for (int j4 = 0; j4 < 4; ++j4) {
                const uint8_t h_lo = h2[2 * j4];
                const uint8_t h_hi = h2[2 * j4 + 1];
                #pragma unroll
                for (int bb = 0; bb < 4; ++bb) {
                    const int i = j4 * 4 + bb;
                    const uint8_t nb_byte = nib[i];
                    const int q0 = (int)((nb_byte & 0x0Fu) | (((h_lo >> (2 * bb)) & 3u) << 4)) - 32;
                    const int q1 = (int)((nb_byte >> 4)    | (((h_hi >> (2 * bb)) & 3u) << 4)) - 32;
                    s0 = fmaf((float) q0, xb[i],      s0);
                    s1 = fmaf((float) q1, xb[16 + i], s1);
                }
            }
            acc = fmaf(d, fmaf(sc0, s0, sc1 * s1), acc);
        }
    }
    #pragma unroll
    for (int off = WARP_SIZE / 2; off > 0; off >>= 1) {
        acc += mtp_shfl_xor(acc, off);
    }
    if (active && lane == 0) {
        Y[(size_t) q * M + j] = acc;
    }
}

static __global__ __launch_bounds__(256) void mtp_gather_gemv_q8_0_kernel(
        const block_q8_0 * __restrict__ W, int K,
        const int32_t    * __restrict__ rows, int M,
        const float      * __restrict__ X,
        float            * __restrict__ Y) {
    const int  lane   = threadIdx.x & (WARP_SIZE - 1);
    const int  j      = blockIdx.x * (blockDim.x / WARP_SIZE) + (threadIdx.x / WARP_SIZE);
    const bool active = (j < M);
    const int  q      = blockIdx.y;

    float acc = 0.0f;
    if (active) {
        const int row = rows[(size_t) q * M + j];
        const float * xq = X + (size_t) q * K;
        const int nb = K / QK8_0;
        const block_q8_0 * wrow = W + (size_t) row * nb;

        for (int b = lane; b < nb; b += WARP_SIZE) {
            const block_q8_0 & blk = wrow[b];
            const float d = __half2float(blk.d);
            const float * xb = xq + b * QK8_0;
            float s = 0.0f;
            #pragma unroll
            for (int i = 0; i < QK8_0; ++i) {
                s = fmaf((float) blk.qs[i], xb[i], s);
            }
            acc = fmaf(d, s, acc);
        }
    }
    #pragma unroll
    for (int off = WARP_SIZE / 2; off > 0; off >>= 1) {
        acc += mtp_shfl_xor(acc, off);
    }
    if (active && lane == 0) {
        Y[(size_t) q * M + j] = acc;
    }
}

static __global__ __launch_bounds__(256) void mtp_gather_gemv_q8_0_repacked_kernel(
        const uint8_t * __restrict__ base, int K, int V,
        const int32_t * __restrict__ rows, int M,
        const float   * __restrict__ X,
        float         * __restrict__ Y) {
    const int  lane   = threadIdx.x & (WARP_SIZE - 1);
    const int  j      = blockIdx.x * (blockDim.x / WARP_SIZE) + (threadIdx.x / WARP_SIZE);
    const bool active = (j < M);
    const int  q      = blockIdx.y;

    float acc = 0.0f;
    if (active) {
        const int row = rows[(size_t) q * M + j];
        const float * xq = X + (size_t) q * K;

        const int n_sub     = K >> 5;
        const int64_t nsp   = mtp_repack_nsp(K);
        const size_t qs_len = (size_t) V * nsp * 32;
        const half * d_row  = reinterpret_cast<const half *>(base + qs_len) + (size_t) row * nsp;

        for (int gsb = lane; gsb < n_sub; gsb += WARP_SIZE) {
            const float d = __half2float(d_row[gsb]);
            const int8_t * qs = reinterpret_cast<const int8_t *>(base) + ((size_t) row * nsp + gsb) * 32;
            const float * xb  = xq + gsb * 32;
            float s = 0.0f;
            #pragma unroll
            for (int i = 0; i < 32; ++i) {
                s = fmaf((float) qs[i], xb[i], s);
            }
            acc = fmaf(d, s, acc);
        }
    }
    #pragma unroll
    for (int off = WARP_SIZE / 2; off > 0; off >>= 1) {
        acc += mtp_shfl_xor(acc, off);
    }
    if (active && lane == 0) {
        Y[(size_t) q * M + j] = acc;
    }
}

bool ggml_cuda_internal_mtp_gather_gemv_supported(const ggml_tensor * op) {
    const ggml_tensor * w   = op->src[0];
    const ggml_tensor * x   = op->src[1];
    const ggml_tensor * ids = op->src[2];
    if (w == nullptr || x == nullptr || ids == nullptr) {
        return false;
    }
    if (w->type != GGML_TYPE_Q6_K && w->type != GGML_TYPE_Q8_0) {
        return false;
    }
    if (x->type != GGML_TYPE_F32 || ids->type != GGML_TYPE_I32 || op->type != GGML_TYPE_F32) {
        return false;
    }
    if (w->view_src != nullptr || !ggml_is_contiguous(w) || !ggml_is_contiguous(x) ||
        !ggml_is_contiguous(ids) || !ggml_is_contiguous(op)) {
        return false;
    }
    if (ggml_n_dims(w) != 2 || ggml_n_dims(x) > 2 || ggml_n_dims(ids) > 2 ||
        op->ne[2] != 1 || op->ne[3] != 1) {
        return false;
    }
    const int64_t K = w->ne[0];
    const int64_t V = w->ne[1];
    const int64_t M = ids->ne[0];
    const int64_t N = ids->ne[1];
    if (K < 32 || (K % 32 != 0) || (w->type == GGML_TYPE_Q6_K && (K % QK_K != 0))) {
        return false;
    }
    if (V < 1 || M < 1 || N < 1 || N > 65535) {
        return false;
    }
    return x->ne[0] == K && x->ne[1] == N && op->ne[0] == M && op->ne[1] == N;
}

void ggml_cuda_internal_mtp_gather_gemv(ggml_backend_cuda_context & ctx, ggml_tensor * dst) {
    const ggml_tensor * w   = dst->src[0];
    const ggml_tensor * x   = dst->src[1];
    const ggml_tensor * ids = dst->src[2];
    const int K = (int) w->ne[0];
    const int V = (int) w->ne[1];
    const int M = (int) ids->ne[0];
    const int N = (int) ids->ne[1];
    const int rows_per_blk = 256 / WARP_SIZE;
    const dim3 grid((M + rows_per_blk - 1) / rows_per_blk, N);
    const bool is_repacked = w->buffer != nullptr && ggml_backend_buft_is_cuda_repack(ggml_backend_buffer_get_type(w->buffer));

    if (w->type == GGML_TYPE_Q6_K) {
        if (is_repacked) {
            mtp_gather_gemv_q6_K_repacked_kernel<<<grid, 256, 0, ctx.stream()>>>(
                (const uint8_t *) w->data, K, V, (const int32_t *) ids->data, M,
                (const float *) x->data, (float *) dst->data);
        } else {
            mtp_gather_gemv_q6_K_kernel<<<grid, 256, 0, ctx.stream()>>>(
                (const block_q6_K *) w->data, K, (const int32_t *) ids->data, M,
                (const float *) x->data, (float *) dst->data);
        }
    } else {
        if (is_repacked) {
            mtp_gather_gemv_q8_0_repacked_kernel<<<grid, 256, 0, ctx.stream()>>>(
                (const uint8_t *) w->data, K, V, (const int32_t *) ids->data, M,
                (const float *) x->data, (float *) dst->data);
        } else {
            mtp_gather_gemv_q8_0_kernel<<<grid, 256, 0, ctx.stream()>>>(
                (const block_q8_0 *) w->data, K, (const int32_t *) ids->data, M,
                (const float *) x->data, (float *) dst->data);
        }
    }
}

// ----------------------------------------------------------------------------
// Op 4: mtp_shortlist_topk
// ----------------------------------------------------------------------------
static __global__ __launch_bounds__(1024) void mtp_shortlist_topk_kernel(
        const float   * __restrict__ logits,
        const int32_t * __restrict__ ids,
        int M, int k_top,
        float         * __restrict__ out_packed) {
    constexpr int kThreads  = 1024;
    constexpr int kNumWaves = kThreads / WARP_SIZE;
    __shared__ float s_v[kNumWaves];
    __shared__ int   s_i[kNumWaves];
    __shared__ int   s_pick;
    __shared__ int   s_chosen[64];

    const int q = blockIdx.x;
    logits     += (size_t) q * M;
    ids        += (size_t) q * M;
    out_packed += (size_t) q * (2 * k_top);

    const int tid  = threadIdx.x;
    const int lane = tid & (WARP_SIZE - 1);
    const int wave = tid / WARP_SIZE;

    if (M <= 2 * kThreads) {
        float v0 = (tid < M) ? logits[tid] : -INFINITY;
        int   i0 = (tid < M) ? tid : 0x7fffffff;
        float v1 = (tid + kThreads < M) ? logits[tid + kThreads] : -INFINITY;
        int   i1 = (tid + kThreads < M) ? (tid + kThreads) : 0x7fffffff;
        if (isnan(v0)) v0 = -INFINITY;
        if (isnan(v1)) v1 = -INFINITY;

        for (int r = 0; r < k_top; ++r) {
            float bv = v0;
            int   bi = i0;
            if (v1 > bv || (v1 == bv && i1 < bi)) {
                bv = v1;
                bi = i1;
            }
            #pragma unroll
            for (int off = WARP_SIZE / 2; off > 0; off >>= 1) {
                const float ov = mtp_shfl_xor(bv, off);
                const int   oi = mtp_shfl_xor(bi, off);
                if (ov > bv || (ov == bv && oi < bi)) {
                    bv = ov;
                    bi = oi;
                }
            }
            if (lane == 0) {
                s_v[wave] = bv;
                s_i[wave] = bi;
            }
            __syncthreads();
            if (wave == 0) {
                float wv = (lane < kNumWaves) ? s_v[lane] : -INFINITY;
                int   wi = (lane < kNumWaves) ? s_i[lane] : 0x7fffffff;
                #pragma unroll
                for (int off = kNumWaves / 2; off > 0; off >>= 1) {
                    const float ov = mtp_shfl_xor(wv, off);
                    const int   oi = mtp_shfl_xor(wi, off);
                    if (ov > wv || (ov == wv && oi < wi)) {
                        wv = ov;
                        wi = oi;
                    }
                }
                if (lane == 0) {
                    s_pick = wi;
                    out_packed[r] = wv;
                    const int32_t tok = (wi < M) ? ids[wi] : 0;
                    out_packed[k_top + r] = __int_as_float(tok);
                }
            }
            __syncthreads();
            const int pick = s_pick;
            if (i0 == pick) { v0 = -INFINITY; i0 = 0x7fffffff; }
            if (i1 == pick) { v1 = -INFINITY; i1 = 0x7fffffff; }
        }
    } else {
        for (int r = 0; r < k_top; ++r) {
            float bv = -INFINITY;
            int   bi = 0x7fffffff;
            for (int i = tid; i < M; i += kThreads) {
                bool used = false;
                for (int p = 0; p < r; ++p) {
                    if (s_chosen[p] == i) {
                        used = true;
                        break;
                    }
                }
                if (used) continue;
                float v = logits[i];
                if (isnan(v)) v = -INFINITY;
                if (v > bv || (v == bv && i < bi)) {
                    bv = v;
                    bi = i;
                }
            }
            #pragma unroll
            for (int off = WARP_SIZE / 2; off > 0; off >>= 1) {
                const float ov = mtp_shfl_xor(bv, off);
                const int   oi = mtp_shfl_xor(bi, off);
                if (ov > bv || (ov == bv && oi < bi)) {
                    bv = ov;
                    bi = oi;
                }
            }
            if (lane == 0) {
                s_v[wave] = bv;
                s_i[wave] = bi;
            }
            __syncthreads();
            if (wave == 0) {
                float wv = (lane < kNumWaves) ? s_v[lane] : -INFINITY;
                int   wi = (lane < kNumWaves) ? s_i[lane] : 0x7fffffff;
                #pragma unroll
                for (int off = kNumWaves / 2; off > 0; off >>= 1) {
                    const float ov = mtp_shfl_xor(wv, off);
                    const int   oi = mtp_shfl_xor(wi, off);
                    if (ov > wv || (ov == wv && oi < wi)) {
                        wv = ov;
                        wi = oi;
                    }
                }
                if (lane == 0) {
                    s_chosen[r] = wi;
                    out_packed[r] = wv;
                    const int32_t tok = (wi < M) ? ids[wi] : 0;
                    out_packed[k_top + r] = __int_as_float(tok);
                }
            }
            __syncthreads();
        }
    }
}

bool ggml_cuda_internal_mtp_shortlist_topk_supported(const ggml_tensor * op) {
    const ggml_tensor * logits = op->src[0];
    const ggml_tensor * ids    = op->src[1];
    if (logits == nullptr || ids == nullptr) {
        return false;
    }
    if (ggml_n_dims(logits) > 2 || ggml_n_dims(ids) > 2 || op->ne[2] != 1 || op->ne[3] != 1) {
        return false;
    }
    const int32_t k_top = op->op_params[GGML_INTERNAL_OP_PARAMS + 0];
    return logits->type == GGML_TYPE_F32 && ids->type == GGML_TYPE_I32 && op->type == GGML_TYPE_F32 &&
           ggml_is_contiguous(logits) && ggml_is_contiguous(ids) && ggml_is_contiguous(op) &&
           logits->ne[0] == ids->ne[0] && logits->ne[1] == ids->ne[1] &&
           k_top >= 1 && k_top <= 64 &&
           logits->ne[0] >= k_top && logits->ne[1] >= 1 && logits->ne[1] <= 65535 &&
           op->ne[0] == 2 * k_top && op->ne[1] == logits->ne[1];
}

void ggml_cuda_internal_mtp_shortlist_topk(ggml_backend_cuda_context & ctx, ggml_tensor * dst) {
    const ggml_tensor * logits = dst->src[0];
    const ggml_tensor * ids    = dst->src[1];
    const int M     = (int) logits->ne[0];
    const int N     = (int) logits->ne[1];
    const int k_top = dst->op_params[GGML_INTERNAL_OP_PARAMS + 0];

    mtp_shortlist_topk_kernel<<<N, 1024, 0, ctx.stream()>>>(
        (const float *) logits->data, (const int32_t *) ids->data, M, k_top, (float *) dst->data);
}

// ----------------------------------------------------------------------------
// Op 5: mtp_unpack_topk_ids
// ----------------------------------------------------------------------------
static __global__ void mtp_unpack_topk_ids_kernel(
        const int32_t * __restrict__ packed_i32,
        int k_top, int N,
        int32_t * __restrict__ out_ids) {
    const size_t idx = (size_t) blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= (size_t) k_top * (size_t) N) {
        return;
    }
    const size_t q = idx / (size_t) k_top;
    const size_t r = idx % (size_t) k_top;
    out_ids[idx] = packed_i32[q * (size_t)(2 * k_top) + (size_t) k_top + r];
}

bool ggml_cuda_internal_mtp_unpack_topk_ids_supported(const ggml_tensor * op) {
    const ggml_tensor * packed = op->src[0];
    if (packed == nullptr) {
        return false;
    }
    if (ggml_n_dims(packed) > 2 || op->ne[2] != 1 || op->ne[3] != 1) {
        return false;
    }
    return packed->type == GGML_TYPE_F32 && op->type == GGML_TYPE_I32 &&
           ggml_is_contiguous(packed) && ggml_is_contiguous(op) &&
           op->ne[0] >= 1 && op->ne[1] >= 1 && op->ne[0] * op->ne[1] <= INT32_MAX &&
           packed->ne[0] == 2 * op->ne[0] && packed->ne[1] == op->ne[1];
}

void ggml_cuda_internal_mtp_unpack_topk_ids(ggml_backend_cuda_context & ctx, ggml_tensor * dst) {
    const ggml_tensor * packed = dst->src[0];
    const int k_top  = (int) dst->ne[0];
    const int N      = (int) dst->ne[1];
    const int total  = k_top * N;
    const int blocks = (total + 127) / 128;

    mtp_unpack_topk_ids_kernel<<<blocks, 128, 0, ctx.stream()>>>(
        (const int32_t *) packed->data, k_top, N, (int32_t *) dst->data);
}
