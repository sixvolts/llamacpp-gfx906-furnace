#include "mtp-shortlist.cuh"
#include "repack-gcn.cuh"

#include <algorithm>
#include <climits>
#include <cmath>
#include <cstdint>
#include <cstring>

// ============================================================================
// Draft LM-Head 1-bit Sign-Shortlist + Exact Stage-2 Rerank
// (Q4_K / Q6_K / Q8_0, canonical & GCN-repacked)
//
// Table layout (mtp_sign_table):
//   GGML_TYPE_I32, ne[0] = V_pad, ne[1] = n_words + 1
//   where n_waves = (V + 255) / 256, V_pad = n_waves * 256, n_words = K / 32.
//   Slot s = wave * 256 + local  <->  original vocab row = local * n_waves + wave.
//   Words 0..n_words-1 store 1-bit signs (>= 0) word-major: table[w * V_pad + s].
//   Word n_words stores float scale = mean(|W[orig_row, 0..K-1]|) bitcast to I32.
// ============================================================================

static constexpr int MTP_ROWS_PER_WAVE = 256;
static constexpr int MTP_MAX_WORDS     = 256; // K <= 8192
static constexpr int MTP_MAX_K         = MTP_MAX_WORDS * 32;

#if defined(GGML_USE_HIP) && (defined(__GFX8__) || defined(__GFX9__))
static constexpr int MTP_DEV_WARP_SIZE = 64;
#else
static constexpr int MTP_DEV_WARP_SIZE = 32;
#endif

static __host__ __device__ inline int64_t mtp_repack_nsp(const int64_t K) {
    const int64_t n_sub = K / 32;
    return (n_sub & (n_sub - 1)) == 0 ? n_sub + 1 : n_sub;
}

static __host__ __device__ inline size_t mtp_repack_align4(const size_t n) {
    return (n + 3u) & ~(size_t) 3u;
}

template <typename T>
__device__ __forceinline__ T mtp_shfl_xor(T val, int off) {
#if defined(GGML_USE_HIP)
    return __shfl_xor(val, off, MTP_DEV_WARP_SIZE);
#else
    return __shfl_xor_sync(0xffffffffu, val, off, 32);
#endif
}

__device__ __forceinline__ void mtp_get_scale_min_k4(int j, const uint8_t * q, uint8_t & d, uint8_t & m) {
    if (j < 4) {
        d = q[j] & 63;
        m = q[j + 4] & 63;
    } else {
        d = (q[j + 4] & 0x0F) | ((q[j - 4] >> 6) << 4);
        m = (q[j + 4] >>   4) | ((q[j    ] >> 6) << 4);
    }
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

// ============================================================================
// Orthogonal Randomized Fast Walsh-Hadamard Rotation (Q^T Q = I)
//   - Stateless SplitMix32 Rademacher signs (d1, d2) -> 0 bytes VRAM
//   - In-place block-FWHT in LDS (K <= 8192 -> <= 32 KiB LDS)
//   - Non-power-of-2 even K (e.g. 2304 = 9*256): 2-round FWHT with exact
//     in-place involution P(b, i) = ((i - b) mod n_blks, i) so every block
//     exchanges coordinates uniformly across all blocks with zero extra buffer.
// ============================================================================
static constexpr uint32_t MTP_HAD_SEED1 = 0x504F5053u; // "POPS"
static constexpr uint32_t MTP_HAD_SEED2 = 0x49455645u; // "IEVE"

static __host__ __device__ __forceinline__ float mtp_hadamard_sign(int idx, uint32_t seed) {
    uint32_t z = ((uint32_t) idx ^ seed) + 0x9E3779B9u;
    z = (z ^ (z >> 16)) * 0x85EBCA6Bu;
    z = (z ^ (z >> 13)) * 0xC2B2AE35u;
    z = z ^ (z >> 16);
    return (z & 1u) ? 1.0f : -1.0f;
}

static __device__ __forceinline__ void mtp_fwht_blocks_lds(
        float * s_v, int K, int block, int tid) {
    const int lane       = tid & (MTP_DEV_WARP_SIZE - 1);
    const int wave       = tid / MTP_DEV_WARP_SIZE;
    const int h_warp_lim = (block < MTP_DEV_WARP_SIZE) ? block : MTP_DEV_WARP_SIZE;
    const float inv_sqrt = 1.0f / sqrtf((float) block);
    const bool scale_in_warp = (block <= MTP_DEV_WARP_SIZE);

    // Early FWHT butterfly stages (h < min(block, warp_size)) entirely in registers via warp shuffle
    for (int base = wave * MTP_DEV_WARP_SIZE; base < K; base += 256) {
        const int idx = base + lane;
        float v = (idx < K) ? s_v[idx] : 0.0f;
        #pragma unroll
        for (int h = 1; h < MTP_DEV_WARP_SIZE; h <<= 1) {
            if (h < h_warp_lim) {
                const float peer = mtp_shfl_xor(v, h);
                v = ((lane & h) == 0) ? (v + peer) : (peer - v);
            }
        }
        if (idx < K) {
            s_v[idx] = scale_in_warp ? (v * inv_sqrt) : v;
        }
    }
    __syncthreads();

    // Remaining inter-warp stages in LDS with 1/sqrt(block) fused into the final butterfly
    const int n_pairs = K >> 1;
    const int h_last  = block >> 1;
    for (int h = MTP_DEV_WARP_SIZE; h < block; h <<= 1) {
        const int mask = h - 1;
        const bool last_stage = (h == h_last);
        for (int p = tid; p < n_pairs; p += 256) {
            const int i0 = ((p & ~mask) << 1) | (p & mask);
            const int i1 = i0 | h;
            const float a = s_v[i0];
            const float b = s_v[i1];
            if (last_stage) {
                s_v[i0] = (a + b) * inv_sqrt;
                s_v[i1] = (a - b) * inv_sqrt;
            } else {
                s_v[i0] = a + b;
                s_v[i1] = a - b;
            }
        }
        __syncthreads();
    }
}

// Applies exact orthogonal Q in-place on s_v[0..K-1] (blockDim.x == 256).
// Overflow-safe across full finite FP32 range via exact power-of-2 ldexpf(1.0f, +/-80);
// non-finite entries sanitized to 0. When restore_scale == false, leaves s_v scaled by sd
// (scale-invariant callers like bit-slicing avoid an extra pass and stay in normal FP32 range).
static __device__ __forceinline__ void mtp_fwht_lds_inplace(
        float * s_v, float * s_red, int K, int tid, bool restore_scale = true) {
    constexpr int kWavesPerBlk = 256 / MTP_DEV_WARP_SIZE;
    const int lane = tid & (MTP_DEV_WARP_SIZE - 1);
    const int wave = tid / MTP_DEV_WARP_SIZE;

    // 1. Check magnitude for overflow/underflow guard (sd=1.0f for all normal inputs)
    float ma = 0.0f;
    for (int c = tid; c < K; c += 256) {
        const float v = s_v[c];
        if (isfinite(v)) {
            ma = fmaxf(ma, fabsf(v));
        }
    }
    #pragma unroll
    for (int off = MTP_DEV_WARP_SIZE / 2; off > 0; off >>= 1) {
        ma = fmaxf(ma, mtp_shfl_xor(ma, off));
    }
    if (lane == 0) {
        s_red[wave] = ma;
    }
    __syncthreads();
    float max_abs = 0.0f;
    #pragma unroll
    for (int w = 0; w < kWavesPerBlk; ++w) {
        max_abs = fmaxf(max_abs, s_red[w]);
    }
    __syncthreads();

    if (!(max_abs > 0.0f)) {
        for (int c = tid; c < K; c += 256) {
            s_v[c] = 0.0f;
        }
        __syncthreads();
        return;
    }

    const float sd     = (max_abs > 1e16f) ? ldexpf(1.0f, -80) : ((max_abs < 1e-16f) ? ldexpf(1.0f,  80) : 1.0f);
    const float inv_sd = (max_abs > 1e16f) ? ldexpf(1.0f,  80) : ((max_abs < 1e-16f) ? ldexpf(1.0f, -80) : 1.0f);

    // 2. Sanitize non-finite entries & apply D1 (and exact power-of-2 magnitude guard if needed)
    for (int c = tid; c < K; c += 256) {
        const float v = s_v[c];
        s_v[c] = isfinite(v) ? ((v * sd) * mtp_hadamard_sign(c, MTP_HAD_SEED1)) : 0.0f;
    }
    __syncthreads();

    // 3. Round 1 block-FWHT
    const int block    = (int)((uint32_t) K & (uint32_t)(-(uint32_t) K));
    const int log2_blk = __ffs(block) - 1;
    const int n_blks   = K >> log2_blk;

    mtp_fwht_blocks_lds(s_v, K, block, tid);

    // 4. For non-power-of-2 K: fused in-place involution P + D2 + Round 2 block-FWHT
    if (n_blks > 1) {
        const int blk_mask = block - 1;
        for (int c = tid; c < K; c += 256) {
            const int b = c >> log2_blk;
            const int i = c & blk_mask;
            int r = (i % n_blks) - b;
            const int b2 = (r < 0) ? (r + n_blks) : r;
            if (b < b2) {
                const int c2 = (b2 << log2_blk) | i;
                const float v0 = s_v[c];
                const float v1 = s_v[c2];
                s_v[c]  = v1 * mtp_hadamard_sign(c,  MTP_HAD_SEED2);
                s_v[c2] = v0 * mtp_hadamard_sign(c2, MTP_HAD_SEED2);
            } else if (b == b2) {
                s_v[c] *= mtp_hadamard_sign(c, MTP_HAD_SEED2);
            }
        }
        __syncthreads();
        mtp_fwht_blocks_lds(s_v, K, block, tid);
    }

    if (restore_scale && inv_sd != 1.0f) {
        for (int c = tid; c < K; c += 256) {
            s_v[c] *= inv_sd;
        }
        __syncthreads();
    }
}

// Fused Hadamard rotation + RMS + kActBits-bit symmetric-odd bit-slicing into compact ~xb planes.
// Output layout: out_nxb[((r * n_words + w) * kActBits) + p], <= 192 KiB for rot_tile=64, K<=8192.
// Clip widths under Hadamard (Gaussianized coordinates): 2.40*sigma for 3b, 1.96*sigma for 2b, sign for 1b.
template <int kActBits>
static __global__ __launch_bounds__(256, 2) void mtp_prep_hadamard_nxb_kernel(
        const float * __restrict__ x_in,
        uint32_t    * __restrict__ out_nxb,
        int K, int N) {
    static_assert(kActBits >= 1 && kActBits <= 3, "kActBits must be 1, 2, or 3");
    constexpr int kWavesPerBlk = 256 / MTP_DEV_WARP_SIZE;
    extern __shared__ float s_x[];
    __shared__ float s_red[kWavesPerBlk];
    const int tid     = threadIdx.x;
    const int lane    = tid & (MTP_DEV_WARP_SIZE - 1);
    const int wave    = tid / MTP_DEV_WARP_SIZE;
    const int n_words = K >> 5;

    for (int r = blockIdx.x; r < N; r += gridDim.x) {
        const float * src = x_in + (size_t) r * K;
        for (int c = tid; c < K; c += 256) {
            s_x[c] = src[c];
        }
        __syncthreads();

        // Keep sd-scaled s_x in LDS (no inv_sd pass needed; bit-slicing is scale-invariant)
        mtp_fwht_lds_inplace(s_x, s_red, K, tid, /*restore_scale=*/false);

        float inv_clip = 0.0f;
        if constexpr (kActBits > 1) {
            float ss = 0.0f;
            for (int c = tid; c < K; c += 256) {
                const float v = s_x[c];
                ss = fmaf(v, v, ss);
            }
            #pragma unroll
            for (int off = MTP_DEV_WARP_SIZE / 2; off > 0; off >>= 1) {
                ss += mtp_shfl_xor(ss, off);
            }
            if (lane == 0) {
                s_red[wave] = ss;
            }
            __syncthreads();
            float tot_ss = 0.0f;
            #pragma unroll
            for (int w = 0; w < kWavesPerBlk; ++w) {
                tot_ss += s_red[w];
            }
            if (isfinite(tot_ss) && tot_ss > 0.0f) {
                const float rms = sqrtf(fmaxf(tot_ss / (float) K, 1e-37f));
                constexpr float kHalfLevels = (kActBits == 3) ? 4.0f : 2.0f;
                constexpr float kClipSigma  = (kActBits == 3) ? 2.40f : 1.96f;
                inv_clip = kHalfLevels / (kClipSigma * rms);
            }
        }

        for (int w = tid; w < n_words; w += 256) {
            const float * xp = s_x + (w << 5);
            uint32_t planes[kActBits];
            #pragma unroll
            for (int p = 0; p < kActBits; ++p) {
                planes[p] = 0u;
            }
            #pragma unroll
            for (int i = 0; i < 32; ++i) {
                const uint32_t bit = 1u << i;
                if constexpr (kActBits == 1) {
                    if (xp[i] >= 0.0f) {
                        planes[0] |= bit;
                    }
                } else {
                    constexpr float kHalfLevels = (kActBits == 3) ? 4.0f : 2.0f;
                    constexpr int   kMaxBin     = (1 << kActBits) - 1;
                    int k = (int) floorf(xp[i] * inv_clip + kHalfLevels);
                    k = (k < 0) ? 0 : ((k > kMaxBin) ? kMaxBin : k);
                    #pragma unroll
                    for (int p = 0; p < kActBits; ++p) {
                        if (k & (1 << p)) {
                            planes[p] |= bit;
                        }
                    }
                }
            }
            const size_t base = ((size_t) r * n_words + w) * kActBits;
            #pragma unroll
            for (int p = 0; p < kActBits; ++p) {
                out_nxb[base + p] = ~planes[p];
            }
        }
        __syncthreads();
    }
}

static __global__ __launch_bounds__(256) void mtp_hadamard_rotate_x_kernel(
        const float * __restrict__ x_in,
        float       * __restrict__ x_out,
        int K, int N) {
    extern __shared__ float s_x[];
    __shared__ float s_red[256 / MTP_DEV_WARP_SIZE];
    const int tid = threadIdx.x;

    for (int r = blockIdx.x; r < N; r += gridDim.x) {
        const float * src = x_in  + (size_t) r * K;
        float       * dst = x_out + (size_t) r * K;
        for (int c = tid; c < K; c += 256) {
            s_x[c] = src[c];
        }
        __syncthreads();
        mtp_fwht_lds_inplace(s_x, s_red, K, tid);
        for (int c = tid; c < K; c += 256) {
            dst[c] = s_x[c];
        }
        __syncthreads();
    }
}

// ----------------------------------------------------------------------------
// Op 1: mtp_sign_build
//   src[0]: W (Q4_K, Q6_K, or Q8_0, canonical or GCN-repacked, [K, V])
//   op_params[+0]: int32_t use_hadamard (0 = unrotated, 1 = orthogonal FWHT)
//   dst:    I32 [V_pad, K/32 + 1]
// ----------------------------------------------------------------------------
// kMode: 0=Q6_K canon, 1=Q8_0 canon, 2=Q6_K repacked, 3=Q8_0 repacked,
//        4=Q4_K canon, 5=Q4_K repacked
template <int kMode>
static __device__ __forceinline__ void mtp_dequant_word(
        const void * __restrict__ W_raw,
        int V, int K, int row, int w, float * dst32) {
    if constexpr (kMode == 0) {
        const int nb = K / QK_K;
        const block_q6_K * wrow = reinterpret_cast<const block_q6_K *>(W_raw) + (size_t) row * nb;
        const int c_base = w << 5;
        const block_q6_K & blk = wrow[c_base / QK_K];
        const int off_base = c_base % QK_K;
        #pragma unroll
        for (int i = 0; i < 32; ++i) {
            dst32[i] = mtp_dequant_q6_K_elem(blk, off_base + i);
        }
    } else if constexpr (kMode == 1) {
        const int nb = K / QK8_0;
        const block_q8_0 * wrow = reinterpret_cast<const block_q8_0 *>(W_raw) + (size_t) row * nb;
        const block_q8_0 & blk = wrow[w];
        const float d = __half2float(blk.d);
        #pragma unroll
        for (int i = 0; i < 32; ++i) {
            dst32[i] = d * (float) blk.qs[i];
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
        const float d = __half2float(d_plane[w >> 3]);
        const int8_t * sm = reinterpret_cast<const int8_t *>(base + nib_len + h2_len) + ((size_t) row * nsp + w) * 2;
        const float d0 = d * (float) sm[0];
        const float d1 = d * (float) sm[1];
        const uint8_t * nib = base + ((size_t) row * nsp + w) * 16;
        const uint8_t * h2  = base + nib_len + ((size_t) row * nsp + w) * 8;
        #pragma unroll
        for (int i = 0; i < 16; ++i) {
            const int j  = i >> 2;
            const int bb = i & 3;
            const uint8_t nb_byte = nib[i];
            const int q0 = (int)((nb_byte & 0x0Fu) | (((h2[2 * j]     >> (2 * bb)) & 3u) << 4)) - 32;
            const int q1 = (int)((nb_byte >> 4)    | (((h2[2 * j + 1] >> (2 * bb)) & 3u) << 4)) - 32;
            dst32[i]      = d0 * (float) q0;
            dst32[16 + i] = d1 * (float) q1;
        }
    } else if constexpr (kMode == 3) {
        // GCN-repacked Q8_0: qs [V, nsp, 32], d [V, nsp]
        const uint8_t * base = reinterpret_cast<const uint8_t *>(W_raw);
        const int64_t nsp    = mtp_repack_nsp(K);
        const size_t  qs_len = (size_t) V * nsp * 32;
        const half * d_plane = reinterpret_cast<const half *>(base + qs_len) + (size_t) row * nsp;
        const float d = __half2float(d_plane[w]);
        const int8_t * qs = reinterpret_cast<const int8_t *>(base) + ((size_t) row * nsp + w) * 32;
        #pragma unroll
        for (int i = 0; i < 32; ++i) {
            dst32[i] = d * (float) qs[i];
        }
    } else if constexpr (kMode == 4) {
        // Canonical Q4_K
        const int nb = K / QK_K;
        const block_q4_K * wrow = reinterpret_cast<const block_q4_K *>(W_raw) + (size_t) row * nb;
        const block_q4_K & blk = wrow[w >> 3];
        const int sb = w & 7;
        uint8_t sc, m;
        mtp_get_scale_min_k4(sb, blk.scales, sc, m);
        const float2 dm = __half22float2(blk.dm);
        const float d    = dm.x * (float) sc;
        const float minv = dm.y * (float) m;
        const uint8_t * qs = blk.qs + (sb >> 1) * 32;
        const bool hi = (sb & 1) != 0;
        #pragma unroll
        for (int i = 0; i < 32; ++i) {
            const int qv = hi ? (qs[i] >> 4) : (qs[i] & 0x0F);
            dst32[i] = d * (float) qv - minv;
        }
    } else {
        // GCN-repacked Q4_K: nib [V, nsp, 16], sm [V, nsp, 2], dd [V, K/256, half2{d, dmin}] at align4(nib_len + sm_len)
        const uint8_t * base   = reinterpret_cast<const uint8_t *>(W_raw);
        const int64_t n_blocks = K / QK_K;
        const int64_t nsp      = mtp_repack_nsp(K);
        const size_t  nib_len  = (size_t) V * nsp * 16;
        const size_t  sm_len   = (size_t) V * nsp * 2;
        const size_t  dd_off   = mtp_repack_align4(nib_len + sm_len);
        const half2 * dd_plane = reinterpret_cast<const half2 *>(base + dd_off) + (size_t) row * n_blocks;
        const float2 dm = __half22float2(dd_plane[w >> 3]);
        const uint8_t * sm = base + nib_len + ((size_t) row * nsp + w) * 2;
        const float d_s = dm.x * (float) sm[0];
        const float m_s = dm.y * (float) sm[1];
        const uint8_t * nib = base + ((size_t) row * nsp + w) * 16;
        #pragma unroll
        for (int i = 0; i < 16; ++i) {
            const uint8_t nb_byte = nib[i];
            dst32[i]      = d_s * (float)(nb_byte & 0x0Fu) - m_s;
            dst32[16 + i] = d_s * (float)(nb_byte >>   4) - m_s;
        }
    }
}

template <int kMode>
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
    for (int w = 0; w < n_words; ++w) {
        float vals[32];
        mtp_dequant_word<kMode>(W_raw, V, K, row, w, vals);
        uint32_t word = 0u;
        #pragma unroll
        for (int i = 0; i < 32; ++i) {
            const float v = vals[i];
            if (v >= 0.0f) {
                word |= (1u << i);
            }
            abs_sum += fabsf(v);
        }
        table[(size_t) w * V_pad + slot] = word;
    }
    reinterpret_cast<float *>(table + (size_t) n_words * V_pad)[slot] = abs_sum / (float) K;
}

template <int kMode>
static __global__ __launch_bounds__(256) void mtp_sign_build_hadamard_kernel(
        const void * __restrict__ W_raw,
        int V, int K, int n_waves, int V_pad,
        uint32_t * __restrict__ table) {
    extern __shared__ float s_w[];
    constexpr int kWavesPerBlk = 256 / MTP_DEV_WARP_SIZE;
    __shared__ float s_red[kWavesPerBlk];

    const int tid     = threadIdx.x;
    const int lane    = tid & (MTP_DEV_WARP_SIZE - 1);
    const int wave    = tid / MTP_DEV_WARP_SIZE;
    const int n_words = K >> 5;

    for (int64_t slot = blockIdx.x; slot < V_pad; slot += gridDim.x) {
        const int64_t slot_wave = slot >> 8;
        const int64_t local     = slot & 255;
        const int64_t row       = local * n_waves + slot_wave;

        if (row >= V) {
            for (int w = tid; w < n_words; w += 256) {
                table[(size_t) w * V_pad + (size_t) slot] = 0u;
            }
            if (tid == 0) {
                reinterpret_cast<float *>(table + (size_t) n_words * V_pad)[slot] = 0.0f;
            }
            continue;
        }

        for (int w = tid; w < n_words; w += 256) {
            mtp_dequant_word<kMode>(W_raw, V, K, (int) row, w, s_w + (w << 5));
        }
        __syncthreads();

        mtp_fwht_lds_inplace(s_w, s_red, K, tid);

        float local_abs = 0.0f;
        for (int w = tid; w < n_words; w += 256) {
            const float * wp = s_w + (w << 5);
            uint32_t word = 0u;
            #pragma unroll
            for (int i = 0; i < 32; ++i) {
                const float v = wp[i];
                if (v >= 0.0f) {
                    word |= (1u << i);
                }
                local_abs += fabsf(v);
            }
            table[(size_t) w * V_pad + slot] = word;
        }
        #pragma unroll
        for (int off = MTP_DEV_WARP_SIZE / 2; off > 0; off >>= 1) {
            local_abs += mtp_shfl_xor(local_abs, off);
        }
        if (lane == 0) {
            s_red[wave] = local_abs;
        }
        __syncthreads();
        if (tid == 0) {
            float total_abs = 0.0f;
            #pragma unroll
            for (int w = 0; w < kWavesPerBlk; ++w) {
                total_abs += s_red[w];
            }
            reinterpret_cast<float *>(table + (size_t) n_words * V_pad)[slot] = total_abs / (float) K;
        }
        __syncthreads();
    }
}

bool ggml_cuda_internal_mtp_sign_build_supported(const ggml_tensor * op) {
    const ggml_tensor * w = op->src[0];
    if (w == nullptr || op->type != GGML_TYPE_I32) {
        return false;
    }
    if (w->type != GGML_TYPE_Q4_K && w->type != GGML_TYPE_Q6_K && w->type != GGML_TYPE_Q8_0) {
        return false;
    }
    if (w->view_src != nullptr || !ggml_is_contiguous(w) || !ggml_is_contiguous(op)) {
        return false;
    }
    if (ggml_n_dims(w) != 2 || op->ne[2] != 1 || op->ne[3] != 1) {
        return false;
    }
    const int32_t use_hadamard = op->op_params[GGML_INTERNAL_OP_PARAMS + 0];
    if (use_hadamard != 0 && use_hadamard != 1) {
        return false;
    }
    const int64_t K = w->ne[0];
    const int64_t V = w->ne[1];
    if (K < 32 || K > MTP_MAX_K || (K % 32 != 0)) {
        return false;
    }
    if ((w->type == GGML_TYPE_Q4_K || w->type == GGML_TYPE_Q6_K) && (K % QK_K != 0)) {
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
    const int n_waves      = (V + MTP_ROWS_PER_WAVE - 1) / MTP_ROWS_PER_WAVE;
    const int V_pad        = n_waves * MTP_ROWS_PER_WAVE;
    const int use_hadamard = dst->op_params[GGML_INTERNAL_OP_PARAMS + 0];
    const bool is_repacked = w->buffer != nullptr && ggml_backend_buft_is_cuda_repack(ggml_backend_buffer_get_type(w->buffer));

    if (use_hadamard) {
        const int blocks  = std::min(V_pad, 65535);
        const size_t smem = (size_t) K * sizeof(float);
        if (w->type == GGML_TYPE_Q6_K) {
            if (is_repacked) {
                mtp_sign_build_hadamard_kernel<2><<<blocks, 256, smem, ctx.stream()>>>(
                    w->data, V, K, n_waves, V_pad, (uint32_t *) dst->data);
            } else {
                mtp_sign_build_hadamard_kernel<0><<<blocks, 256, smem, ctx.stream()>>>(
                    w->data, V, K, n_waves, V_pad, (uint32_t *) dst->data);
            }
        } else if (w->type == GGML_TYPE_Q8_0) {
            if (is_repacked) {
                mtp_sign_build_hadamard_kernel<3><<<blocks, 256, smem, ctx.stream()>>>(
                    w->data, V, K, n_waves, V_pad, (uint32_t *) dst->data);
            } else {
                mtp_sign_build_hadamard_kernel<1><<<blocks, 256, smem, ctx.stream()>>>(
                    w->data, V, K, n_waves, V_pad, (uint32_t *) dst->data);
            }
        } else {
            if (is_repacked) {
                mtp_sign_build_hadamard_kernel<5><<<blocks, 256, smem, ctx.stream()>>>(
                    w->data, V, K, n_waves, V_pad, (uint32_t *) dst->data);
            } else {
                mtp_sign_build_hadamard_kernel<4><<<blocks, 256, smem, ctx.stream()>>>(
                    w->data, V, K, n_waves, V_pad, (uint32_t *) dst->data);
            }
        }
    } else {
        const int blocks = (V_pad + 255) / 256;
        if (w->type == GGML_TYPE_Q6_K) {
            if (is_repacked) {
                mtp_sign_build_kernel<2><<<blocks, 256, 0, ctx.stream()>>>(
                    w->data, V, K, n_waves, V_pad, (uint32_t *) dst->data);
            } else {
                mtp_sign_build_kernel<0><<<blocks, 256, 0, ctx.stream()>>>(
                    w->data, V, K, n_waves, V_pad, (uint32_t *) dst->data);
            }
        } else if (w->type == GGML_TYPE_Q8_0) {
            if (is_repacked) {
                mtp_sign_build_kernel<3><<<blocks, 256, 0, ctx.stream()>>>(
                    w->data, V, K, n_waves, V_pad, (uint32_t *) dst->data);
            } else {
                mtp_sign_build_kernel<1><<<blocks, 256, 0, ctx.stream()>>>(
                    w->data, V, K, n_waves, V_pad, (uint32_t *) dst->data);
            }
        } else {
            if (is_repacked) {
                mtp_sign_build_kernel<5><<<blocks, 256, 0, ctx.stream()>>>(
                    w->data, V, K, n_waves, V_pad, (uint32_t *) dst->data);
            } else {
                mtp_sign_build_kernel<4><<<blocks, 256, 0, ctx.stream()>>>(
                    w->data, V, K, n_waves, V_pad, (uint32_t *) dst->data);
            }
        }
    }
    CUDA_CHECK(cudaGetLastError());
}

// ----------------------------------------------------------------------------
// Op 2: mtp_sign_shortlist (Bit-Sliced X + XOR + POPCNT + Dynamic X-Word Cap)
//   op_params[+0]: int32_t V_limit (vocab rows to consider, <= table_V)
//   op_params[+1]: int32_t k_per_wave (1 or 2)
//   op_params[+2]: int32_t max_active_words (0 = all words)
//   op_params[+3]: int32_t use_hadamard (0 = unrotated, 1 = orthogonal FWHT)
//   op_params[+4]: int32_t act_bits (0 = default 3; 1/2/3 when use_hadamard && full_k)
// ----------------------------------------------------------------------------
template <int kR, int kPerWave, int kFixedWords>
static __global__ __launch_bounds__(256, 2) void mtp_sign_bitslice3_wavetop_kernel(
        const uint32_t * __restrict__ table,
        int V_limit, int K, int n_waves, int V_pad,
        const float    * __restrict__ x,
        int rows,
        int32_t        * __restrict__ ids,
        int ld_ids,
        int max_active_words,
        float clip_sigma) {
    constexpr int kThreads     = 256;
    constexpr int kBits        = 3;
    constexpr int kWavesPerBlk = kThreads / MTP_DEV_WARP_SIZE;          // 8 on wave32, 4 on wave64
    constexpr int kRowsPerThr  = MTP_ROWS_PER_WAVE / MTP_DEV_WARP_SIZE; // 8 on wave32, 4 on wave64
    constexpr int kRowsPerBlk  = kWavesPerBlk * MTP_ROWS_PER_WAVE;
    constexpr int kLdsWords    = (kFixedWords > 0 && kFixedWords <= MTP_MAX_WORDS) ? kFixedWords : MTP_MAX_WORDS;
    static_assert(kRowsPerThr % 4 == 0, "kRowsPerThr must be a multiple of 4 for uint4 loads");
    static_assert(MTP_MAX_WORDS <= kThreads, "dynamic word ranking assumes n_words <= kThreads");

    __shared__ union {
        uint32_t nxb[kLdsWords * kR * kBits];
        float    we[kLdsWords];
    } s_buf;
    __shared__ int      s_widx[kLdsWords];
    __shared__ float    s_reduce[kWavesPerBlk * kR];

    const int tid     = threadIdx.x;
    const int lane    = tid & (MTP_DEV_WARP_SIZE - 1);
    const int wave    = tid / MTP_DEV_WARP_SIZE;
    const int n_words = (kFixedWords > 0) ? kFixedWords : (K >> 5);
    const int nw_use  = (max_active_words > 0 && max_active_words < n_words) ? max_active_words : n_words;

    // 1. Per-query safe magnitude scale, RMS, and inverse clipping scale (clip at clip_sigma * rms)
    float scale_dn[kR];
    float inv_clip[kR];
    float row_ss[kR];
    #pragma unroll
    for (int r = 0; r < kR; ++r) {
        const float * xp = x + (size_t)(r < rows ? r : 0) * K;
        float ma = 0.0f;
        for (int c = tid; c < K; c += kThreads) {
            const float v = xp[c];
            if (isfinite(v)) {
                ma = fmaxf(ma, fabsf(v));
            }
        }
        #pragma unroll
        for (int off = MTP_DEV_WARP_SIZE / 2; off > 0; off >>= 1) {
            ma = fmaxf(ma, mtp_shfl_xor(ma, off));
        }
        if (lane == 0) {
            s_reduce[r * kWavesPerBlk + wave] = ma;
        }
    }
    __syncthreads();
    #pragma unroll
    for (int r = 0; r < kR; ++r) {
        float ma = 0.0f;
        #pragma unroll
        for (int w = 0; w < kWavesPerBlk; ++w) {
            ma = fmaxf(ma, s_reduce[r * kWavesPerBlk + w]);
        }
        if (ma <= 1e-35f) {
            scale_dn[r] = 0.0f;
        } else if (ma > 1e16f) {
            scale_dn[r] = 1e-23f;
        } else if (ma < 1e-16f) {
            scale_dn[r] = 1e23f;
        } else {
            scale_dn[r] = 1.0f;
        }
    }
    __syncthreads();
    #pragma unroll
    for (int r = 0; r < kR; ++r) {
        const float * xp = x + (size_t)(r < rows ? r : 0) * K;
        const float sd = scale_dn[r];
        float ss = 0.0f;
        if (sd > 0.0f) {
            for (int c = tid; c < K; c += kThreads) {
                const float v = xp[c];
                if (isfinite(v)) {
                    const float vs = v * sd;
                    ss = fmaf(vs, vs, ss);
                }
            }
        }
        #pragma unroll
        for (int off = MTP_DEV_WARP_SIZE / 2; off > 0; off >>= 1) {
            ss += mtp_shfl_xor(ss, off);
        }
        if (lane == 0) {
            s_reduce[r * kWavesPerBlk + wave] = ss;
        }
    }
    __syncthreads();
    #pragma unroll
    for (int r = 0; r < kR; ++r) {
        float ss = 0.0f;
        #pragma unroll
        for (int w = 0; w < kWavesPerBlk; ++w) {
            ss += s_reduce[r * kWavesPerBlk + w];
        }
        if (scale_dn[r] == 0.0f || !isfinite(ss) || ss <= 0.0f) {
            scale_dn[r] = 0.0f;
            row_ss[r]   = 1.0f;
            inv_clip[r] = 0.0f;
        } else {
            row_ss[r] = fmaxf(ss, 1e-30f);
            const float rms = sqrtf(fmaxf(ss / (float) K, 1e-30f));
            inv_clip[r] = 4.0f / (clip_sigma * rms);
        }
    }
    __syncthreads();

    // 2. Dynamic batch word selection when nw_use < n_words
    const bool use_dyn = (nw_use < n_words);
    if (use_dyn) {
        for (int w = tid; w < n_words; w += kThreads) {
            if (w < nw_use) {
                s_widx[w] = w;
            }
            float e = 0.0f;
            for (int r = 0; r < rows; ++r) {
                const float sd = scale_dn[r];
                if (sd == 0.0f) {
                    continue;
                }
                const float * xp = x + (size_t) r * K + (w << 5);
                float we = 0.0f;
                #pragma unroll
                for (int i = 0; i < 32; ++i) {
                    const float v = xp[i];
                    if (isfinite(v)) {
                        const float vs = v * sd;
                        we = fmaf(vs, vs, we);
                    }
                }
                e += we / row_ss[r];
            }
            s_buf.we[w] = isfinite(e) ? e : 0.0f;
        }
        __syncthreads();
        if (tid < n_words) {
            const float my_e = s_buf.we[tid];
            int rank = 0;
            for (int j = 0; j < n_words; ++j) {
                if (s_buf.we[j] > my_e || (s_buf.we[j] == my_e && j < tid)) {
                    rank++;
                }
            }
            if (rank < nw_use) {
                s_widx[rank] = tid;
            }
        }
        __syncthreads();
    }

    // 3. Quantize selected words into 3 symmetric odd bitplanes, stored pre-inverted (~xb)
    const int total_wq = nw_use * kR;
    for (int t = tid; t < total_wq; t += kThreads) {
        const int wi = t / kR;
        const int r  = t % kR;
        const int w  = use_dyn ? s_widx[wi] : wi;
        const float * xp = x + (size_t)(r < rows ? r : 0) * K + (w << 5);
        const float sd  = scale_dn[r];
        const float inv = inv_clip[r];
        uint32_t p0 = 0u, p1 = 0u, p2 = 0u;
        #pragma unroll
        for (int i = 0; i < 32; ++i) {
            const float vf = xp[i];
            const float vn = isfinite(vf) ? (vf * sd) * inv : 0.0f;
            int k = (int) floorf(vn + 4.0f);
            k = (k < 0) ? 0 : ((k > 7) ? 7 : k);
            const uint32_t bit = 1u << i;
            if (k & 1) p0 |= bit;
            if (k & 2) p1 |= bit;
            if (k & 4) p2 |= bit;
        }
        const int base = (wi * kR + r) * kBits;
        s_buf.nxb[base + 0] = ~p0;
        s_buf.nxb[base + 1] = ~p1;
        s_buf.nxb[base + 2] = ~p2;
    }
    __syncthreads();

    const float * scale  = reinterpret_cast<const float *>(table + (size_t) n_words * V_pad);
    const int num_chunks = (V_pad + kRowsPerBlk - 1) / kRowsPerBlk;
    const int K_eff      = nw_use * 32;
    const int K_bias     = K_eff * 7;

    for (int chunk = blockIdx.x; chunk < num_chunks; chunk += gridDim.x) {
        const int wave_global = chunk * kWavesPerBlk + wave;
        if (wave_global >= n_waves) {
            continue;
        }
        const int sbase = wave_global * MTP_ROWS_PER_WAVE + lane * kRowsPerThr;

        float scores[kR][kRowsPerThr];

        if constexpr (kR <= 2) {
            int acc[kRowsPerThr][kR][kBits];
            #pragma unroll
            for (int u = 0; u < kRowsPerThr; ++u) {
                #pragma unroll
                for (int r = 0; r < kR; ++r) {
                    acc[u][r][0] = 0;
                    acc[u][r][1] = 0;
                    acc[u][r][2] = 0;
                }
            }

            for (int wi = 0; wi < nw_use; ++wi) {
                const int w = use_dyn ? s_widx[wi] : wi;
                const size_t woff = (size_t) w * V_pad;
                uint32_t nxb[kR][kBits];
                #pragma unroll
                for (int r = 0; r < kR; ++r) {
                    const int base = (wi * kR + r) * kBits;
                    nxb[r][0] = s_buf.nxb[base + 0];
                    nxb[r][1] = s_buf.nxb[base + 1];
                    nxb[r][2] = s_buf.nxb[base + 2];
                }
                #pragma unroll
                for (int u = 0; u < kRowsPerThr; u += 4) {
                    const uint4 p4 = *reinterpret_cast<const uint4 *>(table + woff + sbase + u);
                    const uint32_t ws[4] = { p4.x, p4.y, p4.z, p4.w };
                    #pragma unroll
                    for (int s = 0; s < 4; ++s) {
                        const uint32_t wd = ws[s];
                        #pragma unroll
                        for (int r = 0; r < kR; ++r) {
                            acc[u + s][r][0] += __popc(wd ^ nxb[r][0]);
                            acc[u + s][r][1] += __popc(wd ^ nxb[r][1]);
                            acc[u + s][r][2] += __popc(wd ^ nxb[r][2]);
                        }
                    }
                }
            }

            #pragma unroll
            for (int u = 0; u < kRowsPerThr; ++u) {
                #pragma unroll
                for (int r = 0; r < kR; ++r) {
                    const int tot = (2 * acc[u][r][0] - K_eff)
                                  + ((2 * acc[u][r][1] - K_eff) << 1)
                                  + ((2 * acc[u][r][2] - K_eff) << 2);
                    scores[r][u] = (float) tot;
                }
            }
        } else {
            int acc[kRowsPerThr][kR];
            #pragma unroll
            for (int u = 0; u < kRowsPerThr; ++u) {
                #pragma unroll
                for (int r = 0; r < kR; ++r) {
                    acc[u][r] = 0;
                }
            }

            for (int wi = 0; wi < nw_use; ++wi) {
                const int w = use_dyn ? s_widx[wi] : wi;
                const size_t woff = (size_t) w * V_pad;
                uint32_t wreg[kRowsPerThr];
                #pragma unroll
                for (int u = 0; u < kRowsPerThr; u += 4) {
                    const uint4 p4 = *reinterpret_cast<const uint4 *>(table + woff + sbase + u);
                    wreg[u + 0] = p4.x;
                    wreg[u + 1] = p4.y;
                    wreg[u + 2] = p4.z;
                    wreg[u + 3] = p4.w;
                }
                #pragma unroll
                for (int r = 0; r < kR; ++r) {
                    const int base = (wi * kR + r) * kBits;
                    const uint32_t nxb0 = s_buf.nxb[base + 0];
                    const uint32_t nxb1 = s_buf.nxb[base + 1];
                    const uint32_t nxb2 = s_buf.nxb[base + 2];
                    #pragma unroll
                    for (int u = 0; u < kRowsPerThr; ++u) {
                        const uint32_t wd = wreg[u];
                        acc[u][r] += __popc(wd ^ nxb0)
                                   + (__popc(wd ^ nxb1) << 1)
                                   + (__popc(wd ^ nxb2) << 2);
                    }
                }
            }

            #pragma unroll
            for (int u = 0; u < kRowsPerThr; ++u) {
                #pragma unroll
                for (int r = 0; r < kR; ++r) {
                    scores[r][u] = (float) (2 * acc[u][r] - K_bias);
                }
            }
        }

        float sc[kRowsPerThr];
        int orig[kRowsPerThr];
        #pragma unroll
        for (int u = 0; u < kRowsPerThr; ++u) {
            const int slot = sbase + u;
            orig[u] = (slot & 255) * n_waves + wave_global;
            sc[u]   = (orig[u] < V_limit) ? scale[slot] : 0.0f;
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
                const float v = (orig[u] < V_limit) ? sc[u] * scores[r][u] : -INFINITY;
                vals[u]   = isnan(v) ? -INFINITY : v;
                cur_id[u] = (orig[u] < V_limit) ? orig[u] : 0x7fffffff;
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
                for (int off = MTP_DEV_WARP_SIZE / 2; off > 0; off >>= 1) {
                    const float ov = mtp_shfl_xor(bv, off);
                    const int   oi = mtp_shfl_xor(bi, off);
                    if (ov > bv || (ov == bv && oi < bi)) {
                        bv = ov;
                        bi = oi;
                    }
                }
                if (lane == 0) {
                    const int fallback = (wave_global < V_limit) ? wave_global : 0;
                    ids[(size_t) r * ld_ids + wave_global * kPerWave + round] = (bi < V_limit) ? bi : fallback;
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
        const uint32_t * table, int V_limit, int K, int n_waves, int V_pad,
        const float * x, int rows, int32_t * ids, int ld_ids, int max_active_words, float clip_sigma) {
    const int n_words = K / 32;
    switch (n_words) {
        case 64:
            mtp_sign_bitslice3_wavetop_kernel<kR, kPerWave, 64><<<grid, 256, 0, stream>>>(
                table, V_limit, K, n_waves, V_pad, x, rows, ids, ld_ids, max_active_words, clip_sigma);
            break;
        case 72:
            mtp_sign_bitslice3_wavetop_kernel<kR, kPerWave, 72><<<grid, 256, 0, stream>>>(
                table, V_limit, K, n_waves, V_pad, x, rows, ids, ld_ids, max_active_words, clip_sigma);
            break;
        case 128:
            mtp_sign_bitslice3_wavetop_kernel<kR, kPerWave, 128><<<grid, 256, 0, stream>>>(
                table, V_limit, K, n_waves, V_pad, x, rows, ids, ld_ids, max_active_words, clip_sigma);
            break;
        case 160:
            mtp_sign_bitslice3_wavetop_kernel<kR, kPerWave, 160><<<grid, 256, 0, stream>>>(
                table, V_limit, K, n_waves, V_pad, x, rows, ids, ld_ids, max_active_words, clip_sigma);
            break;
        case 208:
            mtp_sign_bitslice3_wavetop_kernel<kR, kPerWave, 208><<<grid, 256, 0, stream>>>(
                table, V_limit, K, n_waves, V_pad, x, rows, ids, ld_ids, max_active_words, clip_sigma);
            break;
        default:
            mtp_sign_bitslice3_wavetop_kernel<kR, kPerWave, 0><<<grid, 256, 0, stream>>>(
                table, V_limit, K, n_waves, V_pad, x, rows, ids, ld_ids, max_active_words, clip_sigma);
            break;
    }
}

template <int kPerWave>
static void dispatch_shortlist_rows(
        cudaStream_t stream, int grid,
        const uint32_t * table, int V_limit, int K, int n_waves, int V_pad,
        const float * x, int N, int32_t * ids, int ld_ids, int max_active_words, float clip_sigma) {
    for (int q0 = 0; q0 < N; q0 += 8) {
        const int rows = std::min(8, N - q0);
        const float * xq = x + (size_t) q0 * K;
        int32_t * idsq   = ids + (size_t) q0 * ld_ids;
        if (rows == 1) {
            dispatch_shortlist_words<1, kPerWave>(stream, grid, table, V_limit, K, n_waves, V_pad, xq, rows, idsq, ld_ids, max_active_words, clip_sigma);
        } else if (rows == 2) {
            dispatch_shortlist_words<2, kPerWave>(stream, grid, table, V_limit, K, n_waves, V_pad, xq, rows, idsq, ld_ids, max_active_words, clip_sigma);
        } else if (rows <= 4) {
            dispatch_shortlist_words<4, kPerWave>(stream, grid, table, V_limit, K, n_waves, V_pad, xq, rows, idsq, ld_ids, max_active_words, clip_sigma);
        } else {
            dispatch_shortlist_words<8, kPerWave>(stream, grid, table, V_limit, K, n_waves, V_pad, xq, rows, idsq, ld_ids, max_active_words, clip_sigma);
        }
    }
}

// Wave-native Stage-1 shortlist over pre-quantized ~xb bitplanes (from mtp_prep_hadamard_nxb_kernel).
// Zero static LDS, dynamic LDS = n_words * kR * kActBits * 4 (<= 24 KiB), separate per-bitplane
// accumulators compiling to fused v_bcnt_u32_b32 where register budget allows.
template <int kActBits, int kR, int kPerWave>
static __global__ __launch_bounds__(256, 2) void mtp_sign_preq_wavetop_kernel(
        const uint32_t * __restrict__ table,
        int V_limit, int K, int n_waves, int V_pad,
        const uint32_t * __restrict__ x_nxb,
        int rows,
        int32_t        * __restrict__ ids,
        int ld_ids) {
    static_assert(kActBits >= 1 && kActBits <= 3, "kActBits must be 1, 2, or 3");
    constexpr int kThreads     = 256;
    constexpr int kWavesPerBlk = kThreads / MTP_DEV_WARP_SIZE;          // 8 on wave32, 4 on wave64
    constexpr int kRowsPerThr  = MTP_ROWS_PER_WAVE / MTP_DEV_WARP_SIZE; // 8 on wave32, 4 on wave64
    constexpr int kRowsPerBlk  = kWavesPerBlk * MTP_ROWS_PER_WAVE;
    constexpr bool kUseSepAcc  = (kActBits == 1) ||
                                 (kActBits == 2 && ((MTP_DEV_WARP_SIZE == 64) ? (kR <= 8) : (kR <= 4))) ||
                                 (kActBits == 3 && ((MTP_DEV_WARP_SIZE == 64) ? (kR <= 6) : (kR <= 2)));
    static_assert(kRowsPerThr % 4 == 0, "kRowsPerThr must be a multiple of 4 for uint4 loads");

    extern __shared__ uint32_t s_nxb[];

    const int tid     = threadIdx.x;
    const int lane    = tid & (MTP_DEV_WARP_SIZE - 1);
    const int wave    = tid / MTP_DEV_WARP_SIZE;
    const int n_words = K >> 5;

    // 1. Stage pre-quantized ~xb bitplanes into LDS in (wi, r, p) broadcast layout
    const int total_u32 = n_words * kR * kActBits;
    for (int idx = tid; idx < total_u32; idx += kThreads) {
        const int p  = idx % kActBits;
        const int t  = idx / kActBits;
        const int r  = t % kR;
        const int wi = t / kR;
        const int rr = (r < rows) ? r : 0;
        s_nxb[idx] = x_nxb[((size_t) rr * n_words + wi) * kActBits + p];
    }
    __syncthreads();

    // 2. Score rows and select wave-local top-kPerWave (zero barriers in selection)
    const float * scale  = reinterpret_cast<const float *>(table + (size_t) n_words * V_pad);
    const int num_chunks = (V_pad + kRowsPerBlk - 1) / kRowsPerBlk;
    const int K_bias     = K * ((1 << kActBits) - 1);

    for (int chunk = blockIdx.x; chunk < num_chunks; chunk += gridDim.x) {
        const int wave_global = chunk * kWavesPerBlk + wave;
        if (wave_global >= n_waves) {
            continue;
        }
        const int sbase = wave_global * MTP_ROWS_PER_WAVE + lane * kRowsPerThr;

        float scores[kR][kRowsPerThr];

        if constexpr (kUseSepAcc) {
            uint32_t accp[kRowsPerThr][kR][kActBits];
            #pragma unroll
            for (int u = 0; u < kRowsPerThr; ++u) {
                #pragma unroll
                for (int r = 0; r < kR; ++r) {
                    #pragma unroll
                    for (int p = 0; p < kActBits; ++p) {
                        accp[u][r][p] = 0u;
                    }
                }
            }

            for (int wi = 0; wi < n_words; ++wi) {
                const size_t woff = (size_t) wi * V_pad + sbase;
                uint32_t wreg[kRowsPerThr];
                #pragma unroll
                for (int u = 0; u < kRowsPerThr; u += 4) {
                    const uint4 p4 = *reinterpret_cast<const uint4 *>(table + woff + u);
                    wreg[u + 0] = p4.x;
                    wreg[u + 1] = p4.y;
                    wreg[u + 2] = p4.z;
                    wreg[u + 3] = p4.w;
                }
                #pragma unroll
                for (int r = 0; r < kR; ++r) {
                    const int base = (wi * kR + r) * kActBits;
                    uint32_t nxb[kActBits];
                    #pragma unroll
                    for (int p = 0; p < kActBits; ++p) {
                        nxb[p] = s_nxb[base + p];
                    }
                    #pragma unroll
                    for (int u = 0; u < kRowsPerThr; ++u) {
                        const uint32_t wd = wreg[u];
                        #pragma unroll
                        for (int p = 0; p < kActBits; ++p) {
                            accp[u][r][p] += __popc(wd ^ nxb[p]);
                        }
                    }
                }
            }

            #pragma unroll
            for (int u = 0; u < kRowsPerThr; ++u) {
                #pragma unroll
                for (int r = 0; r < kR; ++r) {
                    uint32_t tot = 0u;
                    #pragma unroll
                    for (int p = 0; p < kActBits; ++p) {
                        tot += (accp[u][r][p] << p);
                    }
                    scores[r][u] = (float)(2 * (int) tot - K_bias);
                }
            }
        } else {
            int acc[kRowsPerThr][kR];
            #pragma unroll
            for (int u = 0; u < kRowsPerThr; ++u) {
                #pragma unroll
                for (int r = 0; r < kR; ++r) {
                    acc[u][r] = 0;
                }
            }

            for (int wi = 0; wi < n_words; ++wi) {
                const size_t woff = (size_t) wi * V_pad + sbase;
                uint32_t wreg[kRowsPerThr];
                #pragma unroll
                for (int u = 0; u < kRowsPerThr; u += 4) {
                    const uint4 p4 = *reinterpret_cast<const uint4 *>(table + woff + u);
                    wreg[u + 0] = p4.x;
                    wreg[u + 1] = p4.y;
                    wreg[u + 2] = p4.z;
                    wreg[u + 3] = p4.w;
                }
                #pragma unroll
                for (int r = 0; r < kR; ++r) {
                    const int base = (wi * kR + r) * kActBits;
                    uint32_t nxb[kActBits];
                    #pragma unroll
                    for (int p = 0; p < kActBits; ++p) {
                        nxb[p] = s_nxb[base + p];
                    }
                    #pragma unroll
                    for (int u = 0; u < kRowsPerThr; ++u) {
                        const uint32_t wd = wreg[u];
                        int wsum = 0;
                        #pragma unroll
                        for (int p = 0; p < kActBits; ++p) {
                            wsum += (__popc(wd ^ nxb[p]) << p);
                        }
                        acc[u][r] += wsum;
                    }
                }
            }

            #pragma unroll
            for (int u = 0; u < kRowsPerThr; ++u) {
                #pragma unroll
                for (int r = 0; r < kR; ++r) {
                    scores[r][u] = (float)(2 * acc[u][r] - K_bias);
                }
            }
        }

        float sc[kRowsPerThr];
        int orig[kRowsPerThr];
        #pragma unroll
        for (int u = 0; u < kRowsPerThr; u += 4) {
            const float4 s4 = *reinterpret_cast<const float4 *>(scale + sbase + u);
            sc[u + 0] = s4.x;
            sc[u + 1] = s4.y;
            sc[u + 2] = s4.z;
            sc[u + 3] = s4.w;
        }
        #pragma unroll
        for (int u = 0; u < kRowsPerThr; ++u) {
            const int slot = sbase + u;
            orig[u] = (slot & 255) * n_waves + wave_global;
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
                const float v = (orig[u] < V_limit) ? sc[u] * scores[r][u] : -INFINITY;
                vals[u]   = isnan(v) ? -INFINITY : v;
                cur_id[u] = (orig[u] < V_limit) ? orig[u] : 0x7fffffff;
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
                for (int off = MTP_DEV_WARP_SIZE / 2; off > 0; off >>= 1) {
                    const float ov = mtp_shfl_xor(bv, off);
                    const int   oi = mtp_shfl_xor(bi, off);
                    if (ov > bv || (ov == bv && oi < bi)) {
                        bv = ov;
                        bi = oi;
                    }
                }
                if (lane == 0) {
                    const int fallback = (wave_global < V_limit) ? wave_global : 0;
                    ids[(size_t) r * ld_ids + wave_global * kPerWave + round] = (bi < V_limit) ? bi : fallback;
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

template <int kActBits, int kPerWave>
static void dispatch_preq_shortlist_rows(
        cudaStream_t stream, int grid,
        const uint32_t * table, int V_limit, int K, int n_waves, int V_pad,
        const uint32_t * x_nxb, int N, int32_t * ids, int ld_ids) {
    const int n_words = K / 32;
    for (int q0 = 0; q0 < N; q0 += 8) {
        const int rows = std::min(8, N - q0);
        const uint32_t * xq = x_nxb + (size_t) q0 * n_words * kActBits;
        int32_t * idsq      = ids   + (size_t) q0 * ld_ids;
        if (rows == 1) {
            const size_t smem = (size_t) n_words * 1 * kActBits * sizeof(uint32_t);
            mtp_sign_preq_wavetop_kernel<kActBits, 1, kPerWave><<<grid, 256, smem, stream>>>(
                table, V_limit, K, n_waves, V_pad, xq, rows, idsq, ld_ids);
        } else if (rows == 2) {
            const size_t smem = (size_t) n_words * 2 * kActBits * sizeof(uint32_t);
            mtp_sign_preq_wavetop_kernel<kActBits, 2, kPerWave><<<grid, 256, smem, stream>>>(
                table, V_limit, K, n_waves, V_pad, xq, rows, idsq, ld_ids);
        } else if (rows <= 4) {
            const size_t smem = (size_t) n_words * 4 * kActBits * sizeof(uint32_t);
            mtp_sign_preq_wavetop_kernel<kActBits, 4, kPerWave><<<grid, 256, smem, stream>>>(
                table, V_limit, K, n_waves, V_pad, xq, rows, idsq, ld_ids);
        } else if (rows <= 6) {
            const size_t smem = (size_t) n_words * 6 * kActBits * sizeof(uint32_t);
            mtp_sign_preq_wavetop_kernel<kActBits, 6, kPerWave><<<grid, 256, smem, stream>>>(
                table, V_limit, K, n_waves, V_pad, xq, rows, idsq, ld_ids);
        } else {
            const size_t smem = (size_t) n_words * 8 * kActBits * sizeof(uint32_t);
            mtp_sign_preq_wavetop_kernel<kActBits, 8, kPerWave><<<grid, 256, smem, stream>>>(
                table, V_limit, K, n_waves, V_pad, xq, rows, idsq, ld_ids);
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
    if ((table->view_offs % 16) != 0 || (x->view_offs % 4) != 0 || (op->view_offs % 4) != 0) {
        return false;
    }
    if (ggml_n_dims(table) != 2 || ggml_n_dims(x) > 2 || op->ne[2] != 1 || op->ne[3] != 1) {
        return false;
    }
    const int32_t V_limit          = op->op_params[GGML_INTERNAL_OP_PARAMS + 0];
    const int32_t k_per_wave       = op->op_params[GGML_INTERNAL_OP_PARAMS + 1];
    const int32_t max_active_words = op->op_params[GGML_INTERNAL_OP_PARAMS + 2];
    const int32_t use_hadamard     = op->op_params[GGML_INTERNAL_OP_PARAMS + 3];
    const int32_t act_bits         = op->op_params[GGML_INTERNAL_OP_PARAMS + 4];
    const int64_t K                = x->ne[0];
    const int64_t N                = x->ne[1];
    if (max_active_words < 0) {
        return false;
    }
    if (use_hadamard != 0 && use_hadamard != 1) {
        return false;
    }
    if (act_bits < 0 || act_bits > 3) {
        return false;
    }
    if (V_limit < MTP_ROWS_PER_WAVE || V_limit > table->ne[0] || (table->ne[0] % MTP_ROWS_PER_WAVE != 0)) {
        return false;
    }
    if (K < 32 || K > MTP_MAX_K || (K % 32 != 0)) {
        return false;
    }
    if (N < 1 || N > 65535) {
        return false;
    }
    const int64_t n_words      = K / 32;
    const int32_t eff_act_bits = (act_bits == 0) ? 3 : act_bits;
    const bool    full_k       = (max_active_words == 0 || max_active_words >= n_words);
    if (eff_act_bits != 3 && !(use_hadamard == 1 && full_k)) {
        return false;
    }
    const int64_t n_waves = table->ne[0] / MTP_ROWS_PER_WAVE;
    return (k_per_wave == 1 || k_per_wave == 2) &&
           V_limit >= n_waves * k_per_wave &&
           table->ne[1] == n_words + 1 &&
           op->ne[0] == n_waves * k_per_wave &&
           op->ne[1] == N;
}

void ggml_cuda_internal_mtp_sign_shortlist(ggml_backend_cuda_context & ctx, ggml_tensor * dst) {
    const ggml_tensor * table = dst->src[0];
    const ggml_tensor * x     = dst->src[1];
    const int V_limit          = dst->op_params[GGML_INTERNAL_OP_PARAMS + 0];
    const int k_per_wave       = dst->op_params[GGML_INTERNAL_OP_PARAMS + 1];
    const int max_active_words = dst->op_params[GGML_INTERNAL_OP_PARAMS + 2];
    const int use_hadamard     = dst->op_params[GGML_INTERNAL_OP_PARAMS + 3];
    const int act_bits_raw     = dst->op_params[GGML_INTERNAL_OP_PARAMS + 4];
    const int act_bits         = (act_bits_raw == 0) ? 3 : act_bits_raw;
    const int K                = (int) x->ne[0];
    const int N                = (int) x->ne[1];
    const int n_words          = K / 32;
    const int V_pad            = (int) table->ne[0];
    const int n_waves          = V_pad / MTP_ROWS_PER_WAVE;
    const int M                = n_waves * k_per_wave;
    const bool full_k          = (max_active_words == 0 || max_active_words >= n_words);

    const int warp_size    = ggml_cuda_info().devices[ctx.device].warp_size;
    const int rows_per_blk = (256 / warp_size) * MTP_ROWS_PER_WAVE;
    const int grid         = (V_pad + rows_per_blk - 1) / rows_per_blk;

    if (use_hadamard && full_k) {
        // Fused FWHT + bit-slicing into compact ~xb buffer (<= 192 KiB for rot_tile=64, K<=8192)
        const int rot_tile = std::min(N, 64);
        ggml_cuda_pool_alloc<uint32_t> x_nxb_buf(ctx.pool(), (size_t) rot_tile * (size_t) n_words * (size_t) act_bits);
        const size_t prep_smem = (size_t) K * sizeof(float);
        for (int t0 = 0; t0 < N; t0 += rot_tile) {
            const int tn = std::min(rot_tile, N - t0);
            const float * x_src = (const float *) x->data + (size_t) t0 * K;
            int32_t     * d_dst = (int32_t *) dst->data   + (size_t) t0 * M;
            if (act_bits == 1) {
                mtp_prep_hadamard_nxb_kernel<1><<<tn, 256, prep_smem, ctx.stream()>>>(x_src, x_nxb_buf.get(), K, tn);
                CUDA_CHECK(cudaGetLastError());
                if (k_per_wave == 1) {
                    dispatch_preq_shortlist_rows<1, 1>(ctx.stream(), grid, (const uint32_t *) table->data,
                                                       V_limit, K, n_waves, V_pad, x_nxb_buf.get(), tn, d_dst, M);
                } else {
                    dispatch_preq_shortlist_rows<1, 2>(ctx.stream(), grid, (const uint32_t *) table->data,
                                                       V_limit, K, n_waves, V_pad, x_nxb_buf.get(), tn, d_dst, M);
                }
            } else if (act_bits == 2) {
                mtp_prep_hadamard_nxb_kernel<2><<<tn, 256, prep_smem, ctx.stream()>>>(x_src, x_nxb_buf.get(), K, tn);
                CUDA_CHECK(cudaGetLastError());
                if (k_per_wave == 1) {
                    dispatch_preq_shortlist_rows<2, 1>(ctx.stream(), grid, (const uint32_t *) table->data,
                                                       V_limit, K, n_waves, V_pad, x_nxb_buf.get(), tn, d_dst, M);
                } else {
                    dispatch_preq_shortlist_rows<2, 2>(ctx.stream(), grid, (const uint32_t *) table->data,
                                                       V_limit, K, n_waves, V_pad, x_nxb_buf.get(), tn, d_dst, M);
                }
            } else {
                mtp_prep_hadamard_nxb_kernel<3><<<tn, 256, prep_smem, ctx.stream()>>>(x_src, x_nxb_buf.get(), K, tn);
                CUDA_CHECK(cudaGetLastError());
                if (k_per_wave == 1) {
                    dispatch_preq_shortlist_rows<3, 1>(ctx.stream(), grid, (const uint32_t *) table->data,
                                                       V_limit, K, n_waves, V_pad, x_nxb_buf.get(), tn, d_dst, M);
                } else {
                    dispatch_preq_shortlist_rows<3, 2>(ctx.stream(), grid, (const uint32_t *) table->data,
                                                       V_limit, K, n_waves, V_pad, x_nxb_buf.get(), tn, d_dst, M);
                }
            }
            CUDA_CHECK(cudaGetLastError());
        }
    } else if (use_hadamard) {
        // Partial-K dynamic word selection under Hadamard: rotate X into F32 tile, score with 2.40*sigma 3b clip
        const int rot_tile = std::min(N, 64);
        ggml_cuda_pool_alloc<float> x_rot_buf(ctx.pool(), (size_t) rot_tile * (size_t) K);
        const size_t smem = (size_t) K * sizeof(float);
        for (int t0 = 0; t0 < N; t0 += rot_tile) {
            const int tn = std::min(rot_tile, N - t0);
            const float * x_src = (const float *) x->data + (size_t) t0 * K;
            int32_t     * d_dst = (int32_t *) dst->data   + (size_t) t0 * M;
            mtp_hadamard_rotate_x_kernel<<<tn, 256, smem, ctx.stream()>>>(
                x_src, x_rot_buf.get(), K, tn);
            CUDA_CHECK(cudaGetLastError());
            if (k_per_wave == 1) {
                dispatch_shortlist_rows<1>(ctx.stream(), grid, (const uint32_t *) table->data,
                                           V_limit, K, n_waves, V_pad, x_rot_buf.get(), tn,
                                           d_dst, M, max_active_words, 2.40f);
            } else {
                dispatch_shortlist_rows<2>(ctx.stream(), grid, (const uint32_t *) table->data,
                                           V_limit, K, n_waves, V_pad, x_rot_buf.get(), tn,
                                           d_dst, M, max_active_words, 2.40f);
            }
            CUDA_CHECK(cudaGetLastError());
        }
    } else {
        if (k_per_wave == 1) {
            dispatch_shortlist_rows<1>(ctx.stream(), grid, (const uint32_t *) table->data,
                                       V_limit, K, n_waves, V_pad, (const float *) x->data, N,
                                       (int32_t *) dst->data, M, max_active_words, 3.0f);
        } else {
            dispatch_shortlist_rows<2>(ctx.stream(), grid, (const uint32_t *) table->data,
                                       V_limit, K, n_waves, V_pad, (const float *) x->data, N,
                                       (int32_t *) dst->data, M, max_active_words, 3.0f);
        }
        CUDA_CHECK(cudaGetLastError());
    }
}

// ----------------------------------------------------------------------------
// Op 3: mtp_gather_gemv (canonical + GCN-repacked Q4_K / Q6_K / Q8_0)
// ----------------------------------------------------------------------------
static __global__ __launch_bounds__(256) void mtp_gather_gemv_q4_K_kernel(
        const block_q4_K * __restrict__ W, int K,
        const int32_t    * __restrict__ rows, int M,
        const float      * __restrict__ X,
        const float      * __restrict__ bias,
        float            * __restrict__ Y) {
    const int  lane   = threadIdx.x & (MTP_DEV_WARP_SIZE - 1);
    const int  j      = blockIdx.x * (blockDim.x / MTP_DEV_WARP_SIZE) + (threadIdx.x / MTP_DEV_WARP_SIZE);
    const bool active = (j < M);
    const int  q      = blockIdx.y;

    float acc = 0.0f;
    int   row = 0;
    if (active) {
        row = rows[(size_t) q * M + j];
        const float * xq = X + (size_t) q * K;
        const int nb = K / QK_K;
        const block_q4_K * wrow = W + (size_t) row * nb;

        if constexpr (MTP_DEV_WARP_SIZE == 32) {
            const int l = lane;
            for (int b = 0; b < nb; ++b) {
                const block_q4_K & blk = wrow[b];
                const float2 dm = __half22float2(blk.dm);
                const float * xb = xq + b * QK_K;
                #pragma unroll
                for (int pair = 0; pair < 4; ++pair) {
                    const uint8_t qbyte = blk.qs[pair * 32 + l];
                    uint8_t sc0, m0, sc1, m1;
                    mtp_get_scale_min_k4(pair * 2 + 0, blk.scales, sc0, m0);
                    mtp_get_scale_min_k4(pair * 2 + 1, blk.scales, sc1, m1);
                    const float w0 = dm.x * (float) sc0 * (float)(qbyte & 0x0F) - dm.y * (float) m0;
                    const float w1 = dm.x * (float) sc1 * (float)(qbyte >>   4) - dm.y * (float) m1;
                    acc = fmaf(w0, xb[pair * 64 +      l], acc);
                    acc = fmaf(w1, xb[pair * 64 + 32 + l], acc);
                }
            }
        } else {
            const int half_n = lane >> 5;
            const int l      = lane & 31;
            for (int b = 0; b < nb; ++b) {
                const block_q4_K & blk = wrow[b];
                const float2 dm = __half22float2(blk.dm);
                const float * xb = xq + b * QK_K + half_n * 128;
                #pragma unroll
                for (int p = 0; p < 2; ++p) {
                    const int pair = half_n * 2 + p;
                    const uint8_t qbyte = blk.qs[pair * 32 + l];
                    uint8_t sc0, m0, sc1, m1;
                    mtp_get_scale_min_k4(pair * 2 + 0, blk.scales, sc0, m0);
                    mtp_get_scale_min_k4(pair * 2 + 1, blk.scales, sc1, m1);
                    const float w0 = dm.x * (float) sc0 * (float)(qbyte & 0x0F) - dm.y * (float) m0;
                    const float w1 = dm.x * (float) sc1 * (float)(qbyte >>   4) - dm.y * (float) m1;
                    acc = fmaf(w0, xb[p * 64 +      l], acc);
                    acc = fmaf(w1, xb[p * 64 + 32 + l], acc);
                }
            }
        }
    }
    #pragma unroll
    for (int off = MTP_DEV_WARP_SIZE / 2; off > 0; off >>= 1) {
        acc += mtp_shfl_xor(acc, off);
    }
    if (active && lane == 0) {
        Y[(size_t) q * M + j] = acc + (bias != nullptr ? bias[row] : 0.0f);
    }
}

// GCN-repacked Q4_K gathered GEMV: vectorized uint4 nibbles + float4 X loads per sub-block
static __global__ __launch_bounds__(256) void mtp_gather_gemv_q4_K_repacked_kernel(
        const uint8_t * __restrict__ base, int K, int V,
        const int32_t * __restrict__ rows, int M,
        const float   * __restrict__ X,
        const float   * __restrict__ bias,
        float         * __restrict__ Y) {
    const int  lane   = threadIdx.x & (MTP_DEV_WARP_SIZE - 1);
    const int  j      = blockIdx.x * (blockDim.x / MTP_DEV_WARP_SIZE) + (threadIdx.x / MTP_DEV_WARP_SIZE);
    const bool active = (j < M);
    const int  q      = blockIdx.y;

    float acc = 0.0f;
    int   row = 0;
    if (active) {
        row = rows[(size_t) q * M + j];
        const float * xq = X + (size_t) q * K;

        const int n_sub      = K >> 5;
        const int n_blocks   = K / QK_K;
        const int64_t nsp    = mtp_repack_nsp(K);
        const size_t nib_len = (size_t) V * nsp * 16;
        const size_t sm_len  = (size_t) V * nsp * 2;
        const size_t dd_off  = mtp_repack_align4(nib_len + sm_len);
        const half2 * dd_row = reinterpret_cast<const half2 *>(base + dd_off) + (size_t) row * n_blocks;

        for (int gsb = lane; gsb < n_sub; gsb += MTP_DEV_WARP_SIZE) {
            const float2 dm = __half22float2(dd_row[gsb >> 3]);
            const uint8_t * sm = base + nib_len + ((size_t) row * nsp + gsb) * 2;
            const float d_s = dm.x * (float) sm[0];
            const float m_s = dm.y * (float) sm[1];
            const uint4 n4  = *reinterpret_cast<const uint4 *>(base + ((size_t) row * nsp + gsb) * 16);
            const uint32_t nw[4] = { n4.x, n4.y, n4.z, n4.w };
            const float4 * x4 = reinterpret_cast<const float4 *>(xq + gsb * 32);

            float sq = 0.0f, sx = 0.0f;
            #pragma unroll
            for (int g = 0; g < 4; ++g) {
                const uint32_t v  = nw[g];
                const float4 xlo  = x4[g];
                const float4 xhi  = x4[4 + g];
                sx += (xlo.x + xlo.y + xlo.z + xlo.w) + (xhi.x + xhi.y + xhi.z + xhi.w);
                sq = fmaf((float)((v >>  0) & 0x0Fu), xlo.x, sq);
                sq = fmaf((float)((v >>  8) & 0x0Fu), xlo.y, sq);
                sq = fmaf((float)((v >> 16) & 0x0Fu), xlo.z, sq);
                sq = fmaf((float)((v >> 24) & 0x0Fu), xlo.w, sq);
                sq = fmaf((float)((v >>  4) & 0x0Fu), xhi.x, sq);
                sq = fmaf((float)((v >> 12) & 0x0Fu), xhi.y, sq);
                sq = fmaf((float)((v >> 20) & 0x0Fu), xhi.z, sq);
                sq = fmaf((float)((v >> 28) & 0x0Fu), xhi.w, sq);
            }
            acc = fmaf(d_s, sq, fmaf(-m_s, sx, acc));
        }
    }
    #pragma unroll
    for (int off = MTP_DEV_WARP_SIZE / 2; off > 0; off >>= 1) {
        acc += mtp_shfl_xor(acc, off);
    }
    if (active && lane == 0) {
        Y[(size_t) q * M + j] = acc + (bias != nullptr ? bias[row] : 0.0f);
    }
}

static __global__ __launch_bounds__(256) void mtp_gather_gemv_q6_K_kernel(
        const block_q6_K * __restrict__ W, int K,
        const int32_t    * __restrict__ rows, int M,
        const float      * __restrict__ X,
        const float      * __restrict__ bias,
        float            * __restrict__ Y) {
    const int  lane   = threadIdx.x & (MTP_DEV_WARP_SIZE - 1);
    const int  j      = blockIdx.x * (blockDim.x / MTP_DEV_WARP_SIZE) + (threadIdx.x / MTP_DEV_WARP_SIZE);
    const bool active = (j < M);
    const int  q      = blockIdx.y;

    float acc = 0.0f;
    int   row = 0;
    if (active) {
        row = rows[(size_t) q * M + j];
        const float * xq = X + (size_t) q * K;
        const int nb = K / QK_K;
        const block_q6_K * wrow = W + (size_t) row * nb;

        if constexpr (MTP_DEV_WARP_SIZE == 32) {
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
    for (int off = MTP_DEV_WARP_SIZE / 2; off > 0; off >>= 1) {
        acc += mtp_shfl_xor(acc, off);
    }
    if (active && lane == 0) {
        Y[(size_t) q * M + j] = acc + (bias != nullptr ? bias[row] : 0.0f);
    }
}

// GCN-repacked Q6_K gathered GEMV: vectorized uint4 nibbles + uint2 h2 + float4 X loads per sub-block
static __global__ __launch_bounds__(256) void mtp_gather_gemv_q6_K_repacked_kernel(
        const uint8_t * __restrict__ base, int K, int V,
        const int32_t * __restrict__ rows, int M,
        const float   * __restrict__ X,
        const float   * __restrict__ bias,
        float         * __restrict__ Y) {
    const int  lane   = threadIdx.x & (MTP_DEV_WARP_SIZE - 1);
    const int  j      = blockIdx.x * (blockDim.x / MTP_DEV_WARP_SIZE) + (threadIdx.x / MTP_DEV_WARP_SIZE);
    const bool active = (j < M);
    const int  q      = blockIdx.y;

    float acc = 0.0f;
    int   row = 0;
    if (active) {
        row = rows[(size_t) q * M + j];
        const float * xq = X + (size_t) q * K;

        const int n_sub      = K >> 5;
        const int n_blocks   = K / QK_K;
        const int64_t nsp    = mtp_repack_nsp(K);
        const size_t nib_len = (size_t) V * nsp * 16;
        const size_t h2_len  = (size_t) V * nsp * 8;
        const size_t sm_len  = (size_t) V * nsp * 2;
        const half * d_row   = reinterpret_cast<const half *>(base + nib_len + h2_len + sm_len) + (size_t) row * n_blocks;

        for (int gsb = lane; gsb < n_sub; gsb += MTP_DEV_WARP_SIZE) {
            const float d = __half2float(d_row[gsb >> 3]);
            const int8_t * sm = reinterpret_cast<const int8_t *>(base + nib_len + h2_len) + ((size_t) row * nsp + gsb) * 2;
            const float sc0 = (float) sm[0];
            const float sc1 = (float) sm[1];
            const uint4 n4 = *reinterpret_cast<const uint4 *>(base + ((size_t) row * nsp + gsb) * 16);
            const uint2 h2 = *reinterpret_cast<const uint2 *>(base + nib_len + ((size_t) row * nsp + gsb) * 8);
            const uint32_t nw[4] = { n4.x, n4.y, n4.z, n4.w };
            const uint8_t hbytes[8] = {
                (uint8_t)(h2.x >>  0), (uint8_t)(h2.x >>  8), (uint8_t)(h2.x >> 16), (uint8_t)(h2.x >> 24),
                (uint8_t)(h2.y >>  0), (uint8_t)(h2.y >>  8), (uint8_t)(h2.y >> 16), (uint8_t)(h2.y >> 24)
            };
            const float4 * x4 = reinterpret_cast<const float4 *>(xq + gsb * 32);

            float s0 = 0.0f, s1 = 0.0f;
            #pragma unroll
            for (int j4 = 0; j4 < 4; ++j4) {
                const uint32_t v  = nw[j4];
                const uint8_t hlo = hbytes[2 * j4];
                const uint8_t hhi = hbytes[2 * j4 + 1];
                const float4 xlo  = x4[j4];
                const float4 xhi  = x4[4 + j4];

                s0 = fmaf((float)((int)(((v >>  0) & 0x0Fu) | (((hlo >> 0) & 3u) << 4)) - 32), xlo.x, s0);
                s0 = fmaf((float)((int)(((v >>  8) & 0x0Fu) | (((hlo >> 2) & 3u) << 4)) - 32), xlo.y, s0);
                s0 = fmaf((float)((int)(((v >> 16) & 0x0Fu) | (((hlo >> 4) & 3u) << 4)) - 32), xlo.z, s0);
                s0 = fmaf((float)((int)(((v >> 24) & 0x0Fu) | (((hlo >> 6) & 3u) << 4)) - 32), xlo.w, s0);

                s1 = fmaf((float)((int)(((v >>  4) & 0x0Fu) | (((hhi >> 0) & 3u) << 4)) - 32), xhi.x, s1);
                s1 = fmaf((float)((int)(((v >> 12) & 0x0Fu) | (((hhi >> 2) & 3u) << 4)) - 32), xhi.y, s1);
                s1 = fmaf((float)((int)(((v >> 20) & 0x0Fu) | (((hhi >> 4) & 3u) << 4)) - 32), xhi.z, s1);
                s1 = fmaf((float)((int)(((v >> 28) & 0x0Fu) | (((hhi >> 6) & 3u) << 4)) - 32), xhi.w, s1);
            }
            acc = fmaf(d, fmaf(sc0, s0, sc1 * s1), acc);
        }
    }
    #pragma unroll
    for (int off = MTP_DEV_WARP_SIZE / 2; off > 0; off >>= 1) {
        acc += mtp_shfl_xor(acc, off);
    }
    if (active && lane == 0) {
        Y[(size_t) q * M + j] = acc + (bias != nullptr ? bias[row] : 0.0f);
    }
}

static __global__ __launch_bounds__(256) void mtp_gather_gemv_q8_0_kernel(
        const block_q8_0 * __restrict__ W, int K,
        const int32_t    * __restrict__ rows, int M,
        const float      * __restrict__ X,
        const float      * __restrict__ bias,
        float            * __restrict__ Y) {
    const int  lane   = threadIdx.x & (MTP_DEV_WARP_SIZE - 1);
    const int  j      = blockIdx.x * (blockDim.x / MTP_DEV_WARP_SIZE) + (threadIdx.x / MTP_DEV_WARP_SIZE);
    const bool active = (j < M);
    const int  q      = blockIdx.y;

    float acc = 0.0f;
    int   row = 0;
    if (active) {
        row = rows[(size_t) q * M + j];
        const float * xq = X + (size_t) q * K;
        const int nb = K / QK8_0;
        const block_q8_0 * wrow = W + (size_t) row * nb;

        constexpr int kBlocksPerStep = MTP_DEV_WARP_SIZE / 8;
        const int blk_in_step = lane >> 3;
        const int sub4        = (lane & 7) << 2;

        for (int b = blk_in_step; b < nb; b += kBlocksPerStep) {
            const block_q8_0 & blk = wrow[b];
            const float d = __half2float(blk.d);
            const float4 xv = *reinterpret_cast<const float4 *>(xq + b * QK8_0 + sub4);
            const int8_t * qs = blk.qs + sub4;
            float s = fmaf((float) qs[0], xv.x,
                      fmaf((float) qs[1], xv.y,
                      fmaf((float) qs[2], xv.z, (float) qs[3] * xv.w)));
            acc = fmaf(d, s, acc);
        }
    }
    #pragma unroll
    for (int off = MTP_DEV_WARP_SIZE / 2; off > 0; off >>= 1) {
        acc += mtp_shfl_xor(acc, off);
    }
    if (active && lane == 0) {
        Y[(size_t) q * M + j] = acc + (bias != nullptr ? bias[row] : 0.0f);
    }
}

static __global__ __launch_bounds__(256) void mtp_gather_gemv_q8_0_repacked_kernel(
        const uint8_t * __restrict__ base, int K, int V,
        const int32_t * __restrict__ rows, int M,
        const float   * __restrict__ X,
        const float   * __restrict__ bias,
        float         * __restrict__ Y) {
    const int  lane   = threadIdx.x & (MTP_DEV_WARP_SIZE - 1);
    const int  j      = blockIdx.x * (blockDim.x / MTP_DEV_WARP_SIZE) + (threadIdx.x / MTP_DEV_WARP_SIZE);
    const bool active = (j < M);
    const int  q      = blockIdx.y;

    float acc = 0.0f;
    int   row = 0;
    if (active) {
        row = rows[(size_t) q * M + j];
        const float * xq = X + (size_t) q * K;

        const int n_sub     = K >> 5;
        const int64_t nsp   = mtp_repack_nsp(K);
        const size_t qs_len = (size_t) V * nsp * 32;
        const half * d_row  = reinterpret_cast<const half *>(base + qs_len) + (size_t) row * nsp;

        for (int gsb = lane; gsb < n_sub; gsb += MTP_DEV_WARP_SIZE) {
            const float d = __half2float(d_row[gsb]);
            const uint4 * q4 = reinterpret_cast<const uint4 *>(base + ((size_t) row * nsp + gsb) * 32);
            const float4 * x4 = reinterpret_cast<const float4 *>(xq + gsb * 32);
            float s = 0.0f;
            #pragma unroll
            for (int half_q = 0; half_q < 2; ++half_q) {
                const uint4 qv = q4[half_q];
                const uint32_t qw[4] = { qv.x, qv.y, qv.z, qv.w };
                #pragma unroll
                for (int g = 0; g < 4; ++g) {
                    const uint32_t v = qw[g];
                    const float4 xv  = x4[half_q * 4 + g];
                    s = fmaf((float)(int8_t)(v >>  0), xv.x, s);
                    s = fmaf((float)(int8_t)(v >>  8), xv.y, s);
                    s = fmaf((float)(int8_t)(v >> 16), xv.z, s);
                    s = fmaf((float)(int8_t)(v >> 24), xv.w, s);
                }
            }
            acc = fmaf(d, s, acc);
        }
    }
    #pragma unroll
    for (int off = MTP_DEV_WARP_SIZE / 2; off > 0; off >>= 1) {
        acc += mtp_shfl_xor(acc, off);
    }
    if (active && lane == 0) {
        Y[(size_t) q * M + j] = acc + (bias != nullptr ? bias[row] : 0.0f);
    }
}

// Vectorized BF16 / F16 gathered GEMV: 4 elements per lane step (uint2 + float4)
template <bool kIsBF16>
static __global__ __launch_bounds__(256) void mtp_gather_gemv_f16_bf16_kernel(
        const uint16_t * __restrict__ W, int K,
        const int32_t  * __restrict__ rows, int M,
        const float    * __restrict__ X,
        const float    * __restrict__ bias,
        float          * __restrict__ Y) {
    const int  lane   = threadIdx.x & (MTP_DEV_WARP_SIZE - 1);
    const int  j      = blockIdx.x * (blockDim.x / MTP_DEV_WARP_SIZE) + (threadIdx.x / MTP_DEV_WARP_SIZE);
    const bool active = (j < M);
    const int  q      = blockIdx.y;

    float acc = 0.0f;
    int   row = 0;
    if (active) {
        row = rows[(size_t) q * M + j];
        const float    * xq   = X + (size_t) q * K;
        const uint16_t * wrow = W + (size_t) row * K;
        const int n4 = K >> 2;
        for (int c4 = lane; c4 < n4; c4 += MTP_DEV_WARP_SIZE) {
            const uint2  w4 = *reinterpret_cast<const uint2  *>(wrow + c4 * 4);
            const float4 xv = *reinterpret_cast<const float4 *>(xq   + c4 * 4);
            if constexpr (kIsBF16) {
                acc = fmaf(__uint_as_float(w4.x << 16),          xv.x, acc);
                acc = fmaf(__uint_as_float(w4.x & 0xFFFF0000u),  xv.y, acc);
                acc = fmaf(__uint_as_float(w4.y << 16),          xv.z, acc);
                acc = fmaf(__uint_as_float(w4.y & 0xFFFF0000u),  xv.w, acc);
            } else {
                const float2 f0 = __half22float2(*reinterpret_cast<const half2 *>(&w4.x));
                const float2 f1 = __half22float2(*reinterpret_cast<const half2 *>(&w4.y));
                acc = fmaf(f0.x, xv.x, acc);
                acc = fmaf(f0.y, xv.y, acc);
                acc = fmaf(f1.x, xv.z, acc);
                acc = fmaf(f1.y, xv.w, acc);
            }
        }
    }
    #pragma unroll
    for (int off = MTP_DEV_WARP_SIZE / 2; off > 0; off >>= 1) {
        acc += mtp_shfl_xor(acc, off);
    }
    if (active && lane == 0) {
        Y[(size_t) q * M + j] = acc + (bias != nullptr ? bias[row] : 0.0f);
    }
}

bool ggml_cuda_internal_mtp_gather_gemv_supported(const ggml_tensor * op) {
    const ggml_tensor * w    = op->src[0];
    const ggml_tensor * x    = op->src[1];
    const ggml_tensor * ids  = op->src[2];
    const ggml_tensor * bias = op->src[3];
    if (w == nullptr || x == nullptr || ids == nullptr) {
        return false;
    }
    if (w->type != GGML_TYPE_Q4_K && w->type != GGML_TYPE_Q6_K && w->type != GGML_TYPE_Q8_0 &&
        w->type != GGML_TYPE_BF16 && w->type != GGML_TYPE_F16) {
        return false;
    }
    if (x->type != GGML_TYPE_F32 || ids->type != GGML_TYPE_I32 || op->type != GGML_TYPE_F32) {
        return false;
    }
    if (w->view_src != nullptr || !ggml_is_contiguous(w) || !ggml_is_contiguous(x) ||
        !ggml_is_contiguous(ids) || !ggml_is_contiguous(op)) {
        return false;
    }
    if ((x->view_offs % 16) != 0 || (ids->view_offs % 4) != 0 || (op->view_offs % 4) != 0) {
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
    if (bias != nullptr) {
        if (bias->type != GGML_TYPE_F32 || !ggml_is_contiguous(bias) || (bias->view_offs % 4) != 0 ||
            ggml_n_dims(bias) != 1 || bias->ne[0] != V) {
            return false;
        }
    }
    if (K < 32 || K > INT32_MAX || (K % 32 != 0) ||
        ((w->type == GGML_TYPE_Q4_K || w->type == GGML_TYPE_Q6_K) && (K % QK_K != 0))) {
        return false;
    }
    if (V < 1 || M < 1 || M > INT32_MAX - 8 || N < 1 || N > 65535) {
        return false;
    }
    return x->ne[0] == K && x->ne[1] == N && op->ne[0] == M && op->ne[1] == N;
}

void ggml_cuda_internal_mtp_gather_gemv(ggml_backend_cuda_context & ctx, ggml_tensor * dst) {
    const ggml_tensor * w    = dst->src[0];
    const ggml_tensor * x    = dst->src[1];
    const ggml_tensor * ids  = dst->src[2];
    const ggml_tensor * bias = dst->src[3];
    const int K = (int) w->ne[0];
    const int V = (int) w->ne[1];
    const int M = (int) ids->ne[0];
    const int N = (int) ids->ne[1];
    const float * bias_ptr = bias != nullptr ? (const float *) bias->data : nullptr;
    const int warp_size    = ggml_cuda_info().devices[ctx.device].warp_size;
    const int rows_per_blk = 256 / warp_size;
    const dim3 grid((M + rows_per_blk - 1) / rows_per_blk, N);
    const bool is_repacked = w->buffer != nullptr && ggml_backend_buft_is_cuda_repack(ggml_backend_buffer_get_type(w->buffer));

    if (w->type == GGML_TYPE_Q6_K) {
        if (is_repacked) {
            mtp_gather_gemv_q6_K_repacked_kernel<<<grid, 256, 0, ctx.stream()>>>(
                (const uint8_t *) w->data, K, V, (const int32_t *) ids->data, M,
                (const float *) x->data, bias_ptr, (float *) dst->data);
        } else {
            mtp_gather_gemv_q6_K_kernel<<<grid, 256, 0, ctx.stream()>>>(
                (const block_q6_K *) w->data, K, (const int32_t *) ids->data, M,
                (const float *) x->data, bias_ptr, (float *) dst->data);
        }
    } else if (w->type == GGML_TYPE_Q8_0) {
        if (is_repacked) {
            mtp_gather_gemv_q8_0_repacked_kernel<<<grid, 256, 0, ctx.stream()>>>(
                (const uint8_t *) w->data, K, V, (const int32_t *) ids->data, M,
                (const float *) x->data, bias_ptr, (float *) dst->data);
        } else {
            mtp_gather_gemv_q8_0_kernel<<<grid, 256, 0, ctx.stream()>>>(
                (const block_q8_0 *) w->data, K, (const int32_t *) ids->data, M,
                (const float *) x->data, bias_ptr, (float *) dst->data);
        }
    } else if (w->type == GGML_TYPE_Q4_K) {
        if (is_repacked) {
            mtp_gather_gemv_q4_K_repacked_kernel<<<grid, 256, 0, ctx.stream()>>>(
                (const uint8_t *) w->data, K, V, (const int32_t *) ids->data, M,
                (const float *) x->data, bias_ptr, (float *) dst->data);
        } else {
            mtp_gather_gemv_q4_K_kernel<<<grid, 256, 0, ctx.stream()>>>(
                (const block_q4_K *) w->data, K, (const int32_t *) ids->data, M,
                (const float *) x->data, bias_ptr, (float *) dst->data);
        }
    } else if (w->type == GGML_TYPE_BF16) {
        mtp_gather_gemv_f16_bf16_kernel<true><<<grid, 256, 0, ctx.stream()>>>(
            (const uint16_t *) w->data, K, (const int32_t *) ids->data, M,
            (const float *) x->data, bias_ptr, (float *) dst->data);
    } else {
        mtp_gather_gemv_f16_bf16_kernel<false><<<grid, 256, 0, ctx.stream()>>>(
            (const uint16_t *) w->data, K, (const int32_t *) ids->data, M,
            (const float *) x->data, bias_ptr, (float *) dst->data);
    }
    CUDA_CHECK(cudaGetLastError());
}

// ----------------------------------------------------------------------------
// Op 4: mtp_shortlist_topk (256 threads, native wave width, up to 8 regs/thread)
// ----------------------------------------------------------------------------
static __global__ __launch_bounds__(256) void mtp_shortlist_topk_kernel(
        const float   * __restrict__ logits,
        const int32_t * __restrict__ ids,
        int M, int k_top,
        float         * __restrict__ out_packed) {
    constexpr int kThreads  = 256;
    constexpr int kNumWaves = kThreads / MTP_DEV_WARP_SIZE; // 8 on wave32, 4 on wave64
    constexpr int kMaxRegs  = 8;
    __shared__ float s_v[kNumWaves];
    __shared__ int   s_i[kNumWaves];
    __shared__ int   s_pick;
    __shared__ int   s_chosen[64];

    const int q = blockIdx.x;
    logits     += (size_t) q * M;
    ids        += (size_t) q * M;
    out_packed += (size_t) q * (2 * k_top);

    const int tid  = threadIdx.x;
    const int lane = tid & (MTP_DEV_WARP_SIZE - 1);
    const int wave = tid / MTP_DEV_WARP_SIZE;

    if (M <= kMaxRegs * kThreads) {
        float vr[kMaxRegs];
        int   ir[kMaxRegs];
        #pragma unroll
        for (int u = 0; u < kMaxRegs; ++u) {
            const int idx = tid + u * kThreads;
            float v = (idx < M) ? logits[idx] : -INFINITY;
            if (isnan(v)) v = -INFINITY;
            vr[u] = v;
            ir[u] = (idx < M) ? idx : 0x7fffffff;
        }

        for (int r = 0; r < k_top; ++r) {
            float bv = vr[0];
            int   bi = ir[0];
            #pragma unroll
            for (int u = 1; u < kMaxRegs; ++u) {
                if (vr[u] > bv || (vr[u] == bv && ir[u] < bi)) {
                    bv = vr[u];
                    bi = ir[u];
                }
            }
            #pragma unroll
            for (int off = MTP_DEV_WARP_SIZE / 2; off > 0; off >>= 1) {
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
            #pragma unroll
            for (int u = 0; u < kMaxRegs; ++u) {
                if (ir[u] == pick) {
                    vr[u] = -INFINITY;
                    ir[u] = 0x7fffffff;
                }
            }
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
            for (int off = MTP_DEV_WARP_SIZE / 2; off > 0; off >>= 1) {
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

    mtp_shortlist_topk_kernel<<<N, 256, 0, ctx.stream()>>>(
        (const float *) logits->data, (const int32_t *) ids->data, M, k_top, (float *) dst->data);
    CUDA_CHECK(cudaGetLastError());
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
    CUDA_CHECK(cudaGetLastError());
}

// ----------------------------------------------------------------------------
// Op 6: dspark_markov_build (2-bit {-3,-1,+1,+3} sign+mag table + pre-permuted bias)
//   src[0]: W_m2 (BF16, F16, or canonical Q8_0, [R, V_m2])
//   src[1]: b_m2 (optional F32 [V_m2])
//   dst:    I32 [V_pad, 2 * (R/32) + 3]
// ----------------------------------------------------------------------------
static constexpr int DSPARK_MAX_MARKOV_WORDS = 32; // R <= 1024
static constexpr int DSPARK_MAX_MARKOV_R     = DSPARK_MAX_MARKOV_WORDS * 32;

template <int kMode> // 0=BF16, 1=F16, 2=Q8_0
static __global__ void dspark_markov_build_kernel(
        const void  * __restrict__ W_raw,
        const float * __restrict__ bias,
        int V, int R, int n_waves, int V_pad,
        uint32_t    * __restrict__ table) {
    const int slot = blockIdx.x * blockDim.x + threadIdx.x;
    if (slot >= V_pad) {
        return;
    }
    const int wave    = slot >> 8;
    const int local   = slot & 255;
    const int row     = local * n_waves + wave;
    const int n_words = R >> 5;

    if (row >= V) {
        for (int w = 0; w < 2 * n_words + 3; ++w) {
            table[(size_t) w * V_pad + slot] = 0u;
        }
        return;
    }

    auto read_elem = [&](int c) -> float {
        if constexpr (kMode == 0) {
            const uint16_t u = reinterpret_cast<const uint16_t *>(W_raw)[(size_t) row * R + c];
            return __uint_as_float((uint32_t) u << 16);
        } else if constexpr (kMode == 1) {
            const half h = reinterpret_cast<const half *>(W_raw)[(size_t) row * R + c];
            return __half2float(h);
        } else {
            const int nb = R / QK8_0;
            const block_q8_0 & blk = reinterpret_cast<const block_q8_0 *>(W_raw)[(size_t) row * nb + (c >> 5)];
            return __half2float(blk.d) * (float) blk.qs[c & 31];
        }
    };

    float abs_sum = 0.0f;
    for (int c = 0; c < R; ++c) {
        const float v = read_elem(c);
        if (isfinite(v)) {
            abs_sum += fabsf(v);
        }
    }
    const float thresh = 1.23f * (abs_sum / (float) R);

    int hi_cnt = 0;
    for (int w = 0; w < n_words; ++w) {
        uint32_t sgn_w = 0u;
        uint32_t hi_w  = 0u;
        const int c_base = w << 5;
        #pragma unroll
        for (int i = 0; i < 32; ++i) {
            const float vf = read_elem(c_base + i);
            const float v  = isfinite(vf) ? vf : 0.0f;
            if (v >= 0.0f) {
                sgn_w |= (1u << i);
            }
            if (fabsf(v) > thresh) {
                hi_w |= (1u << i);
            }
        }
        hi_cnt += __popc(hi_w);
        table[(size_t) w * V_pad + slot]             = sgn_w;
        table[(size_t)(n_words + w) * V_pad + slot]  = hi_w;
    }

    const float sc = abs_sum / (float)(R + 2 * hi_cnt);
    const float bv = (bias != nullptr) ? bias[row] : 0.0f;
    table[(size_t)(2 * n_words + 0) * V_pad + slot] = (uint32_t) hi_cnt;
    reinterpret_cast<float *>(table + (size_t)(2 * n_words + 1) * V_pad)[slot] = isfinite(sc) ? sc : 0.0f;
    reinterpret_cast<float *>(table + (size_t)(2 * n_words + 2) * V_pad)[slot] = isfinite(bv) ? bv : 0.0f;
}

bool ggml_cuda_internal_dspark_markov_build_supported(const ggml_tensor * op) {
    const ggml_tensor * w = op->src[0];
    const ggml_tensor * b = op->src[1];
    if (w == nullptr || op->type != GGML_TYPE_I32) {
        return false;
    }
    if (w->type != GGML_TYPE_BF16 && w->type != GGML_TYPE_F16 && w->type != GGML_TYPE_Q8_0) {
        return false;
    }
    if (w->buffer != nullptr && ggml_backend_buft_is_cuda_repack(ggml_backend_buffer_get_type(w->buffer))) {
        return false;
    }
    if (w->view_src != nullptr || !ggml_is_contiguous(w) || !ggml_is_contiguous(op) || (op->view_offs % 4) != 0) {
        return false;
    }
    if (ggml_n_dims(w) != 2 || op->ne[2] != 1 || op->ne[3] != 1) {
        return false;
    }
    const int64_t R = w->ne[0];
    const int64_t V = w->ne[1];
    if (R < 32 || R > DSPARK_MAX_MARKOV_R || (R % 32 != 0)) {
        return false;
    }
    if (V < MTP_ROWS_PER_WAVE || V > op->ne[0] || op->ne[0] > INT32_MAX - 2048 ||
        (op->ne[0] % MTP_ROWS_PER_WAVE != 0)) {
        return false;
    }
    if (b != nullptr) {
        if (b->type != GGML_TYPE_F32 || !ggml_is_contiguous(b) || (b->view_offs % 4) != 0 ||
            ggml_n_dims(b) != 1 || b->ne[0] != V) {
            return false;
        }
    }
    return op->ne[1] == 2 * (R / 32) + 3;
}

void ggml_cuda_internal_dspark_markov_build(ggml_backend_cuda_context & ctx, ggml_tensor * dst) {
    const ggml_tensor * w = dst->src[0];
    const ggml_tensor * b = dst->src[1];
    const int R       = (int) w->ne[0];
    const int V       = (int) w->ne[1];
    const int V_pad   = (int) dst->ne[0];
    const int n_waves = V_pad / MTP_ROWS_PER_WAVE;
    const int blocks  = (V_pad + 255) / 256;
    const float * b_ptr = b != nullptr ? (const float *) b->data : nullptr;

    if (w->type == GGML_TYPE_BF16) {
        dspark_markov_build_kernel<0><<<blocks, 256, 0, ctx.stream()>>>(
            w->data, b_ptr, V, R, n_waves, V_pad, (uint32_t *) dst->data);
    } else if (w->type == GGML_TYPE_F16) {
        dspark_markov_build_kernel<1><<<blocks, 256, 0, ctx.stream()>>>(
            w->data, b_ptr, V, R, n_waves, V_pad, (uint32_t *) dst->data);
    } else {
        dspark_markov_build_kernel<2><<<blocks, 256, 0, ctx.stream()>>>(
            w->data, b_ptr, V, R, n_waves, V_pad, (uint32_t *) dst->data);
    }
    CUDA_CHECK(cudaGetLastError());
}

// ----------------------------------------------------------------------------
// Op 7: mtp_sign_scores (calibrated FP16 approximate logits in wave-interleaved order)
//   src[0]: mtp_sign_table (I32 [V_pad, K/32 + 1])
//   src[1]: x              (F32 [K, N])
//   op_params[+0]: int32_t use_hadamard   (0 = unrotated 3.0*sigma, 1 = Hadamard 2.40*sigma)
//   op_params[+1]: int32_t calibrate_gain (0 = raw 1.0x, 1 = Gaussian 1b gain pi/2 = 1.5707963)
//   dst:    F16 [V_pad, N]
// ----------------------------------------------------------------------------
template <int kR, int kFixedWords>
static __global__ __launch_bounds__(256, 2) void mtp_sign_scores_bitslice3_kernel(
        const uint32_t * __restrict__ table,
        int K, int n_waves, int V_pad,
        const float    * __restrict__ x,
        int rows,
        half           * __restrict__ out_f16,
        float clip_sigma,
        float gain_mul) {
    constexpr int kThreads     = 256;
    constexpr int kBits        = 3;
    constexpr int kWavesPerBlk = kThreads / MTP_DEV_WARP_SIZE;
    constexpr int kRowsPerThr  = MTP_ROWS_PER_WAVE / MTP_DEV_WARP_SIZE;
    constexpr int kRowsPerBlk  = kWavesPerBlk * MTP_ROWS_PER_WAVE;
    constexpr int kLdsWords    = (kFixedWords > 0 && kFixedWords <= MTP_MAX_WORDS) ? kFixedWords : MTP_MAX_WORDS;
    static_assert(kRowsPerThr % 4 == 0, "kRowsPerThr must be a multiple of 4 for uint4 loads");

    __shared__ uint32_t s_nxb[kLdsWords * kR * kBits];
    __shared__ float    s_reduce[kWavesPerBlk * kR];

    const int tid     = threadIdx.x;
    const int lane    = tid & (MTP_DEV_WARP_SIZE - 1);
    const int wave    = tid / MTP_DEV_WARP_SIZE;
    const int n_words = (kFixedWords > 0) ? kFixedWords : (K >> 5);

    float scale_dn[kR];
    float inv_clip[kR];
    float q_unit[kR];
    #pragma unroll
    for (int r = 0; r < kR; ++r) {
        const float * xp = x + (size_t)(r < rows ? r : 0) * K;
        float ma = 0.0f;
        for (int c = tid; c < K; c += kThreads) {
            const float v = xp[c];
            if (isfinite(v)) {
                ma = fmaxf(ma, fabsf(v));
            }
        }
        #pragma unroll
        for (int off = MTP_DEV_WARP_SIZE / 2; off > 0; off >>= 1) {
            ma = fmaxf(ma, mtp_shfl_xor(ma, off));
        }
        if (lane == 0) {
            s_reduce[r * kWavesPerBlk + wave] = ma;
        }
    }
    __syncthreads();
    #pragma unroll
    for (int r = 0; r < kR; ++r) {
        float ma = 0.0f;
        #pragma unroll
        for (int w = 0; w < kWavesPerBlk; ++w) {
            ma = fmaxf(ma, s_reduce[r * kWavesPerBlk + w]);
        }
        if (ma <= 1e-35f) {
            scale_dn[r] = 0.0f;
        } else if (ma > 1e16f) {
            scale_dn[r] = 1e-23f;
        } else if (ma < 1e-16f) {
            scale_dn[r] = 1e23f;
        } else {
            scale_dn[r] = 1.0f;
        }
    }
    __syncthreads();
    #pragma unroll
    for (int r = 0; r < kR; ++r) {
        const float * xp = x + (size_t)(r < rows ? r : 0) * K;
        const float sd = scale_dn[r];
        float ss = 0.0f;
        if (sd > 0.0f) {
            for (int c = tid; c < K; c += kThreads) {
                const float v = xp[c];
                if (isfinite(v)) {
                    const float vs = v * sd;
                    ss = fmaf(vs, vs, ss);
                }
            }
        }
        #pragma unroll
        for (int off = MTP_DEV_WARP_SIZE / 2; off > 0; off >>= 1) {
            ss += mtp_shfl_xor(ss, off);
        }
        if (lane == 0) {
            s_reduce[r * kWavesPerBlk + wave] = ss;
        }
    }
    __syncthreads();
    #pragma unroll
    for (int r = 0; r < kR; ++r) {
        float ss = 0.0f;
        #pragma unroll
        for (int w = 0; w < kWavesPerBlk; ++w) {
            ss += s_reduce[r * kWavesPerBlk + w];
        }
        if (scale_dn[r] == 0.0f || !isfinite(ss) || ss <= 0.0f) {
            scale_dn[r] = 0.0f;
            inv_clip[r] = 0.0f;
            q_unit[r]   = 0.0f;
        } else {
            const float rms_s = sqrtf(fmaxf(ss / (float) K, 1e-30f));
            inv_clip[r] = 4.0f / (clip_sigma * rms_s);
            q_unit[r]   = (clip_sigma * gain_mul * rms_s) / (8.0f * scale_dn[r]);
        }
    }
    __syncthreads();

    const int total_wq = n_words * kR;
    for (int t = tid; t < total_wq; t += kThreads) {
        const int wi = t / kR;
        const int r  = t % kR;
        const float * xp = x + (size_t)(r < rows ? r : 0) * K + (wi << 5);
        const float sd  = scale_dn[r];
        const float inv = inv_clip[r];
        uint32_t p0 = 0u, p1 = 0u, p2 = 0u;
        #pragma unroll
        for (int i = 0; i < 32; ++i) {
            const float vf = xp[i];
            const float vn = isfinite(vf) ? (vf * sd) * inv : 0.0f;
            int k = (int) floorf(vn + 4.0f);
            k = (k < 0) ? 0 : ((k > 7) ? 7 : k);
            const uint32_t bit = 1u << i;
            if (k & 1) p0 |= bit;
            if (k & 2) p1 |= bit;
            if (k & 4) p2 |= bit;
        }
        const int base = (wi * kR + r) * kBits;
        s_nxb[base + 0] = ~p0;
        s_nxb[base + 1] = ~p1;
        s_nxb[base + 2] = ~p2;
    }
    __syncthreads();

    const float * scale  = reinterpret_cast<const float *>(table + (size_t) n_words * V_pad);
    const int num_chunks = (V_pad + kRowsPerBlk - 1) / kRowsPerBlk;
    const int K_eff      = n_words * 32;
    const int K_bias     = K_eff * 7;

    for (int chunk = blockIdx.x; chunk < num_chunks; chunk += gridDim.x) {
        const int wave_global = chunk * kWavesPerBlk + wave;
        if (wave_global >= n_waves) {
            continue;
        }
        const int sbase = wave_global * MTP_ROWS_PER_WAVE + lane * kRowsPerThr;

        float scores[kR][kRowsPerThr];

        if constexpr (kR <= 2) {
            int acc[kRowsPerThr][kR][kBits];
            #pragma unroll
            for (int u = 0; u < kRowsPerThr; ++u) {
                #pragma unroll
                for (int r = 0; r < kR; ++r) {
                    acc[u][r][0] = 0;
                    acc[u][r][1] = 0;
                    acc[u][r][2] = 0;
                }
            }
            for (int wi = 0; wi < n_words; ++wi) {
                const size_t woff = (size_t) wi * V_pad;
                uint32_t nxb[kR][kBits];
                #pragma unroll
                for (int r = 0; r < kR; ++r) {
                    const int base = (wi * kR + r) * kBits;
                    nxb[r][0] = s_nxb[base + 0];
                    nxb[r][1] = s_nxb[base + 1];
                    nxb[r][2] = s_nxb[base + 2];
                }
                #pragma unroll
                for (int u = 0; u < kRowsPerThr; u += 4) {
                    const uint4 p4 = *reinterpret_cast<const uint4 *>(table + woff + sbase + u);
                    const uint32_t ws[4] = { p4.x, p4.y, p4.z, p4.w };
                    #pragma unroll
                    for (int s = 0; s < 4; ++s) {
                        const uint32_t wd = ws[s];
                        #pragma unroll
                        for (int r = 0; r < kR; ++r) {
                            acc[u + s][r][0] += __popc(wd ^ nxb[r][0]);
                            acc[u + s][r][1] += __popc(wd ^ nxb[r][1]);
                            acc[u + s][r][2] += __popc(wd ^ nxb[r][2]);
                        }
                    }
                }
            }
            #pragma unroll
            for (int u = 0; u < kRowsPerThr; ++u) {
                #pragma unroll
                for (int r = 0; r < kR; ++r) {
                    const int tot = (2 * acc[u][r][0] - K_eff)
                                  + ((2 * acc[u][r][1] - K_eff) << 1)
                                  + ((2 * acc[u][r][2] - K_eff) << 2);
                    scores[r][u] = (float) tot;
                }
            }
        } else {
            int acc[kRowsPerThr][kR];
            #pragma unroll
            for (int u = 0; u < kRowsPerThr; ++u) {
                #pragma unroll
                for (int r = 0; r < kR; ++r) {
                    acc[u][r] = 0;
                }
            }
            for (int wi = 0; wi < n_words; ++wi) {
                const size_t woff = (size_t) wi * V_pad;
                uint32_t wreg[kRowsPerThr];
                #pragma unroll
                for (int u = 0; u < kRowsPerThr; u += 4) {
                    const uint4 p4 = *reinterpret_cast<const uint4 *>(table + woff + sbase + u);
                    wreg[u + 0] = p4.x;
                    wreg[u + 1] = p4.y;
                    wreg[u + 2] = p4.z;
                    wreg[u + 3] = p4.w;
                }
                #pragma unroll
                for (int r = 0; r < kR; ++r) {
                    const int base = (wi * kR + r) * kBits;
                    const uint32_t nxb0 = s_nxb[base + 0];
                    const uint32_t nxb1 = s_nxb[base + 1];
                    const uint32_t nxb2 = s_nxb[base + 2];
                    #pragma unroll
                    for (int u = 0; u < kRowsPerThr; ++u) {
                        const uint32_t wd = wreg[u];
                        acc[u][r] += __popc(wd ^ nxb0)
                                   + (__popc(wd ^ nxb1) << 1)
                                   + (__popc(wd ^ nxb2) << 2);
                    }
                }
            }
            #pragma unroll
            for (int u = 0; u < kRowsPerThr; ++u) {
                #pragma unroll
                for (int r = 0; r < kR; ++r) {
                    scores[r][u] = (float)(2 * acc[u][r] - K_bias);
                }
            }
        }

        float sc[kRowsPerThr];
        #pragma unroll
        for (int u = 0; u < kRowsPerThr; u += 4) {
            const float4 s4 = *reinterpret_cast<const float4 *>(scale + sbase + u);
            sc[u + 0] = s4.x;
            sc[u + 1] = s4.y;
            sc[u + 2] = s4.z;
            sc[u + 3] = s4.w;
        }

        #pragma unroll
        for (int r = 0; r < kR; ++r) {
            if (r >= rows) {
                break;
            }
            const float qu = q_unit[r];
            half * out_r = out_f16 + (size_t) r * V_pad + sbase;
            #pragma unroll
            for (int u = 0; u < kRowsPerThr; u += 2) {
                float v0 = sc[u + 0] * qu * scores[r][u + 0];
                float v1 = sc[u + 1] * qu * scores[r][u + 1];
                v0 = isnan(v0) ? 0.0f : fminf(fmaxf(v0, -65504.0f), 65504.0f);
                v1 = isnan(v1) ? 0.0f : fminf(fmaxf(v1, -65504.0f), 65504.0f);
                *reinterpret_cast<half2 *>(out_r + u) = __floats2half2_rn(v0, v1);
            }
        }
    }
}

template <int kR>
static void dispatch_sign_scores_words(
        cudaStream_t stream, int grid,
        const uint32_t * table, int K, int n_waves, int V_pad,
        const float * x, int rows, half * out_f16, float clip_sigma, float gain_mul) {
    const int n_words = K / 32;
    switch (n_words) {
        case 64:
            mtp_sign_scores_bitslice3_kernel<kR, 64><<<grid, 256, 0, stream>>>(
                table, K, n_waves, V_pad, x, rows, out_f16, clip_sigma, gain_mul);
            break;
        case 72:
            mtp_sign_scores_bitslice3_kernel<kR, 72><<<grid, 256, 0, stream>>>(
                table, K, n_waves, V_pad, x, rows, out_f16, clip_sigma, gain_mul);
            break;
        case 128:
            mtp_sign_scores_bitslice3_kernel<kR, 128><<<grid, 256, 0, stream>>>(
                table, K, n_waves, V_pad, x, rows, out_f16, clip_sigma, gain_mul);
            break;
        case 160:
            mtp_sign_scores_bitslice3_kernel<kR, 160><<<grid, 256, 0, stream>>>(
                table, K, n_waves, V_pad, x, rows, out_f16, clip_sigma, gain_mul);
            break;
        case 208:
            mtp_sign_scores_bitslice3_kernel<kR, 208><<<grid, 256, 0, stream>>>(
                table, K, n_waves, V_pad, x, rows, out_f16, clip_sigma, gain_mul);
            break;
        default:
            mtp_sign_scores_bitslice3_kernel<kR, 0><<<grid, 256, 0, stream>>>(
                table, K, n_waves, V_pad, x, rows, out_f16, clip_sigma, gain_mul);
            break;
    }
}

bool ggml_cuda_internal_mtp_sign_scores_supported(const ggml_tensor * op) {
    const ggml_tensor * table = op->src[0];
    const ggml_tensor * x     = op->src[1];
    if (table == nullptr || x == nullptr) {
        return false;
    }
    if (table->type != GGML_TYPE_I32 || x->type != GGML_TYPE_F32 || op->type != GGML_TYPE_F16) {
        return false;
    }
    if (!ggml_is_contiguous(table) || !ggml_is_contiguous(x) || !ggml_is_contiguous(op)) {
        return false;
    }
    if ((table->view_offs % 16) != 0 || (x->view_offs % 4) != 0 || (op->view_offs % 8) != 0) {
        return false;
    }
    if (ggml_n_dims(table) != 2 || ggml_n_dims(x) > 2 || op->ne[2] != 1 || op->ne[3] != 1) {
        return false;
    }
    const int32_t use_hadamard   = op->op_params[GGML_INTERNAL_OP_PARAMS + 0];
    const int32_t calibrate_gain = op->op_params[GGML_INTERNAL_OP_PARAMS + 1];
    if ((use_hadamard != 0 && use_hadamard != 1) || (calibrate_gain != 0 && calibrate_gain != 1)) {
        return false;
    }
    const int64_t K     = x->ne[0];
    const int64_t N     = x->ne[1];
    const int64_t V_pad = table->ne[0];
    if (V_pad < MTP_ROWS_PER_WAVE || (V_pad % MTP_ROWS_PER_WAVE != 0) || V_pad > INT32_MAX - 2048) {
        return false;
    }
    if (K < 32 || K > MTP_MAX_K || (K % 32 != 0)) {
        return false;
    }
    if (N < 1 || N > 65535) {
        return false;
    }
    return table->ne[1] == (K / 32) + 1 && op->ne[0] == V_pad && op->ne[1] == N;
}

void ggml_cuda_internal_mtp_sign_scores(ggml_backend_cuda_context & ctx, ggml_tensor * dst) {
    const ggml_tensor * table = dst->src[0];
    const ggml_tensor * x     = dst->src[1];
    const int K              = (int) x->ne[0];
    const int N              = (int) x->ne[1];
    const int V_pad          = (int) table->ne[0];
    const int n_waves        = V_pad / MTP_ROWS_PER_WAVE;
    const int use_hadamard   = dst->op_params[GGML_INTERNAL_OP_PARAMS + 0];
    const int calibrate_gain = dst->op_params[GGML_INTERNAL_OP_PARAMS + 1];
    const float clip_sigma   = use_hadamard ? 2.40f : 3.0f;
    const float gain_mul     = calibrate_gain ? 1.5707963f : 1.0f;

    const int warp_size    = ggml_cuda_info().devices[ctx.device].warp_size;
    const int rows_per_blk = (256 / warp_size) * MTP_ROWS_PER_WAVE;
    const int grid         = (V_pad + rows_per_blk - 1) / rows_per_blk;

    const int rot_tile = use_hadamard ? std::min(N, 64) : N;
    ggml_cuda_pool_alloc<float> x_rot_buf(ctx.pool());
    if (use_hadamard) {
        x_rot_buf.alloc((size_t) rot_tile * (size_t) K);
    }
    const size_t smem = (size_t) K * sizeof(float);

    for (int t0 = 0; t0 < N; t0 += rot_tile) {
        const int tn = std::min(rot_tile, N - t0);
        const float * x_base = (const float *) x->data + (size_t) t0 * K;
        if (use_hadamard) {
            mtp_hadamard_rotate_x_kernel<<<tn, 256, smem, ctx.stream()>>>(
                x_base, x_rot_buf.get(), K, tn);
            CUDA_CHECK(cudaGetLastError());
            x_base = x_rot_buf.get();
        }
        for (int q0 = 0; q0 < tn; q0 += 8) {
            const int rows = std::min(8, tn - q0);
            const float * xq = x_base             + (size_t) q0 * K;
            half        * oq = (half *) dst->data + (size_t)(t0 + q0) * V_pad;
            if (rows == 1) {
                dispatch_sign_scores_words<1>(ctx.stream(), grid, (const uint32_t *) table->data, K, n_waves, V_pad, xq, rows, oq, clip_sigma, gain_mul);
            } else if (rows == 2) {
                dispatch_sign_scores_words<2>(ctx.stream(), grid, (const uint32_t *) table->data, K, n_waves, V_pad, xq, rows, oq, clip_sigma, gain_mul);
            } else if (rows <= 4) {
                dispatch_sign_scores_words<4>(ctx.stream(), grid, (const uint32_t *) table->data, K, n_waves, V_pad, xq, rows, oq, clip_sigma, gain_mul);
            } else {
                dispatch_sign_scores_words<8>(ctx.stream(), grid, (const uint32_t *) table->data, K, n_waves, V_pad, xq, rows, oq, clip_sigma, gain_mul);
            }
        }
        CUDA_CHECK(cudaGetLastError());
    }
}

// ----------------------------------------------------------------------------
// Op 8: dspark_joint_shortlist (2-bit Markov sketch + precomputed FP16 approx_base + bias)
//   src[0]: dspark_markov_sign_table (I32 [V_pad, 2*(R/32) + 3])
//   src[1]: markov                   (F32 [R, N])
//   src[2]: approx_base              (F16 [V_pad, N], wave-interleaved slot order)
//   op_params[+0]: int32_t V_limit
//   op_params[+1]: int32_t k_per_wave     (1 or 2)
//   op_params[+2]: int32_t calibrate_gain (0 = raw 1.0x, 1 = Gaussian 2b gain 1.1632)
//   dst:    I32 [n_waves * k_per_wave, N]
// ----------------------------------------------------------------------------
template <int kR, int kPerWave, int kFixedWords>
static __global__ __launch_bounds__(256, 2) void dspark_joint_shortlist_kernel(
        const uint32_t * __restrict__ table,
        int V_limit, int R, int n_waves, int V_pad,
        const float    * __restrict__ m,
        const half     * __restrict__ approx_base,
        int rows,
        int32_t        * __restrict__ ids,
        int ld_ids,
        float gain_mul) {
    constexpr int kThreads     = 256;
    constexpr int kBits        = 3;
    constexpr int kWavesPerBlk = kThreads / MTP_DEV_WARP_SIZE;
    constexpr int kRowsPerThr  = MTP_ROWS_PER_WAVE / MTP_DEV_WARP_SIZE;
    constexpr int kRowsPerBlk  = kWavesPerBlk * MTP_ROWS_PER_WAVE;
    constexpr int kLdsWords    = (kFixedWords > 0 && kFixedWords <= DSPARK_MAX_MARKOV_WORDS) ? kFixedWords : DSPARK_MAX_MARKOV_WORDS;
    static_assert(kRowsPerThr % 4 == 0, "kRowsPerThr must be a multiple of 4 for uint4 loads");

    __shared__ uint32_t s_nxb[kLdsWords * kR * kBits];
    __shared__ float    s_reduce[kWavesPerBlk * kR];

    const int tid     = threadIdx.x;
    const int lane    = tid & (MTP_DEV_WARP_SIZE - 1);
    const int wave    = tid / MTP_DEV_WARP_SIZE;
    const int n_words = (kFixedWords > 0) ? kFixedWords : (R >> 5);

    float scale_dn[kR];
    float inv_clip[kR];
    float q_unit[kR];
    #pragma unroll
    for (int r = 0; r < kR; ++r) {
        const float * mp = m + (size_t)(r < rows ? r : 0) * R;
        float ma = 0.0f;
        for (int c = tid; c < R; c += kThreads) {
            const float v = mp[c];
            if (isfinite(v)) {
                ma = fmaxf(ma, fabsf(v));
            }
        }
        #pragma unroll
        for (int off = MTP_DEV_WARP_SIZE / 2; off > 0; off >>= 1) {
            ma = fmaxf(ma, mtp_shfl_xor(ma, off));
        }
        if (lane == 0) {
            s_reduce[r * kWavesPerBlk + wave] = ma;
        }
    }
    __syncthreads();
    #pragma unroll
    for (int r = 0; r < kR; ++r) {
        float ma = 0.0f;
        #pragma unroll
        for (int w = 0; w < kWavesPerBlk; ++w) {
            ma = fmaxf(ma, s_reduce[r * kWavesPerBlk + w]);
        }
        if (ma <= 1e-35f) {
            scale_dn[r] = 0.0f;
        } else if (ma > 1e16f) {
            scale_dn[r] = 1e-23f;
        } else if (ma < 1e-16f) {
            scale_dn[r] = 1e23f;
        } else {
            scale_dn[r] = 1.0f;
        }
    }
    __syncthreads();
    #pragma unroll
    for (int r = 0; r < kR; ++r) {
        const float * mp = m + (size_t)(r < rows ? r : 0) * R;
        const float sd = scale_dn[r];
        float ss = 0.0f;
        if (sd > 0.0f) {
            for (int c = tid; c < R; c += kThreads) {
                const float v = mp[c];
                if (isfinite(v)) {
                    const float vs = v * sd;
                    ss = fmaf(vs, vs, ss);
                }
            }
        }
        #pragma unroll
        for (int off = MTP_DEV_WARP_SIZE / 2; off > 0; off >>= 1) {
            ss += mtp_shfl_xor(ss, off);
        }
        if (lane == 0) {
            s_reduce[r * kWavesPerBlk + wave] = ss;
        }
    }
    __syncthreads();
    #pragma unroll
    for (int r = 0; r < kR; ++r) {
        float ss = 0.0f;
        #pragma unroll
        for (int w = 0; w < kWavesPerBlk; ++w) {
            ss += s_reduce[r * kWavesPerBlk + w];
        }
        if (scale_dn[r] == 0.0f || !isfinite(ss) || ss <= 0.0f) {
            scale_dn[r] = 0.0f;
            inv_clip[r] = 0.0f;
            q_unit[r]   = 0.0f;
        } else {
            const float rms_s = sqrtf(fmaxf(ss / (float) R, 1e-30f));
            inv_clip[r] = 4.0f / (3.0f * rms_s);
            q_unit[r]   = (3.0f * gain_mul * rms_s) / (8.0f * scale_dn[r]);
        }
    }
    __syncthreads();

    const int total_wq = n_words * kR;
    for (int t = tid; t < total_wq; t += kThreads) {
        const int wi = t / kR;
        const int r  = t % kR;
        const float * mp = m + (size_t)(r < rows ? r : 0) * R + (wi << 5);
        const float sd  = scale_dn[r];
        const float inv = inv_clip[r];
        uint32_t p0 = 0u, p1 = 0u, p2 = 0u;
        #pragma unroll
        for (int i = 0; i < 32; ++i) {
            const float vf = mp[i];
            const float vn = isfinite(vf) ? (vf * sd) * inv : 0.0f;
            int k = (int) floorf(vn + 4.0f);
            k = (k < 0) ? 0 : ((k > 7) ? 7 : k);
            const uint32_t bit = 1u << i;
            if (k & 1) p0 |= bit;
            if (k & 2) p1 |= bit;
            if (k & 4) p2 |= bit;
        }
        const int base = (wi * kR + r) * kBits;
        s_nxb[base + 0] = ~p0;
        s_nxb[base + 1] = ~p1;
        s_nxb[base + 2] = ~p2;
    }
    __syncthreads();

    const uint32_t * hi_cnt_ptr = table + (size_t)(2 * n_words + 0) * V_pad;
    const float    * scale_ptr  = reinterpret_cast<const float *>(table + (size_t)(2 * n_words + 1) * V_pad);
    const float    * bias_ptr   = reinterpret_cast<const float *>(table + (size_t)(2 * n_words + 2) * V_pad);
    const int num_chunks = (V_pad + kRowsPerBlk - 1) / kRowsPerBlk;

    for (int chunk = blockIdx.x; chunk < num_chunks; chunk += gridDim.x) {
        const int wave_global = chunk * kWavesPerBlk + wave;
        if (wave_global >= n_waves) {
            continue;
        }
        const int sbase = wave_global * MTP_ROWS_PER_WAVE + lane * kRowsPerThr;

        int acc[kRowsPerThr][kR];
        #pragma unroll
        for (int u = 0; u < kRowsPerThr; ++u) {
            #pragma unroll
            for (int r = 0; r < kR; ++r) {
                acc[u][r] = 0;
            }
        }

        #pragma unroll 1
        for (int wi = 0; wi < n_words; ++wi) {
            const size_t soff = (size_t) wi * V_pad;
            const size_t hoff = (size_t)(n_words + wi) * V_pad;
            uint32_t sreg[kRowsPerThr];
            uint32_t hreg[kRowsPerThr];
            #pragma unroll
            for (int u = 0; u < kRowsPerThr; u += 4) {
                const uint4 ps = *reinterpret_cast<const uint4 *>(table + soff + sbase + u);
                const uint4 ph = *reinterpret_cast<const uint4 *>(table + hoff + sbase + u);
                sreg[u + 0] = ps.x; sreg[u + 1] = ps.y; sreg[u + 2] = ps.z; sreg[u + 3] = ps.w;
                hreg[u + 0] = ph.x; hreg[u + 1] = ph.y; hreg[u + 2] = ph.z; hreg[u + 3] = ph.w;
            }
            #pragma unroll
            for (int r = 0; r < kR; ++r) {
                const int base = (wi * kR + r) * kBits;
                const uint32_t nxb0 = s_nxb[base + 0];
                const uint32_t nxb1 = s_nxb[base + 1];
                const uint32_t nxb2 = s_nxb[base + 2];
                #pragma unroll
                for (int u = 0; u < kRowsPerThr; ++u) {
                    const uint32_t wd = sreg[u];
                    const uint32_t wh = hreg[u];
                    const uint32_t a0 = wd ^ nxb0;
                    const uint32_t a1 = wd ^ nxb1;
                    const uint32_t a2 = wd ^ nxb2;
                    acc[u][r] += __popc(a0) + (__popc(a1) << 1) + (__popc(a2) << 2)
                               + ((__popc(a0 & wh) + (__popc(a1 & wh) << 1) + (__popc(a2 & wh) << 2)) << 1);
                }
            }
        }

        int   hi_bias[kRowsPerThr];
        float sc[kRowsPerThr];
        float bv_row[kRowsPerThr];
        int   orig[kRowsPerThr];
        #pragma unroll
        for (int u = 0; u < kRowsPerThr; u += 4) {
            const uint4  hc4 = *reinterpret_cast<const uint4  *>(hi_cnt_ptr + sbase + u);
            const float4 sc4 = *reinterpret_cast<const float4 *>(scale_ptr  + sbase + u);
            const float4 b4  = *reinterpret_cast<const float4 *>(bias_ptr   + sbase + u);
            hi_bias[u + 0] = 7 * (R + 2 * (int) hc4.x);
            hi_bias[u + 1] = 7 * (R + 2 * (int) hc4.y);
            hi_bias[u + 2] = 7 * (R + 2 * (int) hc4.z);
            hi_bias[u + 3] = 7 * (R + 2 * (int) hc4.w);
            sc[u + 0] = sc4.x; sc[u + 1] = sc4.y; sc[u + 2] = sc4.z; sc[u + 3] = sc4.w;
            bv_row[u + 0] = b4.x; bv_row[u + 1] = b4.y; bv_row[u + 2] = b4.z; bv_row[u + 3] = b4.w;
        }
        #pragma unroll
        for (int u = 0; u < kRowsPerThr; ++u) {
            const int slot = sbase + u;
            orig[u] = (slot & 255) * n_waves + wave_global;
        }

        #pragma unroll
        for (int r = 0; r < kR; ++r) {
            if (r >= rows) {
                break;
            }
            const float qu = q_unit[r];
            const half * bp = approx_base + (size_t) r * V_pad + sbase;
            float vals[kRowsPerThr];
            int   cur_id[kRowsPerThr];
            #pragma unroll
            for (int u = 0; u < kRowsPerThr; u += 4) {
                const uint2 h4 = *reinterpret_cast<const uint2 *>(bp + u);
                const float2 f0 = __half22float2(*reinterpret_cast<const half2 *>(&h4.x));
                const float2 f1 = __half22float2(*reinterpret_cast<const half2 *>(&h4.y));
                const float bf[4] = { f0.x, f0.y, f1.x, f1.y };
                #pragma unroll
                for (int s = 0; s < 4; ++s) {
                    const int idx = u + s;
                    if (orig[idx] < V_limit) {
                        const float ms = sc[idx] * qu * (float)(2 * acc[idx][r] - hi_bias[idx]);
                        const float v  = bf[s] + bv_row[idx] + ms;
                        vals[idx]   = isnan(v) ? -INFINITY : v;
                        cur_id[idx] = orig[idx];
                    } else {
                        vals[idx]   = -INFINITY;
                        cur_id[idx] = 0x7fffffff;
                    }
                }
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
                for (int off = MTP_DEV_WARP_SIZE / 2; off > 0; off >>= 1) {
                    const float ov = mtp_shfl_xor(bv, off);
                    const int   oi = mtp_shfl_xor(bi, off);
                    if (ov > bv || (ov == bv && oi < bi)) {
                        bv = ov;
                        bi = oi;
                    }
                }
                if (lane == 0) {
                    const int fallback = (wave_global < V_limit) ? wave_global : 0;
                    ids[(size_t) r * ld_ids + wave_global * kPerWave + round] = (bi < V_limit) ? bi : fallback;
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
static void dispatch_dspark_joint_words(
        cudaStream_t stream, int grid,
        const uint32_t * table, int V_limit, int R, int n_waves, int V_pad,
        const float * m, const half * approx_base, int rows, int32_t * ids, int ld_ids, float gain_mul) {
    const int n_words = R / 32;
    if (n_words == 8) {
        dspark_joint_shortlist_kernel<kR, kPerWave, 8><<<grid, 256, 0, stream>>>(
            table, V_limit, R, n_waves, V_pad, m, approx_base, rows, ids, ld_ids, gain_mul);
    } else {
        dspark_joint_shortlist_kernel<kR, kPerWave, 0><<<grid, 256, 0, stream>>>(
            table, V_limit, R, n_waves, V_pad, m, approx_base, rows, ids, ld_ids, gain_mul);
    }
}

template <int kPerWave>
static void dispatch_dspark_joint_rows(
        cudaStream_t stream, int grid,
        const uint32_t * table, int V_limit, int R, int n_waves, int V_pad,
        const float * m, const half * approx_base, int N, int32_t * ids, int ld_ids, float gain_mul) {
    for (int q0 = 0; q0 < N; q0 += 8) {
        const int rows = std::min(8, N - q0);
        const float * mq = m           + (size_t) q0 * R;
        const half  * bq = approx_base + (size_t) q0 * V_pad;
        int32_t     * iq = ids         + (size_t) q0 * ld_ids;
        if (rows == 1) {
            dispatch_dspark_joint_words<1, kPerWave>(stream, grid, table, V_limit, R, n_waves, V_pad, mq, bq, rows, iq, ld_ids, gain_mul);
        } else if (rows == 2) {
            dispatch_dspark_joint_words<2, kPerWave>(stream, grid, table, V_limit, R, n_waves, V_pad, mq, bq, rows, iq, ld_ids, gain_mul);
        } else if (rows <= 4) {
            dispatch_dspark_joint_words<4, kPerWave>(stream, grid, table, V_limit, R, n_waves, V_pad, mq, bq, rows, iq, ld_ids, gain_mul);
        } else {
            dispatch_dspark_joint_words<8, kPerWave>(stream, grid, table, V_limit, R, n_waves, V_pad, mq, bq, rows, iq, ld_ids, gain_mul);
        }
    }
}

bool ggml_cuda_internal_dspark_joint_shortlist_supported(const ggml_tensor * op) {
    const ggml_tensor * table = op->src[0];
    const ggml_tensor * m     = op->src[1];
    const ggml_tensor * base  = op->src[2];
    if (table == nullptr || m == nullptr || base == nullptr) {
        return false;
    }
    if (table->type != GGML_TYPE_I32 || m->type != GGML_TYPE_F32 ||
        base->type != GGML_TYPE_F16 || op->type != GGML_TYPE_I32) {
        return false;
    }
    if (!ggml_is_contiguous(table) || !ggml_is_contiguous(m) ||
        !ggml_is_contiguous(base) || !ggml_is_contiguous(op)) {
        return false;
    }
    if ((table->view_offs % 16) != 0 || (m->view_offs % 4) != 0 ||
        (base->view_offs % 8) != 0 || (op->view_offs % 4) != 0) {
        return false;
    }
    if (ggml_n_dims(table) != 2 || ggml_n_dims(m) > 2 || ggml_n_dims(base) > 2 ||
        op->ne[2] != 1 || op->ne[3] != 1) {
        return false;
    }
    const int32_t V_limit        = op->op_params[GGML_INTERNAL_OP_PARAMS + 0];
    const int32_t k_per_wave     = op->op_params[GGML_INTERNAL_OP_PARAMS + 1];
    const int32_t calibrate_gain = op->op_params[GGML_INTERNAL_OP_PARAMS + 2];
    if (calibrate_gain != 0 && calibrate_gain != 1) {
        return false;
    }
    const int64_t R          = m->ne[0];
    const int64_t N          = m->ne[1];
    const int64_t V_pad      = table->ne[0];
    if (V_pad < MTP_ROWS_PER_WAVE || V_pad > INT32_MAX - 2048 || (V_pad % MTP_ROWS_PER_WAVE != 0) ||
        V_limit < MTP_ROWS_PER_WAVE || V_limit > V_pad) {
        return false;
    }
    if (R < 32 || R > DSPARK_MAX_MARKOV_R || (R % 32 != 0)) {
        return false;
    }
    if (N < 1 || N > 65535) {
        return false;
    }
    const int64_t n_waves = V_pad / MTP_ROWS_PER_WAVE;
    return (k_per_wave == 1 || k_per_wave == 2) &&
           V_limit >= n_waves * k_per_wave &&
           table->ne[1] == 2 * (R / 32) + 3 &&
           base->ne[0] == V_pad && base->ne[1] == N &&
           op->ne[0] == n_waves * k_per_wave && op->ne[1] == N;
}

void ggml_cuda_internal_dspark_joint_shortlist(ggml_backend_cuda_context & ctx, ggml_tensor * dst) {
    const ggml_tensor * table = dst->src[0];
    const ggml_tensor * m     = dst->src[1];
    const ggml_tensor * base  = dst->src[2];
    const int V_limit        = dst->op_params[GGML_INTERNAL_OP_PARAMS + 0];
    const int k_per_wave     = dst->op_params[GGML_INTERNAL_OP_PARAMS + 1];
    const int calibrate_gain = dst->op_params[GGML_INTERNAL_OP_PARAMS + 2];
    const float gain_mul     = calibrate_gain ? 1.1632f : 1.0f;
    const int R          = (int) m->ne[0];
    const int N          = (int) m->ne[1];
    const int V_pad      = (int) table->ne[0];
    const int n_waves    = V_pad / MTP_ROWS_PER_WAVE;
    const int M          = n_waves * k_per_wave;

    const int warp_size    = ggml_cuda_info().devices[ctx.device].warp_size;
    const int rows_per_blk = (256 / warp_size) * MTP_ROWS_PER_WAVE;
    const int grid         = (V_pad + rows_per_blk - 1) / rows_per_blk;

    if (k_per_wave == 1) {
        dispatch_dspark_joint_rows<1>(ctx.stream(), grid, (const uint32_t *) table->data,
                                      V_limit, R, n_waves, V_pad,
                                      (const float *) m->data, (const half *) base->data, N,
                                      (int32_t *) dst->data, M, gain_mul);
    } else {
        dispatch_dspark_joint_rows<2>(ctx.stream(), grid, (const uint32_t *) table->data,
                                      V_limit, R, n_waves, V_pad,
                                      (const float *) m->data, (const half *) base->data, N,
                                      (int32_t *) dst->data, M, gain_mul);
    }
    CUDA_CHECK(cudaGetLastError());
}
