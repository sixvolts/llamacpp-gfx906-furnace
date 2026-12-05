#include "mixprep.cuh"

// inkling2 RMS_NORM rows gathered into one tensor: the mix() inputs (CONCAT chain -> RMS_NORM -> CONT(TRANSPOSE))
// and the loop controller gate (CONCAT of two RMS_NORMs of CONTs)
// one block per (token, state): normalizes the state with the reduction of rms_norm_f32 (vector or
// scalar path, as upstream would launch it) and writes it to each layout
template <bool vec>
static __global__ void __launch_bounds__(1024) mix_prep_f32(const ggml_cuda_mix_prep_srcs srcs, float * __restrict__ dst, float * __restrict__ dst_t,
        const int ncols, const int nstates, const float eps) {
    const int t   = blockIdx.x;
    const int j   = blockIdx.y;
    const int tid = threadIdx.x;

    const float * x = srcs.ptr[j] + (int64_t) t*srcs.stride[j];
    float * d = dst + ((int64_t) t*nstates + j)*ncols;

    if (srcs.copy[j]) {
        for (int col = tid; col < ncols; col += blockDim.x) {
            d[col] = x[col];
        }
        return;
    }

    extern __shared__ float s_sum[];

    float tmp = 0.0f;
    if constexpr (vec) {
        // rms_norm_f32 with do_vec and vpt 1: thread i holds columns 4i..4i+3, the other lanes add zeros
        if (tid < ncols/4) {
            const float4 xs = make_float4(x[4*tid + 0], x[4*tid + 1], x[4*tid + 2], x[4*tid + 3]);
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

    float * raw = srcs.raw[j] ? srcs.raw[j] + (int64_t) t*ncols : nullptr;
    for (int col = tid; col < ncols; col += blockDim.x) {
        const float xi = x[col];
        const float v  = scale * xi;
        d[col] = v;
        if (dst_t) {
            dst_t[(int64_t) t*ncols*nstates + (int64_t) col*nstates + j] = v;
        }
        if (raw) {
            raw[col] = xi;
        }
    }
}

void ggml_cuda_op_mix_prep(ggml_backend_cuda_context & ctx, const ggml_cuda_mix_prep_args & a) {
    const dim3 grid(a.ntok, a.nstates, 1);
    cudaStream_t stream = ctx.stream();
    if (a.vec) {
        mix_prep_f32<true><<<grid, 1024, 32*sizeof(float), stream>>>(a.srcs, a.norm, a.trans, a.ncols, a.nstates, a.eps);
    } else {
        const int block = a.ncols < 1024 ? 256 : 1024;
        mix_prep_f32<false><<<grid, block, 32*sizeof(float), stream>>>(a.srcs, a.norm, a.trans, a.ncols, a.nstates, a.eps);
    }
    CUDA_CHECK(cudaGetLastError());
}

// one 1024-thread block per token. The score matmul runs as 1024/score_block groups, each doing what one
// mul_mat_vec_f block does for one state row; the softmax runs one warp per query as soft_max_f32 does for
// rows of at most WARP_SIZE; the output rows have nstates/2 <= 8 active lanes, so their butterfly is
// replayed in a thread (the idle lanes add zeros)
// S_T and NQ_T > 0 fix the number of states and queries at compile time (smaller per-thread arrays)
template <int score_block, int S_T, int NQ_T>
static __global__ void __launch_bounds__(1024, 1) mix_attn_f32(const ggml_cuda_mix_attn_args a) {
    const int t   = blockIdx.x;
    const int tid = threadIdx.x;
    const int E   = a.ncols;
    const int S   = S_T  ? S_T  : a.nstates;
    const int nq  = NQ_T ? NQ_T : a.nq;
    constexpr int MS = S_T  ? S_T  : GGML_CUDA_MIX_PREP_MAX_STATES;
    constexpr int MQ = NQ_T ? NQ_T : GGML_CUDA_MIX_ATTN_MAX_Q;

    // 32-lane logical warps, also on wave64 (GCN): the reductions are 32 wide and s_red has 1024/32 columns
    constexpr int warp_size = 32;
    constexpr int ngroups   = 1024/score_block;
    constexpr int nrounds   = (MS + ngroups - 1)/ngroups;

    __shared__ float s_scale[GGML_CUDA_MIX_PREP_MAX_STATES];
    __shared__ float s_red[GGML_CUDA_MIX_PREP_MAX_STATES*GGML_CUDA_MIX_ATTN_MAX_Q][32];
    __shared__ float s_p[GGML_CUDA_MIX_ATTN_MAX_Q][GGML_CUDA_MIX_PREP_MAX_STATES];
    extern __shared__ float s_x[]; // the raw states, [S][E]

    const float * q    = a.query + (int64_t) t*a.query_stride;
    const int     warp = tid / warp_size;
    const int     lane = tid % warp_size;

    // norms of all states at once, each as block_reduce<SUM, 1024> in mix_prep_f32<true>:
    // the per-thread partial, the warp butterfly, then the 32 warp sums reduced by one warp
    {
        float tmp[MS];
#pragma unroll
        for (int s = 0; s < MS; ++s) {
            tmp[s] = 0.0f;
            if (s < S && tid < E/4) {
                const float * x = a.srcs.ptr[s] + (int64_t) t*a.srcs.stride[s];
                const float4 xs = make_float4(x[4*tid + 0], x[4*tid + 1], x[4*tid + 2], x[4*tid + 3]);
                tmp[s] += xs.x*xs.x + xs.y*xs.y + xs.z*xs.z + xs.w*xs.w;
                float * xd = s_x + s*E + 4*tid;
                xd[0] = xs.x; xd[1] = xs.y; xd[2] = xs.z; xd[3] = xs.w;
            }
        }
#pragma unroll
        for (int s = 0; s < MS; ++s) {
            if (s < S) {
                const float v = warp_reduce_sum(tmp[s]);
                if (lane == 0) {
                    s_red[s][warp] = v;
                }
            }
        }
        __syncthreads();
        if (warp < S) {
            const float v = warp_reduce_sum(s_red[warp][lane]);
            if (lane == 0) {
                s_scale[warp] = rsqrtf(v / E + a.eps);
            }
        }
        __syncthreads();
    }

    // scores, each (state, query) as one mul_mat_vec_f<float, float, nq, score_block> block: group g takes
    // the states g, g + ngroups, ...; the cross-warp sums sit in a zero-padded row of 32
    {
        const int g  = tid / score_block;
        const int gt = tid % score_block;
        for (int k = tid; k < S*nq*32; k += 1024) {
            (&s_red[0][0])[k] = 0.0f;
        }
        __syncthreads();
        float sumf[nrounds][MQ];
#pragma unroll
        for (int r = 0; r < nrounds; ++r) {
#pragma unroll
            for (int j = 0; j < MQ; ++j) {
                sumf[r][j] = 0.0f;
            }
            const int s = g + r*ngroups;
            if (s < S) {
                const float * x     = s_x + s*E;
                const float   scale = s_scale[s];
                for (int col2 = gt; col2 < E/2; col2 += score_block) {
                    const float2 tmpx = make_float2(scale * x[2*col2 + 0], scale * x[2*col2 + 1]);
#pragma unroll
                    for (int j = 0; j < MQ; ++j) {
                        if (j < nq) {
                            const float2 tmpy = make_float2(q[j*E + 2*col2 + 0], q[j*E + 2*col2 + 1]);
                            ggml_cuda_mad(sumf[r][j], tmpx.x, tmpy.x);
                            ggml_cuda_mad(sumf[r][j], tmpx.y, tmpy.y);
                        }
                    }
                }
            }
        }
#pragma unroll
        for (int r = 0; r < nrounds; ++r) {
            const int s = g + r*ngroups;
#pragma unroll
            for (int j = 0; j < MQ; ++j) {
                if (s < S && j < nq) {
                    const float v = warp_reduce_sum<warp_size>(sumf[r][j]);
                    if (score_block > warp_size) {
                        if (lane == 0) {
                            s_red[s*nq + j][gt/warp_size] = v;
                        }
                    } else if (gt == 0) {
                        s_p[j][s] = v;
                    }
                }
            }
        }
        __syncthreads();
        if (score_block > warp_size) {
            for (int c = warp; c < S*nq; c += 1024/warp_size) {
                const float v = warp_reduce_sum<warp_size>(s_red[c][lane]);
                if (lane == 0) {
                    s_p[c % nq][c / nq] = v;
                }
            }
        }
        __syncthreads();
    }

    // softmax over the states, as soft_max_f32 with one warp, no mask and no sinks
    {
        const int w  = tid / WARP_SIZE;
        const int ln = tid % WARP_SIZE;
        if (w < nq) {
            const float * mask = nullptr;
            float max_val = -INFINITY;
            float val     = 0.0f;
            if (ln < S) {
                val = s_p[w][ln]*a.scale + (mask ? mask[ln] : 0.0f);
                max_val = max(max_val, val);
            }
            max_val = warp_reduce_max(max_val);
            float tmp = 0.0f;
            if (ln < S) {
                val = expf(val - max_val);
                tmp += val;
            }
            tmp = warp_reduce_sum(tmp);
            const float inv_sum = 1.0f / tmp;
            if (ln < S) {
                s_p[w][ln] = val * inv_sum;
            }
        }
    }
    __syncthreads();

    // out[e, j] = sum_s norm[s, e] p[j, s]
    float * out = a.out + (int64_t) t*E*nq;
    for (int e = tid; e < E; e += 1024) {
        float v[MS];
#pragma unroll
        for (int s = 0; s < MS; ++s) {
            if (s < S) {
                v[s] = s_scale[s] * s_x[s*E + e];
            }
        }
#pragma unroll
        for (int j = 0; j < MQ; ++j) {
            if (j >= nq) {
                break;
            }
            float r;
            if (a.out_seq_fma) {
                r = 0.0f;
#pragma unroll
                for (int s = 0; s < MS; ++s) {
                    if (s < S) {
                        r = fmaf(v[s], s_p[j][s], r);
                    }
                }
            } else {
                // mul_mat_vec_f<float, float, nq, 32>: lane l < S/2 holds mad(mad(0, x[2l], y[2l]), x[2l+1], y[2l+1])
                float lanes[8];
#pragma unroll
                for (int l = 0; l < 8; ++l) {
                    float acc = 0.0f;
                    if (2*l + 1 < MS && 2*l < S) {
                        ggml_cuda_mad(acc, v[2*l + 0], s_p[j][2*l + 0]);
                        ggml_cuda_mad(acc, v[2*l + 1], s_p[j][2*l + 1]);
                    }
                    lanes[l] = acc;
                }
                // the xor butterfly of warp_reduce_sum: offsets 16 and 8 pair these lanes with zero lanes
#pragma unroll
                for (int l = 0; l < 8; ++l) {
                    lanes[l] = lanes[l] + 0.0f;
                    lanes[l] = lanes[l] + 0.0f;
                }
#pragma unroll
                for (int off = 4; off > 0; off >>= 1) {
                    float nxt[8];
#pragma unroll
                    for (int l = 0; l < 8; ++l) {
                        nxt[l] = lanes[l] + lanes[l ^ off];
                    }
#pragma unroll
                    for (int l = 0; l < 8; ++l) {
                        lanes[l] = nxt[l];
                    }
                }
                r = lanes[0];
            }
            out[j*E + e] = r;
        }
    }
}

void ggml_cuda_op_mix_attn(ggml_backend_cuda_context & ctx, const ggml_cuda_mix_attn_args & a) {
    GGML_ASSERT(a.nstates <= GGML_CUDA_MIX_PREP_MAX_STATES && a.nq <= GGML_CUDA_MIX_ATTN_MAX_Q && a.ncols % 4 == 0 && a.ncols/4 <= 1024);
    const dim3 grid(a.ntok, 1, 1);
    const size_t smem = a.nstates*a.ncols*sizeof(float);
    GGML_ASSERT(smem <= GGML_CUDA_MIX_ATTN_MAX_SMEM);
    cudaStream_t stream = ctx.stream();
    if (a.score_block == 256) {
        // the inkling2 shapes
#define MIX_ATTN_CASE(S_, Q_) if (a.nstates == S_ && a.nq == Q_) { mix_attn_f32<256, S_, Q_><<<grid, 1024, smem, stream>>>(a); CUDA_CHECK(cudaGetLastError()); return; }
        MIX_ATTN_CASE(2, 1) MIX_ATTN_CASE(3, 1) MIX_ATTN_CASE(4, 1) MIX_ATTN_CASE(5, 1)
        MIX_ATTN_CASE(2, 3) MIX_ATTN_CASE(3, 3) MIX_ATTN_CASE(4, 3) MIX_ATTN_CASE(5, 3)
        MIX_ATTN_CASE(2, 4) MIX_ATTN_CASE(3, 4) MIX_ATTN_CASE(4, 4) MIX_ATTN_CASE(5, 4)
#undef MIX_ATTN_CASE
    }
    switch (a.score_block) {
        case 256: mix_attn_f32<256, 0, 0><<<grid, 1024, smem, stream>>>(a); break;
        case 128: mix_attn_f32<128, 0, 0><<<grid, 1024, smem, stream>>>(a); break;
        case  64: mix_attn_f32< 64, 0, 0><<<grid, 1024, smem, stream>>>(a); break;
        case  32: mix_attn_f32< 32, 0, 0><<<grid, 1024, smem, stream>>>(a); break;
        default: GGML_ABORT("unsupported score block size");
    }
    CUDA_CHECK(cudaGetLastError());
}
