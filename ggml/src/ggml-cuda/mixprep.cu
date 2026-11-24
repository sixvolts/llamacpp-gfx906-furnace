#include "mixprep.cuh"

// inkling2 RMS_NORM rows gathered into one tensor: the mix() inputs (CONCAT chain -> RMS_NORM -> CONT(TRANSPOSE))
// and the loop controller gate (CONCAT of two RMS_NORMs of CONTs)
// one block per (token, state): normalizes the state with the reduction of rms_norm_f32 (vector or
// scalar path, as upstream would launch it) and writes it to each layout
template <bool vec>
static __global__ void mix_prep_f32(const ggml_cuda_mix_prep_srcs srcs, float * __restrict__ dst, float * __restrict__ dst_t,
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
template <int score_block>
static __global__ void __launch_bounds__(1024, 1) mix_attn_f32(const ggml_cuda_mix_attn_args a) {
    const int t   = blockIdx.x;
    const int tid = threadIdx.x;
    const int E   = a.ncols;
    const int S   = a.nstates;
    const int nq  = a.nq;

    __shared__ float s_sum[32];
    __shared__ float s_scale[GGML_CUDA_MIX_PREP_MAX_STATES];
    __shared__ float s_buf[1024/score_block][32];
    __shared__ float s_p[GGML_CUDA_MIX_ATTN_MAX_Q][GGML_CUDA_MIX_PREP_MAX_STATES];

    const float * q = a.query + (int64_t) t*a.query_stride;

    // norms, as mix_prep_f32<true>
    for (int s = 0; s < S; ++s) {
        const float * x = a.srcs.ptr[s] + (int64_t) t*a.srcs.stride[s];
        float tmp = 0.0f;
        if (tid < E/4) {
            const float4 xs = make_float4(x[4*tid + 0], x[4*tid + 1], x[4*tid + 2], x[4*tid + 3]);
            tmp += xs.x*xs.x + xs.y*xs.y + xs.z*xs.z + xs.w*xs.w;
        }
        tmp = block_reduce<block_reduce_method::SUM, 1024>(tmp, s_sum);
        if (tid == 0) {
            s_scale[s] = rsqrtf(tmp / E + a.eps);
        }
        __syncthreads();
    }

    // scores, as mul_mat_vec_f<float, float, nq, score_block>
    constexpr int warp_size = ggml_cuda_get_physical_warp_size();
    constexpr int ngroups   = 1024/score_block;
    const int g  = tid / score_block;
    const int gt = tid % score_block;
    if (tid < 32*ngroups) {
        (&s_buf[0][0])[tid] = 0.0f;
    }
    __syncthreads();
    for (int s0 = 0; s0 < S; s0 += ngroups) {
        const int  s      = s0 + g;
        const bool active = s < S;
        const float * x     = active ? a.srcs.ptr[s] + (int64_t) t*a.srcs.stride[s] : nullptr;
        const float   scale = active ? s_scale[s] : 0.0f;
        float sumf[GGML_CUDA_MIX_ATTN_MAX_Q] = {0.0f};
        if (active) {
            for (int col2 = gt; col2 < E/2; col2 += score_block) {
                const float2 tmpx = make_float2(scale * x[2*col2 + 0], scale * x[2*col2 + 1]);
#pragma unroll
                for (int j = 0; j < GGML_CUDA_MIX_ATTN_MAX_Q; ++j) {
                    if (j < nq) {
                        const float2 tmpy = make_float2(q[j*E + 2*col2 + 0], q[j*E + 2*col2 + 1]);
                        ggml_cuda_mad(sumf[j], tmpx.x, tmpy.x);
                        ggml_cuda_mad(sumf[j], tmpx.y, tmpy.y);
                    }
                }
            }
        }
        for (int j = 0; j < nq; ++j) {
            float v = warp_reduce_sum<warp_size>(sumf[j]);
            if (score_block > warp_size) {
                s_buf[g][gt/warp_size] = v;
                __syncthreads();
                if (gt < warp_size) {
                    v = s_buf[g][gt];
                    v = warp_reduce_sum<warp_size>(v);
                }
                __syncthreads();
            }
            if (active && gt == 0) {
                s_p[j][s] = v;
            }
        }
    }
    __syncthreads();

    // softmax over the states, as soft_max_f32 with one warp, no mask and no sinks
    {
        const int w    = tid / WARP_SIZE;
        const int lane = tid % WARP_SIZE;
        if (w < nq) {
            const float * mask = nullptr;
            float max_val = -INFINITY;
            float val     = 0.0f;
            if (lane < S) {
                val = s_p[w][lane]*a.scale + (mask ? mask[lane] : 0.0f);
                max_val = max(max_val, val);
            }
            max_val = warp_reduce_max(max_val);
            float tmp = 0.0f;
            if (lane < S) {
                val = expf(val - max_val);
                tmp += val;
            }
            tmp = warp_reduce_sum(tmp);
            const float inv_sum = 1.0f / tmp;
            if (lane < S) {
                s_p[w][lane] = val * inv_sum;
            }
        }
    }
    __syncthreads();

    // out[e, j] = sum_s norm[s, e] p[j, s]
    float * out = a.out + (int64_t) t*E*nq;
    for (int e = tid; e < E; e += 1024) {
        float v[GGML_CUDA_MIX_PREP_MAX_STATES];
        for (int s = 0; s < S; ++s) {
            const float * x = a.srcs.ptr[s] + (int64_t) t*a.srcs.stride[s];
            v[s] = s_scale[s] * x[e];
        }
        for (int j = 0; j < nq; ++j) {
            float r;
            if (a.out_seq_fma) {
                r = 0.0f;
                for (int s = 0; s < S; ++s) {
                    r = fmaf(v[s], s_p[j][s], r);
                }
            } else {
                // mul_mat_vec_f<float, float, nq, 32>: lane l < S/2 holds mad(mad(0, x[2l], y[2l]), x[2l+1], y[2l+1])
                float lanes[8];
#pragma unroll
                for (int l = 0; l < 8; ++l) {
                    float acc = 0.0f;
                    if (2*l < S) {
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
    cudaStream_t stream = ctx.stream();
    switch (a.score_block) {
        case 256: mix_attn_f32<256><<<grid, 1024, 0, stream>>>(a); break;
        case 128: mix_attn_f32<128><<<grid, 1024, 0, stream>>>(a); break;
        case  64: mix_attn_f32< 64><<<grid, 1024, 0, stream>>>(a); break;
        case  32: mix_attn_f32< 32><<<grid, 1024, 0, stream>>>(a); break;
        default: GGML_ABORT("unsupported score block size");
    }
    CUDA_CHECK(cudaGetLastError());
}
