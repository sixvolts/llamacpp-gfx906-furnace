#include "dflash2-conv.cuh"

static __global__ void dflash2_conv_k2_f32_vec4(
        const float4 * __restrict__ hidden4,
        const float  * __restrict__ dynamic,
        const float4 * __restrict__ base4,
        float4       * __restrict__ dst4,
        const int64_t h4_count,
        const int64_t n_tokens,
        const int64_t block_size,
        const int64_t group_size4,
        const int64_t n_groups,
        const int side) {
    const int64_t idx4 = (int64_t) blockIdx.x * blockDim.x + threadIdx.x;
    const int64_t total4 = h4_count * n_tokens;
    if (idx4 >= total4) {
        return;
    }

    const int64_t t  = idx4 / h4_count;
    const int64_t h4 = idx4 - t * h4_count;
    const int64_t g  = h4 / group_size4;
    const int64_t p  = t % block_size;

    const int64_t dyn_base = t * (4 * n_groups) + (int64_t) side * (2 * n_groups) + g;
    const float   c0 = dynamic[dyn_base];
    const float4  b0 = base4[h4 + (int64_t) (side * 2) * h4_count];
    const float4  x0 = hidden4[idx4];

    float4 out;
    out.x = (c0 + b0.x) * x0.x;
    out.y = (c0 + b0.y) * x0.y;
    out.z = (c0 + b0.z) * x0.z;
    out.w = (c0 + b0.w) * x0.w;

    if (p > 0) {
        const float  c1 = dynamic[dyn_base + n_groups];
        const float4 b1 = base4[h4 + (int64_t) (side * 2 + 1) * h4_count];
        const float4 x1 = hidden4[idx4 - h4_count];
        out.x += (c1 + b1.x) * x1.x;
        out.y += (c1 + b1.y) * x1.y;
        out.z += (c1 + b1.z) * x1.z;
        out.w += (c1 + b1.w) * x1.w;
    }

    dst4[idx4] = out;
}

static __global__ void dflash2_conv_k2_f32_scalar(
        const float * __restrict__ hidden,
        const float * __restrict__ dynamic,
        const float * __restrict__ base,
        float       * __restrict__ dst,
        const int64_t hidden_size,
        const int64_t n_tokens,
        const int64_t block_size,
        const int64_t group_size,
        const int64_t n_groups,
        const int side) {
    const int64_t idx = (int64_t) blockIdx.x * blockDim.x + threadIdx.x;
    const int64_t total = hidden_size * n_tokens;
    if (idx >= total) {
        return;
    }

    const int64_t t = idx / hidden_size;
    const int64_t h = idx - t * hidden_size;
    const int64_t g = h / group_size;
    const int64_t p = t % block_size;

    const int64_t dyn_base = t * (4 * n_groups) + (int64_t) side * (2 * n_groups) + g;
    float out = (dynamic[dyn_base] + base[h + (int64_t) (side * 2) * hidden_size]) * hidden[idx];
    if (p > 0) {
        out += (dynamic[dyn_base + n_groups] + base[h + (int64_t) (side * 2 + 1) * hidden_size]) * hidden[idx - hidden_size];
    }

    dst[idx] = out;
}

void ggml_cuda_op_dflash2_conv(
        ggml_backend_cuda_context & ctx,
        const ggml_tensor * hidden,
        const ggml_tensor * dynamic,
        const ggml_tensor * base,
        ggml_tensor * dst,
        const int64_t block_size,
        const int64_t group_size,
        const int side) {
    const int64_t hidden_size = hidden->ne[0];
    const int64_t n_tokens    = hidden->ne[1];
    const int64_t n_groups    = hidden_size / group_size;

    GGML_ASSERT(hidden->type == GGML_TYPE_F32 && dynamic->type == GGML_TYPE_F32 &&
                base->type == GGML_TYPE_F32 && dst->type == GGML_TYPE_F32);
    GGML_ASSERT(side == 0 || side == 1);
    GGML_ASSERT(block_size >= 2 && group_size > 0 && hidden_size % group_size == 0);

    cudaStream_t stream = ctx.stream();
    constexpr int block_threads = 256;

    const bool aligned16 =
        (reinterpret_cast<uintptr_t>(hidden->data) & 15u) == 0 &&
        (reinterpret_cast<uintptr_t>(base->data)   & 15u) == 0 &&
        (reinterpret_cast<uintptr_t>(dst->data)    & 15u) == 0;

    if (aligned16 && (group_size & 3) == 0 && (hidden_size & 3) == 0) {
        const int64_t h4_count   = hidden_size >> 2;
        const int64_t total4     = h4_count * n_tokens;
        const int64_t blocks_i64 = (total4 + block_threads - 1) / block_threads;
        GGML_ASSERT(blocks_i64 > 0 && blocks_i64 <= INT_MAX);
        dflash2_conv_k2_f32_vec4<<<(int) blocks_i64, block_threads, 0, stream>>>(
            (const float4 *) hidden->data,
            (const float  *) dynamic->data,
            (const float4 *) base->data,
            (float4       *) dst->data,
            h4_count, n_tokens, block_size, group_size >> 2, n_groups, side);
        CUDA_CHECK(cudaGetLastError());
    } else {
        const int64_t total      = hidden_size * n_tokens;
        const int64_t blocks_i64 = (total + block_threads - 1) / block_threads;
        GGML_ASSERT(blocks_i64 > 0 && blocks_i64 <= INT_MAX);
        dflash2_conv_k2_f32_scalar<<<(int) blocks_i64, block_threads, 0, stream>>>(
            (const float *) hidden->data,
            (const float *) dynamic->data,
            (const float *) base->data,
            (float       *) dst->data,
            hidden_size, n_tokens, block_size, group_size, n_groups, side);
        CUDA_CHECK(cudaGetLastError());
    }
}
