#pragma once

#include "common.cuh"

// inkling2 relative-position attention bias, from the projected table to the per-head flash attention mask
struct ggml_cuda_rel_bias_args {
    const ggml_tensor * table = nullptr; // [n_dist, n_head, n_tokens] f32, contiguous
    const ggml_tensor * sink  = nullptr; // [1, n_head, n_tokens] f32
    const ggml_tensor * pos   = nullptr; // [n_kv, n_tokens] i32, distance row per key and token
    const ggml_tensor * mask  = nullptr; // [n_kv, *, 1, *] f16 or f32, broadcast over heads
    ggml_tensor       * dst   = nullptr; // [n_kv, n_tokens/n_stream, n_head, n_stream] f16 or f32, contiguous
    float             * fill  = nullptr; // optional: a following FILL of the f32 sinks, written by the first threads
    int64_t             n_fill = 0;
    float               fill_val = 0.0f;
    bool                via_scratch = false; // dst overlaps an input: compute into scratch, then copy
    bool                in_scratch[4] = { false, false, false, false }; // or copy these inputs (table, sink, pos, mask) first
};

void ggml_cuda_op_rel_bias(ggml_backend_cuda_context & ctx, const ggml_cuda_rel_bias_args & args);
