// Unit tests for the custom MTP / DFlash / DSpark bitwise shortlist HIP/CUDA internal ops:
//   1. ggml_internal_mtp_sign_build
//   2. ggml_internal_mtp_sign_shortlist
//   3. ggml_internal_mtp_gather_gemv (Q4_K, Q6_K, Q8_0, F16, BF16 + optional F32 bias, canonical + repacked)
//   4. ggml_internal_mtp_shortlist_topk (M <= 2048 and M > 2048, ties, NaN, prefix consistency)
//   5. ggml_internal_mtp_unpack_topk_ids
//   6. ggml_internal_dspark_markov_build (BF16, F16, Q8_0 + optional F32 bias, V_m2 < V_pad)
//   7. ggml_internal_mtp_sign_scores (calibrated FP16 approx logits + NaN/inf/extreme clamping)
//   8. ggml_internal_dspark_joint_shortlist (full joint 4-stage pipeline with same-wave decoys)
// Plus negative supports_op() validation checks across all 8 ops.

#include "ggml.h"
#include "ggml-backend.h"
#include "ggml-cpp.h"

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <functional>
#include <limits>
#include <numeric>
#include <random>
#include <string>
#include <vector>

enum test_result {
    TEST_OK,
    TEST_FAIL,
    TEST_NOT_SUPPORTED,
};

static constexpr int ROWS_PER_WAVE = 256;

static float u32_as_f32(uint32_t u) {
    float f;
    std::memcpy(&f, &u, sizeof(f));
    return f;
}

static int32_t f32_as_i32(float f) {
    int32_t v;
    std::memcpy(&v, &f, sizeof(v));
    return v;
}

static int popcnt32(uint32_t x) {
    x = x - ((x >> 1) & 0x55555555u);
    x = (x & 0x33333333u) + ((x >> 2) & 0x33333333u);
    return (int)(((x + (x >> 4)) & 0x0F0F0F0Fu) * 0x01010101u >> 24);
}

// Quantize float matrix [K, V] into canonical ggml bytes and dequantize back to float for exact reference.
static void quantize_and_dequant(
        ggml_type type, int64_t K, int64_t V,
        const std::vector<float> & src_f32,
        std::vector<uint8_t> & out_bytes,
        std::vector<float> & out_deq) {
    const size_t row_bytes = ggml_row_size(type, K);
    out_bytes.resize((size_t) V * row_bytes);
    out_deq.resize((size_t) V * K);

    if (type == GGML_TYPE_F16) {
        auto * dst = reinterpret_cast<ggml_fp16_t *>(out_bytes.data());
        for (size_t i = 0; i < src_f32.size(); ++i) {
            dst[i] = ggml_fp32_to_fp16(src_f32[i]);
            out_deq[i] = ggml_fp16_to_fp32(dst[i]);
        }
    } else if (type == GGML_TYPE_BF16) {
        auto * dst = reinterpret_cast<ggml_bf16_t *>(out_bytes.data());
        for (size_t i = 0; i < src_f32.size(); ++i) {
            dst[i] = ggml_fp32_to_bf16(src_f32[i]);
            out_deq[i] = ggml_bf16_to_fp32(dst[i]);
        }
    } else {
        ggml_quantize_chunk(type, src_f32.data(), out_bytes.data(), 0, V, K, nullptr);
        const auto * traits = ggml_get_type_traits(type);
        GGML_ASSERT(traits && traits->to_float);
        for (int64_t r = 0; r < V; ++r) {
            traits->to_float(out_bytes.data() + (size_t) r * row_bytes,
                             out_deq.data() + (size_t) r * K, K);
        }
    }
}

static ggml_backend_buffer_type_t find_repack_buft(ggml_backend_dev_t dev) {
    auto fn = reinterpret_cast<ggml_backend_dev_get_extra_bufts_t>(
        ggml_backend_reg_get_proc_address(ggml_backend_dev_backend_reg(dev), "ggml_backend_dev_get_extra_bufts"));
    if (!fn) {
        return nullptr;
    }
    ggml_backend_buffer_type_t * extra = fn(dev);
    if (!extra) {
        return nullptr;
    }
    for (int i = 0; extra[i] != nullptr; ++i) {
        const char * name = ggml_backend_buft_name(extra[i]);
        if (name && std::strstr(name, "Repacked") != nullptr) {
            return extra[i];
        }
    }
    return nullptr;
}

static ggml_context_ptr make_noalloc_ctx(size_t n_tensors = 32) {
    ggml_init_params p = {
        /* .mem_size   = */ ggml_tensor_overhead() * n_tensors + ggml_graph_overhead(),
        /* .mem_buffer = */ nullptr,
        /* .no_alloc   = */ true,
    };
    return ggml_context_ptr(ggml_init(p));
}

// Reference 3-bit symmetric-odd quantization of a row x[0..K-1]
static void cpu_quant_x_3bit(
        const float * x, int64_t K,
        std::vector<int8_t> & q_out,
        float & q_unit_out,
        float clip_sigma = 3.0f,
        float gain_mul = 1.0f) {
    q_out.assign((size_t) K, 0);
    float ma = 0.0f;
    for (int64_t c = 0; c < K; ++c) {
        if (std::isfinite(x[c])) {
            ma = std::max(ma, std::fabs(x[c]));
        }
    }
    float sd = 1.0f;
    if (ma <= 1e-35f) {
        sd = 0.0f;
    } else if (ma > 1e16f) {
        sd = 1e-23f;
    } else if (ma < 1e-16f) {
        sd = 1e23f;
    }
    double ss = 0.0;
    if (sd > 0.0f) {
        for (int64_t c = 0; c < K; ++c) {
            if (std::isfinite(x[c])) {
                const float vs = x[c] * sd;
                ss += (double) vs * (double) vs;
            }
        }
    }
    if (sd == 0.0f || !std::isfinite(ss) || ss <= 0.0) {
        q_unit_out = 0.0f;
        return;
    }
    const float rms_s = std::sqrt(std::max((float)(ss / (double) K), 1e-30f));
    const float inv   = 4.0f / (clip_sigma * rms_s);
    q_unit_out = (clip_sigma * gain_mul * rms_s) / (8.0f * sd);
    for (int64_t c = 0; c < K; ++c) {
        const float vn = std::isfinite(x[c]) ? (x[c] * sd) * inv : 0.0f;
        int k = (int) std::floor(vn + 4.0f);
        k = std::max(0, std::min(7, k));
        q_out[(size_t) c] = (int8_t)(2 * k - 7);
    }
}

// Reference orthogonal Hadamard rotation mirroring mtp-shortlist.cu (1-round pow2 or 2-round involution)
static constexpr uint32_t TEST_HAD_SEED1 = 0x504F5053u;
static constexpr uint32_t TEST_HAD_SEED2 = 0x49455645u;

static float cpu_hadamard_sign(int idx, uint32_t seed) {
    uint32_t z = ((uint32_t) idx ^ seed) + 0x9E3779B9u;
    z = (z ^ (z >> 16)) * 0x85EBCA6Bu;
    z = (z ^ (z >> 13)) * 0xC2B2AE35u;
    z = z ^ (z >> 16);
    return (z & 1u) ? 1.0f : -1.0f;
}

static void cpu_fwht_blocks_inplace(float * v, int64_t K, int64_t block) {
    const float inv_sqrt = 1.0f / std::sqrt((float) block);
    for (int64_t b = 0; b < K; b += block) {
        float * x = v + b;
        for (int64_t h = 1; h < block; h <<= 1) {
            for (int64_t i = 0; i < block; i += (h << 1)) {
                for (int64_t j = 0; j < h; ++j) {
                    const float a = x[i + j];
                    const float c = x[i + j + h];
                    x[i + j]     = a + c;
                    x[i + j + h] = a - c;
                }
            }
        }
        for (int64_t i = 0; i < block; ++i) {
            x[i] *= inv_sqrt;
        }
    }
}

static void cpu_hadamard_rotate_row(const float * src, float * dst, int64_t K) {
    float ma = 0.0f;
    for (int64_t c = 0; c < K; ++c) {
        if (std::isfinite(src[c])) {
            ma = std::max(ma, std::fabs(src[c]));
        }
    }
    if (!(ma > 0.0f)) {
        std::fill(dst, dst + K, 0.0f);
        return;
    }
    const float sd     = (ma > 1e16f) ? std::ldexp(1.0f, -80) : ((ma < 1e-16f) ? std::ldexp(1.0f,  80) : 1.0f);
    const float inv_sd = (ma > 1e16f) ? std::ldexp(1.0f,  80) : ((ma < 1e-16f) ? std::ldexp(1.0f, -80) : 1.0f);
    for (int64_t c = 0; c < K; ++c) {
        dst[c] = std::isfinite(src[c]) ? ((src[c] * sd) * cpu_hadamard_sign((int) c, TEST_HAD_SEED1)) : 0.0f;
    }
    const int64_t block  = (int64_t)((uint32_t) K & (uint32_t)(-(uint32_t) K));
    const int64_t n_blks = K / block;
    cpu_fwht_blocks_inplace(dst, K, block);
    if (n_blks > 1) {
        for (int64_t b = 0; b < n_blks; ++b) {
            for (int64_t i = 0; i < block; ++i) {
                int64_t r  = (i % n_blks) - b;
                int64_t b2 = (r < 0) ? (r + n_blks) : r;
                if (b < b2) {
                    std::swap(dst[b * block + i], dst[b2 * block + i]);
                }
            }
        }
        for (int64_t c = 0; c < K; ++c) {
            dst[c] *= cpu_hadamard_sign((int) c, TEST_HAD_SEED2);
        }
        cpu_fwht_blocks_inplace(dst, K, block);
    }
    if (inv_sd != 1.0f) {
        for (int64_t c = 0; c < K; ++c) {
            dst[c] *= inv_sd;
        }
    }
}

// ----------------------------------------------------------------------------
// Test 1: mtp_sign_build (canonical + repacked Q4_K / Q6_K / Q8_0, unrotated + Hadamard)
// ----------------------------------------------------------------------------
static test_result test_sign_build(
        ggml_backend_t backend, ggml_backend_dev_t dev, std::string & err,
        ggml_type w_type, int64_t K, int64_t V, ggml_backend_buffer_type_t w_buft,
        bool use_hadamard = false) {
    const int64_t n_waves = (V + ROWS_PER_WAVE - 1) / ROWS_PER_WAVE;
    const int64_t V_pad   = n_waves * ROWS_PER_WAVE;
    const int64_t n_words = K / 32;
    ggml_backend_buffer_type_t dev_buft = ggml_backend_dev_buffer_type(dev);

    std::mt19937 rng(1001 + (int) w_type * 37 + (int) K);
    std::normal_distribution<float> nd(0.0f, 0.35f);
    std::vector<float> w_f32((size_t) V * K);
    for (float & v : w_f32) {
        v = nd(rng);
    }

    std::vector<uint8_t> w_bytes;
    std::vector<float> w_deq;
    quantize_and_dequant(w_type, K, V, w_f32, w_bytes, w_deq);

    ggml_context_ptr ctx_w = make_noalloc_ctx(4);
    ggml_context_ptr ctx_g = make_noalloc_ctx(8);
    if (!ctx_w || !ctx_g) {
        err = "ggml_init failed";
        return TEST_FAIL;
    }
    ggml_tensor * w = ggml_new_tensor_2d(ctx_w.get(), w_type, K, V);
    ggml_backend_buffer_ptr buf_w(ggml_backend_alloc_ctx_tensors_from_buft(ctx_w.get(), w_buft));
    if (!buf_w) {
        if (w_buft != dev_buft) {
            return TEST_NOT_SUPPORTED;
        }
        err = "failed to allocate weight buffer";
        return TEST_FAIL;
    }

    ggml_tensor * args[1] = { w };
    ggml_tensor * op = ggml_custom_4d(
        ctx_g.get(), GGML_TYPE_I32, V_pad, n_words + 1, 1, 1,
        args, 1, nullptr, 1, const_cast<char *>("ggml_internal_mtp_sign_build"));
    op->op_params[GGML_INTERNAL_OP_PARAMS + 0] = use_hadamard ? 1 : 0;
    if (!ggml_backend_dev_supports_op(dev, op)) {
        return TEST_NOT_SUPPORTED;
    }
    ggml_backend_tensor_set(w, w_bytes.data(), 0, w_bytes.size());

    ggml_backend_buffer_ptr buf_out(ggml_backend_alloc_ctx_tensors_from_buft(ctx_g.get(), dev_buft));
    if (!buf_out) {
        err = "failed to allocate output table";
        return TEST_FAIL;
    }

    ggml_cgraph * gf = ggml_new_graph(ctx_g.get());
    ggml_build_forward_expand(gf, op);
    if (ggml_backend_graph_compute(backend, gf) != GGML_STATUS_SUCCESS) {
        err = "graph compute failed";
        return TEST_FAIL;
    }
    ggml_backend_synchronize(backend);

    std::vector<uint32_t> tbl((size_t) V_pad * (n_words + 1));
    ggml_backend_tensor_get(op, tbl.data(), 0, tbl.size() * sizeof(uint32_t));

    int sign_mismatches = 0;
    float max_scale_err = 0.0f;
    for (int64_t slot = 0; slot < V_pad; ++slot) {
        const int64_t wave  = slot >> 8;
        const int64_t local = slot & 255;
        const int64_t row   = local * n_waves + wave;
        if (row >= V) {
            for (int64_t wi = 0; wi <= n_words; ++wi) {
                if (tbl[(size_t) wi * V_pad + slot] != 0u) {
                    err = "non-zero padding slot=" + std::to_string(slot) + " wi=" + std::to_string(wi);
                    return TEST_FAIL;
                }
            }
            continue;
        }
        const float * wp_raw = w_deq.data() + (size_t) row * K;
        std::vector<float> w_rot;
        const float * wp = wp_raw;
        if (use_hadamard) {
            w_rot.resize((size_t) K);
            cpu_hadamard_rotate_row(wp_raw, w_rot.data(), K);
            wp = w_rot.data();
        }
        double abs_sum = 0.0;
        for (int64_t wi = 0; wi < n_words; ++wi) {
            uint32_t expected = 0u;
            for (int i = 0; i < 32; ++i) {
                const float v = wp[wi * 32 + i];
                if (v >= 0.0f) {
                    expected |= (1u << i);
                }
                abs_sum += std::fabs((double) v);
            }
            const uint32_t got = tbl[(size_t) wi * V_pad + slot];
            if (got != expected) {
                uint32_t diff = got ^ expected;
                for (int i = 0; i < 32; ++i) {
                    if ((diff & (1u << i)) && std::fabs(wp[wi * 32 + i]) > 1e-6f) {
                        sign_mismatches++;
                    }
                }
            }
        }
        const float ref_sc = (float)(abs_sum / (double) K);
        const float got_sc = u32_as_f32(tbl[(size_t) n_words * V_pad + slot]);
        if (!std::isfinite(got_sc)) {
            err = "non-finite scale at slot=" + std::to_string(slot);
            return TEST_FAIL;
        }
        max_scale_err = std::max(max_scale_err, std::fabs(got_sc - ref_sc));
    }

    if (sign_mismatches > 0 || !std::isfinite(max_scale_err) || max_scale_err > 1e-4f) {
        err = "sign_mismatches=" + std::to_string(sign_mismatches) +
              " max_scale_err=" + std::to_string(max_scale_err);
        return TEST_FAIL;
    }
    return TEST_OK;
}

// ----------------------------------------------------------------------------
// Test 2: mtp_sign_shortlist (3-bit bit-sliced X, N=1..9, k_per_wave=1/2,
//         V_limit < V, dynamic X-energy cap with high-word energy concentration,
//         NaN/inf/extreme/zero rows)
// ----------------------------------------------------------------------------
static test_result test_sign_shortlist(
        ggml_backend_t backend, ggml_backend_dev_t dev, std::string & err,
        int64_t K, int64_t V, int64_t V_limit, int64_t N, int32_t k_per_wave, int32_t max_active_words,
        bool use_hadamard = false, int32_t act_bits = 0) {
    const int64_t n_waves = (V + ROWS_PER_WAVE - 1) / ROWS_PER_WAVE;
    const int64_t V_pad   = n_waves * ROWS_PER_WAVE;
    const int64_t n_words = K / 32;
    const int64_t M       = n_waves * k_per_wave;
    const bool    use_cap = (max_active_words > 0 && max_active_words < n_words);

    std::mt19937 rng(2025 + (int) K + (int) N * 13 + k_per_wave * 7 + max_active_words);
    std::normal_distribution<float> nd(0.0f, 0.4f);

    std::vector<float> w_f32((size_t) V * K);
    for (float & v : w_f32) {
        v = nd(rng);
    }
    std::vector<float> x_f32((size_t) N * K);
    for (float & v : x_f32) {
        v = nd(rng);
    }

    // When testing dynamic X-energy word cap, concentrate energy in the upper words [hi_word_beg .. n_words)
    // strictly disjoint from the low prefix [0 .. max_active_words), and plant same-wave decoys aligned
    // only on the low-energy prefix. If word selection took the first `cap` words, decoys strictly evict planted[r].
    const int64_t hi_word_beg = use_cap ? std::max<int64_t>(max_active_words, n_words - max_active_words) : 0;
    if (use_cap) {
        for (int64_t r = 0; r < N; ++r) {
            for (int64_t c = 0; c < hi_word_beg * 32; ++c) {
                x_f32[(size_t) r * K + c] *= 0.05f;
            }
            for (int64_t c = hi_word_beg * 32; c < K; ++c) {
                x_f32[(size_t) r * K + c] *= 3.0f;
            }
        }
    }

    std::vector<int32_t> planted(N);
    for (int64_t r = 0; r < N; ++r) {
        const int64_t wave       = r % n_waves;
        const int64_t base_local = 1 + (r / n_waves) * 3;
        const int32_t tr         = (int32_t)(base_local * n_waves + wave);
        GGML_ASSERT(tr < V_limit);
        planted[(size_t) r] = tr;
        for (int64_t c = 0; c < K; ++c) {
            const bool hi = (c >= hi_word_beg * 32);
            w_f32[(size_t) tr * K + c] = hi ? (1.5f * x_f32[(size_t) r * K + c]) : (-0.5f * x_f32[(size_t) r * K + c]);
        }
        if (use_cap) {
            // Two same-wave decoys strongly aligned on low-index words, anti-aligned on high-energy words
            for (int d = 0; d < 2; ++d) {
                const int32_t dec = (int32_t)((base_local + 1 + d) * n_waves + wave);
                GGML_ASSERT(dec < V_limit);
                for (int64_t c = 0; c < K; ++c) {
                    const bool hi = (c >= hi_word_beg * 32);
                    w_f32[(size_t) dec * K + c] = hi ? (-1.5f * x_f32[(size_t) r * K + c]) : (20.0f * x_f32[(size_t) r * K + c]);
                }
            }
        }
    }

    // Plant an adversarial row in [V_limit, V) with huge alignment to ensure V_limit excludes it
    if (V_limit < V) {
        for (int64_t c = 0; c < K; ++c) {
            w_f32[(size_t) V_limit * K + c] = 10.0f * x_f32[(size_t) c];
        }
    }

    std::vector<uint8_t> w_bytes;
    std::vector<float> w_deq;
    quantize_and_dequant(GGML_TYPE_Q8_0, K, V, w_f32, w_bytes, w_deq);

    ggml_backend_buffer_type_t dev_buft = ggml_backend_dev_buffer_type(dev);
    ggml_context_ptr ctx_in = make_noalloc_ctx(8);
    ggml_context_ptr ctx_g  = make_noalloc_ctx(16);
    if (!ctx_in || !ctx_g) {
        err = "ggml_init failed";
        return TEST_FAIL;
    }
    ggml_tensor * w = ggml_new_tensor_2d(ctx_in.get(), GGML_TYPE_Q8_0, K, V);
    ggml_tensor * x = ggml_new_tensor_2d(ctx_in.get(), GGML_TYPE_F32,  K, N);

    ggml_tensor * b_args[1] = { w };
    ggml_tensor * tbl = ggml_custom_4d(
        ctx_g.get(), GGML_TYPE_I32, V_pad, n_words + 1, 1, 1,
        b_args, 1, nullptr, 1, const_cast<char *>("ggml_internal_mtp_sign_build"));
    tbl->op_params[GGML_INTERNAL_OP_PARAMS + 0] = use_hadamard ? 1 : 0;
    ggml_tensor * s_args[2] = { tbl, x };
    ggml_tensor * ids = ggml_custom_4d(
        ctx_g.get(), GGML_TYPE_I32, M, N, 1, 1,
        s_args, 2, nullptr, 1, const_cast<char *>("ggml_internal_mtp_sign_shortlist"));
    ids->op_params[GGML_INTERNAL_OP_PARAMS + 0] = (int32_t) V_limit;
    ids->op_params[GGML_INTERNAL_OP_PARAMS + 1] = k_per_wave;
    ids->op_params[GGML_INTERNAL_OP_PARAMS + 2] = max_active_words;
    ids->op_params[GGML_INTERNAL_OP_PARAMS + 3] = use_hadamard ? 1 : 0;
    ids->op_params[GGML_INTERNAL_OP_PARAMS + 4] = act_bits;

    if (!ggml_backend_dev_supports_op(dev, tbl) || !ggml_backend_dev_supports_op(dev, ids)) {
        return TEST_NOT_SUPPORTED;
    }

    ggml_backend_buffer_ptr buf_in(ggml_backend_alloc_ctx_tensors_from_buft(ctx_in.get(), dev_buft));
    ggml_backend_buffer_ptr buf_g(ggml_backend_alloc_ctx_tensors_from_buft(ctx_g.get(), dev_buft));
    if (!buf_in || !buf_g) {
        err = "failed to allocate device buffers";
        return TEST_FAIL;
    }
    ggml_backend_tensor_set(w, w_bytes.data(), 0, w_bytes.size());
    ggml_backend_tensor_set(x, x_f32.data(),   0, x_f32.size() * sizeof(float));

    ggml_cgraph * gf = ggml_new_graph(ctx_g.get());
    ggml_build_forward_expand(gf, ids);
    if (ggml_backend_graph_compute(backend, gf) != GGML_STATUS_SUCCESS) {
        err = "graph compute failed";
        return TEST_FAIL;
    }
    ggml_backend_synchronize(backend);

    std::vector<int32_t> out_ids((size_t) M * N);
    ggml_backend_tensor_get(ids, out_ids.data(), 0, out_ids.size() * sizeof(int32_t));

    auto check_wave_bounds_and_uniqueness = [&](const char * tag) -> bool {
        for (int64_t r = 0; r < N; ++r) {
            for (int64_t wv = 0; wv < n_waves; ++wv) {
                const int32_t id0 = out_ids[(size_t) r * M + wv * k_per_wave + 0];
                if (id0 < 0 || id0 >= V_limit) {
                    err = std::string(tag) + " OOB id0=" + std::to_string(id0) + " V_limit=" + std::to_string(V_limit);
                    return false;
                }
                if (k_per_wave == 2) {
                    const int32_t id1 = out_ids[(size_t) r * M + wv * k_per_wave + 1];
                    if (id1 < 0 || id1 >= V_limit) {
                        err = std::string(tag) + " OOB id1=" + std::to_string(id1) + " V_limit=" + std::to_string(V_limit);
                        return false;
                    }
                    if (id1 == id0) {
                        err = std::string(tag) + " duplicate wave candidate id=" + std::to_string(id0) + " wave=" + std::to_string(wv);
                        return false;
                    }
                }
            }
        }
        return true;
    };

    if (!check_wave_bounds_and_uniqueness("normal")) {
        return TEST_FAIL;
    }

    for (int64_t r = 0; r < N; ++r) {
        bool found_planted = false;
        for (int64_t m = 0; m < M; ++m) {
            if (out_ids[(size_t) r * M + m] == planted[(size_t) r]) found_planted = true;
        }
        if (!found_planted) {
            err = "planted winner " + std::to_string(planted[(size_t) r]) + " missed for row=" + std::to_string(r);
            return TEST_FAIL;
        }
    }

    // Exact CPU reference parity for pre-quantized Hadamard full-K shortlist (verifies 1b/2b/3b clips, K_bias, bitplane shifts)
    if (use_hadamard && !use_cap && N <= 9) {
        const int32_t eff_ab = (act_bits == 0) ? 3 : act_bits;
        std::vector<float> w_rot((size_t) V_limit * K);
        std::vector<float> w_scale((size_t) V_limit);
        for (int64_t v = 0; v < V_limit; ++v) {
            float * wr = w_rot.data() + (size_t) v * K;
            cpu_hadamard_rotate_row(w_deq.data() + (size_t) v * K, wr, K);
            double as = 0.0;
            for (int64_t c = 0; c < K; ++c) as += std::fabs((double) wr[c]);
            w_scale[(size_t) v] = (float)(as / (double) K);
        }
        int ref_mismatches = 0;
        for (int64_t r = 0; r < N; ++r) {
            std::vector<float> xr((size_t) K);
            cpu_hadamard_rotate_row(x_f32.data() + (size_t) r * K, xr.data(), K);
            std::vector<int8_t> qx((size_t) K);
            if (eff_ab == 1) {
                for (int64_t c = 0; c < K; ++c) qx[(size_t) c] = (xr[(size_t) c] >= 0.0f) ? 1 : -1;
            } else {
                double ss = 0.0;
                for (int64_t c = 0; c < K; ++c) ss += (double) xr[(size_t) c] * (double) xr[(size_t) c];
                const float rms = std::sqrt(std::max((float)(ss / (double) K), 1e-37f));
                const float half_lvl = (eff_ab == 3) ? 4.0f : 2.0f;
                const float clip_sig = (eff_ab == 3) ? 2.40f : 1.96f;
                const int   max_bin  = (1 << eff_ab) - 1;
                const float inv_c    = half_lvl / (clip_sig * rms);
                for (int64_t c = 0; c < K; ++c) {
                    int k = (int) std::floor(xr[(size_t) c] * inv_c + half_lvl);
                    k = std::max(0, std::min(max_bin, k));
                    qx[(size_t) c] = (int8_t)(2 * k - max_bin);
                }
            }
            for (int64_t wv = 0; wv < n_waves; ++wv) {
                std::vector<std::pair<float, int32_t>> cand;
                cand.reserve(ROWS_PER_WAVE);
                for (int64_t loc = 0; loc < ROWS_PER_WAVE; ++loc) {
                    const int64_t row = loc * n_waves + wv;
                    if (row >= V_limit) continue;
                    const float * wr = w_rot.data() + (size_t) row * K;
                    int idot = 0;
                    for (int64_t c = 0; c < K; ++c) idot += (wr[c] >= 0.0f ? 1 : -1) * (int) qx[(size_t) c];
                    cand.push_back({ w_scale[(size_t) row] * (float) idot, (int32_t) row });
                }
                std::sort(cand.begin(), cand.end(), [](const auto & a, const auto & b) {
                    if (a.first != b.first) return a.first > b.first;
                    return a.second < b.second;
                });
                const float cutoff = cand[(size_t)(k_per_wave - 1)].first;
                const float tol    = 1e-2f * std::max(1.0f, std::fabs(cand[0].first));
                for (int32_t p = 0; p < k_per_wave; ++p) {
                    const int32_t gid = out_ids[(size_t) r * M + wv * k_per_wave + p];
                    float gscore = -INFINITY;
                    for (const auto & kv : cand) {
                        if (kv.second == gid) { gscore = kv.first; break; }
                    }
                    if (gscore < cutoff - tol) {
                        ref_mismatches++;
                    }
                }
            }
        }
        if (ref_mismatches > 0) {
            err = "preq CPU reference mismatches=" + std::to_string(ref_mismatches) + " (act_bits=" + std::to_string(eff_ab) + ")";
            return TEST_FAIL;
        }
    }

        // Adversarial x: zero row, tiny row (1e-25), huge row (1e32 triggers FWHT overflow guard), NaN/+inf/-inf mixed with finite
    if (N >= 4) {
        std::vector<float> x_adv((size_t) N * K, 0.0f);
        for (int64_t c = 0; c < K; ++c) x_adv[(size_t) 1 * K + c] = 1e-25f * x_f32[(size_t) 1 * K + c];
        for (int64_t c = 0; c < K; ++c) x_adv[(size_t) 2 * K + c] = 1e32f  * x_f32[(size_t) 2 * K + c];
        for (int64_t c = 0; c < K; ++c) {
            if (c % 17 == 0)      x_adv[(size_t) 3 * K + c] = std::numeric_limits<float>::quiet_NaN();
            else if (c % 17 == 1) x_adv[(size_t) 3 * K + c] = std::numeric_limits<float>::infinity();
            else if (c % 17 == 2) x_adv[(size_t) 3 * K + c] = -std::numeric_limits<float>::infinity();
            else                  x_adv[(size_t) 3 * K + c] = x_f32[(size_t) 3 * K + c];
        }
        ggml_backend_tensor_set(x, x_adv.data(), 0, x_adv.size() * sizeof(float));
        if (ggml_backend_graph_compute(backend, gf) != GGML_STATUS_SUCCESS) {
            err = "adversarial graph compute failed";
            return TEST_FAIL;
        }
        ggml_backend_synchronize(backend);
        ggml_backend_tensor_get(ids, out_ids.data(), 0, out_ids.size() * sizeof(int32_t));
        if (!check_wave_bounds_and_uniqueness("adversarial")) {
            return TEST_FAIL;
        }
        // Tiny (row 1), huge (row 2), and NaN/inf-corrupted finite (row 3) should all still recover planted winners!
        for (int r : { 1, 2, 3 }) {
            bool ok = false;
            for (int64_t m = 0; m < M; ++m) {
                if (out_ids[(size_t) r * M + m] == planted[(size_t) r]) ok = true;
            }
            if (!ok) {
                err = "adversarial row " + std::to_string(r) + " missed planted winner";
                return TEST_FAIL;
            }
        }
    }
    return TEST_OK;
}

// ----------------------------------------------------------------------------
// Test 3: mtp_gather_gemv (Q4_K, Q6_K, Q8_0, F16, BF16 + optional bias + repacked)
// ----------------------------------------------------------------------------
static test_result test_gather_gemv(
        ggml_backend_t backend, ggml_backend_dev_t dev, std::string & err,
        ggml_type w_type, int64_t K, int64_t V, int64_t M, int64_t N,
        bool with_bias, ggml_backend_buffer_type_t w_buft) {
    std::mt19937 rng(3003 + (int) w_type * 19 + (int) K + (int) N + (with_bias ? 1 : 0));
    std::normal_distribution<float> nd(0.0f, 0.3f);

    std::vector<float> w_f32((size_t) V * K);
    for (float & v : w_f32) v = nd(rng);
    std::vector<uint8_t> w_bytes;
    std::vector<float> w_deq;
    quantize_and_dequant(w_type, K, V, w_f32, w_bytes, w_deq);

    std::vector<float> x_f32((size_t) N * K);
    for (float & v : x_f32) v = nd(rng);

    std::vector<float> b_f32((size_t) V, 0.0f);
    if (with_bias) {
        for (float & v : b_f32) v = nd(rng) * 2.0f;
    }

    std::uniform_int_distribution<int32_t> id_dist(0, (int32_t) V - 1);
    std::vector<int32_t> ids_h((size_t) M * N);
    for (int32_t & id : ids_h) id = id_dist(rng);

    ggml_backend_buffer_type_t dev_buft = ggml_backend_dev_buffer_type(dev);
    ggml_context_ptr ctx_w  = make_noalloc_ctx(4);
    ggml_context_ptr ctx_in = make_noalloc_ctx(8);
    ggml_context_ptr ctx_g  = make_noalloc_ctx(8);
    if (!ctx_w || !ctx_in || !ctx_g) {
        err = "ggml_init failed";
        return TEST_FAIL;
    }

    ggml_tensor * w = ggml_new_tensor_2d(ctx_w.get(), w_type, K, V);
    ggml_backend_buffer_ptr buf_w(ggml_backend_alloc_ctx_tensors_from_buft(ctx_w.get(), w_buft));
    if (!buf_w) {
        if (w_buft != dev_buft) {
            return TEST_NOT_SUPPORTED;
        }
        err = "failed to allocate weight buffer";
        return TEST_FAIL;
    }

    ggml_tensor * x   = ggml_new_tensor_2d(ctx_in.get(), GGML_TYPE_F32, K, N);
    ggml_tensor * ids = ggml_new_tensor_2d(ctx_in.get(), GGML_TYPE_I32, M, N);
    ggml_tensor * b   = with_bias ? ggml_new_tensor_1d(ctx_in.get(), GGML_TYPE_F32, V) : nullptr;

    ggml_tensor * args[4] = { w, x, ids, b };
    ggml_tensor * dst = ggml_custom_4d(
        ctx_g.get(), GGML_TYPE_F32, M, N, 1, 1,
        args, with_bias ? 4 : 3, nullptr, 1, const_cast<char *>("ggml_internal_mtp_gather_gemv"));
    if (!ggml_backend_dev_supports_op(dev, dst)) {
        return TEST_NOT_SUPPORTED;
    }

    ggml_backend_buffer_ptr buf_in(ggml_backend_alloc_ctx_tensors_from_buft(ctx_in.get(), dev_buft));
    ggml_backend_buffer_ptr buf_g(ggml_backend_alloc_ctx_tensors_from_buft(ctx_g.get(), dev_buft));
    if (!buf_in || !buf_g) {
        err = "failed to allocate device buffers";
        return TEST_FAIL;
    }
    ggml_backend_tensor_set(w,   w_bytes.data(), 0, w_bytes.size());
    ggml_backend_tensor_set(x,   x_f32.data(),   0, x_f32.size() * sizeof(float));
    ggml_backend_tensor_set(ids, ids_h.data(),   0, ids_h.size() * sizeof(int32_t));
    if (with_bias) {
        ggml_backend_tensor_set(b, b_f32.data(), 0, b_f32.size() * sizeof(float));
    }

    ggml_cgraph * gf = ggml_new_graph(ctx_g.get());
    ggml_build_forward_expand(gf, dst);
    if (ggml_backend_graph_compute(backend, gf) != GGML_STATUS_SUCCESS) {
        err = "graph compute failed";
        return TEST_FAIL;
    }
    ggml_backend_synchronize(backend);

    std::vector<float> got((size_t) M * N);
    ggml_backend_tensor_get(dst, got.data(), 0, got.size() * sizeof(float));

    for (int64_t r = 0; r < N; ++r) {
        const float * xp = x_f32.data() + (size_t) r * K;
        for (int64_t m = 0; m < M; ++m) {
            const int32_t row = ids_h[(size_t) r * M + m];
            const float * wp = w_deq.data() + (size_t) row * K;
            double acc = with_bias ? (double) b_f32[(size_t) row] : 0.0;
            for (int64_t c = 0; c < K; ++c) {
                acc += (double) wp[c] * (double) xp[c];
            }
            const float ref = (float) acc;
            const float g   = got[(size_t) r * M + m];
            const float ae  = std::fabs(g - ref);
            if (!std::isfinite(g) || ae > 2e-3f * std::max(1.0f, std::fabs(ref))) {
                err = "mismatch at r=" + std::to_string(r) + " m=" + std::to_string(m) +
                      " got=" + std::to_string(g) + " ref=" + std::to_string(ref);
                return TEST_FAIL;
            }
        }
    }
    return TEST_OK;
}

// ----------------------------------------------------------------------------
// Test 4 & 5: mtp_shortlist_topk + mtp_unpack_topk_ids (M<=2048 & M>2048,
//             ties, NaN coercion, prefix consistency across k_top=1/10/40/64)
// ----------------------------------------------------------------------------
static test_result test_shortlist_topk(
        ggml_backend_t backend, ggml_backend_dev_t dev, std::string & err,
        int64_t M, int64_t N) {
    std::mt19937 rng(4004 + (int) M + (int) N * 17);
    std::normal_distribution<float> nd(0.0f, 5.0f);

    std::vector<float>   logits_h((size_t) M * N);
    std::vector<int32_t> ids_h((size_t) M * N);
    for (int64_t r = 0; r < N; ++r) {
        for (int64_t m = 0; m < M; ++m) {
            logits_h[(size_t) r * M + m] = nd(rng);
            ids_h[(size_t) r * M + m]    = (int32_t)(r * 10000 + m * 3 + 7);
        }
        logits_h[(size_t) r * M + 5]     = 25.0f;
        logits_h[(size_t) r * M + 17]    = 25.0f;
        logits_h[(size_t) r * M + 300]   = 25.0f;
        logits_h[(size_t) r * M + 11]    = std::numeric_limits<float>::quiet_NaN();
        logits_h[(size_t) r * M + M - 1] = std::numeric_limits<float>::quiet_NaN();
    }

    ggml_backend_buffer_type_t dev_buft = ggml_backend_dev_buffer_type(dev);
    ggml_context_ptr ctx_in = make_noalloc_ctx(8);
    if (!ctx_in) {
        err = "ggml_init failed";
        return TEST_FAIL;
    }
    ggml_tensor * t_logits = ggml_new_tensor_2d(ctx_in.get(), GGML_TYPE_F32, M, N);
    ggml_tensor * t_ids    = ggml_new_tensor_2d(ctx_in.get(), GGML_TYPE_I32, M, N);

    // Probe support before allocating/uploading inputs
    {
        ggml_context_ptr ctx_p = make_noalloc_ctx(8);
        if (!ctx_p) { err = "ggml_init failed"; return TEST_FAIL; }
        ggml_tensor * s3_args[2] = { t_logits, t_ids };
        ggml_tensor * packed = ggml_custom_4d(
            ctx_p.get(), GGML_TYPE_F32, 2 * 64, N, 1, 1,
            s3_args, 2, nullptr, 1, const_cast<char *>("ggml_internal_mtp_shortlist_topk"));
        packed->op_params[GGML_INTERNAL_OP_PARAMS + 0] = 64;
        ggml_tensor * s4_args[1] = { packed };
        ggml_tensor * unpacked = ggml_custom_4d(
            ctx_p.get(), GGML_TYPE_I32, 64, N, 1, 1,
            s4_args, 1, nullptr, 1, const_cast<char *>("ggml_internal_mtp_unpack_topk_ids"));
        if (!ggml_backend_dev_supports_op(dev, packed) || !ggml_backend_dev_supports_op(dev, unpacked)) {
            return TEST_NOT_SUPPORTED;
        }
    }

    ggml_backend_buffer_ptr buf_in(ggml_backend_alloc_ctx_tensors_from_buft(ctx_in.get(), dev_buft));
    if (!buf_in) {
        err = "failed to allocate input buffer";
        return TEST_FAIL;
    }
    ggml_backend_tensor_set(t_logits, logits_h.data(), 0, logits_h.size() * sizeof(float));
    ggml_backend_tensor_set(t_ids,    ids_h.data(),    0, ids_h.size() * sizeof(int32_t));

    // Precompute exact CPU reference order (descending logit, NaN -> -inf, tie-break by smaller m)
    std::vector<std::vector<int64_t>> ref_order((size_t) N);
    for (int64_t r = 0; r < N; ++r) {
        ref_order[(size_t) r].resize((size_t) M);
        std::iota(ref_order[(size_t) r].begin(), ref_order[(size_t) r].end(), 0);
        const float * lp = logits_h.data() + (size_t) r * M;
        std::sort(ref_order[(size_t) r].begin(), ref_order[(size_t) r].end(), [&](int64_t a, int64_t b) {
            const float va = std::isnan(lp[a]) ? -INFINITY : lp[a];
            const float vb = std::isnan(lp[b]) ? -INFINITY : lp[b];
            if (va != vb) return va > vb;
            return a < b;
        });
    }

    std::vector<float>   k64_logits;
    std::vector<int32_t> k64_ids;

    for (int32_t k_top : { 64, 40, 10, 1 }) {
        ggml_context_ptr ctx_g = make_noalloc_ctx(8);
        if (!ctx_g) { err = "ggml_init failed"; return TEST_FAIL; }
        ggml_tensor * s3_args[2] = { t_logits, t_ids };
        ggml_tensor * packed = ggml_custom_4d(
            ctx_g.get(), GGML_TYPE_F32, 2 * k_top, N, 1, 1,
            s3_args, 2, nullptr, 1, const_cast<char *>("ggml_internal_mtp_shortlist_topk"));
        packed->op_params[GGML_INTERNAL_OP_PARAMS + 0] = k_top;
        ggml_tensor * s4_args[1] = { packed };
        ggml_tensor * unpacked = ggml_custom_4d(
            ctx_g.get(), GGML_TYPE_I32, k_top, N, 1, 1,
            s4_args, 1, nullptr, 1, const_cast<char *>("ggml_internal_mtp_unpack_topk_ids"));

        ggml_backend_buffer_ptr buf_g(ggml_backend_alloc_ctx_tensors_from_buft(ctx_g.get(), dev_buft));
        if (!buf_g) { err = "failed to allocate output buffer"; return TEST_FAIL; }
        ggml_cgraph * gf = ggml_new_graph(ctx_g.get());
        ggml_build_forward_expand(gf, packed);
        ggml_build_forward_expand(gf, unpacked);
        if (ggml_backend_graph_compute(backend, gf) != GGML_STATUS_SUCCESS) {
            err = "topk compute failed k_top=" + std::to_string(k_top);
            return TEST_FAIL;
        }
        ggml_backend_synchronize(backend);

        std::vector<float>   got_p((size_t) 2 * k_top * N);
        std::vector<int32_t> got_u((size_t) k_top * N);
        ggml_backend_tensor_get(packed,   got_p.data(), 0, got_p.size() * sizeof(float));
        ggml_backend_tensor_get(unpacked, got_u.data(), 0, got_u.size() * sizeof(int32_t));

        if (k_top == 64) {
            k64_logits.resize((size_t) 64 * N);
            k64_ids = got_u;
            for (int64_t r = 0; r < N; ++r) {
                for (int32_t j = 0; j < 64; ++j) {
                    k64_logits[(size_t) r * 64 + j] = got_p[(size_t) r * 128 + j];
                }
            }
        }

        for (int64_t r = 0; r < N; ++r) {
            const float   * lp = logits_h.data() + (size_t) r * M;
            const int32_t * ip = ids_h.data()    + (size_t) r * M;
            for (int32_t j = 0; j < k_top; ++j) {
                const int64_t rm   = ref_order[(size_t) r][(size_t) j];
                const float   rv   = std::isnan(lp[rm]) ? -INFINITY : lp[rm];
                const int32_t rid  = ip[rm];
                const float   gv   = got_p[(size_t) r * (2 * k_top) + j];
                const int32_t gpid = f32_as_i32(got_p[(size_t) r * (2 * k_top) + k_top + j]);
                const int32_t guid = got_u[(size_t) r * k_top + j];
                if (std::isnan(gv) || gv != rv || gpid != rid || guid != rid) {
                    err = "k_top=" + std::to_string(k_top) + " r=" + std::to_string(r) +
                          " j=" + std::to_string(j) + " got=(" + std::to_string(gv) + "," +
                          std::to_string(guid) + ") ref=(" + std::to_string(rv) + "," + std::to_string(rid) + ")";
                    return TEST_FAIL;
                }
                if (gv != k64_logits[(size_t) r * 64 + j] || guid != k64_ids[(size_t) r * 64 + j]) {
                    err = "prefix invariant violated for k_top=" + std::to_string(k_top);
                    return TEST_FAIL;
                }
            }
        }
    }
    return TEST_OK;
}

// ----------------------------------------------------------------------------
// Test 6: dspark_markov_build (BF16 / F16 / Q8_0, with/without bias, V_m2 < V_pad)
// ----------------------------------------------------------------------------
static test_result test_dspark_markov_build(
        ggml_backend_t backend, ggml_backend_dev_t dev, std::string & err,
        ggml_type w_type, int64_t R, int64_t V_m2, int64_t V_pad, bool with_bias) {
    const int64_t n_waves = V_pad / ROWS_PER_WAVE;
    const int64_t n_words = R / 32;
    const int64_t m_rows  = 2 * n_words + 3;

    std::mt19937 rng(6006 + (int) w_type * 23 + (int) R + (with_bias ? 1 : 0));
    std::normal_distribution<float> nd(0.0f, 0.5f);

    std::vector<float> w_f32((size_t) V_m2 * R);
    for (float & v : w_f32) v = nd(rng);
    std::vector<uint8_t> w_bytes;
    std::vector<float> w_deq;
    quantize_and_dequant(w_type, R, V_m2, w_f32, w_bytes, w_deq);

    std::vector<float> b_f32((size_t) V_m2, 0.0f);
    if (with_bias) {
        for (float & v : b_f32) v = nd(rng) * 3.0f;
    }

    ggml_backend_buffer_type_t dev_buft = ggml_backend_dev_buffer_type(dev);
    ggml_context_ptr ctx_in = make_noalloc_ctx(8);
    ggml_context_ptr ctx_g  = make_noalloc_ctx(8);
    if (!ctx_in || !ctx_g) {
        err = "ggml_init failed";
        return TEST_FAIL;
    }
    ggml_tensor * w = ggml_new_tensor_2d(ctx_in.get(), w_type, R, V_m2);
    ggml_tensor * b = with_bias ? ggml_new_tensor_1d(ctx_in.get(), GGML_TYPE_F32, V_m2) : nullptr;

    ggml_tensor * args[2] = { w, b };
    ggml_tensor * op = ggml_custom_4d(
        ctx_g.get(), GGML_TYPE_I32, V_pad, m_rows, 1, 1,
        args, with_bias ? 2 : 1, nullptr, 1, const_cast<char *>("ggml_internal_dspark_markov_build"));
    if (!ggml_backend_dev_supports_op(dev, op)) {
        return TEST_NOT_SUPPORTED;
    }

    ggml_backend_buffer_ptr buf_in(ggml_backend_alloc_ctx_tensors_from_buft(ctx_in.get(), dev_buft));
    ggml_backend_buffer_ptr buf_g(ggml_backend_alloc_ctx_tensors_from_buft(ctx_g.get(), dev_buft));
    if (!buf_in || !buf_g) {
        err = "failed to allocate device buffers";
        return TEST_FAIL;
    }
    ggml_backend_tensor_set(w, w_bytes.data(), 0, w_bytes.size());
    if (with_bias) {
        ggml_backend_tensor_set(b, b_f32.data(), 0, b_f32.size() * sizeof(float));
    }

    ggml_cgraph * gf = ggml_new_graph(ctx_g.get());
    ggml_build_forward_expand(gf, op);
    if (ggml_backend_graph_compute(backend, gf) != GGML_STATUS_SUCCESS) {
        err = "graph compute failed";
        return TEST_FAIL;
    }
    ggml_backend_synchronize(backend);

    std::vector<uint32_t> tbl((size_t) V_pad * m_rows);
    ggml_backend_tensor_get(op, tbl.data(), 0, tbl.size() * sizeof(uint32_t));

    int sign_bad = 0, hi_bad = 0, cnt_bad = 0;
    float max_sc_err = 0.0f, max_b_err = 0.0f;

    for (int64_t slot = 0; slot < V_pad; ++slot) {
        const int64_t wave  = slot >> 8;
        const int64_t local = slot & 255;
        const int64_t row   = local * n_waves + wave;
        if (row >= V_m2) {
            for (int64_t r = 0; r < m_rows; ++r) {
                if (tbl[(size_t) r * V_pad + slot] != 0u) {
                    err = "non-zero padding slot=" + std::to_string(slot);
                    return TEST_FAIL;
                }
            }
            continue;
        }
        const float * wp = w_deq.data() + (size_t) row * R;
        float abs_sum = 0.0f;
        for (int64_t c = 0; c < R; ++c) abs_sum += std::fabs(wp[c]);
        const float thresh = 1.23f * (abs_sum / (float) R);

        int got_hi_pop = 0;
        for (int64_t wi = 0; wi < n_words; ++wi) {
            uint32_t exp_s = 0u, exp_h = 0u;
            for (int i = 0; i < 32; ++i) {
                const float v = wp[wi * 32 + i];
                if (v >= 0.0f)             exp_s |= (1u << i);
                if (std::fabs(v) > thresh) exp_h |= (1u << i);
            }
            const uint32_t got_s = tbl[(size_t) wi * V_pad + slot];
            const uint32_t got_h = tbl[(size_t)(n_words + wi) * V_pad + slot];
            got_hi_pop += popcnt32(got_h);
            uint32_t ds = got_s ^ exp_s;
            uint32_t dh = got_h ^ exp_h;
            for (int i = 0; i < 32; ++i) {
                if ((ds & (1u << i)) && std::fabs(wp[wi * 32 + i]) > 1e-6f) sign_bad++;
                if ((dh & (1u << i)) && std::fabs(std::fabs(wp[wi * 32 + i]) - thresh) > 1e-5f) hi_bad++;
            }
        }
        const int32_t got_cnt = (int32_t) tbl[(size_t)(2 * n_words + 0) * V_pad + slot];
        if (got_cnt != got_hi_pop) cnt_bad++;

        const float ref_sc = abs_sum / (float)(R + 2 * got_cnt);
        const float got_sc = u32_as_f32(tbl[(size_t)(2 * n_words + 1) * V_pad + slot]);
        const float ref_b  = with_bias ? b_f32[(size_t) row] : 0.0f;
        const float got_b  = u32_as_f32(tbl[(size_t)(2 * n_words + 2) * V_pad + slot]);
        if (!std::isfinite(got_sc) || !std::isfinite(got_b)) {
            err = "non-finite scale or bias at slot=" + std::to_string(slot);
            return TEST_FAIL;
        }
        max_sc_err = std::max(max_sc_err, std::fabs(got_sc - ref_sc));
        max_b_err  = std::max(max_b_err,  std::fabs(got_b - ref_b));
    }

    if (sign_bad > 0 || hi_bad > 0 || cnt_bad > 0 ||
        !std::isfinite(max_sc_err) || max_sc_err > 1e-4f ||
        !std::isfinite(max_b_err)  || max_b_err  > 1e-5f) {
        err = "sign_bad=" + std::to_string(sign_bad) + " hi_bad=" + std::to_string(hi_bad) +
              " cnt_bad=" + std::to_string(cnt_bad) + " max_sc_err=" + std::to_string(max_sc_err) +
              " max_b_err=" + std::to_string(max_b_err);
        return TEST_FAIL;
    }
    return TEST_OK;
}

// ----------------------------------------------------------------------------
// Test 7 & 8: mtp_sign_scores + dspark_joint_shortlist + full joint 4-stage pipeline
//   Verifies:
//     - mtp_sign_scores calibrated FP16 scores match CPU 3-bit formula across ALL rows 0..N-1
//     - Extreme/NaN/inf handling in mtp_sign_scores (sign-preserving +/-65504 saturation, NaN->0, padding==0)
//     - Same-wave decoys prove BOTH approx_base AND markov_w2+bias are required to keep true_winner in Stage 1
//     - Full Stage-2 gather + topk recovers exact Top-1 and exact logit with V_m2 < V_out
// ----------------------------------------------------------------------------
static test_result test_dspark_joint_pipeline(
        ggml_backend_t backend, ggml_backend_dev_t dev, std::string & err,
        int64_t K, int64_t R, int64_t V_out, int64_t V_m2, int64_t N, int32_t k_pw = 2,
        bool use_hadamard = false, bool calibrate_gain = false) {
    const int64_t n_waves = (V_out + ROWS_PER_WAVE - 1) / ROWS_PER_WAVE;
    const int64_t V_pad   = n_waves * ROWS_PER_WAVE;
    const int64_t n_words = K / 32;
    const int64_t m_rows  = 2 * (R / 32) + 3;
    const int64_t M       = n_waves * k_pw;
    const int32_t k_top   = (int32_t) std::min<int64_t>(10, M);

    std::mt19937 rng(8008 + (int) N * 31 + (int) R * 7 + k_pw);
    std::normal_distribution<float> nd(0.0f, 0.25f);

    std::vector<float> w_out_f32((size_t) V_out * K);
    std::vector<float> w_m2_f32((size_t) V_m2 * R);
    std::vector<float> b_m2_f32((size_t) V_m2);
    std::vector<float> x_f32((size_t) N * K);
    std::vector<float> m_f32((size_t) N * R);

    for (float & v : w_out_f32) v = nd(rng);
    for (float & v : w_m2_f32)  v = nd(rng);
    for (float & v : b_m2_f32)  v = nd(rng);
    for (float & v : x_f32)     v = nd(rng);
    for (float & v : m_f32)     v = nd(rng);

    // Place true_winner AND 4 decoys in the EXACT SAME WAVE (row = local * n_waves + wave) per query r!
    //   - decoy_base[0..1]: huge W_out (~+45), strongly negative W_m2 (~-35) -> joint ~+10
    //     (would take top-2 in the wave and evict true_winner if markov_w2 were ignored!)
    //   - decoy_markov[0..1]: negative W_out (~-35), huge W_m2+bias (~+45) -> joint ~+10
    //     (would take top-2 in the wave and evict true_winner if approx_base were ignored!)
    //   - true_winner: strong W_out (~+22) + strong W_m2+bias (~+22) -> joint ~+44
    //     (beats all 4 decoys ONLY when BOTH approx_base and markov_w2+bias are scored jointly!)
    std::vector<int32_t> true_winner(N);
    for (int64_t r = 0; r < N; ++r) {
        const int64_t wave       = r % n_waves;
        const int64_t base_local = 1 + (r / n_waves) * 6;
        const int32_t winner     = (int32_t)((base_local + 0) * n_waves + wave);
        const int32_t dec_b0     = (int32_t)((base_local + 1) * n_waves + wave);
        const int32_t dec_b1     = (int32_t)((base_local + 2) * n_waves + wave);
        const int32_t dec_m0     = (int32_t)((base_local + 3) * n_waves + wave);
        const int32_t dec_m1     = (int32_t)((base_local + 4) * n_waves + wave);
        GGML_ASSERT(dec_m1 < V_m2);
        true_winner[(size_t) r] = winner;

        const float k_scale = 512.0f / (float) K;
        for (int64_t c = 0; c < K; ++c) {
            const float xv = x_f32[(size_t) r * K + c];
            w_out_f32[(size_t) winner * K + c] =  0.70f * k_scale * xv;
            w_out_f32[(size_t) dec_b0 * K + c] =  1.40f * k_scale * xv;
            w_out_f32[(size_t) dec_b1 * K + c] =  1.35f * k_scale * xv;
            w_out_f32[(size_t) dec_m0 * K + c] = -1.10f * k_scale * xv;
            w_out_f32[(size_t) dec_m1 * K + c] = -1.05f * k_scale * xv;
        }
        const float r_scale = 256.0f / (float) R;
        for (int64_t c = 0; c < R; ++c) {
            const float mv = m_f32[(size_t) r * R + c];
            w_m2_f32[(size_t) winner * R + c] =  1.10f * r_scale * mv;
            w_m2_f32[(size_t) dec_b0 * R + c] = -1.80f * r_scale * mv;
            w_m2_f32[(size_t) dec_b1 * R + c] = -1.75f * r_scale * mv;
            w_m2_f32[(size_t) dec_m0 * R + c] =  2.20f * r_scale * mv;
            w_m2_f32[(size_t) dec_m1 * R + c] =  2.15f * r_scale * mv;
        }
        b_m2_f32[(size_t) winner] =  4.0f;
        b_m2_f32[(size_t) dec_b0] = -4.0f;
        b_m2_f32[(size_t) dec_b1] = -4.0f;
        b_m2_f32[(size_t) dec_m0] =  8.0f;
        b_m2_f32[(size_t) dec_m1] =  7.5f;
    }

    std::vector<uint8_t> w_out_bytes, w_m2_bytes;
    std::vector<float>   w_out_deq,   w_m2_deq;
    quantize_and_dequant(GGML_TYPE_Q8_0, K, V_out, w_out_f32, w_out_bytes, w_out_deq);
    quantize_and_dequant(GGML_TYPE_BF16, R, V_m2,  w_m2_f32,  w_m2_bytes,  w_m2_deq);

    ggml_backend_buffer_type_t dev_buft = ggml_backend_dev_buffer_type(dev);
    ggml_context_ptr ctx_in = make_noalloc_ctx(12);
    ggml_context_ptr ctx_g  = make_noalloc_ctx(32);
    if (!ctx_in || !ctx_g) {
        err = "ggml_init failed";
        return TEST_FAIL;
    }
    ggml_tensor * t_wout = ggml_new_tensor_2d(ctx_in.get(), GGML_TYPE_Q8_0, K, V_out);
    ggml_tensor * t_wm2  = ggml_new_tensor_2d(ctx_in.get(), GGML_TYPE_BF16, R, V_m2);
    ggml_tensor * t_bm2  = ggml_new_tensor_1d(ctx_in.get(), GGML_TYPE_F32,  V_m2);
    ggml_tensor * t_x    = ggml_new_tensor_2d(ctx_in.get(), GGML_TYPE_F32,  K, N);
    ggml_tensor * t_m    = ggml_new_tensor_2d(ctx_in.get(), GGML_TYPE_F32,  R, N);

    ggml_tensor * b1_args[1] = { t_wout };
    ggml_tensor * sign_tbl = ggml_custom_4d(
        ctx_g.get(), GGML_TYPE_I32, V_pad, n_words + 1, 1, 1,
        b1_args, 1, nullptr, 1, const_cast<char *>("ggml_internal_mtp_sign_build"));
    sign_tbl->op_params[GGML_INTERNAL_OP_PARAMS + 0] = use_hadamard ? 1 : 0;

    ggml_tensor * b2_args[2] = { t_wm2, t_bm2 };
    ggml_tensor * markov_tbl = ggml_custom_4d(
        ctx_g.get(), GGML_TYPE_I32, V_pad, m_rows, 1, 1,
        b2_args, 2, nullptr, 1, const_cast<char *>("ggml_internal_dspark_markov_build"));

    ggml_tensor * sc_args[2] = { sign_tbl, t_x };
    ggml_tensor * approx_base = ggml_custom_4d(
        ctx_g.get(), GGML_TYPE_F16, V_pad, N, 1, 1,
        sc_args, 2, nullptr, 1, const_cast<char *>("ggml_internal_mtp_sign_scores"));
    approx_base->op_params[GGML_INTERNAL_OP_PARAMS + 0] = use_hadamard ? 1 : 0;
    approx_base->op_params[GGML_INTERNAL_OP_PARAMS + 1] = calibrate_gain ? 1 : 0;

    ggml_tensor * j_args[3] = { markov_tbl, t_m, approx_base };
    ggml_tensor * sl_ids = ggml_custom_4d(
        ctx_g.get(), GGML_TYPE_I32, M, N, 1, 1,
        j_args, 3, nullptr, 1, const_cast<char *>("ggml_internal_dspark_joint_shortlist"));
    sl_ids->op_params[GGML_INTERNAL_OP_PARAMS + 0] = (int32_t) V_m2;
    sl_ids->op_params[GGML_INTERNAL_OP_PARAMS + 1] = k_pw;
    sl_ids->op_params[GGML_INTERNAL_OP_PARAMS + 2] = calibrate_gain ? 1 : 0;

    ggml_tensor * g1_args[3] = { t_wout, t_x, sl_ids };
    ggml_tensor * base_s = ggml_custom_4d(
        ctx_g.get(), GGML_TYPE_F32, M, N, 1, 1,
        g1_args, 3, nullptr, 1, const_cast<char *>("ggml_internal_mtp_gather_gemv"));

    ggml_tensor * g2_args[4] = { t_wm2, t_m, sl_ids, t_bm2 };
    ggml_tensor * bias_s = ggml_custom_4d(
        ctx_g.get(), GGML_TYPE_F32, M, N, 1, 1,
        g2_args, 4, nullptr, 1, const_cast<char *>("ggml_internal_mtp_gather_gemv"));

    ggml_tensor * col_s = ggml_add(ctx_g.get(), base_s, bias_s);

    ggml_tensor * tk_args[2] = { col_s, sl_ids };
    ggml_tensor * packed = ggml_custom_4d(
        ctx_g.get(), GGML_TYPE_F32, 2 * k_top, N, 1, 1,
        tk_args, 2, nullptr, 1, const_cast<char *>("ggml_internal_mtp_shortlist_topk"));
    packed->op_params[GGML_INTERNAL_OP_PARAMS + 0] = k_top;

    ggml_tensor * u_args[1] = { packed };
    ggml_tensor * ids_topk = ggml_custom_4d(
        ctx_g.get(), GGML_TYPE_I32, k_top, N, 1, 1,
        u_args, 1, nullptr, 1, const_cast<char *>("ggml_internal_mtp_unpack_topk_ids"));

    for (ggml_tensor * op : { sign_tbl, markov_tbl, approx_base, sl_ids, base_s, bias_s, packed, ids_topk }) {
        if (!ggml_backend_dev_supports_op(dev, op)) {
            return TEST_NOT_SUPPORTED;
        }
    }

    ggml_backend_buffer_ptr buf_in(ggml_backend_alloc_ctx_tensors_from_buft(ctx_in.get(), dev_buft));
    ggml_backend_buffer_ptr buf_g(ggml_backend_alloc_ctx_tensors_from_buft(ctx_g.get(), dev_buft));
    if (!buf_in || !buf_g) {
        err = "failed to allocate device buffers";
        return TEST_FAIL;
    }
    ggml_backend_tensor_set(t_wout, w_out_bytes.data(), 0, w_out_bytes.size());
    ggml_backend_tensor_set(t_wm2,  w_m2_bytes.data(),  0, w_m2_bytes.size());
    ggml_backend_tensor_set(t_bm2,  b_m2_f32.data(),    0, b_m2_f32.size() * sizeof(float));
    ggml_backend_tensor_set(t_x,    x_f32.data(),       0, x_f32.size() * sizeof(float));
    ggml_backend_tensor_set(t_m,    m_f32.data(),       0, m_f32.size() * sizeof(float));

    ggml_cgraph * gf = ggml_new_graph(ctx_g.get());
    ggml_build_forward_expand(gf, approx_base);
    ggml_build_forward_expand(gf, sl_ids);
    ggml_build_forward_expand(gf, packed);
    ggml_build_forward_expand(gf, ids_topk);
    if (ggml_backend_graph_compute(backend, gf) != GGML_STATUS_SUCCESS) {
        err = "joint pipeline compute failed";
        return TEST_FAIL;
    }
    ggml_backend_synchronize(backend);

    // 1. Verify approx_base matches CPU calibrated 3-bit score across ALL rows 0..N-1
    std::vector<ggml_fp16_t> ab_h((size_t) V_pad * N);
    ggml_backend_tensor_get(approx_base, ab_h.data(), 0, ab_h.size() * sizeof(ggml_fp16_t));
    std::vector<float> w_out_ref = w_out_deq;
    if (use_hadamard) {
        for (int64_t v = 0; v < V_out; ++v) {
            cpu_hadamard_rotate_row(w_out_deq.data() + (size_t) v * K, w_out_ref.data() + (size_t) v * K, K);
        }
    }
    for (int64_t r = 0; r < N; ++r) {
        std::vector<float> x_rot;
        const float * xr = x_f32.data() + (size_t) r * K;
        if (use_hadamard) {
            x_rot.resize((size_t) K);
            cpu_hadamard_rotate_row(xr, x_rot.data(), K);
            xr = x_rot.data();
        }
        std::vector<int8_t> qx;
        float qu = 0.0f;
        cpu_quant_x_3bit(xr, K, qx, qu, use_hadamard ? 2.40f : 3.0f, calibrate_gain ? 1.5707963f : 1.0f);
        float max_ab_err = 0.0f;
        for (int64_t slot = 0; slot < V_pad; ++slot) {
            const int64_t wave  = slot >> 8;
            const int64_t local = slot & 255;
            const int64_t row   = local * n_waves + wave;
            const float got = ggml_fp16_to_fp32(ab_h[(size_t) r * V_pad + slot]);
            if (!std::isfinite(got)) {
                err = "non-finite approx_base at r=" + std::to_string(r) + " slot=" + std::to_string(slot);
                return TEST_FAIL;
            }
            if (row >= V_out) {
                if (got != 0.0f) {
                    err = "approx_base non-zero at padding r=" + std::to_string(r) + " slot=" + std::to_string(slot);
                    return TEST_FAIL;
                }
                continue;
            }
            const float * wp = w_out_ref.data() + (size_t) row * K;
            int idot = 0;
            double abs_sum = 0.0;
            for (int64_t c = 0; c < K; ++c) {
                idot += (wp[c] >= 0.0f ? 1 : -1) * (int) qx[(size_t) c];
                abs_sum += std::fabs((double) wp[c]);
            }
            const float ref = (float) idot * (float)(abs_sum / (double) K) * qu;
            max_ab_err = std::max(max_ab_err, std::fabs(got - ref));
        }
        if (!std::isfinite(max_ab_err) || max_ab_err > 1e-1f) {
            err = "approx_base calibration error=" + std::to_string(max_ab_err) + " at r=" + std::to_string(r);
            return TEST_FAIL;
        }
    }

    // 2. Verify all shortlist IDs < V_m2, distinct per wave, and match CPU joint formula (verifies Markov gain_mul)
    std::vector<int32_t> sl_h((size_t) M * N);
    ggml_backend_tensor_get(sl_ids, sl_h.data(), 0, sl_h.size() * sizeof(int32_t));
    {
        // Precompute CPU 2-bit Markov representation matching dspark_markov_build_kernel
        std::vector<float> m_scale((size_t) V_m2);
        std::vector<std::vector<int8_t>> m_q((size_t) V_m2, std::vector<int8_t>((size_t) R));
        for (int64_t v = 0; v < V_m2; ++v) {
            const float * wm = w_m2_deq.data() + (size_t) v * R;
            float as = 0.0f;
            for (int64_t c = 0; c < R; ++c) as += std::fabs(wm[c]);
            const float th = 1.23f * (as / (float) R);
            int hi_cnt = 0;
            for (int64_t c = 0; c < R; ++c) {
                const int s = (wm[c] >= 0.0f) ? 1 : -1;
                const bool hi = (std::fabs(wm[c]) > th);
                if (hi) hi_cnt++;
                m_q[(size_t) v][(size_t) c] = (int8_t)(hi ? (3 * s) : s);
            }
            m_scale[(size_t) v] = as / (float)(R + 2 * hi_cnt);
        }
        int joint_mismatches = 0;
        for (int64_t r = 0; r < N; ++r) {
            std::vector<int8_t> qm;
            float qm_unit = 0.0f;
            cpu_quant_x_3bit(m_f32.data() + (size_t) r * R, R, qm, qm_unit, 3.0f, calibrate_gain ? 1.1632f : 1.0f);
            for (int64_t wv = 0; wv < n_waves; ++wv) {
                const int32_t id0 = sl_h[(size_t) r * M + wv * k_pw + 0];
                if (id0 < 0 || id0 >= V_m2) {
                    err = "joint shortlist OOB id0=" + std::to_string(id0) + " V_m2=" + std::to_string(V_m2);
                    return TEST_FAIL;
                }
                if (k_pw == 2) {
                    const int32_t id1 = sl_h[(size_t) r * M + wv * k_pw + 1];
                    if (id1 < 0 || id1 >= V_m2 || id1 == id0) {
                        err = "joint shortlist invalid/dup id1=" + std::to_string(id1);
                        return TEST_FAIL;
                    }
                }
                std::vector<std::pair<float, int32_t>> cand;
                cand.reserve(ROWS_PER_WAVE);
                for (int64_t loc = 0; loc < ROWS_PER_WAVE; ++loc) {
                    const int64_t row = loc * n_waves + wv;
                    if (row >= V_m2) continue;
                    const int64_t slot = wv * ROWS_PER_WAVE + loc;
                    const float bf = ggml_fp16_to_fp32(ab_h[(size_t) r * V_pad + slot]);
                    int idot = 0;
                    for (int64_t c = 0; c < R; ++c) idot += (int) m_q[(size_t) row][(size_t) c] * (int) qm[(size_t) c];
                    const float sc = bf + b_m2_f32[(size_t) row] + m_scale[(size_t) row] * qm_unit * (float) idot;
                    cand.push_back({ sc, (int32_t) row });
                }
                std::sort(cand.begin(), cand.end(), [](const auto & a, const auto & b) {
                    if (a.first != b.first) return a.first > b.first;
                    return a.second < b.second;
                });
                const float cutoff = cand[(size_t)(k_pw - 1)].first;
                const float tol    = 2e-2f * std::max(1.0f, std::fabs(cand[0].first));
                for (int32_t p = 0; p < k_pw; ++p) {
                    const int32_t gid = sl_h[(size_t) r * M + wv * k_pw + p];
                    float gscore = -INFINITY;
                    for (const auto & kv : cand) {
                        if (kv.second == gid) { gscore = kv.first; break; }
                    }
                    if (gscore < cutoff - tol) {
                        joint_mismatches++;
                    }
                }
            }
        }
        if (joint_mismatches > 0) {
            err = "joint shortlist CPU reference mismatches=" + std::to_string(joint_mismatches);
            return TEST_FAIL;
        }
    }

    // 3. Verify Top-1 matches exact full-vocab CPU joint winner and exact Stage-2 logit
    std::vector<float>   got_p((size_t) 2 * k_top * N);
    std::vector<int32_t> got_u((size_t) k_top * N);
    ggml_backend_tensor_get(packed,   got_p.data(), 0, got_p.size() * sizeof(float));
    ggml_backend_tensor_get(ids_topk, got_u.data(), 0, got_u.size() * sizeof(int32_t));

    for (int64_t r = 0; r < N; ++r) {
        const float * xp = x_f32.data() + (size_t) r * K;
        const float * mp = m_f32.data() + (size_t) r * R;
        int32_t ref_best = -1;
        float   ref_val  = -INFINITY;
        for (int64_t v = 0; v < V_m2; ++v) {
            double s = (double) b_m2_f32[(size_t) v];
            const float * wo = w_out_deq.data() + (size_t) v * K;
            const float * wm = w_m2_deq.data()  + (size_t) v * R;
            for (int64_t c = 0; c < K; ++c) s += (double) wo[c] * (double) xp[c];
            for (int64_t c = 0; c < R; ++c) s += (double) wm[c] * (double) mp[c];
            if ((float) s > ref_val) {
                ref_val  = (float) s;
                ref_best = (int32_t) v;
            }
        }
        const int32_t got_best = got_u[(size_t) r * k_top + 0];
        const float   got_val  = got_p[(size_t) r * (2 * k_top) + 0];
        if (got_best != ref_best || ref_best != true_winner[(size_t) r]) {
            err = "r=" + std::to_string(r) + " got_best=" + std::to_string(got_best) +
                  " ref_best=" + std::to_string(ref_best) + " planted=" + std::to_string(true_winner[(size_t) r]);
            return TEST_FAIL;
        }
        if (!std::isfinite(got_val) || std::fabs(got_val - ref_val) > 5e-3f * std::max(1.0f, std::fabs(ref_val))) {
            err = "r=" + std::to_string(r) + " logit mismatch got=" + std::to_string(got_val) +
                  " ref=" + std::to_string(ref_val);
            return TEST_FAIL;
        }
    }

    // 4. Verify mtp_sign_scores sign-preserving FP16 clamp on huge/overflowing x AND explicit NaN/+inf/-inf x
    if (N >= 4) {
        std::vector<float> x_edge = x_f32;
        // row 0: huge scale (1e30 -> triggers FP16 saturation to both +65504 and -65504)
        for (int64_t c = 0; c < K; ++c) x_edge[(size_t) 0 * K + c] = 1e30f * x_f32[(size_t) 0 * K + c];
        // row 1: all NaN -> approx_base must be all 0.0f
        for (int64_t c = 0; c < K; ++c) x_edge[(size_t) 1 * K + c] = std::numeric_limits<float>::quiet_NaN();
        // row 2: all +/-inf -> non-finite skipped in RMS -> approx_base must be all 0.0f
        for (int64_t c = 0; c < K; ++c) x_edge[(size_t) 2 * K + c] = (c & 1) ? std::numeric_limits<float>::infinity() : -std::numeric_limits<float>::infinity();
        // row 3: mixed NaN/+inf/-inf with huge finite values -> finite +/-65504 saturation, no NaN/inf
        for (int64_t c = 0; c < K; ++c) {
            if (c % 11 == 0)      x_edge[(size_t) 3 * K + c] = std::numeric_limits<float>::quiet_NaN();
            else if (c % 11 == 1) x_edge[(size_t) 3 * K + c] = std::numeric_limits<float>::infinity();
            else if (c % 11 == 2) x_edge[(size_t) 3 * K + c] = -std::numeric_limits<float>::infinity();
            else                  x_edge[(size_t) 3 * K + c] = 1e30f * x_f32[(size_t) 3 * K + c];
        }
        ggml_backend_tensor_set(t_x, x_edge.data(), 0, x_edge.size() * sizeof(float));
        if (ggml_backend_graph_compute(backend, gf) != GGML_STATUS_SUCCESS) {
            err = "edge x sign_scores compute failed";
            return TEST_FAIL;
        }
        ggml_backend_synchronize(backend);
        ggml_backend_tensor_get(approx_base, ab_h.data(), 0, ab_h.size() * sizeof(ggml_fp16_t));

        for (int64_t r = 0; r < 4; ++r) {
            int pos_sat = 0, neg_sat = 0;
            for (int64_t slot = 0; slot < V_pad; ++slot) {
                const int64_t wave  = slot >> 8;
                const int64_t local = slot & 255;
                const int64_t row   = local * n_waves + wave;
                const float g = ggml_fp16_to_fp32(ab_h[(size_t) r * V_pad + slot]);
                if (!std::isfinite(g)) {
                    err = "non-finite approx_base on edge r=" + std::to_string(r) + " slot=" + std::to_string(slot);
                    return TEST_FAIL;
                }
                if (row >= V_out && g != 0.0f) {
                    err = "non-zero padding approx_base on edge r=" + std::to_string(r) + " slot=" + std::to_string(slot);
                    return TEST_FAIL;
                }
                if ((r == 1 || r == 2) && g != 0.0f) {
                    err = "expected 0.0f approx_base for all-nonfinite r=" + std::to_string(r);
                    return TEST_FAIL;
                }
                if (g >=  65000.0f) pos_sat++;
                if (g <= -65000.0f) neg_sat++;
            }
            if ((r == 0 || r == 3) && (pos_sat == 0 || neg_sat == 0)) {
                err = "expected +/-65504 saturation on edge r=" + std::to_string(r) +
                      " got pos=" + std::to_string(pos_sat) + " neg=" + std::to_string(neg_sat);
                return TEST_FAIL;
            }
        }
    }

    return TEST_OK;
}

// ----------------------------------------------------------------------------
// Test 9: negative supports_op() validation across all 8 ops
// ----------------------------------------------------------------------------
static test_result test_negative_supports(
        ggml_backend_t backend, ggml_backend_dev_t dev, std::string & err) {
    (void) backend;
    ggml_context_ptr ctx = make_noalloc_ctx(80);
    if (!ctx) {
        err = "ggml_init failed";
        return TEST_FAIL;
    }

    ggml_tensor * ok_w = ggml_new_tensor_2d(ctx.get(), GGML_TYPE_Q8_0, 256, 512);
    ggml_tensor * ok_args[1] = { ok_w };
    ggml_tensor * ok_op = ggml_custom_4d(
        ctx.get(), GGML_TYPE_I32, 512, 9, 1, 1,
        ok_args, 1, nullptr, 1, const_cast<char *>("ggml_internal_mtp_sign_build"));
    if (!ggml_backend_dev_supports_op(dev, ok_op)) {
        return TEST_NOT_SUPPORTED;
    }

    auto expect_false = [&](const char * label, ggml_tensor * op) -> bool {
        if (ggml_backend_dev_supports_op(dev, op)) {
            err = std::string("expected supports_op==false for ") + label;
            return false;
        }
        return true;
    };

    // 1. mtp_sign_build: unsupported F32, wrong dst ne[1], V < 256
    {
        ggml_tensor * wf = ggml_new_tensor_2d(ctx.get(), GGML_TYPE_F32, 256, 512);
        ggml_tensor * a1[1] = { wf };
        if (!expect_false("sign_build F32", ggml_custom_4d(ctx.get(), GGML_TYPE_I32, 512, 9, 1, 1, a1, 1, nullptr, 1, const_cast<char *>("ggml_internal_mtp_sign_build")))) return TEST_FAIL;

        ggml_tensor * wq4 = ggml_new_tensor_2d(ctx.get(), GGML_TYPE_Q4_K, 256, 512);
        ggml_tensor * a2[1] = { wq4 };
        if (!expect_false("sign_build wrong ne1", ggml_custom_4d(ctx.get(), GGML_TYPE_I32, 512, 10, 1, 1, a2, 1, nullptr, 1, const_cast<char *>("ggml_internal_mtp_sign_build")))) return TEST_FAIL;

        ggml_tensor * wq8_small = ggml_new_tensor_2d(ctx.get(), GGML_TYPE_Q8_0, 256, 128);
        ggml_tensor * a3[1] = { wq8_small };
        if (!expect_false("sign_build V<256", ggml_custom_4d(ctx.get(), GGML_TYPE_I32, 256, 9, 1, 1, a3, 1, nullptr, 1, const_cast<char *>("ggml_internal_mtp_sign_build")))) return TEST_FAIL;

        ggml_tensor * op_bad_had = ggml_custom_4d(ctx.get(), GGML_TYPE_I32, 512, 9, 1, 1, ok_args, 1, nullptr, 1, const_cast<char *>("ggml_internal_mtp_sign_build"));
        op_bad_had->op_params[GGML_INTERNAL_OP_PARAMS + 0] = 2;
        if (!expect_false("sign_build bad use_hadamard=2", op_bad_had)) return TEST_FAIL;
    }
    // 2. mtp_sign_shortlist: V_limit > V_pad, invalid k_per_wave=3, bad use_hadamard, bad act_bits / max_active_words
    {
        ggml_tensor * tbl = ggml_new_tensor_2d(ctx.get(), GGML_TYPE_I32, 512, 9);
        ggml_tensor * x   = ggml_new_tensor_2d(ctx.get(), GGML_TYPE_F32, 256, 1);
        ggml_tensor * a[2] = { tbl, x };
        ggml_tensor * op1 = ggml_custom_4d(ctx.get(), GGML_TYPE_I32, 4, 1, 1, 1, a, 2, nullptr, 1, const_cast<char *>("ggml_internal_mtp_sign_shortlist"));
        op1->op_params[GGML_INTERNAL_OP_PARAMS + 0] = 513;
        op1->op_params[GGML_INTERNAL_OP_PARAMS + 1] = 2;
        if (!expect_false("sign_shortlist V_limit>V_pad", op1)) return TEST_FAIL;

        ggml_tensor * op2 = ggml_custom_4d(ctx.get(), GGML_TYPE_I32, 6, 1, 1, 1, a, 2, nullptr, 1, const_cast<char *>("ggml_internal_mtp_sign_shortlist"));
        op2->op_params[GGML_INTERNAL_OP_PARAMS + 0] = 512;
        op2->op_params[GGML_INTERNAL_OP_PARAMS + 1] = 3;
        if (!expect_false("sign_shortlist k_per_wave=3", op2)) return TEST_FAIL;

        ggml_tensor * op3 = ggml_custom_4d(ctx.get(), GGML_TYPE_I32, 4, 1, 1, 1, a, 2, nullptr, 1, const_cast<char *>("ggml_internal_mtp_sign_shortlist"));
        op3->op_params[GGML_INTERNAL_OP_PARAMS + 0] = 512;
        op3->op_params[GGML_INTERNAL_OP_PARAMS + 1] = 2;
        op3->op_params[GGML_INTERNAL_OP_PARAMS + 3] = -1;
        if (!expect_false("sign_shortlist bad use_hadamard=-1", op3)) return TEST_FAIL;

        ggml_tensor * op4 = ggml_custom_4d(ctx.get(), GGML_TYPE_I32, 4, 1, 1, 1, a, 2, nullptr, 1, const_cast<char *>("ggml_internal_mtp_sign_shortlist"));
        op4->op_params[GGML_INTERNAL_OP_PARAMS + 0] = 512;
        op4->op_params[GGML_INTERNAL_OP_PARAMS + 1] = 2;
        op4->op_params[GGML_INTERNAL_OP_PARAMS + 2] = -1;
        if (!expect_false("sign_shortlist negative max_active_words", op4)) return TEST_FAIL;

        ggml_tensor * op5 = ggml_custom_4d(ctx.get(), GGML_TYPE_I32, 4, 1, 1, 1, a, 2, nullptr, 1, const_cast<char *>("ggml_internal_mtp_sign_shortlist"));
        op5->op_params[GGML_INTERNAL_OP_PARAMS + 0] = 512;
        op5->op_params[GGML_INTERNAL_OP_PARAMS + 1] = 2;
        op5->op_params[GGML_INTERNAL_OP_PARAMS + 3] = 1;
        op5->op_params[GGML_INTERNAL_OP_PARAMS + 4] = 4;
        if (!expect_false("sign_shortlist bad act_bits=4", op5)) return TEST_FAIL;

        ggml_tensor * op5b = ggml_custom_4d(ctx.get(), GGML_TYPE_I32, 4, 1, 1, 1, a, 2, nullptr, 1, const_cast<char *>("ggml_internal_mtp_sign_shortlist"));
        op5b->op_params[GGML_INTERNAL_OP_PARAMS + 0] = 512;
        op5b->op_params[GGML_INTERNAL_OP_PARAMS + 1] = 2;
        op5b->op_params[GGML_INTERNAL_OP_PARAMS + 3] = 1;
        op5b->op_params[GGML_INTERNAL_OP_PARAMS + 4] = -1;
        if (!expect_false("sign_shortlist bad act_bits=-1", op5b)) return TEST_FAIL;

        ggml_tensor * op6 = ggml_custom_4d(ctx.get(), GGML_TYPE_I32, 4, 1, 1, 1, a, 2, nullptr, 1, const_cast<char *>("ggml_internal_mtp_sign_shortlist"));
        op6->op_params[GGML_INTERNAL_OP_PARAMS + 0] = 512;
        op6->op_params[GGML_INTERNAL_OP_PARAMS + 1] = 2;
        op6->op_params[GGML_INTERNAL_OP_PARAMS + 3] = 0;
        op6->op_params[GGML_INTERNAL_OP_PARAMS + 4] = 2;
        if (!expect_false("sign_shortlist act_bits=2 without hadamard", op6)) return TEST_FAIL;

        ggml_tensor * op7 = ggml_custom_4d(ctx.get(), GGML_TYPE_I32, 4, 1, 1, 1, a, 2, nullptr, 1, const_cast<char *>("ggml_internal_mtp_sign_shortlist"));
        op7->op_params[GGML_INTERNAL_OP_PARAMS + 0] = 512;
        op7->op_params[GGML_INTERNAL_OP_PARAMS + 1] = 2;
        op7->op_params[GGML_INTERNAL_OP_PARAMS + 2] = 4;
        op7->op_params[GGML_INTERNAL_OP_PARAMS + 3] = 1;
        op7->op_params[GGML_INTERNAL_OP_PARAMS + 4] = 1;
        if (!expect_false("sign_shortlist act_bits=1 with partial-K cap", op7)) return TEST_FAIL;
    }
    // 3. mtp_gather_gemv: unaligned x view_offs
    {
        ggml_tensor * w    = ggml_new_tensor_2d(ctx.get(), GGML_TYPE_Q8_0, 256, 512);
        ggml_tensor * xbig = ggml_new_tensor_1d(ctx.get(), GGML_TYPE_F32, 512);
        ggml_tensor * xbad = ggml_view_2d(ctx.get(), xbig, 256, 1, 256 * sizeof(float), sizeof(float));
        ggml_tensor * ids  = ggml_new_tensor_2d(ctx.get(), GGML_TYPE_I32, 16, 1);
        ggml_tensor * a[3] = { w, xbad, ids };
        if (!expect_false("gather_gemv unaligned x", ggml_custom_4d(ctx.get(), GGML_TYPE_F32, 16, 1, 1, 1, a, 3, nullptr, 1, const_cast<char *>("ggml_internal_mtp_gather_gemv")))) return TEST_FAIL;
    }
    // 4. mtp_shortlist_topk: k_top=0, k_top=65, M < k_top
    {
        ggml_tensor * lg = ggml_new_tensor_2d(ctx.get(), GGML_TYPE_F32, 16, 1);
        ggml_tensor * id = ggml_new_tensor_2d(ctx.get(), GGML_TYPE_I32, 16, 1);
        ggml_tensor * a[2] = { lg, id };
        ggml_tensor * op0 = ggml_custom_4d(ctx.get(), GGML_TYPE_F32, 2, 1, 1, 1, a, 2, nullptr, 1, const_cast<char *>("ggml_internal_mtp_shortlist_topk"));
        op0->op_params[GGML_INTERNAL_OP_PARAMS + 0] = 0;
        if (!expect_false("topk k=0", op0)) return TEST_FAIL;

        ggml_tensor * op65 = ggml_custom_4d(ctx.get(), GGML_TYPE_F32, 130, 1, 1, 1, a, 2, nullptr, 1, const_cast<char *>("ggml_internal_mtp_shortlist_topk"));
        op65->op_params[GGML_INTERNAL_OP_PARAMS + 0] = 65;
        if (!expect_false("topk k=65", op65)) return TEST_FAIL;

        ggml_tensor * op32 = ggml_custom_4d(ctx.get(), GGML_TYPE_F32, 64, 1, 1, 1, a, 2, nullptr, 1, const_cast<char *>("ggml_internal_mtp_shortlist_topk"));
        op32->op_params[GGML_INTERNAL_OP_PARAMS + 0] = 32;
        if (!expect_false("topk M<k_top", op32)) return TEST_FAIL;
    }
    // 5. mtp_unpack_topk_ids: mismatched packed ne[0] and wrong dst type
    {
        ggml_tensor * pk = ggml_new_tensor_2d(ctx.get(), GGML_TYPE_F32, 20, 1);
        ggml_tensor * a[1] = { pk };
        if (!expect_false("unpack bad ne0", ggml_custom_4d(ctx.get(), GGML_TYPE_I32, 11, 1, 1, 1, a, 1, nullptr, 1, const_cast<char *>("ggml_internal_mtp_unpack_topk_ids")))) return TEST_FAIL;
        if (!expect_false("unpack bad type", ggml_custom_4d(ctx.get(), GGML_TYPE_F32, 10, 1, 1, 1, a, 1, nullptr, 1, const_cast<char *>("ggml_internal_mtp_unpack_topk_ids")))) return TEST_FAIL;
    }
    // 6. dspark_markov_build: V_m2 > V_pad, wrong m_rows, mismatched bias len, R > 1024
    {
        ggml_tensor * wm = ggml_new_tensor_2d(ctx.get(), GGML_TYPE_BF16, 256, 600);
        ggml_tensor * a1[1] = { wm };
        if (!expect_false("markov_build V_m2>V_pad", ggml_custom_4d(ctx.get(), GGML_TYPE_I32, 512, 19, 1, 1, a1, 1, nullptr, 1, const_cast<char *>("ggml_internal_dspark_markov_build")))) return TEST_FAIL;

        ggml_tensor * wm2 = ggml_new_tensor_2d(ctx.get(), GGML_TYPE_BF16, 256, 500);
        ggml_tensor * bm_bad = ggml_new_tensor_1d(ctx.get(), GGML_TYPE_F32, 499);
        ggml_tensor * a2[2] = { wm2, bm_bad };
        if (!expect_false("markov_build bad bias len", ggml_custom_4d(ctx.get(), GGML_TYPE_I32, 512, 19, 1, 1, a2, 2, nullptr, 1, const_cast<char *>("ggml_internal_dspark_markov_build")))) return TEST_FAIL;

        ggml_tensor * a3[1] = { wm2 };
        if (!expect_false("markov_build wrong m_rows", ggml_custom_4d(ctx.get(), GGML_TYPE_I32, 512, 18, 1, 1, a3, 1, nullptr, 1, const_cast<char *>("ggml_internal_dspark_markov_build")))) return TEST_FAIL;

        ggml_tensor * wm_big = ggml_new_tensor_2d(ctx.get(), GGML_TYPE_BF16, 1056, 500);
        ggml_tensor * a4[1] = { wm_big };
        if (!expect_false("markov_build R>1024", ggml_custom_4d(ctx.get(), GGML_TYPE_I32, 512, 69, 1, 1, a4, 1, nullptr, 1, const_cast<char *>("ggml_internal_dspark_markov_build")))) return TEST_FAIL;
    }
    // 7. mtp_sign_scores: wrong dst type (F32 instead of F16) and mismatched V_pad
    {
        ggml_tensor * tbl  = ggml_new_tensor_2d(ctx.get(), GGML_TYPE_I32, 512, 9);
        ggml_tensor * x    = ggml_new_tensor_2d(ctx.get(), GGML_TYPE_F32, 256, 1);
        ggml_tensor * a[2] = { tbl, x };
        if (!expect_false("sign_scores F32 dst", ggml_custom_4d(ctx.get(), GGML_TYPE_F32, 512, 1, 1, 1, a, 2, nullptr, 1, const_cast<char *>("ggml_internal_mtp_sign_scores")))) return TEST_FAIL;
        if (!expect_false("sign_scores bad V_pad", ggml_custom_4d(ctx.get(), GGML_TYPE_F16, 256, 1, 1, 1, a, 2, nullptr, 1, const_cast<char *>("ggml_internal_mtp_sign_scores")))) return TEST_FAIL;
        ggml_tensor * op_bh = ggml_custom_4d(ctx.get(), GGML_TYPE_F16, 512, 1, 1, 1, a, 2, nullptr, 1, const_cast<char *>("ggml_internal_mtp_sign_scores"));
        op_bh->op_params[GGML_INTERNAL_OP_PARAMS + 0] = 2;
        if (!expect_false("sign_scores bad use_hadamard=2", op_bh)) return TEST_FAIL;
        ggml_tensor * op_bg = ggml_custom_4d(ctx.get(), GGML_TYPE_F16, 512, 1, 1, 1, a, 2, nullptr, 1, const_cast<char *>("ggml_internal_mtp_sign_scores"));
        op_bg->op_params[GGML_INTERNAL_OP_PARAMS + 1] = 2;
        if (!expect_false("sign_scores bad calibrate_gain=2", op_bg)) return TEST_FAIL;
        ggml_tensor * op_bg2 = ggml_custom_4d(ctx.get(), GGML_TYPE_F16, 512, 1, 1, 1, a, 2, nullptr, 1, const_cast<char *>("ggml_internal_mtp_sign_scores"));
        op_bg2->op_params[GGML_INTERNAL_OP_PARAMS + 1] = -1;
        if (!expect_false("sign_scores bad calibrate_gain=-1", op_bg2)) return TEST_FAIL;
    }
    // 8. dspark_joint_shortlist: V_limit > V_pad, wrong base type (F32), bad k_per_wave=3, bad calibrate_gain=2
    {
        ggml_tensor * mtbl = ggml_new_tensor_2d(ctx.get(), GGML_TYPE_I32, 512, 19);
        ggml_tensor * m    = ggml_new_tensor_2d(ctx.get(), GGML_TYPE_F32, 256, 1);
        ggml_tensor * ab16 = ggml_new_tensor_2d(ctx.get(), GGML_TYPE_F16, 512, 1);
        ggml_tensor * ab32 = ggml_new_tensor_2d(ctx.get(), GGML_TYPE_F32, 512, 1);

        ggml_tensor * a1[3] = { mtbl, m, ab16 };
        ggml_tensor * op1 = ggml_custom_4d(ctx.get(), GGML_TYPE_I32, 4, 1, 1, 1, a1, 3, nullptr, 1, const_cast<char *>("ggml_internal_dspark_joint_shortlist"));
        op1->op_params[GGML_INTERNAL_OP_PARAMS + 0] = 513;
        op1->op_params[GGML_INTERNAL_OP_PARAMS + 1] = 2;
        if (!expect_false("joint_shortlist V_limit>V_pad", op1)) return TEST_FAIL;

        ggml_tensor * op2 = ggml_custom_4d(ctx.get(), GGML_TYPE_I32, 6, 1, 1, 1, a1, 3, nullptr, 1, const_cast<char *>("ggml_internal_dspark_joint_shortlist"));
        op2->op_params[GGML_INTERNAL_OP_PARAMS + 0] = 512;
        op2->op_params[GGML_INTERNAL_OP_PARAMS + 1] = 3;
        if (!expect_false("joint_shortlist k_per_wave=3", op2)) return TEST_FAIL;

        ggml_tensor * a3[3] = { mtbl, m, ab32 };
        ggml_tensor * op3 = ggml_custom_4d(ctx.get(), GGML_TYPE_I32, 4, 1, 1, 1, a3, 3, nullptr, 1, const_cast<char *>("ggml_internal_dspark_joint_shortlist"));
        op3->op_params[GGML_INTERNAL_OP_PARAMS + 0] = 512;
        op3->op_params[GGML_INTERNAL_OP_PARAMS + 1] = 2;
        if (!expect_false("joint_shortlist F32 base", op3)) return TEST_FAIL;

        ggml_tensor * op4 = ggml_custom_4d(ctx.get(), GGML_TYPE_I32, 4, 1, 1, 1, a1, 3, nullptr, 1, const_cast<char *>("ggml_internal_dspark_joint_shortlist"));
        op4->op_params[GGML_INTERNAL_OP_PARAMS + 0] = 512;
        op4->op_params[GGML_INTERNAL_OP_PARAMS + 1] = 2;
        op4->op_params[GGML_INTERNAL_OP_PARAMS + 2] = 2;
        if (!expect_false("joint_shortlist bad calibrate_gain=2", op4)) return TEST_FAIL;

        ggml_tensor * op5 = ggml_custom_4d(ctx.get(), GGML_TYPE_I32, 4, 1, 1, 1, a1, 3, nullptr, 1, const_cast<char *>("ggml_internal_dspark_joint_shortlist"));
        op5->op_params[GGML_INTERNAL_OP_PARAMS + 0] = 512;
        op5->op_params[GGML_INTERNAL_OP_PARAMS + 1] = 2;
        op5->op_params[GGML_INTERNAL_OP_PARAMS + 2] = -1;
        if (!expect_false("joint_shortlist bad calibrate_gain=-1", op5)) return TEST_FAIL;
    }

    return TEST_OK;
}

struct test_case {
    std::string name;
    std::function<test_result(ggml_backend_t, ggml_backend_dev_t, std::string &)> run;
};

int main(void) {
    ggml_backend_load_all();

    int n_ok   = 0;
    int n_fail = 0;

    for (size_t i = 0; i < ggml_backend_dev_count(); ++i) {
        ggml_backend_dev_t dev = ggml_backend_dev_get(i);
        ggml_backend_ptr backend(ggml_backend_dev_init(dev, nullptr));
        if (!backend) {
            printf("%s: failed to init, skipped\n", ggml_backend_dev_name(dev));
            continue;
        }

        ggml_backend_buffer_type_t dev_buft    = ggml_backend_dev_buffer_type(dev);
        ggml_backend_buffer_type_t repack_buft = find_repack_buft(dev);

        std::vector<test_case> tests;

        // Op 1: mtp_sign_build (canonical + repacked if available)
        for (ggml_type t : { GGML_TYPE_Q4_K, GGML_TYPE_Q6_K, GGML_TYPE_Q8_0 }) {
            tests.push_back({
                std::string("sign_build canonical ") + ggml_type_name(t) + " K=512 V=2100",
                [=](ggml_backend_t b, ggml_backend_dev_t d, std::string & e) {
                    return test_sign_build(b, d, e, t, 512, 2100, dev_buft);
                }
            });
            if (repack_buft) {
                tests.push_back({
                    std::string("sign_build repacked ") + ggml_type_name(t) + " K=768 V=2100",
                    [=](ggml_backend_t b, ggml_backend_dev_t d, std::string & e) {
                        return test_sign_build(b, d, e, t, 768, 2100, repack_buft);
                    }
                });
                if (t == GGML_TYPE_Q4_K) {
                    // Power-of-two K=512 (n_sub=16 -> nsp=17 stride padding) and odd V=2101 (align4 rounding)
                    tests.push_back({
                        "sign_build repacked q4_K K=512 V=2101 (nsp+align4)",
                        [=](ggml_backend_t b, ggml_backend_dev_t d, std::string & e) {
                            return test_sign_build(b, d, e, t, 512, 2101, repack_buft);
                        }
                    });
                }
            }
        }
        // Specialized Inkling-2-Mini K=2304 (72 words) + Hadamard build tests (canonical + repacked, pow2 & 2-round)
        tests.push_back({
            "sign_build canonical Q8_0 K=2304 V=1100",
            [=](ggml_backend_t b, ggml_backend_dev_t d, std::string & e) {
                return test_sign_build(b, d, e, GGML_TYPE_Q8_0, 2304, 1100, dev_buft);
            }
        });
        for (ggml_type t : { GGML_TYPE_Q4_K, GGML_TYPE_Q6_K, GGML_TYPE_Q8_0 }) {
            tests.push_back({
                std::string("sign_build Hadamard canonical ") + ggml_type_name(t) + " K=768 V=1100 (2-round)",
                [=](ggml_backend_t b, ggml_backend_dev_t d, std::string & e) {
                    return test_sign_build(b, d, e, t, 768, 1100, dev_buft, true);
                }
            });
            if (repack_buft) {
                tests.push_back({
                    std::string("sign_build Hadamard repacked ") + ggml_type_name(t) + " K=768 V=1100 (2-round)",
                    [=](ggml_backend_t b, ggml_backend_dev_t d, std::string & e) {
                        return test_sign_build(b, d, e, t, 768, 1100, repack_buft, true);
                    }
                });
                if (t == GGML_TYPE_Q4_K) {
                    tests.push_back({
                        "sign_build Hadamard repacked q4_K K=512 V=2101 (nsp+align4)",
                        [=](ggml_backend_t b, ggml_backend_dev_t d, std::string & e) {
                            return test_sign_build(b, d, e, t, 512, 2101, repack_buft, true);
                        }
                    });
                }
            }
        }
        tests.push_back({
            "sign_build Hadamard canonical Q8_0 K=96 V=600 (block=32, 2-round)",
            [=](ggml_backend_t b, ggml_backend_dev_t d, std::string & e) {
                return test_sign_build(b, d, e, GGML_TYPE_Q8_0, 96, 600, dev_buft, true);
            }
        });
        tests.push_back({
            "sign_build Hadamard canonical Q8_0 K=2048 V=1100 (1-round pow2)",
            [=](ggml_backend_t b, ggml_backend_dev_t d, std::string & e) {
                return test_sign_build(b, d, e, GGML_TYPE_Q8_0, 2048, 1100, dev_buft, true);
            }
        });
        tests.push_back({
            "sign_build Hadamard canonical Q8_0 K=2304 V=1100 (2-round Inkling)",
            [=](ggml_backend_t b, ggml_backend_dev_t d, std::string & e) {
                return test_sign_build(b, d, e, GGML_TYPE_Q8_0, 2304, 1100, dev_buft, true);
            }
        });
        tests.push_back({
            "sign_build Hadamard canonical Q8_0 K=8192 V=512 (max 32 KiB LDS)",
            [=](ggml_backend_t b, ggml_backend_dev_t d, std::string & e) {
                return test_sign_build(b, d, e, GGML_TYPE_Q8_0, 8192, 512, dev_buft, true);
            }
        });

        // Op 2: mtp_sign_shortlist across kR specializations (N=1,2,4,8,9), k_per_wave=1/2,
        //       specialized kFixedWords=72 (K=2304), V_limit<V, and dynamic X-energy word cap
        for (int64_t N : { 1, 2, 4, 8, 9 }) {
            tests.push_back({
                "sign_shortlist K=512 V=2100 V_lim=2000 k=2 N=" + std::to_string(N),
                [=](ggml_backend_t b, ggml_backend_dev_t d, std::string & e) {
                    return test_sign_shortlist(b, d, e, 512, 2100, 2000, N, 2, 0);
                }
            });
        }
        tests.push_back({
            "sign_shortlist K=2304 (fixed 72w) V=2100 V_lim=2000 k=2 N=4",
            [=](ggml_backend_t b, ggml_backend_dev_t d, std::string & e) {
                return test_sign_shortlist(b, d, e, 2304, 2100, 2000, 4, 2, 0);
            }
        });
        tests.push_back({
            "sign_shortlist K=512 V=2100 V_lim=2000 k=1 N=4",
            [=](ggml_backend_t b, ggml_backend_dev_t d, std::string & e) {
                return test_sign_shortlist(b, d, e, 512, 2100, 2000, 4, 1, 0);
            }
        });
        tests.push_back({
            "sign_shortlist dynamic-cap K=3072 max_words=48 V=2048 N=4",
            [=](ggml_backend_t b, ggml_backend_dev_t d, std::string & e) {
                return test_sign_shortlist(b, d, e, 3072, 2048, 2048, 4, 2, 48);
            }
        });
        tests.push_back({
            "sign_shortlist Hadamard pow2 K=512 V=2100 V_lim=2000 k=2 N=9",
            [=](ggml_backend_t b, ggml_backend_dev_t d, std::string & e) {
                return test_sign_shortlist(b, d, e, 512, 2100, 2000, 9, 2, 0, true);
            }
        });
        tests.push_back({
            "sign_shortlist Hadamard 2-round K=2304 (fixed 72w) V=2100 V_lim=2000 k=2 N=4",
            [=](ggml_backend_t b, ggml_backend_dev_t d, std::string & e) {
                return test_sign_shortlist(b, d, e, 2304, 2100, 2000, 4, 2, 0, true);
            }
        });
        tests.push_back({
            "sign_shortlist Hadamard max-LDS K=8192 V=1024 V_lim=1000 k=2 N=4",
            [=](ggml_backend_t b, ggml_backend_dev_t d, std::string & e) {
                return test_sign_shortlist(b, d, e, 8192, 1024, 1000, 4, 2, 0, true);
            }
        });
        for (int32_t ab : { 1, 2, 3 }) {
            for (int64_t N : { 1, 2, 3, 5, 6, 7, 8, 9 }) {
                tests.push_back({
                    "sign_shortlist Hadamard preq act_bits=" + std::to_string(ab) + " K=512 V=2100 k=2 N=" + std::to_string(N),
                    [=](ggml_backend_t b, ggml_backend_dev_t d, std::string & e) {
                        return test_sign_shortlist(b, d, e, 512, 2100, 2000, N, 2, 0, true, ab);
                    }
                });
            }
            tests.push_back({
                "sign_shortlist Hadamard preq act_bits=" + std::to_string(ab) + " sub-warp K=96 V=600 k=2 N=4",
                [=](ggml_backend_t b, ggml_backend_dev_t d, std::string & e) {
                    return test_sign_shortlist(b, d, e, 96, 600, 580, 4, 2, 0, true, ab);
                }
            });
            tests.push_back({
                "sign_shortlist Hadamard preq act_bits=" + std::to_string(ab) + " 2-round K=2304 V=2100 k=1 N=6",
                [=](ggml_backend_t b, ggml_backend_dev_t d, std::string & e) {
                    return test_sign_shortlist(b, d, e, 2304, 2100, 2000, 6, 1, 0, true, ab);
                }
            });
        }
        // Multi-tile rot_tile=64 boundary test (N=70 -> 64 + 6)
        tests.push_back({
            "sign_shortlist Hadamard preq act_bits=2 multi-tile K=512 V=2100 k=2 N=70",
            [=](ggml_backend_t b, ggml_backend_dev_t d, std::string & e) {
                return test_sign_shortlist(b, d, e, 512, 2100, 2000, 70, 2, 0, true, 2);
            }
        });
        tests.push_back({
            "sign_shortlist Hadamard preq act_bits=1 max-LDS K=8192 V=1024 k=2 N=8",
            [=](ggml_backend_t b, ggml_backend_dev_t d, std::string & e) {
                return test_sign_shortlist(b, d, e, 8192, 1024, 1000, 8, 2, 0, true, 1);
            }
        });
        tests.push_back({
            "sign_shortlist Hadamard preq act_bits=3 max-LDS K=8192 V=1024 k=2 N=6",
            [=](ggml_backend_t b, ggml_backend_dev_t d, std::string & e) {
                return test_sign_shortlist(b, d, e, 8192, 1024, 1000, 6, 2, 0, true, 3);
            }
        });
        tests.push_back({
            "sign_shortlist Hadamard preq act_bits=3 max-LDS 24KiB K=8192 V=1024 k=2 N=8",
            [=](ggml_backend_t b, ggml_backend_dev_t d, std::string & e) {
                return test_sign_shortlist(b, d, e, 8192, 1024, 1000, 8, 2, 0, true, 3);
            }
        });
        tests.push_back({
            "sign_shortlist Hadamard partial-K cap K=2048 max_words=48 V=2048 N=4",
            [=](ggml_backend_t b, ggml_backend_dev_t d, std::string & e) {
                return test_sign_shortlist(b, d, e, 2048, 2048, 2048, 4, 2, 48, true, 3);
            }
        });

        // Op 3: mtp_gather_gemv (canonical + repacked + fused bias on all 5 weight types)
        for (ggml_type t : { GGML_TYPE_Q4_K, GGML_TYPE_Q6_K, GGML_TYPE_Q8_0, GGML_TYPE_F16, GGML_TYPE_BF16 }) {
            tests.push_back({
                std::string("gather_gemv canonical ") + ggml_type_name(t) + " K=512 M=513 N=5",
                [=](ggml_backend_t b, ggml_backend_dev_t d, std::string & e) {
                    return test_gather_gemv(b, d, e, t, 512, 2100, 513, 5, false, dev_buft);
                }
            });
            tests.push_back({
                std::string("gather_gemv+bias canonical ") + ggml_type_name(t) + " K=256 M=513 N=4",
                [=](ggml_backend_t b, ggml_backend_dev_t d, std::string & e) {
                    return test_gather_gemv(b, d, e, t, 256, 2000, 513, 4, true, dev_buft);
                }
            });
            if (repack_buft && (t == GGML_TYPE_Q4_K || t == GGML_TYPE_Q6_K || t == GGML_TYPE_Q8_0)) {
                tests.push_back({
                    std::string("gather_gemv repacked ") + ggml_type_name(t) + " K=768 M=513 N=4",
                    [=](ggml_backend_t b, ggml_backend_dev_t d, std::string & e) {
                        return test_gather_gemv(b, d, e, t, 768, 2100, 513, 4, false, repack_buft);
                    }
                });
                if (t == GGML_TYPE_Q4_K) {
                    tests.push_back({
                        "gather_gemv repacked q4_K K=512 V=2101 M=513 N=4 (nsp+align4)",
                        [=](ggml_backend_t b, ggml_backend_dev_t d, std::string & e) {
                            return test_gather_gemv(b, d, e, t, 512, 2101, 513, 4, false, repack_buft);
                        }
                    });
                }
            }
        }

        // Ops 4 & 5: mtp_shortlist_topk + unpack (exact M=2048 reg boundary and M=2049 large path)
        tests.push_back({
            "shortlist_topk+unpack M=2048 (reg boundary) N=4",
            [=](ggml_backend_t b, ggml_backend_dev_t d, std::string & e) {
                return test_shortlist_topk(b, d, e, 2048, 4);
            }
        });
        tests.push_back({
            "shortlist_topk+unpack M=2049 (large path) N=4",
            [=](ggml_backend_t b, ggml_backend_dev_t d, std::string & e) {
                return test_shortlist_topk(b, d, e, 2049, 4);
            }
        });

        // Op 6: dspark_markov_build
        for (ggml_type t : { GGML_TYPE_BF16, GGML_TYPE_F16, GGML_TYPE_Q8_0 }) {
            tests.push_back({
                std::string("dspark_markov_build ") + ggml_type_name(t) + " R=256 V_m2=2000 V_pad=2304 bias=1",
                [=](ggml_backend_t b, ggml_backend_dev_t d, std::string & e) {
                    return test_dspark_markov_build(b, d, e, t, 256, 2000, 2304, true);
                }
            });
        }
        tests.push_back({
            "dspark_markov_build BF16 R=64 V_m2=1000 V_pad=1024 bias=0",
            [=](ggml_backend_t b, ggml_backend_dev_t d, std::string & e) {
                return test_dspark_markov_build(b, d, e, GGML_TYPE_BF16, 64, 1000, 1024, false);
            }
        });

        // Ops 7 & 8: mtp_sign_scores + dspark_joint_shortlist + full 4-stage pipeline (same-wave decoys)
        for (int64_t N : { 1, 4, 8 }) {
            tests.push_back({
                "dspark_joint_pipeline K=512 R=256 V_out=2100 V_m2=2000 k=2 N=" + std::to_string(N),
                [=](ggml_backend_t b, ggml_backend_dev_t d, std::string & e) {
                    return test_dspark_joint_pipeline(b, d, e, 512, 256, 2100, 2000, N, 2);
                }
            });
        }
        tests.push_back({
            "dspark_joint_pipeline K=2304 (fixed 72w) R=64 (generic R) V_out=2100 V_m2=2000 k=1 N=4",
            [=](ggml_backend_t b, ggml_backend_dev_t d, std::string & e) {
                return test_dspark_joint_pipeline(b, d, e, 2304, 64, 2100, 2000, 4, 1);
            }
        });
        tests.push_back({
            "dspark_joint_pipeline Hadamard pow2 K=512 R=256 V_out=2100 V_m2=2000 k=2 N=4",
            [=](ggml_backend_t b, ggml_backend_dev_t d, std::string & e) {
                return test_dspark_joint_pipeline(b, d, e, 512, 256, 2100, 2000, 4, 2, true);
            }
        });
        tests.push_back({
            "dspark_joint_pipeline Hadamard 2-round K=2304 (fixed 72w) R=256 V_out=2100 V_m2=2000 k=2 N=4",
            [=](ggml_backend_t b, ggml_backend_dev_t d, std::string & e) {
                return test_dspark_joint_pipeline(b, d, e, 2304, 256, 2100, 2000, 4, 2, true);
            }
        });
        tests.push_back({
            "dspark_joint_pipeline unrotated calibrated K=512 R=256 V_out=2100 V_m2=2000 k=2 N=4",
            [=](ggml_backend_t b, ggml_backend_dev_t d, std::string & e) {
                return test_dspark_joint_pipeline(b, d, e, 512, 256, 2100, 2000, 4, 2, false, true);
            }
        });
        tests.push_back({
            "dspark_joint_pipeline Hadamard calibrated pow2 K=512 R=256 V_out=2100 V_m2=2000 k=2 N=4",
            [=](ggml_backend_t b, ggml_backend_dev_t d, std::string & e) {
                return test_dspark_joint_pipeline(b, d, e, 512, 256, 2100, 2000, 4, 2, true, true);
            }
        });
        tests.push_back({
            "dspark_joint_pipeline Hadamard calibrated 2-round K=2304 R=256 V_out=2100 V_m2=2000 k=2 N=4",
            [=](ggml_backend_t b, ggml_backend_dev_t d, std::string & e) {
                return test_dspark_joint_pipeline(b, d, e, 2304, 256, 2100, 2000, 4, 2, true, true);
            }
        });

        // Negative supports_op() checks across all 8 ops
        tests.push_back({
            "negative supports_op validation",
            [](ggml_backend_t b, ggml_backend_dev_t d, std::string & e) {
                return test_negative_supports(b, d, e);
            }
        });

        printf("%s (%s)%s\n", ggml_backend_dev_name(dev), ggml_backend_dev_description(dev),
               repack_buft ? " [+Repacked]" : "");
        int n_skip = 0;
        for (const test_case & tc : tests) {
            std::string err;
            switch (tc.run(backend.get(), dev, err)) {
                case TEST_OK:
                    printf("  %s: OK\n", tc.name.c_str());
                    n_ok++;
                    break;
                case TEST_FAIL:
                    printf("  %s: FAIL\n    %s\n", tc.name.c_str(), err.c_str());
                    n_fail++;
                    break;
                case TEST_NOT_SUPPORTED:
                    n_skip++;
                    break;
            }
        }
        if (n_skip > 0) {
            printf("  %d of %d not supported\n", n_skip, (int) tests.size());
        }
    }

    printf("%d passed, %d failed\n", n_ok, n_fail);
    return n_fail == 0 ? 0 : 1;
}
