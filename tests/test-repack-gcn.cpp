// Model-free GPU correctness tests for MI50 GCN-repacked kernels (repack-gcn.cu + mmid-bounds.cu).
//
// Dynamically allocates weights on the device's "<dev>_Repacked" extra buffer type
// (which test-backend-ops cannot exercise) and verifies against CPU reference:
//   1. 2D MUL_MAT across all active repacked types, ne11={1, 4, 9, 33, 64}, pow2 K=512 (nsp+1) & K=768, odd M=257
//   2. 3D MUL_MAT_ID across active 3D repacked types, n_tokens={1 (decode), 4 (small), 20 (batched MMQ)},
//      with normal ids, partial -1 skipped slots, and all -1 skipped slots (exact 0.0f check, P0-1)
//   3. 3D MUL_MAT_ID route_hit ne11=1 -> ne11=n_used (src1_is_dst) reuse check
//   4. Fused repacked GLU: MoE 3D Q4_K K=2560 (glu16 T=1, glu16_dedup T=3) with -1 skipped slots
//   5. Inline q8_1 emitters at K=1024 (RMS_NORM->MUL->MUL_MAT & SCALE->SILU->MUL_MAT on repacked Q4_K, P1-7)
//   6. Fused Q5_1 down_reduce (T=1, when GGML_CUDA_REPACK_Q5_1=1) with partial & all -1 slots (poisoned dst)
//   7. Mixed repacked-2D-shared + unrepacked-3D-routed MoE graph

#include "ggml.h"
#include "ggml-alloc.h"
#include "ggml-backend.h"
#include "ggml-cpp.h"

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <limits>
#include <random>
#include <string>
#include <vector>

static int g_pass = 0;
static int g_skip = 0;
static int g_fail = 0;

static void report(const std::string & name, int status, const std::string & err = "") {
    if (status > 0) {
        printf("  %-62s OK\n", name.c_str());
        g_pass++;
    } else if (status == 0) {
        printf("  %-62s SKIP%s%s%s\n", name.c_str(), err.empty() ? "" : " (", err.c_str(), err.empty() ? "" : ")");
        g_skip++;
    } else {
        fprintf(stderr, "  %-62s FAIL: %s\n", name.c_str(), err.c_str());
        g_fail++;
    }
}

static ggml_backend_buffer_type_t find_repack_buft(ggml_backend_dev_t dev) {
    ggml_backend_reg_t reg = ggml_backend_dev_backend_reg(dev);
    if (!reg) return nullptr;
    auto fn = (ggml_backend_dev_get_extra_bufts_t)
        ggml_backend_reg_get_proc_address(reg, "ggml_backend_dev_get_extra_bufts");
    if (!fn) return nullptr;
    ggml_backend_buffer_type_t * extra = fn(dev);
    while (extra && *extra) {
        const char * name = ggml_backend_buft_name(*extra);
        if (name && std::strstr(name, "Repacked") != nullptr) {
            return *extra;
        }
        ++extra;
    }
    return nullptr;
}

static ggml_context_ptr make_noalloc_ctx(size_t n_tensors) {
    struct ggml_init_params p = {
        /* .mem_size   = */ ggml_tensor_overhead() * n_tensors + ggml_graph_overhead_custom(4096, false),
        /* .mem_buffer = */ nullptr,
        /* .no_alloc   = */ true,
    };
    return ggml_context_ptr(ggml_init(p));
}

static std::vector<uint8_t> make_quant_weights(ggml_type type, int64_t K, int64_t n_rows, uint32_t seed) {
    std::mt19937 rng(seed);
    std::normal_distribution<float> nd(0.0f, 0.25f);
    std::vector<float> f((size_t) K * n_rows);
    for (float & v : f) v = nd(rng);
    std::vector<uint8_t> q(ggml_row_size(type, K) * (size_t) n_rows);
    ggml_quantize_init(type);
    ggml_quantize_chunk(type, f.data(), q.data(), 0, n_rows, K, nullptr);
    return q;
}

static double calc_nmse(const std::vector<float> & ref, const std::vector<float> & got) {
    if (ref.size() != got.size()) return 1e9;
    double err2 = 0.0, ref2 = 0.0;
    for (size_t i = 0; i < ref.size(); ++i) {
        if (!std::isfinite(ref[i]) || !std::isfinite(got[i])) return 1e9;
        const double d = (double) got[i] - (double) ref[i];
        err2 += d * d;
        ref2 += (double) ref[i] * (double) ref[i];
    }
    if (ref2 == 0.0) return std::sqrt(err2);
    return err2 / ref2;
}

// ----------------------------------------------------------------------------
// 1. 2D repacked MUL_MAT
// ----------------------------------------------------------------------------
static int test_repack_mul_mat_2d(
        ggml_backend_t gpu, ggml_backend_dev_t dev, ggml_backend_buffer_type_t repack_buft,
        ggml_backend_t cpu, ggml_type wtype, int64_t K, int64_t M, int64_t N, std::string & err) {
    ggml_backend_buffer_type_t gpu_buft = ggml_backend_dev_buffer_type(dev);

    // Probe support on repack buft before uploading weights
    auto ctx_g = make_noalloc_ctx(16);
    ggml_cgraph * gf_g = ggml_new_graph(ctx_g.get());
    ggml_tensor * wg = ggml_new_tensor_2d(ctx_g.get(), wtype, K, M);
    ggml_tensor * xg = ggml_new_tensor_2d(ctx_g.get(), GGML_TYPE_F32, K, N);
    ggml_tensor * yg = ggml_mul_mat(ctx_g.get(), wg, xg);
    ggml_build_forward_expand(gf_g, yg);

    // Allocate weight on repack_buft, activations/output on default gpu_buft
    ggml_backend_buffer_ptr buf_w(ggml_backend_buft_alloc_buffer(repack_buft, ggml_backend_buft_get_alloc_size(repack_buft, wg)));
    if (!buf_w) { err = "repack alloc failed"; return -1; }
    ggml_backend_tensor_alloc(buf_w.get(), wg, ggml_backend_buffer_get_base(buf_w.get()));

    if (!ggml_backend_dev_supports_op(dev, yg)) {
        err = "type not repacked in current env";
        return 0;
    }

    ggml_backend_buffer_ptr buf_x(ggml_backend_buft_alloc_buffer(gpu_buft, ggml_nbytes(xg)));
    ggml_backend_buffer_ptr buf_y(ggml_backend_buft_alloc_buffer(gpu_buft, ggml_nbytes(yg)));
    if (!buf_x || !buf_y) { err = "gpu activation alloc failed"; return -1; }
    ggml_backend_tensor_alloc(buf_x.get(), xg, ggml_backend_buffer_get_base(buf_x.get()));
    ggml_backend_tensor_alloc(buf_y.get(), yg, ggml_backend_buffer_get_base(buf_y.get()));

    auto wq = make_quant_weights(wtype, K, M, 100 + (uint32_t) wtype + (uint32_t) K);
    std::mt19937 rng(200 + (uint32_t) N);
    std::normal_distribution<float> nd(0.0f, 0.5f);
    std::vector<float> xf((size_t) K * N);
    for (float & v : xf) v = nd(rng);

    ggml_backend_tensor_set(wg, wq.data(), 0, wq.size());
    ggml_backend_tensor_set(xg, xf.data(), 0, xf.size() * sizeof(float));
    if (ggml_backend_graph_compute(gpu, gf_g) != GGML_STATUS_SUCCESS) {
        err = "GPU compute failed";
        return -1;
    }
    ggml_backend_synchronize(gpu);
    std::vector<float> got((size_t) M * N);
    ggml_backend_tensor_get(yg, got.data(), 0, got.size() * sizeof(float));

    // CPU reference
    auto ctx_c = make_noalloc_ctx(16);
    ggml_cgraph * gf_c = ggml_new_graph(ctx_c.get());
    ggml_tensor * wc = ggml_new_tensor_2d(ctx_c.get(), wtype, K, M);
    ggml_tensor * xc = ggml_new_tensor_2d(ctx_c.get(), GGML_TYPE_F32, K, N);
    ggml_tensor * yc = ggml_mul_mat(ctx_c.get(), wc, xc);
    ggml_build_forward_expand(gf_c, yc);
    ggml_backend_buffer_ptr buf_c(ggml_backend_alloc_ctx_tensors(ctx_c.get(), cpu));
    ggml_backend_tensor_set(wc, wq.data(), 0, wq.size());
    ggml_backend_tensor_set(xc, xf.data(), 0, xf.size() * sizeof(float));
    ggml_backend_graph_compute(cpu, gf_c);
    std::vector<float> ref((size_t) M * N);
    ggml_backend_tensor_get(yc, ref.data(), 0, ref.size() * sizeof(float));

    const double nmse = calc_nmse(ref, got);
    const double tol  = (wtype == GGML_TYPE_IQ4_XS || wtype == GGML_TYPE_IQ3_S) ? 2e-3 : 5e-4;
    if (nmse > tol) {
        err = "NMSE=" + std::to_string(nmse) + " > " + std::to_string(tol);
        return -1;
    }
    return 1;
}

// ----------------------------------------------------------------------------
// 2. 3D repacked MUL_MAT_ID with normal, partial -1, and all -1 slots (P0-1)
// ----------------------------------------------------------------------------
static int test_repack_mul_mat_id(
        ggml_backend_t gpu, ggml_backend_dev_t dev, ggml_backend_buffer_type_t repack_buft,
        ggml_backend_t cpu, ggml_type wtype, int64_t K, int64_t M, int64_t n_exp, int64_t n_used, int64_t n_tok,
        int skip_mode, /* 0=none, 1=partial -1, 2=all -1 */
        std::string & err) {
    ggml_backend_buffer_type_t gpu_buft = ggml_backend_dev_buffer_type(dev);

    auto ctx_g = make_noalloc_ctx(16);
    ggml_cgraph * gf_g = ggml_new_graph(ctx_g.get());
    ggml_tensor * wg   = ggml_new_tensor_3d(ctx_g.get(), wtype, K, M, n_exp);
    ggml_tensor * xg   = ggml_new_tensor_3d(ctx_g.get(), GGML_TYPE_F32, K, 1, n_tok);
    ggml_tensor * idsg = ggml_new_tensor_2d(ctx_g.get(), GGML_TYPE_I32, n_used, n_tok);
    ggml_tensor * yg   = ggml_mul_mat_id(ctx_g.get(), wg, xg, idsg);
    ggml_build_forward_expand(gf_g, yg);

    ggml_backend_buffer_ptr buf_w(ggml_backend_buft_alloc_buffer(repack_buft, ggml_backend_buft_get_alloc_size(repack_buft, wg)));
    if (!buf_w) { err = "repack alloc failed"; return -1; }
    ggml_backend_tensor_alloc(buf_w.get(), wg, ggml_backend_buffer_get_base(buf_w.get()));

    if (!ggml_backend_dev_supports_op(dev, yg)) {
        err = "3D type not repacked in current env";
        return 0;
    }

    ggml_backend_buffer_ptr buf_x(ggml_backend_buft_alloc_buffer(gpu_buft, ggml_nbytes(xg)));
    ggml_backend_buffer_ptr buf_i(ggml_backend_buft_alloc_buffer(gpu_buft, ggml_nbytes(idsg)));
    ggml_backend_buffer_ptr buf_y(ggml_backend_buft_alloc_buffer(gpu_buft, ggml_nbytes(yg)));
    if (!buf_x || !buf_i || !buf_y) { err = "gpu buffer alloc failed"; return -1; }
    ggml_backend_tensor_alloc(buf_x.get(), xg,   ggml_backend_buffer_get_base(buf_x.get()));
    ggml_backend_tensor_alloc(buf_i.get(), idsg, ggml_backend_buffer_get_base(buf_i.get()));
    ggml_backend_tensor_alloc(buf_y.get(), yg,   ggml_backend_buffer_get_base(buf_y.get()));

    auto wq = make_quant_weights(wtype, K, M * n_exp, 300 + (uint32_t) wtype + (uint32_t) n_tok);
    std::mt19937 rng(400 + (uint32_t) n_tok + (uint32_t) skip_mode * 31);
    std::normal_distribution<float> nd(0.0f, 0.5f);
    std::vector<float> xf((size_t) K * n_tok);
    for (float & v : xf) v = nd(rng);

    std::vector<int32_t> ids((size_t) n_used * n_tok);
    for (int64_t t = 0; t < n_tok; ++t) {
        std::vector<int32_t> perm((size_t) n_exp);
        for (int64_t e = 0; e < n_exp; ++e) perm[(size_t) e] = (int32_t) e;
        std::shuffle(perm.begin(), perm.end(), rng);
        for (int64_t u = 0; u < n_used; ++u) {
            if (skip_mode == 2 || (skip_mode == 1 && ((t + u) % 3 == 0))) {
                ids[(size_t) (t * n_used + u)] = -1;
            } else {
                ids[(size_t) (t * n_used + u)] = perm[(size_t) u];
            }
        }
    }

    // Pre-fill dst with sentinel NaN/garbage to verify skipped (-1) rows are explicitly zeroed!
    std::vector<float> poison((size_t) M * n_used * n_tok, 12345.678f);
    ggml_backend_tensor_set(yg,   poison.data(), 0, poison.size() * sizeof(float));
    ggml_backend_tensor_set(wg,   wq.data(),     0, wq.size());
    ggml_backend_tensor_set(xg,   xf.data(),     0, xf.size() * sizeof(float));
    ggml_backend_tensor_set(idsg, ids.data(),    0, ids.size() * sizeof(int32_t));

    if (ggml_backend_graph_compute(gpu, gf_g) != GGML_STATUS_SUCCESS) {
        err = "GPU compute failed";
        return -1;
    }
    ggml_backend_synchronize(gpu);
    std::vector<float> got((size_t) M * n_used * n_tok);
    ggml_backend_tensor_get(yg, got.data(), 0, got.size() * sizeof(float));

    // CPU reference (handles -1 identically by zeroing skipped rows)
    auto ctx_c = make_noalloc_ctx(16);
    ggml_cgraph * gf_c = ggml_new_graph(ctx_c.get());
    ggml_tensor * wc   = ggml_new_tensor_3d(ctx_c.get(), wtype, K, M, n_exp);
    ggml_tensor * xc   = ggml_new_tensor_3d(ctx_c.get(), GGML_TYPE_F32, K, 1, n_tok);
    ggml_tensor * idsc = ggml_new_tensor_2d(ctx_c.get(), GGML_TYPE_I32, n_used, n_tok);
    ggml_tensor * yc   = ggml_mul_mat_id(ctx_c.get(), wc, xc, idsc);
    ggml_build_forward_expand(gf_c, yc);
    ggml_backend_buffer_ptr buf_c(ggml_backend_alloc_ctx_tensors(ctx_c.get(), cpu));
    ggml_backend_tensor_set(wc,   wq.data(),  0, wq.size());
    ggml_backend_tensor_set(xc,   xf.data(),  0, xf.size() * sizeof(float));
    ggml_backend_tensor_set(idsc, ids.data(), 0, ids.size() * sizeof(int32_t));
    ggml_backend_graph_compute(cpu, gf_c);
    std::vector<float> ref((size_t) M * n_used * n_tok);
    ggml_backend_tensor_get(yc, ref.data(), 0, ref.size() * sizeof(float));

    // Exact 0.0f check on every skipped (-1) slot
    for (int64_t t = 0; t < n_tok; ++t) {
        for (int64_t u = 0; u < n_used; ++u) {
            if (ids[(size_t) (t * n_used + u)] < 0) {
                for (int64_t m = 0; m < M; ++m) {
                    const float v = got[(size_t) ((t * n_used + u) * M + m)];
                    if (v != 0.0f) {
                        err = "skipped slot (t=" + std::to_string(t) + ",u=" + std::to_string(u) + ") not zero: " + std::to_string(v);
                        return -1;
                    }
                }
            }
        }
    }

    const double nmse = calc_nmse(ref, got);
    if (nmse > 5e-4) {
        err = "NMSE=" + std::to_string(nmse);
        return -1;
    }
    return 1;
}

// ----------------------------------------------------------------------------
// 3. route_hit sis1 stride-aliasing regression (P1-4)
// ----------------------------------------------------------------------------
static int test_repack_route_sis1_aliasing(
        ggml_backend_t gpu, ggml_backend_dev_t dev, ggml_backend_buffer_type_t repack_buft,
        ggml_backend_t cpu, std::string & err) {
    ggml_backend_buffer_type_t gpu_buft = ggml_backend_dev_buffer_type(dev);
    const int64_t K = 512, M = 128, n_exp = 8, n_used = 2, n_tok = 20;

    // Two MUL_MAT_ID nodes share the SAME ids: first has src1 [K, 1, n_tok] (ne11=1, sis1=1),
    // second has src1 [K, n_used, n_tok] (ne11=n_used, sis1=n_used), matching MoE up -> down.
    auto ctx_g = make_noalloc_ctx(32);
    ggml_cgraph * gf_g = ggml_new_graph(ctx_g.get());
    ggml_tensor * wg   = ggml_new_tensor_3d(ctx_g.get(), GGML_TYPE_Q4_K, K, M, n_exp);
    ggml_tensor * x1   = ggml_new_tensor_3d(ctx_g.get(), GGML_TYPE_F32, K, 1, n_tok);
    ggml_tensor * x2   = ggml_new_tensor_3d(ctx_g.get(), GGML_TYPE_F32, K, n_used, n_tok);
    ggml_tensor * idsg = ggml_new_tensor_2d(ctx_g.get(), GGML_TYPE_I32, n_used, n_tok);
    ggml_tensor * y1   = ggml_mul_mat_id(ctx_g.get(), wg, x1, idsg);
    ggml_tensor * y2   = ggml_mul_mat_id(ctx_g.get(), wg, x2, idsg);
    ggml_tensor * out  = ggml_add(ctx_g.get(), y1, y2);
    ggml_build_forward_expand(gf_g, out);

    ggml_backend_buffer_ptr buf_w(ggml_backend_buft_alloc_buffer(repack_buft, ggml_backend_buft_get_alloc_size(repack_buft, wg)));
    if (!buf_w) { err = "repack alloc failed"; return -1; }
    ggml_backend_tensor_alloc(buf_w.get(), wg, ggml_backend_buffer_get_base(buf_w.get()));
    if (!ggml_backend_dev_supports_op(dev, y1)) {
        err = "Q4_K 3D not repacked";
        return 0;
    }

    ggml_backend_buffer_ptr buf_x1(ggml_backend_buft_alloc_buffer(gpu_buft, ggml_nbytes(x1)));
    ggml_backend_buffer_ptr buf_x2(ggml_backend_buft_alloc_buffer(gpu_buft, ggml_nbytes(x2)));
    ggml_backend_buffer_ptr buf_i (ggml_backend_buft_alloc_buffer(gpu_buft, ggml_nbytes(idsg)));
    ggml_backend_buffer_ptr buf_y1(ggml_backend_buft_alloc_buffer(gpu_buft, ggml_nbytes(y1)));
    ggml_backend_buffer_ptr buf_y2(ggml_backend_buft_alloc_buffer(gpu_buft, ggml_nbytes(y2)));
    ggml_backend_buffer_ptr buf_o (ggml_backend_buft_alloc_buffer(gpu_buft, ggml_nbytes(out)));
    if (!buf_x1 || !buf_x2 || !buf_i || !buf_y1 || !buf_y2 || !buf_o) { err = "gpu buffer alloc failed"; return -1; }
    ggml_backend_tensor_alloc(buf_x1.get(), x1,   ggml_backend_buffer_get_base(buf_x1.get()));
    ggml_backend_tensor_alloc(buf_x2.get(), x2,   ggml_backend_buffer_get_base(buf_x2.get()));
    ggml_backend_tensor_alloc(buf_i.get(),  idsg, ggml_backend_buffer_get_base(buf_i.get()));
    ggml_backend_tensor_alloc(buf_y1.get(), y1,   ggml_backend_buffer_get_base(buf_y1.get()));
    ggml_backend_tensor_alloc(buf_y2.get(), y2,   ggml_backend_buffer_get_base(buf_y2.get()));
    ggml_backend_tensor_alloc(buf_o.get(),  out,  ggml_backend_buffer_get_base(buf_o.get()));

    auto wq = make_quant_weights(GGML_TYPE_Q4_K, K, M * n_exp, 501);
    std::mt19937 rng(502);
    std::normal_distribution<float> nd(0.0f, 0.5f);
    std::vector<float> f1((size_t) K * n_tok), f2((size_t) K * n_used * n_tok);
    for (float & v : f1) v = nd(rng);
    for (float & v : f2) v = nd(rng);
    std::vector<int32_t> ids((size_t) n_used * n_tok);
    for (int64_t t = 0; t < n_tok; ++t) {
        ids[(size_t) (t * n_used + 0)] = (int32_t) (t % n_exp);
        ids[(size_t) (t * n_used + 1)] = (int32_t) ((t + 3) % n_exp);
    }

    ggml_backend_tensor_set(wg,   wq.data(),  0, wq.size());
    ggml_backend_tensor_set(x1,   f1.data(),  0, f1.size() * sizeof(float));
    ggml_backend_tensor_set(x2,   f2.data(),  0, f2.size() * sizeof(float));
    ggml_backend_tensor_set(idsg, ids.data(), 0, ids.size() * sizeof(int32_t));
    if (ggml_backend_graph_compute(gpu, gf_g) != GGML_STATUS_SUCCESS) {
        err = "GPU compute failed";
        return -1;
    }
    ggml_backend_synchronize(gpu);
    std::vector<float> got((size_t) M * n_used * n_tok);
    ggml_backend_tensor_get(out, got.data(), 0, got.size() * sizeof(float));

    // CPU reference
    auto ctx_c = make_noalloc_ctx(32);
    ggml_cgraph * gf_c = ggml_new_graph(ctx_c.get());
    ggml_tensor * wc   = ggml_new_tensor_3d(ctx_c.get(), GGML_TYPE_Q4_K, K, M, n_exp);
    ggml_tensor * xc1  = ggml_new_tensor_3d(ctx_c.get(), GGML_TYPE_F32, K, 1, n_tok);
    ggml_tensor * xc2  = ggml_new_tensor_3d(ctx_c.get(), GGML_TYPE_F32, K, n_used, n_tok);
    ggml_tensor * idsc = ggml_new_tensor_2d(ctx_c.get(), GGML_TYPE_I32, n_used, n_tok);
    ggml_tensor * yc   = ggml_add(ctx_c.get(), ggml_mul_mat_id(ctx_c.get(), wc, xc1, idsc),
                                               ggml_mul_mat_id(ctx_c.get(), wc, xc2, idsc));
    ggml_build_forward_expand(gf_c, yc);
    ggml_backend_buffer_ptr buf_c(ggml_backend_alloc_ctx_tensors(ctx_c.get(), cpu));
    ggml_backend_tensor_set(wc,   wq.data(),  0, wq.size());
    ggml_backend_tensor_set(xc1,  f1.data(),  0, f1.size() * sizeof(float));
    ggml_backend_tensor_set(xc2,  f2.data(),  0, f2.size() * sizeof(float));
    ggml_backend_tensor_set(idsc, ids.data(), 0, ids.size() * sizeof(int32_t));
    ggml_backend_graph_compute(cpu, gf_c);
    std::vector<float> ref((size_t) M * n_used * n_tok);
    ggml_backend_tensor_get(yc, ref.data(), 0, ref.size() * sizeof(float));

    const double nmse = calc_nmse(ref, got);
    if (nmse > 5e-4) {
        err = "sis1 aliasing NMSE=" + std::to_string(nmse);
        return -1;
    }
    return 1;
}

// ----------------------------------------------------------------------------
// 4. Fused repacked Q4_K MoE GLU (K=2560: glu16 / glu16_dedup) with -1 slots
// ----------------------------------------------------------------------------
static int test_repack_moe_glu_neg_ids(
        ggml_backend_t gpu, ggml_backend_dev_t dev, ggml_backend_buffer_type_t repack_buft,
        ggml_backend_t cpu, int64_t n_tok, std::string & err) {
    ggml_backend_buffer_type_t gpu_buft = ggml_backend_dev_buffer_type(dev);
    const int64_t K = 2560, M = 128, n_exp = 8, n_used = 4;

    auto ctx_g = make_noalloc_ctx(32);
    ggml_cgraph * gf_g = ggml_new_graph(ctx_g.get());
    ggml_tensor * wu   = ggml_new_tensor_3d(ctx_g.get(), GGML_TYPE_Q4_K, K, M, n_exp);
    ggml_tensor * wg   = ggml_new_tensor_3d(ctx_g.get(), GGML_TYPE_Q4_K, K, M, n_exp);
    ggml_tensor * x    = ggml_new_tensor_3d(ctx_g.get(), GGML_TYPE_F32, K, 1, n_tok);
    ggml_tensor * idsg = ggml_new_tensor_2d(ctx_g.get(), GGML_TYPE_I32, n_used, n_tok);
    ggml_tensor * up   = ggml_mul_mat_id(ctx_g.get(), wu, x, idsg);
    ggml_tensor * gate = ggml_mul_mat_id(ctx_g.get(), wg, x, idsg);
    ggml_tensor * glu  = ggml_swiglu_split(ctx_g.get(), gate, up);
    ggml_build_forward_expand(gf_g, glu);

    ggml_backend_buffer_ptr buf_wu(ggml_backend_buft_alloc_buffer(repack_buft, ggml_backend_buft_get_alloc_size(repack_buft, wu)));
    ggml_backend_buffer_ptr buf_wg(ggml_backend_buft_alloc_buffer(repack_buft, ggml_backend_buft_get_alloc_size(repack_buft, wg)));
    if (!buf_wu || !buf_wg) { err = "repack alloc failed"; return -1; }
    ggml_backend_tensor_alloc(buf_wu.get(), wu, ggml_backend_buffer_get_base(buf_wu.get()));
    ggml_backend_tensor_alloc(buf_wg.get(), wg, ggml_backend_buffer_get_base(buf_wg.get()));
    if (!ggml_backend_dev_supports_op(dev, up)) {
        err = "Q4_K 3D not repacked";
        return 0;
    }

    ggml_backend_buffer_ptr buf_x(ggml_backend_buft_alloc_buffer(gpu_buft, ggml_nbytes(x)));
    ggml_backend_buffer_ptr buf_i(ggml_backend_buft_alloc_buffer(gpu_buft, ggml_nbytes(idsg)));
    ggml_backend_buffer_ptr buf_u(ggml_backend_buft_alloc_buffer(gpu_buft, ggml_nbytes(up)));
    ggml_backend_buffer_ptr buf_g(ggml_backend_buft_alloc_buffer(gpu_buft, ggml_nbytes(gate)));
    ggml_backend_buffer_ptr buf_o(ggml_backend_buft_alloc_buffer(gpu_buft, ggml_nbytes(glu)));
    if (!buf_x || !buf_i || !buf_u || !buf_g || !buf_o) { err = "gpu buffer alloc failed"; return -1; }
    ggml_backend_tensor_alloc(buf_x.get(), x,    ggml_backend_buffer_get_base(buf_x.get()));
    ggml_backend_tensor_alloc(buf_i.get(), idsg, ggml_backend_buffer_get_base(buf_i.get()));
    ggml_backend_tensor_alloc(buf_u.get(), up,   ggml_backend_buffer_get_base(buf_u.get()));
    ggml_backend_tensor_alloc(buf_g.get(), gate, ggml_backend_buffer_get_base(buf_g.get()));
    ggml_backend_tensor_alloc(buf_o.get(), glu,  ggml_backend_buffer_get_base(buf_o.get()));

    auto wuq = make_quant_weights(GGML_TYPE_Q4_K, K, M * n_exp, 601);
    auto wgq = make_quant_weights(GGML_TYPE_Q4_K, K, M * n_exp, 602);
    std::mt19937 rng(603 + (uint32_t) n_tok);
    std::normal_distribution<float> nd(0.0f, 0.3f);
    std::vector<float> xf((size_t) K * n_tok);
    for (float & v : xf) v = nd(rng);
    std::vector<int32_t> ids((size_t) n_used * n_tok);
    for (int64_t t = 0; t < n_tok; ++t) {
        // Ensure repeated experts across tokens (exercises dedup) AND -1 skipped slots
        ids[(size_t) (t * n_used + 0)] = (t == 0) ? -1 : 1;
        ids[(size_t) (t * n_used + 1)] = 2;
        ids[(size_t) (t * n_used + 2)] = (t % 2 == 1) ? -1 : 3;
        ids[(size_t) (t * n_used + 3)] = 5;
    }

    std::vector<float> poison((size_t) M * n_used * n_tok, 9999.0f);
    ggml_backend_tensor_set(glu,  poison.data(), 0, poison.size() * sizeof(float));
    ggml_backend_tensor_set(wu,   wuq.data(),    0, wuq.size());
    ggml_backend_tensor_set(wg,   wgq.data(),    0, wgq.size());
    ggml_backend_tensor_set(x,    xf.data(),     0, xf.size() * sizeof(float));
    ggml_backend_tensor_set(idsg, ids.data(),    0, ids.size() * sizeof(int32_t));
    if (ggml_backend_graph_compute(gpu, gf_g) != GGML_STATUS_SUCCESS) {
        err = "GPU compute failed";
        return -1;
    }
    ggml_backend_synchronize(gpu);
    std::vector<float> got((size_t) M * n_used * n_tok);
    ggml_backend_tensor_get(glu, got.data(), 0, got.size() * sizeof(float));

    // CPU reference
    auto ctx_c = make_noalloc_ctx(32);
    ggml_cgraph * gf_c = ggml_new_graph(ctx_c.get());
    ggml_tensor * wuc  = ggml_new_tensor_3d(ctx_c.get(), GGML_TYPE_Q4_K, K, M, n_exp);
    ggml_tensor * wgc  = ggml_new_tensor_3d(ctx_c.get(), GGML_TYPE_Q4_K, K, M, n_exp);
    ggml_tensor * xc   = ggml_new_tensor_3d(ctx_c.get(), GGML_TYPE_F32, K, 1, n_tok);
    ggml_tensor * idsc = ggml_new_tensor_2d(ctx_c.get(), GGML_TYPE_I32, n_used, n_tok);
    ggml_tensor * gluc = ggml_swiglu_split(ctx_c.get(), ggml_mul_mat_id(ctx_c.get(), wgc, xc, idsc),
                                                        ggml_mul_mat_id(ctx_c.get(), wuc, xc, idsc));
    ggml_build_forward_expand(gf_c, gluc);
    ggml_backend_buffer_ptr buf_c(ggml_backend_alloc_ctx_tensors(ctx_c.get(), cpu));
    ggml_backend_tensor_set(wuc,  wuq.data(), 0, wuq.size());
    ggml_backend_tensor_set(wgc,  wgq.data(), 0, wgq.size());
    ggml_backend_tensor_set(xc,   xf.data(),  0, xf.size() * sizeof(float));
    ggml_backend_tensor_set(idsc, ids.data(), 0, ids.size() * sizeof(int32_t));
    ggml_backend_graph_compute(cpu, gf_c);
    std::vector<float> ref((size_t) M * n_used * n_tok);
    ggml_backend_tensor_get(gluc, ref.data(), 0, ref.size() * sizeof(float));

    for (size_t s = 0; s < ids.size(); ++s) {
        if (ids[s] < 0) {
            for (int64_t m = 0; m < M; ++m) {
                if (got[s * (size_t) M + (size_t) m] != 0.0f) {
                    err = "skipped GLU slot not zero";
                    return -1;
                }
            }
        }
    }
    const double nmse = calc_nmse(ref, got);
    if (nmse > 1e-3) {
        err = "NMSE=" + std::to_string(nmse);
        return -1;
    }
    return 1;
}

// ----------------------------------------------------------------------------
// 5. Inline q8_1 emitter parity at K=1024 (RMS_NORM->MUL->MM & SCALE->SILU->MM, P1-7)
//    Note: norm.cu requires ne00 >= 1024 to engage ggml_cuda_op_rms_norm_fused_q8.
// ----------------------------------------------------------------------------
static int test_repack_inline_q8_emit(
        ggml_backend_t gpu, ggml_backend_dev_t dev, ggml_backend_buffer_type_t repack_buft,
        ggml_backend_t cpu, bool use_scale_silu, std::string & err) {
    ggml_backend_buffer_type_t gpu_buft = ggml_backend_dev_buffer_type(dev);
    const int64_t K = 1024, M = 128;

    auto ctx_g = make_noalloc_ctx(16);
    ggml_cgraph * gf_g = ggml_new_graph(ctx_g.get());
    ggml_tensor * wg  = ggml_new_tensor_2d(ctx_g.get(), GGML_TYPE_Q4_K, K, M);
    ggml_tensor * xg  = ggml_new_tensor_2d(ctx_g.get(), GGML_TYPE_F32, K, 1);
    ggml_tensor * nwg = ggml_new_tensor_1d(ctx_g.get(), GGML_TYPE_F32, K);
    ggml_tensor * mid = use_scale_silu
        ? ggml_silu(ctx_g.get(), ggml_scale(ctx_g.get(), xg, 1.35f))
        : ggml_mul(ctx_g.get(), ggml_rms_norm(ctx_g.get(), xg, 1e-6f), nwg);
    ggml_tensor * yg  = ggml_mul_mat(ctx_g.get(), wg, mid);
    ggml_build_forward_expand(gf_g, yg);

    ggml_backend_buffer_ptr buf_w(ggml_backend_buft_alloc_buffer(repack_buft, ggml_backend_buft_get_alloc_size(repack_buft, wg)));
    if (!buf_w) { err = "repack alloc failed"; return -1; }
    ggml_backend_tensor_alloc(buf_w.get(), wg, ggml_backend_buffer_get_base(buf_w.get()));
    if (!ggml_backend_dev_supports_op(dev, yg)) {
        err = "Q4_K 2D not repacked";
        return 0;
    }

    ggml_gallocr_t alloc = ggml_gallocr_new(gpu_buft);
    if (!ggml_gallocr_alloc_graph(alloc, gf_g)) {
        ggml_gallocr_free(alloc);
        err = "gallocr failed";
        return -1;
    }

    auto wq = make_quant_weights(GGML_TYPE_Q4_K, K, M, 701 + (uint32_t) use_scale_silu);
    std::mt19937 rng(702 + (uint32_t) use_scale_silu);
    std::normal_distribution<float> nd(1.2f, 0.8f); // non-zero mean stresses Q4_K min-term ds.y!
    std::vector<float> xf(K), nwf(K);
    for (float & v : xf)  v = nd(rng);
    for (float & v : nwf) v = 0.5f + 0.5f * std::fabs(nd(rng));

    ggml_backend_tensor_set(wg,  wq.data(),  0, wq.size());
    ggml_backend_tensor_set(xg,  xf.data(),  0, xf.size() * sizeof(float));
    if (!use_scale_silu) {
        ggml_backend_tensor_set(nwg, nwf.data(), 0, nwf.size() * sizeof(float));
    }
    if (ggml_backend_graph_compute(gpu, gf_g) != GGML_STATUS_SUCCESS) {
        ggml_gallocr_free(alloc);
        err = "GPU compute failed";
        return -1;
    }
    ggml_backend_synchronize(gpu);
    std::vector<float> got(M);
    ggml_backend_tensor_get(yg, got.data(), 0, got.size() * sizeof(float));
    ggml_gallocr_free(alloc);

    // CPU reference
    auto ctx_c = make_noalloc_ctx(16);
    ggml_cgraph * gf_c = ggml_new_graph(ctx_c.get());
    ggml_tensor * wc  = ggml_new_tensor_2d(ctx_c.get(), GGML_TYPE_Q4_K, K, M);
    ggml_tensor * xc  = ggml_new_tensor_2d(ctx_c.get(), GGML_TYPE_F32, K, 1);
    ggml_tensor * nwc = ggml_new_tensor_1d(ctx_c.get(), GGML_TYPE_F32, K);
    ggml_tensor * midc = use_scale_silu
        ? ggml_silu(ctx_c.get(), ggml_scale(ctx_c.get(), xc, 1.35f))
        : ggml_mul(ctx_c.get(), ggml_rms_norm(ctx_c.get(), xc, 1e-6f), nwc);
    ggml_tensor * yc  = ggml_mul_mat(ctx_c.get(), wc, midc);
    ggml_build_forward_expand(gf_c, yc);
    ggml_backend_buffer_ptr buf_c(ggml_backend_alloc_ctx_tensors(ctx_c.get(), cpu));
    ggml_backend_tensor_set(wc,  wq.data(),  0, wq.size());
    ggml_backend_tensor_set(xc,  xf.data(),  0, xf.size() * sizeof(float));
    if (!use_scale_silu) {
        ggml_backend_tensor_set(nwc, nwf.data(), 0, nwf.size() * sizeof(float));
    }
    ggml_backend_graph_compute(cpu, gf_c);
    std::vector<float> ref(M);
    ggml_backend_tensor_get(yc, ref.data(), 0, ref.size() * sizeof(float));

    const double nmse = calc_nmse(ref, got);
    if (nmse > 5e-4) {
        err = "inline q8_1 emit NMSE=" + std::to_string(nmse);
        return -1;
    }
    return 1;
}

// ----------------------------------------------------------------------------
// 6. Fused repacked Q5_1 down_reduce (T=1, MUL_MAT_ID -> MUL(weights) -> VIEW+ADD)
//    Tests both partial(-1) and all(-1) with poisoned output buffer.
// ----------------------------------------------------------------------------
static int test_repack_down_reduce_neg_ids(
        ggml_backend_t gpu, ggml_backend_dev_t dev, ggml_backend_buffer_type_t repack_buft,
        ggml_backend_t cpu, ggml_type wtype, bool all_neg, std::string & err) {
    ggml_backend_buffer_type_t gpu_buft = ggml_backend_dev_buffer_type(dev);
    const int64_t K = 512, M = 256, n_exp = 8, n_used = 4, n_tok = 1;

    auto build = [&](ggml_context * ctx, ggml_cgraph * gf,
                     ggml_tensor *& w, ggml_tensor *& x, ggml_tensor *& ids, ggml_tensor *& probs,
                     ggml_tensor *& mmid_out) -> ggml_tensor * {
        w     = ggml_new_tensor_3d(ctx, wtype, K, M, n_exp);
        x     = ggml_new_tensor_3d(ctx, GGML_TYPE_F32, K, n_used, n_tok);
        ids   = ggml_new_tensor_2d(ctx, GGML_TYPE_I32, n_used, n_tok);
        probs = ggml_new_tensor_3d(ctx, GGML_TYPE_F32, 1, n_used, n_tok);
        mmid_out = ggml_mul_mat_id(ctx, w, x, ids);
        ggml_tensor * weighted = ggml_mul(ctx, mmid_out, probs);
        ggml_tensor * acc = ggml_view_2d(ctx, weighted, M, n_tok, weighted->nb[2], 0);
        for (int64_t u = 1; u < n_used; ++u) {
            ggml_tensor * sl = ggml_view_2d(ctx, weighted, M, n_tok, weighted->nb[2], (size_t) u * weighted->nb[1]);
            acc = ggml_add(ctx, acc, sl);
        }
        ggml_build_forward_expand(gf, acc);
        return acc;
    };

    auto ctx_g = make_noalloc_ctx(64);
    ggml_cgraph * gf_g = ggml_new_graph(ctx_g.get());
    ggml_tensor * wg = nullptr, * xg = nullptr, * idsg = nullptr, * pg = nullptr, * mmg = nullptr;
    ggml_tensor * outg = build(ctx_g.get(), gf_g, wg, xg, idsg, pg, mmg);

    ggml_backend_buffer_ptr buf_w(ggml_backend_buft_alloc_buffer(repack_buft, ggml_backend_buft_get_alloc_size(repack_buft, wg)));
    if (!buf_w) { err = "repack alloc failed"; return -1; }
    ggml_backend_tensor_alloc(buf_w.get(), wg, ggml_backend_buffer_get_base(buf_w.get()));
    if (!ggml_backend_dev_supports_op(dev, mmg)) {
        err = "3D type not repacked in current env";
        return 0;
    }

    ggml_gallocr_t alloc = ggml_gallocr_new(gpu_buft);
    if (!ggml_gallocr_alloc_graph(alloc, gf_g)) {
        ggml_gallocr_free(alloc);
        err = "gallocr failed";
        return -1;
    }

    auto wq = make_quant_weights(wtype, K, M * n_exp, 801 + (uint32_t) wtype);
    std::mt19937 rng(802 + (uint32_t) all_neg);
    std::normal_distribution<float> nd(0.0f, 0.4f);
    std::vector<float> xf((size_t) K * n_used * n_tok);
    for (float & v : xf) v = nd(rng);
    std::vector<float> pf((size_t) n_used * n_tok);
    for (float & v : pf) v = 0.25f + 0.1f * std::fabs(nd(rng));
    std::vector<int32_t> ids = all_neg ? std::vector<int32_t>{ -1, -1, -1, -1 }
                                       : std::vector<int32_t>{ -1,  3, -1,  5 };

    std::vector<float> poison((size_t) M * n_tok, 9999.0f);
    ggml_backend_tensor_set(outg, poison.data(), 0, poison.size() * sizeof(float));
    ggml_backend_tensor_set(wg,   wq.data(),     0, wq.size());
    ggml_backend_tensor_set(xg,   xf.data(),     0, xf.size() * sizeof(float));
    ggml_backend_tensor_set(idsg, ids.data(),    0, ids.size() * sizeof(int32_t));
    ggml_backend_tensor_set(pg,   pf.data(),     0, pf.size() * sizeof(float));

    if (ggml_backend_graph_compute(gpu, gf_g) != GGML_STATUS_SUCCESS) {
        ggml_gallocr_free(alloc);
        err = "GPU compute failed";
        return -1;
    }
    ggml_backend_synchronize(gpu);
    std::vector<float> got((size_t) M * n_tok);
    ggml_backend_tensor_get(outg, got.data(), 0, got.size() * sizeof(float));
    ggml_gallocr_free(alloc);

    if (all_neg) {
        for (float v : got) {
            if (v != 0.0f) {
                err = "all(-1) down_reduce output not zero: " + std::to_string(v);
                return -1;
            }
        }
        return 1;
    }

    // CPU reference
    auto ctx_c = make_noalloc_ctx(64);
    ggml_cgraph * gf_c = ggml_new_graph(ctx_c.get());
    ggml_tensor * wc = nullptr, * xc = nullptr, * idsc = nullptr, * pc = nullptr, * mmc = nullptr;
    ggml_tensor * outc = build(ctx_c.get(), gf_c, wc, xc, idsc, pc, mmc);
    ggml_backend_buffer_ptr buf_c(ggml_backend_alloc_ctx_tensors(ctx_c.get(), cpu));
    ggml_backend_tensor_set(wc,   wq.data(),  0, wq.size());
    ggml_backend_tensor_set(xc,   xf.data(),  0, xf.size() * sizeof(float));
    ggml_backend_tensor_set(idsc, ids.data(), 0, ids.size() * sizeof(int32_t));
    ggml_backend_tensor_set(pc,   pf.data(),  0, pf.size() * sizeof(float));
    ggml_backend_graph_compute(cpu, gf_c);
    std::vector<float> ref((size_t) M * n_tok);
    ggml_backend_tensor_get(outc, ref.data(), 0, ref.size() * sizeof(float));

    const double nmse = calc_nmse(ref, got);
    if (nmse > 1e-3) {
        err = "down_reduce NMSE=" + std::to_string(nmse);
        return -1;
    }
    return 1;
}

// ----------------------------------------------------------------------------
// 7. Mixed repacked-2D-shared + unrepacked-3D-routed MoE graph
// ----------------------------------------------------------------------------
static int test_repack_mixed_shared_routed(
        ggml_backend_t gpu, ggml_backend_dev_t dev, ggml_backend_buffer_type_t repack_buft,
        ggml_backend_t cpu, std::string & err) {
    ggml_backend_buffer_type_t gpu_buft = ggml_backend_dev_buffer_type(dev);
    const int64_t K = 512, M = 128, n_exp = 4, n_used = 2, n_tok = 3;

    auto ctx_g = make_noalloc_ctx(64);
    ggml_cgraph * gf_g = ggml_new_graph(ctx_g.get());
    ggml_tensor * w_shared = ggml_new_tensor_2d(ctx_g.get(), GGML_TYPE_Q4_K, K, M);
    ggml_tensor * w_routed = ggml_new_tensor_3d(ctx_g.get(), GGML_TYPE_Q4_K, K, M, n_exp);
    ggml_tensor * x        = ggml_new_tensor_2d(ctx_g.get(), GGML_TYPE_F32, K, n_tok);
    ggml_tensor * x3       = ggml_reshape_3d(ctx_g.get(), x, K, 1, n_tok);
    ggml_tensor * ids      = ggml_new_tensor_2d(ctx_g.get(), GGML_TYPE_I32, n_used, n_tok);
    ggml_tensor * y_sh     = ggml_mul_mat(ctx_g.get(), w_shared, x);
    ggml_tensor * y_rt     = ggml_mul_mat_id(ctx_g.get(), w_routed, x3, ids);
    ggml_tensor * y_rt0    = ggml_view_2d(ctx_g.get(), y_rt, M, n_tok, y_rt->nb[2], 0);
    ggml_tensor * out      = ggml_add(ctx_g.get(), y_sh, y_rt0);
    ggml_build_forward_expand(gf_g, out);

    // Only w_shared on repack_buft; w_routed stays on standard gpu_buft
    ggml_backend_buffer_ptr buf_ws(ggml_backend_buft_alloc_buffer(repack_buft, ggml_backend_buft_get_alloc_size(repack_buft, w_shared)));
    if (!buf_ws) { err = "repack alloc failed"; return -1; }
    ggml_backend_tensor_alloc(buf_ws.get(), w_shared, ggml_backend_buffer_get_base(buf_ws.get()));
    if (!ggml_backend_dev_supports_op(dev, y_sh)) {
        err = "Q4_K 2D not repacked";
        return 0;
    }

    ggml_gallocr_t alloc = ggml_gallocr_new(gpu_buft);
    if (!ggml_gallocr_alloc_graph(alloc, gf_g)) {
        ggml_gallocr_free(alloc);
        err = "gallocr failed";
        return -1;
    }

    auto ws_q = make_quant_weights(GGML_TYPE_Q4_K, K, M, 901);
    auto wr_q = make_quant_weights(GGML_TYPE_Q4_K, K, M * n_exp, 902);
    std::mt19937 rng(903);
    std::normal_distribution<float> nd(0.0f, 0.5f);
    std::vector<float> xf((size_t) K * n_tok);
    for (float & v : xf) v = nd(rng);
    std::vector<int32_t> idv = { 0, 2, -1, 1, 3, 0 };

    ggml_backend_tensor_set(w_shared, ws_q.data(), 0, ws_q.size());
    ggml_backend_tensor_set(w_routed, wr_q.data(), 0, wr_q.size());
    ggml_backend_tensor_set(x,        xf.data(),   0, xf.size() * sizeof(float));
    ggml_backend_tensor_set(ids,      idv.data(),  0, idv.size() * sizeof(int32_t));
    if (ggml_backend_graph_compute(gpu, gf_g) != GGML_STATUS_SUCCESS) {
        ggml_gallocr_free(alloc);
        err = "GPU compute failed";
        return -1;
    }
    ggml_backend_synchronize(gpu);
    std::vector<float> got((size_t) M * n_tok);
    ggml_backend_tensor_get(out, got.data(), 0, got.size() * sizeof(float));
    ggml_gallocr_free(alloc);

    // CPU reference
    auto ctx_c = make_noalloc_ctx(64);
    ggml_cgraph * gf_c = ggml_new_graph(ctx_c.get());
    ggml_tensor * wsc  = ggml_new_tensor_2d(ctx_c.get(), GGML_TYPE_Q4_K, K, M);
    ggml_tensor * wrc  = ggml_new_tensor_3d(ctx_c.get(), GGML_TYPE_Q4_K, K, M, n_exp);
    ggml_tensor * xc   = ggml_new_tensor_2d(ctx_c.get(), GGML_TYPE_F32, K, n_tok);
    ggml_tensor * x3c  = ggml_reshape_3d(ctx_c.get(), xc, K, 1, n_tok);
    ggml_tensor * idsc = ggml_new_tensor_2d(ctx_c.get(), GGML_TYPE_I32, n_used, n_tok);
    ggml_tensor * yshc = ggml_mul_mat(ctx_c.get(), wsc, xc);
    ggml_tensor * yrtc = ggml_mul_mat_id(ctx_c.get(), wrc, x3c, idsc);
    ggml_tensor * outc = ggml_add(ctx_c.get(), yshc, ggml_view_2d(ctx_c.get(), yrtc, M, n_tok, yrtc->nb[2], 0));
    ggml_build_forward_expand(gf_c, outc);
    ggml_backend_buffer_ptr buf_c(ggml_backend_alloc_ctx_tensors(ctx_c.get(), cpu));
    ggml_backend_tensor_set(wsc,  ws_q.data(), 0, ws_q.size());
    ggml_backend_tensor_set(wrc,  wr_q.data(), 0, wr_q.size());
    ggml_backend_tensor_set(xc,   xf.data(),   0, xf.size() * sizeof(float));
    ggml_backend_tensor_set(idsc, idv.data(),  0, idv.size() * sizeof(int32_t));
    ggml_backend_graph_compute(cpu, gf_c);
    std::vector<float> ref((size_t) M * n_tok);
    ggml_backend_tensor_get(outc, ref.data(), 0, ref.size() * sizeof(float));

    const double nmse = calc_nmse(ref, got);
    if (nmse > 5e-4) {
        err = "mixed shared+routed NMSE=" + std::to_string(nmse);
        return -1;
    }
    return 1;
}

int main() {
    ggml_backend_load_all();
    ggml_backend_t cpu = ggml_backend_init_by_type(GGML_BACKEND_DEVICE_TYPE_CPU, nullptr);
    if (!cpu) {
        fprintf(stderr, "FATAL: no CPU backend\n");
        return 1;
    }

    ggml_backend_dev_t gpu_dev = nullptr;
    ggml_backend_buffer_type_t repack_buft = nullptr;
    for (size_t i = 0; i < ggml_backend_dev_count(); ++i) {
        ggml_backend_dev_t d = ggml_backend_dev_get(i);
        if (ggml_backend_dev_type(d) == GGML_BACKEND_DEVICE_TYPE_GPU) {
            if (auto rb = find_repack_buft(d)) {
                gpu_dev = d;
                repack_buft = rb;
                break;
            }
        }
    }
    if (!gpu_dev || !repack_buft) {
        printf("test-repack-gcn: no GCN Repacked buffer type available; skipping\n");
        ggml_backend_free(cpu);
        return 0;
    }

    ggml_backend_t gpu = ggml_backend_dev_init(gpu_dev, nullptr);
    printf("test-repack-gcn: %s [%s]\n", ggml_backend_dev_description(gpu_dev), ggml_backend_buft_name(repack_buft));

    // 1. 2D MUL_MAT across all 10 repack types
    const ggml_type types_2d[] = {
        GGML_TYPE_Q4_K, GGML_TYPE_Q5_K, GGML_TYPE_Q6_K, GGML_TYPE_Q3_K,
        GGML_TYPE_Q4_0, GGML_TYPE_IQ4_NL, GGML_TYPE_IQ4_XS, GGML_TYPE_IQ3_S,
        GGML_TYPE_Q8_0, GGML_TYPE_Q5_1,
    };
    for (ggml_type t : types_2d) {
        for (int64_t N : { (int64_t) 1, (int64_t) 9, (int64_t) 33 }) {
            std::string err;
            const int64_t K = (N == 1) ? 512 : 768; // hits pow2 nsp=n_sub+1 AND non-pow2
            const int64_t M = (N == 1) ? 257 : 256; // hits odd M
            int st = test_repack_mul_mat_2d(gpu, gpu_dev, repack_buft, cpu, t, K, M, N, err);
            report(std::string("2D ") + ggml_type_name(t) + " K=" + std::to_string(K) + " M=" + std::to_string(M) + " N=" + std::to_string(N), st, err);
            if (st == 0) break; // opt-in type disabled in env
        }
    }

    // 2. 3D MUL_MAT_ID across all 6 3D-repackable types with normal, partial -1, and all -1 slots
    const ggml_type types_3d[] = {
        GGML_TYPE_Q4_K, GGML_TYPE_Q5_K, GGML_TYPE_Q6_K, GGML_TYPE_Q3_K,
        GGML_TYPE_Q8_0, GGML_TYPE_Q5_1,
    };
    for (ggml_type t : types_3d) {
        bool supported = true;
        for (int64_t n_tok : { (int64_t) 1, (int64_t) 4, (int64_t) 20 }) {
            for (int skip_mode : { 1, 2 }) {
                if (skip_mode == 2 && n_tok == 4) continue; // keep matrix compact
                std::string err;
                int st = test_repack_mul_mat_id(gpu, gpu_dev, repack_buft, cpu, t, 512, 128, 8, 4, n_tok, skip_mode, err);
                const char * sm = skip_mode == 1 ? "partial(-1)" : "all(-1)";
                report(std::string("3D ") + ggml_type_name(t) + " T=" + std::to_string(n_tok) + " " + sm, st, err);
                if (st == 0) { supported = false; break; }
            }
            if (!supported) break;
        }
    }

    // 3. route_hit ne11=1 -> ne11=n_used (src1_is_dst) reuse check
    {
        std::string err;
        report("3D Q4_K route_hit ne11=1 -> ne11=n_used (src1_is_dst)",
               test_repack_route_sis1_aliasing(gpu, gpu_dev, repack_buft, cpu, err), err);
    }

    // 4. Fused Q4_K MoE GLU K=2560 (glu16 T=1, glu16_dedup T=3) with -1 slots
    for (int64_t T : { (int64_t) 1, (int64_t) 3 }) {
        std::string err;
        report("3D Q4_K fused GLU K=2560 T=" + std::to_string(T) + " partial(-1)",
               test_repack_moe_glu_neg_ids(gpu, gpu_dev, repack_buft, cpu, T, err), err);
    }

    // 5. Inline q8_1 emitter parity at K=1024 (P1-7)
    {
        std::string err;
        report("2D Q4_K inline q8_1 emit K=1024 (RMS_NORM->MUL->MM)",
               test_repack_inline_q8_emit(gpu, gpu_dev, repack_buft, cpu, false, err), err);
    }
    {
        std::string err;
        report("2D Q4_K inline q8_1 emit K=1024 (SCALE->SILU->MM)",
               test_repack_inline_q8_emit(gpu, gpu_dev, repack_buft, cpu, true, err), err);
    }

    // 6. Fused Q5_1 down_reduce (T=1, requires GGML_CUDA_REPACK_Q5_1=1) with partial & all -1 slots
    for (bool all_neg : { false, true }) {
        std::string err;
        int st = test_repack_down_reduce_neg_ids(gpu, gpu_dev, repack_buft, cpu, GGML_TYPE_Q5_1, all_neg, err);
        report(std::string("3D q5_1 fused down_reduce T=1 ") + (all_neg ? "all(-1)" : "partial(-1)"), st, err);
        if (st == 0) break;
    }

    // 7. Mixed repacked-2D-shared + unrepacked-3D-routed MoE graph
    {
        std::string err;
        report("mixed repacked-2D-shared + unrepacked-3D-routed MoE",
               test_repack_mixed_shared_routed(gpu, gpu_dev, repack_buft, cpu, err), err);
    }

    ggml_backend_free(gpu);
    ggml_backend_free(cpu);
    printf("%d passed, %d skipped, %d failed\n", g_pass, g_skip, g_fail);
    return g_fail == 0 ? 0 : 1;
}
