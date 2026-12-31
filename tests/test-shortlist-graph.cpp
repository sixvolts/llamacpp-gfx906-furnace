// End-to-end graph integration test for MTP and DSpark bitwise shortlist wiring.
// Requires local GGUF model files (not registered in CTest; invoked via scripts/run-furnace-tests.sh):
//   test-shortlist-graph mtp    <model-with-mtp.gguf>
//   test-shortlist-graph dspark <target.gguf> <dspark-draft.gguf>
//
// Verifies:
//   1. idle_mismatch : active slot top_k=40 with idle slots at top_k=10/1 still activates shortlist
//   2. mixed_batch   : concurrent active slots with different top_k ({40,10,1} or {40,10}) slice per-row counts
//   3. catchup       : zero-output MTP decode with mixed slot top_k skips both result_output and shortlist
//   4. idle_nonpk    : idle slot with non-pure-top-k sampler (top_k + top_p) does not disable shortlist
//   5. parity        : finite sorted logits, unique candidate IDs, exact per-row counts, and SL=0 / self parity

#include "llama.h"
#include "ggml.h"
#include "ggml-backend.h"
#include "common.h"
#include "speculative.h"

#include <algorithm>
#include <array>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <string>
#include <unordered_set>
#include <vector>

static void set_env_var(const char * key, const char * val) {
#ifdef _WIN32
    _putenv_s(key, val);
#else
    setenv(key, val, 1);
#endif
}

struct eval_flags {
    bool enabled              = false;
    bool saw_mtp_shortlist    = false;
    bool saw_dspark_shortlist = false;
    bool saw_result_output    = false;

    void reset() {
        saw_mtp_shortlist    = false;
        saw_dspark_shortlist = false;
        saw_result_output    = false;
    }
};

static bool eval_cb(struct ggml_tensor * t, bool ask, void * ud) {
    auto * fl = static_cast<eval_flags *>(ud);
    if (!fl->enabled) {
        return false;
    }
    if (ask) {
        if (std::strcmp(t->name, "mtp_shortlist_ids") == 0)    fl->saw_mtp_shortlist = true;
        if (std::strcmp(t->name, "dspark_shortlist_ids") == 0) fl->saw_dspark_shortlist = true;
        if (std::strcmp(t->name, "result_output") == 0)        fl->saw_result_output = true;
        return false;
    }
    return true;
}

static llama_sampler * make_topk(int32_t k) {
    llama_sampler * ch = llama_sampler_chain_init(llama_sampler_chain_default_params());
    llama_sampler_chain_add(ch, llama_sampler_init_top_k(k));
    return ch;
}

static llama_sampler * make_topk_topp(int32_t k, float p) {
    llama_sampler * ch = llama_sampler_chain_init(llama_sampler_chain_default_params());
    llama_sampler_chain_add(ch, llama_sampler_init_top_k(k));
    llama_sampler_chain_add(ch, llama_sampler_init_top_p(p, 1));
    return ch;
}

struct row_result {
    std::vector<float>   logits;
    std::vector<int32_t> ids;
};

static bool grab_rows(llama_context * ctx, const std::vector<int32_t> & idxs, std::vector<row_result> & out) {
    out.clear();
    out.reserve(idxs.size());
    for (int32_t idx : idxs) {
        const size_t nl = llama_get_sampled_logits_count_ith(ctx, idx);
        const size_t nc = llama_get_sampled_candidates_count_ith(ctx, idx);
        const float * lp = llama_get_sampled_logits_ith(ctx, idx);
        const llama_token * cp = llama_get_sampled_candidates_ith(ctx, idx);
        if (nl == 0 || nl != nc || !lp || !cp) {
            fprintf(stderr, "FAIL: idx=%d nl=%zu nc=%zu lp=%p cp=%p\n",
                    idx, nl, nc, (const void *) lp, (const void *) cp);
            return false;
        }
        row_result rr;
        rr.logits.assign(lp, lp + nl);
        rr.ids.assign(cp, cp + nc);
        out.push_back(std::move(rr));
    }
    return true;
}

static bool check_rows(
        const char * label,
        const std::vector<row_result> & sl,
        const std::vector<row_result> & ref,
        const std::vector<size_t> & expected_k,
        float max_diff_tol,
        bool require_exact_all = false) {
    if (sl.size() != expected_k.size() || ref.size() != expected_k.size()) {
        fprintf(stderr, "FAIL [%s]: row count mismatch sl=%zu ref=%zu exp=%zu\n",
                label, sl.size(), ref.size(), expected_k.size());
        return false;
    }
    for (size_t r = 0; r < sl.size(); ++r) {
        if (expected_k[r] == 0 || sl[r].ids.size() != expected_k[r] || ref[r].ids.size() != expected_k[r]) {
            fprintf(stderr, "FAIL [%s] row %zu: size sl=%zu ref=%zu exp=%zu\n",
                    label, r, sl[r].ids.size(), ref[r].ids.size(), expected_k[r]);
            return false;
        }

        // Verify finite logits, descending sort, and unique candidate IDs in sl[r]
        std::unordered_set<int32_t> sl_seen;
        sl_seen.reserve(sl[r].ids.size());
        for (size_t j = 0; j < sl[r].logits.size(); ++j) {
            if (!std::isfinite(sl[r].logits[j])) {
                fprintf(stderr, "FAIL [%s] row %zu: non-finite sl logit at %zu\n", label, r, j);
                return false;
            }
            if (j > 0 && sl[r].logits[j] > sl[r].logits[j - 1] + 1e-5f) {
                fprintf(stderr, "FAIL [%s] row %zu: not sorted at %zu (%f > %f)\n",
                        label, r, j, sl[r].logits[j], sl[r].logits[j - 1]);
                return false;
            }
            if (!sl_seen.insert(sl[r].ids[j]).second) {
                fprintf(stderr, "FAIL [%s] row %zu: duplicate candidate id=%d\n", label, r, sl[r].ids[j]);
                return false;
            }
        }

        std::vector<std::pair<float, int32_t>> ref_s;
        ref_s.reserve(ref[r].ids.size());
        std::unordered_set<int32_t> ref_seen;
        ref_seen.reserve(ref[r].ids.size());
        for (size_t j = 0; j < ref[r].ids.size(); ++j) {
            if (!std::isfinite(ref[r].logits[j])) {
                fprintf(stderr, "FAIL [%s] row %zu: non-finite ref logit at %zu\n", label, r, j);
                return false;
            }
            if (!ref_seen.insert(ref[r].ids[j]).second) {
                fprintf(stderr, "FAIL [%s] row %zu: duplicate ref id=%d\n", label, r, ref[r].ids[j]);
                return false;
            }
            ref_s.push_back({ ref[r].logits[j], ref[r].ids[j] });
        }
        std::sort(ref_s.begin(), ref_s.end(), [](const auto & a, const auto & b) {
            return a.first > b.first || (a.first == b.first && a.second < b.second);
        });

        int overlap = 0;
        float max_ov_diff = 0.0f;
        for (size_t j = 0; j < sl[r].ids.size(); ++j) {
            const int32_t id = sl[r].ids[j];
            for (const auto & p : ref_s) {
                if (p.second == id) {
                    overlap++;
                    max_ov_diff = std::max(max_ov_diff, std::fabs(sl[r].logits[j] - p.first));
                    break;
                }
            }
        }
        const float d_top1 = std::fabs(sl[r].logits[0] - ref_s[0].first);
        printf("  [%s] row %zu (k=%zu): top1 sl=%d(%.3f) ref=%d(%.3f) |diff|=%.4f overlap=%d/%zu max_ov_diff=%.4f\n",
               label, r, expected_k[r], sl[r].ids[0], sl[r].logits[0], ref_s[0].second, ref_s[0].first,
               d_top1, overlap, expected_k[r], max_ov_diff);

        if (!std::isfinite(max_ov_diff) || max_ov_diff > max_diff_tol) {
            fprintf(stderr, "FAIL [%s] row %zu: max_ov_diff=%.4f > tol=%.4f\n",
                    label, r, max_ov_diff, max_diff_tol);
            return false;
        }
        if (require_exact_all) {
            if (overlap != (int) expected_k[r]) {
                fprintf(stderr, "FAIL [%s] row %zu: expected exact overlap %zu, got %d\n",
                        label, r, expected_k[r], overlap);
                return false;
            }
            for (size_t j = 0; j < expected_k[r]; ++j) {
                if (sl[r].ids[j] != ref_s[j].second || std::fabs(sl[r].logits[j] - ref_s[j].first) > max_diff_tol) {
                    fprintf(stderr, "FAIL [%s] row %zu pos %zu: exact mismatch sl=(%d,%.4f) ref=(%d,%.4f)\n",
                            label, r, j, sl[r].ids[j], sl[r].logits[j], ref_s[j].second, ref_s[j].first);
                    return false;
                }
            }
        } else if (expected_k[r] < 10) {
            if (sl[r].ids[0] != ref_s[0].second || !std::isfinite(d_top1) || d_top1 > max_diff_tol) {
                fprintf(stderr, "FAIL [%s] row %zu (k=%zu): top1 mismatch sl=%d(%.4f) ref=%d(%.4f)\n",
                        label, r, expected_k[r], sl[r].ids[0], sl[r].logits[0], ref_s[0].second, ref_s[0].first);
                return false;
            }
        } else if (overlap * 10 < (int) expected_k[r] * 7) {
            fprintf(stderr, "FAIL [%s] row %zu: low overlap %d/%zu\n",
                    label, r, overlap, expected_k[r]);
            return false;
        }
    }
    return true;
}

static int run_mtp_test(const char * model_path) {
    printf("=== MTP shortlist graph test: %s ===\n", model_path);
    llama_model_params mp = llama_model_default_params();
    mp.n_gpu_layers = 999;
    mp.load_mtp     = true;
    llama_model * model = llama_model_load_from_file(model_path, mp);
    if (!model) {
        fprintf(stderr, "FAIL: could not load %s\n", model_path);
        return 1;
    }

    const llama_vocab * vocab = llama_model_get_vocab(model);
    const int n_embd  = llama_model_n_embd_out(model);
    const int n_vocab = vocab ? llama_vocab_n_tokens(vocab) : 0;
    if (n_embd <= 0 || n_vocab <= 605) {
        fprintf(stderr, "FAIL: invalid model dims n_embd=%d n_vocab=%d\n", n_embd, n_vocab);
        llama_model_free(model);
        return 1;
    }

    std::vector<float> seed_h((size_t) n_embd, 0.0f);
    {
        llama_context_params cp = llama_context_default_params();
        cp.n_ctx = 512; cp.n_batch = 64; cp.n_ubatch = 64; cp.n_seq_max = 1;
        cp.flash_attn_type = LLAMA_FLASH_ATTN_TYPE_ENABLED;
        llama_context * ct = llama_init_from_model(model, cp);
        if (!ct) {
            fprintf(stderr, "FAIL: target context init failed\n");
            llama_model_free(model);
            return 1;
        }
        llama_set_embeddings_nextn(ct, true, false);
        const std::string prompt = "The quick brown fox jumps over the lazy";
        std::vector<llama_token> toks(64);
        const int nt = llama_tokenize(vocab, prompt.c_str(), (int) prompt.size(), toks.data(), (int) toks.size(), true, true);
        if (nt <= 0) {
            fprintf(stderr, "FAIL: tokenize failed\n");
            llama_free(ct);
            llama_model_free(model);
            return 1;
        }
        toks.resize((size_t) nt);
        common_batch cb(ct);
        for (int i = 0; i < nt; ++i) cb.add(toks[(size_t) i], i, 0, i + 1 == nt);
        if (llama_process(ct, LLAMA_PROCESS_TYPE_DECODE, cb.get()) != 0) {
            fprintf(stderr, "FAIL: target prefill failed\n");
            llama_free(ct);
            llama_model_free(model);
            return 1;
        }
        const float * hn = llama_get_embeddings_nextn_ith(ct, nt - 1);
        if (!hn) {
            fprintf(stderr, "FAIL: llama_get_embeddings_nextn_ith returned null\n");
            llama_free(ct);
            llama_model_free(model);
            return 1;
        }
        std::memcpy(seed_h.data(), hn, (size_t) n_embd * sizeof(float));
        llama_free(ct);
    }

    auto exec_mtp = [&](bool enable_sl,
                        std::vector<row_result> & out_idle,
                        std::vector<row_result> & out_mixed,
                        std::vector<row_result> & out_nonpk) -> bool {
        set_env_var("LLAMA_MTP_SIGN_SHORTLIST", enable_sl ? "1" : "0");
        eval_flags fl;
        llama_context_params cp = llama_context_default_params();
        cp.n_ctx = 2048; cp.n_batch = 256; cp.n_ubatch = 256; cp.n_seq_max = 4;
        cp.kv_unified = true;
        cp.flash_attn_type = LLAMA_FLASH_ATTN_TYPE_ENABLED;
        cp.ctx_type = LLAMA_CONTEXT_TYPE_MTP;
        cp.cb_eval = eval_cb;
        cp.cb_eval_user_data = &fl;
        llama_context * ctx = llama_init_from_model(model, cp);
        if (!ctx) {
            fprintf(stderr, "FAIL: MTP context init failed\n");
            return false;
        }

        std::vector<llama_sampler *> ch = { make_topk(40), make_topk(10), make_topk(1), make_topk(10) };
        for (int s = 0; s < 4; ++s) llama_set_sampler(ctx, s, ch[(size_t) s]);

        llama_batch_ext * b = llama_batch_ext_init(ctx);
        auto * mem = llama_get_memory(ctx);
        bool ok = (b != nullptr && mem != nullptr);

        auto cleanup = [&]() {
            if (b) llama_batch_ext_free(b);
            for (int s = 0; s < 4; ++s) {
                llama_set_sampler(ctx, s, nullptr);
                llama_sampler_free(ch[(size_t) s]);
            }
            llama_free(ctx);
        };

        for (int s = 0; s < 4 && ok; ++s) {
            llama_batch_ext_clear(b);
            for (int p = 0; p < 4; ++p) {
                const int32_t idx = llama_batch_ext_add_token(b, s, 100 + p + s * 10);
                std::array<llama_pos, 4> pos = { p, p, p, p };
                llama_batch_ext_set_pos(b, idx, pos.data());
                llama_batch_ext_set_output_logits(b, idx, false);
                llama_batch_ext_set_embd_state(b, idx, llama_embd{ seed_h.data(), 1, (size_t) n_embd });
            }
            ok = (llama_process(ctx, LLAMA_PROCESS_TYPE_DECODE, b) == 0);
        }

        // 1. idle_mismatch: seq 0 (k=40) active, seq 1..3 idle (k=10, 1, 10)
        if (ok) {
            llama_batch_ext_clear(b);
            const int32_t idx = llama_batch_ext_add_token(b, 0, 500);
            std::array<llama_pos, 4> pos = { 4, 4, 4, 4 };
            llama_batch_ext_set_pos(b, idx, pos.data());
            llama_batch_ext_set_output_logits(b, idx, true);
            llama_batch_ext_set_embd_state(b, idx, llama_embd{ seed_h.data(), 1, (size_t) n_embd });
            fl.reset(); fl.enabled = true;
            ok = (llama_process(ctx, LLAMA_PROCESS_TYPE_DECODE, b) == 0);
            fl.enabled = false;
            if (ok && (enable_sl != fl.saw_mtp_shortlist || (enable_sl && fl.saw_result_output))) {
                fprintf(stderr, "FAIL [MTP idle_mismatch]: saw_sl=%d saw_out=%d expected_sl=%d\n",
                        (int) fl.saw_mtp_shortlist, (int) fl.saw_result_output, (int) enable_sl);
                ok = false;
            }
            if (ok) ok = grab_rows(ctx, { 0 }, out_idle);
        }

        // 2. mixed_batch: seq 0 (k=40), seq 1 (k=10), seq 2 (k=1) all active simultaneously
        if (ok) {
            for (int s = 0; s < 3; ++s) llama_memory_seq_rm(mem, s, 4, -1);
            llama_batch_ext_clear(b);
            for (int s = 0; s < 3; ++s) {
                const int32_t idx = llama_batch_ext_add_token(b, s, 500 + s * 7);
                std::array<llama_pos, 4> pos = { 4, 4, 4, 4 };
                llama_batch_ext_set_pos(b, idx, pos.data());
                llama_batch_ext_set_output_logits(b, idx, true);
                llama_batch_ext_set_embd_state(b, idx, llama_embd{ seed_h.data(), 1, (size_t) n_embd });
            }
            fl.reset(); fl.enabled = true;
            ok = (llama_process(ctx, LLAMA_PROCESS_TYPE_DECODE, b) == 0);
            fl.enabled = false;
            if (ok && (enable_sl != fl.saw_mtp_shortlist || (enable_sl && fl.saw_result_output))) {
                fprintf(stderr, "FAIL [MTP mixed_batch]: saw_sl=%d saw_out=%d expected_sl=%d\n",
                        (int) fl.saw_mtp_shortlist, (int) fl.saw_result_output, (int) enable_sl);
                ok = false;
            }
            if (ok) ok = grab_rows(ctx, { 0, 1, 2 }, out_mixed);
        }

        // 3. zero-output catch-up with mixed slot top_k skips BOTH full result_output and shortlist
        if (ok) {
            llama_batch_ext_clear(b);
            for (int s = 0; s < 2; ++s) {
                const int32_t idx = llama_batch_ext_add_token(b, s, 600 + s);
                std::array<llama_pos, 4> pos = { 5, 5, 5, 5 };
                llama_batch_ext_set_pos(b, idx, pos.data());
                llama_batch_ext_set_output_logits(b, idx, false);
                llama_batch_ext_set_embd_state(b, idx, llama_embd{ seed_h.data(), 1, (size_t) n_embd });
            }
            fl.reset(); fl.enabled = true;
            ok = (llama_process(ctx, LLAMA_PROCESS_TYPE_DECODE, b) == 0);
            fl.enabled = false;
            if (ok && enable_sl && (fl.saw_result_output || fl.saw_mtp_shortlist)) {
                fprintf(stderr, "FAIL [MTP catchup]: saw_out=%d saw_sl=%d on zero-output catch-up\n",
                        (int) fl.saw_result_output, (int) fl.saw_mtp_shortlist);
                ok = false;
            }
        }

        // 4. idle_nonpk: idle slot 1 has non-pure-top-k sampler, active slot 0 is pure top_k(40)
        if (ok) {
            llama_sampler * nonpk = make_topk_topp(10, 0.9f);
            llama_set_sampler(ctx, 1, nonpk);
            llama_sampler_free(ch[1]);
            ch[1] = nonpk;

            llama_memory_seq_rm(mem, 0, 4, -1);
            llama_batch_ext_clear(b);
            const int32_t idx = llama_batch_ext_add_token(b, 0, 500);
            std::array<llama_pos, 4> pos = { 4, 4, 4, 4 };
            llama_batch_ext_set_pos(b, idx, pos.data());
            llama_batch_ext_set_output_logits(b, idx, true);
            llama_batch_ext_set_embd_state(b, idx, llama_embd{ seed_h.data(), 1, (size_t) n_embd });
            fl.reset(); fl.enabled = true;
            ok = (llama_process(ctx, LLAMA_PROCESS_TYPE_DECODE, b) == 0);
            fl.enabled = false;
            if (ok && (enable_sl != fl.saw_mtp_shortlist || (enable_sl && fl.saw_result_output))) {
                fprintf(stderr, "FAIL [MTP idle_nonpk]: saw_sl=%d saw_out=%d expected_sl=%d\n",
                        (int) fl.saw_mtp_shortlist, (int) fl.saw_result_output, (int) enable_sl);
                ok = false;
            }
            if (ok) ok = grab_rows(ctx, { 0 }, out_nonpk);
        }

        // 5. active_nonpk fallback: seq 0 (pure top_k=40) + seq 1 (top_k=10+top_p=0.9) BOTH active ->
        //    must cleanly fall back to full LM head (no shortlist)
        if (ok && enable_sl) {
            llama_memory_seq_rm(mem, 0, 4, -1);
            llama_memory_seq_rm(mem, 1, 4, -1);
            llama_batch_ext_clear(b);
            for (int s = 0; s < 2; ++s) {
                const int32_t idx = llama_batch_ext_add_token(b, s, 510 + s);
                std::array<llama_pos, 4> pos = { 4, 4, 4, 4 };
                llama_batch_ext_set_pos(b, idx, pos.data());
                llama_batch_ext_set_output_logits(b, idx, true);
                llama_batch_ext_set_embd_state(b, idx, llama_embd{ seed_h.data(), 1, (size_t) n_embd });
            }
            fl.reset(); fl.enabled = true;
            ok = (llama_process(ctx, LLAMA_PROCESS_TYPE_DECODE, b) == 0);
            fl.enabled = false;
            if (ok && (fl.saw_mtp_shortlist || !fl.saw_result_output)) {
                fprintf(stderr, "FAIL [MTP active_nonpk fallback]: saw_sl=%d saw_out=%d (expected 0, 1)\n",
                        (int) fl.saw_mtp_shortlist, (int) fl.saw_result_output);
                ok = false;
            }
            if (ok) {
                for (int r = 0; r < 2 && ok; ++r) {
                    const float * lp = llama_get_sampled_logits_ith(ctx, r);
                    const size_t  nl = llama_get_sampled_logits_count_ith(ctx, r);
                    if (!lp || nl == 0 || !std::isfinite(lp[0])) {
                        fprintf(stderr, "FAIL [MTP active_nonpk fallback]: invalid logits row %d\n", r);
                        ok = false;
                    }
                }
            }
        }

        // 6. k > 64 fallback: seq 0 switched to top_k(65) -> must fall back to full LM head
        if (ok && enable_sl) {
            llama_sampler * k65 = make_topk(65);
            llama_set_sampler(ctx, 0, k65);
            llama_sampler_free(ch[0]);
            ch[0] = k65;

            llama_memory_seq_rm(mem, 0, 4, -1);
            llama_batch_ext_clear(b);
            const int32_t idx = llama_batch_ext_add_token(b, 0, 520);
            std::array<llama_pos, 4> pos = { 4, 4, 4, 4 };
            llama_batch_ext_set_pos(b, idx, pos.data());
            llama_batch_ext_set_output_logits(b, idx, true);
            llama_batch_ext_set_embd_state(b, idx, llama_embd{ seed_h.data(), 1, (size_t) n_embd });
            fl.reset(); fl.enabled = true;
            ok = (llama_process(ctx, LLAMA_PROCESS_TYPE_DECODE, b) == 0);
            fl.enabled = false;
            if (ok && (fl.saw_mtp_shortlist || !fl.saw_result_output)) {
                fprintf(stderr, "FAIL [MTP k=65 fallback]: saw_sl=%d saw_out=%d (expected 0, 1)\n",
                        (int) fl.saw_mtp_shortlist, (int) fl.saw_result_output);
                ok = false;
            }
            if (ok) {
                const float * lp = llama_get_sampled_logits_ith(ctx, 0);
                const size_t  nl = llama_get_sampled_logits_count_ith(ctx, 0);
                if (!lp || nl != 65 || !std::isfinite(lp[0])) {
                    fprintf(stderr, "FAIL [MTP k=65 fallback]: invalid fallback logits nl=%zu\n", nl);
                    ok = false;
                }
            }
        }

        // 7. k toggle on reused context: k=10 -> k=40 -> k=10 stays on shortlist with exact row counts
        if (ok && enable_sl) {
            for (int32_t k_cur : { 10, 40, 10 }) {
                llama_sampler * sk = make_topk(k_cur);
                llama_set_sampler(ctx, 0, sk);
                llama_sampler_free(ch[0]);
                ch[0] = sk;

                llama_memory_seq_rm(mem, 0, 4, -1);
                llama_batch_ext_clear(b);
                const int32_t idx = llama_batch_ext_add_token(b, 0, 500);
                std::array<llama_pos, 4> pos = { 4, 4, 4, 4 };
                llama_batch_ext_set_pos(b, idx, pos.data());
                llama_batch_ext_set_output_logits(b, idx, true);
                llama_batch_ext_set_embd_state(b, idx, llama_embd{ seed_h.data(), 1, (size_t) n_embd });
                fl.reset(); fl.enabled = true;
                ok = (llama_process(ctx, LLAMA_PROCESS_TYPE_DECODE, b) == 0);
                fl.enabled = false;
                if (!ok || !fl.saw_mtp_shortlist || fl.saw_result_output) {
                    fprintf(stderr, "FAIL [MTP k_toggle k=%d]: ok=%d saw_sl=%d saw_out=%d\n",
                            k_cur, (int) ok, (int) fl.saw_mtp_shortlist, (int) fl.saw_result_output);
                    ok = false;
                    break;
                }
                const size_t got_k = llama_get_sampled_logits_count_ith(ctx, 0);
                if (got_k != (size_t) k_cur) {
                    fprintf(stderr, "FAIL [MTP k_toggle k=%d]: got_k=%zu\n", k_cur, got_k);
                    ok = false;
                    break;
                }
            }
        }

        cleanup();
        return ok;
    };

    std::vector<row_result> sl_idle, sl_mixed, sl_nonpk;
    std::vector<row_result> ref_idle, ref_mixed, ref_nonpk;
    bool ok = exec_mtp(true, sl_idle, sl_mixed, sl_nonpk) &&
              exec_mtp(false, ref_idle, ref_mixed, ref_nonpk);

    if (ok) {
        std::vector<row_result> sl_mixed_s0 = { sl_mixed[0] };
        // N=1 (MMVQ) vs N=3 (batched/MMQ) in the MTP body introduces minor FP
        // variance (~0.02-0.05 on gfx906) and batch-ranked active words can alter
        // 1-2 borderline tail candidates; same-N nonpk==idle remains bit-tight.
        ok = check_rows("MTP idle_mismatch",    sl_idle,     ref_idle,  { 40 },        0.20f) &&
             check_rows("MTP mixed_batch",      sl_mixed,    ref_mixed, { 40, 10, 1 }, 0.20f) &&
             check_rows("MTP idle_nonpk",       sl_nonpk,    ref_nonpk, { 40 },        0.20f) &&
             check_rows("MTP self mixed==idle", sl_mixed_s0, sl_idle,   { 40 },        0.15f, false) &&
             check_rows("MTP self nonpk==idle", sl_nonpk,    sl_idle,   { 40 },        1e-3f, true);
    }

    llama_model_free(model);
    if (ok) printf("PASS: all MTP shortlist graph checks passed!\n");
    return ok ? 0 : 1;
}

static int run_dspark_test(const char * tgt_path, const char * dft_path) {
    printf("=== DSpark shortlist graph test: %s + %s ===\n", tgt_path, dft_path);
    llama_model_params mp = llama_model_default_params();
    mp.n_gpu_layers = 999;
    llama_model * m_tgt = llama_model_load_from_file(tgt_path, mp);
    llama_model * m_dft = llama_model_load_from_file(dft_path, mp);
    if (!m_tgt || !m_dft) {
        if (m_dft) llama_model_free(m_dft);
        if (m_tgt) llama_model_free(m_tgt);
        fprintf(stderr, "FAIL: could not load DSpark models\n");
        return 1;
    }

    const llama_vocab * vocab = llama_model_get_vocab(m_tgt);
    const int n_vocab = vocab ? llama_vocab_n_tokens(vocab) : 0;
    if (n_vocab <= 1) {
        fprintf(stderr, "FAIL: invalid target vocab size %d\n", n_vocab);
        llama_model_free(m_dft);
        llama_model_free(m_tgt);
        return 1;
    }

    // Match common_speculative_impl_draft_dspark / src/models/dspark.cpp anchor layout
    // (default sample_from_anchor = true when key absent, otherwise exact "true")
    bool sample_from_anchor = true;
    {
        char buf[32] = {};
        if (llama_model_meta_val_str(m_dft, "dflash.sample_from_anchor", buf, sizeof(buf)) >= 0) {
            sample_from_anchor = (std::strcmp(buf, "true") == 0);
        }
    }
    const int n_draft_step = 7;
    const int block_stride = sample_from_anchor ? n_draft_step : (n_draft_step + 1);
    const int draft_beg    = sample_from_anchor ? 0 : 1;

    const std::string prompt = "Write a clean C++20 lock-free SPSC ring buffer with std::atomic and cache-line padding:\n\n```cpp\n";
    std::vector<llama_token> toks(64);
    const int nt = llama_tokenize(vocab, prompt.c_str(), (int) prompt.size(), toks.data(), (int) toks.size(), true, true);
    if (nt <= 0) {
        fprintf(stderr, "FAIL: tokenize failed\n");
        llama_model_free(m_dft);
        llama_model_free(m_tgt);
        return 1;
    }
    toks.resize((size_t) nt);

    auto exec_dspark = [&](bool enable_sl,
                           std::vector<row_result> & out_idle,
                           std::vector<row_result> & out_mixed,
                           std::vector<row_result> & out_nonpk) -> bool {
        set_env_var("LLAMA_SPEC_NO_ADAPTIVE",      "1");
        set_env_var("LLAMA_MTP_SIGN_SHORTLIST",    "1");
        set_env_var("LLAMA_DFLASH_SIGN_SHORTLIST", "1");
        set_env_var("LLAMA_DSPARK_SIGN_SHORTLIST", enable_sl ? "1" : "0");

        llama_context_params cp = llama_context_default_params();
        cp.n_ctx = 4096; cp.n_batch = 512; cp.n_ubatch = 512; cp.n_seq_max = 4;
        cp.n_outputs_max_per_seq = 16;
        cp.n_rs_seq = n_draft_step;
        cp.flash_attn_type = LLAMA_FLASH_ATTN_TYPE_ENABLED;
        llama_context * ctx_tgt = llama_init_from_model(m_tgt, cp);
        if (!ctx_tgt) {
            fprintf(stderr, "FAIL: target context init failed\n");
            return false;
        }

        eval_flags fl;
        llama_context_params cpd = llama_context_default_params();
        cpd.n_ctx = 4096; cpd.n_batch = 512; cpd.n_ubatch = 512; cpd.n_seq_max = 4;
        cpd.n_outputs_max_per_seq = 16;
        cpd.flash_attn_type = LLAMA_FLASH_ATTN_TYPE_ENABLED;
        cpd.ctx_other = ctx_tgt;
        cpd.cb_eval = eval_cb;
        cpd.cb_eval_user_data = &fl;
        llama_context * ctx_dft = llama_init_from_model(m_dft, cpd);
        if (!ctx_dft) {
            fprintf(stderr, "FAIL: draft context init failed\n");
            llama_free(ctx_tgt);
            return false;
        }

        common_params_speculative sp;
        sp.types = { COMMON_SPECULATIVE_TYPE_DRAFT_DSPARK };
        sp.draft.n_max   = n_draft_step;
        sp.draft.n_min   = 0;
        sp.draft.p_min   = 0.0f;
        sp.draft.ctx_tgt = ctx_tgt;
        sp.draft.ctx_dft = ctx_dft;
        auto * spec = common_speculative_init(sp, 4);
        if (!spec) {
            fprintf(stderr, "FAIL: common_speculative_init failed\n");
            llama_free(ctx_dft);
            llama_free(ctx_tgt);
            return false;
        }

        llama_memory_t mem_dft = llama_get_memory(ctx_dft);
        if (!mem_dft) {
            fprintf(stderr, "FAIL: draft context memory is null\n");
            common_speculative_free(spec);
            llama_free(ctx_dft);
            llama_free(ctx_tgt);
            return false;
        }

        std::vector<llama_token> toks0 = toks;
        std::vector<llama_token> toks1 = toks;
        toks1.back() = (toks1.back() + 1) % n_vocab;
        std::vector<llama_token> last_tok(2);

        bool ok = true;
        for (int s = 0; s < 2 && ok; ++s) {
            const auto & tv = (s == 0) ? toks0 : toks1;
            common_batch cb(ctx_tgt);
            for (size_t i = 0; i < tv.size(); ++i) {
                cb.add(tv[i], (llama_pos) i, s, i + 1 == tv.size());
            }
            if (llama_process(ctx_tgt, LLAMA_PROCESS_TYPE_DECODE, cb.get()) != 0) {
                fprintf(stderr, "FAIL: target prefill failed seq=%d\n", s);
                ok = false;
                break;
            }
            common_speculative_process(spec, cb);
            const float * lg = llama_get_logits_ith(ctx_tgt, (int) tv.size() - 1);
            if (!lg) {
                fprintf(stderr, "FAIL: target logits null seq=%d\n", s);
                ok = false;
                break;
            }
            last_tok[(size_t) s] = (llama_token)(std::max_element(lg, lg + n_vocab) - lg);
            common_speculative_begin(spec, s, tv);
        }

        std::vector<llama_sampler *> ch = { make_topk(40), make_topk(10), make_topk(1), make_topk(10) };
        for (int s = 0; s < 4; ++s) llama_set_sampler(ctx_dft, s, ch[(size_t) s]);

        auto run_draft_seqs = [&](const std::vector<int> & seqs) -> std::vector<int32_t> {
            for (int s = 0; s < 4; ++s) {
                common_speculative_get_draft_params(spec, s).drafting = false;
            }
            std::vector<llama_tokens> drafted(4);
            for (int s : seqs) {
                llama_memory_seq_rm(mem_dft, s, nt, -1);
                auto & dp = common_speculative_get_draft_params(spec, s);
                dp.drafting = true;
                dp.n_max    = n_draft_step;
                dp.pos0     = nt;
                dp.id_last  = last_tok[(size_t) s];
                dp.prompt   = (s == 0) ? &toks0 : &toks1;
                dp.result   = &drafted[(size_t) s];
                dp.temp     = 0.0f;
            }
            fl.reset(); fl.enabled = true;
            common_speculative_draft(spec);
            fl.enabled = false;

            std::vector<int32_t> idxs;
            for (size_t bi = 0; bi < seqs.size(); ++bi) {
                for (int j = draft_beg; j < block_stride; ++j) {
                    idxs.push_back((int32_t)(bi * (size_t) block_stride + (size_t) j));
                }
            }
            return idxs;
        };

        if (ok) {
            auto idxs1 = run_draft_seqs({ 0 });
            if (enable_sl != fl.saw_dspark_shortlist) {
                fprintf(stderr, "FAIL [DSpark idle_mismatch]: saw=%d exp=%d\n", (int) fl.saw_dspark_shortlist, (int) enable_sl);
                ok = false;
            }
            if (ok) ok = grab_rows(ctx_dft, idxs1, out_idle);
        }
        if (ok) {
            auto idxs2 = run_draft_seqs({ 0, 1 });
            if (enable_sl != fl.saw_dspark_shortlist) {
                fprintf(stderr, "FAIL [DSpark mixed_batch]: saw=%d exp=%d\n", (int) fl.saw_dspark_shortlist, (int) enable_sl);
                ok = false;
            }
            if (ok) ok = grab_rows(ctx_dft, idxs2, out_mixed);
        }
        if (ok) {
            llama_sampler * nonpk = make_topk_topp(10, 0.9f);
            llama_set_sampler(ctx_dft, 1, nonpk);
            llama_sampler_free(ch[1]);
            ch[1] = nonpk;
            auto idxs3 = run_draft_seqs({ 0 });
            if (enable_sl != fl.saw_dspark_shortlist) {
                fprintf(stderr, "FAIL [DSpark idle_nonpk]: saw=%d exp=%d\n", (int) fl.saw_dspark_shortlist, (int) enable_sl);
                ok = false;
            }
            if (ok) ok = grab_rows(ctx_dft, idxs3, out_nonpk);
        }

        for (int s = 0; s < 4; ++s) {
            llama_set_sampler(ctx_dft, s, nullptr);
            llama_sampler_free(ch[(size_t) s]);
        }
        common_speculative_free(spec);
        llama_free(ctx_dft);
        llama_free(ctx_tgt);
        return ok;
    };

    std::vector<row_result> sl_idle, sl_mixed, sl_nonpk;
    std::vector<row_result> ref_idle, ref_mixed, ref_nonpk;
    bool ok = exec_dspark(true, sl_idle, sl_mixed, sl_nonpk) &&
              exec_dspark(false, ref_idle, ref_mixed, ref_nonpk);

    if (ok) {
        std::vector<size_t> exp7_40((size_t) n_draft_step, 40);
        std::vector<size_t> exp14_mix((size_t) n_draft_step, 40);
        exp14_mix.insert(exp14_mix.end(), (size_t) n_draft_step, 10);
        std::vector<row_result> sl_mixed_s0(sl_mixed.begin(), sl_mixed.begin() + n_draft_step);

        ok = check_rows("DSpark idle_mismatch",    sl_idle,     ref_idle,  exp7_40,   0.25f) &&
             check_rows("DSpark mixed_batch",      sl_mixed,    ref_mixed, exp14_mix, 0.25f) &&
             check_rows("DSpark idle_nonpk",       sl_nonpk,    ref_nonpk, exp7_40,   0.25f) &&
             check_rows("DSpark self mixed==idle", sl_mixed_s0, sl_idle,   exp7_40,   1e-3f, true) &&
             check_rows("DSpark self nonpk==idle", sl_nonpk,    sl_idle,   exp7_40,   1e-3f, true);
    }

    llama_model_free(m_dft);
    llama_model_free(m_tgt);
    if (ok) printf("PASS: all DSpark shortlist graph checks passed!\n");
    return ok ? 0 : 1;
}

static int run_dflash2_test(const char * tgt_path, const char * dft_path) {
    printf("=== DFlash2 shortlist graph test: %s + %s ===\n", tgt_path, dft_path);
    llama_model_params mp = llama_model_default_params();
    mp.n_gpu_layers = 999;
    llama_model * m_tgt = llama_model_load_from_file(tgt_path, mp);
    llama_model * m_dft = llama_model_load_from_file(dft_path, mp);
    if (!m_tgt || !m_dft) {
        if (m_dft) llama_model_free(m_dft);
        if (m_tgt) llama_model_free(m_tgt);
        fprintf(stderr, "FAIL: could not load DFlash2 models\n");
        return 1;
    }

    const llama_vocab * vocab = llama_model_get_vocab(m_tgt);
    const int n_vocab = vocab ? llama_vocab_n_tokens(vocab) : 0;
    if (n_vocab <= 1) {
        fprintf(stderr, "FAIL: invalid target vocab size %d\n", n_vocab);
        llama_model_free(m_dft);
        llama_model_free(m_tgt);
        return 1;
    }

    const int n_draft_step = 7;
    const std::string prompt = "Write a clean C++20 lock-free SPSC ring buffer with std::atomic:\n\n```cpp\n";
    std::vector<llama_token> toks(64);
    const int nt = llama_tokenize(vocab, prompt.c_str(), (int) prompt.size(), toks.data(), (int) toks.size(), true, true);
    if (nt <= 0) {
        fprintf(stderr, "FAIL: tokenize failed\n");
        llama_model_free(m_dft);
        llama_model_free(m_tgt);
        return 1;
    }
    toks.resize((size_t) nt);

    auto exec_dflash2 = [&](bool enable_sl, std::vector<llama_token> & out_draft) -> bool {
        set_env_var("LLAMA_SPEC_NO_ADAPTIVE",      "1");
        set_env_var("LLAMA_MTP_SIGN_SHORTLIST",    "1");
        set_env_var("LLAMA_DFLASH_SIGN_SHORTLIST", enable_sl ? "1" : "0");

        llama_context_params cp = llama_context_default_params();
        cp.n_ctx = 4096; cp.n_batch = 512; cp.n_ubatch = 512; cp.n_seq_max = 2;
        cp.n_outputs_max_per_seq = 16;
        cp.flash_attn_type = LLAMA_FLASH_ATTN_TYPE_ENABLED;
        llama_context * ctx_tgt = llama_init_from_model(m_tgt, cp);
        if (!ctx_tgt) {
            fprintf(stderr, "FAIL: target context init failed\n");
            return false;
        }

        eval_flags fl;
        llama_context_params cpd = llama_context_default_params();
        cpd.n_ctx = 4096; cpd.n_batch = 512; cpd.n_ubatch = 512; cpd.n_seq_max = 2;
        cpd.n_outputs_max_per_seq = 16;
        cpd.flash_attn_type = LLAMA_FLASH_ATTN_TYPE_ENABLED;
        cpd.ctx_other = ctx_tgt;
        cpd.cb_eval = eval_cb;
        cpd.cb_eval_user_data = &fl;
        llama_context * ctx_dft = llama_init_from_model(m_dft, cpd);
        if (!ctx_dft) {
            fprintf(stderr, "FAIL: draft context init failed\n");
            llama_free(ctx_tgt);
            return false;
        }

        common_params_speculative sp;
        sp.types = { COMMON_SPECULATIVE_TYPE_DRAFT_DFLASH2 };
        sp.draft.n_max   = n_draft_step;
        sp.draft.n_min   = 0;
        sp.draft.p_min   = 0.0f;
        sp.draft.ctx_tgt = ctx_tgt;
        sp.draft.ctx_dft = ctx_dft;
        auto * spec = common_speculative_init(sp, 2);
        if (!spec) {
            fprintf(stderr, "FAIL: common_speculative_init failed for DFlash2\n");
            llama_free(ctx_dft);
            llama_free(ctx_tgt);
            return false;
        }

        bool ok = true;
        llama_token last_tok = 0;
        {
            common_batch cb(ctx_tgt);
            for (size_t i = 0; i < toks.size(); ++i) {
                cb.add(toks[i], (llama_pos) i, 0, i + 1 == toks.size());
            }
            if (llama_process(ctx_tgt, LLAMA_PROCESS_TYPE_DECODE, cb.get()) != 0) {
                fprintf(stderr, "FAIL: DFlash2 target prefill failed\n");
                ok = false;
            } else {
                common_speculative_process(spec, cb);
                const float * lg = llama_get_logits_ith(ctx_tgt, (int) toks.size() - 1);
                if (!lg) {
                    fprintf(stderr, "FAIL: DFlash2 target logits null\n");
                    ok = false;
                } else {
                    last_tok = (llama_token) (std::max_element(lg, lg + n_vocab) - lg);
                    common_speculative_begin(spec, 0, toks);
                }
            }
        }

        if (ok) {
            llama_tokens drafted;
            auto & dp = common_speculative_get_draft_params(spec, 0);
            dp.drafting = true;
            dp.n_max    = n_draft_step;
            dp.pos0     = nt;
            dp.id_last  = last_tok;
            dp.prompt   = &toks;
            dp.result   = &drafted;
            dp.temp     = 0.0f;

            fl.reset(); fl.enabled = true;
            common_speculative_draft(spec);
            fl.enabled = false;

            if (enable_sl != fl.saw_mtp_shortlist) {
                fprintf(stderr, "FAIL [DFlash2 draft]: saw_shortlist=%d expected=%d\n",
                        (int) fl.saw_mtp_shortlist, (int) enable_sl);
                ok = false;
            } else if (enable_sl && fl.saw_result_output) {
                fprintf(stderr, "FAIL [DFlash2 draft]: saw unexpected full result_output while shortlist active\n");
                ok = false;
            } else if (drafted.empty()) {
                fprintf(stderr, "FAIL [DFlash2 draft]: drafted sequence is empty\n");
                ok = false;
            } else {
                out_draft = drafted;
            }
        }

        common_speculative_free(spec);
        llama_free(ctx_dft);
        llama_free(ctx_tgt);
        return ok;
    };

    std::vector<llama_token> d_sl, d_ref;
    bool ok = exec_dflash2(true, d_sl) && exec_dflash2(false, d_ref);
    if (ok) {
        const size_t n_cmp = std::min(d_sl.size(), d_ref.size());
        size_t match = 0;
        for (size_t i = 0; i < n_cmp; ++i) {
            if (d_sl[i] == d_ref[i]) {
                match++;
            }
        }
        printf("  [DFlash2 parity] drafted sl=%zu ref=%zu exact_match=%zu/%zu (tok0 sl=%d ref=%d)\n",
               d_sl.size(), d_ref.size(), match, n_cmp,
               n_cmp > 0 ? d_sl[0] : -1, n_cmp > 0 ? d_ref[0] : -1);
        if (n_cmp == 0 || d_sl.size() != d_ref.size() || d_sl[0] != d_ref[0] || match * 10 < n_cmp * 7) {
            fprintf(stderr, "FAIL [DFlash2 parity]: sl=%zu ref=%zu match=%zu/%zu tok0 sl=%d ref=%d\n",
                    d_sl.size(), d_ref.size(), match, n_cmp,
                    n_cmp > 0 ? d_sl[0] : -1, n_cmp > 0 ? d_ref[0] : -1);
            ok = false;
        }
    }

    llama_model_free(m_dft);
    llama_model_free(m_tgt);
    if (ok) printf("PASS: all DFlash2 shortlist graph checks passed!\n");
    return ok ? 0 : 1;
}

int main(int argc, char ** argv) {
    llama_log_set([](ggml_log_level lvl, const char * txt, void *) {
        if (lvl >= GGML_LOG_LEVEL_ERROR) fprintf(stderr, "%s", txt);
    }, nullptr);
    llama_backend_init();

    int rc = 1;
    if (argc >= 3 && std::strcmp(argv[1], "mtp") == 0) {
        rc = run_mtp_test(argv[2]);
    } else if (argc >= 4 && std::strcmp(argv[1], "dspark") == 0) {
        rc = run_dspark_test(argv[2], argv[3]);
    } else if (argc >= 4 && std::strcmp(argv[1], "dflash2") == 0) {
        rc = run_dflash2_test(argv[2], argv[3]);
    } else {
        fprintf(stderr, "Usage:\n  %s mtp <model-with-mtp.gguf>\n  %s dspark <target.gguf> <dspark-draft.gguf>\n  %s dflash2 <target.gguf> <dflash2-draft.gguf>\n",
                argv[0], argv[0], argv[0]);
    }

    llama_backend_free();
    return rc;
}
