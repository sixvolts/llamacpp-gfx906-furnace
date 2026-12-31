// Model-free regression tests for furnace fork divergences from mainline llama.cpp:
//   1. Shared draft/target compute buffers (#34202) & in-place scheduler growth (#34398)
//   2. HIP H2D/D2H staged/bounce transfers (<8 MiB, 17 MiB, 136 MiB) + 2D strided transfers
//   3. Cohere2 (Command-A) chat parser (thinking, tool calls, parallel calls, JSON schema, streaming)
//   4. Qwen4-35B-A3B.jinja + qwen3-coder compact_think chat parsing
//   5. GPU DFlash2 conv 20-node fusion (vec4 & scalar, side=0/1) vs CPU reference
//   6. GPU moe-weighted-reduction scale_gather fusion with -1 skipped scale_ids & NaN unused rows (P0-2)
//   7. GPU cpy_f32_multi interleaved-view non-overlap guard (P1-9) & disjoint multi-copy
//   8. GPU q8_1_cache invalidation across in-place src1 overwrite (P1-9)
//   9. Internal op ggml_internal_saxpy on CPU & GPU

#include "chat.h"
#include "common.h"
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
#include <fstream>
#include <limits>
#include <memory>
#include <random>
#include <sstream>
#include <string>
#include <vector>

static int g_pass = 0;
static int g_fail = 0;

static void report(const char * name, bool ok, const std::string & detail = "") {
    if (ok) {
        printf("  %-58s OK\n", name);
        g_pass++;
    } else {
        fprintf(stderr, "  %-58s FAIL%s%s\n", name, detail.empty() ? "" : ": ", detail.c_str());
        g_fail++;
    }
}

static ggml_backend_dev_t find_gpu_dev() {
    for (size_t i = 0; i < ggml_backend_dev_count(); ++i) {
        ggml_backend_dev_t dev = ggml_backend_dev_get(i);
        if (ggml_backend_dev_type(dev) == GGML_BACKEND_DEVICE_TYPE_GPU) {
            return dev;
        }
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

static float max_abs_diff(const std::vector<float> & a, const std::vector<float> & b) {
    if (a.size() != b.size()) {
        return std::numeric_limits<float>::infinity();
    }
    float mx = 0.0f;
    for (size_t i = 0; i < a.size(); ++i) {
        if (!std::isfinite(a[i]) || !std::isfinite(b[i])) {
            return std::numeric_limits<float>::infinity();
        }
        mx = std::max(mx, std::fabs(a[i] - b[i]));
    }
    return mx;
}

// ----------------------------------------------------------------------------
// 1. Shared compute buffers (#34202) & in-place scheduler growth (#34398)
// ----------------------------------------------------------------------------
static bool test_sched_shared_growth(ggml_backend_t gpu, ggml_backend_t cpu, std::string & err) {
    std::vector<ggml_backend_t> backends;
    std::vector<ggml_backend_buffer_type_t> bufts;
    if (gpu) {
        backends.push_back(gpu);
        bufts.push_back(ggml_backend_get_default_buffer_type(gpu));
    }
    backends.push_back(cpu);
    bufts.push_back(ggml_backend_get_default_buffer_type(cpu));

    const size_t init_graph_size = 64;
    ggml_backend_sched_t parent = ggml_backend_sched_new(
        backends.data(), bufts.data(), (int) backends.size(), init_graph_size, false, true);
    ggml_backend_sched_t child1 = ggml_backend_sched_new_child(
        parent, backends.data(), bufts.data(), (int) backends.size(), init_graph_size, false, true);
    ggml_backend_sched_t child2 = ggml_backend_sched_new_child(
        parent, backends.data(), bufts.data(), (int) backends.size(), init_graph_size, false, true);
    if (!parent || !child1 || !child2) {
        err = "sched_new / sched_new_child returned null";
        if (child2) ggml_backend_sched_free(child2);
        if (child1) ggml_backend_sched_free(child1);
        if (parent) ggml_backend_sched_free(parent);
        return false;
    }

    auto build_scale_chain = [](ggml_context * ctx, ggml_cgraph * gf, int64_t n, int depth, ggml_tensor *& inp) {
        inp = ggml_new_tensor_1d(ctx, GGML_TYPE_F32, n);
        ggml_set_input(inp);
        ggml_tensor * cur = inp;
        for (int d = 0; d < depth; ++d) {
            cur = ggml_scale(ctx, cur, 1.01f);
        }
        ggml_set_output(cur);
        ggml_build_forward_expand(gf, cur);
        return cur;
    };

    // Part A: parent allocates small graph; child1 allocates much larger graph growing shared pool;
    //         parent and child2 must observe can_reuse == false.
    bool ok = true;
    {
        auto ctx_p = make_noalloc_ctx(16);
        ggml_cgraph * gf_p = ggml_new_graph_custom(ctx_p.get(), 64, false);
        ggml_tensor * inp_p = nullptr;
        (void) build_scale_chain(ctx_p.get(), gf_p, 1024, 3, inp_p);
        if (!ggml_backend_sched_alloc_graph(parent, gf_p)) {
            err = "parent initial alloc_graph failed";
            ok = false;
        }
        std::vector<float> x_p(1024, 2.0f);
        if (ok) {
            ggml_backend_tensor_set(inp_p, x_p.data(), 0, x_p.size() * sizeof(float));
            if (ggml_backend_sched_graph_compute(parent, gf_p) != GGML_STATUS_SUCCESS) {
                err = "parent initial compute failed";
                ok = false;
            }
        }
        if (ok && !ggml_backend_sched_can_reuse(parent)) {
            err = "parent should be reusable before child growth";
            ok = false;
        }

        // Allocate child2 on same small pool so it holds the old pool generation
        auto ctx_c2 = make_noalloc_ctx(16);
        ggml_cgraph * gf_c2 = ggml_new_graph_custom(ctx_c2.get(), 64, false);
        ggml_tensor * inp_c2 = nullptr;
        (void) build_scale_chain(ctx_c2.get(), gf_c2, 1024, 2, inp_c2);
        if (ok && !ggml_backend_sched_alloc_graph(child2, gf_c2)) {
            err = "child2 alloc_graph failed";
            ok = false;
        }

        // child1 forces a large buffer growth (16 MiB) on the shared pool
        auto ctx_c1 = make_noalloc_ctx(16);
        ggml_cgraph * gf_c1 = ggml_new_graph_custom(ctx_c1.get(), 64, false);
        ggml_tensor * inp_c1 = nullptr;
        ggml_tensor * out_c1 = build_scale_chain(ctx_c1.get(), gf_c1, 4 * 1024 * 1024, 4, inp_c1);
        if (ok && !ggml_backend_sched_alloc_graph(child1, gf_c1)) {
            err = "child1 large alloc_graph failed";
            ok = false;
        }
        if (ok && (ggml_backend_sched_can_reuse(parent) || ggml_backend_sched_can_reuse(child2))) {
            err = "parent/child2 must not report can_reuse==true after child1 grew shared pool";
            ok = false;
        }
        if (ok) {
            std::vector<float> x_c1(4 * 1024 * 1024, 1.5f);
            ggml_backend_tensor_set(inp_c1, x_c1.data(), 0, x_c1.size() * sizeof(float));
            if (ggml_backend_sched_graph_compute(child1, gf_c1) != GGML_STATUS_SUCCESS) {
                err = "child1 compute failed";
                ok = false;
            } else {
                float v0 = 0.0f;
                ggml_backend_tensor_get(out_c1, &v0, 0, sizeof(float));
                const float ref = 1.5f * 1.01f * 1.01f * 1.01f * 1.01f;
                if (std::fabs(v0 - ref) > 1e-4f) {
                    err = "child1 value mismatch";
                    ok = false;
                }
            }
        }
        // Rebuild & re-allocate parent after invalidation (fresh graph tensors, since pool realloc freed old buffers)
        if (ok) {
            ggml_backend_sched_reset(parent);
            auto ctx_p2 = make_noalloc_ctx(16);
            ggml_cgraph * gf_p2 = ggml_new_graph_custom(ctx_p2.get(), 64, false);
            ggml_tensor * inp_p2 = nullptr;
            ggml_tensor * out_p2 = build_scale_chain(ctx_p2.get(), gf_p2, 1024, 3, inp_p2);
            if (!ggml_backend_sched_alloc_graph(parent, gf_p2)) {
                err = "parent re-alloc after invalidation failed";
                ok = false;
            } else {
                ggml_backend_tensor_set(inp_p2, x_p.data(), 0, x_p.size() * sizeof(float));
                if (ggml_backend_sched_graph_compute(parent, gf_p2) != GGML_STATUS_SUCCESS) {
                    err = "parent re-compute failed";
                    ok = false;
                } else {
                    float v0 = 0.0f;
                    ggml_backend_tensor_get(out_p2, &v0, 0, sizeof(float));
                    const float ref = 2.0f * 1.01f * 1.01f * 1.01f;
                    if (std::fabs(v0 - ref) > 1e-4f) {
                        err = "parent re-compute value mismatch";
                        ok = false;
                    }
                }
            }
        }
    }

    // Part B: in-place scheduler growth (#34398) beyond init_graph_size=64 while keeping a pinned tensor backend
    if (ok) {
        ggml_backend_sched_reset(parent);
        auto ctx_g = make_noalloc_ctx(512);
        ggml_cgraph * gf_g = ggml_new_graph_custom(ctx_g.get(), 512, false);
        ggml_tensor * inp = ggml_new_tensor_1d(ctx_g.get(), GGML_TYPE_F32, 256);
        ggml_set_input(inp);
        ggml_tensor * cur = inp;
        ggml_tensor * pinned = nullptr;
        for (int k = 0; k < 180; ++k) { // > init_graph_size (64), forces hash_set + nodes_capacity growth
            cur = ggml_scale(ctx_g.get(), cur, 1.001f);
            if (k == 10) {
                pinned = cur;
            }
        }
        ggml_set_output(cur);
        ggml_build_forward_expand(gf_g, cur);

        // Pin `pinned` to CPU before growth; verify pin survives ggml_backend_sched_fit_graph()
        ggml_backend_sched_set_tensor_backend(parent, pinned, cpu);
        if (!ggml_backend_sched_alloc_graph(parent, gf_g)) {
            err = "growth graph alloc_graph failed";
            ok = false;
        } else {
            ggml_backend_t assigned = ggml_backend_sched_get_tensor_backend(parent, pinned);
            if (assigned != cpu) {
                err = "set_tensor_backend pin lost after in-place scheduler growth";
                ok = false;
            } else {
                std::vector<float> x(256, 1.0f), y(256, 0.0f);
                ggml_backend_tensor_set(inp, x.data(), 0, x.size() * sizeof(float));
                if (ggml_backend_sched_graph_compute(parent, gf_g) != GGML_STATUS_SUCCESS) {
                    err = "growth graph compute failed";
                    ok = false;
                } else {
                    ggml_backend_tensor_get(cur, y.data(), 0, y.size() * sizeof(float));
                    const float ref = std::pow(1.001f, 180.0f);
                    if (std::fabs(y[0] - ref) > 1e-3f || std::fabs(y[255] - ref) > 1e-3f) {
                        err = "growth graph numerical mismatch";
                        ok = false;
                    }
                }
            }
        }
    }

    ggml_backend_sched_synchronize(parent);
    ggml_backend_sched_synchronize(child1);
    ggml_backend_sched_synchronize(child2);
    ggml_backend_sched_free(child2);
    ggml_backend_sched_free(child1);
    ggml_backend_sched_free(parent);
    return ok;
}

// ----------------------------------------------------------------------------
// 2. HIP H2D/D2H staged (>128 MiB on V620) & bounce (17 MiB on MI50) + 2D roundtrip
// ----------------------------------------------------------------------------
static bool test_hip_transfers(ggml_backend_t gpu, ggml_backend_dev_t dev, std::string & err) {
    if (!gpu || !dev) {
        return true; // CPU-only build: skip silently
    }
    ggml_backend_buffer_type_t buft = ggml_backend_dev_buffer_type(dev);

    // Sizes hit: 1 MiB (single chunk), 17 MiB (multi-chunk MI50 bounce), 136 MiB (>128 MiB V620 staged H2D)
    for (size_t mib : { (size_t) 1, (size_t) 17, (size_t) 136 }) {
        const size_t n_u32 = (mib * 1024ull * 1024ull) / sizeof(uint32_t);
        auto ctx = make_noalloc_ctx(4);
        ggml_tensor * t = ggml_new_tensor_1d(ctx.get(), GGML_TYPE_I32, (int64_t) n_u32);
        ggml_backend_buffer_ptr buf(ggml_backend_alloc_ctx_tensors_from_buft(ctx.get(), buft));
        if (!buf) {
            err = "alloc failed for " + std::to_string(mib) + " MiB";
            return false;
        }
        std::vector<uint32_t> src(n_u32), dst(n_u32, 0u);
        for (size_t i = 0; i < n_u32; ++i) {
            src[i] = (uint32_t) ((i * 2654435761u) ^ (mib * 0x9e3779b9u));
        }
        ggml_backend_tensor_set(t, src.data(), 0, n_u32 * sizeof(uint32_t));
        ggml_backend_synchronize(gpu);
        ggml_backend_tensor_get(t, dst.data(), 0, n_u32 * sizeof(uint32_t));
        for (size_t i = 0; i < n_u32; ++i) {
            if (src[i] != dst[i]) {
                err = "mismatch at size=" + std::to_string(mib) + " MiB idx=" + std::to_string(i);
                return false;
            }
        }
    }

    // 2D strided transfer roundtrip
    {
        auto ctx = make_noalloc_ctx(4);
        const int64_t ne0 = 313, ne1 = 97;
        ggml_tensor * t = ggml_new_tensor_2d(ctx.get(), GGML_TYPE_F32, ne0, ne1);
        ggml_backend_buffer_ptr buf(ggml_backend_alloc_ctx_tensors_from_buft(ctx.get(), buft));
        if (!buf) {
            err = "2D alloc failed";
            return false;
        }
        std::vector<float> full((size_t) ne0 * ne1, -1.0f);
        ggml_backend_tensor_set(t, full.data(), 0, full.size() * sizeof(float));

        const int64_t sub0 = 127, sub1 = 41;
        std::vector<float> patch((size_t) sub0 * sub1), got((size_t) sub0 * sub1, 0.0f);
        for (size_t i = 0; i < patch.size(); ++i) {
            patch[i] = 0.25f * (float) (i % 1021);
        }
        const size_t off = (size_t) (13 * ne0 + 19) * sizeof(float);
        ggml_backend_tensor_set_2d(t, patch.data(), off, (size_t) sub0 * sizeof(float), (size_t) sub1,
                                   (size_t) ne0 * sizeof(float), (size_t) sub0 * sizeof(float));
        ggml_backend_synchronize(gpu);
        ggml_backend_tensor_get_2d(t, got.data(), off, (size_t) sub0 * sizeof(float), (size_t) sub1,
                                   (size_t) ne0 * sizeof(float), (size_t) sub0 * sizeof(float));
        if (max_abs_diff(patch, got) > 0.0f) {
            err = "2D strided transfer mismatch";
            return false;
        }
    }
    return true;
}

// ----------------------------------------------------------------------------
// 3. Cohere2 (Command-A) chat parser (thinking, tool calls, schema, streaming)
// ----------------------------------------------------------------------------
static bool test_cohere2_parser(std::string & err) {
    // Minimal Cohere2 template matching common/chat.cpp detection markers:
    //   <|START_ACTION|>, <|START_THINKING|>, tool_name
    const std::string tmpl_src =
        "{%- for message in messages -%}"
        "{%- if message['role'] == 'user' -%}<|USER_TOKEN|>{{ message['content'] }}<|END_OF_TURN_TOKEN|>{%- endif -%}"
        "{%- endfor -%}"
        "{%- if add_generation_prompt -%}"
        "{%- if tools -%}"
        "<!-- tool_name <|START_THINKING|> <|START_ACTION|> -->"
        "<|CHATBOT_TOKEN|>"
        "{%- else -%}"
        "<!-- tool_name <|START_THINKING|> <|START_ACTION|> -->"
        "<|CHATBOT_TOKEN|><|START_RESPONSE|>"
        "{%- endif -%}"
        "{%- endif -%}";

    auto tmpl = common_chat_templates_init(nullptr, tmpl_src, "", "");
    if (!tmpl) {
        err = "common_chat_templates_init failed";
        return false;
    }

    common_chat_msg user;
    user.role = "user";
    user.content = "Check weather in Paris and Rome";

    common_chat_tool tool;
    tool.name = "get_weather";
    tool.description = "Get weather";
    tool.parameters = R"({"type":"object","properties":{"city":{"type":"string"}},"required":["city"]})";

    // Case A: thinking ON + parallel tool calls (AUTO)
    {
        common_chat_templates_inputs in;
        in.messages = { user };
        in.tools = { tool };
        in.tool_choice = COMMON_CHAT_TOOL_CHOICE_AUTO;
        in.parallel_tool_calls = true;
        in.enable_thinking = true;
        in.reasoning_format = COMMON_REASONING_FORMAT_DEEPSEEK;

        auto params = common_chat_templates_apply(tmpl.get(), in);
        if (params.format != COMMON_CHAT_FORMAT_PEG_NATIVE || !params.supports_thinking) {
            err = "cohere2 template not detected as PEG_NATIVE with thinking";
            return false;
        }
        const std::string out =
            "<|START_THINKING|>Need two calls.<|END_THINKING|>"
            "<|START_ACTION|>[{\"tool_call_id\":\"0\",\"tool_name\":\"get_weather\",\"parameters\":{\"city\":\"Paris\"}},"
            "{\"tool_call_id\":\"1\",\"tool_name\":\"get_weather\",\"parameters\":{\"city\":\"Rome\"}}]<|END_ACTION|>";

        common_chat_parser_params syntax(params);
        syntax.parser = params.parser;
        auto msg = common_chat_parse(common_chat_input(out), false, syntax);
        if (msg.reasoning_content != "Need two calls." || msg.tool_calls.size() != 2 ||
            msg.tool_calls[0].name != "get_weather" || msg.tool_calls[0].id != "0" ||
            msg.tool_calls[1].id != "1") {
            err = "case A parse mismatch: reasoning='" + msg.reasoning_content + "' n_tools=" + std::to_string(msg.tool_calls.size());
            return false;
        }

        // Streaming partial parse must not throw and should progressively extract reasoning/tool calls
        auto partial = common_chat_parse(common_chat_input("<|START_THINKING|>Need two"), true, syntax);
        if (partial.reasoning_content.find("Need two") == std::string::npos) {
            err = "case A streaming partial reasoning failed";
            return false;
        }
    }

    // Case B: no tools (response_primed) + plain response
    {
        common_chat_templates_inputs in;
        in.messages = { user };
        in.enable_thinking = false;
        auto params = common_chat_templates_apply(tmpl.get(), in);
        common_chat_parser_params syntax(params);
        syntax.parser = params.parser;
        auto msg = common_chat_parse(common_chat_input("It is sunny.<|END_RESPONSE|>"), false, syntax);
        if (msg.content != "It is sunny." || !msg.tool_calls.empty()) {
            err = "case B response_primed mismatch: content='" + msg.content + "'";
            return false;
        }
    }

    // Case C: REQUIRED tool call with grammar generated
    {
        common_chat_templates_inputs in;
        in.messages = { user };
        in.tools = { tool };
        in.tool_choice = COMMON_CHAT_TOOL_CHOICE_REQUIRED;
        in.enable_thinking = false;
        auto params = common_chat_templates_apply(tmpl.get(), in);
        if (params.grammar.empty() || params.grammar_lazy) {
            err = "case C REQUIRED should produce eager grammar";
            return false;
        }
    }

    // Case D: JSON schema response_format without tools
    {
        common_chat_templates_inputs in;
        in.messages = { user };
        in.json_schema = R"({"type":"object","properties":{"ok":{"type":"boolean"}},"required":["ok"]})";
        auto params = common_chat_templates_apply(tmpl.get(), in);
        if (params.grammar.empty()) {
            err = "case D JSON schema should produce grammar";
            return false;
        }
        common_chat_parser_params syntax(params);
        syntax.parser = params.parser;
        auto msg = common_chat_parse(common_chat_input(R"({"ok":true}<|END_RESPONSE|>)"), false, syntax);
        if (msg.content != R"({"ok":true})") {
            err = "case D JSON schema content mismatch: '" + msg.content + "'";
            return false;
        }
    }

    return true;
}

// ----------------------------------------------------------------------------
// 4. Qwen4-35B-A3B.jinja + qwen3-coder compact_think check (when repo file exists)
// ----------------------------------------------------------------------------
static bool test_qwen4_template(std::string & err) {
    const char * paths[] = {
        "models/templates/Qwen4-35B-A3B.jinja",
        "../models/templates/Qwen4-35B-A3B.jinja",
        "../../models/templates/Qwen4-35B-A3B.jinja",
    };
    std::string tmpl_src;
    for (const char * p : paths) {
        std::ifstream f(p);
        if (f.good()) {
            std::ostringstream ss;
            ss << f.rdbuf();
            tmpl_src = ss.str();
            break;
        }
    }
    if (tmpl_src.empty()) {
        return true; // invoked outside repo tree: skip cleanly
    }

    auto tmpl = common_chat_templates_init(nullptr, tmpl_src, "", "");
    if (!tmpl) {
        err = "failed to load Qwen4-35B-A3B.jinja";
        return false;
    }
    common_chat_msg user;
    user.role = "user";
    user.content = "Say hello";

    common_chat_templates_inputs in;
    in.messages = { user };
    in.enable_thinking = false;
    auto params = common_chat_templates_apply(tmpl.get(), in);
    if (params.prompt.str().find("<think></think>") == std::string::npos) {
        err = "expected compact <think></think> in enable_thinking=false prompt";
        return false;
    }
    common_chat_parser_params syntax(params);
    syntax.parser = params.parser;
    auto parsed = common_chat_parse(common_chat_input("<think>quick plan</think>Hello!"), false, syntax);
    if (parsed.content.find("Hello!") == std::string::npos) {
        err = "qwen4 chat parse did not preserve response content: '" + parsed.content + "'";
        return false;
    }
    return true;
}

// ----------------------------------------------------------------------------
// Helper to run an identical GGML graph on CPU and GPU and compare outputs
// ----------------------------------------------------------------------------
template <typename BuildFn, typename InitFn>
static bool compare_gpu_vs_cpu(
        ggml_backend_t gpu, ggml_backend_t cpu,
        size_t n_tensors, float tol,
        BuildFn && build_fn, InitFn && init_fn,
        std::string & err) {
    auto run_on = [&](ggml_backend_t be, std::vector<float> & out_vec) -> bool {
        auto ctx = make_noalloc_ctx(n_tensors);
        ggml_cgraph * gf = ggml_new_graph_custom(ctx.get(), 4096, false);
        ggml_tensor * out = build_fn(ctx.get(), gf);
        ggml_backend_buffer_ptr buf(ggml_backend_alloc_ctx_tensors(ctx.get(), be));
        if (!buf) {
            err = "alloc_ctx_tensors failed";
            return false;
        }
        init_fn(ctx.get());
        if (ggml_backend_graph_compute(be, gf) != GGML_STATUS_SUCCESS) {
            err = "graph_compute failed";
            return false;
        }
        ggml_backend_synchronize(be);
        out_vec.resize((size_t) ggml_nelements(out));
        ggml_backend_tensor_get(out, out_vec.data(), 0, out_vec.size() * sizeof(float));
        return true;
    };

    std::vector<float> ref, got;
    if (!run_on(cpu, ref)) {
        err = "CPU: " + err;
        return false;
    }
    if (!gpu) {
        return true;
    }
    if (!run_on(gpu, got)) {
        err = "GPU: " + err;
        return false;
    }
    const float diff = max_abs_diff(ref, got);
    if (diff > tol) {
        err = "max_abs_diff=" + std::to_string(diff) + " > tol=" + std::to_string(tol);
        return false;
    }
    return true;
}

// ----------------------------------------------------------------------------
// 5. GPU DFlash2 conv 20-node fusion (vec4 & scalar, side=0/1)
// ----------------------------------------------------------------------------
static bool test_dflash2_conv_fusion(ggml_backend_t gpu, ggml_backend_t cpu, std::string & err) {
    struct cfg { int64_t hidden, group, block, n_blocks; int side; };
    const cfg cfgs[] = {
        { 128, 16, 4, 3, 0 }, // vec4 aligned, side 0
        { 128, 16, 4, 3, 1 }, // vec4 aligned, side 1
        { 120,  6, 4, 2, 0 }, // hidden%4==0 && group%4!=0, side 0
        {  66,  6, 3, 2, 1 }, // scalar unaligned, side 1
    };
    for (const auto & c : cfgs) {
        const int64_t n_groups = c.hidden / c.group;
        const int64_t n_tokens = c.block * c.n_blocks;
        std::mt19937 rng(42 + (uint32_t) c.hidden + (uint32_t) c.side * 17);
        std::normal_distribution<float> nd(0.0f, 0.5f);
        std::vector<float> h_data((size_t) c.hidden * n_tokens);
        std::vector<float> d_data((size_t) 4 * n_groups * n_tokens);
        std::vector<float> b_data((size_t) c.hidden * 2 * 2);
        for (float & v : h_data) v = nd(rng);
        for (float & v : d_data) v = nd(rng);
        for (float & v : b_data) v = nd(rng);

        auto build = [&](ggml_context * ctx, ggml_cgraph * gf) -> ggml_tensor * {
            ggml_tensor * hidden  = ggml_new_tensor_2d(ctx, GGML_TYPE_F32, c.hidden, n_tokens);
            ggml_tensor * dynamic = ggml_new_tensor_2d(ctx, GGML_TYPE_F32, 4 * n_groups, n_tokens);
            ggml_tensor * base    = ggml_new_tensor_3d(ctx, GGML_TYPE_F32, c.hidden, 2, 2);
            ggml_set_name(hidden,  "hidden");
            ggml_set_name(dynamic, "dynamic");
            ggml_set_name(base,    "base");

            ggml_tensor * blocks      = ggml_reshape_3d(ctx, hidden, c.hidden, c.block, c.n_blocks);
            ggml_tensor * coeffs      = ggml_reshape_4d(ctx, dynamic, n_groups, 2, 2, n_tokens);
            ggml_tensor * coeffs_side = ggml_view_3d(ctx, coeffs, n_groups, 2, n_tokens,
                                                     coeffs->nb[1], coeffs->nb[3], (size_t) c.side * coeffs->nb[2]);
            ggml_tensor * coeff_all   = ggml_cont(ctx, coeffs_side);
            coeff_all = ggml_reshape_4d(ctx, coeff_all, 1, n_groups, 2, n_tokens);
            coeff_all = ggml_repeat_4d(ctx, coeff_all, c.group, n_groups, 2, n_tokens);

            ggml_tensor * base_side = ggml_reshape_4d(ctx,
                    ggml_view_1d(ctx, base, c.hidden * 2, (size_t) c.side * base->nb[2]),
                    c.group, n_groups, 2, 1);
            ggml_tensor * weight_all = ggml_add(ctx, coeff_all, base_side);

            ggml_tensor * result = nullptr;
            for (int64_t tap = 0; tap < 2; ++tap) {
                ggml_tensor * values = blocks;
                if (tap > 0) {
                    ggml_tensor * prev = ggml_view_3d(ctx, blocks, c.hidden, c.block - tap, c.n_blocks,
                                                      blocks->nb[1], blocks->nb[2], 0);
                    values = ggml_pad_ext(ctx, prev, 0, 0, (int) tap, 0, 0, 0, 0, 0);
                }
                values = ggml_reshape_2d(ctx, values, c.hidden, n_tokens);
                ggml_tensor * weight = ggml_reshape_2d(ctx,
                        ggml_cont(ctx, ggml_view_4d(ctx, weight_all, c.group, n_groups, 1, n_tokens,
                                weight_all->nb[1], weight_all->nb[2], weight_all->nb[3], (size_t) tap * weight_all->nb[2])),
                        c.hidden, n_tokens);
                ggml_tensor * term = ggml_mul(ctx, weight, values);
                result = result ? ggml_add(ctx, result, term) : term;
            }
            ggml_build_forward_expand(gf, result);
            return result;
        };

        auto init = [&](ggml_context * ctx) {
            ggml_backend_tensor_set(ggml_get_tensor(ctx, "hidden"),  h_data.data(), 0, h_data.size() * sizeof(float));
            ggml_backend_tensor_set(ggml_get_tensor(ctx, "dynamic"), d_data.data(), 0, d_data.size() * sizeof(float));
            ggml_backend_tensor_set(ggml_get_tensor(ctx, "base"),    b_data.data(), 0, b_data.size() * sizeof(float));
        };

        if (!compare_gpu_vs_cpu(gpu, cpu, 64, 1e-4f, build, init, err)) {
            err = "dflash2_conv hidden=" + std::to_string(c.hidden) + " side=" + std::to_string(c.side) + ": " + err;
            return false;
        }
    }
    return true;
}

// ----------------------------------------------------------------------------
// 6. GPU moe-weighted-reduction scale_gather with -1 skipped ids & NaN rows (P0-2)
// ----------------------------------------------------------------------------
static bool test_moe_scale_gather_neg_ids(ggml_backend_t gpu, std::string & err) {
    if (!gpu) {
        return true;
    }
    const int64_t n_embd = 256, n_experts = 16, n_used = 4, n_tokens = 3;
    std::mt19937 rng(777);
    std::normal_distribution<float> nd(0.0f, 1.0f);

    std::vector<float> exp_data((size_t) n_embd * n_used * n_tokens);
    std::vector<float> scale_data((size_t) n_experts);
    std::vector<float> w_data((size_t) n_used * n_tokens);
    std::vector<int32_t> ids_data((size_t) n_used * n_tokens);

    for (float & v : exp_data) v = nd(rng);
    for (float & v : scale_data) v = 0.5f + 0.1f * std::fabs(nd(rng));
    for (float & v : w_data) v = 0.25f + 0.05f * nd(rng);

    // Plant -1 skipped slots (including slot 0 and an all-skipped token 2) + NaN in skipped expert rows
    ids_data = {
        -1,  2, -1,  5,  // token 0: slot 0 & 2 skipped
         3, -1,  7,  1,  // token 1: slot 1 skipped
        -1, -1, -1, -1,  // token 2: all skipped -> output must be exact 0.0f
    };
    for (int64_t t = 0; t < n_tokens; ++t) {
        for (int64_t e = 0; e < n_used; ++e) {
            if (ids_data[(size_t) (t * n_used + e)] < 0) {
                for (int64_t c = 0; c < n_embd; ++c) {
                    exp_data[(size_t) ((t * n_used + e) * n_embd + c)] = std::numeric_limits<float>::quiet_NaN();
                }
            }
        }
    }

    // Compute exact host reference (skipping sid < 0 cleanly)
    std::vector<float> ref((size_t) n_embd * n_tokens, 0.0f);
    for (int64_t t = 0; t < n_tokens; ++t) {
        for (int64_t e = 0; e < n_used; ++e) {
            const int32_t sid = ids_data[(size_t) (t * n_used + e)];
            if (sid < 0) continue;
            const float sc = scale_data[(size_t) sid];
            const float wt = w_data[(size_t) (t * n_used + e)];
            for (int64_t c = 0; c < n_embd; ++c) {
                ref[(size_t) (t * n_embd + c)] += (exp_data[(size_t) ((t * n_used + e) * n_embd + c)] * sc) * wt;
            }
        }
    }

    // Build exact moe_scale_gather pattern on GPU:
    //   REPEAT(scale) -> GET_ROWS(rep, ids) -> MUL(experts, gr) -> MUL(., weights) -> SUM(views)
    auto ctx = make_noalloc_ctx(64);
    ggml_cgraph * gf = ggml_new_graph_custom(ctx.get(), 256, false);
    ggml_tensor * experts = ggml_new_tensor_3d(ctx.get(), GGML_TYPE_F32, n_embd, n_used, n_tokens);
    ggml_tensor * scale   = ggml_new_tensor_2d(ctx.get(), GGML_TYPE_F32, 1, n_experts);
    ggml_tensor * ids     = ggml_new_tensor_2d(ctx.get(), GGML_TYPE_I32, n_used, n_tokens);
    ggml_tensor * weights = ggml_new_tensor_3d(ctx.get(), GGML_TYPE_F32, 1, n_used, n_tokens);

    ggml_tensor * rep = ggml_repeat_4d(ctx.get(), scale, 1, n_experts, n_tokens, 1);
    ggml_tensor * gr  = ggml_get_rows(ctx.get(), rep, ids);
    ggml_tensor * scaled = ggml_mul(ctx.get(), experts, gr);
    ggml_tensor * wtd    = ggml_mul(ctx.get(), scaled, weights);

    ggml_tensor * acc = ggml_view_2d(ctx.get(), wtd, n_embd, n_tokens, wtd->nb[2], 0);
    for (int64_t e = 1; e < n_used; ++e) {
        ggml_tensor * sl = ggml_view_2d(ctx.get(), wtd, n_embd, n_tokens, wtd->nb[2], (size_t) e * wtd->nb[1]);
        acc = ggml_add(ctx.get(), acc, sl);
    }
    ggml_build_forward_expand(gf, acc);

    ggml_backend_buffer_ptr buf(ggml_backend_alloc_ctx_tensors(ctx.get(), gpu));
    if (!buf) {
        err = "GPU alloc failed";
        return false;
    }
    ggml_backend_tensor_set(experts, exp_data.data(),   0, exp_data.size()   * sizeof(float));
    ggml_backend_tensor_set(scale,   scale_data.data(), 0, scale_data.size() * sizeof(float));
    ggml_backend_tensor_set(ids,     ids_data.data(),   0, ids_data.size()   * sizeof(int32_t));
    ggml_backend_tensor_set(weights, w_data.data(),     0, w_data.size()     * sizeof(float));

    if (ggml_backend_graph_compute(gpu, gf) != GGML_STATUS_SUCCESS) {
        err = "GPU graph compute failed";
        return false;
    }
    ggml_backend_synchronize(gpu);
    std::vector<float> got((size_t) n_embd * n_tokens);
    ggml_backend_tensor_get(acc, got.data(), 0, got.size() * sizeof(float));

    const float diff = max_abs_diff(ref, got);
    if (diff > 1e-4f) {
        err = "moe_scale_gather -1 mismatch: diff=" + std::to_string(diff);
        return false;
    }
    return true;
}

// ----------------------------------------------------------------------------
// 7. GPU cpy_f32_multi interleaved-view non-overlap guard (P1-9) & disjoint copy
// ----------------------------------------------------------------------------
static bool test_cpy_multi_views(ggml_backend_t gpu, ggml_backend_t cpu, std::string & err) {
    // Both src0 and src1 must be non-contiguous strided views sharing the same src_buf != dst_buf
    // so ggml_cuda_try_cpy_multi_fusion enters its multi-copy matcher & overlap guard.
    std::vector<float> base_init(8 * 16, -9.0f);
    std::vector<float> src_init(8 * 16);
    for (size_t i = 0; i < src_init.size(); ++i) {
        src_init[i] = 100.0f + (float) i;
    }

    // Subtest A: overlapping destination views ([0..4) and [2..6)) -> overlap guard MUST reject fusion
    //            and execute sequentially so columns [2..4) hold src1.
    // Subtest B: disjoint destination views ([0..4) and [4..8)) -> enters fused cpy_f32_multi kernel.
    for (size_t dst1_col : { (size_t) 2, (size_t) 4 }) {
        auto build = [dst1_col](ggml_context * ctx, ggml_cgraph * gf) -> ggml_tensor * {
            ggml_tensor * dst_buf = ggml_new_tensor_2d(ctx, GGML_TYPE_F32, 8, 16);
            ggml_tensor * src_buf = ggml_new_tensor_2d(ctx, GGML_TYPE_F32, 8, 16);
            ggml_set_name(dst_buf, "dst_buf");
            ggml_set_name(src_buf, "src_buf");

            ggml_tensor * s0 = ggml_view_2d(ctx, src_buf, 4, 16, src_buf->nb[1], 0);
            ggml_tensor * s1 = ggml_view_2d(ctx, src_buf, 4, 16, src_buf->nb[1], 4 * sizeof(float));
            ggml_tensor * d0 = ggml_view_2d(ctx, dst_buf, 4, 16, dst_buf->nb[1], 0);
            ggml_tensor * d1 = ggml_view_2d(ctx, dst_buf, 4, 16, dst_buf->nb[1], dst1_col * sizeof(float));
            ggml_tensor * c0 = ggml_cpy(ctx, s0, d0);
            ggml_tensor * c1 = ggml_cpy(ctx, s1, d1);
            ggml_build_forward_expand(gf, c0);
            ggml_build_forward_expand(gf, c1);
            ggml_tensor * out = ggml_cont(ctx, dst_buf);
            ggml_build_forward_expand(gf, out);
            return out;
        };
        auto init = [&](ggml_context * ctx) {
            ggml_backend_tensor_set(ggml_get_tensor(ctx, "dst_buf"), base_init.data(), 0, base_init.size() * sizeof(float));
            ggml_backend_tensor_set(ggml_get_tensor(ctx, "src_buf"), src_init.data(),  0, src_init.size()  * sizeof(float));
        };
        if (!compare_gpu_vs_cpu(gpu, cpu, 32, 0.0f, build, init, err)) {
            err = "dst1_col=" + std::to_string(dst1_col) + ": " + err;
            return false;
        }
    }
    return true;
}

// ----------------------------------------------------------------------------
// 8. GPU q8_1_cache invalidation across in-place src1 overwrite (P1-9)
// ----------------------------------------------------------------------------
static bool test_q8_1_cache_invalidation(ggml_backend_t gpu, ggml_backend_t cpu, std::string & err) {
    const int64_t K = 512, M = 128;
    std::mt19937 rng(99);
    std::normal_distribution<float> nd(0.0f, 0.5f);
    std::vector<float> wf((size_t) K * M), xf((size_t) K);
    for (float & v : wf) v = nd(rng);
    for (float & v : xf) v = nd(rng);

    std::vector<uint8_t> wq(ggml_row_size(GGML_TYPE_Q8_0, K) * (size_t) M);
    ggml_quantize_init(GGML_TYPE_Q8_0);
    ggml_quantize_chunk(GGML_TYPE_Q8_0, wf.data(), wq.data(), 0, M, K, nullptr);

    auto build = [&](ggml_context * ctx, ggml_cgraph * gf) -> ggml_tensor * {
        ggml_tensor * w = ggml_new_tensor_2d(ctx, GGML_TYPE_Q8_0, K, M);
        ggml_tensor * x = ggml_new_tensor_2d(ctx, GGML_TYPE_F32, K, 1);
        ggml_set_name(w, "w");
        ggml_set_name(x, "x");

        // First MMVQ populates q8_1_cache keyed by (x, x->data); in-place scale mutates x's
        // device memory; second MMVQ reuses the EXACT SAME tensor pointer `x` so it MUST hit
        // q8_1_cache invalidation (otherwise it would reuse the stale pre-scale q8_1 entry!).
        ggml_tensor * y1 = ggml_mul_mat(ctx, w, x);
        ggml_build_forward_expand(gf, y1);
        ggml_tensor * x_mut = ggml_scale_inplace(ctx, x, 3.0f);
        ggml_build_forward_expand(gf, x_mut);
        ggml_tensor * y2 = ggml_mul_mat(ctx, w, x);
        ggml_tensor * diff = ggml_sub(ctx, y2, y1); // equals 2 * y1, NOT 0!
        ggml_build_forward_expand(gf, diff);
        return diff;
    };
    auto init = [&](ggml_context * ctx) {
        ggml_backend_tensor_set(ggml_get_tensor(ctx, "w"), wq.data(), 0, wq.size());
        ggml_backend_tensor_set(ggml_get_tensor(ctx, "x"), xf.data(), 0, xf.size() * sizeof(float));
    };
    return compare_gpu_vs_cpu(gpu, cpu, 32, 0.15f, build, init, err);
}

// ----------------------------------------------------------------------------
// 9. Internal op ggml_internal_saxpy on CPU & GPU
// ----------------------------------------------------------------------------
static bool test_internal_saxpy(ggml_backend_t gpu, ggml_backend_t cpu, std::string & err) {
    const int64_t N = 1024;
    std::vector<float> a(N), b(N);
    for (int64_t i = 0; i < N; ++i) {
        a[i] = 0.01f * (float) (i - 512);
        b[i] = -0.02f * (float) (i % 97);
    }
    const float alpha = 2.5f;
    auto build = [&](ggml_context * ctx, ggml_cgraph * gf) -> ggml_tensor * {
        ggml_tensor * ta = ggml_new_tensor_1d(ctx, GGML_TYPE_F32, N);
        ggml_tensor * tb = ggml_new_tensor_1d(ctx, GGML_TYPE_F32, N);
        ggml_set_name(ta, "a");
        ggml_set_name(tb, "b");
        ggml_tensor * args[2] = { ta, tb };
        ggml_tensor * out = ggml_custom_4d(
            ctx, GGML_TYPE_F32, N, 1, 1, 1,
            args, 2, nullptr, GGML_N_TASKS_MAX, const_cast<char *>("ggml_internal_saxpy"));
        std::memcpy(&out->op_params[GGML_INTERNAL_OP_PARAMS], &alpha, sizeof(alpha));
        ggml_build_forward_expand(gf, out);
        return out;
    };
    auto init = [&](ggml_context * ctx) {
        ggml_backend_tensor_set(ggml_get_tensor(ctx, "a"), a.data(), 0, a.size() * sizeof(float));
        ggml_backend_tensor_set(ggml_get_tensor(ctx, "b"), b.data(), 0, b.size() * sizeof(float));
    };
    return compare_gpu_vs_cpu(gpu, cpu, 16, 1e-5f, build, init, err);
}

int main() {
    ggml_backend_load_all();

    ggml_backend_dev_t gpu_dev = find_gpu_dev();
    ggml_backend_t gpu = gpu_dev ? ggml_backend_dev_init(gpu_dev, nullptr) : nullptr;
    ggml_backend_t cpu = ggml_backend_init_by_type(GGML_BACKEND_DEVICE_TYPE_CPU, nullptr);
    if (!cpu) {
        fprintf(stderr, "FATAL: failed to initialize CPU backend\n");
        return 1;
    }

    printf("test-furnace-core: GPU=%s\n", gpu_dev ? ggml_backend_dev_description(gpu_dev) : "(none)");

    auto run = [](const char * name, auto fn) {
        std::string err;
        const bool ok = fn(err);
        report(name, ok, err);
    };

    run("sched shared buffers (#34202) & in-place growth (#34398)",
        [&](std::string & e) { return test_sched_shared_growth(gpu, cpu, e); });
    run("HIP H2D/D2H staged/bounce (1/17/136 MiB) & 2D strided",
        [&](std::string & e) { return test_hip_transfers(gpu, gpu_dev, e); });
    run("cohere2 chat parser (thinking/tools/schema/streaming)",
        [&](std::string & e) { return test_cohere2_parser(e); });
    run("Qwen4-35B-A3B.jinja compact_think template",
        [&](std::string & e) { return test_qwen4_template(e); });
    run("GPU DFlash2 conv 20-node fusion (vec4 & scalar)",
        [&](std::string & e) { return test_dflash2_conv_fusion(gpu, cpu, e); });
    run("GPU moe_scale_gather -1 skipped ids & NaN rows (P0-2)",
        [&](std::string & e) { return test_moe_scale_gather_neg_ids(gpu, e); });
    run("GPU cpy_f32_multi interleaved-view non-overlap (P1-9)",
        [&](std::string & e) { return test_cpy_multi_views(gpu, cpu, e); });
    run("GPU q8_1_cache in-place invalidation (P1-9)",
        [&](std::string & e) { return test_q8_1_cache_invalidation(gpu, cpu, e); });
    run("internal op ggml_internal_saxpy (CPU vs GPU)",
        [&](std::string & e) { return test_internal_saxpy(gpu, cpu, e); });

    if (gpu) ggml_backend_free(gpu);
    ggml_backend_free(cpu);

    printf("%d passed, %d failed\n", g_pass, g_fail);
    return g_fail == 0 ? 0 : 1;
}
