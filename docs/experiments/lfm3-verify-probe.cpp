// Fixed-prefix diagnostic for docs/lfm3-v2-plan.md. Emits raw per-round CSV.
// No drafting, streaming, cache I/O, or snapshot restore in measured intervals.
#include "lfm3/forward.hpp"
#include <chrono>
#include <cstdio>
#include <stdexcept>
#include <string>

using namespace lfm3;
using Clock = std::chrono::steady_clock;

static double elapsed(Clock::time_point start) {
    return std::chrono::duration<double, std::milli>(Clock::now() - start).count();
}

// Keep the reference prefix immutable, but avoid billing a partial-page COW
// to each M=1 step or commit. New pages at P=256n still allocate normally.
static void rewind_prefix(Session &s, const SessionSnapshot &base) {
    auto copy = base;
    if (base.pos % kKvPageSize) {
        for (auto &pages : copy.global_pages) {
            pages.back() = std::make_shared<GlobalKvPage>(*pages.back());
        }
    }
    s.restore_snapshot(copy);
}

int main(int argc, char **argv) try {
    if (argc != 6) {
        std::fprintf(stderr, "Usage: %s MODEL.gguf P REPEATS fp16|q8 q6_8|q6k8\n", argv[0]);
        return 2;
    }
    ModelView model;
    model.open(argv[1]);
    const int p = std::stoi(argv[2]), repeats = std::stoi(argv[3]);
    if (p < 1 || p > int(model.meta().context_length) - 4 || repeats < 1)
        throw std::runtime_error("invalid prefix length or repeats");
    SessionConfig cfg;
    cfg.max_context = p + 4;
    if (std::string(argv[4]) == "fp16") cfg.kv_precision = KvPrecision::FP16;
    else if (std::string(argv[4]) == "q8") cfg.kv_precision = KvPrecision::GlobalQ8SwaFP16;
    else throw std::runtime_error("invalid KV mode");
    EngineOptions opts;
    opts.threads = 4;
    opts.pin_threads = true;
    if (std::string(argv[5]) == "q6_8") opts.head_layout = HeadLayout::PackedQ6_8;
    else if (std::string(argv[5]) == "q6k8") opts.head_layout = HeadLayout::PackedQ6K8;
    else throw std::runtime_error("invalid head layout");
    Engine engine;
    engine.init(model, opts);
    Session s;
    s.init(model, cfg);
    Tokenizer tok;
    tok.init(model);
    std::vector<int32_t> ids{tok.bos_id()};
    for (int i = 0; int(ids.size()) < p; ++i) {
        auto line = tok.encode("The sensor reported " + std::to_string(i) + " degrees. 请汇总读数。\n", false);
        ids.insert(ids.end(), line.begin(), line.end());
    }
    ids.resize(p);
    int32_t next = engine.prefill(s, ids, {});
    const auto base = s.snapshot();
    int32_t inputs[4], ref[4];
    for (int i = 0; i < 4; ++i) {
        inputs[i] = next;
        next = ref[i] = engine.decode_step(s, next, {});
    }
    std::fprintf(stderr, "threads=4 pinned=%d P=%d kv=%s head=%s\n",
                 engine.pinned_ok_count(), p, s.kv_mode_str(), argv[5]);
    std::puts("p,kv,head,trial,case,m,eval_ms,commit_ms,ffn_ms,conv_ms,proj_ms,head_ms,other_ms,top1_diff");
    // Rotate five cases. Case zero forces the greedy head's fast dispatch.
    for (int trial = -1; trial < repeats; ++trial) {
        for (int j = 0; j < 5; ++j) {
            const int which = (j + trial + 5) % 5;
            const int m = which == 0 ? 1 : which;
            rewind_prefix(s, base);
            StepTiming profile{};
            SamplingParams sp;
            if (which == 0) sp.repetition_penalty = 1.0f;
            int32_t out[4];
            auto begin = Clock::now();
            if (m == 1) out[0] = engine.decode_step(s, inputs[0], sp, &profile);
            else engine.verify_staged(s, inputs, m, sp, out, &profile);
            double eval_ms = elapsed(begin), commit_ms = 0;
            if (m > 1) {
                begin = Clock::now();
                s.commit_stage(m, out[m - 1]);
                commit_ms = elapsed(begin);
            }
            int diff = 0;
            for (int i = 0; i < m; ++i) diff += out[i] != ref[i];
            if (s.pos() != p + m) throw std::runtime_error("unexpected committed length");
            if (trial < 0) continue;
            std::printf("%d,%s,%s,%d,%s,%d,%.5f,%.5f,%.5f,%.5f,%.5f,%.5f,%.5f,%d\n",
                        p, argv[4], argv[5], trial, which == 0 ? "rep1" : m == 1 ? "default" : "verify",
                        m, eval_ms, commit_ms, profile.ffn_ms, profile.conv_proj_ms,
                        profile.attn_proj_ms, profile.lm_head_ms, profile.other_ms, diff);
        }
    }
} catch (const std::exception &ex) {
    std::fprintf(stderr, "%s\n", ex.what());
    return 1;
}
