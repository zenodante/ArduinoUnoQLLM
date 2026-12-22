// Diagnostic for the LFM3 review. Prints comparisons, not benchmark timings.
// Build and interpret as described in docs/lfm3-v2-plan.md.
#include "lfm3/forward.hpp"
#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <stdexcept>
#include <unistd.h>

using namespace lfm3;
using Ids = std::vector<int32_t>;

static double relative(const float *test, const float *ref, size_t n) {
    double diff = 0, norm = 0;
    for (size_t i = 0; i < n; ++i) {
        double d = double(test[i]) - ref[i];
        diff += d * d;
        norm += double(ref[i]) * ref[i];
    }
    if (!(norm > 0)) throw std::runtime_error("empty reference");
    return std::sqrt(diff / norm);
}

static void compare(const char *tag, const Session &test, const Session &ref) {
    if (test.tokens() != ref.tokens()) throw std::runtime_error("different inputs");
    std::printf("%s N=%d next=%d/%d logits_rel=%.8g\n", tag, test.pos(),
                test.last_greedy_id(), ref.last_greedy_id(),
                relative(test.logits.data(), ref.logits.data(), kVocabSize));
}

int main(int argc, char **argv) {
    if (argc != 2) {
        std::fprintf(stderr, "Usage: %s MODEL.gguf\n", argv[0]);
        return 2;
    }
    ModelView model;
    model.open(argv[1]);
    Tokenizer tok;
    tok.init(model);
    Engine e;
    EngineOptions opts;
    opts.keep_full_logits = true;
    e.init(model, opts);
    ChatTurn turn;
    turn.role = "user";
    turn.content = "你好，UNO Q！";
    Ids ids = tok.encode(Tokenizer::format_chat({turn}, true, false), false);
    const int start = int(ids.size());
    for (int i = 0; ids.size() < 300; ++i) {
        auto line = tok.encode("Day " + std::to_string(i + 1) + ": the temperature in room " +
                               std::to_string(17 * i + 3) + " rose by " + std::to_string(i % 7) +
                               " degrees. 请计算温差。\n", false);
        ids.insert(ids.end(), line.begin(), line.end());
    }
    auto slice = [&](int i, int n) { return Ids(ids.begin() + i, ids.begin() + i + n); };
    SessionConfig cfg;
    cfg.max_context = 512;
    cfg.kv_precision = KvPrecision::FP16;
    Session a, b;
    a.init(model, cfg);
    b.init(model, cfg);
    e.prefill(b, slice(0, 248), {});
    for (int p : {248, 256}) {
        a.restore_snapshot(b.snapshot());
        e.prefill(a, slice(p, 8), {});
        for (int i = p; i < p + 8; ++i) e.decode_step(b, ids[i], {});
        compare("batch8/steps", a, b);
    }
    // Vary only the fourth input and inspect the first position's final ShortConv history.
    a.restore_snapshot(b.snapshot());
    auto x = slice(264, 4);
    e.prefill(a, x, {});
    x[3] = (x[3] + 1) % kVocabSize;
    e.prefill(b, x, {});
    std::printf("future_change pos=267 observed=264 conv12_rel=%.8g\n",
                relative(a.read_conv_hist(12, 264, false), b.read_conv_hist(12, 264, false), kHiddenSize));

    for (KvPrecision mode : {KvPrecision::FP32, KvPrecision::FP16, KvPrecision::GlobalQ8SwaFP16}) {
        cfg.kv_precision = mode;
        b.init(model, cfg);
        a.init(model, cfg);
        e.prefill(b, slice(0, start), {});
        int mismatch = 0, first = -1, got = -1, expected = -1;
        double worst = 0;
        for (int p = start; p < start + 64; p += 4) {
            a.restore_snapshot(b.snapshot());
            int32_t out[4];
            e.verify_staged(a, ids.data() + p, 4, {}, out);
            a.commit_stage(4, out[3]);
            for (int i = 0; i < 4; ++i) {
                int next = e.decode_step(b, ids[p + i], {});
                if (next != out[i] && ++mismatch == 1) {
                    first = p + i;
                    got = out[i];
                    expected = next;
                }
            }
            worst = std::max(worst, relative(a.read_conv_hist(12, p + 3, false),
                                           b.read_conv_hist(12, p + 3, false), kHiddenSize));
        }
        std::printf("verify4/steps mode=%s start=%d top1_diff=%d/64 first=%d next=%d/%d max_conv12_rel=%.8g\n",
                    b.kv_mode_str(), start, mismatch, first, got, expected, worst);
    }

    // Oracle proposals. Each group starts from the actual M=1 prefix.
    turn.content = "请解释嵌入式人工智能与边缘计算的区别，并列举三个应用场景。";
    auto chat = tok.encode(Tokenizer::format_chat({turn}, true, false), false);
    cfg.kv_precision = KvPrecision::FP16;
    a.init(model, cfg);
    b.init(model, cfg);
    int32_t cur = e.prefill(b, chat, {});
    int n = 0, diffs = 0;
    while (n < 32 && !tok.is_stop_token(cur)) {
        a.restore_snapshot(b.snapshot());
        int32_t inputs[4], ref[4], out[4];
        int m = 0;
        for (; m < 4 && !tok.is_stop_token(cur); ++m) {
            inputs[m] = cur;
            cur = ref[m] = e.decode_step(b, cur, {});
        }
        e.verify_staged(a, inputs, m, {}, out);
        a.discard_stage();
        for (int j = 0; j < m; ++j) {
            if (out[j] == ref[j]) continue;
            ++diffs;
            std::printf("greedy pos=%d row=%d next=%d/%d\n", int(chat.size()) + n + j, j, out[j], ref[j]);
        }
        n += m;
    }
    std::printf("greedy P=%zu top1_diff=%d/%d\n", chat.size(), diffs, n);

    cfg.kv_precision = KvPrecision::Auto;
    cfg.kv_q8_threshold = 16;
    a.init(model, cfg);
    b.init(model, cfg);
    auto prompt = slice(0, 48);
    e.prefill(a, prompt, {});
    e.prefill(b, slice(0, 16), {});
    e.prefill(b, slice(16, 32), {});
    compare("auto48/16+32", a, b);
    auto snapshot = b.snapshot();
    auto draw = b.rng()();
    b.restore_snapshot(snapshot);
    std::printf("snapshot_rng_replay=%d\n", b.rng()() == draw);

    char dir[] = "/tmp/lfm3-check.XXXXXX";
    if (!mkdtemp(dir)) throw std::runtime_error("mkdtemp");
    const std::string path = std::string(dir) + "/test.kv";
    if (!b.save_cache(model, path).ok) throw std::runtime_error("save_cache");
    for (auto mode : {KvPrecision::FP16, KvPrecision::Auto}) {
        cfg.kv_precision = mode;
        cfg.kv_q8_threshold = 64;
        Session cold, warm;
        cold.init(model, cfg);
        warm.init(model, cfg);
        warm.set_compute_signature(uint32_t(opts.backend), kComputeMathVersion);
        auto hit = warm.load_cache(model, path, &prompt, true);
        e.prefill(cold, prompt, {});
        std::printf("auto16->%s hit=%d exact=%d global_q8_warm/cold=%d/%d\n",
                    mode == KvPrecision::FP16 ? "fp16" : "auto64",
                    hit.hit, hit.exact_hit, warm.global_is_q8(), cold.global_is_q8());
        if (hit.exact_hit) {
            e.decode_step(warm, ids[48], {});
            e.decode_step(cold, ids[48], {});
            compare("warm/cold", warm, cold);
        }
    }
    std::remove(path.c_str());
    rmdir(dir);
}
