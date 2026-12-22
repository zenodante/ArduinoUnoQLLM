// Standalone MiniCPM5 v4 audit. Run on the host with a local Q4_K_M GGUF.
// --replay also generates nine greedy traces. Costs are estimates from
// bench/results/minicpm5/unoq_v4_final.log, not host or device timings.
#include "minicpm5/forward.hpp"
#include <algorithm>
#include <array>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <stdexcept>
#include <string>
#include <vector>
#include <unistd.h>

using namespace minicpm5;
using Ids = std::vector<int32_t>;
static const char *repeat_prompt =
    "Repeat this line exactly 10 times: Arduino UNO Q Cortex-A53 MiniCPM5-2B NEON engine.";
static int failures = 0;

static void check(bool ok, const char *name) {
    std::printf("%s %s\n", ok ? "PASS" : "FAIL", name);
    if (!ok) ++failures;
}

static Ids chat(Tokenizer &tok, const std::string &prompt) {
    return tok.encode(Tokenizer::format_chat({{"user", prompt}}, true, false), false);
}

static void compare(const char *name, const Session &a, const Session &b) {
    double diff = 0, norm = 0;
    for (size_t i = 0; i < b.logits.size(); ++i) {
        const double v = a.logits[i], w = b.logits[i];
        diff += (v - w) * (v - w);
        norm += w * w;
    }
    std::printf("  %s/%s top1=%d/%d relative_L2=%.7f\n",
                a.kv_mode_str(), b.kv_mode_str(), a.last_greedy_id(), b.last_greedy_id(),
                std::sqrt(diff / std::max(1e-30, norm)));
    check(a.is_q8() == b.is_q8() && a.pos() == b.pos() && a.tokens() == b.tokens() &&
          a.last_greedy_id() == b.last_greedy_id() && a.logits == b.logits, name);
}

static void state_tests(ModelView &model, Tokenizer &tok, Engine &e) {
    SessionConfig cfg;
    cfg.max_context = 128;
    cfg.kv_q8_threshold = 16;
    Session a, b;
    a.init(model, cfg);
    b.init(model, cfg);
    const auto ids = tok.encode("Arduino UNO Q 的 CPU 是什么？请用中文简答。What is in 4 GB of memory? Can you explain how this works?", false);
    if (ids.size() < 23) throw std::runtime_error("unexpected tokenization");
    auto first = [&](int n) { return Ids(ids.begin(), ids.begin() + n); };
    auto prepare = [&](Session &s, int n) { return e.generate_from_prompt(s, tok, first(n), 0, {}, 0); };

    prepare(a, 23);
    for (int i = 0; i < 23; ++i) e.decode_step(b, ids[i], {});
    compare("B16 vs single across promotion", a, b);
    prepare(a, 12);
    b.reset();
    prepare(b, 12);
    compare("rewind below Q8 threshold vs cold", a, b);

    char dir[] = "/tmp/minicpm5-v4-check.XXXXXX";
    if (!mkdtemp(dir)) throw std::runtime_error("mkdtemp failed");
    const std::string path = std::string(dir) + "/prefix.kv";
    b.reset();
    prepare(b, 8);
    if (!b.save_kv_cache(model, path).ok) throw std::runtime_error("save failed");
    a.reset();
    auto goal = first(23);
    auto load = a.load_kv_cache(model, path, &goal, true);
    std::remove(path.c_str());
    rmdir(dir);
    if (!load.hit || load.restored_tokens != 8) throw std::runtime_error("expected 8 restored tokens");
    prepare(a, 23);
    b.reset();
    prepare(b, 23);
    compare("FP16 cache + suffix across threshold vs cold", a, b);

    a.reset();
    b.reset();
    prepare(a, 8);
    e.prefill(a, Ids{ids[8]}, {}, false);
    auto hit = prepare(a, 9);
    auto cold = prepare(b, 9);
    std::printf("  exact=%d next=%d cold=%d\n", int(hit.exact_prefix_hit), hit.first_next_id, cold.first_next_id);
    check(hit.first_next_id == cold.first_next_id, "KV-only append + exact reuse");

    auto p = chat(tok, repeat_prompt);
    if (p.size() != 40) throw std::runtime_error("expected 40-token fixture");
    for (int cap : {46, 47, 48, 74}) {
        cfg.max_context = cap;
        cfg.kv_q8_threshold = cap == 74 ? 46 : 128;
        a.init(model, cfg);
        b.init(model, cfg);
        auto plain = e.generate_from_prompt(a, tok, p, 16, {}, 0);
        auto spec = e.generate_from_prompt(b, tok, p, 16, {}, 3);
        std::printf("  cap=%d emitted=%d/%d KV=%d/%d accepted=%d/%d\n", cap, plain.generated_tokens,
                    spec.generated_tokens, a.pos(), b.pos(), spec.spec_accepted, spec.spec_proposed);
        check(plain.generated_ids == spec.generated_ids && a.tokens() == b.tokens() &&
              a.last_greedy_id() == b.last_greedy_id() && a.promoted_at_pos() == b.promoted_at_pos() &&
              (cap != 74 || (spec.spec_accepted > 0 && a.promoted_at_pos() == 46)),
              cap == 74 ? "lookup across promotion" : "lookup at context limit");
    }
}

// dp[i] is the cost of emitting visible positions i..end, after i-1 was emitted.
// The oracle sees the true suffix but may only shorten the existing proposal.
struct Cost { double ms = 0; int proposed = 0, accepted = 0, rounds = 0; };
static Cost replay(const Ids &p, const Ids &out, int k, bool oracle) {
    constexpr double milliseconds[] = {0, 216.63, 348.46, 511.28, 633.65};
    const int n = int(out.size());
    if (n < 2) return {};
    std::vector<Cost> dp(n + 1);
    LookupDraft lookup{k, 3, 8};
    for (int i = n - 1; i >= 1; --i) {
        Ids h = p;
        h.insert(h.end(), out.begin(), out.begin() + i - 1);
        int32_t draft[3]{};
        int count = std::min(n - i - 1, lookup.propose(h, out[i - 1], draft));
        for (int c = count; c >= (oracle ? 0 : count); --c) {
            int a = 0;
            while (a < c && draft[a] == out[i + a]) ++a;
            Cost r = dp[i + a + 1];
            r.ms += milliseconds[c + 1];
            r.proposed += c;
            r.accepted += a;
            r.rounds += (c > 0);
            if (c == count || r.ms < dp[i].ms) dp[i] = r;
        }
    }
    return dp[1];
}

static void replay_tests(ModelView &model, Tokenizer &tok, Engine &e) {
    std::vector<std::string> prompts{
        "Arduino UNO Q 有哪些适合家庭使用的功能？",
        "为什么冬天玻璃窗上会结水珠？请用小学生能听懂的话解释。",
        "Explain edge AI on low power ARM boards in three short bullet points.",
        "What are two simple ways to keep a basil plant healthy indoors?",
        "Write a concise C function to compute CRC32.",
        "Write a Python function to merge two sorted arrays.",
        "Return a JSON object for a temperature sensor with id, unit, min_c, max_c and active.",
        "把红色、绿色、蓝色三个颜色及其 RGB 值输出为 JSON 数组。",
        repeat_prompt
    };
    SessionConfig cfg;
    cfg.max_context = 512;
    Session sess;
    sess.init(model, cfg);
    std::array<Cost, 5> totals{};
    int count = 0;
    for (size_t i = 0; i < prompts.size(); ++i) {
        sess.reset();
        auto p = chat(tok, prompts[i]);
        auto out = e.generate_from_prompt(sess, tok, p, 64, {}, 0).generated_ids;
        const int d = std::max(0, int(out.size()) - 1);
        const bool repeat = i == prompts.size() - 1;
        if (!repeat) count += d;
        std::printf("test %zu D=%d", i + 1, d);
        for (int j = 0; j < 5; ++j) {
            auto r = replay(p, out, std::min(j, 3), j == 4);
            std::printf("  %d/%d %.3f", r.accepted, r.proposed, r.ms ? 1000.0 * d / r.ms : 0.0);
            if (repeat) continue;
            totals[j].ms += r.ms;
            totals[j].proposed += r.proposed;
            totals[j].accepted += r.accepted;
            totals[j].rounds += r.rounds;
        }
        std::puts("");
    }
    for (int j = 0; j < 5; ++j) {
        const auto &r = totals[j];
        std::printf("ordinary D=%d k=%d oracle=%d accepted=%d/%d spec_rounds=%d modeled_tok_s=%.3f\n",
                    count, std::min(j, 3), int(j == 4), r.accepted, r.proposed,
                    r.rounds, count * 1000.0 / r.ms);
    }
}

int main(int argc, char **argv) {
    if (argc < 2 || argc > 3 || (argc == 3 && std::string(argv[2]) != "--replay")) {
        std::fprintf(stderr, "Usage: %s MODEL.gguf [--replay]\n", argv[0]);
        return 2;
    }
    std::setbuf(stdout, nullptr);
    try {
        ModelView model;
        model.open(argv[1]);
        Tokenizer tok;
        tok.init(model);
        Engine e;
        EngineOptions opts;
        opts.keep_full_logits = true;
        e.init(model, opts);
        state_tests(model, tok, e);
        if (argc == 3) replay_tests(model, tok, e);
        std::printf("failed=%d\n", failures);
        return failures ? 1 : 0;
    } catch (const std::exception &ex) {
        std::fprintf(stderr, "%s\n", ex.what());
        return 2;
    }
}
