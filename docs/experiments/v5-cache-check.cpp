// Host-only regression probe. Build against v4 to write a reference cache,
// then build against the candidate engine to check reuse. See minicpm5-v6-plan.md.
#include "minicpm5/forward.hpp"

#include <cmath>
#include <cstdio>
#include <stdexcept>
#include <string>
#include <vector>

using namespace minicpm5;
using Ids = std::vector<int32_t>;

static void save(const Session &s, const ModelView &model, const std::string &path) {
    auto result = s.save_kv_cache(model, path);
    if (!result.ok) throw std::runtime_error(result.error);
}

int main(int argc, char **argv) {
    if (argc != 4 || (std::string(argv[3]) != "--write-v4" && std::string(argv[3]) != "--check")) {
        std::fprintf(stderr, "Usage: %s MODEL.gguf TEMP_DIR --write-v4|--check\n", argv[0]);
        return 2;
    }
    try {
        ModelView model;
        model.open(argv[1]);
        Tokenizer tok;
        tok.init(model);
        Engine engine;
        EngineOptions opts;
        opts.keep_full_logits = true;
        engine.init(model, opts);
        const std::string dir = argv[2];
        const std::string v4_path = dir + "/v4-prefix.kv";
        const std::string auto_path = dir + "/auto16.kv";
        Ids p = tok.encode(Tokenizer::format_chat(
            {{"user", "请用中文简洁介绍一下 Arduino UNO Q 这块开发板的特点。"}}, true, false), false);
        if (p.size() != 28) throw std::runtime_error("unexpected prompt length");
        // Fix the history to the first 26 v4 greedy IDs even if a new engine changes top-1.
        p.insert(p.end(), {2834, 112839, 10139, 68, 1435, 242, 5110, 6126, 21062,
                           130046, 10139, 68, 242, 10946, 83514, 33726, 34600, 34456,
                           11728, 14417, 5585, 38, 35, 242, 2340, 31278});
        const Ids short_p(p.begin(), p.begin() + 49);
        SessionConfig cfg;
        cfg.max_context = 256;
        Session source;
        if (std::string(argv[3]) == "--write-v4") {
            source.init(model, cfg);
            const auto next = engine.prefill(source, short_p, {});
            save(source, model, v4_path);
            std::printf("v4 saved pos=%d next=%d\n", source.pos(), next);
            return 0;
        }
        int failed = 0;
        auto check = [&](const char *name, const Ids &ids, const std::string &path, bool require_hit) {
            Session cold, restored;
            cold.init(model, cfg);
            restored.init(model, cfg);
            const auto expected = engine.prefill(cold, ids, {});
            auto load = restored.load_kv_cache(model, path, &ids, true);
            if (load.reason == "not_found") throw std::runtime_error("missing reference cache");
            auto out = engine.generate_from_prompt(restored, tok, ids, 1, {}, 0);
            // Force the same suffix to expose hidden KV divergence even if top-1 agrees.
            engine.decode_step(cold, expected, {});
            engine.decode_step(restored, expected, {});
            double diff = 0.0, norm = 0.0;
            for (size_t i = 0; i < cold.logits.size(); ++i) {
                const double ref = cold.logits[i], d = restored.logits[i] - ref;
                diff += d * d;
                norm += ref * ref;
            }
            const bool ok = (!require_hit || (load.exact_hit && out.exact_prefix_hit)) &&
                out.first_next_id == expected && !cold.logits.empty() &&
                cold.logits == restored.logits && cold.tokens() == restored.tokens();
            std::printf("%s %s pos=%zu hit=%d exact=%d restored=%d cold=%d suffix_rel_L2=%.8f reason=%s\n",
                        ok ? "PASS" : "FAIL", name, ids.size(), load.hit, out.exact_prefix_hit,
                        out.first_next_id, expected, std::sqrt(diff / norm), load.reason.c_str());
            failed += !ok;
        };
        check("v4-to-current", short_p, v4_path, false);
        cfg.kv_q8_threshold = 16;
        source.init(model, cfg);
        engine.prefill(source, p, {});
        save(source, model, auto_path);
        check("auto16-to-auto16", p, auto_path, true);
        cfg.kv_q8_threshold = 32;
        check("auto16-to-auto32", p, auto_path, false);
        std::printf("failed=%d\n", failed);
        return failed ? 1 : 0;
    } catch (const std::exception &ex) {
        std::fprintf(stderr, "%s\n", ex.what());
        return 2;
    }
}
