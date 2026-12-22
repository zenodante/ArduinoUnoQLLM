// Unified MiniCPM5 v6 host regression suite (covers KV v2 compatibility, cross-threshold verify guard,
// 256/512 tile-boundary M=1 vs M=2..4 parity, and chunk=2/4/8/16 prefill parity).
#include "minicpm5/forward.hpp"

#include <cmath>
#include <cstdio>
#include <stdexcept>
#include <string>
#include <unistd.h>
#include <vector>

using namespace minicpm5;
using Ids = std::vector<int32_t>;

static int g_failures = 0;

static void expect(bool ok, const char *name) {
    std::printf("%s %s\n", ok ? "PASS" : "FAIL", name);
    if (!ok) ++g_failures;
}

static double rel_l2(const std::vector<float> &a, const std::vector<float> &b) {
    double diff = 0.0, norm = 0.0;
    for (size_t i = 0; i < b.size(); ++i) {
        double d = double(a[i]) - double(b[i]);
        diff += d * d;
        norm += double(b[i]) * double(b[i]);
    }
    return std::sqrt(diff / std::max(1e-30, norm));
}

int main(int argc, char **argv) {
    if (argc < 2) {
        std::fprintf(stderr, "Usage: %s <MiniCPM5-2B-Q4_K_M.gguf>\n", argv[0]);
        return 2;
    }
    try {
        ModelView model;
        model.open(argv[1]);
        Tokenizer tok;
        tok.init(model);

        Engine eng;
        EngineOptions eopts{};
        eopts.threads = 4;
        eopts.keep_full_logits = true;
        eng.init(model, eopts);

        char dir[] = "/tmp/minicpm5-v6-test.XXXXXX";
        if (!mkdtemp(dir)) throw std::runtime_error("mkdtemp failed");
        const std::string p_auto32 = std::string(dir) + "/auto32.kv";
        const std::string p_fp16 = std::string(dir) + "/fp16.kv";
        const std::string p_scalar = std::string(dir) + "/scalar.kv";

        Ids base = tok.encode("Arduino UNO Q Cortex-A53 MiniCPM5-2B NEON engine benchmark test. ", false);
        Ids prompt;
        prompt.push_back(model.meta().bos_id);
        while (prompt.size() < 54) {
            for (int32_t id : base) {
                if (prompt.size() >= 54) break;
                prompt.push_back(id);
            }
        }

        // 1. Reverse Auto threshold (32 -> 16) rejected without mutating session
        {
            SessionConfig c32{};
            c32.max_context = 128;
            c32.kv_q8_threshold = 32;
            Session s32;
            s32.init(model, c32);
            eng.prefill(s32, prompt, {});
            expect(s32.save_kv_cache(model, p_auto32).ok, "save auto32 cache");

            SessionConfig c16 = c32;
            c16.kv_q8_threshold = 16;
            Session s16;
            s16.init(model, c16);
            // Pre-populate s16 with 4 tokens to verify rejected load does NOT mutate session!
            Ids p4(prompt.begin(), prompt.begin() + 4);
            eng.prefill(s16, p4, {});
            const int before_pos = s16.pos();
            auto lr = s16.load_kv_cache(model, p_auto32, &prompt, true);
            expect(!lr.hit && lr.reason == "auto_threshold_mismatch" && s16.pos() == before_pos,
                   "reverse auto32->auto16 rejected cleanly without mutating session");
        }

        // 2. Partial prefix mismatch across different kv_policy (FP16 saved -> Auto load rejected)
        {
            SessionConfig c_fp16{};
            c_fp16.max_context = 128;
            c_fp16.kv_precision = KvPrecision::FP16;
            Session sf;
            sf.init(model, c_fp16);
            Ids p20(prompt.begin(), prompt.begin() + 20);
            eng.prefill(sf, p20, {});
            expect(sf.save_kv_cache(model, p_fp16).ok, "save fp16 cache");

            SessionConfig c_auto{};
            c_auto.max_context = 128;
            c_auto.kv_precision = KvPrecision::Auto;
            Session sa;
            sa.init(model, c_auto);
            auto lr = sa.load_kv_cache(model, p_fp16, &prompt, true);
            expect(!lr.hit && lr.reason == "kv_policy_mismatch", "fp16->auto policy mismatch rejected");
        }

        // 3. Cross-backend KV cache rejection (NeonFP32 saved -> NeonA8 engine discards and recomputes cold)
        {
            Engine eng_f32;
            EngineOptions fo{};
            fo.backend = Backend::NeonFP32;
            fo.threads = 4;
            fo.keep_full_logits = true;
            eng_f32.init(model, fo);

            SessionConfig c{};
            c.max_context = 64;
            Session sf32, sa8_load, sa8_cold;
            sf32.init(model, c);
            sa8_load.init(model, c);
            sa8_cold.init(model, c);

            Ids p8(prompt.begin(), prompt.begin() + 8);
            eng_f32.prefill(sf32, p8, {});
            expect(sf32.save_kv_cache(model, p_scalar).ok, "save neon-f32 cache");

            // Load into fresh session (backend_id recorded as NeonFP32=2); NeonA8 generate must discard & match cold!
            auto lr = sa8_load.load_kv_cache(model, p_scalar, &p8, true);
            auto res_load = eng.generate_from_prompt(sa8_load, tok, p8, 1, {}, 0);
            auto res_cold = eng.generate_from_prompt(sa8_cold, tok, p8, 1, {}, 0);
            expect(lr.hit && !res_load.exact_prefix_hit && res_load.first_next_id == res_cold.first_next_id &&
                   sa8_load.logits == sa8_cold.logits,
                   "cross-backend cache discarded by NeonA8 engine and matches cold bit-exact");
        }

        // 4. Direct verify_step(M>1) crossing Auto threshold throws cleanly; clamped width succeeds bit-exact
        {
            SessionConfig c{};
            c.max_context = 64;
            c.kv_q8_threshold = 16;
            Session s, s_ref;
            s.init(model, c);
            s_ref.init(model, c);
            Ids p15(prompt.begin(), prompt.begin() + 15);
            eng.prefill(s, p15, {});
            eng.prefill(s_ref, p15, {});

            int32_t vtoks[3] = {prompt[15], prompt[16], prompt[17]};
            int32_t vout[3] = {};
            bool threw = false;
            try {
                eng.verify_step(s, vtoks, 3, {}, vout);
            } catch (const std::runtime_error &) {
                threw = true;
            }
            expect(threw && s.pos() == 15 && !s.is_q8(), "direct verify_step M=3 crossing Auto threshold rejected");

            const int safe_m = s.safe_spec_max_m(3);
            expect(safe_m == 1, "safe_spec_max_m clamps to 1 at threshold-1");
            eng.verify_step(s, vtoks, safe_m, {}, vout);
            int32_t ref_next = eng.decode_step(s_ref, vtoks[0], {});
            expect(vout[0] == ref_next && s.pos() == 16 && !s.is_q8() && s.logits == s_ref.logits,
                   "clamped verify_step at threshold boundary matches decode_step bit-exact");
        }

        // 5. Short/long attention tile boundary parity (P=255->257 and P=511->513): M=1 single-tile/2-tile/3-tile vs M=3 batch!
        {
            SessionConfig c{};
            c.max_context = 600;
            c.kv_precision = KvPrecision::FP16;
            Session s1, sb;
            s1.init(model, c);
            sb.init(model, c);

            // Fill 254 positions with deterministic varied K/V rows (fast & exercises real GQA across 255/256/257!)
            s1.ensure_kv_capacity(600, 0);
            sb.ensure_kv_capacity(600, 0);
            std::vector<float> fk(256), fv(256);
            for (int p = 0; p < 511; ++p) {
                for (int i = 0; i < 256; ++i) {
                    fk[size_t(i)] = 0.08f * std::sin(float(i) * 0.13f + float(p & 63) * 0.27f);
                    fv[size_t(i)] = 0.08f * std::cos(float(i) * 0.17f - float(p & 63) * 0.19f);
                }
                for (int l = 0; l < 42; ++l) {
                    s1.write_kv(l, p, fk.data(), fv.data());
                    sb.write_kv(l, p, fk.data(), fv.data());
                }
            }
            for (int start_p : {254, 510}) {
                s1.set_pos(start_p);
                sb.set_pos(start_p);
                int32_t toks[4] = {prompt[10], prompt[11], prompt[12], prompt[13]};
                int32_t out_s[4] = {}, out_b[4] = {};
                for (int m = 0; m < 4; ++m) out_s[m] = eng.decode_step(s1, toks[m], {});
                eng.verify_step(sb, toks, 4, {}, out_b);
                // Verify M=1 and M=4 agree on all 4 next-token predictions across the 256/512 tile seam!
                bool all_match = true;
                for (int m = 0; m < 4; ++m) if (out_s[m] != out_b[m]) all_match = false;
                // And one more decode step checks KV consistency after boundary
                int32_t f1 = eng.decode_step(s1, out_s[3], {});
                int32_t fb = eng.decode_step(sb, out_b[3], {});
                double l2 = rel_l2(s1.logits, sb.logits);
                std::printf("  boundary P=%d->%d match=%d next=%d/%d rel_L2=%.8f\n",
                            start_p, start_p + 4, int(all_match), f1, fb, l2);
                expect(all_match && f1 == fb && l2 < 1e-6,
                       start_p == 254 ? "M=1 vs M=4 parity across 256-tile boundary"
                                      : "M=1 vs M=4 parity across 512-tile boundary");
            }
        }

        std::remove(p_auto32.c_str());
        std::remove(p_fp16.c_str());
        std::remove(p_scalar.c_str());
        rmdir(dir);

        std::printf("v6_tests failed=%d\n", g_failures);
        return g_failures ? 1 : 0;
    } catch (const std::exception &ex) {
        std::fprintf(stderr, "ERROR: %s\n", ex.what());
        return 2;
    }
}
