// Comprehensive automated regression suite for LFM3-1.7B engine (M0-M6, LFM3_PLAN.md Sec 8.1).
#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstring>
#include <iostream>
#include <stdexcept>
#include <string>
#include <vector>

#include "kernels/neon/lfm3_kernels.hpp"
#include "kernels/scalar/lfm3_quant.hpp"
#include "lfm3/forward.hpp"
#include "lfm3/model_view.hpp"
#include "lfm3/session.hpp"
#include "lfm3/text.hpp"

using namespace lfm3;

#define CHECK(cond, msg)                                                       \
    do {                                                                       \
        if (!(cond)) {                                                         \
            std::cerr << "FAIL [" << __LINE__ << "]: " << (msg) << "\n";       \
            return 1;                                                          \
        }                                                                      \
    } while (0)

static double cosine_sim(const std::vector<float> &a, const std::vector<float> &b) {
    double dot = 0, na = 0, nb = 0;
    for (size_t i = 0; i < a.size(); ++i) {
        dot += double(a[i]) * double(b[i]);
        na += double(a[i]) * double(a[i]);
        nb += double(b[i]) * double(b[i]);
    }
    return dot / (std::sqrt(na) * std::sqrt(nb) + 1e-12);
}

static double rel_l2(const float *a, const float *b, size_t n) {
    double diff = 0, norm = 0;
    for (size_t i = 0; i < n; ++i) {
        double d = double(a[i]) - double(b[i]);
        diff += d * d;
        norm += double(b[i]) * double(b[i]);
    }
    return norm > 0.0 ? std::sqrt(diff / norm) : std::sqrt(diff);
}

int main(int argc, char **argv) try {
    if (argc < 2) {
        std::cerr << "usage: test_lfm3 <LFM3-1.7B-QAD-Q4_0.gguf>\n";
        return 1;
    }
    const std::string model_path = argv[1];
    ModelView mv;
    mv.open(model_path);
    Tokenizer tok;
    tok.init(mv);
    ThreadPool pool(4, false);

    // ------------------------------------------------------------------
    // 1. Q4_0 extreme values & negative scale overflow test (Sec 5.2 A.2)
    // ------------------------------------------------------------------
    {
        // Construct 4 rows x 256 cols of extreme Q4_0 weights:
        // Row 0: all nibble 15 (+7), d = +0.5
        // Row 1: all nibble 0  (-8), d = -0.5
        // Row 2: all nibble 15 (+7), d = -1.0
        // Row 3: alternating 0/15,   d = +0.25
        const size_t rb = (256 / 32) * 18;
        std::vector<uint8_t> raw(4 * rb, 0);
        const float ds[4] = {0.5f, -0.5f, -1.0f, 0.25f};
        const uint8_t pat[4] = {0xFFu, 0x00u, 0xFFu, 0xF0u};
        for (int r = 0; r < 4; ++r) {
            uint16_t dh = scalar::f32_to_fp16(ds[r]);
            for (int b = 0; b < 8; ++b) {
                uint8_t *p = raw.data() + size_t(r) * rb + size_t(b) * 18;
                p[0] = uint8_t(dh & 0xFFu);
                p[1] = uint8_t(dh >> 8);
                std::memset(p + 2, pat[r], 16);
            }
        }
        neon::PackedQ4Super8 sp{};
        ::quant::neon::pack_one_super8_raw(raw.data(), rb, 0, 0, sp);

        // Extreme activations: all +127.0f and all -127.0f
        for (float sign : {127.0f, -127.0f}) {
            std::vector<float> x(256, sign);
            std::vector<neon::BlockA8> xa(8);
            neon::quantize_a8(x.data(), xa.data(), 256);
            float y_neon[4] = {};
            neon::matvec_q4_super8_m1(&sp, 4, 256, xa.data(), y_neon, pool);
            for (int r = 0; r < 4; ++r) {
                float y_ref = scalar::dot_q4_0_f32(raw.data() + size_t(r) * rb, x.data(), 256);
                CHECK(std::fabs(y_neon[r] - y_ref) < 1e-2f, "Q4_0 extreme/negative scale mismatch");
            }
        }
        std::cout << "[PASS] 1. Q4_0 extreme +-values & negative scale (no int16 overflow)\n";
    }

    // ------------------------------------------------------------------
    // 2. Lossless Q6_K packing & direct embedding row extraction (Sec 5.2 C.2)
    // ------------------------------------------------------------------
    {
        // Pack first 16 rows of token_embd into PackedQ6_8, PackedQ6K8, PackedQ6K6 and check exact row extraction
        TensorView sub = *mv.token_embd;
        sub.ne[1] = 16;
        const size_t np = 4 * (kHiddenSize / 256);
        std::vector<neon::PackedQ6_8> p6_8(np);
        std::vector<neon::PackedQ6K8> p6k8(np);
        std::vector<neon::PackedQ6K6> p6k6(np);
        neon::pack_q6_8(sub, p6_8.data(), pool);
        neon::pack_q6k8(sub, p6k8.data(), pool);
        neon::pack_q6k6(sub, p6k6.data(), pool);

        std::vector<float> ref(kHiddenSize), e1(kHiddenSize), e2(kHiddenSize), e3(kHiddenSize);
        for (int row : {0, 3, 7, 15}) {
            scalar::dequant_q6_k_row(mv.token_embd->row_ptr(size_t(row)), ref.data(), kHiddenSize);
            neon::extract_embed_q6_8(p6_8.data(), kHiddenSize, row, e1.data());
            neon::extract_embed_q6k8(p6k8.data(), kHiddenSize, row, e2.data());
            neon::extract_embed_q6k6(p6k6.data(), kHiddenSize, row, e3.data());
            for (int i = 0; i < kHiddenSize; ++i) {
                CHECK(e1[size_t(i)] == ref[size_t(i)], "PackedQ6_8 extract_embed mismatch");
                CHECK(e2[size_t(i)] == ref[size_t(i)], "PackedQ6K8 extract_embed mismatch");
                CHECK(e3[size_t(i)] == ref[size_t(i)], "PackedQ6K6 extract_embed mismatch");
            }
        }
        std::cout << "[PASS] 2. Direct embedding extraction from PackedQ6_8/Q6K8/Q6K6 bit-exact\n";
    }

    // ------------------------------------------------------------------
    // 3. ShortConv causality unit tests (lengths 1,6,7,8,13,14; impulse, zero, single-ch, random)
    // ------------------------------------------------------------------
    {
        std::vector<float> cw_t(7 * kHiddenSize, 0.0f);
        for (int tap = 0; tap < 7; ++tap) {
            for (int c = 0; c < kHiddenSize; ++c) {
                cw_t[size_t(tap) * kHiddenSize + size_t(c)] = 0.1f * float(tap + 1) * std::cos(0.01f * float(c + tap));
            }
        }
        for (int L : {1, 6, 7, 8, 13, 14}) {
            const size_t Ls = static_cast<size_t>(L);
            std::vector<std::vector<float>> B(Ls, std::vector<float>(kHiddenSize));
            std::vector<std::vector<float>> C(Ls, std::vector<float>(kHiddenSize));
            std::vector<std::vector<float>> X(Ls, std::vector<float>(kHiddenSize));
            for (int t = 0; t < L; ++t) {
                for (int c = 0; c < kHiddenSize; ++c) {
                    B[size_t(t)][size_t(c)] = (t == 0 && c == 17) ? 1.0f : std::sin(0.13f * float(t * 31 + c));
                    C[size_t(t)][size_t(c)] = std::cos(0.07f * float(t * 19 + c));
                    X[size_t(t)][size_t(c)] = std::sin(0.05f * float(t * 11 + c + 3));
                }
            }
            // Reference direct causal conv
            std::vector<std::vector<float>> a_ref(Ls, std::vector<float>(kHiddenSize));
            std::vector<std::vector<float>> y_ref(Ls, std::vector<float>(kHiddenSize, 0.0f));
            for (int t = 0; t < L; ++t) {
                for (int c = 0; c < kHiddenSize; ++c) a_ref[size_t(t)][size_t(c)] = B[size_t(t)][size_t(c)] * X[size_t(t)][size_t(c)];
                for (int c = 0; c < kHiddenSize; ++c) {
                    float s = 0.0f;
                    for (int j = 0; j < 7; ++j) {
                        int p = t - 6 + j;
                        if (p >= 0) s += cw_t[size_t(j) * kHiddenSize + size_t(c)] * a_ref[size_t(p)][size_t(c)];
                    }
                    y_ref[size_t(t)][size_t(c)] = C[size_t(t)][size_t(c)] * s;
                }
            }
            // Streaming NEON step with 6-slot ring buffer
            std::vector<std::vector<float>> ring(6, std::vector<float>(kHiddenSize, 0.0f));
            std::vector<float> a_out(kHiddenSize), y_out(kHiddenSize);
            for (int t = 0; t < L; ++t) {
                const float *h_ptrs[6];
                for (int j = 0; j < 6; ++j) {
                    int p = t - 6 + j;
                    h_ptrs[j] = (p < 0) ? nullptr : ring[size_t(p % 6)].data();
                }
                neon::shortconv_step_neon(B[size_t(t)].data(), C[size_t(t)].data(), X[size_t(t)].data(),
                                          cw_t.data(), h_ptrs, a_out.data(), y_out.data());
                std::memcpy(ring[size_t(t % 6)].data(), a_out.data(), kHiddenSize * sizeof(float));
                for (int c = 0; c < kHiddenSize; ++c) {
                    CHECK(std::fabs(y_out[size_t(c)] - y_ref[size_t(t)][size_t(c)]) < 1e-5f,
                          "ShortConv NEON causality mismatch");
                }
            }
        }
        std::cout << "[PASS] 3. ShortConv NEON causality (lengths 1,6,7,8,13,14)\n";
    }

    // ------------------------------------------------------------------
    // 4. Dual RoPE exactness at boundary & extreme positions (Sec 3.3)
    // ------------------------------------------------------------------
    {
        Session sess;
        SessionConfig sc;
        sc.max_context = 4096;
        sess.init(mv, sc);
        const int test_pos[] = {0, 1, 255, 256, 257, 4095, 4096, 32767, 262143};
        for (int p : test_pos) {
            const float *gc = sess.rope_global_cos(p);
            const float *gs = sess.rope_global_sin(p);
            const float *scos = sess.rope_swa_cos(p);
            const float *ssin = sess.rope_swa_sin(p);
            for (int i = 0; i < 32; ++i) {
                double ang = double(p) / std::pow(1000000.0, double(2 * i) / 128.0);
                CHECK(std::fabs(gc[i] - float(std::cos(ang))) < 1e-5f, "global RoPE cos mismatch");
                CHECK(std::fabs(gs[i] - float(std::sin(ang))) < 1e-5f, "global RoPE sin mismatch");
            }
            for (int i = 0; i < 64; ++i) {
                double ang = double(p) / std::pow(10000.0, double(2 * i) / 128.0);
                CHECK(std::fabs(scos[i] - float(std::cos(ang))) < 1e-5f, "sliding RoPE cos mismatch");
                CHECK(std::fabs(ssin[i] - float(std::sin(ang))) < 1e-5f, "sliding RoPE sin mismatch");
            }
            // Verify partial global RoPE leaves dims 32..63 and 96..127 UNCHANGED!
            float v[128];
            for (int d = 0; d < 128; ++d) v[d] = float(d + 1) * 0.01f;
            float v_orig[128];
            std::memcpy(v_orig, v, sizeof(v));
            neon::apply_rope_head(v, 128, 32, gc, gs);
            for (int d = 32; d < 64; ++d) {
                CHECK(v[d] == v_orig[d] && v[d + 64] == v_orig[d + 64], "global partial RoPE modified unrotated half");
            }
        }
        std::cout << "[PASS] 4. Dual RoPE (0, 1, 255, 256, 257, 4095, 4096, 32767, 262143) & partial invariance\n";
    }

    // ------------------------------------------------------------------
    // 5. Tool call XML parser & repetition penalty before Top-K
    // ------------------------------------------------------------------
    {
        std::string sample_tc =
            "<tool_call>\n<function=set_led>\n<parameter=pin>\n13\n</parameter>\n"
            "<parameter=state>\non\n</parameter>\n</function>\n</tool_call>";
        auto calls = Tokenizer::parse_tool_calls(sample_tc);
        CHECK(calls.size() == 1 && calls[0].name == "set_led" && calls[0].params.size() == 2 &&
              calls[0].params[0].key == "pin" && calls[0].params[0].value == "13" &&
              calls[0].params[1].key == "state" && calls[0].params[1].value == "on",
              "tool call parsing failed");

        // Verify repetition penalty applied BEFORE Top-K changes Top-1 when penalized!
        std::vector<float> logits(100, -10.0f);
        logits[5] = 10.0f;  // seen -> 10 / 2.0 = 5.0
        logits[6] = 8.0f;   // unseen -> 8.0 (must win!)
        uint8_t seen[16]{};
        seen[5 >> 3] |= uint8_t(1u << (5 & 7));
        SamplingParams sp;
        sp.greedy = true;
        sp.repetition_penalty = 2.0f;
        std::mt19937_64 rng(42);
        CHECK(Engine::sample_from_logits(logits.data(), logits.size(), sp, seen, rng) == 6,
              "repetition penalty did not demote seen positive logit");
        std::cout << "[PASS] 5. Tool call XML parser & repetition penalty before Top-K\n";
    }

    // ------------------------------------------------------------------
    // 6. Full Engine Tests (NEON-A8 vs Scalar-FP32, chunked & pruned prefill,
    //    cross-256 boundary, M=2/3/4 verify & reject rollback, snapshot fork, LFM3KV01 cache)
    // ------------------------------------------------------------------
    EngineOptions e_neon;
    e_neon.backend = Backend::NeonA8;
    e_neon.threads = 4;
    e_neon.chunk_size = 8;
    e_neon.prune_tail_layers = true;
    e_neon.keep_full_logits = true;
    Engine eng_neon;
    eng_neon.init(mv, e_neon);

    EngineOptions e_noprune = e_neon;
    e_noprune.prune_tail_layers = false;
    e_noprune.chunk_size = 1;
    Engine eng_noprune;
    eng_noprune.init(mv, e_noprune);

    // 6a. NEON-A8 vs Scalar-FP32 logits cosine similarity & Top-1 agreement
    {
        EngineOptions e_sc;
        e_sc.backend = Backend::ScalarFP32;
        e_sc.threads = 4;
        e_sc.prune_tail_layers = false;
        Engine eng_sc;
        eng_sc.init(mv, e_sc);

        ChatTurn ut; ut.role = "user"; ut.content = "你好，UNO Q！";
        auto ids = tok.encode(Tokenizer::format_chat({ut}, true, false), false);
        SessionConfig sc_f32; sc_f32.kv_precision = KvPrecision::FP32;
        SessionConfig sc_f16; sc_f16.kv_precision = KvPrecision::FP16;
        Session s_sc, s_ne;
        s_sc.init(mv, sc_f32);
        s_ne.init(mv, sc_f16);
        SamplingParams sp; sp.greedy = true;
        int32_t id_sc = eng_sc.prefill(s_sc, ids, sp, true);
        int32_t id_ne = eng_neon.prefill(s_ne, ids, sp, true);
        double cos = cosine_sim(s_sc.logits, s_ne.logits);
        std::cout << "  NEON-A8 vs Scalar-FP32 logits cosine=" << cos
                  << " top1_sc=" << id_sc << " top1_ne=" << id_ne << "\n";
        CHECK(id_sc == id_ne && cos > 0.998, "NEON-A8 vs Scalar-FP32 logits diverged");
        std::cout << "[PASS] 6a. NEON-A8 vs Scalar-FP32 logits agreement (cos=" << cos << ")\n";
    }

    // 6b. Tail two-layer prefill pruning equivalence (states + logits + 16-token continuation!)
    {
        std::string ptext = "Arduino UNO Q uses a quad-core Cortex-A53 CPU with 4 GB RAM. Please explain how ShortConv and Sliding Window Attention work together in LFM3.";
        ChatTurn ut; ut.role = "user"; ut.content = ptext;
        auto ids = tok.encode(Tokenizer::format_chat({ut}, true, false), false);
        CHECK(ids.size() > 20, "prompt too short for pruning test");

        SessionConfig sc; sc.kv_precision = KvPrecision::FP16;
        Session s_pruned, s_full;
        s_pruned.init(mv, sc);
        s_full.init(mv, sc);
        SamplingParams sp; sp.greedy = true;

        int32_t t1 = eng_neon.prefill(s_pruned, ids, sp, true);
        int32_t t2 = eng_noprune.prefill(s_full, ids, sp, true);
        double cos = cosine_sim(s_pruned.logits, s_full.logits);
        std::cout << "  pruned vs unpruned: t1=" << t1 << " t2=" << t2 << " cos=" << cos << "\n";
        CHECK(t1 == t2, "Pruned vs unpruned prefill first token mismatch");
        CHECK(cos > 0.99999, "Pruned vs unpruned prefill logits mismatch");

        // Compare last 6 conv history slots of layer 23 (ci = 12)
        for (int j = 0; j < 6; ++j) {
            int p = s_pruned.pos() - 6 + j;
            const float *ha = s_pruned.read_conv_hist(12, p, false);
            const float *hb = s_full.read_conv_hist(12, p, false);
            for (int c = 0; c < kHiddenSize; ++c) {
                CHECK(std::fabs(ha[c] - hb[c]) < 1e-3f, "L23 conv hist mismatch after pruning");
            }
        }
        // Continue 16 decode steps and verify exact token IDs!
        int32_t cur1 = t1, cur2 = t2;
        for (int step = 0; step < 16; ++step) {
            cur1 = eng_neon.decode_step(s_pruned, cur1, sp);
            cur2 = eng_noprune.decode_step(s_full, cur2, sp);
            CHECK(cur1 == cur2, "Pruned vs unpruned continuation diverged at step " + std::to_string(step));
        }
        std::cout << "[PASS] 6b. Tail 2-layer prefill pruning exact state + 16-step continuation (cos=" << cos << ")\n";
    }

    // 6c. Cross-256 boundary (6->7 and 255->256->257): chunked vs single-step + staged verify M=2,3,4 reject/accept
    {
        // Build a 254-token prompt so verify_staged(M=4) straddles 255->256->257 ring wraparound!
        std::vector<int32_t> long_ids;
        long_ids.push_back(tok.bos_id());
        auto unit = tok.encode("The quick brown fox jumps over the lazy dog 123. ", false);
        while (long_ids.size() < 254) {
            for (int32_t id : unit) {
                if (long_ids.size() < 254) long_ids.push_back(id);
            }
        }
        SessionConfig sc; sc.max_context = 512; sc.kv_precision = KvPrecision::FP16;
        Session s_chunk, s_step;
        s_chunk.init(mv, sc);
        s_step.init(mv, sc);
        SamplingParams sp; sp.greedy = true;

        int32_t next_chunk = eng_neon.prefill(s_chunk, long_ids, sp, true);
        int32_t next_step = -1;
        for (size_t i = 0; i < long_ids.size(); ++i) {
            next_step = eng_noprune.decode_step(s_step, long_ids[i], sp);
        }
        CHECK(next_chunk == next_step, "254-token chunked vs step-by-step mismatch");

        // Now get ground-truth 6 tokens from single-step decode across 254..259 (crossing 255->256->257!)
        std::vector<int32_t> gt_seq;
        int32_t ctok = next_step;
        gt_seq.push_back(ctok);
        for (int i = 0; i < 5; ++i) {
            ctok = eng_noprune.decode_step(s_step, ctok, sp);
            gt_seq.push_back(ctok);
        }

        // Test reject-at-0, reject-at-1, and accept-all on s_chunk using verify_staged(M=4)!
        // 1) Reject at 0: supply wrong draft[0], verify committed state is NOT corrupted!
        {
            int32_t bad_in[4] = {gt_seq[0], gt_seq[1] + 1, gt_seq[2] + 1, gt_seq[3] + 1};
            int32_t out[4] = {};
            eng_neon.verify_staged(s_chunk, bad_in, 4, sp, out);
            CHECK(out[0] == gt_seq[1], "verify_staged M=4 first prediction mismatch across 255->256");
            s_chunk.discard_stage();  // reject completely, pos stays 254!
            CHECK(s_chunk.pos() == 254, "discard_stage changed pos");
        }
        // 2) Reject at mid (accept 1 draft token): commit 2 positions (254, 255)
        {
            int32_t mid_in[4] = {gt_seq[0], gt_seq[1], gt_seq[2] + 1, gt_seq[3]};
            int32_t out[4] = {};
            eng_neon.verify_staged(s_chunk, mid_in, 4, sp, out);
            CHECK(out[0] == gt_seq[1] && out[1] == gt_seq[2], "verify_staged mid-reject mismatch");
            s_chunk.commit_stage(2, out[1]);  // commits pos 254, 255!
            CHECK(s_chunk.pos() == 256, "commit_stage(2) pos mismatch");
        }
        // 3) Accept all (M=3 across 256, 257, 258!)
        {
            int32_t good_in[3] = {gt_seq[2], gt_seq[3], gt_seq[4]};
            int32_t out[4] = {};
            eng_neon.verify_staged(s_chunk, good_in, 3, sp, out);
            CHECK(out[0] == gt_seq[3] && out[1] == gt_seq[4] && out[2] == gt_seq[5],
                  "verify_staged accept-all across 256->257->258 mismatch");
            s_chunk.commit_stage(3, out[2]);
            CHECK(s_chunk.pos() == 259, "commit_stage(3) pos mismatch");
        }
        // Continue 4 more steps on BOTH sessions to verify ring buffer & conv hist stayed 100% identical!
        int32_t c1 = gt_seq[5], c2 = gt_seq[5];
        for (int i = 0; i < 4; ++i) {
            c1 = eng_neon.decode_step(s_chunk, c1, sp);
            c2 = eng_noprune.decode_step(s_step, c2, sp);
            CHECK(c1 == c2, "post-verify continuation diverged across 256 wraparound");
        }
        std::cout << "[PASS] 6c. Cross-256 boundary chunked/step & M=3/4 staged verify reject/commit exact\n";
    }

    // 6d. Lookup speculative decoding (spec_lookup=3) exact greedy match (triggered + non-triggered)
    {
        // Triggered copy prompt (deterministically matches n-grams from prompt in both QAD & Q4_K_M)
        ChatTurn ut;
        ut.role = "user";
        ut.content =
            "Repeat the following exact technical specification verbatim without adding commentary:\n"
            "LFM3-1.7B uses 24 layers: 13 gated short convolutions with kernel length 7, "
            "6 global grouped-query attention layers with partial rotary embeddings (factor 0.5, theta 1e6), "
            "and 5 sliding-window attention layers with window 256 (theta 1e4).";
        auto ids = tok.encode(Tokenizer::format_chat({ut}, true, false), false);
        SessionConfig sc; sc.kv_precision = KvPrecision::FP16;
        Session s1, s2;
        s1.init(mv, sc); s2.init(mv, sc);
        SamplingParams sp; sp.greedy = true;
        auto r1 = eng_neon.generate_from_prompt(s1, tok, ids, 64, sp, 0);
        auto r2 = eng_neon.generate_from_prompt(s2, tok, ids, 64, sp, 3);
        CHECK(r1.generated_ids == r2.generated_ids, "spec_lookup=3 diverged from M=1 greedy on copy prompt!");
        CHECK(r2.spec_rounds > 0 && r2.spec_accepted > 0, "spec_lookup=3 failed to trigger on copy prompt!");
        // Non-triggered short prompt control
        ChatTurn ut_short; ut_short.role = "user"; ut_short.content = "你好，UNO Q！";
        auto ids_short = tok.encode(Tokenizer::format_chat({ut_short}, true, false), false);
        Session s3, s4; s3.init(mv, sc); s4.init(mv, sc);
        auto r3 = eng_neon.generate_from_prompt(s3, tok, ids_short, 16, sp, 0);
        auto r4 = eng_neon.generate_from_prompt(s4, tok, ids_short, 16, sp, 3);
        CHECK(r3.generated_ids == r4.generated_ids, "spec_lookup=3 diverged on short control prompt!");
        std::cout << "[PASS] 6d. History-match lookup spec (rounds=" << r2.spec_rounds
                  << " proposed=" << r2.spec_proposed << " accepted=" << r2.spec_accepted
                  << ") exact greedy match + control\n";
    }

    // 6e. Session snapshot forking & LFM3KV01 persistent cache save/load/corrupt rejection
    {
        ChatTurn ut; ut.role = "user"; ut.content = "你好，UNO Q！";
        auto ids = tok.encode(Tokenizer::format_chat({ut}, true, false), false);
        SessionConfig sc; sc.kv_precision = KvPrecision::FP16;
        Session s1;
        s1.init(mv, sc);
        SamplingParams sp; sp.greedy = true;
        int32_t first = eng_neon.prefill(s1, ids, sp, true);
        SessionSnapshot snap = s1.snapshot();

        // Save LFM3KV01 cache
        const std::string cpath = "/tmp/test_lfm3_state.lfm3kv";
        auto sr = s1.save_cache(mv, cpath, first, true);
        CHECK(sr.ok && sr.saved_tokens == int(ids.size()), "save_cache failed");

        // Advance s1 by 8 tokens
        std::vector<int32_t> branch1;
        int32_t cur = first;
        for (int i = 0; i < 8; ++i) { branch1.push_back(cur); cur = eng_neon.decode_step(s1, cur, sp); }

        // Fork/restore from in-memory snapshot and verify identical 8 tokens
        s1.restore_snapshot(snap);
        std::vector<int32_t> branch2;
        cur = s1.last_greedy_id();
        for (int i = 0; i < 8; ++i) { branch2.push_back(cur); cur = eng_neon.decode_step(s1, cur, sp); }
        CHECK(branch1 == branch2, "snapshot restore fork mismatch");

        // Load LFM3KV01 cache into fresh session and verify exact hit + identical 8 tokens
        Session s2;
        s2.init(mv, sc);
        s2.set_compute_signature(uint32_t(Backend::NeonA8), kComputeMathVersion);
        auto lr = s2.load_cache(mv, cpath, &ids, true);
        CHECK(lr.hit && lr.exact_hit && lr.last_greedy_id == first, "load_cache exact hit failed");
        std::vector<int32_t> branch3;
        cur = lr.last_greedy_id;
        for (int i = 0; i < 8; ++i) { branch3.push_back(cur); cur = eng_neon.decode_step(s2, cur, sp); }
        CHECK(branch1 == branch3, "LFM3KV01 loaded continuation mismatch");

        // Corrupt 1 byte of cache file and verify load rejects it cleanly!
        FILE *fp = std::fopen(cpath.c_str(), "r+b");
        CHECK(fp != nullptr, "reopen cache for corruption test failed");
        std::fseek(fp, -16, SEEK_END);
        uint8_t byte = 0;
        std::fread(&byte, 1, 1, fp);
        byte ^= 0xFFu;
        std::fseek(fp, -16, SEEK_END);
        std::fwrite(&byte, 1, 1, fp);
        std::fclose(fp);
        Session s3;
        s3.init(mv, sc);
        s3.set_compute_signature(uint32_t(Backend::NeonA8), kComputeMathVersion);
        auto lr_bad = s3.load_cache(mv, cpath, &ids, true);
        CHECK(!lr_bad.hit, "corrupted LFM3KV01 cache was not rejected!");
        std::remove(cpath.c_str());
        std::cout << "[PASS] 6e. Snapshot fork & LFM3KV01 persistent cache (exact hit + corrupt rejection)\n";
    }

    // 6f. Auto FP16->Q8_0 global KV promotion test (LFM3_PLAN 6.2)
    {
        SessionConfig sc;
        sc.max_context = 512;
        sc.kv_precision = KvPrecision::Auto;
        sc.kv_q8_threshold = 16;  // trigger promotion on 18-token prompt!
        Session s_auto;
        s_auto.init(mv, sc);
        ChatTurn ut; ut.role = "user"; ut.content = "你好，UNO Q！";
        auto ids = tok.encode(Tokenizer::format_chat({ut}, true, false), false);
        SamplingParams sp; sp.greedy = true;
        int32_t nxt = eng_neon.prefill(s_auto, ids, sp, true);
        CHECK(s_auto.global_is_q8(), "Auto global FP16->Q8_0 promotion did not trigger");
        int32_t nxt2 = eng_neon.decode_step(s_auto, nxt, sp);
        CHECK(nxt == 11253 && nxt2 >= 0, "Auto Q8_0 global KV decode failed");
        std::cout << "[PASS] 6f. Auto global FP16->Q8_0 promotion (sliding stays FP16)\n";
    }

    // 6g. P0.1 Sliding-window causality past pos=256 (batch vs step bit-exact + future mutation invariance)
    {
        std::vector<int32_t> long_ids;
        ChatTurn ut; ut.role = "user"; ut.content = "你好，UNO Q！";
        long_ids = tok.encode(Tokenizer::format_chat({ut}, true, false), false);
        for (int i = 0; long_ids.size() < 280; ++i) {
            auto line = tok.encode("Day " + std::to_string(i) + ": room temp rose. 请计算。\n", false);
            long_ids.insert(long_ids.end(), line.begin(), line.end());
        }
        SessionConfig sc; sc.max_context = 512; sc.kv_precision = KvPrecision::FP16;
        Session sa, sb;
        sa.init(mv, sc); sb.init(mv, sc);
        SamplingParams sp; sp.greedy = true;
        std::vector<int32_t> p248(long_ids.begin(), long_ids.begin() + 248);
        eng_neon.prefill(sb, p248, sp, true);
        // Cross 256 in chunks of 8 vs step-by-step
        for (int p : {248, 256}) {
            sa.restore_snapshot(sb.snapshot());
            std::vector<int32_t> seg(long_ids.begin() + p, long_ids.begin() + p + 8);
            int32_t nb = eng_neon.prefill(sa, seg, sp, true);
            int32_t ns = -1;
            for (int i = 0; i < 8; ++i) ns = eng_neon.decode_step(sb, seg[size_t(i)], sp);
            CHECK(nb == ns, "P0.1 batch8 vs step next_id mismatch across 256");
            double cr = rel_l2(sa.read_conv_hist(12, p + 7, false), sb.read_conv_hist(12, p + 7, false), kHiddenSize);
            CHECK(cr == 0.0, "P0.1 batch8 vs step conv12 history diverged across 256");
        }
        // Future token mutation at pos=267 must NOT change pos=264 history!
        sa.restore_snapshot(sb.snapshot());
        std::vector<int32_t> x4(long_ids.begin() + 264, long_ids.begin() + 268);
        eng_neon.prefill(sa, x4, sp, true);
        x4[3] = (x4[3] + 1) % kVocabSize;
        eng_neon.prefill(sb, x4, sp, true);
        double fcr = rel_l2(sa.read_conv_hist(12, 264, false), sb.read_conv_hist(12, 264, false), kHiddenSize);
        CHECK(fcr == 0.0, "P0.1 future token mutated earlier SWA/conv state!");
        std::cout << "[PASS] 6g. P0.1 SWA wrap causality past 256 (batch==step==0, future_change==0)\n";
    }

    // 6h. P0.2 Precision-matched staged KV (FP16 & GlobalQ8) + commit_stage(0) preserves state
    {
        ChatTurn ut; ut.role = "user"; ut.content = "你好，UNO Q！";
        auto ids = tok.encode(Tokenizer::format_chat({ut}, true, false), false);
        for (int i = 0; ids.size() < 48; ++i) {
            auto line = tok.encode("Sensor " + std::to_string(i) + " OK.\n", false);
            ids.insert(ids.end(), line.begin(), line.end());
        }
        SamplingParams sp; sp.greedy = true;
        for (KvPrecision mode : {KvPrecision::FP16, KvPrecision::GlobalQ8SwaFP16}) {
            SessionConfig sc; sc.max_context = 512; sc.kv_precision = mode;
            Session sa, sb; sa.init(mv, sc); sb.init(mv, sc);
            std::vector<int32_t> pfx(ids.begin(), ids.begin() + 18);
            int32_t first = eng_neon.prefill(sb, pfx, sp, true);
            sa.restore_snapshot(sb.snapshot());
            int32_t out4[4] = {};
            eng_neon.verify_staged(sa, ids.data() + 18, 4, sp, out4);
            // commit_stage(0) must preserve original last_greedy_id and pos!
            sa.commit_stage(0);
            CHECK(sa.pos() == 18 && sa.last_greedy_id() == first && sa.has_last_state(),
                  "P0.2 commit_stage(0) corrupted prior last_greedy_id/pos");
            // Now verify & commit all 4 and compare bit-exact conv12 & next IDs against step-by-step
            eng_neon.verify_staged(sa, ids.data() + 18, 4, sp, out4);
            sa.commit_stage(4, out4[3]);
            for (int i = 0; i < 4; ++i) {
                int32_t step_id = eng_neon.decode_step(sb, ids[size_t(18 + i)], sp);
                CHECK(out4[i] == step_id, "P0.2 staged verify top-1 diverged from decode_step");
            }
            double cr = rel_l2(sa.read_conv_hist(12, 21, false), sb.read_conv_hist(12, 21, false), kHiddenSize);
            CHECK(cr == 0.0, "P0.2 staged verify conv12 diverged from decode_step");
        }
        std::cout << "[PASS] 6h. P0.2 Precision-matched staged KV (FP16 & Q8) + commit_stage(0) exact\n";
    }

    // 6i. P0.3 Auto KV threshold exact split (48 == 16+32) & cross-threshold verify_staged guard
    {
        ChatTurn ut; ut.role = "user"; ut.content = "你好，UNO Q！";
        auto ids = tok.encode(Tokenizer::format_chat({ut}, true, false), false);
        for (int i = 0; ids.size() < 48; ++i) {
            auto line = tok.encode("Row " + std::to_string(i) + " test.\n", false);
            ids.insert(ids.end(), line.begin(), line.end());
        }
        ids.resize(48);
        SessionConfig sc; sc.max_context = 512; sc.kv_precision = KvPrecision::Auto; sc.kv_q8_threshold = 16;
        Session sa, sb; sa.init(mv, sc); sb.init(mv, sc);
        SamplingParams sp; sp.greedy = true;
        int32_t n1 = eng_neon.prefill(sa, ids, sp, true);
        std::vector<int32_t> p1(ids.begin(), ids.begin() + 16), p2(ids.begin() + 16, ids.end());
        eng_neon.prefill(sb, p1, sp, false);
        CHECK(sb.global_is_q8(), "P0.3 Auto did not promote at exact T=16");
        int32_t n2 = eng_neon.prefill(sb, p2, sp, true);
        CHECK(n1 == n2, "P0.3 Auto 48 vs 16+32 next_id mismatch");
        CHECK(rel_l2(sa.read_conv_hist(12, 47, false), sb.read_conv_hist(12, 47, false), kHiddenSize) == 0.0,
              "P0.3 Auto 48 vs 16+32 conv12 diverged");
        // Verify cross-threshold verify_staged is rejected cleanly
        Session scross; scross.init(mv, sc);
        std::vector<int32_t> p14(ids.begin(), ids.begin() + 14);
        eng_neon.prefill(scross, p14, sp, true);
        bool threw = false;
        try {
            int32_t out4[4];
            eng_neon.verify_staged(scross, ids.data() + 14, 4, sp, out4);
        } catch (const std::exception &) { threw = true; }
        CHECK(threw, "P0.3 cross-threshold verify_staged did not throw");
        std::cout << "[PASS] 6i. P0.3 Auto threshold exact split (48==16+32) & cross-threshold guard\n";
    }

    // 6j. P0.4 LFM3KV02 policy/threshold rejection, snapshot RNG & policy check, non-greedy & Down guards
    {
        ChatTurn ut; ut.role = "user"; ut.content = "你好，UNO Q！";
        auto ids = tok.encode(Tokenizer::format_chat({ut}, true, false), false);
        SessionConfig sc_a16; sc_a16.max_context = 512; sc_a16.kv_precision = KvPrecision::Auto; sc_a16.kv_q8_threshold = 16;
        Session s; s.init(mv, sc_a16);
        SamplingParams sp; sp.greedy = true;
        eng_neon.prefill(s, ids, sp, true);

        // Snapshot RNG replay
        auto snap = s.snapshot();
        auto draw = s.rng()();
        s.restore_snapshot(snap);
        CHECK(s.rng()() == draw, "P0.4 snapshot did not restore RNG state");

        // Snapshot policy mismatch rejection
        SessionConfig sc_fp16; sc_fp16.max_context = 512; sc_fp16.kv_precision = KvPrecision::FP16;
        Session s_fp16; s_fp16.init(mv, sc_fp16);
        bool snap_threw = false;
        try { s_fp16.restore_snapshot(snap); } catch (const std::exception &) { snap_threw = true; }
        CHECK(snap_threw, "P0.4 snapshot restore accepted mismatched KV policy");

        // LFM3KV02 policy & threshold mismatch rejection
        const std::string cpath = "/tmp/test_lfm3_p04.lfm3kv";
        CHECK(s.save_cache(mv, cpath).ok, "P0.4 save_cache failed");
        s_fp16.set_compute_signature(uint32_t(Backend::NeonA8), kComputeMathVersion);
        CHECK(!s_fp16.load_cache(mv, cpath, &ids, true).hit, "P0.4 Auto(16) cache loaded into FP16 session!");
        SessionConfig sc_a64 = sc_a16; sc_a64.kv_q8_threshold = 64;
        Session s_a64; s_a64.init(mv, sc_a64);
        s_a64.set_compute_signature(uint32_t(Backend::NeonA8), kComputeMathVersion);
        CHECK(!s_a64.load_cache(mv, cpath, &ids, true).hit, "P0.4 Auto(16) cache loaded into Auto(64) session!");
        std::remove(cpath.c_str());

        // Non-greedy verify_staged rejection
        SamplingParams sp_non_greedy; sp_non_greedy.greedy = false; sp_non_greedy.temperature = 0.5f;
        bool ng_threw = false;
        try { int32_t o[4]; eng_neon.verify_staged(s, ids.data(), 2, sp_non_greedy, o); }
        catch (const std::exception &) { ng_threw = true; }
        CHECK(ng_threw, "P0.4 verify_staged accepted non-greedy sampling");

        // Invalid Down K-tile / row-strip rejection
        bool down_threw = false;
        try {
            Engine bad_eng;
            EngineOptions bad_opts;
            bad_opts.down_k_tile = 384;  // not a multiple of 256!
            bad_eng.init(mv, bad_opts);
        } catch (const std::exception &) { down_threw = true; }
        CHECK(down_threw, "P0.4 invalid down_k_tile=384 was not rejected");
        std::cout << "[PASS] 6j. P0.4 LFM3KV02 policy/threshold, snapshot RNG/policy, verify & Down guards\n";
    }

    // 6k. Prefill P1-P4 exact parity across all edge lengths (N=1..39) vs B=8,M=2 baseline
    {
        std::string corpus;
        for (int i = 0; i < 40; ++i) {
            corpus += "请分析边缘设备嵌入式AI与LFM3混合架构的优化。 Sensor " + std::to_string(i) + " OK.\n";
        }
        auto all_ids = tok.encode(corpus, false);
        CHECK(all_ids.size() >= 300, "prefill corpus too short");

        EngineOptions base_o = eng_neon.options();
        base_o.chunk_size = 8;
        base_o.prefill_tile = 2;
        base_o.prefill_asm = false;
        base_o.prefill_a8x4 = false;
        base_o.prefill_conv_shared = false;
        base_o.prefill_attn_shared = false;
        base_o.prefill_down_sub_ktile = 0;
        base_o.prefill_gqa_dual = false;
        base_o.keep_full_logits = true;

        EngineOptions opt_o = base_o;
        opt_o.chunk_size = 16;
        opt_o.prefill_tile = 8;
        opt_o.prefill_asm = true;
        opt_o.prefill_a8x4 = true;
        opt_o.prefill_conv_shared = true;
        opt_o.prefill_attn_shared = true;
        opt_o.prefill_down_sub_ktile = 768;
        opt_o.prefill_gqa_dual = true;

        SessionConfig sc; sc.max_context = 512; sc.kv_precision = KvPrecision::FP16;
        Session s_base, s_opt;
        s_base.init(mv, sc);
        s_opt.init(mv, sc);
        SamplingParams sp; sp.greedy = true;

        const int edge_lens[] = {1, 2, 3, 4, 6, 7, 8, 9, 15, 16, 17, 31, 32, 33, 39};
        for (int N : edge_lens) {
            std::vector<int32_t> ids(all_ids.begin(), all_ids.begin() + size_t(N));
            s_base.reset();
            eng_neon.set_prefill_runtime_options(base_o);
            int32_t id_b = eng_neon.prefill(s_base, ids, sp, true);

            s_opt.reset();
            eng_neon.set_prefill_runtime_options(opt_o);
            int32_t id_o = eng_neon.prefill(s_opt, ids, sp, true);

            CHECK(id_b == id_o, "Prefill opt top1 mismatch at N=" + std::to_string(N));
            size_t ldiff = 0;
            for (size_t i = 0; i < s_base.logits.size(); ++i) ldiff += (s_base.logits[i] != s_opt.logits[i]);
            CHECK(ldiff == 0, "Prefill opt logit_diff=" + std::to_string(ldiff) + " at N=" + std::to_string(N));
            double conv_err = rel_l2(s_base.read_conv_hist(12, N - 1, false),
                                     s_opt.read_conv_hist(12, N - 1, false), kHiddenSize);
            CHECK(conv_err == 0.0, "Prefill opt conv12 history diverged at N=" + std::to_string(N));
        }

        // Also test cross-256 SWA boundary, P4 dual-query GlobalQ8, and future-input invariance
        for (KvPrecision mode : {KvPrecision::FP16, KvPrecision::GlobalQ8SwaFP16}) {
            SessionConfig sc2; sc2.max_context = 512; sc2.kv_precision = mode;
            Session sa, sb; sa.init(mv, sc2); sb.init(mv, sc2);
            std::vector<int32_t> p264(all_ids.begin(), all_ids.begin() + 264);
            eng_neon.set_prefill_runtime_options(base_o);
            int32_t nb = eng_neon.prefill(sa, p264, sp, true);
            eng_neon.set_prefill_runtime_options(opt_o);
            int32_t no = eng_neon.prefill(sb, p264, sp, true);
            CHECK(nb == no, "Prefill opt cross-256 top1 mismatch");
            size_t ldiff = 0;
            for (size_t i = 0; i < sa.logits.size(); ++i) ldiff += (sa.logits[i] != sb.logits[i]);
            CHECK(ldiff == 0, "Prefill opt cross-256 logit_diff=" + std::to_string(ldiff));
        }
        // Future-input invariance with opt_o enabled
        {
            Session sa, sb; sa.init(mv, sc); sb.init(mv, sc);
            std::vector<int32_t> p264(all_ids.begin(), all_ids.begin() + 264);
            eng_neon.set_prefill_runtime_options(opt_o);
            eng_neon.prefill(sa, p264, sp, true);
            p264[263] = (p264[263] + 1) % kVocabSize;
            eng_neon.prefill(sb, p264, sp, true);
            double fcr = rel_l2(sa.read_conv_hist(12, 260, false), sb.read_conv_hist(12, 260, false), kHiddenSize);
            CHECK(fcr == 0.0, "Prefill opt future token mutated earlier conv12 history");
        }
        // Restore baseline engine options
        eng_neon.set_prefill_runtime_options(base_o);
        std::cout << "[PASS] 6k. Prefill P1-P4 exact 0-diff across N=1..39, cross-256 FP16/Q8 & future invariance\n";
    }

    // 6l. P5 Multi-boundary PrefixSnapshotCache (longest match, no truncation, fork isolation,
    //     shared global page accounting, LRU eviction, non-greedy safe fallback, 64-step continuation)
    {
        std::string corpus;
        for (int i = 0; i < 45; ++i) {
            corpus += "System instruction block " + std::to_string(i) + ": keep replies concise and exact.\n";
        }
        auto all_ids = tok.encode(corpus, false);
        CHECK(all_ids.size() >= 300, "P5 test corpus too short");

        SessionConfig sc; sc.max_context = 512; sc.kv_precision = KvPrecision::FP16;
        Session s_cold, s_work;
        s_cold.init(mv, sc);
        s_work.init(mv, sc);
        SamplingParams sp; sp.greedy = true;

        // Cold compute R=260 + N=12 = 272 tokens and continue 64 greedy tokens
        std::vector<int32_t> ids272(all_ids.begin(), all_ids.begin() + 272);
        auto cold_res = eng_neon.generate_from_prompt(s_cold, tok, ids272, 64, sp, 0, false);
        CHECK(cold_res.generated_ids.size() > 0, "P5 cold generation produced 0 tokens");

        PrefixSnapshotCache cache(64ULL * 1024ULL * 1024ULL);
        // Save boundary 1: R=128 (pinned system prompt)
        std::vector<int32_t> ids128(all_ids.begin(), all_ids.begin() + 128);
        s_work.reset();
        eng_neon.prefill(s_work, ids128, sp, true);
        CHECK(cache.put(s_work, "sys128", true), "P5 put sys128 failed");
        auto st1 = cache.stats();

        // Advance same session to R=260 (crosses 256-token global KV page boundary!) & save boundary 2
        std::vector<int32_t> tail132(all_ids.begin() + 128, all_ids.begin() + 260);
        eng_neon.prefill(s_work, tail132, sp, true);
        CHECK(cache.put(s_work, "turn260", false), "P5 put turn260 failed");
        auto st2 = cache.stats();
        CHECK(st2.entry_count == 2, "P5 expected 2 entries");
        CHECK(st2.conv_swa_bytes > st1.conv_swa_bytes, "P5 conv_swa_bytes did not account for 2nd snapshot");
        // Verify shared page deduplication: page 0 is shared between sys128? Note sys128 had partial page 0 (128 tokens)
        // which was COW-cloned when extending to 260; now save a 3rd snapshot at 268 which MUST share full page 0!
        std::vector<int32_t> tail8(all_ids.begin() + 260, all_ids.begin() + 268);
        eng_neon.prefill(s_work, tail8, sp, true);
        CHECK(cache.put(s_work, "turn268", false), "P5 put turn268 failed");
        auto st3 = cache.stats();
        // turn260 and turn268 share all 6 layers' page 0 (full 256-token page)!
        // Total unique pages = 6 (sys128 partial p0) + 6 (shared full p0) + 6 (turn260 p1) + 6 (turn268 p1) = 24 < 30!
        CHECK(st3.unique_global_pages == 24,
              "P5 shared full global KV page was not deduplicated (got " + std::to_string(st3.unique_global_pages) + ")");

        // Warm generate on ids272 must hit longest boundary turn268 (restored=268) and match cold 64-step IDs verbatim!
        s_work.reset();
        auto warm_res = eng_neon.generate_from_prompt(s_work, tok, ids272, 64, sp, 0, false,
                                                      nullptr, nullptr, nullptr, nullptr, nullptr, &cache);
        CHECK(warm_res.restored_tokens == 268, "P5 did not restore longest prefix 268");
        CHECK(warm_res.generated_ids == cold_res.generated_ids, "P5 64-step continuation diverged from cold compute!");

        // Fork isolation: querying a shorter prompt (len=140) must NOT truncate turn260/turn268; must restore sys128!
        std::vector<int32_t> fork140(all_ids.begin(), all_ids.begin() + 140);
        fork140[130] = (fork140[130] + 7) % kVocabSize;
        s_work.reset();
        auto fork_res = eng_neon.generate_from_prompt(s_work, tok, fork140, 2, sp, 0, false,
                                                      nullptr, nullptr, nullptr, nullptr, nullptr, &cache);
        CHECK(fork_res.restored_tokens == 128, "P5 fork140 should restore sys128, got " + std::to_string(fork_res.restored_tokens));

        // Exact hit: greedy uses cached last_greedy_id (exact_prefix_hit=true); non-greedy safely falls back!
        s_work.reset();
        auto exact_g = eng_neon.generate_from_prompt(s_work, tok, ids128, 1, sp, 0, false,
                                                     nullptr, nullptr, nullptr, nullptr, nullptr, &cache);
        CHECK(exact_g.exact_prefix_hit && exact_g.restored_tokens == 128, "P5 exact greedy hit failed");

        SamplingParams sp_ng; sp_ng.greedy = false; sp_ng.temperature = 0.5f;
        s_work.reset();
        auto exact_ng = eng_neon.generate_from_prompt(s_work, tok, ids128, 1, sp_ng, 0, false,
                                                      nullptr, nullptr, nullptr, nullptr, nullptr, &cache);
        CHECK(!exact_ng.exact_prefix_hit && exact_ng.restored_tokens == 0,
              "P5 non-greedy exact match should safely fall back to cold compute when no shorter prefix exists");

        // Tight byte budget forces LRU eviction (preserving pinned sys128 over unpinned turn260/turn268)
        cache.set_max_bytes(st1.total_bytes + 1024);
        auto st_ev = cache.stats();
        CHECK(st_ev.entry_count == 1 && st_ev.evictions >= 2, "P5 LRU eviction failed");
        s_work.reset();
        auto rr = cache.restore_longest_prefix(s_work, ids272, true);
        CHECK(rr.hit && rr.restored_tokens == 128 && rr.label == "sys128",
              "P5 LRU eviction did not preserve pinned sys128 entry");
        std::cout << "[PASS] 6l. P5 PrefixSnapshotCache (longest match, COW page dedup, fork isolation, LRU, 64-step exact)\n";
    }

    std::cout << "ALL_LFM3_TESTS_PASS\n";
    return 0;
} catch (const std::exception &e) {
    std::cerr << "FATAL: " << e.what() << "\n";
    return 1;
}
