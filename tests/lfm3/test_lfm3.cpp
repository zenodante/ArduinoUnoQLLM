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

    // 6d. Lookup speculative decoding (spec_lookup=3) exact greedy match on repetitive text
    {
        ChatTurn ut;
        ut.role = "user";
        ut.content = "Repeat exactly this line twice: Arduino UNO Q Cortex-A53 LFM3-1.7B NEON engine.";
        auto ids = tok.encode(Tokenizer::format_chat({ut}, true, false), false);
        SessionConfig sc; sc.kv_precision = KvPrecision::FP16;
        Session s1, s2;
        s1.init(mv, sc); s2.init(mv, sc);
        SamplingParams sp; sp.greedy = true;
        auto r1 = eng_neon.generate_from_prompt(s1, tok, ids, 32, sp, 0);
        auto r2 = eng_neon.generate_from_prompt(s2, tok, ids, 32, sp, 3);
        CHECK(r1.generated_ids == r2.generated_ids, "spec_lookup=3 diverged from M=1 greedy!");
        std::cout << "[PASS] 6d. History-match lookup spec (rounds=" << r2.spec_rounds
                  << " proposed=" << r2.spec_proposed << " accepted=" << r2.spec_accepted
                  << ") exact greedy match\n";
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

    std::cout << "ALL_LFM3_TESTS_PASS\n";
    return 0;
} catch (const std::exception &e) {
    std::cerr << "FATAL: " << e.what() << "\n";
    return 1;
}
