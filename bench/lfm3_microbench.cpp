// Real-layer LFM3-1.7B NEON microbenchmark (M0/M4, LFM3_PLAN.md Sections 5.2 & 8.2).
// Benchmarks exact real tensors from LFM3-1.7B-QAD-Q4_0.gguf or LFM3-1.7B-Q4_K_M.gguf:
//   2048->7680 (FFN Gate+Up), 7680->2048 (FFN Down), 2048->6144 (ShortConv in_proj),
//   2048->2048 (ShortConv out / Q / O), 2048->512 (K / V), 2048->128000 (Tied Q6_K LM head).
// Covers 1T/4T, M=1/2/3/4, Q4_0 raw vs PackedQ4_4 vs PackedQ4Super8, prefetch 0/1/2/4,
// Down untiled vs K=512 vs K=1536, and LM head Raw vs Q6_8 vs Q6K8 vs Q6K6.

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstring>
#include <iomanip>
#include <iostream>
#include <numeric>
#include <string>
#include <vector>

#include "cpu/thread_pool.hpp"
#include "kernels/neon/lfm3_kernels.hpp"
#include "kernels/scalar/lfm3_quant.hpp"
#include "lfm3/model_view.hpp"

using namespace lfm3;
using namespace lfm3::neon;

namespace {

inline double now_ms() {
    return std::chrono::duration<double, std::milli>(
               std::chrono::steady_clock::now().time_since_epoch())
        .count();
}

template <typename Fn>
double bench_median_ms(int warmup, int iters, Fn &&fn) {
    for (int i = 0; i < warmup; ++i) fn();
    std::vector<double> ts(static_cast<size_t>(iters));
    for (int i = 0; i < iters; ++i) {
        double t0 = now_ms();
        fn();
        ts[size_t(i)] = now_ms() - t0;
    }
    std::sort(ts.begin(), ts.end());
    return ts[size_t(iters / 2)];
}

void print_row(const char *name, double ms, double bytes, int m = 1) {
    double gbps = (bytes / 1e9) / (ms / 1e3);
    std::cout << std::left << std::setw(40) << name
              << " M=" << m
              << " med=" << std::right << std::fixed << std::setprecision(3) << std::setw(7) << ms << " ms"
              << "  (" << std::setprecision(2) << std::setw(6) << (bytes / 1e6) << " MB, "
              << std::setw(6) << gbps << " GB/s)\n";
}

}  // namespace

int main(int argc, char **argv) try {
    std::string model_path;
    int threads = 4;
    int iters = 15;
    int warmup = 3;
    bool pin = false;

    for (int i = 1; i < argc; ++i) {
        std::string a = argv[i];
        if ((a == "--model" || a == "-m") && i + 1 < argc) model_path = argv[++i];
        else if ((a == "--threads" || a == "-t") && i + 1 < argc) threads = std::stoi(argv[++i]);
        else if (a == "--iters" && i + 1 < argc) iters = std::stoi(argv[++i]);
        else if (a == "--pin") pin = true;
        else if (!a.empty() && a[0] != '-' && model_path.empty()) model_path = a;
    }
    if (model_path.empty()) {
        std::cerr << "usage: lfm3_microbench --model <LFM3-1.7B-*.gguf> [--threads 4] [--iters 15] [--pin]\n";
        return 1;
    }

    ModelView mv;
    mv.open(model_path);
    ThreadPool pool(threads, pin);

    std::cout << "=== LFM3 Microbench: " << mv.meta().model_name
              << " (" << (mv.is_q4_0_model() ? "Q4_0" : "Q4_K_M") << ")"
              << " threads=" << threads << " iters=" << iters << " ===\n";

    std::vector<float> x2048[4], x7680[4], y7680[4], y6144[4], y2048[4], y512[4];
    std::vector<BlockA8> a8_2048[4], a8_7680[4];
    std::vector<BlockA8K> a8k_2048[4], a8k_7680[4];
    std::vector<BlockA8K2> a82_2048[4], a82_7680[4];

    for (int m = 0; m < 4; ++m) {
        x2048[m].resize(kHiddenSize);
        x7680[m].resize(kFfnSize);
        y7680[m].resize(kFfnSize);
        y6144[m].resize(3 * kHiddenSize);
        y2048[m].resize(kHiddenSize);
        y512[m].resize(512);
        for (int i = 0; i < kHiddenSize; ++i) x2048[m][size_t(i)] = std::sin(0.013f * float(i + 1 + m * 17)) * 0.5f;
        for (int i = 0; i < kFfnSize; ++i) x7680[m][size_t(i)] = std::cos(0.011f * float(i + 1 + m * 23)) * 0.4f;
        a8_2048[m].resize(kHiddenSize / 32);
        a8_7680[m].resize(kFfnSize / 32);
        a8k_2048[m].resize(kHiddenSize / 32);
        a8k_7680[m].resize(kFfnSize / 32);
        a82_2048[m].resize(kHiddenSize / 64);
        a82_7680[m].resize(kFfnSize / 64);
        quantize_a8(x2048[m].data(), a8_2048[m].data(), kHiddenSize);
        quantize_a8(x7680[m].data(), a8_7680[m].data(), kFfnSize);
        quantize_a8k_both(x2048[m].data(), a8k_2048[m].data(), a82_2048[m].data(), kHiddenSize);
        quantize_a8k_both(x7680[m].data(), a8k_7680[m].data(), a82_7680[m].data(), kFfnSize);
    }

    const auto &L0 = mv.layers[0];
    const auto &L2 = mv.layers[2];

    if (mv.is_q4_0_model()) {
        // 1) FFN Gate+Up (2048 -> 7680 x 2)
        const size_t gu_panels = size_t(kFfnSize / 4) * 2 * size_t(kHiddenSize / 256);
        std::vector<PackedQ4Super8> gu_sp(gu_panels);
        pack_q4_super8_gate_up(*L0.ffn_gate, *L0.ffn_up, gu_sp.data(), pool);
        double gu_bytes = double(gu_panels) * sizeof(PackedQ4Super8);
        print_row("FFN Gate+Up+SiLU Super8 (2048->7680x2)", bench_median_ms(warmup, iters, [&] {
            ffn_gate_up_silu_super8_m1(gu_sp.data(), kFfnSize, kHiddenSize, a8_2048[0].data(), a8_7680[0].data(), pool);
        }), gu_bytes, 1);
        print_row("FFN Gate+Up+SiLU Super8 (2048->7680x2)", bench_median_ms(warmup, iters, [&] {
            ffn_gate_up_silu_super8_m2(gu_sp.data(), kFfnSize, kHiddenSize,
                                       a8_2048[0].data(), a8_2048[1].data(), a8_7680[0].data(), a8_7680[1].data(), pool);
        }), gu_bytes, 2);
        print_row("FFN Gate+Up+SiLU Super8 (2048->7680x2)", bench_median_ms(warmup, iters, [&] {
            ffn_gate_up_silu_super8_m4(gu_sp.data(), kFfnSize, kHiddenSize,
                                       a8_2048[0].data(), a8_2048[1].data(), a8_2048[2].data(), a8_2048[3].data(),
                                       a8_7680[0].data(), a8_7680[1].data(), a8_7680[2].data(), a8_7680[3].data(), pool);
        }), gu_bytes, 4);

        // 2) FFN Down (7680 -> 2048): raw vs Q4_4 vs Super8 (pf=0/1/2/4) vs K-tiled 512/1536
        const size_t dn_panels = size_t(kHiddenSize / 4) * size_t(kFfnSize / 256);
        std::vector<PackedQ4_4> dn_p4(size_t(kHiddenSize / 4) * size_t(kFfnSize / 32));
        std::vector<PackedQ4Super8> dn_sp(dn_panels), dn_k512(dn_panels), dn_k1536(dn_panels);
        pack_q4_4(*L0.ffn_down, dn_p4.data(), pool);
        pack_q4_super8(*L0.ffn_down, dn_sp.data(), pool);
        pack_q4_super8_down_ktiled(*L0.ffn_down, 64, 512, dn_k512.data(), pool);
        pack_q4_super8_down_ktiled(*L0.ffn_down, 64, 1536, dn_k1536.data(), pool);
        double dn_bytes = double(dn_panels) * sizeof(PackedQ4Super8);

        print_row("FFN Down Raw Q4_0 A8 (7680->2048)", bench_median_ms(warmup, iters, [&] {
            matvec_q4_raw_a8_m1(*L0.ffn_down, a8_7680[0].data(), y2048[0].data(), pool);
        }), double(L0.ffn_down->payload_bytes), 1);
        print_row("FFN Down PackedQ4_4 72B (7680->2048)", bench_median_ms(warmup, iters, [&] {
            matvec_q4_packed_m1(dn_p4.data(), kHiddenSize, kFfnSize, a8_7680[0].data(), y2048[0].data(), pool);
        }), double(dn_p4.size()) * sizeof(PackedQ4_4), 1);
        for (int pf : {0, 1, 2, 4}) {
            std::string lbl = "FFN Down Super8 untiled pf=" + std::to_string(pf);
            print_row(lbl.c_str(), bench_median_ms(warmup, iters, [&] {
                matvec_q4_super8_m1_pf(dn_sp.data(), kHiddenSize, kFfnSize, a8_7680[0].data(), y2048[0].data(), pf, pool);
            }), dn_bytes, 1);
        }
        print_row("FFN Down Super8 K-tile=512", bench_median_ms(warmup, iters, [&] {
            ffn_down_ktiled_super8_m1(dn_k512.data(), kHiddenSize, kFfnSize, 64, 512, a8_7680[0].data(), y2048[0].data(), pool);
        }), dn_bytes, 1);
        print_row("FFN Down Super8 K-tile=1536", bench_median_ms(warmup, iters, [&] {
            ffn_down_ktiled_super8_m1(dn_k1536.data(), kHiddenSize, kFfnSize, 64, 1536, a8_7680[0].data(), y2048[0].data(), pool);
        }), dn_bytes, 1);
        print_row("FFN Down Super8 K-tile=1536", bench_median_ms(warmup, iters, [&] {
            ffn_down_ktiled_super8_m2(dn_k1536.data(), kHiddenSize, kFfnSize, 64, 1536,
                                      a8_7680[0].data(), a8_7680[1].data(), y2048[0].data(), y2048[1].data(), pool);
        }), dn_bytes, 2);

        // 3) ShortConv in_proj (2048->6144), out_proj (2048->2048), K/V (2048->512)
        const size_t in_panels = size_t(3 * kHiddenSize / 4) * size_t(kHiddenSize / 256);
        std::vector<PackedQ4Super8> in_sp(in_panels), in_fused(in_panels);
        pack_q4_super8(*L0.shortconv_in_proj, in_sp.data(), pool);
        pack_q4_super8_bcx_interleaved(*L0.shortconv_in_proj, in_fused.data(), pool);
        std::vector<float> cw_t(7 * kHiddenSize, 0.1f), hist(6 * kHiddenSize, 0.05f), a_out(kHiddenSize);
        const float *h_ptrs[6] = {hist.data(), hist.data() + 2048, hist.data() + 4096,
                                  hist.data() + 6144, hist.data() + 8192, hist.data() + 10240};
        print_row("ShortConv in_proj Super8 (2048->6144)", bench_median_ms(warmup, iters, [&] {
            matvec_q4_super8_m1(in_sp.data(), 3 * kHiddenSize, kHiddenSize, a8_2048[0].data(), y6144[0].data(), pool);
        }), double(in_panels) * sizeof(PackedQ4Super8), 1);
        print_row("ShortConv FUSED in+conv+A8 (2048->6144)", bench_median_ms(warmup, iters, [&] {
            shortconv_fused_q4_super8_m1(in_fused.data(), cw_t.data(), h_ptrs, a8_2048[0].data(),
                                         a_out.data(), a8_2048[1].data(), pool);
        }), double(in_panels) * sizeof(PackedQ4Super8), 1);

        const size_t o_panels = size_t(kHiddenSize / 4) * size_t(kHiddenSize / 256);
        std::vector<PackedQ4Super8> o_sp(o_panels);
        pack_q4_super8(*L0.shortconv_out_proj, o_sp.data(), pool);
        print_row("Matvec Super8 (2048->2048)", bench_median_ms(warmup, iters, [&] {
            matvec_q4_super8_m1(o_sp.data(), kHiddenSize, kHiddenSize, a8_2048[0].data(), y2048[0].data(), pool);
        }), double(o_panels) * sizeof(PackedQ4Super8), 1);

        const size_t kv_panels = size_t(512 / 4) * size_t(kHiddenSize / 256);
        std::vector<PackedQ4Super8> kv_sp(kv_panels);
        pack_q4_super8(*L2.attn_k, kv_sp.data(), pool);
        print_row("Matvec Super8 K/V (2048->512)", bench_median_ms(warmup, iters, [&] {
            matvec_q4_super8_m1(kv_sp.data(), 512, kHiddenSize, a8_2048[0].data(), y512[0].data(), pool);
        }), double(kv_panels) * sizeof(PackedQ4Super8), 1);
    } else {
        // Q4_K_M comparison
        const size_t gu_panels = size_t(kFfnSize / 4) * 2 * size_t(kHiddenSize / 256);
        std::vector<PackedQ4K4> gu_k4(gu_panels);
        pack_q4k4_gate_up(*L0.ffn_gate, *L0.ffn_up, gu_k4.data(), pool);
        print_row("FFN Gate+Up+SiLU Q4K4 (2048->7680x2)", bench_median_ms(warmup, iters, [&] {
            ffn_gate_up_silu_q4k4_m1(gu_k4.data(), kFfnSize, kHiddenSize, a82_2048[0].data(),
                                     a8k_7680[0].data(), a82_7680[0].data(), pool);
        }), double(gu_panels) * sizeof(PackedQ4K4), 1);

        const size_t dn_panels = size_t(kHiddenSize / 4) * size_t(kFfnSize / 256);
        if (L0.ffn_down->type == GgufType::Q6_K) {
            std::vector<PackedQ6K8> dn_q6(dn_panels);
            pack_q6k8(*L0.ffn_down, dn_q6.data(), pool);
            print_row("FFN Down Q6K8 (7680->2048, L0)", bench_median_ms(warmup, iters, [&] {
                matvec_q6k8_m1(dn_q6.data(), kHiddenSize, kFfnSize, a8k_7680[0].data(), y2048[0].data(), pool);
            }), double(dn_panels) * sizeof(PackedQ6K8), 1);
        }
        const auto &L1 = mv.layers[1];
        if (L1.ffn_down->type == GgufType::Q4_K) {
            std::vector<PackedQ4K4> dn_q4(dn_panels);
            pack_q4k4(*L1.ffn_down, dn_q4.data(), pool);
            print_row("FFN Down Q4K4 (7680->2048, L1)", bench_median_ms(warmup, iters, [&] {
                matvec_q4k4_m1(dn_q4.data(), kHiddenSize, kFfnSize, a82_7680[0].data(), y2048[0].data(), pool);
            }), double(dn_panels) * sizeof(PackedQ4K4), 1);
        }
    }

    // 4) Tied Q6_K LM Head comparison (Raw vs PackedQ6_8 vs PackedQ6K8 vs PackedQ6K6)
    const size_t head_panels = size_t(kVocabSize / 4) * size_t(kHiddenSize / 256);
    {
        print_row("LM Head Raw GGUF Q6_K (2048->128000)", bench_median_ms(warmup, iters, [&] {
            volatile int32_t id = lm_head_q6_raw_a8_m1(*mv.token_embd, a8_2048[0].data(), true, 1, 1.0f, nullptr, nullptr, nullptr, pool);
            (void)id;
        }), double(mv.token_embd->payload_bytes), 1);

        std::vector<PackedQ6_8> h6_8(head_panels);
        pack_q6_8(*mv.token_embd, h6_8.data(), pool);
        const BlockA8 *a8p[4] = {a8_2048[0].data(), a8_2048[1].data(), a8_2048[2].data(), a8_2048[3].data()};
        int32_t out_ids[4];
        print_row("LM Head Gemma PackedQ6_8 1096B", bench_median_ms(warmup, iters, [&] {
            volatile int32_t id = lm_head_q6_8_m1(h6_8.data(), kVocabSize, kHiddenSize, a8_2048[0].data(), true, 1, 1.0f, nullptr, nullptr, nullptr, pool);
            (void)id;
        }), double(head_panels) * sizeof(PackedQ6_8), 1);
        print_row("LM Head Gemma PackedQ6_8 1096B", bench_median_ms(warmup, iters, [&] {
            lm_head_q6_8_batch_argmax(h6_8.data(), kVocabSize, kHiddenSize, 2, a8p, out_ids, pool);
        }), double(head_panels) * sizeof(PackedQ6_8), 2);
        print_row("LM Head Gemma PackedQ6_8 1096B", bench_median_ms(warmup, iters, [&] {
            lm_head_q6_8_batch_argmax(h6_8.data(), kVocabSize, kHiddenSize, 4, a8p, out_ids, pool);
        }), double(head_panels) * sizeof(PackedQ6_8), 4);
        h6_8.clear(); h6_8.shrink_to_fit();

        std::vector<PackedQ6K8> h6k8(head_panels);
        pack_q6k8(*mv.token_embd, h6k8.data(), pool);
        const BlockA8K *a8kp[4] = {a8k_2048[0].data(), a8k_2048[1].data(), a8k_2048[2].data(), a8k_2048[3].data()};
        print_row("LM Head MiniCPM PackedQ6K8 1104B", bench_median_ms(warmup, iters, [&] {
            volatile int32_t id = lm_head_q6k8_m1(h6k8.data(), kVocabSize, kHiddenSize, a8k_2048[0].data(), true, 1, 1.0f, nullptr, nullptr, nullptr, pool);
            (void)id;
        }), double(head_panels) * sizeof(PackedQ6K8), 1);
        print_row("LM Head MiniCPM PackedQ6K8 1104B", bench_median_ms(warmup, iters, [&] {
            lm_head_q6k8_batch_argmax(h6k8.data(), kVocabSize, kHiddenSize, 2, a8kp, out_ids, pool);
        }), double(head_panels) * sizeof(PackedQ6K8), 2);
        h6k8.clear(); h6k8.shrink_to_fit();

        std::vector<PackedQ6K6> h6k6(head_panels);
        pack_q6k6(*mv.token_embd, h6k6.data(), pool);
        print_row("LM Head Compact PackedQ6K6 848B", bench_median_ms(warmup, iters, [&] {
            volatile int32_t id = lm_head_q6k6_m1(h6k6.data(), kVocabSize, kHiddenSize, a8k_2048[0].data(), true, 1, 1.0f, nullptr, nullptr, nullptr, pool);
            (void)id;
        }), double(head_panels) * sizeof(PackedQ6K6), 1);
    }

    return 0;
} catch (const std::exception &e) {
    std::cerr << "FATAL: " << e.what() << "\n";
    return 1;
}
