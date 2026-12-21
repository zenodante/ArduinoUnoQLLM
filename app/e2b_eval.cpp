// M3/M4 Quality Gate Evaluator (PLAN.md Section 7):
// Evaluates teacher-forced mean NLL, perplexity, and top-1 agreement across a mixed
// Chinese/English corpus comparing:
//   1) Exact FP32 baseline (NeonFP32 + FP32 KV)
//   2) FP16 KV only (NeonFP32 + FP16 KV)
//   3) Full production path (NeonA8 + FP16 KV + Q6<8> + Packed Q4<4>)
#include <algorithm>
#include <cmath>
#include <cstdint>
#include <iomanip>
#include <iostream>
#include <string>
#include <vector>

#include "e2b/forward.hpp"
#include "e2b/model_view.hpp"
#include "e2b/session.hpp"
#include "e2b/text.hpp"

using namespace e2b;

static double log_softmax_at(const float *logits, size_t n, int32_t target) {
    float mx = logits[0];
    for (size_t i = 1; i < n; ++i) {
        if (logits[i] > mx) mx = logits[i];
    }
    double sum = 0.0;
    for (size_t i = 0; i < n; ++i) sum += std::exp(double(logits[i] - mx));
    return double(logits[size_t(target)] - mx) - std::log(sum);
}

static int32_t argmax_f32(const float *logits, size_t n) {
    int32_t bi = 0;
    float bv = logits[0];
    for (size_t i = 1; i < n; ++i) {
        if (logits[i] > bv) {
            bv = logits[i];
            bi = int32_t(i);
        }
    }
    return bi;
}

struct EvalStats {
    double nll_sum = 0.0;
    int count = 0;
    std::vector<int32_t> top1;
};

static EvalStats run_eval(const ModelView &mv, const std::vector<int32_t> &ids,
                          Backend backend, KvPrecision kv_prec, int threads) {
    EngineOptions opts;
    opts.backend = backend;
    opts.threads = threads;
    opts.prune_prefill_l14 = false;
    opts.unpack_head_8bit = (backend == Backend::NeonA8);
    opts.pack_q4_panels = (backend == Backend::NeonA8);
    opts.keep_full_logits = true;

    Engine eng;
    eng.init(mv, opts);
    Session sess;
    SessionConfig sc;
    sc.max_context = int(ids.size()) + 8;
    sc.kv_precision = kv_prec;
    sess.init(mv, sc);

    SamplingParams samp;
    samp.greedy = true;

    EvalStats st;
    const size_t V = sess.logits.size();
    for (size_t i = 0; i + 1 < ids.size(); ++i) {
        eng.decode_step(sess, ids[i], samp);
        int32_t tgt = ids[i + 1];
        st.nll_sum -= log_softmax_at(sess.logits.data(), V, tgt);
        st.top1.push_back(argmax_f32(sess.logits.data(), V));
        ++st.count;
    }
    return st;
}

int main(int argc, char **argv) try {
    if (argc < 2) {
        std::cerr << "usage: e2b_eval <model.gguf> [max_positions=128] [threads=8]\n";
        return 1;
    }
    std::string model_path = argv[1];
    int max_pos = argc > 2 ? std::stoi(argv[2]) : 128;
    int threads = argc > 3 ? std::stoi(argv[3]) : 8;

    ModelView mv;
    mv.open(model_path);
    Tokenizer tok;
    tok.init(mv);

    // Mixed Chinese + English technical & instruction corpus
    const std::string corpus =
        "<bos><|turn>user\n用中文简要说明温度传感器和湿度传感器的工作原理与常见应用。<turn|>\n"
        "<|turn>model\n温度传感器通过热敏电阻、热电偶或半导体结电压随温度变化的特性，将环境温度转换为可测量的电信号；"
        "湿度传感器则利用吸湿介质的电容或电阻变化来检测空气中的相对湿度。两者广泛用于智能家居、农业温室、工业过程控制与医疗监测。<turn|>\n"
        "<|turn>user\nExplain how an embedded Linux board like Arduino UNO Q runs quantized neural networks on ARM Cortex-A53 CPUs.<turn|>\n"
        "<|turn>model\nAn embedded Linux board powered by a quad-core ARM Cortex-A53 processor executes quantized neural networks "
        "by storing model weights in compact 4-bit or 6-bit block formats to reduce DRAM bandwidth pressure. "
        "During token generation, each core uses Armv8-A NEON SIMD instructions to unpack small weight tiles into registers, "
        "perform widening integer multiply-accumulate operations against dynamically quantized 8-bit activations, "
        "and accumulate scaled block results in single-precision floating point. Careful memory layout and KV cache management "
        "prevent page cache thrashing within a 4 GB LPDDR4X budget.<turn|>\n";

    auto ids = tok.encode(corpus, false);
    if (int(ids.size()) > max_pos + 1) ids.resize(size_t(max_pos + 1));
    std::cout << "Evaluating " << (ids.size() - 1) << " teacher-forced positions (mixed ZH/EN)...\n" << std::flush;

    auto ref = run_eval(mv, ids, Backend::NeonFP32, KvPrecision::FP32, threads);
    auto fp16kv = run_eval(mv, ids, Backend::NeonFP32, KvPrecision::FP16, threads);
    auto q8kv = run_eval(mv, ids, Backend::NeonFP32, KvPrecision::Q8_0, threads);
    auto a8 = run_eval(mv, ids, Backend::NeonA8, KvPrecision::FP16, threads);
    auto a8q8 = run_eval(mv, ids, Backend::NeonA8, KvPrecision::Q8_0, threads);

    auto report = [&](const char *name, const EvalStats &s) {
        double ref_nll = ref.nll_sum / ref.count;
        double nll = s.nll_sum / s.count;
        double ref_ppl = std::exp(ref_nll);
        double ppl = std::exp(nll);
        double ppl_rel_pct = 100.0 * (ppl - ref_ppl) / ref_ppl;
        int match = 0;
        for (int i = 0; i < s.count; ++i) {
            if (s.top1[size_t(i)] == ref.top1[size_t(i)]) ++match;
        }
        double agree_pct = 100.0 * double(match) / double(s.count);
        std::cout << std::left << std::setw(24) << name
                  << " NLL=" << std::fixed << std::setprecision(5) << nll
                  << " PPL=" << std::setprecision(4) << ppl
                  << " dPPL=" << std::showpos << std::setprecision(3) << ppl_rel_pct << "%" << std::noshowpos
                  << " top1_agree=" << std::setprecision(2) << agree_pct << "% (" << match << "/" << s.count << ")\n";
    };

    report("NeonFP32 + FP32 KV", ref);
    report("NeonFP32 + FP16 KV", fp16kv);
    report("NeonFP32 + Q8_0 KV", q8kv);
    report("NeonA8   + FP16 KV", a8);
    report("NeonA8   + Q8_0 KV", a8q8);
    return 0;
} catch (const std::exception &e) {
    std::cerr << "FATAL: " << e.what() << "\n";
    return 1;
}
