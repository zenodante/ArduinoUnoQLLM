#include <algorithm>
#include <chrono>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <iostream>
#include <sstream>
#include <string>
#include <vector>
#if defined(__linux__)
#include <sys/resource.h>
#endif

#include "minicpm5/forward.hpp"
#include "minicpm5/model_view.hpp"
#include "minicpm5/session.hpp"
#include "minicpm5/text.hpp"

using namespace minicpm5;

namespace {

static inline double now_ms() {
    using clk = std::chrono::steady_clock;
    return std::chrono::duration<double, std::milli>(clk::now().time_since_epoch()).count();
}

static size_t count_utf8_chars(const std::string &s) {
    size_t n = 0;
    for (unsigned char c : s) {
        if ((c & 0xC0) != 0x80) ++n;
    }
    return n;
}

static double read_rss_mib() {
#if defined(__linux__)
    std::ifstream f("/proc/self/status");
    std::string line;
    while (std::getline(f, line)) {
        if (line.rfind("VmRSS:", 0) == 0) {
            std::istringstream iss(line.substr(6));
            double kb = 0.0;
            iss >> kb;
            return kb / 1024.0;
        }
    }
#endif
    return 0.0;
}

static double read_cpu_temp_c() {
#if defined(__linux__)
    double best = -1.0;
    for (int z = 0; z < 16; ++z) {
        std::string p = "/sys/class/thermal/thermal_zone" + std::to_string(z) + "/temp";
        std::ifstream f(p);
        double v = 0.0;
        if (f >> v) {
            if (v > 1000.0) v /= 1000.0;
            if (v > 20.0 && v < 120.0 && v > best) best = v;
        }
    }
    return best;
#else
    return -1.0;
#endif
}

static double read_cpu_freq_mhz() {
#if defined(__linux__)
    std::ifstream f("/sys/devices/system/cpu/cpu0/cpufreq/scaling_cur_freq");
    double khz = 0.0;
    if (f >> khz) return khz / 1000.0;
#endif
    return -1.0;
}

static void read_rusage_stats(long &minflt, long &majflt, long &nvcsw, long &nivcsw) {
    minflt = majflt = nvcsw = nivcsw = 0;
#if defined(__linux__)
    struct rusage ru{};
    if (getrusage(RUSAGE_SELF, &ru) == 0) {
        minflt = ru.ru_minflt;
        majflt = ru.ru_majflt;
        nvcsw = ru.ru_nvcsw;
        nivcsw = ru.ru_nivcsw;
    }
#endif
}

static double percentile_sorted(const std::vector<double> &sorted, double p) {
    if (sorted.empty()) return 0.0;
    double idx = p * double(sorted.size() - 1);
    size_t lo = size_t(idx);
    size_t hi = std::min(lo + 1, sorted.size() - 1);
    double frac = idx - double(lo);
    return sorted[lo] * (1.0 - frac) + sorted[hi] * frac;
}

static void print_usage(const char *prog) {
    std::fprintf(stderr,
                 "Usage: %s --model <MiniCPM5-2B-Q4_K_M.gguf> [options]\n"
                 "  --prompt <text>         User chat prompt\n"
                 "  --system <text>         Optional system prompt\n"
                 "  --raw-prompt <text>     Raw prompt (bypass chat template)\n"
                 "  --thinking              Enable MiniCPM5 thinking mode (default: off)\n"
                 "  --max-tokens <N>        Max tokens to generate (default: 64)\n"
                 "  --max-context <N>       Max KV cache context (default: 2048)\n"
                 "  --threads <1..4>        Worker threads (default: 4)\n"
                 "  --chunk-size <N>        Prefill batch size (2/4/8/16, default: 16)\n"
                 "  --pin                   Pin threads to CPU cores 0..T-1\n"
                 "  --backend <mode>        neon-a8 (default) | neon-f32 | scalar\n"
                 "  --no-pack-q4k           Disable PackedQ4K4 packing\n"
                 "  --no-pack-q6k           Disable PackedQ6K8/Q6K6 V/Down packing\n"
                 "  --no-unpack-head        Disable PackedQ6K8/Q6K6 LM head packing\n"
                 "  --compact-q6            Use compact 848B PackedQ6K6 for Q6_K V+Down\n"
                 "  --compact-head          Use compact 848B PackedQ6K6 for Q6_K LM head\n"
                 "  --q4k-cache <path>      Optional mmap cache for PackedQ4K4 panels\n"
                 "  --q6k-cache <path>      Optional mmap cache for PackedQ6K8 V+Down panels\n"
                 "  --head-cache <path>     Optional mmap cache for PackedQ6K8 LM head\n"
                 "  --warm                  Pre-fault hot weight pages into RAM\n"
                 "  --kv <mode>             auto (default) | fp16 | q8 | fp32\n"
                 "  --kv-q8-threshold <N>   Auto FP16->Q8_0 switch threshold (default: 2048)\n"
                 "  --kv-cache <path>       Flash KV cache file (auto load prefix + save)\n"
                 "  --kv-load <path>        Load Flash KV cache file only\n"
                 "  --kv-save <path>        Save Flash KV cache file after run\n"
                 "  --sample                Enable temperature/top-k/top-p sampling\n"
                 "  --temp <f>              Temperature (default: 1.0)\n"
                 "  --top-k <N>             Top-k (default: 64)\n"
                 "  --top-p <f>             Top-p (default: 0.95)\n"
                 "  --seed <N>              RNG seed (default: 42)\n"
                 "  --spec-lookup <0..3>    Prompt-lookup speculative draft (greedy only, M=2..4)\n"
                 "  --dump-dir <dir>        Dump FP32 layer/logit tensors for reference parity\n"
                 "  --bench-fixed <P>,<D>   Fixed-shape benchmark (P prompt tok, D decode tok + M=2..4 verify)\n"
                 "  --bench-verify <P>,<N>  Same-position M=1/2/3/4 verify benchmark (N iters each, med/P95/breakdown)\n"
                 "  --bench-kv <L>,<D>      Synthetic KV cache benchmark at context L, decode D tok\n"
                 "  --soak-seconds <N>      Repeated decode soak test for N seconds\n",
                 prog);
}

static bool parse_pair(const std::string &s, int &a, int &b) {
    auto comma = s.find(',');
    if (comma == std::string::npos) return false;
    a = std::atoi(s.substr(0, comma).c_str());
    b = std::atoi(s.substr(comma + 1).c_str());
    return a > 0 && b > 0;
}

}  // namespace

int main(int argc, char **argv) {
    std::string model_path;
    std::string prompt = "Hello, who are you?";
    std::string system_prompt;
    std::string raw_prompt;
    bool use_raw = false;
    bool enable_thinking = false;
    int max_tokens = 64;
    int max_context = 2048;
    int kv_q8_threshold = 2048;
    KvPrecision kv_prec = KvPrecision::Auto;
    EngineOptions eopts{};
    SamplingParams samp{};
    uint64_t seed = 42;
    int spec_lookup = 0;
    bool do_warm = false;
    std::string kv_cache_path, kv_load_path, kv_save_path;
    std::string dump_dir;
    std::string trace_steps_path;
    int bench_p = 0, bench_d = 0;
    int bench_vp = 0, bench_vn = 0;
    int bench_kv_l = 0, bench_kv_d = 0;
    int soak_sec = 0;

    for (int i = 1; i < argc; ++i) {
        std::string arg = argv[i];
        auto need = [&](const char *flag) -> std::string {
            if (i + 1 >= argc) {
                std::fprintf(stderr, "Missing value for %s\n", flag);
                std::exit(2);
            }
            return argv[++i];
        };
        if (arg == "--model") model_path = need("--model");
        else if (arg == "--prompt") prompt = need("--prompt");
        else if (arg == "--system") system_prompt = need("--system");
        else if (arg == "--raw-prompt") { raw_prompt = need("--raw-prompt"); use_raw = true; }
        else if (arg == "--thinking") enable_thinking = true;
        else if (arg == "--max-tokens") max_tokens = std::atoi(need("--max-tokens").c_str());
        else if (arg == "--max-context") max_context = std::atoi(need("--max-context").c_str());
        else if (arg == "--threads") eopts.threads = std::atoi(need("--threads").c_str());
        else if (arg == "--chunk-size") eopts.chunk_size = std::atoi(need("--chunk-size").c_str());
        else if (arg == "--pin") eopts.pin_threads = true;
        else if (arg == "--backend") {
            std::string b = need("--backend");
            if (b == "neon-a8") eopts.backend = Backend::NeonA8;
            else if (b == "neon-f32") eopts.backend = Backend::NeonFP32;
            else if (b == "scalar") eopts.backend = Backend::ScalarFP32;
            else { std::fprintf(stderr, "Unknown backend: %s\n", b.c_str()); return 2; }
        }
        else if (arg == "--no-pack-q4k") eopts.pack_q4k_panels = false;
        else if (arg == "--no-pack-q6k") eopts.pack_q6k_panels = false;
        else if (arg == "--no-unpack-head") eopts.unpack_head_8bit = false;
        else if (arg == "--compact-q6") eopts.compact_q6_down = true;
        else if (arg == "--compact-head") eopts.compact_q6_head = true;
        else if (arg == "--q4k-cache") eopts.q4k_cache_path = need("--q4k-cache");
        else if (arg == "--q6k-cache") eopts.q6k_cache_path = need("--q6k-cache");
        else if (arg == "--head-cache") eopts.head_cache_path = need("--head-cache");
        else if (arg == "--warm") do_warm = true;
        else if (arg == "--kv") {
            std::string k = need("--kv");
            if (k == "auto") kv_prec = KvPrecision::Auto;
            else if (k == "fp16") kv_prec = KvPrecision::FP16;
            else if (k == "q8") kv_prec = KvPrecision::Q8_0;
            else if (k == "fp32") kv_prec = KvPrecision::FP32;
            else { std::fprintf(stderr, "Unknown --kv: %s\n", k.c_str()); return 2; }
        }
        else if (arg == "--kv-q8-threshold") kv_q8_threshold = std::atoi(need("--kv-q8-threshold").c_str());
        else if (arg == "--kv-cache") kv_cache_path = need("--kv-cache");
        else if (arg == "--kv-load") kv_load_path = need("--kv-load");
        else if (arg == "--kv-save") kv_save_path = need("--kv-save");
        else if (arg == "--sample") samp.greedy = false;
        else if (arg == "--temp") samp.temperature = std::strtof(need("--temp").c_str(), nullptr);
        else if (arg == "--top-k") samp.top_k = std::atoi(need("--top-k").c_str());
        else if (arg == "--top-p") samp.top_p = std::strtof(need("--top-p").c_str(), nullptr);
        else if (arg == "--seed") seed = std::strtoull(need("--seed").c_str(), nullptr, 10);
        else if (arg == "--spec-lookup") spec_lookup = std::atoi(need("--spec-lookup").c_str());
        else if (arg == "--dump-dir") dump_dir = need("--dump-dir");
        else if (arg == "--trace-steps") trace_steps_path = need("--trace-steps");
        else if (arg == "--bench-fixed") {
            if (!parse_pair(need("--bench-fixed"), bench_p, bench_d)) {
                std::fprintf(stderr, "Bad --bench-fixed P,D\n"); return 2;
            }
        }
        else if (arg == "--bench-verify") {
            if (!parse_pair(need("--bench-verify"), bench_vp, bench_vn)) {
                std::fprintf(stderr, "Bad --bench-verify P,N\n"); return 2;
            }
        }
        else if (arg == "--bench-kv") {
            if (!parse_pair(need("--bench-kv"), bench_kv_l, bench_kv_d)) {
                std::fprintf(stderr, "Bad --bench-kv L,D\n"); return 2;
            }
        }
        else if (arg == "--soak-seconds") soak_sec = std::atoi(need("--soak-seconds").c_str());
        else if (arg == "-h" || arg == "--help") { print_usage(argv[0]); return 0; }
        else { std::fprintf(stderr, "Unknown arg: %s\n", arg.c_str()); print_usage(argv[0]); return 2; }
    }

    if (model_path.empty()) {
        print_usage(argv[0]);
        return 2;
    }

    if (!kv_cache_path.empty()) {
        if (kv_load_path.empty()) kv_load_path = kv_cache_path;
        if (kv_save_path.empty()) kv_save_path = kv_cache_path;
    }

    try {
        const double t_load0 = now_ms();
        ModelView model;
        model.open(model_path);
        model.advise_memory();
        Tokenizer tok;
        tok.init(model);
        const double t_load1 = now_ms();

        Engine engine;
        engine.init(model, eopts);
        if (do_warm) {
            const double tw0 = now_ms();
            volatile uint64_t sink = engine.warm_weights();
            (void)sink;
            std::fprintf(stderr, "[init] model_open=%.1f ms pack=%.1f ms warm=%.1f ms rss=%.1f MiB\n",
                         t_load1 - t_load0, engine.init_pack_ms(), now_ms() - tw0, read_rss_mib());
        } else {
            std::fprintf(stderr, "[init] model_open=%.1f ms pack=%.1f ms rss=%.1f MiB\n",
                         t_load1 - t_load0, engine.init_pack_ms(), read_rss_mib());
        }

        // Fixed-shape benchmark mode: P prompt tokens + D decode tokens + M=2/3/4 verify measurement
        if (bench_p > 0 && bench_d > 0) {
            SessionConfig scfg{};
            scfg.max_context = std::max(max_context, bench_p + bench_d + 16);
            scfg.kv_precision = kv_prec;
            scfg.kv_q8_threshold = kv_q8_threshold;
            scfg.seed = seed;
            Session sess;
            sess.init(model, scfg);

            std::string seed_text =
                "Arduino UNO Q is an edge single-board computer with a quad-core Cortex-A53 processor "
                "and 4 GB LPDDR4X memory. Running MiniCPM5-2B locally with custom NEON kernels enables "
                "offline Chinese and English reasoning without cloud dependency. ";
            std::vector<int32_t> base_ids = tok.encode(seed_text, false);
            std::vector<int32_t> prompt_ids;
            prompt_ids.reserve(size_t(bench_p));
            prompt_ids.push_back(model.meta().bos_id);
            while (int(prompt_ids.size()) < bench_p) {
                for (int32_t id : base_ids) {
                    if (int(prompt_ids.size()) >= bench_p) break;
                    prompt_ids.push_back(id);
                }
            }

            StepTiming tp{};
            const double tp0 = now_ms();
            int32_t cur = engine.prefill(sess, prompt_ids, samp, true, &tp);
            const double ttft_ms = now_ms() - tp0;

            StepTiming td{};
            FILE *tf = nullptr;
            if (!trace_steps_path.empty()) {
                tf = std::fopen(trace_steps_path.c_str(), "w");
                if (tf) {
                    std::fprintf(tf, "step,pos,token_id,total_ms,embed_ms,qkv_ms,o_proj_ms,attn_core_ms,ffn_gu_ms,down_q4k_ms,down_q6k_ms,lm_head_ms,min_flt,maj_flt,vcsw,ivcsw,freq_mhz,temp_c\n");
                }
            }
            const double td0 = now_ms();
            for (int i = 0; i < bench_d; ++i) {
                if (tf) {
                    long fmin0 = 0, fmaj0 = 0, vc0 = 0, ivc0 = 0;
                    long fmin1 = 0, fmaj1 = 0, vc1 = 0, ivc1 = 0;
                    read_rusage_stats(fmin0, fmaj0, vc0, ivc0);
                    StepTiming st{};
                    const int pos_before = sess.pos();
                    const int32_t tok_in = cur;
                    const double ts0 = now_ms();
                    cur = engine.decode_step(sess, cur, samp, &st);
                    const double dt = now_ms() - ts0;
                    read_rusage_stats(fmin1, fmaj1, vc1, ivc1);
                    td.embed_ms += st.embed_ms;
                    td.qkv_ms += st.qkv_ms;
                    td.o_proj_ms += st.o_proj_ms;
                    td.attn_proj_ms += st.attn_proj_ms;
                    td.attn_core_ms += st.attn_core_ms;
                    td.ffn_gu_ms += st.ffn_gu_ms;
                    td.ffn_down_q4k_ms += st.ffn_down_q4k_ms;
                    td.ffn_down_q6k_ms += st.ffn_down_q6k_ms;
                    td.lm_head_ms += st.lm_head_ms;
                    std::fprintf(tf, "%d,%d,%d,%.3f,%.3f,%.3f,%.3f,%.3f,%.3f,%.3f,%.3f,%.3f,%ld,%ld,%ld,%ld,%.0f,%.1f\n",
                                 i, pos_before, tok_in, dt, st.embed_ms, st.qkv_ms, st.o_proj_ms,
                                 st.attn_core_ms, st.ffn_gu_ms, st.ffn_down_q4k_ms, st.ffn_down_q6k_ms,
                                 st.lm_head_ms, fmin1 - fmin0, fmaj1 - fmaj0, vc1 - vc0, ivc1 - ivc0,
                                 read_cpu_freq_mhz(), read_cpu_temp_c());
                } else {
                    cur = engine.decode_step(sess, cur, samp, &td);
                }
            }
            const double dec_ms = now_ms() - td0;
            if (tf) std::fclose(tf);

            std::printf("BENCH_FIXED P=%d D=%d threads=%d pin=%d(ok=%d) kv=%s\n",
                        bench_p, bench_d, eopts.threads, eopts.pin_threads ? 1 : 0, engine.pinned_ok_count(), sess.kv_mode_str());
            std::printf("  TTFT: %.1f ms (prefill %.2f tok/s)\n", ttft_ms, double(bench_p) * 1000.0 / ttft_ms);
            std::printf("  Decode M=1: %.2f ms/tok (%.3f tok/s)\n", dec_ms / bench_d, double(bench_d) * 1000.0 / dec_ms);
            std::printf("  Breakdown/tok (ms): embed=%.2f qkv=%.2f o_proj=%.2f attn_core=%.2f ffn_gu=%.2f down_q4k=%.2f down_q6k=%.2f lm_head=%.2f\n",
                        td.embed_ms / bench_d, td.qkv_ms / bench_d, td.o_proj_ms / bench_d, td.attn_core_ms / bench_d,
                        td.ffn_gu_ms / bench_d, td.ffn_down_q4k_ms / bench_d, td.ffn_down_q6k_ms / bench_d,
                        td.lm_head_ms / bench_d);

            // Measure M=2, M=3, M=4 batch verify latencies (5 iterations each, rolled back)
            const int base_pos = sess.pos();
            const int32_t vtoks[4] = {cur, base_ids[0], base_ids[1], base_ids[2]};
            int32_t vout[4] = {};
            for (int M : {2, 3, 4}) {
                const int iters = 4;
                double sum_ms = 0.0;
                for (int it = 0; it < iters; ++it) {
                    sess.set_pos(base_pos);
                    const double tv0 = now_ms();
                    engine.verify_step(sess, vtoks, M, samp, vout);
                    sum_ms += (now_ms() - tv0);
                }
                const double avg_ms = sum_ms / iters;
                std::printf("  Verify M=%d: %.2f ms/call (%.2fx of M=1, %.2f ms/tok if all accepted)\n",
                            M, avg_ms, avg_ms / (dec_ms / bench_d), avg_ms / M);
            }
            std::printf("  Memory: kv=%.2f MiB rss=%.1f MiB temp=%.1f C\n",
                        double(sess.kv_bytes()) / (1024.0 * 1024.0), read_rss_mib(), read_cpu_temp_c());
            return 0;
        }

        // Fair same-position multi-width verification benchmark (M=1/2/3/4 from identical KV start)
        if (bench_vp > 0 && bench_vn > 0) {
            SessionConfig scfg{};
            scfg.max_context = std::max(max_context, bench_vp + 32);
            scfg.kv_precision = kv_prec;
            scfg.kv_q8_threshold = kv_q8_threshold;
            scfg.seed = seed;
            Session sess;
            sess.init(model, scfg);

            std::string seed_text =
                "Arduino UNO Q is an edge single-board computer with a quad-core Cortex-A53 processor "
                "and 4 GB LPDDR4X memory. Running MiniCPM5-2B locally with custom NEON kernels enables "
                "offline Chinese and English reasoning without cloud dependency. ";
            std::vector<int32_t> base_ids = tok.encode(seed_text, false);
            std::vector<int32_t> prompt_ids;
            prompt_ids.reserve(size_t(bench_vp));
            prompt_ids.push_back(model.meta().bos_id);
            while (int(prompt_ids.size()) < bench_vp) {
                for (int32_t id : base_ids) {
                    if (int(prompt_ids.size()) >= bench_vp) break;
                    prompt_ids.push_back(id);
                }
            }

            const double tp0 = now_ms();
            int32_t cur = engine.prefill(sess, prompt_ids, samp, true);
            const double ttft_ms = now_ms() - tp0;
            const int base_pos = sess.pos();
            const int32_t vtoks[4] = {cur, base_ids[0], base_ids[1], base_ids[2]};
            int32_t vout[4] = {};

            std::printf("BENCH_VERIFY P=%d iters=%d threads=%d pin=%d(ok=%d) chunk=%d q6c=%d/%d kv=%s prefill=%.1f ms (%.2f tok/s)\n",
                        bench_vp, bench_vn, eopts.threads, eopts.pin_threads ? 1 : 0, engine.pinned_ok_count(),
                        eopts.chunk_size, eopts.compact_q6_down ? 1 : 0, eopts.compact_q6_head ? 1 : 0,
                        sess.kv_mode_str(), ttft_ms, double(bench_vp) * 1000.0 / ttft_ms);

            double m1_med = 0.0;
            for (int M : {1, 2, 3, 4}) {
                // Warmup 2 calls (outside rusage window)
                for (int w = 0; w < 2; ++w) {
                    sess.set_pos(base_pos);
                    engine.verify_step(sess, vtoks, M, samp, vout);
                }
                long min0 = 0, maj0 = 0, vcsw0 = 0, ivcsw0 = 0;
                long min1 = 0, maj1 = 0, vcsw1 = 0, ivcsw1 = 0;
                read_rusage_stats(min0, maj0, vcsw0, ivcsw0);
                std::vector<double> times;
                times.reserve(size_t(bench_vn));
                StepTiming tm{};
                StepTiming slow_tm{};
                double slow_ms = 0.0;
                double sum_ms = 0.0;
                for (int it = 0; it < bench_vn; ++it) {
                    sess.set_pos(base_pos);
                    StepTiming cur_tm{};
                    const double t0 = now_ms();
                    engine.verify_step(sess, vtoks, M, samp, vout, &cur_tm);
                    const double dt = now_ms() - t0;
                    times.push_back(dt);
                    sum_ms += dt;
                    tm.qkv_ms += cur_tm.qkv_ms;
                    tm.o_proj_ms += cur_tm.o_proj_ms;
                    tm.attn_proj_ms += cur_tm.attn_proj_ms;
                    tm.attn_core_ms += cur_tm.attn_core_ms;
                    tm.ffn_gu_ms += cur_tm.ffn_gu_ms;
                    tm.ffn_down_q4k_ms += cur_tm.ffn_down_q4k_ms;
                    tm.ffn_down_q6k_ms += cur_tm.ffn_down_q6k_ms;
                    tm.lm_head_ms += cur_tm.lm_head_ms;
                    if (dt > slow_ms) {
                        slow_ms = dt;
                        slow_tm = cur_tm;
                    }
                }
                read_rusage_stats(min1, maj1, vcsw1, ivcsw1);
                std::sort(times.begin(), times.end());
                double mean = sum_ms / bench_vn;
                double med = percentile_sorted(times, 0.50);
                double p95 = percentile_sorted(times, 0.95);
                if (M == 1) m1_med = med;
                std::printf("  M=%d: mean=%.2f med=%.2f ms (%.3f tok/s, %.2fx) p95=%.2f max=%.2f ms | "
                            "qkv=%.2f o_proj=%.2f attn_core=%.2f ffn_gu=%.2f down_q4k=%.2f down_q6k=%.2f lm_head=%.2f | "
                            "flt=+%ld/+%ld csw=+%ld/+%ld\n",
                            M, mean, med, (M == 1 ? 1000.0 / med : double(M) * 1000.0 / med),
                            m1_med > 0.0 ? med / m1_med : 1.0, p95, slow_ms,
                            tm.qkv_ms / bench_vn, tm.o_proj_ms / bench_vn, tm.attn_core_ms / bench_vn,
                            tm.ffn_gu_ms / bench_vn, tm.ffn_down_q4k_ms / bench_vn,
                            tm.ffn_down_q6k_ms / bench_vn, tm.lm_head_ms / bench_vn,
                            min1 - min0, maj1 - maj0, vcsw1 - vcsw0, ivcsw1 - ivcsw0);
                if (M == 1) {
                    std::printf("    M=1 slowest(%.2f ms): qkv=%.2f o_proj=%.2f attn_core=%.2f ffn_gu=%.2f down_q4k=%.2f down_q6k=%.2f lm_head=%.2f\n",
                                slow_ms, slow_tm.qkv_ms, slow_tm.o_proj_ms, slow_tm.attn_core_ms, slow_tm.ffn_gu_ms,
                                slow_tm.ffn_down_q4k_ms, slow_tm.ffn_down_q6k_ms, slow_tm.lm_head_ms);
                }
            }
            std::printf("  Sys: freq=%.0f MHz temp=%.1f C rss=%.1f MiB\n",
                        read_cpu_freq_mhz(), read_cpu_temp_c(), read_rss_mib());
            return 0;
        }

        // Synthetic long-context KV cache benchmark
        if (bench_kv_l > 0 && bench_kv_d > 0) {
            SessionConfig scfg{};
            scfg.max_context = std::max(max_context, bench_kv_l + bench_kv_d + 16);
            scfg.kv_precision = kv_prec;
            scfg.kv_q8_threshold = kv_q8_threshold;
            scfg.seed = seed;
            Session sess;
            sess.init(model, scfg);

            sess.ensure_kv_capacity(bench_kv_l + bench_kv_d, 0);
            // Position-varying synthetic K/V rows (64 distinct patterns) so attention scores vary across history
            std::vector<std::array<float, 256>> fk_pat(64), fv_pat(64);
            for (int pat = 0; pat < 64; ++pat) {
                for (int i = 0; i < 256; ++i) {
                    fk_pat[size_t(pat)][size_t(i)] = 0.08f * std::sin(float(i) * 0.13f + float(pat) * 0.27f);
                    fv_pat[size_t(pat)][size_t(i)] = 0.08f * std::cos(float(i) * 0.17f - float(pat) * 0.19f);
                }
            }
            for (int l = 0; l < 42; ++l) {
                for (int p = 0; p < bench_kv_l; ++p) {
                    const size_t pat = size_t((p + l * 7) & 63);
                    sess.write_kv(l, p, fk_pat[pat].data(), fv_pat[pat].data());
                }
            }
            sess.set_pos(bench_kv_l);

            StepTiming td{};
            int32_t cur = 100;
            const double td0 = now_ms();
            for (int i = 0; i < bench_kv_d; ++i) {
                cur = engine.decode_step(sess, cur, samp, &td);
            }
            const double dec_ms = now_ms() - td0;
            std::printf("BENCH_KV L=%d D=%d kv=%s kv_mib=%.2f promote_ms=%.1f decode=%.3f tok/s (%.1f ms/tok, attn_core=%.2f ms/tok) rss=%.1f MiB\n",
                        bench_kv_l, bench_kv_d, sess.kv_mode_str(),
                        double(sess.kv_bytes()) / (1024.0 * 1024.0), sess.promote_ms(),
                        double(bench_kv_d) * 1000.0 / dec_ms, dec_ms / bench_kv_d,
                        td.attn_core_ms / bench_kv_d, read_rss_mib());
            // Also measure M=2 and M=4 multi-position verify at long context (tests shared-KV attention)
            const int base_pos = sess.pos();
            const int32_t vtoks[4] = {100, 101, 102, 103};
            int32_t vout[4] = {};
            for (int M : {2, 4}) {
                StepTiming tm{};
                const int iters = (bench_kv_l >= 16384) ? 2 : 3;
                const double tv0 = now_ms();
                for (int it = 0; it < iters; ++it) {
                    sess.set_pos(base_pos);
                    engine.verify_step(sess, vtoks, M, samp, vout, &tm);
                }
                const double avg_ms = (now_ms() - tv0) / iters;
                std::printf("  KV_VERIFY M=%d: %.1f ms/call (attn_core=%.2f ms/call, %.2fx of M=1, %.3f tok/s max)\n",
                            M, avg_ms, tm.attn_core_ms / iters, avg_ms / (dec_ms / bench_kv_d), double(M) * 1000.0 / avg_ms);
            }
            return 0;
        }

        // Standard interactive / single-prompt generation (and optional soak test)
        SessionConfig scfg{};
        scfg.max_context = max_context;
        scfg.kv_precision = kv_prec;
        scfg.kv_q8_threshold = kv_q8_threshold;
        scfg.seed = seed;
        Session sess;
        sess.init(model, scfg);

        std::string full_prompt;
        if (use_raw) {
            full_prompt = raw_prompt;
        } else {
            std::vector<ChatTurn> turns;
            if (!system_prompt.empty()) turns.push_back({"system", system_prompt});
            turns.push_back({"user", prompt});
            full_prompt = Tokenizer::format_chat(turns, true, enable_thinking);
        }
        std::vector<int32_t> prompt_ids = tok.encode(full_prompt, false);

        CheckpointDumper dumper{dump_dir, !dump_dir.empty()};
        if (dumper.enabled) eopts.keep_full_logits = true;

        auto run_once = [&](bool stream_out) {
            sess.reset();
            double kv_load_ms = 0.0;

            if (!kv_load_path.empty()) {
                auto lr = sess.load_kv_cache(model, kv_load_path, &prompt_ids, samp.greedy);
                kv_load_ms = lr.load_ms;
                if (lr.hit) {
                    std::fprintf(stderr, "[kv-load] HIT restored=%d/%zu exact=%d mode=%s load=%.1f ms\n",
                                 lr.restored_tokens, prompt_ids.size(), lr.exact_hit ? 1 : 0,
                                 lr.mode.c_str(), kv_load_ms);
                } else {
                    std::fprintf(stderr, "[kv-load] MISS (%s)\n", lr.reason.c_str());
                }
            }

            StepTiming tp{}, td{};
            auto on_prefill_done = [&](int32_t first_next, bool exact_hit) {
                if (!kv_save_path.empty() && !exact_hit) {
                    auto sr = sess.save_kv_cache(model, kv_save_path, samp.greedy ? first_next : -1, samp.greedy);
                    if (sr.ok) {
                        std::fprintf(stderr, "[kv-save] saved=%d tok (%.2f MiB) in %.1f ms mode=%s\n",
                                     sr.saved_tokens, double(sr.bytes_written) / (1024.0 * 1024.0),
                                     sr.save_ms, sr.mode.c_str());
                    } else {
                        std::fprintf(stderr, "[kv-save] FAILED: %s\n", sr.error.c_str());
                    }
                }
            };
            auto on_piece = [&](const std::string &piece, int32_t) -> bool {
                if (stream_out && !piece.empty()) {
                    std::fwrite(piece.data(), 1, piece.size(), stdout);
                    std::fflush(stdout);
                }
                return true;
            };

            auto res = engine.generate_from_prompt(
                sess, tok, prompt_ids, max_tokens, samp, spec_lookup,
                on_piece, on_prefill_done, &tp, &td, &dumper);

            if (stream_out) {
                std::fputc('\n', stdout);
                std::fflush(stdout);
            }
            const double ttft_ms = res.prefill_ms + kv_load_ms;
            const int dec_steps = std::max(0, res.generated_tokens - 1);
            const double dec_tps = (dec_steps > 0 && res.decode_ms > 0.0) ? double(dec_steps) * 1000.0 / res.decode_ms : 0.0;
            const double vis_cps = (res.decode_ms > 0.0) ? double(count_utf8_chars(res.text)) * 1000.0 / res.decode_ms : 0.0;

            std::fprintf(stderr,
                         "[stats] prompt=%zu (restored=%d) gen=%d tok (%zu chars) | "
                         "TTFT=%.1f ms | decode=%.3f tok/s (%.1f chars/s) | kv=%s (%.2f MiB) | "
                         "rss=%.1f MiB | temp=%.1f C",
                         prompt_ids.size(), res.restored_tokens, res.generated_tokens, count_utf8_chars(res.text),
                         ttft_ms, dec_tps, vis_cps, sess.kv_mode_str(),
                         double(sess.kv_bytes()) / (1024.0 * 1024.0), read_rss_mib(), read_cpu_temp_c());
            if (res.spec_proposed > 0) {
                std::fprintf(stderr, " | spec=%d/%d (%.1f%%)",
                             res.spec_accepted, res.spec_proposed,
                             100.0 * double(res.spec_accepted) / double(res.spec_proposed));
            }
            std::fprintf(stderr, "\n");
        };

        if (soak_sec > 0) {
            const double t_end = now_ms() + double(soak_sec) * 1000.0;
            int round = 0;
            while (now_ms() < t_end) {
                std::fprintf(stderr, "[soak] round=%d\n", ++round);
                run_once(false);
            }
        } else {
            run_once(true);
        }
    } catch (const std::exception &ex) {
        std::fprintf(stderr, "Error: %s\n", ex.what());
        return 1;
    }
    return 0;
}
