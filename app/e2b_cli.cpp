// Standalone Gemma 4 E2B inference CLI for Apple Silicon host & Arduino UNO Q (Cortex-A53).
#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <fstream>
#include <iomanip>
#include <iostream>
#include <sstream>
#include <string>
#include <vector>

#include "e2b/forward.hpp"
#include "e2b/model_view.hpp"
#include "e2b/session.hpp"
#include "e2b/text.hpp"

using namespace e2b;
using Clock = std::chrono::steady_clock;

static std::vector<int32_t> parse_ids(const std::string &s) {
    std::vector<int32_t> out;
    std::stringstream ss(s);
    std::string tok;
    while (std::getline(ss, tok, ',')) {
        if (!tok.empty()) out.push_back(std::stoi(tok));
    }
    return out;
}

static void print_linux_mem_thermal(std::ostream &os, const char *tag) {
#if defined(__linux__)
    auto read_kv = [](const char *path, const char *key) -> std::string {
        std::ifstream f(path);
        std::string line;
        while (std::getline(f, line)) {
            if (line.rfind(key, 0) == 0) return line;
        }
        return "";
    };
    auto read_one = [](const char *path) -> std::string {
        std::ifstream f(path);
        std::string s;
        std::getline(f, s);
        return s;
    };
    std::string rss = read_kv("/proc/self/status", "VmRSS:");
    std::string avail = read_kv("/proc/meminfo", "MemAvailable:");
    std::string swap_free = read_kv("/proc/meminfo", "SwapFree:");
    std::string swap_tot = read_kv("/proc/meminfo", "SwapTotal:");
    std::string freq = read_one("/sys/devices/system/cpu/cpufreq/policy0/scaling_cur_freq");
    std::string temp = read_one("/sys/class/thermal/thermal_zone3/temp");
    os << "[" << tag << "] " << rss << " | " << avail << " | " << swap_free << "/" << swap_tot
       << " | freq=" << freq << " | cpu_temp=" << temp << "\n";
#else
    (void)os;
    (void)tag;
#endif
}

int main(int argc, char **argv) try {
    if (argc < 2) {
        std::cerr << "usage: e2b_cli <model.gguf> [options]\n"
                  << "  --prompt <text>           User chat prompt\n"
                  << "  --system <text>           Optional system prompt\n"
                  << "  --ids <id,id,...>         Raw input token IDs\n"
                  << "  --max-tokens <N>          Max tokens to generate (default 64)\n"
                  << "  --ctx <C>                 Max context (default 1024)\n"
                  << "  --threads <T>             Threads 1..4 (default 4)\n"
                  << "  --chunk <B>               Prefill chunk size (default 16)\n"
                  << "  --kv <auto|fp16|q8|fp32>  KV precision (default auto: FP16 < threshold, Q8_0 >= threshold)\n"
                  << "  --kv-q8-threshold <N>     Auto-switch threshold in tokens (default 2048)\n"
                  << "  --kv-cache <path>         Flash prompt KV cache (auto-loads matching prefix, saves after prefill)\n"
                  << "  --kv-load <path>          Read-only load KV prefix/session from flash\n"
                  << "  --kv-save <path>          Save KV state to flash (after prefill if --max-tokens 0, else after decode)\n"
                  << "  --backend <scalar|neon_fp32|neon_a8> (default neon_a8)\n"
                  << "  --no-unpack-head          Disable Q6<8> +96 MiB head packing\n"
                  << "  --head-cache <path>       Optional mmap sidecar file for Q6<8> head\n"
                  << "  --q4-cache <path>         Optional mmap sidecar file for Q4<4> panels\n"
                  << "  --assistant <safetensors> Optional Google Gemma 4 E2B Assistant drafter\n"
                  << "  --assistant-cache <path>  Optional mmap sidecar for clustered assistant head\n"
                  << "  --mmproj <gguf>           Optional official gemma-4-E2B-it-mmproj.gguf (vision encoder)\n"
                  << "  --image <path>            Local image file (JPG/PNG/BMP/PPM/TGA; repeatable)\n"
                  << "  --vision-tokens <N>       Vision soft-token tier: 70|140|280|560|1120 (default 280)\n"
                  << "  --draft-k <0|1|2>         Assistant draft tokens/round (default 2 dynamic gap=4.0 when --assistant set)\n"
                  << "  --draft-min-gap <F>       Min top1-top2 margin for 2nd draft when draft_k=2 (default 4.0; 0=fixed)\n"
                  << "  --no-rerank               Disable hybrid LookupDraft ng>=3 rescue inside Assistant\n"
                  << "  --no-pack-q4              Disable Q4_0 4-row packing (direct mmap)\n"
                  << "  --pin                     Pin threads to CPU cores 0..(T-1)\n"
                  << "  --no-prune                Disable layer-14 prefill pruning\n"
                  << "  --spec-lookup <0|1|2>     Prompt-lookup speculative draft count (default 0)\n"
                  << "  --sample                  Official sampling (temp=1.0, top_k=64, top_p=0.95)\n"
                  << "  --seed <S>                RNG seed (default 42)\n"
                  << "  --dump-dir <dir>          Dump M1 checkpoints for reference diff\n"
                  << "  --verify-prune            Compare pruned vs full prefill logits/KV\n"
                  << "  --bench-fixed <P>,<D>     Fixed-ID replay: P prefill tokens, D decode steps\n"
                  << "  --bench-kv <L>,<D>        Fill KV to L positions, then time D real decode steps (for 4K-32K bench)\n"
                  << "  --soak-seconds <S>        Continuous soak test resetting session when full\n"
                  << "  --warm                    Warm hot weights before timing\n";
        return 1;
    }

    std::string model_path = argv[1];
    std::string prompt;
    std::string system_prompt;
    std::string ids_str;
    std::string dump_dir;
    std::string head_cache;
    std::string q4_cache;
    std::string assistant_path;
    std::string assistant_cache;
    std::string mmproj_path;
    std::vector<std::string> image_paths;
    int vision_tokens = 280;
    std::string kv_cache_path;
    std::string kv_load_path;
    std::string kv_save_path;
    int max_tokens = 64;
    int ctx = 1024;
    int threads = 4;
    int chunk = 16;
    int spec_lookup = 0;
    int draft_k = -1;
    float draft_min_gap = 4.0f;
    bool use_rerank = true;
    int bench_p = 0, bench_d = 0;
    int bench_kv_len = 0, bench_kv_d = 0;
    int soak_seconds = 0;
    KvPrecision kv_prec = KvPrecision::Auto;
    int kv_q8_threshold = 2048;
    Backend backend = Backend::NeonA8;
    bool unpack_head = true;
    bool pack_q4 = true;
    bool pin_threads = false;
    bool prune = true;
    bool do_sample = false;
    bool verify_prune = false;
    bool warm = false;
    uint64_t seed = 42;

    for (int i = 2; i < argc; ++i) {
        std::string a = argv[i];
        auto next = [&]() -> std::string {
            if (i + 1 >= argc) throw std::runtime_error("missing arg after " + a);
            return argv[++i];
        };
        if (a == "--prompt") prompt = next();
        else if (a == "--system") system_prompt = next();
        else if (a == "--ids") ids_str = next();
        else if (a == "--max-tokens") max_tokens = std::stoi(next());
        else if (a == "--ctx") ctx = std::stoi(next());
        else if (a == "--threads") threads = std::stoi(next());
        else if (a == "--chunk") chunk = std::stoi(next());
        else if (a == "--kv") {
            std::string kv = next();
            if (kv == "auto") kv_prec = KvPrecision::Auto;
            else if (kv == "fp32") kv_prec = KvPrecision::FP32;
            else if (kv == "q8" || kv == "q8_0" || kv == "int8") kv_prec = KvPrecision::Q8_0;
            else if (kv == "fp16") kv_prec = KvPrecision::FP16;
            else throw std::runtime_error("unknown --kv precision: " + kv);
        } else if (a == "--kv-q8-threshold") kv_q8_threshold = std::stoi(next());
        else if (a == "--kv-cache") kv_cache_path = next();
        else if (a == "--kv-load") kv_load_path = next();
        else if (a == "--kv-save") kv_save_path = next();
        else if (a == "--backend") {
            std::string b = next();
            if (b == "scalar") backend = Backend::ScalarFP32;
            else if (b == "neon_fp32") backend = Backend::NeonFP32;
            else if (b == "neon_a8") backend = Backend::NeonA8;
            else throw std::runtime_error("unknown backend: " + b);
        } else if (a == "--no-unpack-head") unpack_head = false;
        else if (a == "--head-cache") head_cache = next();
        else if (a == "--q4-cache") q4_cache = next();
        else if (a == "--assistant") assistant_path = next();
        else if (a == "--assistant-cache") assistant_cache = next();
        else if (a == "--mmproj") mmproj_path = next();
        else if (a == "--image") image_paths.push_back(next());
        else if (a == "--vision-tokens") vision_tokens = std::stoi(next());
        else if (a == "--draft-k") draft_k = std::stoi(next());
        else if (a == "--draft-min-gap") draft_min_gap = std::stof(next());
        else if (a == "--no-rerank") use_rerank = false;
        else if (a == "--pack-q4") pack_q4 = true;
        else if (a == "--no-pack-q4") pack_q4 = false;
        else if (a == "--pin") pin_threads = true;
        else if (a == "--no-prune") prune = false;
        else if (a == "--spec-lookup") spec_lookup = std::stoi(next());
        else if (a == "--sample") do_sample = true;
        else if (a == "--seed") seed = std::stoull(next());
        else if (a == "--dump-dir") dump_dir = next();
        else if (a == "--verify-prune") verify_prune = true;
        else if (a == "--bench-fixed") {
            std::string v = next();
            size_t c = v.find(',');
            if (c == std::string::npos) throw std::runtime_error("expected P,D");
            bench_p = std::stoi(v.substr(0, c));
            bench_d = std::stoi(v.substr(c + 1));
        } else if (a == "--bench-kv") {
            std::string v = next();
            size_t c = v.find(',');
            if (c == std::string::npos) throw std::runtime_error("expected L,D");
            bench_kv_len = std::stoi(v.substr(0, c));
            bench_kv_d = std::stoi(v.substr(c + 1));
        } else if (a == "--soak-seconds") soak_seconds = std::stoi(next());
        else if (a == "--warm") warm = true;
        else throw std::runtime_error("unknown option: " + a);
    }

    auto t_load0 = Clock::now();
    ModelView mv;
    mv.open(model_path);
    mv.advise_memory();
    Tokenizer tok;
    tok.init(mv);
    double load_ms = std::chrono::duration<double, std::milli>(Clock::now() - t_load0).count();

    const bool prompt_was_empty = prompt.empty();
    std::vector<int32_t> input_ids;
    bool prefix_only_bake = false;
    if (!ids_str.empty()) {
        input_ids = parse_ids(ids_str);
    } else if (!system_prompt.empty() && prompt.empty() && max_tokens == 0) {
        // Pre-baking a reusable system/document KV prefix without appending an empty user turn
        std::vector<ChatTurn> turns = {{"system", system_prompt}};
        std::string formatted = Tokenizer::format_chat(turns, false, false);
        input_ids = tok.encode(formatted, false);
        prefix_only_bake = true;
    } else if (image_paths.empty()) {
        if (prompt.empty()) prompt = "Hello, Arduino!";
        std::vector<ChatTurn> turns;
        if (!system_prompt.empty()) turns.push_back({"system", system_prompt});
        turns.push_back({"user", prompt});
        std::string formatted = Tokenizer::format_chat(turns, true, false);
        input_ids = tok.encode(formatted, false);
    }

    SessionConfig scfg;
    scfg.max_context = ctx;
    scfg.max_chunk = std::max(32, chunk);
    scfg.kv_precision = kv_prec;
    scfg.kv_q8_threshold = kv_q8_threshold;
    scfg.seed = seed;

    SamplingParams samp;
    samp.greedy = !do_sample;
    samp.temperature = mv.meta().sampling_temp;
    samp.top_k = int(mv.meta().sampling_top_k);
    samp.top_p = mv.meta().sampling_top_p;

    if (verify_prune) {
        EngineOptions o_full{backend, threads, chunk, false, unpack_head, pack_q4, pin_threads, true, head_cache, q4_cache, "", "", ""};
        EngineOptions o_prune{backend, threads, chunk, true, unpack_head, pack_q4, pin_threads, true, head_cache, q4_cache, "", "", ""};
        Engine e_full, e_prune;
        e_full.init(mv, o_full);
        e_prune.init(mv, o_prune);
        Session s_full, s_prune;
        s_full.init(mv, scfg);
        s_prune.init(mv, scfg);

        StepTiming tf{}, tp{};
        int32_t id_full = e_full.prefill(s_full, input_ids, samp, true, &tf);
        int32_t id_prune = e_prune.prefill(s_prune, input_ids, samp, true, &tp);

        double max_logit_diff = 0.0, l2_diff = 0.0, l2_ref = 0.0;
        for (size_t i = 0; i < s_full.logits.size(); ++i) {
            double d = double(s_full.logits[i]) - double(s_prune.logits[i]);
            max_logit_diff = std::max(max_logit_diff, std::abs(d));
            l2_diff += d * d;
            l2_ref += double(s_full.logits[i]) * double(s_full.logits[i]);
        }
        double rel_l2 = std::sqrt(l2_diff) / (std::sqrt(l2_ref) + 1e-12);

        double max_kv_diff = 0.0;
        float k1[512], k2[512], v1[512], v2[512];
        int n = int(input_ids.size());
        for (int l = 0; l < 15; ++l) {
            bool is_global = (l % 5 == 4);
            int D = is_global ? 512 : 256;
            int p_lo = is_global ? 0 : std::max(0, n - 512);
            for (int p = p_lo; p < n; ++p) {
                const float *pk1 = s_full.read_k_f32(l, p, k1);
                const float *pk2 = s_prune.read_k_f32(l, p, k2);
                const float *pv1 = s_full.read_v_f32(l, p, v1);
                const float *pv2 = s_prune.read_v_f32(l, p, v2);
                for (int d = 0; d < D; ++d) {
                    max_kv_diff = std::max(max_kv_diff, double(std::abs(pk1[d] - pk2[d])));
                    max_kv_diff = std::max(max_kv_diff, double(std::abs(pv1[d] - pv2[d])));
                }
            }
        }
        std::cout << "[verify-prune] len=" << n << " chunk=" << chunk
                  << " id_full=" << id_full << " id_prune=" << id_prune
                  << " max_logit_diff=" << std::scientific << max_logit_diff
                  << " rel_l2=" << rel_l2
                  << " max_kv_diff=" << max_kv_diff
                  << std::fixed << std::setprecision(1)
                  << " full_ms=" << tf.total_ms << " prune_ms=" << tp.total_ms
                  << " speedup=" << std::setprecision(2) << (tf.total_ms / tp.total_ms) << "x\n";
        return (id_full == id_prune && max_logit_diff <= 1e-3 && max_kv_diff <= 1e-4) ? 0 : 1;
    }

    if (chunk <= 0) throw std::runtime_error("--chunk must be >= 1");
    if (threads < 1 || threads > 4) throw std::runtime_error("--threads must be 1..4");
    if (draft_k < 0) draft_k = assistant_path.empty() ? 0 : 2;
    if (draft_k > 2) draft_k = 2;
    if (spec_lookup < 0) spec_lookup = 0;
    if (spec_lookup > 2) spec_lookup = 2;
    if (!image_paths.empty() && mmproj_path.empty()) {
        throw std::runtime_error("--image requires --mmproj <gemma-4-E2B-it-mmproj.gguf>");
    }
    if (!is_valid_vision_tokens(vision_tokens)) {
        throw std::runtime_error("--vision-tokens must be one of 70, 140, 280, 560, 1120");
    }
    EngineOptions eopts{backend, threads, chunk, prune, unpack_head, pack_q4, pin_threads, !dump_dir.empty(),
                        head_cache, q4_cache, assistant_path, assistant_cache, mmproj_path};
    Engine engine;
    engine.init(mv, eopts);
    if (warm) {
        auto tw0 = Clock::now();
        volatile uint64_t sink = engine.warm_weights();
        (void)sink;
        double warm_ms = std::chrono::duration<double, std::milli>(Clock::now() - tw0).count();
        std::cerr << "[init] load=" << std::fixed << std::setprecision(1) << load_ms
                  << " ms, warm_hot=" << warm_ms << " ms\n";
    }
    Session sess;
    sess.init(mv, scfg);
    std::cerr << "[engine] init_pack=" << std::fixed << std::setprecision(1)
              << engine.init_pack_ms() << " ms, kv=" << std::setprecision(2)
              << (double(sess.kv_bytes()) / (1024.0 * 1024.0)) << " MiB (" << sess.kv_mode_str();
    if (kv_prec == KvPrecision::Auto && ctx > kv_q8_threshold) {
        std::cerr << ", q8>=" << kv_q8_threshold;
    }
    std::cerr << ")";
    if (engine.has_assistant()) {
        std::cerr << ", assistant_init=" << std::setprecision(1) << engine.assistant_init_ms()
                  << " ms (draft_k=" << draft_k << ")";
    }
    if (engine.has_vision()) {
        std::cerr << ", vision_init=" << std::setprecision(1) << engine.vision_init_ms()
                  << " ms (tier=" << vision_tokens << ")";
    }
    std::cerr << "\n";
    print_linux_mem_thermal(std::cerr, "after_init");

    // Fixed-ID replay benchmark (PLAN.md Section 7)
    if (bench_p > 0 || bench_d > 0) {
        std::vector<int32_t> base_seq = {2, 105, 2364, 107, 9259, 236764, 67007, 236888, 106, 107, 105, 4368, 107};
        std::vector<int32_t> p_ids(static_cast<size_t>(bench_p));
        for (int i = 0; i < bench_p; ++i) p_ids[size_t(i)] = base_seq[size_t(i) % base_seq.size()];

        StepTiming tp{};
        int32_t first = engine.prefill(sess, p_ids, samp, true, &tp);
        std::cout << "[bench-prefill] tokens=" << bench_p << " ms=" << std::fixed << std::setprecision(2)
                  << tp.total_ms << " tok/s=" << (double(bench_p) * 1000.0 / tp.total_ms)
                  << " first_id=" << first << "\n";

        std::vector<double> d_ms;
        StepTiming da{};
        int32_t cur = first;
        for (int s = 0; s < bench_d; ++s) {
            StepTiming st{};
            cur = engine.decode_step(sess, base_seq[size_t(s) % base_seq.size()], samp, &st);
            d_ms.push_back(st.total_ms);
            da.ple_ms += st.ple_ms;
            da.attn_proj_ms += st.attn_proj_ms;
            da.attn_core_ms += st.attn_core_ms;
            da.ffn_ms += st.ffn_ms;
            da.ffn_gu_l0_14_ms += st.ffn_gu_l0_14_ms;
            da.ffn_down_l0_14_ms += st.ffn_down_l0_14_ms;
            da.ffn_gu_l15_34_ms += st.ffn_gu_l15_34_ms;
            da.ffn_down_l15_34_ms += st.ffn_down_l15_34_ms;
            da.ffn_other_ms += st.ffn_other_ms;
            da.ple_inject_ms += st.ple_inject_ms;
            da.lm_head_ms += st.lm_head_ms;
            da.total_ms += st.total_ms;
        }
        if (!d_ms.empty()) {
            std::vector<double> sorted = d_ms;
            std::sort(sorted.begin(), sorted.end());
            double p50 = sorted[sorted.size() / 2];
            double p95 = sorted[(95 * sorted.size() + 99) / 100 - 1];
            double n = double(d_ms.size());
            std::cout << "[bench-decode] steps=" << d_ms.size()
                      << " mean_ms=" << (da.total_ms / n)
                      << " tok/s=" << std::setprecision(3) << (1000.0 * n / da.total_ms)
                      << " p50=" << std::setprecision(2) << p50 << " ms p95=" << p95 << " ms\n"
                      << "[breakdown ms/tok] ple=" << da.ple_ms / n
                      << " attn_proj=" << da.attn_proj_ms / n
                      << " attn_core=" << da.attn_core_ms / n
                      << " ffn=" << da.ffn_ms / n
                      << " ple_inj=" << da.ple_inject_ms / n
                      << " lm_head=" << da.lm_head_ms / n
                      << " last_id=" << cur << "\n"
                      << "[ffn-split ms/tok] gu_L0-14=" << da.ffn_gu_l0_14_ms / n
                      << " down_L0-14=" << da.ffn_down_l0_14_ms / n
                      << " gu_L15-34=" << da.ffn_gu_l15_34_ms / n
                      << " down_L15-34=" << da.ffn_down_l15_34_ms / n
                      << " other=" << da.ffn_other_ms / n << "\n";
        }
        print_linux_mem_thermal(std::cerr, "after_bench");
        return 0;
    }

    // Long-context KV decode benchmark: populates L positions with unit-RMS normed K/V then times D real decode steps
    if (bench_kv_len > 0 && bench_kv_d > 0) {
        if (bench_kv_len + bench_kv_d > sess.max_context()) {
            throw std::runtime_error("--bench-kv L+D exceeds --ctx");
        }
        // If L itself already exceeds the auto threshold, promote upfront (mirrors a long prefill);
        // if L <= threshold < L+D, keep FP16 during fill so the decode loop exercises live promotion!
        if (sess.will_promote_for(bench_kv_len)) {
            sess.ensure_kv_capacity(bench_kv_len, 0);
        }
        std::vector<float> kbuf(512), vbuf(512);
        for (int p = 0; p < bench_kv_len; ++p) {
            for (int d = 0; d < 512; ++d) {
                kbuf[size_t(d)] = std::sin(0.013f * float(p + 1) + 0.071f * float(d)) * 0.7f;
                vbuf[size_t(d)] = std::cos(0.017f * float(p + 1) + 0.053f * float(d)) * 0.7f;
            }
            for (int l = 0; l < 15; ++l) {
                sess.write_kv(l, p, kbuf.data(), vbuf.data());
            }
        }
        sess.set_pos(bench_kv_len);
        std::vector<int32_t> base_seq = {2, 105, 2364, 107, 9259, 236764, 67007, 236888};
        std::vector<double> d_ms;
        StepTiming da{};
        int32_t cur = 9259;
        for (int s = 0; s < bench_kv_d; ++s) {
            StepTiming st{};
            cur = engine.decode_step(sess, base_seq[size_t(s) % base_seq.size()], samp, &st);
            d_ms.push_back(st.total_ms);
            da.ple_ms += st.ple_ms;
            da.attn_proj_ms += st.attn_proj_ms;
            da.attn_core_ms += st.attn_core_ms;
            da.ffn_ms += st.ffn_ms;
            da.ple_inject_ms += st.ple_inject_ms;
            da.lm_head_ms += st.lm_head_ms;
            da.total_ms += st.total_ms;
        }
        std::sort(d_ms.begin(), d_ms.end());
        double mean_ms = da.total_ms / bench_kv_d;
        double p50 = d_ms[d_ms.size() / 2];
        double p95 = d_ms[std::min(d_ms.size() - 1, size_t(d_ms.size() * 95 / 100))];
        std::cout << "[bench-kv] kv_len=" << bench_kv_len << " steps=" << bench_kv_d
                  << " kv_mode=" << sess.kv_mode_str()
                  << " kv_mib=" << std::fixed << std::setprecision(2)
                  << (double(sess.kv_bytes()) / (1024.0 * 1024.0))
                  << " mean_ms=" << mean_ms << " tok/s=" << std::setprecision(3) << (1000.0 / mean_ms)
                  << " p50=" << std::setprecision(2) << p50 << " ms p95=" << p95 << " ms\n"
                  << "[breakdown ms/tok] ple=" << da.ple_ms / bench_kv_d
                  << " attn_proj=" << da.attn_proj_ms / bench_kv_d
                  << " attn_core=" << da.attn_core_ms / bench_kv_d
                  << " ffn=" << da.ffn_ms / bench_kv_d
                  << " ple_inj=" << da.ple_inject_ms / bench_kv_d
                  << " lm_head=" << da.lm_head_ms / bench_kv_d
                  << " last_id=" << cur << "\n";
        if (sess.promoted_to_q8()) {
            std::cerr << "[kv-auto] promoted global KV FP16 -> Q8_0 at pos=" << sess.promoted_at_pos()
                      << " (kv=" << std::fixed << std::setprecision(2)
                      << (double(sess.kv_bytes()) / (1024.0 * 1024.0))
                      << " MiB, promote=" << std::setprecision(1) << sess.promote_ms() << " ms)\n";
        }
        print_linux_mem_thermal(std::cerr, "after_bench_kv");
        return 0;
    }

    // Continuous soak test (PLAN.md Section 7 M4 stability)
    if (soak_seconds > 0) {
        auto t_start = Clock::now();
        int minute_idx = 0;
        auto t_min_start = t_start;
        int min_tokens = 0;
        int total_tokens = 0;
        std::vector<double> min_lat;
        std::vector<int32_t> prompt_seq = input_ids;

        int32_t cur = engine.prefill(sess, prompt_seq, samp, true);
        int hidden_slot = 0;
        for (;;) {
            if (sess.pos() >= sess.max_context() - 4 || tok.is_stop_token(cur)) {
                sess.reset();
                cur = engine.prefill(sess, prompt_seq, samp, true);
                hidden_slot = 0;
                continue;
            }
            const int rem_ctx = sess.max_context() - sess.pos();
            const int k_soak = std::max(0, std::min(draft_k, rem_ctx - 1));
            if (engine.has_assistant() && k_soak > 0 && samp.greedy) {
                int32_t dtoks[2]{};
                int nd = engine.draft_assistant(sess, cur, hidden_slot, k_soak, dtoks, draft_min_gap);
                int M = 1 + nd;
                int32_t batch[3] = {cur, dtoks[0], dtoks[1]};
                int32_t tnext[3]{};
                int pos0 = sess.pos();
                auto tr0 = Clock::now();
                engine.verify_step(sess, batch, M, samp, tnext);
                double r_ms = std::chrono::duration<double, std::milli>(Clock::now() - tr0).count();
                min_lat.push_back(r_ms);
                int acc = 0;
                for (int d = 0; d < nd; ++d) {
                    if (tok.is_stop_token(tnext[d])) {
                        cur = tnext[d];
                        sess.set_pos(pos0 + 1 + d);
                        hidden_slot = d;
                        acc = -1;
                        break;
                    }
                    ++min_tokens;
                    ++total_tokens;
                    if (tnext[d] == dtoks[d]) {
                        ++acc;
                    } else {
                        cur = tnext[d];
                        sess.set_pos(pos0 + 1 + d);
                        hidden_slot = d;
                        break;
                    }
                }
                if (acc == nd) {
                    cur = tnext[nd];
                    sess.set_pos(pos0 + M);
                    hidden_slot = nd;
                    if (!tok.is_stop_token(cur)) {
                        ++min_tokens;
                        ++total_tokens;
                    }
                }
            } else {
                StepTiming st{};
                cur = engine.decode_step(sess, cur, samp, &st);
                hidden_slot = 0;
                min_lat.push_back(st.total_ms);
                ++min_tokens;
                ++total_tokens;
            }

            double min_s = std::chrono::duration<double>(Clock::now() - t_min_start).count();
            double tot_s = std::chrono::duration<double>(Clock::now() - t_start).count();
            if (min_s >= 60.0 || tot_s >= double(soak_seconds)) {
                ++minute_idx;
                std::sort(min_lat.begin(), min_lat.end());
                double p50 = min_lat.empty() ? 0 : min_lat[min_lat.size() / 2];
                double p95 = min_lat.empty() ? 0 : min_lat[(95 * min_lat.size() + 99) / 100 - 1];
                std::cout << "[soak min=" << minute_idx << " t=" << std::fixed << std::setprecision(1) << tot_s
                          << "s] tok=" << min_tokens << " tok/s=" << std::setprecision(3) << (double(min_tokens) / min_s)
                          << " p50=" << std::setprecision(2) << p50 << "ms p95=" << p95 << "ms\n" << std::flush;
                print_linux_mem_thermal(std::cout, "soak_sys");
                min_tokens = 0;
                min_lat.clear();
                t_min_start = Clock::now();
                if (tot_s >= double(soak_seconds)) break;
            }
        }
        double tot_s = std::chrono::duration<double>(Clock::now() - t_start).count();
        std::cout << "[soak DONE] total_tokens=" << total_tokens << " elapsed=" << tot_s
                  << "s avg_tok/s=" << (double(total_tokens) / tot_s) << "\n";
        return 0;
    }

    // Multimodal image prompt construction: probe image headers first (<1 ms) so flash KV cache
    // can check for a cache hit BEFORE running the ViT encoder!
    constexpr int32_t kImageTokId = 258880;
    std::vector<VisionImageMeta> img_metas;
    std::vector<int> img_span_start, img_span_end;
    std::vector<int32_t> cache_match_ids = input_ids;

    if (!image_paths.empty()) {
        img_metas.reserve(image_paths.size());
        for (const auto &ip : image_paths) {
            img_metas.push_back(engine.vision().probe_image(ip, vision_tokens));
        }

        // Build formatted chat with <|image> + N*<|image|> + <image|> blocks
        std::string img_blocks_prefix;
        std::string user_text = prompt;
        const bool bake_img_only = (prompt_was_empty && max_tokens == 0 && !kv_save_path.empty());
        if (user_text.empty() && !bake_img_only) {
            user_text = "Describe this image concisely.";
        }
        auto make_block = [&](int n_soft) {
            std::string b = "<|image>";
            b.reserve(size_t(n_soft) * 9 + 16);
            for (int s = 0; s < n_soft; ++s) b += "<|image|>";
            b += "<image|>";
            return b;
        };

        // Count explicit <|image|> placeholders in user_text
        size_t explicit_cnt = 0;
        for (size_t pos = 0; (pos = user_text.find("<|image|>", pos)) != std::string::npos; pos += 9) {
            ++explicit_cnt;
        }
        if (explicit_cnt == image_paths.size()) {
            std::string expanded;
            size_t cur = 0;
            for (size_t k = 0; k < image_paths.size(); ++k) {
                size_t p = user_text.find("<|image|>", cur);
                expanded.append(user_text, cur, p - cur);
                expanded += make_block(img_metas[k].n_soft_tokens);
                cur = p + 9;
            }
            expanded.append(user_text, cur, std::string::npos);
            user_text = std::move(expanded);
        } else {
            for (size_t k = 0; k < image_paths.size(); ++k) {
                img_blocks_prefix += make_block(img_metas[k].n_soft_tokens);
            }
            user_text = img_blocks_prefix + user_text;
        }

        if (bake_img_only) {
            std::string formatted = "<bos>";
            if (!system_prompt.empty()) {
                formatted += "<|turn>system\n" + system_prompt + "<turn|>\n";
            }
            formatted += "<|turn>user\n" + user_text;
            input_ids = tok.encode(formatted, false);
            prefix_only_bake = true;
        } else {
            std::vector<ChatTurn> turns;
            if (!system_prompt.empty()) turns.push_back({"system", system_prompt});
            turns.push_back({"user", user_text});
            std::string formatted = Tokenizer::format_chat(turns, true, false);
            input_ids = tok.encode(formatted, false);
        }

        // Map each image's soft-token span and build unique negative pseudo-IDs for flash KV cache matching
        cache_match_ids = input_ids;
        img_span_start.assign(image_paths.size(), -1);
        img_span_end.assign(image_paths.size(), -1);
        size_t cur_img = 0;
        int cur_slot = 0;
        for (int i = 0; i < int(input_ids.size()); ++i) {
            if (input_ids[size_t(i)] == kImageTokId) {
                if (cur_img >= image_paths.size()) {
                    throw std::runtime_error("more <|image|> tokens than --image arguments");
                }
                if (cur_slot == 0) img_span_start[cur_img] = i;
                cache_match_ids[size_t(i)] = VisionEncoder::pseudo_token_id(img_metas[cur_img].image_key_hash, cur_slot);
                ++cur_slot;
                if (cur_slot == img_metas[cur_img].n_soft_tokens) {
                    img_span_end[cur_img] = i + 1;
                    ++cur_img;
                    cur_slot = 0;
                }
            }
        }
        if (cur_img != image_paths.size() || cur_slot != 0) {
            throw std::runtime_error("image soft-token count mismatch after tokenization");
        }
    }

    CheckpointDumper dumper{dump_dir, !dump_dir.empty()};
    StepTiming t_prefill{};
    KvCacheLoadResult kv_lr{};
    const std::string &load_path = !kv_load_path.empty() ? kv_load_path : kv_cache_path;
    if (!load_path.empty() && !dumper.enabled) {
        kv_lr = sess.load_kv_cache(mv, load_path, &cache_match_ids, samp.greedy && !prefix_only_bake);
        if (kv_lr.hit) {
            std::cerr << "[kv-cache] HIT path=" << load_path
                      << " restored=" << kv_lr.restored_tokens << "/" << input_ids.size()
                      << " (cached=" << kv_lr.cached_tokens << ", exact=" << (kv_lr.exact_hit ? 1 : 0)
                      << ", mode=" << kv_lr.mode << ", read=" << std::fixed << std::setprecision(2)
                      << (double(kv_lr.bytes_read) / (1024.0 * 1024.0)) << " MiB, load="
                      << std::setprecision(1) << kv_lr.load_ms << " ms)\n";
        } else {
            std::cerr << "[kv-cache] MISS path=" << load_path << " reason=" << kv_lr.reason << "\n";
        }
    }

    int32_t next_id = -1;
    const int prefill_skipped = kv_lr.hit ? kv_lr.restored_tokens : 0;
    const bool want_logits = !prefix_only_bake;
    if (kv_lr.hit && kv_lr.exact_hit && want_logits) {
        next_id = kv_lr.last_greedy_id;
        std::cerr << "[prefill] tokens=0 (cached=" << prefill_skipped
                  << ") total=0.00 ms first_id=" << next_id << "\n";
    } else if (prefill_skipped < int(input_ids.size())) {
        std::vector<int32_t> suffix(input_ids.begin() + prefill_skipped, input_ids.end());
        std::vector<VisionEncodeResult> img_results(image_paths.size());
        MultimodalPrefill mm;
        const MultimodalPrefill *mm_ptr = nullptr;
        if (!image_paths.empty()) {
            mm.token_embeds.assign(suffix.size(), nullptr);
            mm.record_ids.assign(cache_match_ids.begin() + prefill_skipped, cache_match_ids.end());
            for (size_t k = 0; k < image_paths.size(); ++k) {
                if (prefill_skipped >= img_span_end[k]) {
                    std::cerr << "[vision] CACHED image=" << image_paths[k]
                              << " soft_tokens=" << img_metas[k].n_soft_tokens
                              << " (skipped ViT via flash KV cache)\n";
                    continue;
                }
                img_results[k] = engine.encode_image(image_paths[k], vision_tokens);
                const auto &r = img_results[k];
                std::cerr << "[vision] image=" << image_paths[k]
                          << " orig=" << r.meta.orig_w << "x" << r.meta.orig_h
                          << " -> " << r.meta.resized_w << "x" << r.meta.resized_h
                          << " patches=" << r.meta.n_patches
                          << " soft_tokens=" << r.meta.n_soft_tokens << " (tier=" << vision_tokens << ")"
                          << " decode=" << std::fixed << std::setprecision(1) << r.decode_resize_ms << " ms"
                          << " vit=" << r.vit_ms << " ms proj=" << r.pool_proj_ms << " ms"
                          << " total=" << r.total_ms << " ms\n";
                for (int abs_i = std::max(prefill_skipped, img_span_start[k]); abs_i < img_span_end[k]; ++abs_i) {
                    int s_idx = abs_i - img_span_start[k];
                    mm.token_embeds[size_t(abs_i - prefill_skipped)] =
                        r.embeddings.data() + size_t(s_idx) * 1536;
                }
            }
            mm_ptr = &mm;
        }
        next_id = engine.prefill(sess, suffix, samp, want_logits, &t_prefill, &dumper, mm_ptr);
        std::cerr << "[prefill] tokens=" << suffix.size();
        if (prefill_skipped > 0) std::cerr << " (cached=" << prefill_skipped << ")";
        std::cerr << " total=" << std::fixed << std::setprecision(2) << t_prefill.total_ms << " ms";
        if (t_prefill.total_ms > 0.0) {
            std::cerr << " (" << (double(suffix.size()) * 1000.0 / t_prefill.total_ms) << " tok/s)";
        }
        std::cerr << " first_id=" << next_id << "\n";
    } else {
        std::cerr << "[prefill] tokens=0 (cached=" << prefill_skipped << ") total=0.00 ms\n";
    }

    if (!kv_cache_path.empty() && (!kv_lr.hit || !kv_lr.exact_hit || kv_lr.restored_tokens < int(input_ids.size()))) {
        auto sr = sess.save_kv_cache(mv, kv_cache_path, 0,
                                     (want_logits && samp.greedy) ? next_id : -1,
                                     want_logits && samp.greedy);
        if (sr.ok) {
            std::cerr << "[kv-cache] SAVED path=" << kv_cache_path
                      << " tokens=" << sr.saved_tokens << " mode=" << sr.mode
                      << " size=" << std::fixed << std::setprecision(2)
                      << (double(sr.bytes_written) / (1024.0 * 1024.0)) << " MiB save="
                      << std::setprecision(1) << sr.save_ms << " ms\n";
        } else {
            std::cerr << "[kv-cache] SAVE_FAILED path=" << kv_cache_path << " err=" << sr.error << "\n";
        }
    }

    if (max_tokens <= 0) {
        if (!kv_save_path.empty()) {
            auto sr = sess.save_kv_cache(mv, kv_save_path, 0,
                                         (want_logits && samp.greedy) ? next_id : -1,
                                         want_logits && samp.greedy);
            if (sr.ok) {
                std::cerr << "[kv-save] SAVED path=" << kv_save_path
                          << " tokens=" << sr.saved_tokens << " mode=" << sr.mode
                          << " size=" << std::fixed << std::setprecision(2)
                          << (double(sr.bytes_written) / (1024.0 * 1024.0)) << " MiB save="
                          << std::setprecision(1) << sr.save_ms << " ms\n";
            } else {
                std::cerr << "[kv-save] SAVE_FAILED path=" << kv_save_path << " err=" << sr.error << "\n";
                return 1;
            }
        }
        return 0;
    }

    Utf8StreamDecoder stream(tok, true);
    std::vector<int32_t> history = input_ids;
    std::vector<int32_t> generated;
    std::vector<double> step_ms;
    StepTiming decode_accum{};
    LookupDraft draft{spec_lookup, 3, 8};
    int draft_rounds = 0, draft_proposed = 0, draft_accepted = 0;
    double draft_ms_total = 0.0;
    int hidden_slot = 0;

    auto t_first_tok = Clock::now();
    // Emit first token from prefill
    if (!tok.is_stop_token(next_id)) {
        generated.push_back(next_id);
        std::cout << stream.push(next_id) << std::flush;
    } else {
        std::cout << "\n";
        return 0;
    }

    while (int(generated.size()) < max_tokens && sess.pos() < sess.max_context()) {
        int32_t cur_tok = generated.back();
        int32_t draft_toks[2]{};
        int nd = 0;
        const int rem_out = max_tokens - int(generated.size());
        const int rem_ctx = sess.max_context() - sess.pos();
        const bool use_asst = engine.has_assistant() && draft_k > 0 && samp.greedy;
        if (use_asst) {
            const int k_eff = std::max(0, std::min({draft_k, rem_out - 1, rem_ctx - 1}));
            if (k_eff > 0) {
                auto td0 = Clock::now();
                nd = engine.draft_assistant(sess, cur_tok, hidden_slot, k_eff, draft_toks,
                                            draft_min_gap, use_rerank ? &history : nullptr);
                draft_ms_total += std::chrono::duration<double, std::milli>(Clock::now() - td0).count();
            }
        } else if (spec_lookup > 0 && samp.greedy) {
            const int k_eff = std::max(0, std::min({spec_lookup, rem_out - 1, rem_ctx - 1}));
            if (k_eff > 0) {
                LookupDraft ld{k_eff, draft.min_ngram, draft.max_ngram};
                nd = ld.propose(history, cur_tok, draft_toks);
            }
        }

        if (nd > 0) {
            int M = 1 + nd;
            int32_t batch[3] = {cur_tok, draft_toks[0], draft_toks[1]};
            int32_t target_next[3]{};
            int pos_before = sess.pos();
            StepTiming st{};
            engine.verify_step(sess, batch, M, samp, target_next, &st);
            step_ms.push_back(st.total_ms);
            decode_accum.ple_ms += st.ple_ms;
            decode_accum.attn_proj_ms += st.attn_proj_ms;
            decode_accum.attn_core_ms += st.attn_core_ms;
            decode_accum.ffn_ms += st.ffn_ms;
            decode_accum.ffn_gu_l0_14_ms += st.ffn_gu_l0_14_ms;
            decode_accum.ffn_down_l0_14_ms += st.ffn_down_l0_14_ms;
            decode_accum.ffn_gu_l15_34_ms += st.ffn_gu_l15_34_ms;
            decode_accum.ffn_down_l15_34_ms += st.ffn_down_l15_34_ms;
            decode_accum.ffn_other_ms += st.ffn_other_ms;
            decode_accum.ple_inject_ms += st.ple_inject_ms;
            decode_accum.lm_head_ms += st.lm_head_ms;
            decode_accum.total_ms += st.total_ms;

            ++draft_rounds;
            draft_proposed += nd;
            history.push_back(cur_tok);

            int accepted = 0;
            bool stopped = false;
            for (int d = 0; d < nd; ++d) {
                int32_t t_id = target_next[d];
                if (tok.is_stop_token(t_id)) {
                    sess.set_pos(pos_before + 1 + d);
                    hidden_slot = d;
                    stopped = true;
                    break;
                }
                generated.push_back(t_id);
                std::cout << stream.push(t_id) << std::flush;
                if (int(generated.size()) >= max_tokens) {
                    sess.set_pos(pos_before + 1 + d);
                    hidden_slot = d;
                    stopped = true;
                    break;
                }
                if (t_id == draft_toks[d]) {
                    ++accepted;
                    ++draft_accepted;
                    history.push_back(t_id);
                } else {
                    sess.set_pos(pos_before + 1 + d);
                    hidden_slot = d;
                    break;
                }
            }
            if (stopped) break;
            if (accepted == nd) {
                hidden_slot = nd;
                int32_t bonus = target_next[nd];
                if (tok.is_stop_token(bonus)) {
                    sess.set_pos(pos_before + M);
                    break;
                }
                if (int(generated.size()) < max_tokens) {
                    generated.push_back(bonus);
                    std::cout << stream.push(bonus) << std::flush;
                }
            }
        } else {
            history.push_back(cur_tok);
            StepTiming st{};
            int32_t out_id = engine.decode_step(sess, cur_tok, samp, &st);
            hidden_slot = 0;
            step_ms.push_back(st.total_ms);
            decode_accum.ple_ms += st.ple_ms;
            decode_accum.attn_proj_ms += st.attn_proj_ms;
            decode_accum.attn_core_ms += st.attn_core_ms;
            decode_accum.ffn_ms += st.ffn_ms;
            decode_accum.ffn_gu_l0_14_ms += st.ffn_gu_l0_14_ms;
            decode_accum.ffn_down_l0_14_ms += st.ffn_down_l0_14_ms;
            decode_accum.ffn_gu_l15_34_ms += st.ffn_gu_l15_34_ms;
            decode_accum.ffn_down_l15_34_ms += st.ffn_down_l15_34_ms;
            decode_accum.ffn_other_ms += st.ffn_other_ms;
            decode_accum.ple_inject_ms += st.ple_inject_ms;
            decode_accum.lm_head_ms += st.lm_head_ms;
            decode_accum.total_ms += st.total_ms;

            if (tok.is_stop_token(out_id)) break;
            generated.push_back(out_id);
            std::cout << stream.push(out_id) << std::flush;
        }
    }
    std::cout << stream.flush() << "\n";

    if (generated.size() >= 2) {
        double decode_elapsed_s = std::chrono::duration<double>(Clock::now() - t_first_tok).count();
        std::vector<double> sorted = step_ms;
        std::sort(sorted.begin(), sorted.end());
        double p50 = sorted[sorted.size() / 2];
        double p95 = sorted[(95 * sorted.size() + 99) / 100 - 1];
        double n_emitted_after_first = double(generated.size() - 1);
        double n_rounds = double(step_ms.size());
        std::cerr << "[decode] emitted=" << generated.size()
                  << " rounds=" << step_ms.size()
                  << " tok/s=" << std::fixed << std::setprecision(3) << (n_emitted_after_first / decode_elapsed_s)
                  << " round_p50=" << std::setprecision(2) << p50 << " ms"
                  << " round_p95=" << p95 << " ms\n"
                  << "[breakdown ms/round] ple=" << decode_accum.ple_ms / n_rounds
                  << " attn_proj=" << decode_accum.attn_proj_ms / n_rounds
                  << " attn_core=" << decode_accum.attn_core_ms / n_rounds
                  << " ffn=" << decode_accum.ffn_ms / n_rounds
                  << " ple_inj=" << decode_accum.ple_inject_ms / n_rounds
                  << " lm_head=" << decode_accum.lm_head_ms / n_rounds << "\n"
                  << "[ffn-split ms/round] gu_L0-14=" << decode_accum.ffn_gu_l0_14_ms / n_rounds
                  << " down_L0-14=" << decode_accum.ffn_down_l0_14_ms / n_rounds
                  << " gu_L15-34=" << decode_accum.ffn_gu_l15_34_ms / n_rounds
                  << " down_L15-34=" << decode_accum.ffn_down_l15_34_ms / n_rounds
                  << " other=" << decode_accum.ffn_other_ms / n_rounds << "\n";
        if (draft_rounds > 0) {
            std::cerr << "[" << (engine.has_assistant() ? "assistant" : "spec-lookup") << "] rounds=" << draft_rounds
                      << " proposed=" << draft_proposed
                      << " accepted=" << draft_accepted
                      << " accept_rate=" << std::setprecision(1)
                      << (100.0 * double(draft_accepted) / double(draft_proposed)) << "%"
                      << " avg_commit=" << std::setprecision(2) << (n_emitted_after_first / n_rounds)
                      << " draft_ms/round=" << (draft_ms_total / double(draft_rounds)) << "\n";
        }
    }
    if (sess.promoted_to_q8()) {
        std::cerr << "[kv-auto] promoted global KV FP16 -> Q8_0 at pos=" << sess.promoted_at_pos()
                  << " (kv=" << std::fixed << std::setprecision(2)
                  << (double(sess.kv_bytes()) / (1024.0 * 1024.0))
                  << " MiB, promote=" << std::setprecision(1) << sess.promote_ms() << " ms)\n";
    }
    if (!kv_save_path.empty()) {
        auto sr = sess.save_kv_cache(mv, kv_save_path, hidden_slot, -1, false);
        if (sr.ok) {
            std::cerr << "[kv-save] SAVED session path=" << kv_save_path
                      << " tokens=" << sr.saved_tokens << " mode=" << sr.mode
                      << " size=" << std::fixed << std::setprecision(2)
                      << (double(sr.bytes_written) / (1024.0 * 1024.0)) << " MiB save="
                      << std::setprecision(1) << sr.save_ms << " ms\n";
        } else {
            std::cerr << "[kv-save] SAVE_FAILED path=" << kv_save_path << " err=" << sr.error << "\n";
        }
    }
    print_linux_mem_thermal(std::cerr, "after_decode");
    return 0;
} catch (const std::exception &e) {
    std::cerr << "FATAL: " << e.what() << "\n";
    return 1;
}
