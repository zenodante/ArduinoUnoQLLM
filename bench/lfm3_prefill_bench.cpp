// LFM3-1.7B Prefill Benchmark & Controlled ABBA Driver (P0-P6).
#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <iomanip>
#include <iostream>
#include <sstream>
#include <stdexcept>
#include <string>
#include <vector>

#include <sys/resource.h>

#include "lfm3/forward.hpp"
#include "lfm3/model_view.hpp"
#include "lfm3/session.hpp"
#include "lfm3/text.hpp"

using namespace lfm3;

namespace {

uint64_t fnv1a_ids(const std::vector<int32_t> &ids, size_t n) {
    uint64_t h = 14695981039346656037ULL;
    for (size_t i = 0; i < n; ++i) {
        uint32_t v = uint32_t(ids[i]);
        for (int b = 0; b < 4; ++b) {
            h ^= uint64_t((v >> (b * 8)) & 0xFFu);
            h *= 1099511628211ULL;
        }
    }
    return h;
}

std::string read_first_line(const std::string &path) {
    std::ifstream ifs(path);
    std::string line;
    if (ifs && std::getline(ifs, line)) return line;
    return "";
}

std::string read_proc_field(const std::string &path, const std::string &prefix) {
    std::ifstream ifs(path);
    std::string line;
    while (std::getline(ifs, line)) {
        if (line.rfind(prefix, 0) == 0) {
            size_t p = prefix.size();
            while (p < line.size() && (line[p] == ' ' || line[p] == '\t')) ++p;
            return line.substr(p);
        }
    }
    return "";
}

void log_sys_telemetry(const char *tag) {
    struct rusage ru{};
    getrusage(RUSAGE_SELF, &ru);
    std::string freq = read_first_line("/sys/devices/system/cpu/cpu0/cpufreq/scaling_cur_freq");
    std::string temp_str;
    for (int z = 0; z < 16; ++z) {
        std::string t = read_first_line("/sys/class/thermal/thermal_zone" + std::to_string(z) + "/temp");
        if (!t.empty()) {
            std::string ty = read_first_line("/sys/class/thermal/thermal_zone" + std::to_string(z) + "/type");
            if (ty.find("cpu") != std::string::npos || ty.find("tsens") != std::string::npos || temp_str.empty()) {
                temp_str = ty + "=" + t;
                if (ty.find("cpu") != std::string::npos) break;
            }
        }
    }
    std::string rss = read_proc_field("/proc/self/status", "VmRSS:");
    std::string mem_avail = read_proc_field("/proc/meminfo", "MemAvailable:");
    std::string swap_free = read_proc_field("/proc/meminfo", "SwapFree:");
    std::cerr << "[sys " << tag << "]"
              << " freq_khz=" << (freq.empty() ? "N/A" : freq)
              << " temp=" << (temp_str.empty() ? "N/A" : temp_str)
              << " rss=" << (rss.empty() ? "N/A" : rss)
              << " mem_avail=" << (mem_avail.empty() ? "N/A" : mem_avail)
              << " swap_free=" << (swap_free.empty() ? "N/A" : swap_free)
              << " majflt=" << ru.ru_majflt
              << " minflt=" << ru.ru_minflt << "\n";
}

std::string build_corpus(const std::string &kind) {
    std::string unit;
    if (kind == "zh") {
        unit = "请结合边缘计算与嵌入式人工智能的特点，简明分析在四核 Cortex-A53 设备上部署混合架构大语言模型时的内存带宽、缓存局部性与首字延迟优化思路。\n";
    } else if (kind == "en") {
        unit = "Explain how hybrid short-convolution and grouped-query attention language models balance memory bandwidth, cache locality, and time-to-first-token on quad-core Cortex-A53 embedded boards.\n";
    } else if (kind == "code") {
        unit = "static inline void matvec_tile(const uint8_t *w, const int8_t *x, float *y, int k) { float acc = 0.0f; for (int i = 0; i < k; ++i) acc += float(w[i]) * float(x[i]); y[0] += acc; }\n";
    } else if (kind == "json") {
        unit = "{\"device\":\"uno-q\",\"cpu\":\"cortex-a53\",\"cores\":4,\"ram_gb\":4,\"model\":\"LFM3-1.7B\",\"layers\":{\"conv\":13,\"swa\":5,\"global\":6},\"kv\":\"fp16\"}\n";
    } else {
        unit = "请根据以下技术文档，用中文解释嵌入式人工智能与边缘计算如何结合。 The LFM3 model uses grouped query attention and gated convolutions.\n";
    }
    std::string out;
    out.reserve(unit.size() * 140);
    for (int i = 0; i < 140; ++i) out += unit;
    return out;
}

std::vector<int> parse_csv_ints(const std::string &s) {
    std::vector<int> out;
    std::stringstream ss(s);
    std::string item;
    while (std::getline(ss, item, ',')) {
        if (!item.empty()) out.push_back(std::stoi(item));
    }
    return out;
}

double percentile(std::vector<double> v, double p) {
    if (v.empty()) return 0.0;
    std::sort(v.begin(), v.end());
    const double idx = p * double(v.size() - 1);
    const size_t lo = size_t(std::floor(idx));
    const size_t hi = std::min(v.size() - 1, lo + 1);
    const double frac = idx - double(lo);
    return v[lo] * (1.0 - frac) + v[hi] * frac;
}

const char *kv_label(KvPrecision kv) {
    switch (kv) {
        case KvPrecision::Auto: return "auto";
        case KvPrecision::FP16: return "fp16";
        case KvPrecision::Q8_0: return "q8";
        case KvPrecision::FP32: return "fp32";
        case KvPrecision::GlobalQ8SwaFP16: return "q8_fp16";
    }
    return "unknown";
}

struct RunConfig {
    std::string name;
    EngineOptions opts;
};

void print_usage() {
    std::cerr
        << "usage: lfm3_prefill_bench --model <path> [options]\n"
        << "  --pack-cache <path>        Optional packed weight mmap sidecar\n"
        << "  --threads <N>              Threads (default 4)\n"
        << "  --pin                      Pin threads to CPU cores\n"
        << "  --kv <fp16|auto|q8>        KV precision (default fp16)\n"
        << "  --kv-q8-threshold <N>      Auto KV threshold (default 2048)\n"
        << "  --max-context <N>          Max context (default 4096)\n"
        << "  --chunk-size <N>           Baseline prefill chunk size B (default 8)\n"
        << "  --no-prune-tail            Disable tail layer pruning\n"
        << "  --down-ktile <N>           Down K tile (default 1536)\n"
        << "  --prefill-tile <2|4|8>     Baseline prefill FFN tile M (default 2)\n"
        << "  --prefill-asm              Enable P2 asm on baseline\n"
        << "  --prefill-a8x4             Enable P3.1 BlockA8x4 on baseline\n"
        << "  --prefill-conv-shared      Enable P3.4 ShortConv shared-unpack on baseline\n"
        << "  --prefill-attn-shared      Enable P3.4 Attn shared-unpack on baseline\n"
        << "  --prefill-down-sub-ktile <N> Enable P3.2 logical Down K sub-tile on baseline\n"
        << "  --prefill-adaptive-tail    Enable P3.3 adaptive tail scheduling on baseline\n"
        << "  --prefill-gqa-dual         Enable P4 dual-query global GQA on baseline\n"
        << "  --no-prefill-gu-shared     Disable Gate/Up shared-unpack on baseline\n"
        << "  --no-prefill-down-shared   Disable Down shared-unpack on baseline\n"
        << "  --lengths <csv>            Prompt lengths (default 39,88,128,168)\n"
        << "  --prompt-kind <mixed|zh|en|code|json> (default mixed)\n"
        << "  --warmup <N>               Warmup runs before timing (default 2)\n"
        << "  --trials <N>               Timed trials per length (single mode, default 5)\n"
        << "  --abba <G>                 ABBA comparison groups (each group runs A,B,B,A -> 2*G trials/cfg)\n"
        << "  --cand-name <str>          Candidate label in ABBA mode (default B)\n"
        << "  --cand-chunk-size <N>      Candidate chunk size B\n"
        << "  --cand-tile <2|4|8>        Candidate prefill FFN tile M\n"
        << "  --cand-asm <0|1>           Candidate P2 asm flag\n"
        << "  --cand-a8x4 <0|1>          Candidate P3.1 BlockA8x4 flag\n"
        << "  --cand-conv-shared <0|1>   Candidate P3.4 ShortConv flag\n"
        << "  --cand-attn-shared <0|1>   Candidate P3.4 Attn flag\n"
        << "  --cand-down-sub-ktile <N>  Candidate P3.2 Down K sub-tile\n"
        << "  --cand-adaptive-tail <0|1> Candidate P3.3 adaptive tail flag\n"
        << "  --cand-gqa-dual <0|1>      Candidate P4 dual-query GQA flag\n"
        << "  --cand-gu-shared <0|1>     Candidate Gate/Up shared-unpack flag\n"
        << "  --cand-down-shared <0|1>   Candidate Down shared-unpack flag\n"
        << "  --profile                  Record per-operator StepTiming breakdown\n"
        << "  --check-logits             Enable keep_full_logits and report logit_diff vs ref\n"
        << "  --p5-bench                 Run P5 multi-boundary PrefixSnapshotCache benchmark & verification\n"
        << "  --order-tag <str>          Label for CSV 'order' column in single mode (default A)\n";
}

}  // namespace

int main(int argc, char **argv) try {
    std::string model_path;
    EngineOptions base_opts;
    SessionConfig scfg;
    scfg.kv_precision = KvPrecision::FP16;
    scfg.max_context = 4096;
    std::vector<int> lengths = {39, 88, 128, 168};
    std::string prompt_kind = "mixed";
    int warmup = 2;
    int trials = 5;
    int abba_groups = 0;
    bool profile = false;
    bool check_logits = false;
    bool p5_bench = false;
    std::string order_tag = "A";

    std::string cand_name = "B";
    int cand_chunk_size = -1;
    int cand_tile = -1;
    int cand_asm = -1;
    int cand_a8x4 = -1;
    int cand_conv_shared = -1;
    int cand_attn_shared = -1;
    int cand_down_sub_ktile = -1;
    int cand_adaptive_tail = -1;
    int cand_gqa_dual = -1;
    int cand_gu_shared = -1;
    int cand_down_shared = -1;

    for (int i = 1; i < argc; ++i) {
        std::string a = argv[i];
        auto need = [&](const char *flag) -> std::string {
            if (i + 1 >= argc) throw std::runtime_error(std::string("missing argument for ") + flag);
            return argv[++i];
        };
        if (a == "--model" || a == "-m") model_path = need("--model");
        else if (a == "--pack-cache") base_opts.pack_cache_path = need("--pack-cache");
        else if (a == "--threads" || a == "-t") base_opts.threads = std::stoi(need("--threads"));
        else if (a == "--pin") base_opts.pin_threads = true;
        else if (a == "--kv") {
            std::string k = need("--kv");
            if (k == "auto") scfg.kv_precision = KvPrecision::Auto;
            else if (k == "fp16") scfg.kv_precision = KvPrecision::FP16;
            else if (k == "q8") scfg.kv_precision = KvPrecision::Q8_0;
            else if (k == "fp32") scfg.kv_precision = KvPrecision::FP32;
            else throw std::runtime_error("unknown kv: " + k);
        } else if (a == "--kv-q8-threshold") scfg.kv_q8_threshold = std::stoi(need("--kv-q8-threshold"));
        else if (a == "--max-context") scfg.max_context = std::stoi(need("--max-context"));
        else if (a == "--chunk-size") base_opts.chunk_size = std::stoi(need("--chunk-size"));
        else if (a == "--no-prune-tail") base_opts.prune_tail_layers = false;
        else if (a == "--down-ktile") base_opts.down_k_tile = std::stoi(need("--down-ktile"));
        else if (a == "--prefill-tile") base_opts.prefill_tile = std::stoi(need("--prefill-tile"));
        else if (a == "--prefill-asm") base_opts.prefill_asm = true;
        else if (a == "--no-prefill-asm") base_opts.prefill_asm = false;
        else if (a == "--prefill-a8x4") base_opts.prefill_a8x4 = true;
        else if (a == "--no-prefill-a8x4") base_opts.prefill_a8x4 = false;
        else if (a == "--prefill-conv-shared") base_opts.prefill_conv_shared = true;
        else if (a == "--no-prefill-conv-shared") base_opts.prefill_conv_shared = false;
        else if (a == "--prefill-attn-shared") base_opts.prefill_attn_shared = true;
        else if (a == "--no-prefill-attn-shared") base_opts.prefill_attn_shared = false;
        else if (a == "--prefill-down-sub-ktile") base_opts.prefill_down_sub_ktile = std::stoi(need("--prefill-down-sub-ktile"));
        else if (a == "--prefill-adaptive-tail") base_opts.prefill_adaptive_tail = true;
        else if (a == "--no-prefill-adaptive-tail") base_opts.prefill_adaptive_tail = false;
        else if (a == "--prefill-gqa-dual") base_opts.prefill_gqa_dual = true;
        else if (a == "--no-prefill-gqa-dual") base_opts.prefill_gqa_dual = false;
        else if (a == "--no-prefill-gu-shared") base_opts.prefill_ffn_gu_shared = false;
        else if (a == "--no-prefill-down-shared") base_opts.prefill_ffn_down_shared = false;
        else if (a == "--lengths") lengths = parse_csv_ints(need("--lengths"));
        else if (a == "--prompt-kind") prompt_kind = need("--prompt-kind");
        else if (a == "--warmup") warmup = std::stoi(need("--warmup"));
        else if (a == "--trials") trials = std::stoi(need("--trials"));
        else if (a == "--abba") abba_groups = std::stoi(need("--abba"));
        else if (a == "--cand-name") cand_name = need("--cand-name");
        else if (a == "--cand-chunk-size") cand_chunk_size = std::stoi(need("--cand-chunk-size"));
        else if (a == "--cand-tile") cand_tile = std::stoi(need("--cand-tile"));
        else if (a == "--cand-asm") cand_asm = std::stoi(need("--cand-asm"));
        else if (a == "--cand-a8x4") cand_a8x4 = std::stoi(need("--cand-a8x4"));
        else if (a == "--cand-conv-shared") cand_conv_shared = std::stoi(need("--cand-conv-shared"));
        else if (a == "--cand-attn-shared") cand_attn_shared = std::stoi(need("--cand-attn-shared"));
        else if (a == "--cand-down-sub-ktile") cand_down_sub_ktile = std::stoi(need("--cand-down-sub-ktile"));
        else if (a == "--cand-adaptive-tail") cand_adaptive_tail = std::stoi(need("--cand-adaptive-tail"));
        else if (a == "--cand-gqa-dual") cand_gqa_dual = std::stoi(need("--cand-gqa-dual"));
        else if (a == "--cand-gu-shared") cand_gu_shared = std::stoi(need("--cand-gu-shared"));
        else if (a == "--cand-down-shared") cand_down_shared = std::stoi(need("--cand-down-shared"));
        else if (a == "--profile") profile = true;
        else if (a == "--check-logits") check_logits = true;
        else if (a == "--p5-bench") p5_bench = true;
        else if (a == "--order-tag") order_tag = need("--order-tag");
        else if (a == "--help" || a == "-h") { print_usage(); return 0; }
        else throw std::runtime_error("unknown option: " + a);
    }
    if (model_path.empty()) {
        print_usage();
        return 1;
    }

    base_opts.keep_full_logits = check_logits;
    EngineOptions cand_opts = base_opts;
    if (cand_chunk_size > 0) cand_opts.chunk_size = cand_chunk_size;
    if (cand_tile > 0) cand_opts.prefill_tile = cand_tile;
    if (cand_asm >= 0) cand_opts.prefill_asm = (cand_asm != 0);
    if (cand_a8x4 >= 0) cand_opts.prefill_a8x4 = (cand_a8x4 != 0);
    if (cand_conv_shared >= 0) cand_opts.prefill_conv_shared = (cand_conv_shared != 0);
    if (cand_attn_shared >= 0) cand_opts.prefill_attn_shared = (cand_attn_shared != 0);
    if (cand_down_sub_ktile >= 0) cand_opts.prefill_down_sub_ktile = cand_down_sub_ktile;
    if (cand_adaptive_tail >= 0) cand_opts.prefill_adaptive_tail = (cand_adaptive_tail != 0);
    if (cand_gqa_dual >= 0) cand_opts.prefill_gqa_dual = (cand_gqa_dual != 0);
    if (cand_gu_shared >= 0) cand_opts.prefill_ffn_gu_shared = (cand_gu_shared != 0);
    if (cand_down_shared >= 0) cand_opts.prefill_ffn_down_shared = (cand_down_shared != 0);

    auto t_load0 = std::chrono::steady_clock::now();
    ModelView mv;
    mv.open(model_path);
    Tokenizer tok;
    tok.init(mv);
    Engine eng;
    eng.init(mv, base_opts);
    const double load_ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t_load0).count();

    int max_p = p5_bench ? 2064 : 32;
    for (int p : lengths) max_p = std::max(max_p, p);
    if (scfg.max_context < max_p + 16) scfg.max_context = max_p + 16;

    Session sess;
    sess.init(mv, scfg);
    SamplingParams samp;
    samp.greedy = true;

    std::string corpus = build_corpus(prompt_kind);
    auto all_ids = tok.encode(corpus, false);
    if (int(all_ids.size()) < max_p) {
        throw std::runtime_error("corpus tokenized to " + std::to_string(all_ids.size()) +
                                 " < max requested P=" + std::to_string(max_p));
    }

    std::cerr << "[meta] model_fp=" << std::hex << mv.fingerprint() << std::dec
              << " load_ms=" << std::fixed << std::setprecision(2) << load_ms
              << " pack_ms=" << eng.init_pack_ms()
              << " threads=" << base_opts.threads
              << " pin=" << (base_opts.pin_threads ? 1 : 0)
              << " base(B=" << base_opts.chunk_size << ",M=" << base_opts.prefill_tile
              << ",gu=" << (base_opts.prefill_ffn_gu_shared ? 1 : 0)
              << ",dn=" << (base_opts.prefill_ffn_down_shared ? 1 : 0) << ")";
    if (abba_groups > 0) {
        std::cerr << " cand[" << cand_name << "](B=" << cand_opts.chunk_size
                  << ",M=" << cand_opts.prefill_tile
                  << ",gu=" << (cand_opts.prefill_ffn_gu_shared ? 1 : 0)
                  << ",dn=" << (cand_opts.prefill_ffn_down_shared ? 1 : 0) << ")"
                  << " abba=" << abba_groups;
    }
    std::cerr << " K_tile=" << base_opts.down_k_tile
              << " kv=" << kv_label(scfg.kv_precision)
              << " prune=" << (base_opts.prune_tail_layers ? 1 : 0)
              << " profile=" << (profile ? 1 : 0)
              << " check_logits=" << (check_logits ? 1 : 0)
              << " prompt_kind=" << prompt_kind
              << " ids_hash=" << std::hex << fnv1a_ids(all_ids, size_t(max_p)) << std::dec << "\n";
    log_sys_telemetry("start");

    if (p5_bench) {
        // P5 benchmark & equivalence verification:
        // Cases: (R=128, N=20), (R=253, N=11), (R=2040, N=16), exact hit (R=128, N=0), mismatch fallback!
        std::cerr << "=== P5 Multi-Boundary PrefixSnapshotCache Benchmark ===\n";
        std::cout << "case,P,R,N,cold_ttft_ms,warm_ttft_ms,cold_vis_ms,warm_vis_ms,put_ms,lookup_ms,restore_ms,conv_swa_mib,shared_global_mib,total_cache_mib,cont64_diff\n";
        PrefixSnapshotCache cache(64ULL * 1024ULL * 1024ULL);
        Session s_cold, s_warm;
        s_cold.init(mv, scfg);
        s_warm.init(mv, scfg);

        struct P5Case { const char *name; int R; int N; int cont_steps; };
        const P5Case cases[] = {
            {"sys128_add20", 128, 20, 64},
            {"turn253_add11", 253, 11, 64},
            {"long2040_add16", 2040, 16, 16},
        };
        for (const auto &c : cases) {
            std::vector<int32_t> full_ids(all_ids.begin(), all_ids.begin() + size_t(c.R + c.N));
            std::vector<int32_t> pfx_ids(all_ids.begin(), all_ids.begin() + size_t(c.R));

            // 1. Cold compute full prompt & continue cont_steps tokens
            s_cold.reset();
            auto cr = eng.generate_from_prompt(s_cold, tok, full_ids, c.cont_steps, samp, 0, false);

            // 2. Build prefix snapshot at boundary R and store in cache
            s_warm.reset();
            (void)eng.prefill(s_warm, pfx_ids, samp, true, nullptr, nullptr);
            cache.put(s_warm, c.name, c.R == 128);
            auto st_after_put = cache.stats();

            // 3. Warm request from clean session using PrefixSnapshotCache
            s_warm.reset();
            auto t_req0 = std::chrono::steady_clock::now();
            auto wr = eng.generate_from_prompt(s_warm, tok, full_ids, c.cont_steps, samp, 0, false,
                                               nullptr, nullptr, nullptr, nullptr, nullptr, &cache);
            (void)t_req0;
            auto st_after_hit = cache.stats();
            if (wr.restored_tokens != c.R) {
                throw std::runtime_error(std::string("P5 expected restored=") + std::to_string(c.R) +
                                         " got " + std::to_string(wr.restored_tokens));
            }
            int diff = 0;
            const size_t min_len = std::min(cr.generated_ids.size(), wr.generated_ids.size());
            if (cr.generated_ids.size() != wr.generated_ids.size()) diff += 1000;
            for (size_t i = 0; i < min_len; ++i) diff += (cr.generated_ids[i] != wr.generated_ids[i]);

            std::cout << c.name << "," << (c.R + c.N) << "," << c.R << "," << c.N << ","
                      << std::fixed << std::setprecision(2)
                      << cr.first_token_ms << "," << wr.first_token_ms << ","
                      << cr.first_visible_ms << "," << wr.first_visible_ms << ","
                      << st_after_put.last_put_ms << "," << st_after_hit.last_lookup_ms << ","
                      << st_after_hit.last_restore_ms << ","
                      << (double(st_after_hit.conv_swa_bytes) / (1024.0 * 1024.0)) << ","
                      << (double(st_after_hit.shared_global_bytes) / (1024.0 * 1024.0)) << ","
                      << (double(st_after_hit.total_bytes) / (1024.0 * 1024.0)) << ","
                      << diff << "\n";
            std::cerr << "[p5 " << c.name << "] cold_ttft=" << cr.first_token_ms
                      << " ms -> warm_ttft=" << wr.first_token_ms << " ms ("
                      << std::setprecision(1) << (cr.first_token_ms / std::max(0.01, wr.first_token_ms)) << "x)"
                      << " restore=" << std::setprecision(2) << st_after_hit.last_restore_ms << " ms"
                      << " cache=" << (double(st_after_hit.total_bytes) / (1024.0 * 1024.0)) << " MiB"
                      << " (conv_swa=" << (double(st_after_hit.conv_swa_bytes) / (1024.0 * 1024.0))
                      << " global_shared=" << (double(st_after_hit.shared_global_bytes) / (1024.0 * 1024.0))
                      << " pages=" << st_after_hit.unique_global_pages << ")"
                      << " cont_diff=" << diff << "\n";
        }
        // 4. Exact hit (R=128, N=0)
        {
            std::vector<int32_t> pfx128(all_ids.begin(), all_ids.begin() + 128);
            s_warm.reset();
            auto er = eng.generate_from_prompt(s_warm, tok, pfx128, 1, samp, 0, false,
                                               nullptr, nullptr, nullptr, nullptr, nullptr, &cache);
            auto st = cache.stats();
            std::cout << "exact_hit_128,128,128,0,," << std::fixed << std::setprecision(2)
                      << er.first_token_ms << ",," << er.first_visible_ms << ",,"
                      << st.last_lookup_ms << "," << st.last_restore_ms << ","
                      << (double(st.conv_swa_bytes) / (1024.0 * 1024.0)) << ","
                      << (double(st.shared_global_bytes) / (1024.0 * 1024.0)) << ","
                      << (double(st.total_bytes) / (1024.0 * 1024.0)) << ",0\n";
            std::cerr << "[p5 exact_hit_128] exact=" << er.exact_prefix_hit
                      << " restored=" << er.restored_tokens
                      << " ttft=" << er.first_token_ms << " ms first_vis=" << er.first_visible_ms << " ms\n";
        }
        // 5. Prefix mismatch fallback
        {
            std::vector<int32_t> mis(all_ids.begin(), all_ids.begin() + 40);
            mis[0] = (mis[0] + 1) % kVocabSize;
            s_warm.reset();
            auto mr = eng.generate_from_prompt(s_warm, tok, mis, 1, samp, 0, false,
                                               nullptr, nullptr, nullptr, nullptr, nullptr, &cache);
            std::cerr << "[p5 mismatch_40] restored=" << mr.restored_tokens
                      << " ttft=" << mr.first_token_ms << " ms (clean cold fallback)\n";
        }
        log_sys_telemetry("end");
        return 0;
    }

    // Warmup both baseline and candidate paths
    {
        std::vector<int32_t> wids(all_ids.begin(), all_ids.begin() + std::min(32, int(all_ids.size())));
        for (int w = 0; w < warmup; ++w) {
            eng.set_prefill_runtime_options(base_opts);
            sess.reset();
            (void)eng.prefill(sess, wids, samp, true, nullptr, nullptr);
            if (abba_groups > 0) {
                eng.set_prefill_runtime_options(cand_opts);
                sess.reset();
                (void)eng.prefill(sess, wids, samp, true, nullptr, nullptr);
            }
        }
    }

    std::cout << "P,R,N,B,M,K_tile,kv,prune,trial,order,prefill_ms,ffn_ms,ffn_gu_ms,ffn_down_ms,conv_ms,proj_ms,gqa_ms,head_ms,other_ms,ttft_ms,first_visible_ms,logit_diff,top1_diff\n";

    std::vector<RunConfig> cfgs;
    cfgs.push_back({order_tag, base_opts});
    if (abba_groups > 0) cfgs.push_back({cand_name, cand_opts});

    for (int P : lengths) {
        std::vector<int32_t> pids(all_ids.begin(), all_ids.begin() + size_t(P));
        std::vector<int> schedule;
        if (abba_groups > 0) {
            for (int g = 0; g < abba_groups; ++g) {
                schedule.push_back(0);
                schedule.push_back(1);
                schedule.push_back(1);
                schedule.push_back(0);
            }
        } else {
            for (int tr = 0; tr < trials; ++tr) schedule.push_back(0);
        }

        std::vector<std::vector<double>> wall_ms(cfgs.size());
        std::vector<std::vector<double>> ffn_ms_v(cfgs.size());
        std::vector<std::vector<double>> gu_ms_v(cfgs.size());
        std::vector<std::vector<double>> dn_ms_v(cfgs.size());
        std::vector<StepTiming> sum_t(cfgs.size());
        std::vector<int> cnt(cfgs.size(), 0);
        std::vector<float> ref_logits;
        int32_t ref_top1 = -1;
        bool has_ref = false;
        size_t max_ldiff[2] = {0, 0};
        int sum_top1_diff[2] = {0, 0};

        for (size_t step = 0; step < schedule.size(); ++step) {
            const int ci = schedule[step];
            const RunConfig &rc = cfgs[size_t(ci)];
            const int trial_idx = cnt[size_t(ci)]++;
            eng.set_prefill_runtime_options(rc.opts);

            sess.reset();
            StepTiming st{};
            auto t0 = std::chrono::steady_clock::now();
            int32_t next_id = eng.prefill(sess, pids, samp, true, profile ? &st : nullptr, nullptr);
            const double elapsed_ms =
                std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count();
            Utf8StreamDecoder dec(tok, true);
            std::string piece = dec.push(next_id);
            const double first_vis_ms =
                piece.empty() ? -1.0
                              : std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count();

            wall_ms[size_t(ci)].push_back(elapsed_ms);
            if (profile) {
                ffn_ms_v[size_t(ci)].push_back(st.ffn_ms);
                gu_ms_v[size_t(ci)].push_back(st.ffn_gu_ms);
                dn_ms_v[size_t(ci)].push_back(st.ffn_down_ms);
                sum_t[size_t(ci)].total_ms += st.total_ms;
                sum_t[size_t(ci)].ffn_ms += st.ffn_ms;
                sum_t[size_t(ci)].ffn_gu_ms += st.ffn_gu_ms;
                sum_t[size_t(ci)].ffn_down_ms += st.ffn_down_ms;
                sum_t[size_t(ci)].conv_proj_ms += st.conv_proj_ms;
                sum_t[size_t(ci)].attn_proj_ms += st.attn_proj_ms;
                sum_t[size_t(ci)].gqa_ms += st.gqa_ms;
                sum_t[size_t(ci)].lm_head_ms += st.lm_head_ms;
                sum_t[size_t(ci)].other_ms += st.other_ms;
            }

            size_t ldiff = 0;
            int top1_diff = 0;
            if (!has_ref && ci == 0) {
                has_ref = true;
                ref_top1 = next_id;
                if (check_logits) ref_logits = sess.logits;
            } else if (has_ref) {
                top1_diff = (next_id != ref_top1) ? 1 : 0;
                if (check_logits) {
                    for (size_t i = 0; i < ref_logits.size(); ++i) {
                        if (ref_logits[i] != sess.logits[i]) ++ldiff;
                    }
                }
            }
            max_ldiff[ci] = std::max(max_ldiff[ci], ldiff);
            sum_top1_diff[ci] += top1_diff;

            std::cout << P << ",0," << P << "," << rc.opts.chunk_size << "," << rc.opts.prefill_tile << ","
                      << rc.opts.down_k_tile << "," << kv_label(scfg.kv_precision) << ","
                      << (rc.opts.prune_tail_layers ? 1 : 0) << "," << trial_idx << "," << rc.name << ","
                      << std::fixed << std::setprecision(3) << elapsed_ms << ",";
            if (profile) {
                std::cout << st.ffn_ms << "," << st.ffn_gu_ms << "," << st.ffn_down_ms << ","
                          << st.conv_proj_ms << "," << st.attn_proj_ms << ","
                          << st.gqa_ms << "," << st.lm_head_ms << "," << st.other_ms << ",";
            } else {
                std::cout << ",,,,,,,,";
            }
            std::cout << elapsed_ms << ",";
            if (first_vis_ms >= 0.0) std::cout << first_vis_ms;
            std::cout << ",";
            if (check_logits) std::cout << ldiff;
            std::cout << "," << top1_diff << "\n";
            std::cout.flush();
        }

        for (size_t ci = 0; ci < cfgs.size(); ++ci) {
            const double p50 = percentile(wall_ms[ci], 0.50);
            const double p95 = percentile(wall_ms[ci], 0.95);
            const double pmin = *std::min_element(wall_ms[ci].begin(), wall_ms[ci].end());
            const double pmax = *std::max_element(wall_ms[ci].begin(), wall_ms[ci].end());
            std::cerr << "[summary P=" << P << " tag=" << cfgs[ci].name
                      << " B=" << cfgs[ci].opts.chunk_size << " M=" << cfgs[ci].opts.prefill_tile << "]"
                      << " n=" << wall_ms[ci].size()
                      << " p50=" << std::fixed << std::setprecision(2) << p50 << " ms (" << (1000.0 * P / p50) << " tok/s)"
                      << " p95=" << p95 << " ms"
                      << " min=" << pmin << " max=" << pmax
                      << " top1_diff=" << sum_top1_diff[ci];
            if (check_logits) std::cerr << " max_logit_diff=" << max_ldiff[ci];
            if (profile && !wall_ms[ci].empty()) {
                const double inv = 1.0 / double(wall_ms[ci].size());
                const double tot = std::max(1e-9, sum_t[ci].total_ms * inv);
                std::cerr << " | p50_ffn=" << percentile(ffn_ms_v[ci], 0.50)
                          << "(gu=" << percentile(gu_ms_v[ci], 0.50)
                          << " dn=" << percentile(dn_ms_v[ci], 0.50) << ")"
                          << " pct:"
                          << " ffn=" << std::setprecision(1) << (100.0 * sum_t[ci].ffn_ms * inv / tot) << "%"
                          << " conv=" << (100.0 * sum_t[ci].conv_proj_ms * inv / tot) << "%"
                          << " proj=" << (100.0 * sum_t[ci].attn_proj_ms * inv / tot) << "%"
                          << " gqa=" << (100.0 * sum_t[ci].gqa_ms * inv / tot) << "%"
                          << " head=" << (100.0 * sum_t[ci].lm_head_ms * inv / tot) << "%"
                          << " other=" << (100.0 * sum_t[ci].other_ms * inv / tot) << "%";
            }
            std::cerr << "\n";
        }
        if (cfgs.size() == 2) {
            const double a50 = percentile(wall_ms[0], 0.50);
            const double b50 = percentile(wall_ms[1], 0.50);
            const double dtot = 100.0 * (b50 - a50) / a50;
            std::cerr << "[delta P=" << P << " " << cfgs[1].name << " vs " << cfgs[0].name << "]"
                      << " total=" << std::showpos << std::fixed << std::setprecision(2) << dtot << "%" << std::noshowpos
                      << " (" << a50 << " -> " << b50 << " ms, "
                      << (1000.0 * P / a50) << " -> " << (1000.0 * P / b50) << " tok/s)";
            if (profile) {
                const double af = percentile(ffn_ms_v[0], 0.50);
                const double bf = percentile(ffn_ms_v[1], 0.50);
                const double agu = percentile(gu_ms_v[0], 0.50);
                const double bgu = percentile(gu_ms_v[1], 0.50);
                const double adn = percentile(dn_ms_v[0], 0.50);
                const double bdn = percentile(dn_ms_v[1], 0.50);
                std::cerr << " ffn=" << std::showpos << (100.0 * (bf - af) / af) << "%"
                          << " gu=" << (100.0 * (bgu - agu) / agu) << "%"
                          << " dn=" << (100.0 * (bdn - adn) / adn) << "%" << std::noshowpos;
            }
            std::cerr << "\n";
        }
    }
    log_sys_telemetry("end");
    return 0;
} catch (const std::exception &e) {
    std::cerr << "FATAL: " << e.what() << "\n";
    return 1;
}
