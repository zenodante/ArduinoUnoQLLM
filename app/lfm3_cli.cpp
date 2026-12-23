// LFM3-1.7B native C++17 / Armv8-A NEON CLI (M1-M6).
#include <chrono>
#include <cstdio>
#include <cstdlib>
#include <iomanip>
#include <iostream>
#include <stdexcept>
#include <string>
#include <vector>

#include "lfm3/forward.hpp"
#include "lfm3/model_view.hpp"
#include "lfm3/session.hpp"
#include "lfm3/text.hpp"

using namespace lfm3;

static void print_usage() {
    std::cerr
        << "usage: lfm3_cli --model <LFM3-1.7B-*.gguf> [options]\n"
        << "  --prompt <text>           User prompt\n"
        << "  --system <text>           Optional system prompt\n"
        << "  --raw-prompt <text>       Bypass chat template\n"
        << "  --max-tokens <N>          Max new tokens (default 64)\n"
        << "  --thinking / --no-thinking Enable/disable thinking prefix (default --no-thinking)\n"
        << "  --backend <scalar-fp32|neon-a8> (default neon-a8)\n"
        << "  --kv <auto|fp16|q8|fp32>  KV cache precision (default auto)\n"
        << "  --kv-q8-threshold <N>     Auto global FP16->Q8 threshold (default 2048)\n"
        << "  --head <auto|q6_8|q6k8|q6k6|raw> Tied LM head layout (default auto)\n"
        << "  --max-context <N>         Max context length (default 4096)\n"
        << "  --threads <N>             Worker threads (default 4)\n"
        << "  --pin                     Pin threads to CPU cores 0..N-1 (Linux)\n"
        << "  --chunk-size <N>          Prefill chunk width 1..16 (default 16)\n"
        << "  --no-prune-tail           Disable tail two-layer prefill pruning\n"
        << "  --no-fuse-conv            Disable fused ShortConv in_proj+conv\n"
        << "  --no-ktiled-down          Disable K-tiled FFN down projection\n"
        << "  --down-ktile <512|1536>   Down K-tile width (default 1536)\n"
        << "  --prefill-tile <2|4|8>    Q4_0 prefill shared-unpack tile M (default 8)\n"
        << "  --prefill-asm / --no-prefill-asm       Toggle P2 A53 NEON assembly kernel (default on)\n"
        << "  --prefill-a8x4 / --no-prefill-a8x4     Toggle P3.1 BlockA8x4 layout (default on)\n"
        << "  --prefill-conv-shared / --no-prefill-conv-shared Toggle P3.4 ShortConv opt (default on)\n"
        << "  --prefill-attn-shared / --no-prefill-attn-shared Toggle P3.4 Attn opt (default on)\n"
        << "  --prefill-down-sub-ktile <0|512|768>   P3.2 logical Down K sub-tiling (default 768)\n"
        << "  --prefill-adaptive-tail / --no-prefill-adaptive-tail Toggle P3.3 tail merge (default off)\n"
        << "  --prefill-gqa-dual / --no-prefill-gqa-dual Toggle P4 dual-query global GQA (default on)\n"
        << "  --no-prefill-gu-shared    Disable shared-unpack on FFN Gate/Up\n"
        << "  --no-prefill-down-shared  Disable shared-unpack on FFN Down\n"
        << "  --pack-cache <path>       Mmap sidecar for packed weights\n"
        << "  --kv-load <path>          Load persistent LFM3KV01 session cache\n"
        << "  --kv-save <path>          Save persistent LFM3KV01 session cache after prefill\n"
        << "  --spec-lookup <0..3>      History-match lookup speculation width (default 0)\n"
        << "  --greedy                  Deterministic greedy decoding (default)\n"
        << "  --sample                  Use official sampling (temp=0.1, top_k=50, rep=1.1)\n"
        << "  --temp <F> --top-k <N> --rep-penalty <F> --seed <U64>\n"
        << "  --dump-dir <dir>          Dump layer FP32 checkpoints for reference comparison\n"
        << "  --profile                 Print per-operator step timing breakdown\n";
}

int main(int argc, char **argv) try {
    std::string model_path;
    std::string prompt = "你好，UNO Q！";
    std::string system_prompt;
    std::string raw_prompt;
    int max_tokens = 64;
    bool enable_thinking = false;
    EngineOptions eopts;
    SessionConfig scfg;
    SamplingParams samp;
    int spec_lookup = 0;
    std::string kv_load_path;
    std::string kv_save_path;
    std::string dump_dir;
    bool profile = false;
    bool parse_tools = false;

    for (int i = 1; i < argc; ++i) {
        std::string a = argv[i];
        auto need = [&](const char *flag) -> std::string {
            if (i + 1 >= argc) throw std::runtime_error(std::string("missing argument for ") + flag);
            return argv[++i];
        };
        if (a == "--model" || a == "-m") model_path = need("--model");
        else if (a == "--prompt" || a == "-p") prompt = need("--prompt");
        else if (a == "--system") system_prompt = need("--system");
        else if (a == "--raw-prompt") raw_prompt = need("--raw-prompt");
        else if (a == "--max-tokens" || a == "-n") max_tokens = std::stoi(need("--max-tokens"));
        else if (a == "--thinking") enable_thinking = true;
        else if (a == "--no-thinking") enable_thinking = false;
        else if (a == "--backend") {
            std::string b = need("--backend");
            if (b == "scalar-fp32" || b == "scalar") eopts.backend = Backend::ScalarFP32;
            else if (b == "neon-a8" || b == "neon") eopts.backend = Backend::NeonA8;
            else throw std::runtime_error("unknown backend: " + b);
        } else if (a == "--kv") {
            std::string k = need("--kv");
            if (k == "auto") scfg.kv_precision = KvPrecision::Auto;
            else if (k == "fp16") scfg.kv_precision = KvPrecision::FP16;
            else if (k == "q8" || k == "q8_0") scfg.kv_precision = KvPrecision::Q8_0;
            else if (k == "fp32") scfg.kv_precision = KvPrecision::FP32;
            else throw std::runtime_error("unknown kv mode: " + k);
        } else if (a == "--kv-q8-threshold") scfg.kv_q8_threshold = std::stoi(need("--kv-q8-threshold"));
        else if (a == "--head") {
            std::string h = need("--head");
            if (h == "auto") eopts.head_layout = HeadLayout::Auto;
            else if (h == "q6_8") eopts.head_layout = HeadLayout::PackedQ6_8;
            else if (h == "q6k8") eopts.head_layout = HeadLayout::PackedQ6K8;
            else if (h == "q6k6") eopts.head_layout = HeadLayout::PackedQ6K6;
            else if (h == "raw") eopts.head_layout = HeadLayout::RawDirect;
            else throw std::runtime_error("unknown head layout: " + h);
        } else if (a == "--max-context") scfg.max_context = std::stoi(need("--max-context"));
        else if (a == "--threads" || a == "-t") eopts.threads = std::stoi(need("--threads"));
        else if (a == "--pin") eopts.pin_threads = true;
        else if (a == "--chunk-size") eopts.chunk_size = std::stoi(need("--chunk-size"));
        else if (a == "--no-prune-tail") eopts.prune_tail_layers = false;
        else if (a == "--no-fuse-conv") eopts.fuse_shortconv = false;
        else if (a == "--no-ktiled-down") eopts.ktiled_down = false;
        else if (a == "--down-ktile") eopts.down_k_tile = std::stoi(need("--down-ktile"));
        else if (a == "--prefill-tile") eopts.prefill_tile = std::stoi(need("--prefill-tile"));
        else if (a == "--prefill-asm") eopts.prefill_asm = true;
        else if (a == "--no-prefill-asm") eopts.prefill_asm = false;
        else if (a == "--prefill-a8x4") eopts.prefill_a8x4 = true;
        else if (a == "--no-prefill-a8x4") eopts.prefill_a8x4 = false;
        else if (a == "--prefill-conv-shared") eopts.prefill_conv_shared = true;
        else if (a == "--no-prefill-conv-shared") eopts.prefill_conv_shared = false;
        else if (a == "--prefill-attn-shared") eopts.prefill_attn_shared = true;
        else if (a == "--no-prefill-attn-shared") eopts.prefill_attn_shared = false;
        else if (a == "--prefill-down-sub-ktile") eopts.prefill_down_sub_ktile = std::stoi(need("--prefill-down-sub-ktile"));
        else if (a == "--prefill-adaptive-tail") eopts.prefill_adaptive_tail = true;
        else if (a == "--no-prefill-adaptive-tail") eopts.prefill_adaptive_tail = false;
        else if (a == "--prefill-gqa-dual") eopts.prefill_gqa_dual = true;
        else if (a == "--no-prefill-gqa-dual") eopts.prefill_gqa_dual = false;
        else if (a == "--no-prefill-gu-shared") eopts.prefill_ffn_gu_shared = false;
        else if (a == "--no-prefill-down-shared") eopts.prefill_ffn_down_shared = false;
        else if (a == "--pack-cache") eopts.pack_cache_path = need("--pack-cache");
        else if (a == "--kv-load") kv_load_path = need("--kv-load");
        else if (a == "--kv-save") kv_save_path = need("--kv-save");
        else if (a == "--spec-lookup") spec_lookup = std::stoi(need("--spec-lookup"));
        else if (a == "--greedy") samp.greedy = true;
        else if (a == "--sample") samp.greedy = false;
        else if (a == "--temp") { samp.temperature = std::stof(need("--temp")); samp.greedy = (samp.temperature <= 0.0f); }
        else if (a == "--top-k") samp.top_k = std::stoi(need("--top-k"));
        else if (a == "--rep-penalty") samp.repetition_penalty = std::stof(need("--rep-penalty"));
        else if (a == "--seed") scfg.seed = std::stoull(need("--seed"));
        else if (a == "--dump-dir") dump_dir = need("--dump-dir");
        else if (a == "--profile") profile = true;
        else if (a == "--parse-tools") parse_tools = true;
        else if (a == "--help" || a == "-h") { print_usage(); return 0; }
        else throw std::runtime_error("unknown option: " + a);
    }

    if (model_path.empty()) {
        print_usage();
        return 1;
    }

    auto t_load0 = std::chrono::steady_clock::now();
    ModelView mv;
    mv.open(model_path);
    Tokenizer tok;
    tok.init(mv);

    Engine eng;
    eng.init(mv, eopts);
    Session sess;
    sess.init(mv, scfg);
    sess.set_compute_signature(uint32_t(eopts.backend), kComputeMathVersion);
    double load_ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t_load0).count();

    auto t_tok0 = std::chrono::steady_clock::now();
    std::string formatted;
    if (!raw_prompt.empty()) {
        formatted = raw_prompt;
    } else {
        std::vector<ChatTurn> turns;
        if (!system_prompt.empty()) {
            ChatTurn st; st.role = "system"; st.content = system_prompt;
            turns.push_back(std::move(st));
        }
        ChatTurn ut; ut.role = "user"; ut.content = prompt;
        turns.push_back(std::move(ut));
        formatted = Tokenizer::format_chat(turns, true, enable_thinking);
    }
    auto prompt_ids = tok.encode(formatted, false);
    double tok_ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t_tok0).count();

    if (!kv_load_path.empty()) {
        auto lr = sess.load_cache(mv, kv_load_path, &prompt_ids, samp.greedy);
        std::cerr << "[kv-load] hit=" << lr.hit << " exact=" << lr.exact_hit
                  << " restored=" << lr.restored_tokens << "/" << prompt_ids.size()
                  << " (" << std::fixed << std::setprecision(2) << lr.load_ms << " ms)"
                  << (lr.hit ? "" : (" reason=" + lr.reason)) << "\n";
    }

    CheckpointDumper dumper{dump_dir, !dump_dir.empty()};
    StepTiming pf_t{}, dec_t{};

    auto on_prefill_done = [&](int32_t first_id, bool exact_hit) {
        if (!kv_save_path.empty() && !exact_hit) {
            auto sr = sess.save_cache(mv, kv_save_path, first_id, samp.greedy);
            std::cerr << "[kv-save] ok=" << sr.ok << " tokens=" << sr.saved_tokens
                      << " bytes=" << sr.bytes_written << " (" << std::fixed << std::setprecision(2)
                      << sr.save_ms << " ms)\n";
        }
    };

    auto on_piece = [&](const std::string &piece, int32_t) -> bool {
        std::cout << piece << std::flush;
        return true;
    };

    auto res = eng.generate_from_prompt(
        sess, tok, prompt_ids, max_tokens, samp, spec_lookup, enable_thinking,
        on_piece, on_prefill_done, profile ? &pf_t : nullptr, profile ? &dec_t : nullptr,
        dumper.enabled ? &dumper : nullptr);
    std::cout << "\n";

    if (parse_tools) {
        auto calls = Tokenizer::parse_tool_calls(res.text);
        std::cerr << "[tool-calls] parsed=" << calls.size() << "\n";
        for (const auto &c : calls) {
            std::cerr << "  function=" << c.name;
            for (const auto &p : c.params) std::cerr << " " << p.key << "=" << p.value;
            std::cerr << "\n";
        }
    }

    const int decode_toks = std::max(0, res.generated_tokens - 1);
    const int prefill_new = std::max(0, int(prompt_ids.size()) - res.restored_tokens);
    const double dec_tps = (decode_toks > 0 && res.decode_ms > 0.0)
                               ? (1000.0 * double(decode_toks) / res.decode_ms) : 0.0;
    const double pf_tps = (res.prefill_ms > 0.0 && prefill_new > 0)
                              ? (1000.0 * double(prefill_new) / res.prefill_ms) : 0.0;
    const double e2e_ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t_load0).count();

    std::cerr << std::fixed << std::setprecision(2)
              << "[stats] load=" << load_ms << " ms (pack=" << eng.init_pack_ms() << " ms, "
              << (double(eng.packed_bytes()) / (1024.0 * 1024.0)) << " MiB)"
              << " tok=" << tok_ms << " ms"
              << " prompt=" << prompt_ids.size() << " (restored=" << res.restored_tokens
              << ", new=" << prefill_new << ")"
              << " prefill=" << res.prefill_ms << " ms (";
    if (prefill_new > 0) std::cerr << pf_tps << " tok/s)";
    else std::cerr << "N/A, exact_hit=" << (res.exact_prefix_hit ? 1 : 0) << ")";
    std::cerr << " ttft=" << res.first_token_ms << " ms"
              << " first_vis=" << res.first_visible_ms << " ms"
              << " gen=" << res.generated_tokens
              << " decode=" << res.decode_ms << " ms (" << dec_tps << " tok/s, "
              << (decode_toks > 0 ? res.decode_ms / decode_toks : 0.0) << " ms/tok)"
              << " e2e=" << e2e_ms << " ms"
              << " kv=" << sess.kv_mode_str()
              << " state=" << (double(sess.state_bytes()) / (1024.0 * 1024.0)) << " MiB\n";

    if (res.spec_rounds > 0) {
        std::cerr << "[spec] rounds=" << res.spec_rounds
                  << " proposed=" << res.spec_proposed
                  << " accepted=" << res.spec_accepted
                  << " accept_rate=" << std::fixed << std::setprecision(1)
                  << (100.0 * double(res.spec_accepted) / double(std::max(1, res.spec_proposed))) << "%\n";
    }

    if (profile) {
        std::cerr << std::fixed << std::setprecision(2)
                  << "[profile prefill ms] N=" << prefill_new
                  << " total=" << pf_t.total_ms
                  << " ffn=" << pf_t.ffn_ms
                  << " (gu=" << pf_t.ffn_gu_ms << " down=" << pf_t.ffn_down_ms << ")"
                  << " conv_proj=" << pf_t.conv_proj_ms
                  << " attn_proj=" << pf_t.attn_proj_ms
                  << " gqa=" << pf_t.gqa_ms
                  << " lm_head=" << pf_t.lm_head_ms
                  << " other=" << pf_t.other_ms;
        if (prefill_new > 0 && pf_t.total_ms > 0.0) {
            std::cerr << " (" << (1000.0 * double(prefill_new) / pf_t.total_ms) << " tok/s)";
        } else {
            std::cerr << " (tok/s=N/A)";
        }
        std::cerr << "\n";
    }

    if (profile && decode_toks > 0) {
        const double d = double(decode_toks);
        std::cerr << std::fixed << std::setprecision(2)
                  << "[profile decode ms/tok] total=" << dec_t.total_ms / d
                  << " ffn=" << dec_t.ffn_ms / d
                  << " (gu=" << dec_t.ffn_gu_ms / d << " down=" << dec_t.ffn_down_ms / d << ")"
                  << " conv_proj=" << dec_t.conv_proj_ms / d
                  << " attn_proj=" << dec_t.attn_proj_ms / d
                  << " gqa=" << dec_t.gqa_ms / d
                  << " lm_head=" << dec_t.lm_head_ms / d
                  << " other=" << dec_t.other_ms / d << "\n";
    }

    return 0;
} catch (const std::exception &e) {
    std::cerr << "FATAL: " << e.what() << "\n";
    return 1;
}
