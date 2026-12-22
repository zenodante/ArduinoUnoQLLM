// Standalone LFM3-1.7B GGUF inspector, tensor manifest & tokenizer verifier (M0).
#include <cmath>
#include <cstdio>
#include <iomanip>
#include <iostream>
#include <stdexcept>
#include <string>
#include <vector>

#include "kernels/scalar/lfm3_quant.hpp"
#include "lfm3/model_view.hpp"
#include "lfm3/text.hpp"

using namespace lfm3;

int main(int argc, char **argv) try {
    std::string path;
    bool dump_csv = false;
    bool check_tensors = false;
    bool check_tokenizer = false;
    bool do_encode = false;
    std::string encode_text;

    for (int i = 1; i < argc; ++i) {
        std::string a = argv[i];
        if ((a == "--model" || a == "-m") && i + 1 < argc) path = argv[++i];
        else if (a == "--csv") dump_csv = true;
        else if (a == "--check-tensors") check_tensors = true;
        else if (a == "--check-tokenizer") check_tokenizer = true;
        else if (a == "--encode" && i + 1 < argc) { do_encode = true; encode_text = argv[++i]; }
        else if (!a.empty() && a[0] != '-' && path.empty()) path = a;
        else throw std::runtime_error("unknown option: " + a);
    }

    if (path.empty()) {
        std::cerr << "usage: lfm3_inspect --model <LFM3-1.7B-*.gguf> [--check-tensors] [--check-tokenizer] [--csv] [--encode <text>]\n";
        return 1;
    }

    ModelView mv;
    mv.open(path);

    if (do_encode) {
        Tokenizer tok;
        tok.init(mv);
        auto ids = tok.encode(encode_text, false);
        for (size_t i = 0; i < ids.size(); ++i) {
            if (i) std::cout << ",";
            std::cout << ids[i];
        }
        std::cout << "\n";
        return 0;
    }

    if (dump_csv) {
        std::cout << "name,type,ne0,ne1,row_bytes,file_offset,payload_bytes,padding_bytes\n";
        for (const auto &t : mv.tensors()) {
            std::cout << t.name << "," << gguf_type_name(t.type) << ","
                      << t.ne[0] << "," << (t.n_dims > 1 ? t.ne[1] : 1) << ","
                      << t.row_bytes << "," << t.file_offset << ","
                      << t.payload_bytes << "," << t.padding_bytes << "\n";
        }
        return 0;
    }

    size_t q40_cnt = 0, q4k_cnt = 0, q6k_cnt = 0, f32_cnt = 0, f16_cnt = 0;
    uint64_t total_payload = 0;
    for (const auto &t : mv.tensors()) {
        if (t.type == GgufType::Q4_0) ++q40_cnt;
        else if (t.type == GgufType::Q4_K) ++q4k_cnt;
        else if (t.type == GgufType::Q6_K) ++q6k_cnt;
        else if (t.type == GgufType::F32) ++f32_cnt;
        else if (t.type == GgufType::F16) ++f16_cnt;
        total_payload += t.payload_bytes;
    }

    std::cout << "Loaded LFM3 GGUF: " << path << "\n"
              << "  file_size=" << mv.file_size() << " B, data_offset=" << mv.data_offset()
              << " B, tensors=" << mv.tensors().size()
              << " (Q4_0=" << q40_cnt << ", Q4_K=" << q4k_cnt
              << ", Q6_K=" << q6k_cnt << ", F32=" << f32_cnt << ", F16=" << f16_cnt << ")\n"
              << "  arch=" << mv.meta().architecture
              << " name=\"" << mv.meta().model_name << "\""
              << " layers=" << mv.meta().block_count
              << " dim=" << mv.meta().embedding_length
              << " ffn=" << mv.meta().feed_forward_length
              << " heads=" << mv.meta().head_count << "/" << kNumKvHeads
              << " head_dim=" << mv.meta().key_length
              << " swa=" << mv.meta().sliding_window
              << " conv_L=" << mv.meta().shortconv_l_cache
              << " vocab=" << mv.meta().vocab_size << "\n"
              << "  rope_global=" << mv.meta().rope_freq_base << " (rot_pairs=" << mv.meta().global_rot_pairs << ")"
              << " rope_swa=" << mv.meta().rope_freq_base_swa << " (rot_pairs=" << mv.meta().sliding_rot_pairs << ")"
              << " eps=" << mv.meta().rms_norm_eps << "\n"
              << "  bos=" << mv.meta().bos_id << " im_start=" << mv.meta().im_start_id
              << " im_end/eos=" << mv.meta().eos_id << " pad=" << mv.meta().pad_id
              << " think=" << mv.meta().think_start_id << "/" << mv.meta().think_end_id << "\n"
              << "  template_hash=0x" << std::hex << mv.meta().chat_template_hash
              << " fingerprint=0x" << mv.fingerprint() << std::dec
              << " payload=" << std::fixed << std::setprecision(2)
              << (double(total_payload) / (1024.0 * 1024.0)) << " MiB\n";

    if (check_tensors || (!check_tensors && !check_tokenizer)) {
        std::vector<float> x(kFfnSize), wtmp(kFfnSize);
        for (size_t i = 0; i < x.size(); ++i) x[i] = std::sin(0.017f * float(i + 1)) * 0.5f;

        auto check_row = [&](const TensorView &T, size_t row) {
            const size_t K = size_t(T.ne[0]);
            float dot_direct = 0.0f;
            if (T.type == GgufType::Q4_0) {
                scalar::dequant_q4_0_row(T.row_ptr(row), wtmp.data(), K);
                dot_direct = scalar::dot_q4_0_f32(T.row_ptr(row), x.data(), K);
            } else if (T.type == GgufType::Q4_K) {
                scalar::dequant_q4_k_row(T.row_ptr(row), wtmp.data(), K);
                dot_direct = scalar::dot_q4_k_f32(T.row_ptr(row), x.data(), K);
            } else if (T.type == GgufType::Q6_K) {
                scalar::dequant_q6_k_row(T.row_ptr(row), wtmp.data(), K);
                dot_direct = scalar::dot_q6_k_f32(T.row_ptr(row), x.data(), K);
            } else if (T.type == GgufType::F32) {
                const float *p = reinterpret_cast<const float *>(T.row_ptr(row));
                for (size_t i = 0; i < K; ++i) wtmp[i] = p[i];
                dot_direct = scalar::dot_f32_f32(p, x.data(), K);
            }
            double dot_ref = 0.0;
            for (size_t i = 0; i < K; ++i) dot_ref += double(wtmp[i]) * double(x[i]);
            double err = std::abs(double(dot_direct) - dot_ref);
            std::cout << "  check " << T.name << "[" << row << "] (" << gguf_type_name(T.type)
                      << ", K=" << K << "): dot=" << std::setprecision(6) << dot_direct
                      << " abs_err=" << std::scientific << err << std::fixed << "\n";
            if (err > 1e-4) throw std::runtime_error("dot self-check failed on " + T.name);
        };

        check_row(*mv.token_embd, 0);
        check_row(*mv.token_embd, 124894);
        check_row(*mv.token_embd, mv.meta().vocab_size - 1);
        // Layer 0 (conv), Layer 2 (full_attention), Layer 4 (sliding_attention), Layer 23 (final conv)
        check_row(*mv.layers[0].shortconv_in_proj, 0);
        check_row(*mv.layers[0].shortconv_in_proj, 6143);
        check_row(*mv.layers[0].shortconv_out_proj, 0);
        check_row(*mv.layers[0].ffn_down, 0);
        check_row(*mv.layers[2].attn_q, 0);
        check_row(*mv.layers[2].attn_v, 511);
        check_row(*mv.layers[2].attn_gate, 15);
        check_row(*mv.layers[4].attn_k, 0);
        check_row(*mv.layers[4].ffn_gate, 7679);
        check_row(*mv.layers[23].shortconv_out_proj, 2047);
    }

    if (check_tokenizer || (!check_tensors && !check_tokenizer)) {
        Tokenizer tok;
        tok.init(mv);
        ChatTurn u;
        u.role = "user";
        u.content = "你好，UNO Q！";
        std::vector<ChatTurn> turns = {u};
        std::string prompt_nothink = Tokenizer::format_chat(turns, true, false);
        std::string prompt_think = Tokenizer::format_chat(turns, true, true);
        auto ids_nt = tok.encode(prompt_nothink, false);
        auto ids_t = tok.encode(prompt_think, false);

        const std::vector<int32_t> expected_18 = {
            124894, 124899, 5922, 207, 11253, 5899, 697, 5700, 55, 1392, 8167,
            124900, 207, 124899, 63514, 207, 124901, 124902
        };
        if (ids_nt != expected_18) {
            std::cerr << "MISMATCH on 18-ID golden prompt! Got (" << ids_nt.size() << "): ";
            for (auto id : ids_nt) std::cerr << id << " ";
            std::cerr << "\n";
            return 1;
        }
        std::vector<int32_t> expected_17(expected_18.begin(), expected_18.end() - 1);
        if (ids_t != expected_17) {
            std::cerr << "MISMATCH on 17-ID thinking prompt! Got (" << ids_t.size() << "): ";
            for (auto id : ids_t) std::cerr << id << " ";
            std::cerr << "\n";
            return 1;
        }
        // Check streaming UTF-8 decode round-trip
        Utf8StreamDecoder sd(tok, false);
        std::string streamed;
        for (int32_t id : ids_nt) streamed += sd.push(id);
        streamed += sd.flush();
        if (streamed != prompt_nothink) {
            std::cerr << "MISMATCH on streaming UTF-8 decode round-trip!\n";
            return 1;
        }
        std::cout << "  tokenizer golden check: 18-ID (no-think) & 17-ID (think) & UTF-8 stream PASS\n";
    }

    std::cout << "LFM3_INSPECT_PASS\n";
    return 0;
} catch (const std::exception &e) {
    std::cerr << "FATAL: " << e.what() << "\n";
    return 1;
}
