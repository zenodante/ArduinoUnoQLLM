// Standalone MiniCPM5-2B GGUF inspector & tokenizer/quant block verifier (M0).
#include <cmath>
#include <cstdio>
#include <iomanip>
#include <iostream>
#include <string>
#include <vector>

#include "kernels/scalar/minicpm5_quant.hpp"
#include "minicpm5/model_view.hpp"
#include "minicpm5/text.hpp"

using namespace minicpm5;

int main(int argc, char **argv) try {
    if (argc < 2) {
        std::cerr << "usage: minicpm5_inspect <MiniCPM5-2B-Q4_K_M.gguf> [--csv] [--encode <text>]\n";
        return 1;
    }
    std::string path = argv[1];
    bool dump_csv = false;
    std::string encode_text;
    for (int i = 2; i < argc; ++i) {
        std::string a = argv[i];
        if (a == "--csv") dump_csv = true;
        else if (a == "--encode" && i + 1 < argc) encode_text = argv[++i];
        else throw std::runtime_error("unknown option: " + a);
    }

    ModelView mv;
    mv.open(path);

    if (!encode_text.empty()) {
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

    size_t q4k_cnt = 0, q6k_cnt = 0, f32_cnt = 0;
    uint64_t total_payload = 0;
    for (const auto &t : mv.tensors()) {
        if (t.type == GgufType::Q4_K) ++q4k_cnt;
        else if (t.type == GgufType::Q6_K) ++q6k_cnt;
        else if (t.type == GgufType::F32) ++f32_cnt;
        total_payload += t.payload_bytes;
    }

    std::cout << "Loaded MiniCPM5 GGUF: " << path << "\n"
              << "  file_size=" << mv.file_size() << " B, data_offset=" << mv.data_offset()
              << " B, tensors=" << mv.tensors().size()
              << " (Q4_K=" << q4k_cnt << ", Q6_K=" << q6k_cnt << ", F32=" << f32_cnt << ")\n"
              << "  arch=" << mv.meta().architecture
              << " layers=" << mv.meta().block_count
              << " dim=" << mv.meta().embedding_length
              << " ffn=" << mv.meta().feed_forward_length
              << " heads=" << mv.meta().head_count << "/" << mv.meta().head_count_kv
              << " head_dim=" << mv.meta().key_length
              << " vocab=" << mv.meta().vocab_size
              << " rope_base=" << mv.meta().rope_freq_base
              << " eps=" << mv.meta().rms_norm_eps << "\n"
              << "  bos=" << mv.meta().bos_id << " eos=" << mv.meta().eos_id
              << " im_end=" << mv.meta().im_end_id << " payload="
              << std::fixed << std::setprecision(2) << (double(total_payload) / (1024.0 * 1024.0))
              << " MiB, fingerprint=0x" << std::hex << mv.fingerprint() << std::dec << "\n";

    // Self-check Q4_K and Q6_K scalar dequant vs direct dot product on real layers 0, 5, 20, 41 & vocab head/tail
    std::vector<float> x(6144), wtmp(6144);
    for (size_t i = 0; i < x.size(); ++i) x[i] = std::sin(0.017f * float(i + 1)) * 0.5f;

    auto check_row = [&](const TensorView &T, size_t row) {
        const size_t K = size_t(T.ne[0]);
        float dot_direct = 0.0f;
        if (T.type == GgufType::Q4_K) {
            scalar::dequant_q4_k_row(T.row_ptr(row), wtmp.data(), K);
            dot_direct = scalar::dot_q4_k_f32(T.row_ptr(row), x.data(), K);
        } else {
            scalar::dequant_q6_k_row(T.row_ptr(row), wtmp.data(), K);
            dot_direct = scalar::dot_q6_k_f32(T.row_ptr(row), x.data(), K);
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
    check_row(*mv.token_embd, mv.meta().vocab_size - 1);
    check_row(*mv.output, 0);
    check_row(*mv.output, mv.meta().vocab_size - 1);
    for (int l : {0, 5, 20, 41}) {
        check_row(*mv.layers[size_t(l)].attn_q, 0);
        check_row(*mv.layers[size_t(l)].attn_v, 0);
        check_row(*mv.layers[size_t(l)].ffn_down, 0);
    }
    std::cout << "MINICPM5_INSPECT_PASS\n";
    return 0;
} catch (const std::exception &e) {
    std::cerr << "FATAL: " << e.what() << "\n";
    return 1;
}
