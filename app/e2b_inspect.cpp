// M0 verification & inspection CLI for Gemma 4 E2B GGUF.
// Usage: e2b_inspect <model.gguf> [--csv docs/e2b-gguf-tensors.csv] [--dump-csv]
#include <cmath>
#include <cstring>
#include <fstream>
#include <iomanip>
#include <iostream>
#include <sstream>
#include <string>
#include <vector>

#include "e2b/model_view.hpp"
#include "e2b/text.hpp"
#include "kernels/scalar/dequant.hpp"

using namespace e2b;

static bool verify_csv(const ModelView &mv, const std::string &csv_path) {
    std::ifstream in(csv_path);
    if (!in) {
        std::cerr << "ERROR: cannot open CSV: " << csv_path << "\n";
        return false;
    }
    std::string line;
    std::getline(in, line);  // header
    size_t idx = 0;
    bool all_ok = true;
    while (std::getline(in, line)) {
        if (line.empty()) continue;
        if (!line.empty() && line.back() == '\r') line.pop_back();
        if (idx >= mv.tensors().size()) {
            std::cerr << "ERROR: CSV has more rows than GGUF tensors\n";
            return false;
        }
        const TensorView &tv = mv.tensors()[idx];
        std::ostringstream got;
        got << tv.name << ',' << gguf_type_name(tv.type) << ',' << tv.ne[0] << ',';
        if (tv.n_dims >= 2) got << tv.ne[1];
        got << ',' << tv.row_bytes << ',' << tv.file_offset << ',' << tv.payload_bytes << ',' << tv.padding_bytes;
        if (got.str() != line) {
            std::cerr << "MISMATCH row " << idx << ":\n  expected: " << line << "\n  got:      " << got.str() << "\n";
            all_ok = false;
            if (idx > 5) break;
        }
        ++idx;
    }
    if (idx != mv.tensors().size()) {
        std::cerr << "ERROR: CSV row count " << idx << " != tensor count " << mv.tensors().size() << "\n";
        return false;
    }
    if (all_ok) {
        std::cout << "[PASS] CSV verification: all " << idx << " tensors match byte-for-byte.\n";
    }
    return all_ok;
}

static bool verify_official_dots(const ModelView &mv) {
    struct Case {
        const char *label;
        GgufType type;
        uint64_t offset;
        size_t n_elems;
        double expected;
    };
    const Case cases[] = {
        {"blk.0.ffn_gate.weight[0]", GgufType::Q4_0, 2309706624ULL, 32, -0.016845703125},
        {"blk.15.ffn_down.weight[0]", GgufType::Q4_0, 2621630816ULL, 32, -0.024505615234375},
        {"token_embd.weight[row 2]", GgufType::Q6_K, 1970109784ULL, 256, -3.974916458129883},
        {"per_layer_token_embd.weight[row 2]", GgufType::Q6_K, 43362540ULL, 256, 2.44720458984375},
        {"per_layer_model_proj.weight[0]", GgufType::F16, 15821696ULL, 32, -0.017248153686523438},
    };
    float x[256];
    for (int i = 0; i < 256; ++i) x[i] = float((i % 17) - 8);

    bool ok = true;
    for (const auto &c : cases) {
        const uint8_t *ptr = mv.file_base() + c.offset;
        double got = 0.0;
        if (c.type == GgufType::Q4_0) got = scalar::dot_q4_0_f32(ptr, x, c.n_elems);
        else if (c.type == GgufType::Q6_K) got = scalar::dot_q6_k_f32(ptr, x, c.n_elems);
        else if (c.type == GgufType::F16) got = scalar::dot_f16_f32(ptr, x, c.n_elems);
        double err = std::abs(got - c.expected);
        bool pass = err <= 1e-5;
        std::cout << (pass ? "[PASS] " : "[FAIL] ") << c.label
                  << " got=" << std::setprecision(15) << got
                  << " expected=" << c.expected
                  << " abs_err=" << std::scientific << std::setprecision(3) << err << std::fixed << "\n";
        if (!pass) ok = false;
    }
    return ok;
}

static bool verify_tokenizer(const Tokenizer &tok) {
    auto check = [&](const std::string &name, const std::string &prompt, const std::vector<int32_t> &expected) {
        auto got = tok.encode(prompt, false);
        bool pass = (got == expected);
        std::cout << (pass ? "[PASS] " : "[FAIL] ") << "tokenizer " << name << " (" << got.size() << " tokens)\n";
        if (!pass) {
            std::cerr << "  expected:";
            for (int32_t v : expected) std::cerr << ' ' << v;
            std::cerr << "\n  got:     ";
            for (int32_t v : got) std::cerr << ' ' << v;
            std::cerr << "\n";
        }
        return pass;
    };

    bool ok = true;
    std::string p1 = Tokenizer::format_chat({{"user", "用一句中文解释什么是温度传感器。"}}, true, false);
    ok &= check("zh_sensor", p1,
                {2, 105, 2364, 107, 237105, 122100, 55041, 55118, 119111, 44785, 131139, 236924, 106, 107, 105, 4368, 107});

    std::string p2 = Tokenizer::format_chat({{"user", "Hello, Arduino!"}}, true, false);
    ok &= check("en_arduino", p2,
                {2, 105, 2364, 107, 9259, 236764, 67007, 236888, 106, 107, 105, 4368, 107});

    // Edge cases round-trip (spaces, newlines, tabs, UTF-8 / emoji)
    const char *roundtrips[] = {
        "  leading   multiple   spaces\n\n\ttab\t\tend  ",
        "温度传感器（Temperature Sensor）🚀🔥 C++17 & NEON",
    };
    for (const char *rt : roundtrips) {
        auto ids = tok.encode(rt, false);
        Utf8StreamDecoder dec(tok, false);
        std::string rebuilt;
        for (int32_t id : ids) rebuilt += dec.push(id);
        rebuilt += dec.flush();
        bool pass = (rebuilt == rt);
        std::cout << (pass ? "[PASS] " : "[FAIL] ") << "roundtrip len=" << std::strlen(rt)
                  << " -> " << ids.size() << " tokens\n";
        if (!pass) {
            std::cerr << "  orig:    [" << rt << "]\n  rebuilt: [" << rebuilt << "]\n";
            ok = false;
        }
    }
    return ok;
}

int main(int argc, char **argv) try {
    if (argc < 2) {
        std::cerr << "usage: e2b_inspect <model.gguf> [--csv docs/e2b-gguf-tensors.csv] [--dump-csv]\n";
        return 1;
    }
    std::string model_path = argv[1];
    std::string csv_path;
    bool dump_csv = false;
    for (int i = 2; i < argc; ++i) {
        if (std::string(argv[i]) == "--csv" && i + 1 < argc) {
            csv_path = argv[++i];
        } else if (std::string(argv[i]) == "--dump-csv") {
            dump_csv = true;
        }
    }

    ModelView mv;
    mv.open(model_path);

    if (dump_csv) {
        std::cout << "tensor,type,ne0,ne1,row_bytes,file_offset,payload_bytes,padding_bytes\n";
        for (const auto &tv : mv.tensors()) {
            std::cout << tv.name << ',' << gguf_type_name(tv.type) << ',' << tv.ne[0] << ',';
            if (tv.n_dims >= 2) std::cout << tv.ne[1];
            std::cout << ',' << tv.row_bytes << ',' << tv.file_offset << ',' << tv.payload_bytes << ',' << tv.padding_bytes << '\n';
        }
        return 0;
    }

    std::cout << "Loaded GGUF: " << model_path << " (" << mv.file_size() << " B, data_offset="
              << mv.data_offset() << ", tensors=" << mv.tensors().size() << ")\n";
    bool ok = true;
    if (!csv_path.empty()) ok &= verify_csv(mv, csv_path);
    ok &= verify_official_dots(mv);

    Tokenizer tok;
    tok.init(mv);
    ok &= verify_tokenizer(tok);

    return ok ? 0 : 1;
} catch (const std::exception &e) {
    std::cerr << "FATAL: " << e.what() << "\n";
    return 1;
}
