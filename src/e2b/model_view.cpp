#include "e2b/model_view.hpp"

#include <fcntl.h>
#include <sys/mman.h>
#include <sys/stat.h>
#include <unistd.h>

#include <algorithm>
#include <cstring>
#include <limits>
#include <stdexcept>
#include <unordered_map>

namespace e2b {

const char *gguf_type_name(GgufType t) {
    switch (t) {
        case GgufType::F32: return "F32";
        case GgufType::F16: return "F16";
        case GgufType::Q4_0: return "Q4_0";
        case GgufType::Q6_K: return "Q6_K";
    }
    return "UNKNOWN";
}

size_t gguf_block_elems(GgufType t) {
    switch (t) {
        case GgufType::F32: return 1;
        case GgufType::F16: return 1;
        case GgufType::Q4_0: return 32;
        case GgufType::Q6_K: return 256;
    }
    throw std::runtime_error("unsupported GGUF tensor type");
}

size_t gguf_block_bytes(GgufType t) {
    switch (t) {
        case GgufType::F32: return 4;
        case GgufType::F16: return 2;
        case GgufType::Q4_0: return 18;
        case GgufType::Q6_K: return 210;
    }
    throw std::runtime_error("unsupported GGUF tensor type");
}

uint64_t gguf_row_bytes(GgufType t, uint64_t ne0) {
    const uint64_t be = gguf_block_elems(t);
    const uint64_t bb = gguf_block_bytes(t);
    if (ne0 == 0 || (ne0 % be) != 0) {
        throw std::runtime_error("tensor ne0 not divisible by quantization block size");
    }
    const uint64_t nb = ne0 / be;
    if (nb > std::numeric_limits<uint64_t>::max() / bb) {
        throw std::runtime_error("row_bytes overflow");
    }
    return nb * bb;
}

namespace {

struct Reader {
    const uint8_t *base;
    uint64_t size;
    uint64_t pos = 0;

    void need(uint64_t n) const {
        if (n > size - pos) throw std::runtime_error("GGUF unexpected EOF");
    }
    template <typename T>
    T read_pod() {
        need(sizeof(T));
        T v;
        std::memcpy(&v, base + pos, sizeof(T));
        pos += sizeof(T);
        return v;
    }
    std::string_view read_str() {
        uint64_t len = read_pod<uint64_t>();
        need(len);
        std::string_view sv(reinterpret_cast<const char *>(base + pos), size_t(len));
        pos += len;
        return sv;
    }
    void skip_value(uint32_t vtype) {
        switch (vtype) {
            case 0: case 1: case 7: need(1); pos += 1; return;
            case 2: case 3: need(2); pos += 2; return;
            case 4: case 5: case 6: need(4); pos += 4; return;
            case 10: case 11: case 12: need(8); pos += 8; return;
            case 8: (void)read_str(); return;
            case 9: {
                uint32_t at = read_pod<uint32_t>();
                uint64_t alen = read_pod<uint64_t>();
                if (at <= 7 || (at >= 10 && at <= 12)) {
                    uint64_t esz = (at <= 1 || at == 7) ? 1 : (at <= 3 ? 2 : (at <= 6 ? 4 : 8));
                    if (alen > (size - pos) / esz) throw std::runtime_error("GGUF array overflow");
                    pos += alen * esz;
                } else {
                    for (uint64_t i = 0; i < alen; ++i) skip_value(at);
                }
                return;
            }
            default:
                throw std::runtime_error("unknown GGUF metadata type: " + std::to_string(vtype));
        }
    }
};

uint64_t align_up(uint64_t v, uint64_t a) {
    if (a <= 1) return v;
    uint64_t rem = v % a;
    if (rem == 0) return v;
    uint64_t add = a - rem;
    if (v > std::numeric_limits<uint64_t>::max() - add) {
        throw std::runtime_error("alignment overflow");
    }
    return v + add;
}

}  // namespace

ModelView::~ModelView() { close(); }

void ModelView::close() {
    if (base_ && base_ != MAP_FAILED) {
        munmap(const_cast<uint8_t *>(base_), size_t(file_size_));
    }
    base_ = nullptr;
    file_size_ = 0;
    if (fd_ >= 0) {
        ::close(fd_);
        fd_ = -1;
    }
    tensors_.clear();
    vocab_tokens_.clear();
    vocab_types_.clear();
    vocab_merges_.clear();
}

void ModelView::open(const std::string &path) {
    close();
    fd_ = ::open(path.c_str(), O_RDONLY);
    if (fd_ < 0) {
        throw std::runtime_error("failed to open GGUF file: " + path);
    }
    struct stat st{};
    if (fstat(fd_, &st) != 0 || st.st_size <= 0) {
        close();
        throw std::runtime_error("failed to stat GGUF file: " + path);
    }
    file_size_ = uint64_t(st.st_size);
    void *mapped = mmap(nullptr, size_t(file_size_), PROT_READ, MAP_PRIVATE, fd_, 0);
    if (mapped == MAP_FAILED) {
        close();
        throw std::runtime_error("mmap failed for GGUF file: " + path);
    }
    base_ = static_cast<const uint8_t *>(mapped);

    Reader r{base_, file_size_, 0};
    r.need(4);
    if (std::memcmp(base_, "GGUF", 4) != 0) {
        throw std::runtime_error("invalid GGUF magic");
    }
    r.pos += 4;
    uint32_t version = r.read_pod<uint32_t>();
    if (version != 3) {
        throw std::runtime_error("unsupported GGUF version: " + std::to_string(version));
    }
    uint64_t n_tensors = r.read_pod<uint64_t>();
    uint64_t n_kv = r.read_pod<uint64_t>();

    meta_ = ModelMeta{};
    for (uint64_t i = 0; i < n_kv; ++i) {
        std::string_view key = r.read_str();
        uint32_t vtype = r.read_pod<uint32_t>();
        if (key == "general.architecture" && vtype == 8) {
            meta_.architecture = std::string(r.read_str());
        } else if (key == "general.alignment" && vtype == 4) {
            meta_.alignment = r.read_pod<uint32_t>();
        } else if (key == "gemma4.block_count" && vtype == 4) {
            meta_.block_count = r.read_pod<uint32_t>();
        } else if (key == "gemma4.embedding_length" && vtype == 4) {
            meta_.embedding_length = r.read_pod<uint32_t>();
        } else if (key == "gemma4.attention.head_count" && vtype == 4) {
            meta_.head_count = r.read_pod<uint32_t>();
        } else if (key == "gemma4.attention.head_count_kv" && vtype == 4) {
            meta_.head_count_kv = r.read_pod<uint32_t>();
        } else if (key == "gemma4.attention.key_length" && vtype == 4) {
            meta_.key_length = r.read_pod<uint32_t>();
        } else if (key == "gemma4.attention.key_length_swa" && vtype == 4) {
            meta_.key_length_swa = r.read_pod<uint32_t>();
        } else if (key == "gemma4.attention.sliding_window" && vtype == 4) {
            meta_.sliding_window = r.read_pod<uint32_t>();
        } else if (key == "gemma4.attention.shared_kv_layers" && vtype == 4) {
            meta_.shared_kv_layers = r.read_pod<uint32_t>();
        } else if (key == "gemma4.embedding_length_per_layer_input" && vtype == 4) {
            meta_.ple_dim = r.read_pod<uint32_t>();
        } else if (key == "gemma4.rope.freq_base" && vtype == 6) {
            meta_.rope_freq_base = r.read_pod<float>();
        } else if (key == "gemma4.rope.freq_base_swa" && vtype == 6) {
            meta_.rope_freq_base_swa = r.read_pod<float>();
        } else if (key == "gemma4.attention.layer_norm_rms_epsilon" && vtype == 6) {
            meta_.rms_norm_eps = r.read_pod<float>();
        } else if (key == "gemma4.final_logit_softcapping" && vtype == 6) {
            meta_.final_logit_softcapping = r.read_pod<float>();
        } else if (key == "general.sampling.top_k" && vtype == 4) {
            meta_.sampling_top_k = r.read_pod<uint32_t>();
        } else if (key == "general.sampling.top_p" && vtype == 6) {
            meta_.sampling_top_p = r.read_pod<float>();
        } else if (key == "general.sampling.temp" && vtype == 6) {
            meta_.sampling_temp = r.read_pod<float>();
        } else if (key == "tokenizer.ggml.bos_token_id" && vtype == 4) {
            meta_.bos_id = int32_t(r.read_pod<uint32_t>());
        } else if (key == "tokenizer.ggml.eos_token_id" && vtype == 4) {
            meta_.eos_id = int32_t(r.read_pod<uint32_t>());
        } else if (key == "tokenizer.ggml.unknown_token_id" && vtype == 4) {
            meta_.unk_id = int32_t(r.read_pod<uint32_t>());
        } else if (key == "tokenizer.ggml.padding_token_id" && vtype == 4) {
            meta_.pad_id = int32_t(r.read_pod<uint32_t>());
        } else if (key == "tokenizer.ggml.tokens" && vtype == 9) {
            uint32_t at = r.read_pod<uint32_t>();
            uint64_t alen = r.read_pod<uint64_t>();
            if (at != 8) throw std::runtime_error("tokens array must be strings");
            vocab_tokens_.resize(size_t(alen));
            for (uint64_t j = 0; j < alen; ++j) vocab_tokens_[size_t(j)] = r.read_str();
        } else if (key == "tokenizer.ggml.token_type" && vtype == 9) {
            uint32_t at = r.read_pod<uint32_t>();
            uint64_t alen = r.read_pod<uint64_t>();
            if (at != 5) throw std::runtime_error("token_type array must be int32");
            vocab_types_.resize(size_t(alen));
            r.need(alen * 4);
            std::memcpy(vocab_types_.data(), base_ + r.pos, size_t(alen * 4));
            r.pos += alen * 4;
        } else if (key == "tokenizer.ggml.merges" && vtype == 9) {
            uint32_t at = r.read_pod<uint32_t>();
            uint64_t alen = r.read_pod<uint64_t>();
            if (at != 8) throw std::runtime_error("merges array must be strings");
            vocab_merges_.resize(size_t(alen));
            for (uint64_t j = 0; j < alen; ++j) vocab_merges_[size_t(j)] = r.read_str();
        } else {
            r.skip_value(vtype);
        }
    }

    if (meta_.alignment == 0 || (meta_.alignment & (meta_.alignment - 1)) != 0) {
        throw std::runtime_error("invalid GGUF alignment");
    }

    struct RawTensor {
        std::string name;
        uint32_t n_dims;
        uint64_t ne[4];
        GgufType type;
        uint64_t rel_offset;
    };
    std::vector<RawTensor> raw;
    raw.reserve(size_t(n_tensors));
    for (uint64_t i = 0; i < n_tensors; ++i) {
        RawTensor rt{};
        rt.name = std::string(r.read_str());
        rt.n_dims = r.read_pod<uint32_t>();
        if (rt.n_dims < 1 || rt.n_dims > 4) {
            throw std::runtime_error("invalid tensor n_dims for " + rt.name);
        }
        rt.ne[0] = rt.ne[1] = rt.ne[2] = rt.ne[3] = 1;
        for (uint32_t d = 0; d < rt.n_dims; ++d) {
            rt.ne[d] = r.read_pod<uint64_t>();
            if (rt.ne[d] == 0) throw std::runtime_error("zero dimension in tensor " + rt.name);
        }
        uint32_t tcode = r.read_pod<uint32_t>();
        if (tcode != 0 && tcode != 1 && tcode != 2 && tcode != 14) {
            throw std::runtime_error("unsupported tensor type " + std::to_string(tcode) + " for " + rt.name);
        }
        rt.type = static_cast<GgufType>(tcode);
        rt.rel_offset = r.read_pod<uint64_t>();
        raw.push_back(std::move(rt));
    }

    data_offset_ = align_up(r.pos, meta_.alignment);
    if (data_offset_ > file_size_) {
        throw std::runtime_error("GGUF data_offset exceeds file size");
    }

    tensors_.resize(raw.size());
    std::vector<std::pair<uint64_t, uint64_t>> ranges;
    ranges.reserve(raw.size());

    for (size_t i = 0; i < raw.size(); ++i) {
        TensorView &tv = tensors_[i];
        tv.name = std::move(raw[i].name);
        tv.type = raw[i].type;
        tv.n_dims = raw[i].n_dims;
        for (int d = 0; d < 4; ++d) tv.ne[d] = raw[i].ne[d];
        tv.row_bytes = gguf_row_bytes(tv.type, tv.ne[0]);
        uint64_t nrows = 1;
        for (uint32_t d = 1; d < tv.n_dims; ++d) {
            if (nrows > std::numeric_limits<uint64_t>::max() / tv.ne[d]) {
                throw std::runtime_error("nrows overflow for " + tv.name);
            }
            nrows *= tv.ne[d];
        }
        if (nrows > std::numeric_limits<uint64_t>::max() / tv.row_bytes) {
            throw std::runtime_error("payload_bytes overflow for " + tv.name);
        }
        tv.payload_bytes = nrows * tv.row_bytes;
        if (raw[i].rel_offset > std::numeric_limits<uint64_t>::max() - data_offset_) {
            throw std::runtime_error("file_offset overflow for " + tv.name);
        }
        tv.file_offset = data_offset_ + raw[i].rel_offset;
        if ((tv.file_offset % meta_.alignment) != 0) {
            throw std::runtime_error("unaligned tensor offset for " + tv.name);
        }
        if (tv.payload_bytes > file_size_ - tv.file_offset) {
            throw std::runtime_error("tensor exceeds EOF: " + tv.name);
        }
        uint64_t aligned_end = align_up(tv.file_offset + tv.payload_bytes, meta_.alignment);
        tv.padding_bytes = (aligned_end <= file_size_) ? (aligned_end - (tv.file_offset + tv.payload_bytes)) : 0;
        tv.data = base_ + tv.file_offset;
        ranges.emplace_back(tv.file_offset, tv.file_offset + tv.payload_bytes);
    }

    // Check for overlapping tensors
    std::sort(ranges.begin(), ranges.end());
    for (size_t i = 1; i < ranges.size(); ++i) {
        if (ranges[i].first < ranges[i - 1].second) {
            throw std::runtime_error("overlapping tensors detected in GGUF");
        }
    }

    bind_e2b_tensors();
}

const TensorView *ModelView::find_tensor(std::string_view name) const {
    for (const auto &t : tensors_) {
        if (t.name == name) return &t;
    }
    return nullptr;
}

void ModelView::bind_e2b_tensors() {
    if (meta_.architecture != "gemma4" || meta_.block_count != 35 || meta_.embedding_length != 1536) {
        throw std::runtime_error("GGUF is not Gemma 4 E2B (arch=" + meta_.architecture + ")");
    }
    if (tensors_.size() != 541) {
        throw std::runtime_error("expected 541 tensors, got " + std::to_string(tensors_.size()));
    }

    std::unordered_map<std::string_view, const TensorView *> by_name;
    by_name.reserve(tensors_.size() * 2);
    for (const auto &t : tensors_) {
        if (!by_name.emplace(t.name, &t).second) {
            throw std::runtime_error("duplicate tensor name: " + t.name);
        }
    }

    auto require = [&](const std::string &name, GgufType type, uint64_t ne0, uint64_t ne1) -> const TensorView * {
        auto it = by_name.find(name);
        if (it == by_name.end()) throw std::runtime_error("missing required tensor: " + name);
        const TensorView *tv = it->second;
        uint32_t expected_dims = (ne1 == 0) ? 1 : 2;
        if (tv->type != type || tv->n_dims != expected_dims || tv->ne[0] != ne0 ||
            (expected_dims == 2 && tv->ne[1] != ne1)) {
            throw std::runtime_error("tensor shape/type mismatch for " + name);
        }
        return tv;
    };

    output_norm = require("output_norm.weight", GgufType::F32, 1536, 0);
    per_layer_model_proj = require("per_layer_model_proj.weight", GgufType::F16, 1536, 8960);
    per_layer_proj_norm = require("per_layer_proj_norm.weight", GgufType::F32, 256, 0);
    per_layer_token_embd = require("per_layer_token_embd.weight", GgufType::Q6_K, 8960, 262144);
    rope_freqs = require("rope_freqs.weight", GgufType::F32, 256, 0);
    token_embd = require("token_embd.weight", GgufType::Q6_K, 1536, 262144);

    for (int i = 0; i < 35; ++i) {
        LayerWeights &L = layers[i];
        L.index = i;
        L.is_global = (i % 5 == 4);
        L.has_kv = (i < 15);
        L.kv_source = L.has_kv ? i : (L.is_global ? 14 : 13);
        L.head_dim = L.is_global ? 512 : 256;
        L.ffn_dim = (i < 15) ? 6144 : 12288;

        const uint64_t q_dim = uint64_t(L.head_dim) * 8;
        const uint64_t kv_dim = uint64_t(L.head_dim);
        std::string pfx = "blk." + std::to_string(i) + ".";

        L.attn_norm = require(pfx + "attn_norm.weight", GgufType::F32, 1536, 0);
        L.attn_q = require(pfx + "attn_q.weight", GgufType::Q4_0, 1536, q_dim);
        L.attn_q_norm = require(pfx + "attn_q_norm.weight", GgufType::F32, kv_dim, 0);
        if (L.has_kv) {
            L.attn_k = require(pfx + "attn_k.weight", GgufType::Q4_0, 1536, kv_dim);
            L.attn_k_norm = require(pfx + "attn_k_norm.weight", GgufType::F32, kv_dim, 0);
            L.attn_v = require(pfx + "attn_v.weight", GgufType::Q4_0, 1536, kv_dim);
        }
        L.attn_output = require(pfx + "attn_output.weight", GgufType::Q4_0, q_dim, 1536);
        L.post_attention_norm = require(pfx + "post_attention_norm.weight", GgufType::F32, 1536, 0);

        L.ffn_norm = require(pfx + "ffn_norm.weight", GgufType::F32, 1536, 0);
        L.ffn_gate = require(pfx + "ffn_gate.weight", GgufType::Q4_0, 1536, uint64_t(L.ffn_dim));
        L.ffn_up = require(pfx + "ffn_up.weight", GgufType::Q4_0, 1536, uint64_t(L.ffn_dim));
        L.ffn_down = require(pfx + "ffn_down.weight", GgufType::Q4_0, uint64_t(L.ffn_dim), 1536);
        L.post_ffw_norm = require(pfx + "post_ffw_norm.weight", GgufType::F32, 1536, 0);

        L.inp_gate = require(pfx + "inp_gate.weight", GgufType::Q4_0, 1536, 256);
        L.proj = require(pfx + "proj.weight", GgufType::Q4_0, 256, 1536);
        L.post_norm = require(pfx + "post_norm.weight", GgufType::F32, 1536, 0);
        L.layer_output_scale = require(pfx + "layer_output_scale.weight", GgufType::F32, 1, 0);
    }
}

void ModelView::advise_memory() const {
    if (!base_ || !per_layer_token_embd) return;
    const size_t ps = size_t(sysconf(_SC_PAGESIZE));
    auto advise_range = [&](uint64_t start, uint64_t end, int advice) {
        uint64_t a = (start / ps) * ps;
        uint64_t b = std::min(file_size_, ((end + ps - 1) / ps) * ps);
        if (b > a) {
            madvise(const_cast<uint8_t *>(base_ + a), size_t(b - a), advice);
        }
    };
    const uint64_t ple_start = per_layer_token_embd->file_offset;
    const uint64_t ple_end = ple_start + per_layer_token_embd->payload_bytes;
    // PLE: random access by token ID
    advise_range(ple_start, ple_end, MADV_RANDOM);
    // Hot weights before and after PLE
    advise_range(data_offset_, ple_start, MADV_SEQUENTIAL);
    advise_range(ple_end, file_size_, MADV_SEQUENTIAL);
}

uint64_t ModelView::warm_hot_weights() const {
    if (!base_ || !per_layer_token_embd) return 0;
    const size_t ps = size_t(sysconf(_SC_PAGESIZE));
    uint64_t acc = 0;
    auto touch = [&](uint64_t start, uint64_t end) {
        for (uint64_t off = start; off < end; off += ps) {
            acc += base_[off];
        }
    };
    const uint64_t ple_start = per_layer_token_embd->file_offset;
    const uint64_t ple_end = ple_start + per_layer_token_embd->payload_bytes;
    touch(data_offset_, ple_start);
    touch(ple_end, file_size_);
    return acc;
}

}  // namespace e2b
