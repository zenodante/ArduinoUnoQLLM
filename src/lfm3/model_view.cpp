#include "lfm3/model_view.hpp"

#include <algorithm>
#include <cmath>
#include <cstring>
#include <fcntl.h>
#include <limits>
#include <stdexcept>
#include <sys/mman.h>
#include <sys/stat.h>
#include <unistd.h>
#include <unordered_set>

namespace lfm3 {

const char *gguf_type_name(GgufType t) {
    switch (t) {
        case GgufType::F32: return "F32";
        case GgufType::F16: return "F16";
        case GgufType::Q4_0: return "Q4_0";
        case GgufType::Q4_K: return "Q4_K";
        case GgufType::Q6_K: return "Q6_K";
    }
    return "UNKNOWN";
}

const char *layer_type_name(LayerType t) {
    switch (t) {
        case LayerType::Conv: return "conv";
        case LayerType::FullAttention: return "full_attention";
        case LayerType::SlidingAttention: return "sliding_attention";
    }
    return "unknown";
}

size_t gguf_block_elems(GgufType t) {
    switch (t) {
        case GgufType::F32: return 1;
        case GgufType::F16: return 1;
        case GgufType::Q4_0: return 32;
        case GgufType::Q4_K: return 256;
        case GgufType::Q6_K: return 256;
    }
    throw std::runtime_error("unsupported LFM3 GGUF tensor type");
}

size_t gguf_block_bytes(GgufType t) {
    switch (t) {
        case GgufType::F32: return 4;
        case GgufType::F16: return 2;
        case GgufType::Q4_0: return 18;
        case GgufType::Q4_K: return 144;
        case GgufType::Q6_K: return 210;
    }
    throw std::runtime_error("unsupported LFM3 GGUF tensor type");
}

uint64_t gguf_row_bytes(GgufType t, uint64_t ne0) {
    const size_t be = gguf_block_elems(t);
    const size_t bb = gguf_block_bytes(t);
    if (ne0 == 0 || (ne0 % be) != 0) {
        throw std::runtime_error("tensor ne0 not divisible by block size");
    }
    const uint64_t nb = ne0 / be;
    if (nb > std::numeric_limits<uint64_t>::max() / bb) {
        throw std::runtime_error("tensor row_bytes overflow");
    }
    return nb * bb;
}

namespace {

inline uint64_t align_up(uint64_t v, uint64_t a) {
    return (v + a - 1) / a * a;
}

inline uint64_t fnv1a_bytes(uint64_t h, const void *ptr, size_t nbytes) {
    const uint8_t *p = static_cast<const uint8_t *>(ptr);
    for (size_t i = 0; i < nbytes; ++i) {
        h ^= uint64_t(p[i]);
        h *= 1099511628211ULL;
    }
    return h;
}

struct Cursor {
    const uint8_t *base;
    uint64_t size;
    uint64_t pos;

    void require(uint64_t n) const {
        if (n > size || pos > size - n) {
            throw std::runtime_error("unexpected EOF while parsing LFM3 GGUF");
        }
    }

    template <typename T>
    T read() {
        require(sizeof(T));
        T v{};
        std::memcpy(&v, base + pos, sizeof(T));
        pos += sizeof(T);
        return v;
    }

    std::string_view read_sv() {
        uint64_t n = read<uint64_t>();
        require(n);
        std::string_view sv(reinterpret_cast<const char *>(base + pos), size_t(n));
        pos += n;
        return sv;
    }

    uint32_t read_u32_any(uint32_t vt) {
        if (vt == 4) return read<uint32_t>();
        if (vt == 5) return uint32_t(read<int32_t>());
        if (vt == 7) return uint32_t(read<uint8_t>());
        if (vt == 0) return uint32_t(read<uint8_t>());
        if (vt == 2) return uint32_t(read<uint16_t>());
        throw std::runtime_error("unexpected integer metadata type in LFM3 GGUF");
    }

    void skip_value(uint32_t vtype) {
        switch (vtype) {
            case 0: case 1: case 7: require(1); pos += 1; break;
            case 2: case 3: require(2); pos += 2; break;
            case 4: case 5: case 6: require(4); pos += 4; break;
            case 10: case 11: case 12: require(8); pos += 8; break;
            case 8: (void)read_sv(); break;
            case 9: {
                uint32_t at = read<uint32_t>();
                uint64_t an = read<uint64_t>();
                if (at == 0 || at == 1 || at == 7) { require(an); pos += an; }
                else if (at == 2 || at == 3) { require(an * 2); pos += an * 2; }
                else if (at == 4 || at == 5 || at == 6) { require(an * 4); pos += an * 4; }
                else if (at == 10 || at == 11 || at == 12) { require(an * 8); pos += an * 8; }
                else {
                    for (uint64_t i = 0; i < an; ++i) skip_value(at);
                }
                break;
            }
            default:
                throw std::runtime_error("unsupported GGUF metadata value type");
        }
    }
};

}  // namespace

ModelView::~ModelView() {
    close();
}

void ModelView::close() {
    if (base_ && base_ != MAP_FAILED) {
        munmap(const_cast<uint8_t *>(base_), size_t(file_size_));
    }
    base_ = nullptr;
    if (fd_ >= 0) ::close(fd_);
    fd_ = -1;
    file_size_ = 0;
    data_offset_ = 0;
    fingerprint_ = 0;
    is_q4_0_model_ = false;
    tensors_.clear();
    vocab_tokens_.clear();
    vocab_types_.clear();
    vocab_merges_.clear();
    token_embd = output_norm = rope_freqs = nullptr;
    for (auto &L : layers) L = LayerWeights{};
}

void ModelView::open(const std::string &path) {
    close();
    fd_ = ::open(path.c_str(), O_RDONLY);
    if (fd_ < 0) throw std::runtime_error("failed to open LFM3 GGUF: " + path);
    struct stat st{};
    if (fstat(fd_, &st) != 0 || st.st_size < 24) {
        close();
        throw std::runtime_error("invalid LFM3 GGUF file: " + path);
    }
    file_size_ = uint64_t(st.st_size);
    void *m = mmap(nullptr, size_t(file_size_), PROT_READ, MAP_PRIVATE, fd_, 0);
    if (m == MAP_FAILED) {
        close();
        throw std::runtime_error("mmap failed for LFM3 GGUF: " + path);
    }
    base_ = static_cast<const uint8_t *>(m);

    try {
        Cursor c{base_, file_size_, 0};
        uint8_t magic[4];
        for (int i = 0; i < 4; ++i) magic[i] = c.read<uint8_t>();
        if (std::memcmp(magic, "GGUF", 4) != 0) {
            throw std::runtime_error("bad GGUF magic");
        }
        uint32_t ver = c.read<uint32_t>();
        if (ver != 3) throw std::runtime_error("unsupported GGUF version (expected 3)");
        uint64_t n_tensors = c.read<uint64_t>();
        uint64_t n_kv = c.read<uint64_t>();
        if (n_tensors == 0 || n_tensors > 10000) throw std::runtime_error("invalid tensor count");

        meta_ = ModelMeta{};
        for (uint64_t i = 0; i < n_kv; ++i) {
            std::string_view k = c.read_sv();
            uint32_t vt = c.read<uint32_t>();
            if (k == "general.architecture" && vt == 8) {
                meta_.architecture = std::string(c.read_sv());
            } else if (k == "general.name" && vt == 8) {
                meta_.model_name = std::string(c.read_sv());
            } else if (k == "general.alignment" && vt == 4) {
                meta_.alignment = c.read<uint32_t>();
            } else if (k == "lfm3.block_count" && vt == 4) {
                meta_.block_count = c.read<uint32_t>();
            } else if (k == "lfm3.context_length" && vt == 4) {
                meta_.context_length = c.read<uint32_t>();
            } else if (k == "lfm3.embedding_length" && vt == 4) {
                meta_.embedding_length = c.read<uint32_t>();
            } else if (k == "lfm3.feed_forward_length" && vt == 4) {
                meta_.feed_forward_length = c.read<uint32_t>();
            } else if (k == "lfm3.attention.head_count" && vt == 4) {
                meta_.head_count = c.read<uint32_t>();
            } else if (k == "lfm3.attention.head_count_kv" && vt == 9) {
                uint32_t at = c.read<uint32_t>();
                uint64_t an = c.read<uint64_t>();
                meta_.head_count_kv.reserve(size_t(an));
                for (uint64_t j = 0; j < an; ++j) meta_.head_count_kv.push_back(c.read_u32_any(at));
            } else if (k == "lfm3.attention.sliding_window_pattern" && vt == 9) {
                uint32_t at = c.read<uint32_t>();
                uint64_t an = c.read<uint64_t>();
                meta_.sliding_window_pattern.reserve(size_t(an));
                for (uint64_t j = 0; j < an; ++j) meta_.sliding_window_pattern.push_back(c.read_u32_any(at));
            } else if (k == "lfm3.attention.sliding_window" && vt == 4) {
                meta_.sliding_window = c.read<uint32_t>();
            } else if (k == "lfm3.shortconv.l_cache" && vt == 4) {
                meta_.shortconv_l_cache = c.read<uint32_t>();
            } else if (k == "lfm3.attention.key_length" && vt == 4) {
                meta_.key_length = c.read<uint32_t>();
            } else if (k == "lfm3.attention.value_length" && vt == 4) {
                meta_.value_length = c.read<uint32_t>();
            } else if (k == "lfm3.rope.dimension_count" && vt == 4) {
                meta_.rope_dim = c.read<uint32_t>();
            } else if (k == "lfm3.rope.freq_base" && vt == 6) {
                meta_.rope_freq_base = c.read<float>();
            } else if (k == "lfm3.rope.freq_base_swa" && vt == 6) {
                meta_.rope_freq_base_swa = c.read<float>();
            } else if (k == "lfm3.attention.layer_norm_rms_epsilon" && vt == 6) {
                meta_.rms_norm_eps = c.read<float>();
            } else if (k == "general.sampling.temp" && vt == 6) {
                meta_.sampling_temp = c.read<float>();
            } else if (k == "general.sampling.top_k" && (vt == 4 || vt == 5)) {
                meta_.sampling_top_k = (vt == 5) ? c.read<int32_t>() : int32_t(c.read<uint32_t>());
            } else if (k == "general.sampling.penalty_repeat" && vt == 6) {
                meta_.sampling_penalty_repeat = c.read<float>();
            } else if (k == "tokenizer.ggml.model" && vt == 8) {
                meta_.tokenizer_model = std::string(c.read_sv());
            } else if (k == "tokenizer.ggml.pre" && vt == 8) {
                meta_.tokenizer_pre = std::string(c.read_sv());
            } else if (k == "tokenizer.chat_template" && vt == 8) {
                meta_.chat_template = std::string(c.read_sv());
                meta_.chat_template_hash = fnv1a_bytes(14695981039346656037ULL,
                                                       meta_.chat_template.data(),
                                                       meta_.chat_template.size());
            } else if (k == "tokenizer.ggml.bos_token_id" && vt == 4) {
                meta_.bos_id = int32_t(c.read<uint32_t>());
            } else if (k == "tokenizer.ggml.eos_token_id" && vt == 4) {
                meta_.eos_id = int32_t(c.read<uint32_t>());
            } else if (k == "tokenizer.ggml.padding_token_id" && vt == 4) {
                meta_.pad_id = int32_t(c.read<uint32_t>());
            } else if (k == "tokenizer.ggml.add_bos_token" && vt == 7) {
                meta_.add_bos_token = (c.read<uint8_t>() != 0);
            } else if (k == "tokenizer.ggml.add_eos_token" && vt == 7) {
                meta_.add_eos_token = (c.read<uint8_t>() != 0);
            } else if (k == "tokenizer.ggml.tokens" && vt == 9) {
                uint32_t at = c.read<uint32_t>();
                uint64_t an = c.read<uint64_t>();
                if (at != 8) throw std::runtime_error("tokens array must be strings");
                vocab_tokens_.reserve(size_t(an));
                for (uint64_t j = 0; j < an; ++j) vocab_tokens_.push_back(c.read_sv());
                meta_.vocab_size = uint32_t(an);
            } else if (k == "tokenizer.ggml.token_type" && vt == 9) {
                uint32_t at = c.read<uint32_t>();
                uint64_t an = c.read<uint64_t>();
                if (at != 5 && at != 4) throw std::runtime_error("token_type array must be int32/uint32");
                vocab_types_.reserve(size_t(an));
                for (uint64_t j = 0; j < an; ++j) vocab_types_.push_back(c.read<int32_t>());
            } else if (k == "tokenizer.ggml.merges" && vt == 9) {
                uint32_t at = c.read<uint32_t>();
                uint64_t an = c.read<uint64_t>();
                if (at != 8) throw std::runtime_error("merges array must be strings");
                vocab_merges_.reserve(size_t(an));
                for (uint64_t j = 0; j < an; ++j) vocab_merges_.push_back(c.read_sv());
            } else {
                c.skip_value(vt);
            }
        }

        if (meta_.alignment == 0 || (meta_.alignment & (meta_.alignment - 1)) != 0) {
            throw std::runtime_error("invalid GGUF alignment");
        }

        tensors_.reserve(size_t(n_tensors));
        std::unordered_set<std::string> seen;
        seen.reserve(size_t(n_tensors) * 2);

        for (uint64_t i = 0; i < n_tensors; ++i) {
            TensorView tv;
            tv.name = std::string(c.read_sv());
            if (!seen.insert(tv.name).second) {
                throw std::runtime_error("duplicate tensor in GGUF: " + tv.name);
            }
            tv.n_dims = c.read<uint32_t>();
            if (tv.n_dims < 1 || tv.n_dims > 4) {
                throw std::runtime_error("invalid tensor dims for " + tv.name);
            }
            for (uint32_t d = 0; d < tv.n_dims; ++d) tv.ne[d] = c.read<uint64_t>();
            uint32_t raw_t = c.read<uint32_t>();
            if (raw_t != 0 && raw_t != 1 && raw_t != 2 && raw_t != 12 && raw_t != 14) {
                throw std::runtime_error("unsupported tensor type " + std::to_string(raw_t) + " for " + tv.name);
            }
            tv.type = static_cast<GgufType>(raw_t);
            uint64_t rel_off = c.read<uint64_t>();
            if ((rel_off % meta_.alignment) != 0) {
                throw std::runtime_error("unaligned tensor offset for " + tv.name);
            }
            tv.row_bytes = gguf_row_bytes(tv.type, tv.ne[0]);
            uint64_t n_rows = 1;
            for (uint32_t d = 1; d < tv.n_dims; ++d) {
                if (tv.ne[d] > 0 && n_rows > std::numeric_limits<uint64_t>::max() / tv.ne[d]) {
                    throw std::runtime_error("tensor row count overflow for " + tv.name);
                }
                n_rows *= tv.ne[d];
            }
            if (tv.row_bytes > 0 && n_rows > std::numeric_limits<uint64_t>::max() / tv.row_bytes) {
                throw std::runtime_error("tensor payload_bytes overflow for " + tv.name);
            }
            tv.payload_bytes = tv.row_bytes * n_rows;
            tv.file_offset = rel_off;
            tensors_.push_back(std::move(tv));
        }

        data_offset_ = align_up(c.pos, meta_.alignment);
        for (auto &tv : tensors_) {
            if (tv.file_offset > file_size_ - data_offset_ ||
                tv.payload_bytes > file_size_ - (data_offset_ + tv.file_offset)) {
                throw std::runtime_error("tensor exceeds GGUF file bounds: " + tv.name);
            }
            tv.file_offset += data_offset_;
            tv.data = base_ + tv.file_offset;
        }

        // Verify non-overlapping tensors and compute padding bytes
        std::vector<size_t> order(tensors_.size());
        for (size_t i = 0; i < order.size(); ++i) order[i] = i;
        std::sort(order.begin(), order.end(), [&](size_t a, size_t b) {
            return tensors_[a].file_offset < tensors_[b].file_offset;
        });
        for (size_t i = 0; i < order.size(); ++i) {
            auto &cur = tensors_[order[i]];
            uint64_t end = cur.file_offset + cur.payload_bytes;
            uint64_t next = (i + 1 < order.size()) ? tensors_[order[i + 1]].file_offset : file_size_;
            if (end > next) throw std::runtime_error("overlapping tensors in GGUF: " + cur.name);
            cur.padding_bytes = next - end;
        }

        bind_and_validate();
    } catch (...) {
        close();
        throw;
    }
}

const TensorView *ModelView::find_tensor(std::string_view name) const {
    for (const auto &t : tensors_) {
        if (t.name == name) return &t;
    }
    return nullptr;
}

void ModelView::bind_and_validate() {
    if (meta_.architecture != "lfm3") {
        throw std::runtime_error("GGUF architecture is not lfm3: " + meta_.architecture);
    }
    if (meta_.block_count != kNumLayers ||
        meta_.embedding_length != kHiddenSize ||
        meta_.feed_forward_length != kFfnSize ||
        meta_.head_count != kNumQHeads ||
        meta_.key_length != kHeadDim ||
        meta_.value_length != kHeadDim ||
        meta_.rope_dim != kHeadDim ||
        meta_.sliding_window != kSlidingWindow ||
        meta_.shortconv_l_cache != kConvKernelSize ||
        meta_.vocab_size != kVocabSize) {
        throw std::runtime_error("GGUF metadata does not match LFM3-1.7B dimensions");
    }
    if (meta_.head_count_kv.size() != kNumLayers ||
        meta_.sliding_window_pattern.size() != kNumLayers) {
        throw std::runtime_error("missing per-layer head_count_kv or sliding_window_pattern in GGUF");
    }
    if (tensors_.size() != 287) {
        throw std::runtime_error("expected 287 tensors in LFM3-1.7B GGUF, got " +
                                 std::to_string(tensors_.size()));
    }

    auto req_f32 = [&](const std::string &name, uint64_t ne0, uint64_t ne1 = 0) -> const TensorView * {
        const TensorView *t = find_tensor(name);
        if (!t) throw std::runtime_error("missing tensor: " + name);
        if (t->type != GgufType::F32) throw std::runtime_error("expected F32 tensor: " + name);
        if (t->ne[0] != ne0 || (ne1 > 0 && (t->n_dims < 2 || t->ne[1] != ne1))) {
            throw std::runtime_error("unexpected shape for " + name);
        }
        return t;
    };

    auto req_mat = [&](const std::string &name, uint64_t ne0, uint64_t ne1) -> const TensorView * {
        const TensorView *t = find_tensor(name);
        if (!t) throw std::runtime_error("missing tensor: " + name);
        if (t->type != GgufType::Q4_0 && t->type != GgufType::Q4_K &&
            t->type != GgufType::Q6_K && t->type != GgufType::F16 &&
            t->type != GgufType::F32) {
            throw std::runtime_error("unsupported matrix type for " + name);
        }
        if (t->n_dims < 2 || t->ne[0] != ne0 || t->ne[1] != ne1) {
            throw std::runtime_error("unexpected matrix shape for " + name);
        }
        return t;
    };

    token_embd = req_mat("token_embd.weight", kHiddenSize, kVocabSize);
    output_norm = req_f32("output_norm.weight", kHiddenSize);
    rope_freqs = req_f32("rope_freqs.weight", kHeadDim / 2);

    // Inspect rope_freqs.weight to determine active global rotary pairs
    const float *rf = rope_freqs->f32();
    int rot_pairs = 0;
    for (int i = 0; i < kHeadDim / 2; ++i) {
        if (std::fabs(rf[i] - 1.0f) < 1e-3f) {
            if (rot_pairs != i) {
                throw std::runtime_error("non-contiguous rope_freqs.weight active prefix");
            }
            ++rot_pairs;
        }
    }
    if (rot_pairs != 32) {
        throw std::runtime_error("expected 32 active global RoPE pairs in rope_freqs.weight, got " +
                                 std::to_string(rot_pairs));
    }
    meta_.global_rot_pairs = rot_pairs;
    meta_.sliding_rot_pairs = kHeadDim / 2;

    int conv_cnt = 0, full_cnt = 0, swa_cnt = 0;
    size_t q4_0_count = 0;
    for (const auto &t : tensors_) {
        if (t.type == GgufType::Q4_0) ++q4_0_count;
    }
    is_q4_0_model_ = (q4_0_count > 0);

    for (int l = 0; l < kNumLayers; ++l) {
        const std::string p = "blk." + std::to_string(l) + ".";
        LayerWeights &L = layers[size_t(l)];
        L.index = l;

        const uint32_t kv_h = meta_.head_count_kv[size_t(l)];
        const uint32_t swa = meta_.sliding_window_pattern[size_t(l)];
        if (kv_h == 0) {
            L.type = LayerType::Conv;
            L.type_index = conv_cnt++;
        } else if (kv_h == kNumKvHeads && swa == 0) {
            L.type = LayerType::FullAttention;
            L.type_index = full_cnt++;
        } else if (kv_h == kNumKvHeads && swa != 0) {
            L.type = LayerType::SlidingAttention;
            L.type_index = swa_cnt++;
        } else {
            throw std::runtime_error("unexpected layer config at layer " + std::to_string(l));
        }

        L.attn_norm = req_f32(p + "attn_norm.weight", kHiddenSize);
        L.post_attention_norm = req_f32(p + "post_attention_norm.weight", kHiddenSize);
        L.ffn_norm = req_f32(p + "ffn_norm.weight", kHiddenSize);
        L.post_ffw_norm = req_f32(p + "post_ffw_norm.weight", kHiddenSize);

        L.ffn_gate = req_mat(p + "ffn_gate.weight", kHiddenSize, kFfnSize);
        L.ffn_up = req_mat(p + "ffn_up.weight", kHiddenSize, kFfnSize);
        L.ffn_down = req_mat(p + "ffn_down.weight", kFfnSize, kHiddenSize);

        if (L.type == LayerType::Conv) {
            L.shortconv_in_proj = req_mat(p + "shortconv.in_proj.weight", kHiddenSize, 3 * kHiddenSize);
            L.shortconv_conv = req_f32(p + "shortconv.conv.weight", kConvKernelSize, kHiddenSize);
            L.shortconv_out_proj = req_mat(p + "shortconv.out_proj.weight", kHiddenSize, kHiddenSize);
        } else {
            L.attn_q = req_mat(p + "attn_q.weight", kHiddenSize, kNumQHeads * kHeadDim);
            L.attn_k = req_mat(p + "attn_k.weight", kHiddenSize, kNumKvHeads * kHeadDim);
            L.attn_v = req_mat(p + "attn_v.weight", kHiddenSize, kNumKvHeads * kHeadDim);
            L.attn_output = req_mat(p + "attn_output.weight", kNumQHeads * kHeadDim, kHiddenSize);
            L.attn_gate = req_mat(p + "attn_gate.weight", kHiddenSize, kNumQHeads);
            L.attn_q_norm = req_f32(p + "attn_q_norm.weight", kHeadDim);
            L.attn_k_norm = req_f32(p + "attn_k_norm.weight", kHeadDim);
        }
    }

    if (conv_cnt != kNumConvLayers || full_cnt != kNumFullAttnLayers || swa_cnt != kNumSlidingAttnLayers) {
        throw std::runtime_error("unexpected LFM3 layer type counts");
    }

    // Locate special tokens by string when present
    for (size_t i = 0; i < vocab_tokens_.size(); ++i) {
        if (vocab_tokens_[i] == "<|im_start|>") meta_.im_start_id = int32_t(i);
        else if (vocab_tokens_[i] == "<|im_end|>") meta_.im_end_id = int32_t(i);
        else if (vocab_tokens_[i] == "<think>") meta_.think_start_id = int32_t(i);
        else if (vocab_tokens_[i] == "</think>") meta_.think_end_id = int32_t(i);
    }

    // Deterministic 64-bit model fingerprint
    uint64_t h = 14695981039346656037ULL;
    h = fnv1a_bytes(h, &file_size_, sizeof(file_size_));
    h = fnv1a_bytes(h, &data_offset_, sizeof(data_offset_));
    h = fnv1a_bytes(h, &meta_.block_count, sizeof(meta_.block_count));
    h = fnv1a_bytes(h, &meta_.embedding_length, sizeof(meta_.embedding_length));
    h = fnv1a_bytes(h, &meta_.feed_forward_length, sizeof(meta_.feed_forward_length));
    h = fnv1a_bytes(h, &meta_.vocab_size, sizeof(meta_.vocab_size));
    h = fnv1a_bytes(h, &meta_.chat_template_hash, sizeof(meta_.chat_template_hash));
    for (const auto &t : tensors_) {
        h = fnv1a_bytes(h, t.name.data(), t.name.size());
        uint32_t ty = uint32_t(t.type);
        h = fnv1a_bytes(h, &ty, sizeof(ty));
        h = fnv1a_bytes(h, &t.file_offset, sizeof(t.file_offset));
        h = fnv1a_bytes(h, &t.payload_bytes, sizeof(t.payload_bytes));
    }
    if (token_embd->payload_bytes >= 64) h = fnv1a_bytes(h, token_embd->data, 64);
    if (layers[0].ffn_gate->payload_bytes >= 64) h = fnv1a_bytes(h, layers[0].ffn_gate->data, 64);
    fingerprint_ = h ? h : 1ULL;
}

void ModelView::advise_memory() const {
    if (!base_) return;
    if (token_embd) {
        madvise(const_cast<uint8_t *>(token_embd->data), size_t(token_embd->payload_bytes), MADV_SEQUENTIAL);
    }
}

uint64_t ModelView::warm_hot_weights() const {
    if (!base_) return 0;
    uint64_t acc = 0;
    auto touch = [&](const TensorView *t) {
        if (!t) return;
        madvise(const_cast<uint8_t *>(t->data), size_t(t->payload_bytes), MADV_WILLNEED);
        for (uint64_t off = 0; off < t->payload_bytes; off += 4096) acc += t->data[off];
    };
    touch(output_norm);
    touch(token_embd);
    for (const auto &L : layers) {
        touch(L.attn_norm);
        touch(L.post_attention_norm);
        touch(L.ffn_norm);
        touch(L.post_ffw_norm);
        touch(L.ffn_gate);
        touch(L.ffn_up);
        touch(L.ffn_down);
        if (L.type == LayerType::Conv) {
            touch(L.shortconv_in_proj);
            touch(L.shortconv_conv);
            touch(L.shortconv_out_proj);
        } else {
            touch(L.attn_q);
            touch(L.attn_k);
            touch(L.attn_v);
            touch(L.attn_output);
            touch(L.attn_gate);
            touch(L.attn_q_norm);
            touch(L.attn_k_norm);
        }
    }
    return acc;
}

}  // namespace lfm3
