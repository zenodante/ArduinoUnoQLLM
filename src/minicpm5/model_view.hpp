#pragma once

#include <array>
#include <cstddef>
#include <cstdint>
#include <string>
#include <string_view>
#include <vector>

namespace minicpm5 {

enum class GgufType : uint32_t {
    F32 = 0,
    F16 = 1,
    Q4_K = 12,
    Q6_K = 14,
};

const char *gguf_type_name(GgufType t);
size_t gguf_block_elems(GgufType t);
size_t gguf_block_bytes(GgufType t);
uint64_t gguf_row_bytes(GgufType t, uint64_t ne0);

struct TensorView {
    std::string name;
    GgufType type = GgufType::F32;
    uint32_t n_dims = 0;
    uint64_t ne[4] = {1, 1, 1, 1};
    uint64_t row_bytes = 0;
    uint64_t file_offset = 0;
    uint64_t payload_bytes = 0;
    uint64_t padding_bytes = 0;
    const uint8_t *data = nullptr;

    const float *f32() const { return reinterpret_cast<const float *>(data); }
    const uint8_t *row_ptr(size_t row) const { return data + row * row_bytes; }
};

struct LayerWeights {
    int index = 0;
    const TensorView *attn_norm = nullptr;    // F32 [2048]
    const TensorView *attn_q = nullptr;       // Q4_K [2048, 2048]
    const TensorView *attn_k = nullptr;       // Q4_K [2048, 256]
    const TensorView *attn_v = nullptr;       // Q4_K or Q6_K [2048, 256]
    const TensorView *attn_output = nullptr;  // Q4_K [2048, 2048]
    const TensorView *ffn_norm = nullptr;     // F32 [2048]
    const TensorView *ffn_gate = nullptr;     // Q4_K [2048, 6144]
    const TensorView *ffn_up = nullptr;       // Q4_K [2048, 6144]
    const TensorView *ffn_down = nullptr;     // Q4_K or Q6_K [6144, 2048]
};

struct ModelMeta {
    std::string architecture;
    uint32_t alignment = 32;
    uint32_t block_count = 42;
    uint32_t context_length = 131072;
    uint32_t embedding_length = 2048;
    uint32_t feed_forward_length = 6144;
    uint32_t head_count = 16;
    uint32_t head_count_kv = 2;
    uint32_t key_length = 128;
    uint32_t value_length = 128;
    uint32_t rope_dim = 128;
    uint32_t vocab_size = 130560;
    float rope_freq_base = 5000000.0f;
    float rms_norm_eps = 1e-6f;
    float sampling_temp = 1.0f;
    float sampling_top_p = 0.95f;
    int32_t bos_id = 0;
    int32_t eos_id = 1;
    int32_t im_end_id = 130073;
    int32_t unk_id = 130074;
    int32_t pad_id = 1;
};

class ModelView {
public:
    ModelView() = default;
    ~ModelView();
    ModelView(const ModelView &) = delete;
    ModelView &operator=(const ModelView &) = delete;

    void open(const std::string &path);
    void close();

    void advise_memory() const;
    uint64_t warm_hot_weights() const;

    const uint8_t *file_base() const { return base_; }
    uint64_t file_size() const { return file_size_; }
    uint64_t data_offset() const { return data_offset_; }
    const ModelMeta &meta() const { return meta_; }
    const std::vector<TensorView> &tensors() const { return tensors_; }
    const TensorView *find_tensor(std::string_view name) const;
    uint64_t fingerprint() const { return fingerprint_; }

    const std::vector<std::string_view> &vocab_tokens() const { return vocab_tokens_; }
    const std::vector<int32_t> &vocab_types() const { return vocab_types_; }
    const std::vector<std::string_view> &vocab_merges() const { return vocab_merges_; }

    // Bound MiniCPM5-2B tensors
    const TensorView *token_embd = nullptr;   // Q4_K [2048, 130560]
    const TensorView *output_norm = nullptr;  // F32  [2048]
    const TensorView *output = nullptr;       // Q6_K [2048, 130560]
    std::array<LayerWeights, 42> layers{};

private:
    int fd_ = -1;
    const uint8_t *base_ = nullptr;
    uint64_t file_size_ = 0;
    uint64_t data_offset_ = 0;
    uint64_t fingerprint_ = 0;
    ModelMeta meta_{};
    std::vector<TensorView> tensors_;
    std::vector<std::string_view> vocab_tokens_;
    std::vector<int32_t> vocab_types_;
    std::vector<std::string_view> vocab_merges_;

    void bind_and_validate();
};

}  // namespace minicpm5
