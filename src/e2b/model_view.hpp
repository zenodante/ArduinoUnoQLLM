#pragma once

#include <array>
#include <cstddef>
#include <cstdint>
#include <string>
#include <string_view>
#include <vector>

namespace e2b {

enum class GgufType : uint32_t {
    F32 = 0,
    F16 = 1,
    Q4_0 = 2,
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
    bool is_global = false;
    bool has_kv = false;
    int kv_source = 0;
    int head_dim = 256;
    int ffn_dim = 6144;

    const TensorView *attn_norm = nullptr;
    const TensorView *attn_q = nullptr;
    const TensorView *attn_q_norm = nullptr;
    const TensorView *attn_k = nullptr;       // non-null iff has_kv
    const TensorView *attn_k_norm = nullptr;  // non-null iff has_kv
    const TensorView *attn_v = nullptr;       // non-null iff has_kv
    const TensorView *attn_output = nullptr;
    const TensorView *post_attention_norm = nullptr;

    const TensorView *ffn_norm = nullptr;
    const TensorView *ffn_gate = nullptr;
    const TensorView *ffn_up = nullptr;
    const TensorView *ffn_down = nullptr;
    const TensorView *post_ffw_norm = nullptr;

    const TensorView *inp_gate = nullptr;
    const TensorView *proj = nullptr;
    const TensorView *post_norm = nullptr;
    const TensorView *layer_output_scale = nullptr;
};

struct ModelMeta {
    std::string architecture;
    uint32_t alignment = 32;
    uint32_t block_count = 35;
    uint32_t embedding_length = 1536;
    uint32_t head_count = 8;
    uint32_t head_count_kv = 1;
    uint32_t key_length = 512;
    uint32_t key_length_swa = 256;
    uint32_t sliding_window = 512;
    uint32_t shared_kv_layers = 20;
    uint32_t ple_dim = 256;
    float rope_freq_base = 1000000.0f;
    float rope_freq_base_swa = 10000.0f;
    float rms_norm_eps = 1e-6f;
    float final_logit_softcapping = 30.0f;
    uint32_t sampling_top_k = 64;
    float sampling_top_p = 0.95f;
    float sampling_temp = 1.0f;
    int32_t bos_id = 2;
    int32_t eos_id = 1;
    int32_t unk_id = 3;
    int32_t pad_id = 0;
};

class ModelView {
public:
    ModelView() = default;
    ~ModelView();
    ModelView(const ModelView &) = delete;
    ModelView &operator=(const ModelView &) = delete;

    void open(const std::string &path);
    void close();

    // Advise OS page cache: MADV_RANDOM on PLE table, MADV_WILLNEED on hot weights.
    void advise_memory() const;
    // Sequentially touch hot weight regions (excluding PLE) to warm page cache.
    uint64_t warm_hot_weights() const;

    const uint8_t *file_base() const { return base_; }
    uint64_t file_size() const { return file_size_; }
    uint64_t data_offset() const { return data_offset_; }
    const ModelMeta &meta() const { return meta_; }
    const std::vector<TensorView> &tensors() const { return tensors_; }
    const TensorView *find_tensor(std::string_view name) const;

    // Zero-copy views into mmap for tokenizer data
    const std::vector<std::string_view> &vocab_tokens() const { return vocab_tokens_; }
    const std::vector<int32_t> &vocab_types() const { return vocab_types_; }
    const std::vector<std::string_view> &vocab_merges() const { return vocab_merges_; }

    // Bound Gemma 4 E2B tensors
    const TensorView *output_norm = nullptr;
    const TensorView *per_layer_model_proj = nullptr;
    const TensorView *per_layer_proj_norm = nullptr;
    const TensorView *per_layer_token_embd = nullptr;
    const TensorView *rope_freqs = nullptr;
    const TensorView *token_embd = nullptr;
    std::array<LayerWeights, 35> layers{};

private:
    int fd_ = -1;
    const uint8_t *base_ = nullptr;
    uint64_t file_size_ = 0;
    uint64_t data_offset_ = 0;
    ModelMeta meta_{};
    std::vector<TensorView> tensors_;
    std::vector<std::string_view> vocab_tokens_;
    std::vector<int32_t> vocab_types_;
    std::vector<std::string_view> vocab_merges_;

    void bind_e2b_tensors();
};

}  // namespace e2b
