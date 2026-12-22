#pragma once

#include <array>
#include <cstddef>
#include <cstdint>
#include <string>
#include <string_view>
#include <vector>

namespace lfm3 {

constexpr int kNumLayers = 24;
constexpr int kNumConvLayers = 13;
constexpr int kNumFullAttnLayers = 6;
constexpr int kNumSlidingAttnLayers = 5;
constexpr int kHiddenSize = 2048;
constexpr int kFfnSize = 7680;
constexpr int kNumQHeads = 16;
constexpr int kNumKvHeads = 4;
constexpr int kHeadDim = 128;
constexpr int kGqaGroup = kNumQHeads / kNumKvHeads;  // 4
constexpr int kConvKernelSize = 7;
constexpr int kConvHistoryLen = kConvKernelSize - 1;  // 6
constexpr int kSlidingWindow = 256;
constexpr int kVocabSize = 128000;

enum class GgufType : uint32_t {
    F32 = 0,
    F16 = 1,
    Q4_0 = 2,
    Q4_K = 12,
    Q6_K = 14,
};

enum class LayerType : uint8_t {
    Conv = 0,
    FullAttention = 1,
    SlidingAttention = 2,
};

const char *gguf_type_name(GgufType t);
const char *layer_type_name(LayerType t);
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
    LayerType type = LayerType::Conv;
    int type_index = -1;  // 0..12 for Conv, 0..5 for FullAttention, 0..4 for SlidingAttention

    // Common sandwich norms & FFN
    const TensorView *attn_norm = nullptr;           // F32 [2048]
    const TensorView *post_attention_norm = nullptr; // F32 [2048]
    const TensorView *ffn_norm = nullptr;            // F32 [2048]
    const TensorView *post_ffw_norm = nullptr;       // F32 [2048]
    const TensorView *ffn_gate = nullptr;            // [2048, 7680]
    const TensorView *ffn_up = nullptr;              // [2048, 7680]
    const TensorView *ffn_down = nullptr;            // [7680, 2048]

    // ShortConv weights (type == Conv)
    const TensorView *shortconv_in_proj = nullptr;   // [2048, 6144]
    const TensorView *shortconv_conv = nullptr;      // F32 [7, 2048]
    const TensorView *shortconv_out_proj = nullptr;  // [2048, 2048]

    // Attention weights (type == FullAttention or SlidingAttention)
    const TensorView *attn_q = nullptr;              // [2048, 2048]
    const TensorView *attn_k = nullptr;              // [2048, 512]
    const TensorView *attn_v = nullptr;              // [2048, 512]
    const TensorView *attn_output = nullptr;         // [2048, 2048]
    const TensorView *attn_gate = nullptr;           // [2048, 16]
    const TensorView *attn_q_norm = nullptr;         // F32 [128]
    const TensorView *attn_k_norm = nullptr;         // F32 [128]
};

struct ModelMeta {
    std::string architecture;
    std::string model_name;
    std::string tokenizer_model;
    std::string tokenizer_pre;
    std::string chat_template;
    uint64_t chat_template_hash = 0;

    uint32_t alignment = 32;
    uint32_t block_count = kNumLayers;
    uint32_t context_length = 262144;
    uint32_t embedding_length = kHiddenSize;
    uint32_t feed_forward_length = kFfnSize;
    uint32_t head_count = kNumQHeads;
    std::vector<uint32_t> head_count_kv;
    std::vector<uint32_t> sliding_window_pattern;
    uint32_t sliding_window = kSlidingWindow;
    uint32_t shortconv_l_cache = kConvKernelSize;
    uint32_t key_length = kHeadDim;
    uint32_t value_length = kHeadDim;
    uint32_t rope_dim = kHeadDim;
    uint32_t vocab_size = kVocabSize;

    float rope_freq_base = 1000000.0f;
    float rope_freq_base_swa = 10000.0f;
    float rms_norm_eps = 1e-5f;
    int global_rot_pairs = 32;
    int sliding_rot_pairs = 64;

    float sampling_temp = 0.1f;
    int32_t sampling_top_k = 50;
    float sampling_penalty_repeat = 1.1f;

    int32_t bos_id = 124894;
    int32_t eos_id = 124900;
    int32_t pad_id = 124893;
    int32_t im_start_id = 124899;
    int32_t im_end_id = 124900;
    int32_t think_start_id = 124901;
    int32_t think_end_id = 124902;
    bool add_bos_token = false;
    bool add_eos_token = false;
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
    bool is_q4_0_model() const { return is_q4_0_model_; }

    const std::vector<std::string_view> &vocab_tokens() const { return vocab_tokens_; }
    const std::vector<int32_t> &vocab_types() const { return vocab_types_; }
    const std::vector<std::string_view> &vocab_merges() const { return vocab_merges_; }

    // Bound LFM3-1.7B tensors (token_embd is tied for both input embedding and output LM head)
    const TensorView *token_embd = nullptr;   // Q6_K [2048, 128000]
    const TensorView *output_norm = nullptr;  // F32  [2048]
    const TensorView *rope_freqs = nullptr;   // F32  [64]
    std::array<LayerWeights, kNumLayers> layers{};

private:
    int fd_ = -1;
    const uint8_t *base_ = nullptr;
    uint64_t file_size_ = 0;
    uint64_t data_offset_ = 0;
    uint64_t fingerprint_ = 0;
    bool is_q4_0_model_ = false;
    ModelMeta meta_{};
    std::vector<TensorView> tensors_;
    std::vector<std::string_view> vocab_tokens_;
    std::vector<int32_t> vocab_types_;
    std::vector<std::string_view> vocab_merges_;

    void bind_and_validate();
};

}  // namespace lfm3
