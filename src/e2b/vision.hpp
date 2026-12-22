#pragma once

#include <cstddef>
#include <cstdint>
#include <string>
#include <vector>

#include "cpu/thread_pool.hpp"

namespace e2b {

// Official Gemma 4 vision soft-token budget tiers.
inline bool is_valid_vision_tokens(int n) {
    return n == 70 || n == 140 || n == 280 || n == 560 || n == 1120;
}

struct VisionImageMeta {
    int orig_w = 0;
    int orig_h = 0;
    int resized_w = 0;
    int resized_h = 0;
    int patch_w = 0;
    int patch_h = 0;
    int n_patches = 0;
    int n_soft_tokens = 0;
    uint64_t image_key_hash = 0;  // FNV-1a hash of raw image file bytes + soft-token tier
};

struct VisionEncodeResult {
    VisionImageMeta meta{};
    std::vector<float> embeddings;  // [n_soft_tokens * 1536]
    double decode_resize_ms = 0.0;
    double vit_ms = 0.0;
    double pool_proj_ms = 0.0;
    double total_ms = 0.0;
};

struct VisionTensorView {
    std::string name;
    uint32_t type = 0;  // 0=F32, 1=F16, 30=BF16
    uint32_t n_dims = 0;
    uint64_t ne[4] = {1, 1, 1, 1};
    uint64_t offset = 0;
    uint64_t nbytes = 0;
    const uint8_t *data = nullptr;

    const float *f32() const { return reinterpret_cast<const float *>(data); }
    const uint16_t *u16() const { return reinterpret_cast<const uint16_t *>(data); }
};

struct ClippedLinear {
    const VisionTensorView *w = nullptr;  // [in_dim, out_dim] in GGUF -> C-order [out_dim, in_dim]
    float in_min = -1e30f;
    float in_max = 1e30f;
    float out_min = -1e30f;
    float out_max = 1e30f;
    bool has_in_clip = false;
    bool has_out_clip = false;
};

struct VisionLayer {
    const VisionTensorView *ln1 = nullptr;
    const VisionTensorView *ln2 = nullptr;
    const VisionTensorView *attn_post_norm = nullptr;
    const VisionTensorView *ffn_post_norm = nullptr;
    const VisionTensorView *q_norm = nullptr;
    const VisionTensorView *k_norm = nullptr;
    ClippedLinear q;
    ClippedLinear k;
    ClippedLinear v;
    ClippedLinear o;
    ClippedLinear gate;
    ClippedLinear up;
    ClippedLinear down;
};

class VisionEncoder {
public:
    VisionEncoder() = default;
    ~VisionEncoder();
    VisionEncoder(const VisionEncoder &) = delete;
    VisionEncoder &operator=(const VisionEncoder &) = delete;

    // Load official Gemma 4 E2B mmproj GGUF via read-only mmap (touches only vision tensors).
    void init(const std::string &mmproj_path);
    void close();
    bool loaded() const { return base_ != nullptr; }
    double init_ms() const { return init_ms_; }

    // Fast header-only probe (<1 ms): inspects image dimensions & hashes raw file bytes
    // so flash KV cache can check for a cache hit BEFORE running the ViT encoder.
    VisionImageMeta probe_image(const std::string &image_path, int max_soft_tokens) const;

    // Full local image decode (JPG/PNG/BMP/PPM/TGA) -> aspect-ratio-preserving bicubic resize
    // -> 16-layer NEON ViT -> 3x3 spatial pool -> multimodal projection [n_soft_tokens, 1536].
    VisionEncodeResult encode_image(const std::string &image_path,
                                    int max_soft_tokens,
                                    ThreadPool &pool) const;

    // Deterministic negative pseudo-token ID for Session::tokens_ flash KV cache matching.
    static int32_t pseudo_token_id(uint64_t image_key_hash, int slot_idx) {
        uint64_t x = image_key_hash ^ (uint64_t(uint32_t(slot_idx)) * 0x9e3779b97f4a7c15ULL);
        x ^= x >> 33;
        x *= 0xff51afd7ed558ccdULL;
        x ^= x >> 33;
        return -1 - int32_t(x & 0x3FFFFFFFu);  // Always strictly negative (never collides with 0..262143)
    }

    int hidden_size() const { return hidden_size_; }
    int ffn_size() const { return ffn_size_; }
    int num_layers() const { return num_layers_; }
    int num_heads() const { return num_heads_; }
    int head_dim() const { return head_dim_; }
    int patch_size() const { return patch_size_; }
    int pooling_kernel() const { return pooling_kernel_; }
    int proj_dim() const { return proj_dim_; }

private:
    int fd_ = -1;
    uint8_t *base_ = nullptr;
    size_t file_size_ = 0;
    double init_ms_ = 0.0;

    int hidden_size_ = 768;
    int ffn_size_ = 3072;
    int num_layers_ = 16;
    int num_heads_ = 12;
    int head_dim_ = 64;
    int patch_size_ = 16;
    int pooling_kernel_ = 3;
    int proj_dim_ = 1536;
    int pos_emb_size_ = 10240;
    float eps_ = 1e-6f;
    float rope_theta_ = 100.0f;

    std::vector<VisionTensorView> tensors_;
    const VisionTensorView *patch_embd_ = nullptr;   // F32 [16, 16, 3, 768] -> C [768, 3, 16, 16]
    const VisionTensorView *pos_embd_ = nullptr;     // F32 [768, 10240, 2]  -> C [2, 10240, 768]
    const VisionTensorView *std_bias_ = nullptr;     // optional
    const VisionTensorView *std_scale_ = nullptr;    // optional
    const VisionTensorView *mm_proj_ = nullptr;      // BF16 [768, 1536]     -> C [1536, 768]
    std::vector<VisionLayer> layers_;

    const VisionTensorView *find_tensor(const std::string &name) const;
    ClippedLinear bind_clipped(const std::string &prefix) const;
};

}  // namespace e2b
