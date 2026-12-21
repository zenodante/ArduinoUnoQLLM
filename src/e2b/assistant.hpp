#pragma once

#include <array>
#include <cstddef>
#include <cstdint>
#include <string>
#include <vector>

#include "cpu/thread_pool.hpp"
#include "e2b/model_view.hpp"
#include "e2b/session.hpp"

namespace e2b {

// Google Gemma 4 E2B Assistant (MTP drafter) — 4 layers, hidden=256, FFN=2048,
// 4 Q heads reusing target Layer 13 (sliding) and Layer 14 (global) KV caches,
// plus 2048-cluster top-32 (4096-candidate) ordered BF16 LM head.
class AssistantModel {
public:
    AssistantModel() = default;
    ~AssistantModel();
    AssistantModel(const AssistantModel &) = delete;
    AssistantModel &operator=(const AssistantModel &) = delete;

    // Load safetensors BF16 weights and build/mmap the 2048x128 clustered output table.
    void load(const std::string &safetensors_path,
              const std::string &cluster_cache_path,
              ThreadPool &pool);
    void close();

    bool is_loaded() const { return loaded_; }
    double init_ms() const { return init_ms_; }

    // Draft `k` tokens (k = 1 or 2) starting from:
    //   - `last_tok`: the last committed token ID (to be placed at position `abs_pos`)
    //   - `target_x_norm`: target model's post-output_norm hidden state [1536] that produced `last_tok`
    //   - `sess`: target session holding KV caches for layers 13 & 14 over [0 .. kv_len-1]
    //   - `kv_len`: number of valid target KV entries (== abs_pos)
    // Writes drafted token IDs into `out_draft[0..k-1]`, returns count drafted (may stop early on stop token).
    int draft_tokens(const ModelView &target_model,
                     const Session &sess,
                     int32_t last_tok,
                     const float *target_x_norm,
                     int kv_len,
                     int k,
                     int32_t *out_draft,
                     ThreadPool &pool) const;

private:
    struct LayerBF16 {
        const uint16_t *in_norm = nullptr;        // [256]
        const uint16_t *q_proj = nullptr;         // [4*D, 256]
        const uint16_t *q_norm = nullptr;         // [D]
        const uint16_t *o_proj = nullptr;         // [256, 4*D]
        const uint16_t *post_attn_norm = nullptr; // [256]
        const uint16_t *pre_ff_norm = nullptr;    // [256]
        const uint16_t *gate_proj = nullptr;      // [2048, 256]
        const uint16_t *up_proj = nullptr;        // [2048, 256]
        const uint16_t *down_proj = nullptr;      // [256, 2048]
        const uint16_t *post_ff_norm = nullptr;   // [256]
        float layer_scalar = 1.0f;
        bool is_global = false;
        int head_dim = 256;
    };

    bool loaded_ = false;
    double init_ms_ = 0.0;

    // Safetensors mmap
    int st_fd_ = -1;
    const uint8_t *st_base_ = nullptr;
    size_t st_size_ = 0;

    // Clustered embed_tokens sidecar mmap or RAM buffer:
    //   2048 clusters * 128 rows * 256 uint16_t BF16 = 134,217,728 bytes
    //   + 262144 uint32_t canonical token IDs = 1,048,576 bytes
    int cl_fd_ = -1;
    const uint8_t *cl_mmap_base_ = nullptr;
    size_t cl_mmap_bytes_ = 0;
    std::vector<uint16_t> cl_emb_ram_;
    std::vector<uint32_t> cl_ids_ram_;
    const uint16_t *cl_emb_ptr_ = nullptr;  // [2048 * 128 * 256] BF16
    const uint32_t *cl_ids_ptr_ = nullptr;  // [2048 * 128] canonical token IDs

    // BF16 weights directly in safetensors mmap (total ~20 MiB)
    const uint16_t *pre_proj_ = nullptr;    // [256, 3072]
    const uint16_t *post_proj_ = nullptr;   // [1536, 256]
    const uint16_t *final_norm_ = nullptr;  // [256]
    const uint16_t *centroids_ = nullptr;   // [2048, 256]
    std::array<LayerBF16, 4> layers_{};

    // Pre-converted FP32 norm weights (tiny, < 10 KiB total)
    std::vector<float> final_norm_f32_;
    struct LayerNormsF32 {
        std::vector<float> in_norm, q_norm, post_attn_norm, pre_ff_norm, post_ff_norm;
    };
    std::array<LayerNormsF32, 4> layer_norms_{};

    int32_t draft_one_step(const ModelView &target_model,
                           const Session &sess,
                           int32_t tok_id,
                           const float *hidden_1536,
                           int kv_len,
                           int abs_pos,
                           float *next_hidden_1536,  // nullable if not needed
                           ThreadPool &pool) const;
};

}  // namespace e2b
