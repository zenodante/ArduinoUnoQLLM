#pragma once

#include <array>
#include <cstdint>
#include <random>
#include <vector>

#include "e2b/model_view.hpp"

namespace e2b {

enum class KvPrecision {
    FP16,
    FP32,
};

struct SessionConfig {
    int max_context = 1024;
    int max_chunk = 32;
    KvPrecision kv_precision = KvPrecision::FP16;
    uint64_t seed = 42;
};

// Holds all per-conversation mutable state:
// - 15 physical KV caches (12 local sliding-window ring buffers, 3 global linear buffers)
// - Precomputed RoPE sin/cos tables for local (D=256) and global (D=512, 64 rot pairs)
// - Pre-allocated scratch buffers for prefill/decode
class Session {
public:
    void init(const ModelView &model, const SessionConfig &cfg);
    void reset();

    int pos() const { return pos_; }
    void set_pos(int p) { pos_ = p; }
    int max_context() const { return cfg_.max_context; }
    int max_chunk() const { return cfg_.max_chunk; }
    int local_ring_cap() const { return local_ring_cap_; }
    KvPrecision kv_precision() const { return cfg_.kv_precision; }

    // Write K and V (already normed & RoPE'd for K, normed for V) for layer 0..14 at absolute pos.
    void write_kv(int layer, int abs_pos, const float *k, const float *v);

    // Read K or V row into FP32 buffer (or direct FP32 pointer if FP32 KV).
    const float *read_k_f32(int layer, int abs_pos, float *tmp) const;
    const float *read_v_f32(int layer, int abs_pos, float *tmp) const;
    // Direct FP16 pointer access when kv_precision == FP16
    const uint16_t *k_fp16_ptr(int layer, int abs_pos) const;
    const uint16_t *v_fp16_ptr(int layer, int abs_pos) const;

    // Precomputed RoPE tables:
    // Local: 128 pairs per position -> offset = pos * 128
    const float *rope_local_cos(int abs_pos) const { return &rope_local_cos_[size_t(abs_pos) * 128]; }
    const float *rope_local_sin(int abs_pos) const { return &rope_local_sin_[size_t(abs_pos) * 128]; }
    // Global: 64 active rotated pairs per position -> offset = pos * 64
    const float *rope_global_cos(int abs_pos) const { return &rope_global_cos_[size_t(abs_pos) * 64]; }
    const float *rope_global_sin(int abs_pos) const { return &rope_global_sin_[size_t(abs_pos) * 64]; }

    size_t kv_bytes() const;

    std::mt19937_64 &rng() { return rng_; }

    // Reusable single-token decode scratch buffers (avoid allocations in hot path)
    std::vector<float> x;            // [1536]
    std::vector<float> h;            // [1536]
    std::vector<float> ple;          // [35 * 256]
    std::vector<float> q;            // [8 * 512]
    std::vector<float> k;            // [512]
    std::vector<float> v;            // [512]
    std::vector<float> attn_out;     // [8 * 512]
    std::vector<float> attn_scores;  // [max_context]
    std::vector<float> ffn_gate;     // [12288]
    std::vector<float> ffn_up;       // [12288]
    std::vector<float> ffn_out;      // [1536]
    std::vector<float> ple_gate;     // [256]
    std::vector<float> ple_proj;     // [1536]
    std::vector<float> logits;       // [262144]
    std::array<std::vector<float>, 3> last_x_norm;  // post-output_norm [1536] for MTP assistant

private:
    struct KvLayer {
        bool is_global = false;
        int head_dim = 256;
        int capacity = 0;  // local_ring_cap_ for local, max_context for global
        std::vector<uint16_t> k16;
        std::vector<uint16_t> v16;
        std::vector<float> k32;
        std::vector<float> v32;
    };

    SessionConfig cfg_{};
    int pos_ = 0;
    int local_ring_cap_ = 0;
    std::array<KvLayer, 15> kv_{};
    std::vector<float> rope_local_cos_;
    std::vector<float> rope_local_sin_;
    std::vector<float> rope_global_cos_;
    std::vector<float> rope_global_sin_;
    std::mt19937_64 rng_{42};
};

}  // namespace e2b
