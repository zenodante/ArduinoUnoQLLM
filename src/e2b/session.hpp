#pragma once

#include <array>
#include <cstdint>
#include <random>
#include <vector>

#include "e2b/model_view.hpp"

namespace e2b {

enum class KvPrecision {
    Auto,  // FP16 global KV up to kv_q8_threshold, then seamlessly promotes global KV to Q8_0
    FP16,
    Q8_0,
    FP32,
};

struct SessionConfig {
    int max_context = 1024;
    int max_chunk = 32;
    KvPrecision kv_precision = KvPrecision::Auto;
    int kv_q8_threshold = 2048;  // Auto-switch threshold in tokens (global layers FP16 -> Q8_0)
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
    int kv_q8_threshold() const { return cfg_.kv_q8_threshold; }
    bool global_is_q8() const { return global_is_q8_; }
    bool promoted_to_q8() const { return promoted_to_q8_; }
    int promoted_at_pos() const { return promoted_at_pos_; }
    double promote_ms() const { return promote_ms_; }
    const char *kv_mode_str() const;

    // Under Q8_0 / promoted Auto mode, the 12 tiny local sliding-window layers (6.38 MiB constant)
    // stay FP16 for zero accuracy loss, while the 3 global layers (scaling to 32K) use Q8_0 8-bit storage.
    bool layer_is_q8(int layer) const {
        return global_is_q8_ && kv_[size_t(layer)].is_global;
    }

    // Returns true if advancing to `needed_len` tokens (exclusive end pos) will trigger FP16->Q8_0 promotion.
    bool will_promote_for(int needed_len) const {
        return cfg_.kv_precision == KvPrecision::Auto && !global_is_q8_ && needed_len > global_cap_;
    }

    // Ensure global KV storage can hold `needed_len` tokens. In Auto mode, promotes global layers
    // from FP16 to Q8_0 once `needed_len > kv_q8_threshold`, quantizing existing [0, valid_len) rows
    // in-place and freeing the temporary FP16 global buffers. Returns true if promotion occurred.
    bool ensure_kv_capacity(int needed_len, int valid_len = -1);

    // Write K and V (already normed & RoPE'd for K, normed for V) for layer 0..14 at absolute pos.
    void write_kv(int layer, int abs_pos, const float *k, const float *v);

    // Read K or V row into FP32 buffer (or direct FP32 pointer if FP32 KV).
    const float *read_k_f32(int layer, int abs_pos, float *tmp) const;
    const float *read_v_f32(int layer, int abs_pos, float *tmp) const;
    // Direct FP16 pointer access when kv_precision == FP16
    const uint16_t *k_fp16_ptr(int layer, int abs_pos) const;
    const uint16_t *v_fp16_ptr(int layer, int abs_pos) const;

    // Direct Q8_0 pointer access when kv_precision == Q8_0:
    //   data: `head_dim` signed int8 values (32B-aligned per row)
    //   scales: `head_dim / 32` FP32 block scales (8 for D=256, 16 for D=512)
    const int8_t *k_q8_ptr(int layer, int abs_pos) const;
    const float *k_q8_scales(int layer, int abs_pos) const;
    const int8_t *v_q8_ptr(int layer, int abs_pos) const;
    const float *v_q8_scales(int layer, int abs_pos) const;

    // Precomputed RoPE tables (up to 4096 positions; >4096 computed on demand in 4-slot ring cache)
    const float *rope_local_cos(int abs_pos) const;
    const float *rope_local_sin(int abs_pos) const;
    const float *rope_global_cos(int abs_pos) const;
    const float *rope_global_sin(int abs_pos) const;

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
        std::vector<int8_t> k8;
        std::vector<float> k8_s;
        std::vector<int8_t> v8;
        std::vector<float> v8_s;
        std::vector<float> k32;
        std::vector<float> v32;
    };

    SessionConfig cfg_{};
    int pos_ = 0;
    int local_ring_cap_ = 0;
    int global_cap_ = 0;
    bool global_is_q8_ = false;
    bool promoted_to_q8_ = false;
    int promoted_at_pos_ = -1;
    double promote_ms_ = 0.0;
    int rope_table_len_ = 0;
    std::array<KvLayer, 15> kv_{};
    std::vector<float> rope_local_cos_;
    std::vector<float> rope_local_sin_;
    std::vector<float> rope_global_cos_;
    std::vector<float> rope_global_sin_;
    std::array<double, 128> inv_local_{};
    std::array<double, 64> inv_global_{};
    // 4-slot on-demand RoPE cache for abs_pos >= rope_table_len_ (supports M=1..3 simultaneously, 0 RAM bloat at 32K)
    mutable std::array<int, 4> loc_cache_pos_{-1, -1, -1, -1};
    mutable std::array<std::array<float, 128>, 4> loc_cos_cache_{};
    mutable std::array<std::array<float, 128>, 4> loc_sin_cache_{};
    mutable std::array<int, 4> glo_cache_pos_{-1, -1, -1, -1};
    mutable std::array<std::array<float, 64>, 4> glo_cos_cache_{};
    mutable std::array<std::array<float, 64>, 4> glo_sin_cache_{};
    std::mt19937_64 rng_{42};

    void alloc_global_fp16(int cap);
    void fill_local_rope(int abs_pos) const;
    void fill_global_rope(int abs_pos) const;
};

}  // namespace e2b
