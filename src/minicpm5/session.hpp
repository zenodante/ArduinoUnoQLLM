#pragma once

#include <array>
#include <cstdint>
#include <random>
#include <string>
#include <vector>

#include "minicpm5/model_view.hpp"

namespace minicpm5 {

// Compute/math compatibility version for serialized KV caches (independent of packed weight layout magics).
// Bump whenever attention exp, activation quant, or reduction semantics change in a way that can alter KV/logits.
constexpr uint32_t kComputeMathVersion = 2;  // v5/v6: NEON-A8 bias-cancelled sum_x + 4-wide neon_exp_f32

enum class KvPrecision {
    Auto,  // FP16 up to kv_q8_threshold, then seamlessly promotes all 42 layers to Q8_0
    FP16,
    Q8_0,
    FP32,
};

struct SessionConfig {
    int max_context = 2048;
    int max_chunk = 32;
    KvPrecision kv_precision = KvPrecision::Auto;
    int kv_q8_threshold = 2048;  // Auto-switch threshold in tokens
    uint64_t seed = 42;
};

struct KvCacheSaveResult {
    bool ok = false;
    int saved_tokens = 0;
    size_t bytes_written = 0;
    double save_ms = 0.0;
    std::string mode;
    std::string error;
};

struct KvCacheLoadResult {
    bool hit = false;
    bool exact_hit = false;
    int restored_tokens = 0;
    int cached_tokens = 0;
    int32_t last_greedy_id = -1;
    size_t bytes_read = 0;
    double load_ms = 0.0;
    std::string mode;
    std::string reason;
};

// Holds all per-conversation mutable state for MiniCPM5-2B:
// - 42 physical KV caches (each: 2 KV heads x 128 head_dim = 256 elems/pos)
// - Compact RoPE sin/cos table (precomputed up to 4096; 4-slot ring above 4096)
// - Pre-allocated decode scratch buffers (zero hot-path heap allocs)
class Session {
public:
    void init(const ModelView &model, const SessionConfig &cfg);
    void reset();

    int pos() const { return pos_; }
    void set_pos(int p) {
        if (p < 0) p = 0;
        const bool rollback = (p < pos_);
        pos_ = p;
        if (rollback) {
            if (int(tokens_.size()) > pos_) tokens_.resize(size_t(pos_));
            // Never keep stale last_greedy_id from rolled-back speculative positions.
            has_last_state_ = false;
            last_greedy_id_ = -1;
        }
        if (pos_ == 0) {
            tokens_.clear();
            has_last_state_ = false;
            last_greedy_id_ = -1;
        }
    }
    void record_token(int abs_pos, int32_t token_id) {
        if (abs_pos < 0) return;
        if (abs_pos >= int(tokens_.size())) tokens_.resize(size_t(abs_pos + 1), -1);
        tokens_[size_t(abs_pos)] = token_id;
    }
    const std::vector<int32_t> &tokens() const { return tokens_; }
    void set_last_greedy_state(int32_t next_id) {
        last_greedy_id_ = next_id;
        has_last_state_ = (next_id >= 0);
    }
    void clear_last_greedy_state() {
        last_greedy_id_ = -1;
        has_last_state_ = false;
    }
    bool has_last_state() const { return has_last_state_; }
    int32_t last_greedy_id() const { return last_greedy_id_; }

    int max_context() const { return cfg_.max_context; }
    int max_chunk() const { return cfg_.max_chunk; }
    KvPrecision kv_precision() const { return cfg_.kv_precision; }
    int kv_q8_threshold() const { return cfg_.kv_q8_threshold; }
    bool is_q8() const { return is_q8_; }
    bool promoted_to_q8() const { return promoted_to_q8_; }
    int promoted_at_pos() const { return promoted_at_pos_; }
    double promote_ms() const { return promote_ms_; }
    const char *kv_mode_str() const;
    uint32_t compute_backend_id() const { return compute_backend_id_; }
    uint32_t compute_math_version() const { return compute_math_version_; }
    void set_compute_signature(uint32_t backend_id, uint32_t math_ver) {
        compute_backend_id_ = backend_id;
        compute_math_version_ = math_ver;
    }

    bool will_promote_for(int needed_len) const {
        return cfg_.kv_precision == KvPrecision::Auto && !is_q8_ && needed_len > kv_cap_;
    }
    // Maximum speculative batch width M >= 1 that will NOT prematurely trigger Auto FP16->Q8_0 promotion.
    // Returns 1 right before/at the threshold so promotion happens only when a committed M=1 step requires it.
    int safe_spec_max_m(int requested_m) const {
        if (requested_m <= 1) return 1;
        if (cfg_.kv_precision == KvPrecision::Auto && !is_q8_) {
            const int rem = kv_cap_ - pos_;
            if (rem <= 1) return 1;
            return std::min(requested_m, rem);
        }
        return requested_m;
    }
    bool ensure_kv_capacity(int needed_len, int valid_len = -1);

    // Write K and V (2 KV heads x 128 = 256 floats each) at layer 0..41, abs_pos.
    void write_kv(int layer, int abs_pos, const float *k_in, const float *v_in);

    // Read K or V row (256 floats) into FP32 buffer (or direct FP32 pointer if FP32 KV).
    const float *read_k_f32(int layer, int abs_pos, float *tmp) const;
    const float *read_v_f32(int layer, int abs_pos, float *tmp) const;

    // Direct pointers for NEON attention (kvh = 0 or 1, 128 elems per head)
    const uint16_t *k_fp16_ptr(int layer, int abs_pos, int kvh) const;
    const uint16_t *v_fp16_ptr(int layer, int abs_pos, int kvh) const;
    const int8_t *k_q8_ptr(int layer, int abs_pos, int kvh) const;
    const float *k_q8_scales(int layer, int abs_pos, int kvh) const;
    const int8_t *v_q8_ptr(int layer, int abs_pos, int kvh) const;
    const float *v_q8_scales(int layer, int abs_pos, int kvh) const;

    // Precomputed RoPE tables (64 pairs for head_dim=128)
    const float *rope_cos(int abs_pos) const;
    const float *rope_sin(int abs_pos) const;

    size_t kv_bytes() const;

    // Flash KV cache / swap (atomic checksummed CPM5KV01 format, separate from Gemma E2B)
    KvCacheSaveResult save_kv_cache(const ModelView &model,
                                    const std::string &path,
                                    int32_t override_last_greedy_id = -1,
                                    bool include_last_state = true) const;
    KvCacheLoadResult load_kv_cache(const ModelView &model,
                                    const std::string &path,
                                    const std::vector<int32_t> *target_ids = nullptr,
                                    bool allow_exact_last_state = true);

    std::mt19937_64 &rng() { return rng_; }

    // Reusable single-token decode scratch buffers
    std::vector<float> x;            // [2048]
    std::vector<float> h;            // [2048]
    std::vector<float> q;            // [16 * 128 = 2048]
    std::vector<float> k;            // [2 * 128 = 256]
    std::vector<float> v;            // [2 * 128 = 256]
    std::vector<float> attn_out;     // [2048]
    std::vector<float> attn_scores;  // [max_context]
    std::vector<float> ffn_gate;     // [6144]
    std::vector<float> ffn_up;       // [6144]
    std::vector<float> ffn_out;      // [2048]
    std::vector<float> logits;       // [130560]
    // Reusable long-context attention tile workspace (avoids 42x 1.03 MiB per-layer allocs at 32K)
    mutable std::vector<uint8_t> attn_tile_scratch;

private:
    struct KvLayer {
        // Layout per abs_pos: [kvh0 (128 elems), kvh1 (128 elems)] = 256 elems, 8 x 32-elem blocks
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
    int kv_cap_ = 0;
    bool is_q8_ = false;
    bool promoted_to_q8_ = false;
    int promoted_at_pos_ = -1;
    double promote_ms_ = 0.0;
    uint32_t compute_backend_id_ = 0;  // 0=unset, 1=ScalarFP32, 2=NeonFP32, 3=NeonA8
    uint32_t compute_math_version_ = kComputeMathVersion;
    int rope_table_len_ = 0;
    std::vector<int32_t> tokens_;
    int32_t last_greedy_id_ = -1;
    bool has_last_state_ = false;
    std::array<KvLayer, 42> kv_{};
    std::vector<float> rope_cos_;
    std::vector<float> rope_sin_;
    std::array<double, 64> inv_freq_{};
    mutable std::array<int, 32> rope_cache_pos_{};
    mutable std::array<std::array<float, 64>, 32> rope_cos_cache_{};
    mutable std::array<std::array<float, 64>, 32> rope_sin_cache_{};
    std::mt19937_64 rng_{42};

    void alloc_fp16(int cap);
    void alloc_q8(int cap);
    void fill_rope(int abs_pos) const;
};

}  // namespace minicpm5
