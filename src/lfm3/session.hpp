#pragma once

#include <array>
#include <cstdint>
#include <memory>
#include <random>
#include <string>
#include <vector>

#include "lfm3/model_view.hpp"

namespace lfm3 {

constexpr uint32_t kComputeMathVersion = 2;
constexpr int kKvPageSize = 256;
constexpr int kMaxVerifyM = 4;

enum class KvPrecision : uint8_t {
    Auto = 0,          // Global FP16 up to kv_q8_threshold then Q8_0; Sliding always FP16
    FP16 = 1,          // All global & sliding KV in FP16
    Q8_0 = 2,          // Global Q8_0, Sliding FP16 (or all Q8_0 if sliding_fp16=false)
    FP32 = 3,          // Strict FP32 reference KV for both global & sliding
    GlobalQ8SwaFP16 = 4,
};

enum class PagePrec : uint8_t {
    FP16 = 0,
    Q8_0 = 1,
    FP32 = 2,
};

struct SessionConfig {
    int max_context = 4096;
    KvPrecision kv_precision = KvPrecision::Auto;
    int kv_q8_threshold = 2048;  // Auto-switch global KV pages to Q8_0 above this length
    bool sliding_always_fp16 = true;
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

// One 256-token page of Global Attention KV for one layer (4 KV heads x 128 = 512 floats/pos).
struct GlobalKvPage {
    PagePrec prec = PagePrec::FP16;
    std::vector<uint16_t> k16;   // [256 * 512]
    std::vector<uint16_t> v16;   // [256 * 512]
    std::vector<int8_t> k8;      // [256 * 512]
    std::vector<float> k8_s;     // [256 * 16] (16 blocks of 32 per pos = 4 blocks/head * 4 heads)
    std::vector<int8_t> v8;      // [256 * 512]
    std::vector<float> v8_s;     // [256 * 16]
    std::vector<float> k32;      // [256 * 512]
    std::vector<float> v32;      // [256 * 512]

    void alloc(PagePrec p);
    void promote_fp16_to_q8(int valid_in_page);
    size_t mem_bytes() const;
};

// Immutable in-memory snapshot for safe arbitrary-position forking (LFM3_PLAN.md 6.3).
// Shares committed full global KV pages via shared_ptr (copy-on-write on partial tail page).
struct SessionSnapshot {
    uint64_t model_fingerprint = 0;
    uint64_t template_hash = 0;
    int pos = 0;
    std::vector<int32_t> tokens;
    int32_t last_greedy_id = -1;
    bool has_last_state = false;
    uint32_t compute_backend_id = 0;
    uint32_t compute_math_version = kComputeMathVersion;
    KvPrecision kv_precision = KvPrecision::Auto;
    int kv_q8_threshold = 2048;
    bool global_is_q8 = false;
    std::mt19937_64 rng{42};

    // Full copy of bounded ShortConv history (638 KB)
    std::array<std::vector<float>, kNumConvLayers> conv_hist;
    // Full copy of bounded Sliding Window KV (5 x 256 x 512 x 2B = 2.5 MiB in FP16)
    PagePrec swa_prec = PagePrec::FP16;
    std::array<std::vector<uint16_t>, kNumSlidingAttnLayers> swa_k16;
    std::array<std::vector<uint16_t>, kNumSlidingAttnLayers> swa_v16;
    std::array<std::vector<float>, kNumSlidingAttnLayers> swa_k32;
    std::array<std::vector<float>, kNumSlidingAttnLayers> swa_v32;
    // Shared global pages (full pages shared read-only, last partial page cloned on restore)
    std::array<std::vector<std::shared_ptr<GlobalKvPage>>, kNumFullAttnLayers> global_pages;
};

// Per-conversation mutable state for LFM3-1.7B:
// 1) 13 ShortConv layers: [6][2048] FP32 ring history + M=1..4 staging buffer
// 2)  6 Global Attention layers: paged KV (256 tokens/page) + M=1..4 staging buffer
// 3)  5 Sliding Attention layers: 256-slot ring KV + M=1..4 staging buffer
// 4) Dual RoPE tables: global (base=1e6, 32 pairs) & sliding (base=1e4, 64 pairs)
class Session {
public:
    void init(const ModelView &model, const SessionConfig &cfg);
    void reset();

    int pos() const { return pos_; }
    int max_context() const { return cfg_.max_context; }
    KvPrecision kv_precision() const { return cfg_.kv_precision; }
    int kv_q8_threshold() const { return cfg_.kv_q8_threshold; }
    bool global_is_q8() const { return global_is_q8_; }
    PagePrec swa_prec() const { return swa_prec_; }
    const char *kv_mode_str() const;

    const std::vector<int32_t> &tokens() const { return tokens_; }
    bool has_last_state() const { return has_last_state_; }
    int32_t last_greedy_id() const { return last_greedy_id_; }
    void set_last_greedy_state(int32_t next_id) {
        last_greedy_id_ = next_id;
        has_last_state_ = (next_id >= 0);
    }
    void clear_last_greedy_state() {
        last_greedy_id_ = -1;
        has_last_state_ = false;
    }

    uint32_t compute_backend_id() const { return compute_backend_id_; }
    uint32_t compute_math_version() const { return compute_math_version_; }
    void set_compute_signature(uint32_t backend_id, uint32_t math_ver) {
        compute_backend_id_ = backend_id;
        compute_math_version_ = math_ver;
    }

    // --- Staging / Commit / Reject API (LFM3_PLAN.md 4 & 6.3) ---
    // During verify(M), all new Conv/Global/Sliding states write to staging slots 0..M-1.
    // Committed ring buffers are NEVER overwritten before commit(n).
    void begin_stage(int M, const int32_t *token_ids);
    void commit_stage(int n_accept, int32_t next_greedy_id = -1);
    void discard_stage();
    int staged_m() const { return staged_m_; }

    // Direct single-token commit helpers (for prefill & M=1 decode)
    void ensure_global_capacity(int needed_len);
    void maybe_promote_global_q8(int committed_len);
    void commit_token_id(int abs_pos, int32_t token_id);

    // --- ShortConv state access (ci in 0..12) ---
    // Write committed history a[abs_pos] (2048 floats) directly
    void write_conv_committed(int ci, int abs_pos, const float *a2048);
    // Write staged history a[pos_ + m] (2048 floats)
    void write_conv_staged(int ci, int m, const float *a2048);
    // Read history pointer for abs_pos (< 0 returns nullptr meaning zeros; handles committed + staged!)
    const float *read_conv_hist(int ci, int abs_pos, bool allow_staged) const;

    // --- Global Attention KV access (fi in 0..5) ---
    void write_global_kv_committed(int fi, int abs_pos, const float *k512, const float *v512);
    void write_global_kv_staged(int fi, int m, const float *k512, const float *v512);
    const float *read_global_k_f32(int fi, int abs_pos, float *tmp512, bool allow_staged) const;
    const float *read_global_v_f32(int fi, int abs_pos, float *tmp512, bool allow_staged) const;
    PagePrec active_global_prec() const {
        if (cfg_.kv_precision == KvPrecision::FP32) return PagePrec::FP32;
        return global_is_q8_ ? PagePrec::Q8_0 : PagePrec::FP16;
    }
    PagePrec staged_global_prec() const { return staged_global_prec_; }
    const GlobalKvPage *global_page(int fi, int page_idx) const {
        return global_pages_[size_t(fi)][size_t(page_idx)].get();
    }
    const float *global_k_staged_f32_ptr(int fi, int m) const {
        return global_k_stage_f32_[size_t(fi)].data() + size_t(m) * (kNumKvHeads * kHeadDim);
    }
    const float *global_v_staged_f32_ptr(int fi, int m) const {
        return global_v_stage_f32_[size_t(fi)].data() + size_t(m) * (kNumKvHeads * kHeadDim);
    }
    const uint16_t *global_k_staged_fp16_ptr(int fi, int m) const {
        return global_k_stage_f16_[size_t(fi)].data() + size_t(m) * (kNumKvHeads * kHeadDim);
    }
    const uint16_t *global_v_staged_fp16_ptr(int fi, int m) const {
        return global_v_stage_f16_[size_t(fi)].data() + size_t(m) * (kNumKvHeads * kHeadDim);
    }
    const int8_t *global_k_staged_q8_ptr(int fi, int m) const {
        return global_k_stage_q8_[size_t(fi)].data() + size_t(m) * (kNumKvHeads * kHeadDim);
    }
    const float *global_k_staged_q8_scale_ptr(int fi, int m) const {
        return global_k_stage_q8_s_[size_t(fi)].data() + size_t(m) * 16;
    }
    const int8_t *global_v_staged_q8_ptr(int fi, int m) const {
        return global_v_stage_q8_[size_t(fi)].data() + size_t(m) * (kNumKvHeads * kHeadDim);
    }
    const float *global_v_staged_q8_scale_ptr(int fi, int m) const {
        return global_v_stage_q8_s_[size_t(fi)].data() + size_t(m) * 16;
    }

    // --- Sliding Attention KV access (si in 0..4) ---
    void write_swa_kv_committed(int si, int abs_pos, const float *k512, const float *v512);
    void write_swa_kv_staged(int si, int m, const float *k512, const float *v512);
    const float *read_swa_k_f32(int si, int abs_pos, float *tmp512, bool allow_staged) const;
    const float *read_swa_v_f32(int si, int abs_pos, float *tmp512, bool allow_staged) const;
    const uint16_t *swa_k_fp16_ptr(int si, int abs_pos, int kvh) const;
    const uint16_t *swa_v_fp16_ptr(int si, int abs_pos, int kvh) const;
    const float *swa_k_fp32_ptr(int si, int abs_pos, int kvh) const;
    const float *swa_v_fp32_ptr(int si, int abs_pos, int kvh) const;
    const float *swa_k_staged_f32_ptr(int si, int m) const {
        return swa_k_stage_f32_[size_t(si)].data() + size_t(m) * (kNumKvHeads * kHeadDim);
    }
    const float *swa_v_staged_f32_ptr(int si, int m) const {
        return swa_v_stage_f32_[size_t(si)].data() + size_t(m) * (kNumKvHeads * kHeadDim);
    }
    const uint16_t *swa_k_staged_fp16_ptr(int si, int m) const {
        return swa_k_stage_f16_[size_t(si)].data() + size_t(m) * (kNumKvHeads * kHeadDim);
    }
    const uint16_t *swa_v_staged_fp16_ptr(int si, int m) const {
        return swa_v_stage_f16_[size_t(si)].data() + size_t(m) * (kNumKvHeads * kHeadDim);
    }

    // --- Dual RoPE tables (absolute position t, supports up to 262143) ---
    const float *rope_global_cos(int abs_pos) const;
    const float *rope_global_sin(int abs_pos) const;
    const float *rope_swa_cos(int abs_pos) const;
    const float *rope_swa_sin(int abs_pos) const;

    // --- Snapshots & Disk Persistent Cache ---
    SessionSnapshot snapshot() const;
    void restore_snapshot(const SessionSnapshot &snap);

    KvCacheSaveResult save_cache(const ModelView &model,
                                 const std::string &path,
                                 int32_t override_last_greedy_id = -1,
                                 bool include_last_state = true) const;
    KvCacheLoadResult load_cache(const ModelView &model,
                                 const std::string &path,
                                 const std::vector<int32_t> *target_ids = nullptr,
                                 bool allow_exact_last_state = true);

    uint64_t model_fingerprint() const { return model_fingerprint_; }
    uint64_t template_hash() const { return template_hash_; }
    size_t state_bytes() const;
    std::mt19937_64 &rng() { return rng_; }

    // Pre-allocated single-step scratch buffers (zero hot-path allocations)
    std::vector<float> x;            // [2048]
    std::vector<float> u;            // [2048]
    std::vector<float> bcx;          // [6144]
    std::vector<float> conv_y;       // [2048]
    std::vector<float> q;            // [2048]
    std::vector<float> k;            // [512]
    std::vector<float> v;            // [512]
    std::vector<float> gate;         // [16]
    std::vector<float> attn_out;     // [2048]
    std::vector<float> op_out;       // [2048]
    std::vector<float> ffn_gate;     // [7680]
    std::vector<float> ffn_up;       // [7680]
    std::vector<float> ffn_out;      // [2048]
    std::vector<float> logits;       // [128000]

private:
    SessionConfig cfg_{};
    uint64_t model_fingerprint_ = 0;
    uint64_t template_hash_ = 0;
    int pos_ = 0;
    bool global_is_q8_ = false;
    PagePrec swa_prec_ = PagePrec::FP16;
    uint32_t compute_backend_id_ = 0;  // 0=unset, 1=ScalarFP32, 2=NeonFP32, 3=NeonA8
    uint32_t compute_math_version_ = kComputeMathVersion;

    std::vector<int32_t> tokens_;
    int32_t last_greedy_id_ = -1;
    bool has_last_state_ = false;

    // Staging state for multi-token verify
    int staged_m_ = 0;
    PagePrec staged_global_prec_ = PagePrec::FP16;
    std::array<int32_t, kMaxVerifyM> staged_tokens_{};

    // 1) ShortConv state: 13 layers x 6 slots x 2048 floats
    std::array<std::vector<float>, kNumConvLayers> conv_hist_{};
    std::array<std::vector<float>, kNumConvLayers> conv_stage_{};  // [4 * 2048]

    // 2) Global Attention KV: 6 layers x paged vector of GlobalKvPage + precision-matched staging
    std::array<std::vector<std::shared_ptr<GlobalKvPage>>, kNumFullAttnLayers> global_pages_{};
    std::array<std::vector<float>, kNumFullAttnLayers> global_k_stage_f32_{};     // [4 * 512]
    std::array<std::vector<float>, kNumFullAttnLayers> global_v_stage_f32_{};     // [4 * 512]
    std::array<std::vector<uint16_t>, kNumFullAttnLayers> global_k_stage_f16_{};  // [4 * 512]
    std::array<std::vector<uint16_t>, kNumFullAttnLayers> global_v_stage_f16_{};  // [4 * 512]
    std::array<std::vector<int8_t>, kNumFullAttnLayers> global_k_stage_q8_{};     // [4 * 512]
    std::array<std::vector<float>, kNumFullAttnLayers> global_k_stage_q8_s_{};    // [4 * 16]
    std::array<std::vector<int8_t>, kNumFullAttnLayers> global_v_stage_q8_{};     // [4 * 512]
    std::array<std::vector<float>, kNumFullAttnLayers> global_v_stage_q8_s_{};    // [4 * 16]

    // 3) Sliding Attention KV: 5 layers x 256-slot ring buffer + precision-matched staging
    std::array<std::vector<uint16_t>, kNumSlidingAttnLayers> swa_k16_{};
    std::array<std::vector<uint16_t>, kNumSlidingAttnLayers> swa_v16_{};
    std::array<std::vector<float>, kNumSlidingAttnLayers> swa_k32_{};
    std::array<std::vector<float>, kNumSlidingAttnLayers> swa_v32_{};
    std::array<std::vector<float>, kNumSlidingAttnLayers> swa_k_stage_f32_{};     // [4 * 512]
    std::array<std::vector<float>, kNumSlidingAttnLayers> swa_v_stage_f32_{};     // [4 * 512]
    std::array<std::vector<uint16_t>, kNumSlidingAttnLayers> swa_k_stage_f16_{};  // [4 * 512]
    std::array<std::vector<uint16_t>, kNumSlidingAttnLayers> swa_v_stage_f16_{};  // [4 * 512]

    // 4) Dual RoPE tables
    int rope_table_len_ = 0;
    std::array<double, 32> inv_freq_global_{};
    std::array<double, 64> inv_freq_swa_{};
    std::vector<float> rope_g_cos_;   // [rope_table_len_ * 32]
    std::vector<float> rope_g_sin_;   // [rope_table_len_ * 32]
    std::vector<float> rope_s_cos_;   // [rope_table_len_ * 64]
    std::vector<float> rope_s_sin_;   // [rope_table_len_ * 64]

    // On-demand ring cache for positions >= rope_table_len_ (up to 262143)
    mutable std::array<int, 32> rope_g_cache_pos_{};
    mutable std::array<std::array<float, 32>, 32> rope_g_cos_cache_{};
    mutable std::array<std::array<float, 32>, 32> rope_g_sin_cache_{};
    mutable std::array<int, 32> rope_s_cache_pos_{};
    mutable std::array<std::array<float, 64>, 32> rope_s_cos_cache_{};
    mutable std::array<std::array<float, 64>, 32> rope_s_sin_cache_{};

    std::mt19937_64 rng_{42};

    void fill_rope_global(int abs_pos) const;
    void fill_rope_swa(int abs_pos) const;
    void ensure_page_writable(int fi, int page_idx);
};

// P5: Bounded-memory multi-boundary in-memory prefix snapshot cache (LRU eviction).
// Stores multiple committed SessionSnapshot boundaries (e.g., system prompt end + turn forks),
// shares read-only global KV pages across entries (counted once in memory accounting),
// and matches only exact complete tokenized prefixes (never truncating Conv/SWA state).
struct PrefixCacheStats {
    size_t entry_count = 0;
    size_t max_bytes = 0;
    size_t total_bytes = 0;         // conv_swa_bytes + shared_global_bytes
    size_t conv_swa_bytes = 0;      // copied ShortConv + SWA + token metadata bytes
    size_t shared_global_bytes = 0; // unique GlobalKvPage bytes counted ONCE across entries
    size_t unique_global_pages = 0;
    uint64_t puts = 0;
    uint64_t lookups = 0;
    uint64_t hits = 0;
    uint64_t exact_hits = 0;
    uint64_t evictions = 0;
    double last_put_ms = 0.0;
    double last_lookup_ms = 0.0;
    double last_restore_ms = 0.0;
    double last_evict_ms = 0.0;
};

struct PrefixRestoreResult {
    bool hit = false;
    bool exact_hit = false;
    bool usable_exact_last_state = false;
    int restored_tokens = 0;
    int32_t last_greedy_id = -1;
    double lookup_ms = 0.0;
    double restore_ms = 0.0;
    std::string label;
};

class PrefixSnapshotCache {
public:
    explicit PrefixSnapshotCache(size_t max_bytes = 64ULL * 1024ULL * 1024ULL)
        : max_bytes_(max_bytes) {}

    void set_max_bytes(size_t max_bytes);
    size_t max_bytes() const { return max_bytes_; }
    void clear();

    // Save a committed Session boundary (rejects pos == 0 or max_bytes == 0).
    // Returns true if stored (or refreshed), false if disabled or single entry exceeds budget.
    bool put(const Session &sess, const std::string &label = "", bool pin = false);

    // Find the longest compatible committed prefix matching target_ids[0..pos-1] verbatim,
    // and restore it into `sess`. Never truncates a longer snapshot.
    // If an exact match exists without a usable greedy last state (e.g. non-greedy sampling),
    // prefers the longest strictly shorter prefix if available; otherwise leaves `sess` untouched
    // and reports hit=false (caller safely falls back to cold recompute).
    PrefixRestoreResult restore_longest_prefix(Session &sess,
                                               const std::vector<int32_t> &target_ids,
                                               bool allow_exact_last_state = true);

    PrefixCacheStats stats() const;
    size_t size() const { return entries_.size(); }

private:
    struct Entry {
        std::string label;
        bool pinned = false;
        uint64_t last_used_seq = 0;
        size_t conv_swa_bytes = 0;
        SessionSnapshot snap;
    };

    static size_t measure_conv_swa_bytes(const SessionSnapshot &snap);
    void recompute_memory_locked() const;
    void evict_to_budget(size_t keep_idx);

    size_t max_bytes_ = 64ULL * 1024ULL * 1024ULL;
    uint64_t use_clock_ = 0;
    std::vector<Entry> entries_;
    mutable PrefixCacheStats stats_{};
};

}  // namespace lfm3
