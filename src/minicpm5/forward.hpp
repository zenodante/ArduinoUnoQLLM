#pragma once

#include <array>
#include <cstdint>
#include <functional>
#include <string>
#include <vector>

#include "cpu/thread_pool.hpp"
#include "kernels/neon/minicpm5_kernels.hpp"
#include "minicpm5/model_view.hpp"
#include "minicpm5/session.hpp"
#include "minicpm5/text.hpp"

namespace minicpm5 {

enum class Backend {
    ScalarFP32,
    NeonFP32,
    NeonA8,
};

struct SamplingParams {
    bool greedy = true;
    float temperature = 1.0f;
    int top_k = 64;
    float top_p = 0.95f;
};

struct StepTiming {
    double embed_ms = 0.0;
    double qkv_ms = 0.0;
    double o_proj_ms = 0.0;
    double attn_proj_ms = 0.0;  // qkv_ms + o_proj_ms
    double attn_core_ms = 0.0;
    double ffn_gu_ms = 0.0;
    double ffn_down_q4k_ms = 0.0;
    double ffn_down_q6k_ms = 0.0;
    double lm_head_ms = 0.0;
    double total_ms = 0.0;
};

struct CheckpointDumper {
    std::string dir;
    bool enabled = false;
    void save_f32(const std::string &name, const float *data, size_t n) const;
};

struct EngineOptions {
    Backend backend = Backend::NeonA8;
    int threads = 4;
    int chunk_size = 16;  // Tunable layer-major prefill batch size (even 2..16; 1 disables batching)
    bool pack_q4k_panels = true;
    bool pack_q6k_panels = true;
    bool unpack_head_8bit = true;
    bool compact_q6_down = false;  // Experimental 848 B PackedQ6K6 for V & Down (-23% DRAM bytes)
    bool compact_q6_head = false;  // Experimental 848 B PackedQ6K6 for LM head (-23% DRAM bytes)
    bool pin_threads = false;
    bool keep_full_logits = false;
    std::string q4k_cache_path;   // optional mmap sidecar for PackedQ4K4 (~941 MiB)
    std::string q6k_cache_path;   // optional mmap sidecar for PackedQ6K8 V+Down (~283 MiB)
    std::string head_cache_path;  // optional mmap sidecar for PackedQ6K8 LM head (~275 MiB)
};

// Prompt-lookup speculative draft proposer (zero extra weights, exact greedy verification, up to 3 draft tokens -> M=4).
struct LookupDraft {
    int max_draft = 0;  // 0..3
    int min_ngram = 3;
    int max_ngram = 8;

    int propose(const std::vector<int32_t> &history, int32_t last_tok, int32_t out_draft[3]) const;
};

class Engine {
public:
    Engine() = default;
    ~Engine();
    Engine(const Engine &) = delete;
    Engine &operator=(const Engine &) = delete;

    void init(const ModelView &model, const EngineOptions &opts);

    int32_t prefill(Session &sess,
                    const std::vector<int32_t> &ids,
                    const SamplingParams &samp,
                    bool compute_logits = true,
                    StepTiming *timing = nullptr,
                    const CheckpointDumper *dumper = nullptr);

    int32_t decode_step(Session &sess,
                        int32_t token_id,
                        const SamplingParams &samp,
                        StepTiming *timing = nullptr);

    // Multi-position batch verification (M = 1..4) sharing one weight scan.
    // Input tokens[0..M-1] are processed at positions sess.pos() .. sess.pos()+M-1.
    // Writes target greedy/sampled next tokens into next_out[0..M-1].
    void verify_step(Session &sess,
                     const int32_t *tokens,
                     int M,
                     const SamplingParams &samp,
                     int32_t *next_out,
                     StepTiming *timing = nullptr);

    struct GenerateResult {
        int restored_tokens = 0;
        bool exact_prefix_hit = false;
        int generated_tokens = 0;
        int spec_proposed = 0;
        int spec_accepted = 0;
        int spec_rounds = 0;
        double prefill_ms = 0.0;
        double decode_ms = 0.0;
        int32_t first_next_id = -1;
        std::string text;
        std::vector<int32_t> generated_ids;
    };

    // Unified generation loop shared by CLI and C API:
    // - Reuses matching KV prefix already resident in `sess` (e.g. from Flash KV load or multi-turn)
    // - Respects `spec_lookup` (0..3) with Auto FP16->Q8_0 boundary guarding and exact rollback state
    // - Optional `on_prefill_done(first_next_id, exact_hit)` hook (e.g. for saving prompt KV cache)
    // - Optional `on_piece(piece, token_id)` streaming callback (return false to stop early)
    GenerateResult generate_from_prompt(
        Session &sess,
        const Tokenizer &tok,
        const std::vector<int32_t> &prompt_ids,
        int max_tokens,
        const SamplingParams &samp,
        int spec_lookup,
        const std::function<bool(const std::string &, int32_t)> &on_piece = nullptr,
        const std::function<void(int32_t, bool)> &on_prefill_done = nullptr,
        StepTiming *prefill_timing = nullptr,
        StepTiming *decode_timing = nullptr,
        const CheckpointDumper *dumper = nullptr);

    static int32_t sample_from_logits(const float *logits, size_t vocab,
                                      const SamplingParams &samp, std::mt19937_64 &rng);
    static int32_t sample_from_topk(const std::vector<neon::TopCandidate> &top,
                                    const SamplingParams &samp, std::mt19937_64 &rng);

    const ModelView &model() const { return *model_; }
    const EngineOptions &options() const { return opts_; }
    double init_pack_ms() const { return init_pack_ms_; }
    uint64_t warm_weights() const;
    int pinned_ok_count() const { return pool_ ? pool_->pinned_ok_count() : 0; }

private:
    struct PackedLayer {
        const neon::PackedQ4K4 *q = nullptr;
        const neon::PackedQ4K4 *k = nullptr;
        const neon::PackedQ4K4 *v_q4 = nullptr;
        const neon::PackedQ6K8 *v_q6 = nullptr;
        const neon::PackedQ6K6 *v_q6c = nullptr;
        const neon::PackedQ4K4 *o = nullptr;
        const neon::PackedQ4K4 *gate_up = nullptr;
        const neon::PackedQ4K4 *down_q4 = nullptr;
        const neon::PackedQ6K8 *down_q6 = nullptr;
        const neon::PackedQ6K6 *down_q6c = nullptr;
    };

    const ModelView *model_ = nullptr;
    EngineOptions opts_{};
    ThreadPool *pool_ = nullptr;
    double init_pack_ms_ = 0.0;

    // PackedQ4K4 arena (RAM or mmap sidecar)
    std::vector<neon::PackedQ4K4> q4k_ram_;
    int q4k_fd_ = -1;
    const neon::PackedQ4K4 *q4k_ptr_ = nullptr;
    size_t q4k_mmap_bytes_ = 0;

    // PackedQ6K8 or compact PackedQ6K6 V+Down arena (RAM or mmap sidecar)
    std::vector<neon::PackedQ6K8> q6k_ram_;
    std::vector<neon::PackedQ6K6> q6kc_ram_;
    int q6k_fd_ = -1;
    const neon::PackedQ6K8 *q6k_ptr_ = nullptr;
    const neon::PackedQ6K6 *q6kc_ptr_ = nullptr;
    size_t q6k_mmap_bytes_ = 0;

    // PackedQ6K8 or compact PackedQ6K6 LM head (RAM or mmap sidecar)
    std::vector<neon::PackedQ6K8> head_ram_;
    std::vector<neon::PackedQ6K6> headc_ram_;
    int head_fd_ = -1;
    const neon::PackedQ6K8 *head_ptr_ = nullptr;
    const neon::PackedQ6K6 *headc_ptr_ = nullptr;
    size_t head_mmap_bytes_ = 0;

    std::array<PackedLayer, 42> packed_{};

    // Reusable M=1..16 scratch buffers (zero hot-path heap allocs; B=16 layer-major prefill)
    static constexpr int kMaxPrefillBatch = 16;
    std::vector<neon::BlockA8K> a8_h_[kMaxPrefillBatch];       // [64] (2048/32, for Q6_K)
    std::vector<neon::BlockA8K> a8_attn_[kMaxPrefillBatch];    // [64] (2048/32, fallback)
    std::vector<neon::BlockA8K> a8_ffn_[kMaxPrefillBatch];     // [192] (6144/32, for Q6_K Down)
    std::vector<neon::BlockA8K2> a82_h_[kMaxPrefillBatch];     // [32] (2048/64, for Q4_K)
    std::vector<neon::BlockA8K2> a82_attn_[kMaxPrefillBatch];  // [32] (2048/64, for Q4_K O-proj)
    std::vector<neon::BlockA8K2> a82_ffn_[kMaxPrefillBatch];   // [96] (6144/64, for Q4_K Down)

    std::vector<float> bx_[kMaxPrefillBatch];     // [2048]
    std::vector<float> bh_[kMaxPrefillBatch];     // [2048]
    std::vector<float> bq_[kMaxPrefillBatch];     // [2048]
    std::vector<float> bk_[kMaxPrefillBatch];     // [256]
    std::vector<float> bv_[kMaxPrefillBatch];     // [256]
    std::vector<float> battn_[kMaxPrefillBatch];  // [2048]
    std::vector<float> bo_[kMaxPrefillBatch];     // [2048]
    std::vector<float> bffn_[kMaxPrefillBatch];   // [2048]

    void release_mmaps();
    void prepare_packed_weights();
    void advise_dontneed_tensor(const TensorView *t) const;

    void lookup_embed(int32_t token_id, float *x_out) const;
    void apply_rope_inplace(float *vec, int n_heads, const float *cos_t, const float *sin_t) const;

    void run_layer_single(Session &sess, int layer_idx, int abs_pos,
                          float *x, StepTiming *timing,
                          const CheckpointDumper *dumper, int dump_seq_idx, int dump_seq_len);

    void run_layer_batch(Session &sess, int layer_idx, int abs_pos0, int M,
                         float *const xs[4], StepTiming *timing);

    void run_layer_prefill_batch(Session &sess, int layer_idx, int abs_pos0, int B,
                                 float *const *xs, StepTiming *timing);

    int32_t run_lm_head_single(Session &sess, const float *x, const SamplingParams &samp,
                               StepTiming *timing, const CheckpointDumper *dumper);

    void run_lm_head_batch(Session &sess, int M, const float *const xs[4],
                           const SamplingParams &samp, int32_t *next_out, StepTiming *timing);

    void matvec_weight_single(const TensorView &W,
                              const neon::PackedQ4K4 *pq4, const neon::PackedQ6K8 *pq6, const neon::PackedQ6K6 *pq6c,
                              const float *x_f32, const neon::BlockA8K *x_a8, const neon::BlockA8K2 *x_a82,
                              float *y, bool is_down);
    void matvec_weight_batch(const TensorView &W,
                             const neon::PackedQ4K4 *pq4, const neon::PackedQ6K8 *pq6, const neon::PackedQ6K6 *pq6c,
                             int M, const neon::BlockA8K *const xs_a8[4], const neon::BlockA8K2 *const xs_a82[4],
                             float *const ys[4], bool is_down);
};

}  // namespace minicpm5
