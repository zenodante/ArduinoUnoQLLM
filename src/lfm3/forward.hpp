#pragma once

#include <array>
#include <cstdint>
#include <functional>
#include <string>
#include <vector>

#include "cpu/thread_pool.hpp"
#include "kernels/neon/lfm3_kernels.hpp"
#include "lfm3/model_view.hpp"
#include "lfm3/session.hpp"
#include "lfm3/text.hpp"

namespace lfm3 {

enum class Backend : uint8_t {
    ScalarFP32 = 1,
    NeonFP32 = 2,
    NeonA8 = 3,
};

enum class HeadLayout : uint8_t {
    Auto = 0,       // PackedQ6_8 for Q4_0 models, PackedQ6K8 for Q4_K_M models
    PackedQ6_8 = 1, // 1096 B/panel (Gemma 4 layout, consumes BlockA8)
    PackedQ6K8 = 2, // 1104 B/panel (MiniCPM5 layout, consumes BlockA8K)
    PackedQ6K6 = 3, //  848 B/panel (MiniCPM5 compact lossless, consumes BlockA8K)
    RawDirect = 4,  //    0 extra RAM direct GGUF Q6_K scan
};

struct SamplingParams {
    bool greedy = true;
    float temperature = 0.1f;
    int top_k = 50;
    float repetition_penalty = 1.1f;
};

struct StepTiming {
    double ffn_ms = 0.0;        // Gate/Up + Down
    double ffn_gu_ms = 0.0;     // Gate/Up + SiLU + A8 quant (fused)
    double ffn_down_ms = 0.0;   // FFN Down projection
    double conv_proj_ms = 0.0;  // ShortConv in_proj + out_proj (or fused)
    double attn_proj_ms = 0.0;  // Q/K/V/Gate + O_proj
    double gqa_ms = 0.0;        // Attention core (GQA-4 global/sliding)
    double lm_head_ms = 0.0;    // Tied Q6_K LM head
    double other_ms = 0.0;      // Embed, norms, conv core, RoPE/KV write, sampling, misc
    double total_ms = 0.0;
};

struct CheckpointDumper {
    std::string dir;
    bool enabled = false;
    void save_f32(const std::string &name, const float *data, size_t n) const;
};

struct EngineOptions {
    Backend backend = Backend::NeonA8;
    HeadLayout head_layout = HeadLayout::Auto;
    int threads = 4;
    int chunk_size = 16;              // Layer-major prefill chunk width (1..16; default 16 w/ K_sub=768)
    bool prune_tail_layers = true;    // Tail two-layer prefill pruning (LFM3_PLAN 6.1)
    bool fuse_shortconv = true;       // Fused B/C/X + 7-tap conv for M=1 Q4_0
    bool ktiled_down = true;          // K-tiled Q4Super8 Down projection
    int down_row_strip = 64;          // 2048 / 64 = 32 strips
    int down_k_tile = 1536;           // 7680 / 1536 = 5 tiles (or 512 -> 15 tiles)
    int prefill_down_sub_ktile = 768; // P3.2: logical sub-tile inside down_k_tile (0=off, 512, 768)
    int prefill_tile = 8;             // P1/P2: Q4_0 prefill shared-unpack tile width M (2=baseline, 4, 8)
    bool prefill_ffn_gu_shared = true;   // Apply prefill_tile to FFN Gate/Up (when prefill_tile > 2)
    bool prefill_ffn_down_shared = true; // Apply prefill_tile to FFN Down (when prefill_tile > 2)
    bool prefill_asm = true;             // P2: hand-scheduled A53 NEON assembly micro-kernel
    bool prefill_a8x4 = true;            // P3.1: 4-row interleaved 160B BlockA8x4 activations
    bool prefill_conv_shared = true;     // P3.4: promote prefill_tile/asm/a8x4 to ShortConv projections
    bool prefill_attn_shared = true;     // P3.4: promote prefill_tile/asm/a8x4 to Attention projections
    bool prefill_adaptive_tail = false;  // P3.3: adaptive tail chunking (default off: +1.0% slower on N=33)
    bool prefill_gqa_dual = true;        // P4: dual-query global GQA sharing K/V loads & decode
    bool pin_threads = false;
    bool keep_full_logits = false;
    std::string pack_cache_path;      // optional mmap sidecar for packed weights
};

// Prompt-lookup speculative draft proposer (zero extra weights, exact greedy match).
struct LookupDraft {
    int max_draft = 0;  // 0..3 (default 0 for normal chat)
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

    // Prefill input token IDs; optionally compute final logits/next token.
    int32_t prefill(Session &sess,
                    const std::vector<int32_t> &ids,
                    const SamplingParams &samp,
                    bool compute_logits = true,
                    StepTiming *timing = nullptr,
                    const CheckpointDumper *dumper = nullptr);

    // Consume one known token_id at sess.pos(), commit its state, and predict next token.
    int32_t decode_step(Session &sess,
                        int32_t token_id,
                        const SamplingParams &samp,
                        StepTiming *timing = nullptr);

    // Multi-position staged verification (M = 1..4) sharing one weight scan.
    // Evaluates tokens[0..M-1] at sess.pos()..sess.pos()+M-1 in staging buffers WITHOUT
    // mutating committed state! Caller must follow with sess.commit_stage(n) or sess.discard_stage().
    void verify_staged(Session &sess,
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
        double first_token_ms = 0.0;
        double first_visible_ms = 0.0;
        double decode_ms = 0.0;
        double total_ms = 0.0;
        int32_t first_next_id = -1;
        std::string text;
        std::string visible_text;
        std::vector<int32_t> generated_ids;
    };

    GenerateResult generate_from_prompt(
        Session &sess,
        const Tokenizer &tok,
        const std::vector<int32_t> &prompt_ids,
        int max_tokens,
        const SamplingParams &samp,
        int spec_lookup = 0,
        bool prompt_starts_in_thinking = false,
        const std::function<bool(const std::string &, int32_t)> &on_piece = nullptr,
        const std::function<void(int32_t, bool)> &on_prefill_done = nullptr,
        StepTiming *prefill_timing = nullptr,
        StepTiming *decode_timing = nullptr,
        const CheckpointDumper *dumper = nullptr,
        PrefixSnapshotCache *prefix_cache = nullptr);

    static int32_t sample_from_logits(const float *logits, size_t vocab,
                                      const SamplingParams &samp,
                                      const uint8_t *seen_bitset,
                                      std::mt19937_64 &rng);
    static int32_t sample_from_topk(const std::vector<neon::TopCandidate> &top,
                                    const SamplingParams &samp,
                                    std::mt19937_64 &rng);

    const ModelView &model() const { return *model_; }
    const EngineOptions &options() const { return opts_; }
    // Update runtime-only prefill dispatch flags (chunk_size, prune_tail_layers, prefill_tile, etc.)
    // without re-packing weights; used for zero-overhead in-process ABBA comparisons.
    void set_prefill_runtime_options(const EngineOptions &opts) {
        opts_.chunk_size = opts.chunk_size;
        opts_.prune_tail_layers = opts.prune_tail_layers;
        opts_.prefill_down_sub_ktile = opts.prefill_down_sub_ktile;
        opts_.prefill_tile = opts.prefill_tile;
        opts_.prefill_ffn_gu_shared = opts.prefill_ffn_gu_shared;
        opts_.prefill_ffn_down_shared = opts.prefill_ffn_down_shared;
        opts_.prefill_asm = opts.prefill_asm;
        opts_.prefill_a8x4 = opts.prefill_a8x4;
        opts_.prefill_conv_shared = opts.prefill_conv_shared;
        opts_.prefill_attn_shared = opts.prefill_attn_shared;
        opts_.prefill_adaptive_tail = opts.prefill_adaptive_tail;
        opts_.prefill_gqa_dual = opts.prefill_gqa_dual;
        opts_.keep_full_logits = opts.keep_full_logits;
    }
    HeadLayout active_head_layout() const { return active_head_layout_; }
    double init_pack_ms() const { return init_pack_ms_; }
    int pinned_ok_count() const { return pool_ ? pool_->pinned_ok_count() : 0; }
    size_t packed_bytes() const { return packed_bytes_; }
    uint64_t warm_weights() const;

    // Public embedding lookup (uses packed tied LM head if available, else raw GGUF)
    void lookup_embed(int32_t token_id, float *x_out) const;

private:
    struct PackedLayer {
        // Q4_0 packed panels (Gemma 4 Super8 layout)
        const neon::PackedQ4Super8 *q4_in_proj = nullptr;
        const neon::PackedQ4Super8 *q4_bcx_interleaved = nullptr;
        const neon::PackedQ4Super8 *q4_out_proj = nullptr;
        const neon::PackedQ4Super8 *q4_q = nullptr;
        const neon::PackedQ4Super8 *q4_k = nullptr;
        const neon::PackedQ4Super8 *q4_v = nullptr;
        const neon::PackedQ4Super8 *q4_o = nullptr;
        const neon::PackedQ4Super8 *q4_gate = nullptr;
        const neon::PackedQ4Super8 *q4_ffn_gu = nullptr;
        const neon::PackedQ4Super8 *q4_ffn_down = nullptr;

        // Q4_K / Q6_K packed panels (MiniCPM5 layout, for Q4_K_M models)
        const neon::PackedQ4K4 *q4k_in_proj = nullptr;
        const neon::PackedQ4K4 *q4k_out_proj = nullptr;
        const neon::PackedQ4K4 *q4k_q = nullptr;
        const neon::PackedQ4K4 *q4k_k = nullptr;
        const neon::PackedQ4K4 *q4k_v = nullptr;
        const neon::PackedQ6K8 *q6k_v = nullptr;
        const neon::PackedQ4K4 *q4k_o = nullptr;
        const neon::PackedQ4K4 *q4k_gate = nullptr;
        const neon::PackedQ4K4 *q4k_ffn_gu = nullptr;
        const neon::PackedQ4K4 *q4k_ffn_down = nullptr;
        const neon::PackedQ6K8 *q6k_ffn_down = nullptr;
    };

    const ModelView *model_ = nullptr;
    EngineOptions opts_{};
    HeadLayout active_head_layout_ = HeadLayout::PackedQ6_8;
    ThreadPool *pool_ = nullptr;
    double init_pack_ms_ = 0.0;
    size_t packed_bytes_ = 0;

    // Pre-transposed ShortConv weights: [13][7 * 2048] FP32
    std::array<std::vector<float>, kNumConvLayers> conv_w_t_{};

    // Packed weight arenas (RAM or mmap sidecar)
    std::vector<neon::PackedQ4Super8> q4_ram_;
    std::vector<neon::PackedQ4K4> q4k_ram_;
    std::vector<neon::PackedQ6K8> q6k_ram_;

    // Tied LM head packed storage (only ONE of these is active)
    std::vector<neon::PackedQ6_8> head_q6_8_;
    std::vector<neon::PackedQ6K8> head_q6k8_;
    std::vector<neon::PackedQ6K6> head_q6k6_;

    int pack_fd_ = -1;
    const uint8_t *pack_mmap_ = nullptr;
    size_t pack_mmap_bytes_ = 0;

    std::array<PackedLayer, kNumLayers> packed_{};

    // Reusable batch scratch buffers (up to B=16 prefill chunk or M=4 verify)
    static constexpr int kMaxBatch = 16;
    std::vector<neon::BlockA8> a8_h_[kMaxBatch];       // [64] (2048/32)
    std::vector<neon::BlockA8> a8_op_[kMaxBatch];      // [64]
    std::vector<neon::BlockA8> a8_ffn_[kMaxBatch];     // [240] (7680/32)
    std::vector<neon::BlockA8Pair> a8p_h_[kMaxBatch];  // [32] (2048/64, 16B aligned)
    std::vector<neon::BlockA8Pair> a8p_op_[kMaxBatch]; // [32]
    std::vector<neon::BlockA8Pair> a8p_ffn_[kMaxBatch];// [120] (7680/64, 16B aligned)
    std::vector<neon::BlockA8x4> a8x4_h_[kMaxBatch / 4];   // [64] (4-row interleaved 160B, 16B aligned)
    std::vector<neon::BlockA8x4> a8x4_op_[kMaxBatch / 4];  // [64]
    std::vector<neon::BlockA8x4> a8x4_ffn_[kMaxBatch / 4]; // [240]
    std::vector<neon::BlockA8K> a8k_h_[kMaxBatch];   // [64]
    std::vector<neon::BlockA8K> a8k_op_[kMaxBatch];  // [64]
    std::vector<neon::BlockA8K> a8k_ffn_[kMaxBatch]; // [240]
    std::vector<neon::BlockA8K2> a82_h_[kMaxBatch];  // [32] (2048/64)
    std::vector<neon::BlockA8K2> a82_op_[kMaxBatch]; // [32]
    std::vector<neon::BlockA8K2> a82_ffn_[kMaxBatch];// [120] (7680/64)

    std::vector<float> bx_[kMaxBatch];     // [2048]
    std::vector<float> bu_[kMaxBatch];     // [2048]
    std::vector<float> bbcx_[kMaxBatch];   // [6144]
    std::vector<float> bcy_[kMaxBatch];    // [2048]
    std::vector<float> bq_[kMaxBatch];     // [2048]
    std::vector<float> bk_[kMaxBatch];     // [512]
    std::vector<float> bv_[kMaxBatch];     // [512]
    std::vector<float> bg_[kMaxBatch];     // [16]
    std::vector<float> battn_[kMaxBatch];  // [2048]
    std::vector<float> bop_[kMaxBatch];    // [2048]
    std::vector<float> bffn_[kMaxBatch];   // [2048]
    std::vector<float> ba_chunk_;          // [kMaxBatch * 2048] pre-allocated ShortConv batch scratch
    std::vector<uint8_t> seen_bitset_;     // [kVocabSize / 8 = 16000 B]

    int32_t prefill_span(Session &sess,
                         const int32_t *ids,
                         int N,
                         const SamplingParams &samp,
                         bool compute_logits,
                         StepTiming *timing,
                         const CheckpointDumper *dumper);

    void release_mmaps();
    void prepare_packed_weights();
    void build_seen_bitset(const Session &sess, int extra_count, const int32_t *extra_ids);

    // Scalar FP32 reference helpers
    void matvec_scalar_f32(const TensorView &W, const float *x, float *y) const;
    void run_layer_scalar_single(Session &sess, int l, int abs_pos, bool staged, int stage_m,
                                 float *x, StepTiming *timing,
                                 const CheckpointDumper *dumper, int seq_idx, int seq_len);

    // NEON A8 single-token and batched layer execution
    void run_layer_neon_single(Session &sess, int l, int abs_pos, bool staged, int stage_m,
                               float *x, StepTiming *timing,
                               const CheckpointDumper *dumper, int seq_idx, int seq_len);
    void run_layer_neon_batch(Session &sess, int l, int abs_pos0, int B, bool staged,
                              float *const *xs, StepTiming *timing);
    // Tail two-layer pruned helpers for prefill (L22 KV-only & L23 B*X-only)
    void run_layer22_kv_only(Session &sess, int abs_pos0, int B, float *const *xs, StepTiming *timing);
    void run_layer23_hist_only(Session &sess, int abs_pos0, int B, float *const *xs, StepTiming *timing);

    int32_t run_lm_head_single(Session &sess, const float *x, const SamplingParams &samp,
                               StepTiming *timing, const CheckpointDumper *dumper);
    void run_lm_head_batch_argmax(Session &sess, int M, const float *const xs[4],
                                  int32_t out_ids[4], StepTiming *timing);
};

}  // namespace lfm3
