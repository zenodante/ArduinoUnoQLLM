#pragma once

#include <array>
#include <cstdint>
#include <string>
#include <vector>

#include "cpu/thread_pool.hpp"
#include "e2b/assistant.hpp"
#include "e2b/model_view.hpp"
#include "e2b/session.hpp"
#include "e2b/vision.hpp"
#include "kernels/neon/neon_kernels.hpp"

namespace e2b {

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
    double ple_ms = 0.0;
    double attn_proj_ms = 0.0;
    double attn_core_ms = 0.0;
    double ffn_ms = 0.0;
    double ffn_gu_l0_14_ms = 0.0;
    double ffn_down_l0_14_ms = 0.0;
    double ffn_gu_l15_34_ms = 0.0;
    double ffn_down_l15_34_ms = 0.0;
    double ffn_other_ms = 0.0;
    double ple_inject_ms = 0.0;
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
    int chunk_size = 16;
    bool prune_prefill_l14 = true;
    bool unpack_head_8bit = true;   // +96 MiB Q6<8> layout winner from UNO Q probe
    bool pack_q4_panels = true;     // 4-row packed Q4<4> panels (+50% faster FFN/attn on A53)
    bool pin_threads = false;       // optional Linux CPU affinity pinning
    bool keep_full_logits = false;  // populate session.logits[262144] (off by default for speed)
    std::string head_cache_path;    // optional mmap sidecar cache for Q6<8> panels
    std::string q4_cache_path;      // optional mmap sidecar cache for Q4<4> panels (~999 MiB)
    std::string assistant_path;     // optional Google E2B Assistant BF16 safetensors
    std::string assistant_cache_path;  // optional mmap sidecar for clustered assistant head
    std::string mmproj_path;        // optional official gemma-4-E2B-it-mmproj.gguf (vision encoder)
};

// Optional multimodal overrides for Engine::prefill.
struct MultimodalPrefill {
    // Same length as `ids` (or empty): non-null entry supplies a 1536-dim vision embedding
    // for that token position (using pad_token_id=0 for PLE token-identity lookup).
    std::vector<const float *> token_embeds;
    // Optional same-length token IDs recorded into Session::tokens_ (e.g. negative image
    // pseudo-IDs so flash KV caches distinguish different images safely).
    std::vector<int32_t> record_ids;
};

// Prompt-lookup draft proposer (zero extra weights, exact greedy target verification).
struct LookupDraft {
    int max_draft = 0;  // 0 = disabled, 1 or 2
    int min_ngram = 3;
    int max_ngram = 8;

    // Proposes up to max_draft tokens following history (ending with last_tok).
    int propose(const std::vector<int32_t> &history, int32_t last_tok, int32_t out_draft[2]) const;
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
                    const CheckpointDumper *dumper = nullptr,
                    const MultimodalPrefill *mm = nullptr);

    int32_t decode_step(Session &sess,
                        int32_t token_id,
                        const SamplingParams &samp,
                        StepTiming *timing = nullptr);

    // Multi-position batch verification (M = 2 or 3) sharing one weight scan.
    // Input tokens[0..M-1] are processed at positions sess.pos() .. sess.pos()+M-1.
    // Writes target greedy/sampled next tokens into next_out[0..M-1].
    // Advances sess.pos() by M; caller may roll back sess.set_pos(...) on draft rejection.
    void verify_step(Session &sess,
                     const int32_t *tokens,
                     int M,
                     const SamplingParams &samp,
                     int32_t *next_out,
                     StepTiming *timing = nullptr);

    static int32_t sample_from_logits(const float *logits, size_t vocab,
                                      const SamplingParams &samp, std::mt19937_64 &rng);
    static int32_t sample_from_topk(const std::vector<neon::TopCandidate> &top,
                                    const SamplingParams &samp, std::mt19937_64 &rng);

    const ModelView &model() const { return *model_; }
    const EngineOptions &options() const { return opts_; }
    double init_pack_ms() const { return init_pack_ms_; }
    uint64_t warm_weights() const;
    bool has_assistant() const { return assistant_.is_loaded(); }
    double assistant_init_ms() const { return assistant_.init_ms(); }
    bool has_vision() const { return vision_.loaded(); }
    double vision_init_ms() const { return vision_.init_ms(); }
    const VisionEncoder &vision() const { return vision_; }
    VisionEncodeResult encode_image(const std::string &image_path, int max_soft_tokens) const {
        return vision_.encode_image(image_path, max_soft_tokens, *pool_);
    }

    int draft_assistant(const Session &sess, int32_t last_tok, int hidden_slot,
                        int k, int32_t *out_draft, float min_gap = 4.0f,
                        const std::vector<int32_t> *history = nullptr) const;

private:
    struct PackedLayerQ4 {
        const neon::PackedQ4Super8 *q = nullptr, *k = nullptr, *v = nullptr, *o = nullptr;
        const neon::PackedQ4Super8 *gate_up = nullptr, *down = nullptr;
        const neon::PackedQ4Super8 *inp_gate = nullptr, *proj = nullptr;
    };

    const ModelView *model_ = nullptr;
    EngineOptions opts_{};
    ThreadPool *pool_ = nullptr;
    double init_pack_ms_ = 0.0;
    AssistantModel assistant_;
    VisionEncoder vision_;

    // Optional Q6<8> packed LM head (either RAM vector or mmap sidecar)
    std::vector<neon::PackedQ6_8> head_q6_8_ram_;
    int head_mmap_fd_ = -1;
    const neon::PackedQ6_8 *head_q6_8_ptr_ = nullptr;
    size_t head_mmap_bytes_ = 0;

    // Optional Q4Super8 (v3, 64B-aligned) packed layer weights (contiguous RAM arena or mmap sidecar)
    std::vector<neon::PackedQ4Super8> q4_arena_ram_;
    int q4_mmap_fd_ = -1;
    const neon::PackedQ4Super8 *q4_arena_ptr_ = nullptr;
    size_t q4_mmap_bytes_ = 0;
    std::array<PackedLayerQ4, 35> packed_q4_{};

    // Reusable A8 quantization scratch buffers for M=1..3
    std::vector<neon::BlockA8> a8_h_[3];       // [48] (1536/32)
    std::vector<neon::BlockA8> a8_attn_[3];    // [128] (4096/32)
    std::vector<neon::BlockA8> a8_ffn_[3];     // [384] (12288/32)
    std::vector<neon::BlockA8> a8_ple_[3];     // [8] (256/32)

    void release_head_mmap();
    void prepare_packed_weights();

    void compute_ple_range(int32_t token_id, int layer_begin, int layer_end,
                           float *x_out, float *ple_out, bool compute_x,
                           const float *embed_override = nullptr);
    void compute_ple_range_m2(int32_t tok0, int32_t tok1, int layer_begin, int layer_end,
                              float *x0, float *x1, float *ple0, float *ple1,
                              const float *emb0 = nullptr, const float *emb1 = nullptr);
    void compute_ple_range_m3(int32_t tok0, int32_t tok1, int32_t tok2, int layer_begin, int layer_end,
                              float *x0, float *x1, float *x2,
                              float *ple0, float *ple1, float *ple2);

    void run_layer_single(Session &sess, int layer_idx, int abs_pos,
                          float *x, const float *ple_layer,
                          StepTiming *timing, const CheckpointDumper *dumper,
                          int dump_seq_idx, int dump_seq_len);

    void run_layer_pair(Session &sess, int layer_idx, int abs_pos0,
                        float *x0, float *x1,
                        const float *ple0, const float *ple1,
                        StepTiming *timing);

    void run_layer_triple(Session &sess, int layer_idx, int abs_pos0,
                          float *x0, float *x1, float *x2,
                          const float *ple0, const float *ple1, const float *ple2,
                          StepTiming *timing);

    void run_layer14_kv_only(Session &sess, int abs_pos, const float *x);
    void run_layer14_kv_pair(Session &sess, int abs_pos0, const float *x0, const float *x1);

    void run_layer14_rest(Session &sess, int abs_pos, float *x, const float *ple_layer,
                          StepTiming *timing);

    int32_t run_lm_head(Session &sess, const float *x, const SamplingParams &samp,
                        StepTiming *timing, const CheckpointDumper *dumper);

    void matvec_q4_generic(const TensorView &W, const neon::PackedQ4Super8 *packed,
                           const float *x_f32, const neon::BlockA8 *x_a8, float *y);
    void matvec_q4_m2(const TensorView &W, const neon::PackedQ4Super8 *packed,
                      const neon::BlockA8 *x0, const neon::BlockA8 *x1, float *y0, float *y1);
    void matvec_q4_m3(const TensorView &W, const neon::PackedQ4Super8 *packed,
                      const neon::BlockA8 *x0, const neon::BlockA8 *x1, const neon::BlockA8 *x2,
                      float *y0, float *y1, float *y2);
    void matvec_f16_rows(const TensorView &W, int row_begin, int row_end, const float *x, float *y);
};

}  // namespace e2b
