#pragma once

#include <cstddef>
#include <cstdint>
#include <vector>

#include "cpu/thread_pool.hpp"
#include "kernels/neon/q4_0_common.hpp"
#include "kernels/neon/q4k_q6k_common.hpp"
#include "kernels/neon/lfm3_prefill_a53.hpp"
#include "lfm3/model_view.hpp"
#include "lfm3/session.hpp"

namespace lfm3 {
using ThreadPool = e2b::ThreadPool;

namespace neon {

// Reuse decoupled panel & activation types directly (zero casting between BlockA8 and BlockA8K/K2!)
using ::quant::neon::BlockA8;
using ::quant::neon::BlockA8Pair;
using ::quant::neon::PackedQ4_4;
using ::quant::neon::PackedQ4Super8;
using ::quant::neon::PackedQ6_8;

using ::quant::neon::BlockA8K;
using ::quant::neon::BlockA8K2;
using ::quant::neon::PackedQ4K4;
using ::quant::neon::PackedQ6K8;
using ::quant::neon::PackedQ6K6;

struct TopCandidate {
    int32_t id;
    float logit;
};

// --- Basic NEON primitives (reusing Gemma 4 & MiniCPM5 implementations) ---
void quantize_a8(const float *x, BlockA8 *out, size_t k);
void quantize_a8_pair(const float *x, BlockA8Pair *out, size_t k);
void quantize_a8x4(const float *const x[4], BlockA8x4 *out, size_t k);
void quantize_a8k(const float *x, BlockA8K *out, int n);
void quantize_a8k2(const float *x, BlockA8K2 *out, int n);
void quantize_a8k_both(const float *x, BlockA8K *out_a8, BlockA8K2 *out_a82, int n);

void rms_norm_f32(const float *x, const float *w, float *y, int n, float eps);
void residual_add_f32(float *x, const float *r, int n);
void residual_add_rmsnorm_f32(float *x, const float *op_out, const float *w, int n, float eps);
void apply_rope_head(float *vec, int head_dim, int rot_pairs, const float *cos_t, const float *sin_t);

// --- Packing helpers (decoupled from e2b/minicpm5 TensorView) ---
void pack_q4_super8(const TensorView &W, PackedQ4Super8 *dst, ThreadPool &pool);
void pack_q4_super8_gate_up(const TensorView &W_gate, const TensorView &W_up,
                            PackedQ4Super8 *dst, ThreadPool &pool);
// Interleaved B/C/X per 32-channel block for fused ShortConv in_proj + 7-tap conv (M4)
void pack_q4_super8_bcx_interleaved(const TensorView &W_in_proj, PackedQ4Super8 *dst, ThreadPool &pool);
// K-tiled Down projection (LFM3: rows=2048, k=7680, row_strip=64, k_tile=512 or 1536)
void pack_q4_super8_down_ktiled(const TensorView &W_down, int row_strip, int k_tile,
                                PackedQ4Super8 *dst, ThreadPool &pool);
void pack_q4_4(const TensorView &W, PackedQ4_4 *dst, ThreadPool &pool);
void pack_q6_8(const TensorView &W, PackedQ6_8 *dst, ThreadPool &pool);

void pack_q4k4(const TensorView &W, PackedQ4K4 *dst, ThreadPool &pool);
void pack_q4k4_gate_up(const TensorView &W_gate, const TensorView &W_up,
                       PackedQ4K4 *dst, ThreadPool &pool);
void pack_q6k8(const TensorView &W, PackedQ6K8 *dst, ThreadPool &pool);
void pack_q6k6(const TensorView &W, PackedQ6K6 *dst, ThreadPool &pool);

// --- Direct embedding row extraction from packed tied LM head ---
void extract_embed_q6_8(const PackedQ6_8 *panels, int cols, int32_t token_id, float *out);
void extract_embed_q6k8(const PackedQ6K8 *panels, int cols, int32_t token_id, float *out);
void extract_embed_q6k6(const PackedQ6K6 *panels, int cols, int32_t token_id, float *out);

// --- Q4_0 NEON matvecs (reusing Gemma 4 kernels, extended to M=1..4 & prefill batch) ---
void matvec_q4_super8_m1(const PackedQ4Super8 *W, int rows, int cols, const BlockA8 *x, float *y, ThreadPool &pool);
void matvec_q4_super8_pair_m1(const PackedQ4Super8 *W, int rows, int cols, const BlockA8Pair *x, float *y, ThreadPool &pool);
void matvec_q4_super8_m2(const PackedQ4Super8 *W, int rows, int cols,
                         const BlockA8 *x0, const BlockA8 *x1, float *y0, float *y1, ThreadPool &pool);
void matvec_q4_super8_m3(const PackedQ4Super8 *W, int rows, int cols,
                         const BlockA8 *x0, const BlockA8 *x1, const BlockA8 *x2,
                         float *y0, float *y1, float *y2, ThreadPool &pool);
void matvec_q4_super8_m4(const PackedQ4Super8 *W, int rows, int cols,
                         const BlockA8 *x0, const BlockA8 *x1, const BlockA8 *x2, const BlockA8 *x3,
                         float *y0, float *y1, float *y2, float *y3, ThreadPool &pool);
void matvec_q4_super8_prefill_batch(const PackedQ4Super8 *W, int rows, int cols, int B,
                                    const BlockA8 *const *xs, float *const *ys, ThreadPool &pool);
void matvec_q4_super8_prefill_opt(const PackedQ4Super8 *W, int rows, int cols, int B,
                                  int tile_m, bool use_asm, bool use_a8x4,
                                  const BlockA8 *const *xs, const BlockA8x4 *const *xs4,
                                  float *const *ys, ThreadPool &pool);
void shortconv_bcx_interleaved_prefill_opt(const PackedQ4Super8 *W_bcx, int cols, int B,
                                           int tile_m, bool use_asm, bool use_a8x4,
                                           const BlockA8 *const *xs, const BlockA8x4 *const *xs4,
                                           float *const *y_bcx, ThreadPool &pool);

// Fused single-dispatch Q + K + V + Gate (2048 + 512 + 512 + 16 = 3088 rows in 1 parallel_for!)
void matvec_qkvg_q4_super8_m1(const PackedQ4Super8 *Wq, const PackedQ4Super8 *Wk,
                              const PackedQ4Super8 *Wv, const PackedQ4Super8 *Wg,
                              int cols, const BlockA8 *x,
                              float *yq, float *yk, float *yv, float *yg, ThreadPool &pool);
void matvec_qkvg_q4_super8_pair_m1(const PackedQ4Super8 *Wq, const PackedQ4Super8 *Wk,
                                   const PackedQ4Super8 *Wv, const PackedQ4Super8 *Wg,
                                   int cols, const BlockA8Pair *x,
                                   float *yq, float *yk, float *yv, float *yg, ThreadPool &pool);
void matvec_qkvg_q4_super8_batch(const PackedQ4Super8 *Wq, const PackedQ4Super8 *Wk,
                                 const PackedQ4Super8 *Wv, const PackedQ4Super8 *Wg,
                                 int cols, int B, const BlockA8 *const *xs,
                                 float *const *yqs, float *const *yks, float *const *yvs, float *const *ygs,
                                 ThreadPool &pool);
void matvec_qkvg_q4_super8_prefill_opt(const PackedQ4Super8 *Wq, const PackedQ4Super8 *Wk,
                                       const PackedQ4Super8 *Wv, const PackedQ4Super8 *Wg,
                                       int cols, int B, int tile_m, bool use_asm, bool use_a8x4,
                                       const BlockA8 *const *xs, const BlockA8x4 *const *xs4,
                                       float *const *yqs, float *const *yks, float *const *yvs, float *const *ygs,
                                       ThreadPool &pool);

// Fused Gate+Up (PackedQ4Super8) + SiLU + inline BlockA8 quant (M=1..4 & prefill batch)
void ffn_gate_up_silu_super8_m1(const PackedQ4Super8 *W_gu, int ffn_dim, int cols,
                                const BlockA8 *x, BlockA8 *y_a8, ThreadPool &pool);
void ffn_gate_up_silu_super8_pair_m1(const PackedQ4Super8 *W_gu, int ffn_dim, int cols,
                                     const BlockA8Pair *x, BlockA8Pair *y_a8p, ThreadPool &pool);
void ffn_gate_up_silu_super8_m2(const PackedQ4Super8 *W_gu, int ffn_dim, int cols,
                                const BlockA8 *x0, const BlockA8 *x1,
                                BlockA8 *y0_a8, BlockA8 *y1_a8, ThreadPool &pool);
void ffn_gate_up_silu_super8_m3(const PackedQ4Super8 *W_gu, int ffn_dim, int cols,
                                const BlockA8 *x0, const BlockA8 *x1, const BlockA8 *x2,
                                BlockA8 *y0_a8, BlockA8 *y1_a8, BlockA8 *y2_a8, ThreadPool &pool);
void ffn_gate_up_silu_super8_m4(const PackedQ4Super8 *W_gu, int ffn_dim, int cols,
                                const BlockA8 *x0, const BlockA8 *x1, const BlockA8 *x2, const BlockA8 *x3,
                                BlockA8 *y0_a8, BlockA8 *y1_a8, BlockA8 *y2_a8, BlockA8 *y3_a8, ThreadPool &pool);
void ffn_gate_up_silu_super8_prefill_batch(const PackedQ4Super8 *W_gu, int ffn_dim, int cols, int B,
                                           const BlockA8 *const *xs, BlockA8 *const *ys_a8, ThreadPool &pool);
void ffn_gate_up_silu_super8_prefill_tiled(const PackedQ4Super8 *W_gu, int ffn_dim, int cols, int B, int tile_m,
                                           const BlockA8 *const *xs, BlockA8 *const *ys_a8, ThreadPool &pool);
void ffn_gate_up_silu_super8_prefill_opt(const PackedQ4Super8 *W_gu, int ffn_dim, int cols, int B,
                                         int tile_m, bool use_asm, bool use_a8x4,
                                         const BlockA8 *const *xs, const BlockA8x4 *const *xs4,
                                         BlockA8 *const *ys_a8, BlockA8x4 *const *ys_a8x4,
                                         ThreadPool &pool);

// K-tiled Down projection for PackedQ4Super8 (M=1..4 & prefill batch)
void ffn_down_ktiled_super8_m1(const PackedQ4Super8 *W, int rows, int cols, int row_strip, int k_tile,
                               const BlockA8 *x, float *y, ThreadPool &pool);
void ffn_down_ktiled_super8_pair_m1(const PackedQ4Super8 *W, int rows, int cols, int row_strip, int k_tile,
                                    const BlockA8Pair *x, float *y, ThreadPool &pool);
void ffn_down_ktiled_super8_m2(const PackedQ4Super8 *W, int rows, int cols, int row_strip, int k_tile,
                               const BlockA8 *x0, const BlockA8 *x1, float *y0, float *y1, ThreadPool &pool);
void ffn_down_ktiled_super8_m3(const PackedQ4Super8 *W, int rows, int cols, int row_strip, int k_tile,
                               const BlockA8 *x0, const BlockA8 *x1, const BlockA8 *x2,
                               float *y0, float *y1, float *y2, ThreadPool &pool);
void ffn_down_ktiled_super8_m4(const PackedQ4Super8 *W, int rows, int cols, int row_strip, int k_tile,
                               const BlockA8 *x0, const BlockA8 *x1, const BlockA8 *x2, const BlockA8 *x3,
                               float *y0, float *y1, float *y2, float *y3, ThreadPool &pool);
void ffn_down_ktiled_super8_prefill_batch(const PackedQ4Super8 *W, int rows, int cols, int row_strip, int k_tile,
                                          int B, const BlockA8 *const *xs, float *const *ys, ThreadPool &pool);
void ffn_down_ktiled_super8_prefill_tiled(const PackedQ4Super8 *W, int rows, int cols, int row_strip, int k_tile,
                                          int B, int tile_m, const BlockA8 *const *xs, float *const *ys,
                                          ThreadPool &pool);
void ffn_down_ktiled_super8_prefill_opt(const PackedQ4Super8 *W, int rows, int cols, int row_strip, int k_tile,
                                        int sub_k_tile, int B, int tile_m, bool use_asm, bool use_a8x4,
                                        const BlockA8 *const *xs, const BlockA8x4 *const *xs4,
                                        float *const *ys, ThreadPool &pool);

// PackedQ4_4 & raw Q4_0 matvecs (for M4 ablation & zero-extra-RAM fallback)
void matvec_q4_packed_m1(const PackedQ4_4 *W, int rows, int cols, const BlockA8 *x, float *y, ThreadPool &pool);
void matvec_q4_raw_a8_m1(const TensorView &W, const BlockA8 *x, float *y, ThreadPool &pool);
void matvec_q4_f32_m1(const TensorView &W, const float *x, float *y, ThreadPool &pool);
void matvec_q4_super8_m1_pf(const PackedQ4Super8 *W, int rows, int cols, const BlockA8 *x, float *y,
                            int prefetch_panels, ThreadPool &pool);

// --- Q4_K & Q6_K NEON matvecs (reusing MiniCPM5 kernels, for LFM3-Q4_K_M support) ---
void matvec_q4k4_m1(const PackedQ4K4 *W, int rows, int cols, const BlockA8K2 *x, float *y, ThreadPool &pool);
void matvec_q4k4_batch(const PackedQ4K4 *W, int rows, int cols, int B,
                       const BlockA8K2 *const *xs, float *const *ys, ThreadPool &pool);
void ffn_gate_up_silu_q4k4_m1(const PackedQ4K4 *W_gu, int ffn_dim, int cols,
                              const BlockA8K2 *x, BlockA8K *y_a8, BlockA8K2 *y_a82, ThreadPool &pool);
void ffn_gate_up_silu_q4k4_batch(const PackedQ4K4 *W_gu, int ffn_dim, int cols, int B,
                                 const BlockA8K2 *const *xs,
                                 BlockA8K *const *ys_a8, BlockA8K2 *const *ys_a82, ThreadPool &pool);
void matvec_q6k8_m1(const PackedQ6K8 *W, int rows, int cols, const BlockA8K *x, float *y, ThreadPool &pool);
void matvec_q6k8_batch(const PackedQ6K8 *W, int rows, int cols, int B,
                       const BlockA8K *const *xs, float *const *ys, ThreadPool &pool);
void matvec_q6k6_m1(const PackedQ6K6 *W, int rows, int cols, const BlockA8K *x, float *y, ThreadPool &pool);
void matvec_q6k6_batch(const PackedQ6K6 *W, int rows, int cols, int B,
                       const BlockA8K *const *xs, float *const *ys, ThreadPool &pool);

// --- Tied Q6_K LM Head (4 layouts + repetition penalty BEFORE Top-K + M=1..4) ---
// `seen_bitset`: optional 16 KiB bitset (vocab/8 bytes) of previously seen token IDs;
// when rep_penalty != 1.0f && seen_bitset != nullptr, penalty is applied BEFORE argmax/Top-K!
int32_t lm_head_q6_8_m1(const PackedQ6_8 *W, int vocab, int cols, const BlockA8 *x,
                        bool greedy, int top_k, float rep_penalty, const uint8_t *seen_bitset,
                        std::vector<TopCandidate> *top_out, float *full_logits, ThreadPool &pool);
void lm_head_q6_8_batch_argmax(const PackedQ6_8 *W, int vocab, int cols, int M,
                               const BlockA8 *const xs[4], int32_t out_ids[4], ThreadPool &pool);

int32_t lm_head_q6k8_m1(const PackedQ6K8 *W, int vocab, int cols, const BlockA8K *x,
                        bool greedy, int top_k, float rep_penalty, const uint8_t *seen_bitset,
                        std::vector<TopCandidate> *top_out, float *full_logits, ThreadPool &pool);
void lm_head_q6k8_batch_argmax(const PackedQ6K8 *W, int vocab, int cols, int M,
                               const BlockA8K *const xs[4], int32_t out_ids[4], ThreadPool &pool);

int32_t lm_head_q6k6_m1(const PackedQ6K6 *W, int vocab, int cols, const BlockA8K *x,
                        bool greedy, int top_k, float rep_penalty, const uint8_t *seen_bitset,
                        std::vector<TopCandidate> *top_out, float *full_logits, ThreadPool &pool);
void lm_head_q6k6_batch_argmax(const PackedQ6K6 *W, int vocab, int cols, int M,
                               const BlockA8K *const xs[4], int32_t out_ids[4], ThreadPool &pool);

int32_t lm_head_q6_raw_a8_m1(const TensorView &W, const BlockA8 *x,
                             bool greedy, int top_k, float rep_penalty, const uint8_t *seen_bitset,
                             std::vector<TopCandidate> *top_out, float *full_logits, ThreadPool &pool);

// --- LFM3-specific NEON ShortConv (7-tap depthwise causal conv) ---
// `conv_w_t`: pre-transposed [7][2048] FP32 weights (tap 6 multiplies current a[t] = B*X).
// `h_ptrs[0..5]`: pointers to a[t-6 .. t-1] (nullptr -> zero).
// Writes a[t] into `a_out` (2048 floats) and C[t]*s[t] into `y_out` (2048 floats).
void shortconv_step_neon(const float *B, const float *C, const float *X,
                         const float *conv_w_t, const float *h_ptrs[6],
                         float *a_out, float *y_out);

// Fused M4 ShortConv: interleaved PackedQ4Super8 B/C/X in_proj + 7-tap conv + history write + BlockA8 quant
// in ONE single thread-pool dispatch!
void shortconv_fused_q4_super8_m1(const PackedQ4Super8 *W_bcx_interleaved,
                                  const float *conv_w_t, const float *h_ptrs[6],
                                  const BlockA8 *u_a8, float *a_out, BlockA8 *out_a8,
                                  ThreadPool &pool);
void shortconv_fused_q4_super8_pair_m1(const PackedQ4Super8 *W_bcx_interleaved,
                                       const float *conv_w_t, const float *h_ptrs[6],
                                       const BlockA8Pair *u_a8p, float *a_out, BlockA8Pair *out_a8p,
                                       ThreadPool &pool);

// --- LFM3-specific NEON GQA-4 Attention (Global paged + Sliding 256-ring + per-head sigmoid gate) ---
void gqa4_attention_single(const Session &sess, bool is_sliding, int type_idx, int abs_pos,
                           bool allow_staged, const float *q, const float *gate_logits16,
                           float *attn_out, ThreadPool &pool);

void gqa4_attention_batch(const Session &sess, bool is_sliding, int type_idx, int abs_pos0, int M,
                          bool allow_staged, const float *const *qs, const float *const *gates16,
                          float *const *outs, ThreadPool &pool, bool dual_query_global = false);

}  // namespace neon
}  // namespace lfm3
