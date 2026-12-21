#pragma once

#include <arm_neon.h>
#include <cstddef>
#include <cstdint>
#include <vector>

#include "cpu/thread_pool.hpp"
#include "e2b/model_view.hpp"
#include "e2b/session.hpp"

namespace e2b::neon {

struct BlockA8 {
    int8_t q[32];
    float scale;
    int32_t sum8;  // 8 * sum(q[0..31]) for bias-free unsigned-nibble Q4 dot product
};
static_assert(sizeof(BlockA8) == 40);

// Packed 4-row Q4_0 panel (72 bytes per 4 rows x 32 elems, raw unsigned nibbles [0..15]).
struct PackedQ4_4 {
    uint16_t d[4];
    uint8_t w[4][16];
};
static_assert(sizeof(PackedQ4_4) == 72);

// 64-byte-aligned Q4 super-panel: 4 rows x 256 inputs (8 blocks of 32).
// Separates 64B of FP16 scales (1 cache line) from 512B of 64B-aligned packed nibbles (8 cache lines),
// enabling aligned LDP Q loads and branchless prefetch on Cortex-A53.
struct alignas(64) PackedQ4Super8 {
    uint16_t d[8][4];      // 64 B (1 cache line)
    uint8_t w[8][4][16];   // 512 B (8 cache lines, each block's 4 rows are 64B aligned)
};
static_assert(sizeof(PackedQ4Super8) == 576);
static_assert(alignof(PackedQ4Super8) == 64);

// Packed 4-row Q6<8> panel (1096 bytes per 4 rows x 256 elems, unpacked signed 8-bit codes).
struct PackedQ6_8 {
    uint16_t d[4];
    int8_t scales[8][4][2];
    int8_t w[8][4][32];
};
static_assert(sizeof(PackedQ6_8) == 1096);

// Dynamic per-32-element symmetric A8 quantization (PLAN.md Section 4.1).
void quantize_a8(const float *x, BlockA8 *out, size_t k);

// Vectorized RMSNorm (w may be nullptr for unweighted V norm).
void rms_norm_f32(const float *x, const float *w, float *y, int n, float eps);

// Vectorized RoPE on one head.
void apply_rope_head(float *vec, int head_dim, int rot_pairs,
                     const float *cos_t, const float *sin_t);

// Vectorized residual add and scale: x[i] = (x[i] + r[i]) * scale
void residual_add_f32(float *x, const float *r, int n);
void residual_add_scale_f32(float *x, const float *r, float scale, int n);

// NEON F16 matvec for rows [row_begin, row_end) (for per_layer_model_proj).
void matvec_f16_rows(const TensorView &W, int row_begin, int row_end,
                     const float *x, float *y, ThreadPool &pool);
void matvec_f16_rows_m2(const TensorView &W, int row_begin, int row_end,
                        const float *x0, const float *x1,
                        float *y0, float *y1, ThreadPool &pool);
void matvec_f16_rows_m3(const TensorView &W, int row_begin, int row_end,
                        const float *x0, const float *x1, const float *x2,
                        float *y0, float *y1, float *y2, ThreadPool &pool);

// Direct GGUF mmap Q4_0 x A8 matvec (M=1, 2, 3 positions, 4 rows at a time).
// x_m points to M contiguous vectors of (k/32) BlockA8s, or interleaved per block.
void matvec_q4_0_a8_m1(const TensorView &W, const BlockA8 *x, float *y, ThreadPool &pool);
void matvec_q4_0_a8_m2(const TensorView &W, const BlockA8 *x0, const BlockA8 *x1,
                       float *y0, float *y1, ThreadPool &pool);
void matvec_q4_0_a8_m3(const TensorView &W, const BlockA8 *x0, const BlockA8 *x1, const BlockA8 *x2,
                       float *y0, float *y1, float *y2, ThreadPool &pool);

// Direct GGUF mmap Q4_0 x FP32 matvec (lossless FP32 activation path for accuracy comparison).
void matvec_q4_0_f32_m1(const TensorView &W, const float *x, float *y, ThreadPool &pool);

// Fused FFN gate + up + GELU_tanh + A8 quantization in ONE parallel_for!
// Computes act_a8[0 .. ffn_dim/32 - 1] from u_a8[0 .. 47] with zero intermediate DRAM traffic.
void ffn_gate_up_gelu_a8_m1(const TensorView &W_gate, const TensorView &W_up,
                            const BlockA8 *u_a8, BlockA8 *act_a8, ThreadPool &pool);
void ffn_gate_up_gelu_a8_m2(const TensorView &W_gate, const TensorView &W_up,
                            const BlockA8 *u0, const BlockA8 *u1,
                            BlockA8 *act0, BlockA8 *act1, ThreadPool &pool);
void ffn_gate_up_gelu_a8_m3(const TensorView &W_gate, const TensorView &W_up,
                            const BlockA8 *u0, const BlockA8 *u1, const BlockA8 *u2,
                            BlockA8 *act0, BlockA8 *act1, BlockA8 *act2, ThreadPool &pool);

// Packed Q4_4 panel packing & matvec (M=1, 2, 3) for head-to-head comparison vs direct mmap.
void pack_q4_4(const TensorView &W, std::vector<PackedQ4_4> &out, ThreadPool &pool);
void matvec_q4_packed_m1(const PackedQ4_4 *panels, int rows, int k,
                         const BlockA8 *x, float *y, ThreadPool &pool);
void matvec_q4_packed_m2(const PackedQ4_4 *panels, int rows, int k,
                         const BlockA8 *x0, const BlockA8 *x1,
                         float *y0, float *y1, ThreadPool &pool);
void matvec_q4_packed_m3(const PackedQ4_4 *panels, int rows, int k,
                         const BlockA8 *x0, const BlockA8 *x1, const BlockA8 *x2,
                         float *y0, float *y1, float *y2, ThreadPool &pool);
// Pack gate & up interleaved per 4-row tile so FFN streams one contiguous array with zero jumps.
void pack_q4_4_gate_up(const TensorView &W_gate, const TensorView &W_up,
                       std::vector<PackedQ4_4> &out, ThreadPool &pool);
void ffn_gate_up_gelu_interleaved_m1(const PackedQ4_4 *gu_p, int ffn_dim,
                                     const BlockA8 *u_a8, BlockA8 *act_a8, ThreadPool &pool);
void ffn_gate_up_gelu_interleaved_m2(const PackedQ4_4 *gu_p, int ffn_dim,
                                     const BlockA8 *u0, const BlockA8 *u1,
                                     BlockA8 *act0, BlockA8 *act1, ThreadPool &pool);
void ffn_gate_up_gelu_interleaved_m3(const PackedQ4_4 *gu_p, int ffn_dim,
                                     const BlockA8 *u0, const BlockA8 *u1, const BlockA8 *u2,
                                     BlockA8 *act0, BlockA8 *act1, BlockA8 *act2, ThreadPool &pool);

// v3 64B-aligned Super-Panel (576B = 4 rows x 256 inputs) packing & Cortex-A53 scheduled kernels.
constexpr int kDownRowStrip = 64;   // 16 four-row groups; 1536/64 = 24 strips (divides 1,2,3,4 threads)
constexpr int kDownKTile = 1024;    // 4 super-panels = 32 blocks (2.56 KiB M=2 activations -> 100% L1D!)

void pack_q4_super8(const TensorView &W, std::vector<PackedQ4Super8> &out, ThreadPool &pool);
void pack_q4_super8_gate_up(const TensorView &W_gate, const TensorView &W_up,
                            std::vector<PackedQ4Super8> &out, ThreadPool &pool);
void pack_q4_super8_down_ktiled(const TensorView &W_down,
                                std::vector<PackedQ4Super8> &out, ThreadPool &pool);

void matvec_q4_super8_m1(const PackedQ4Super8 *panels, int rows, int k,
                         const BlockA8 *x, float *y, ThreadPool &pool);
void matvec_q4_super8_m2(const PackedQ4Super8 *panels, int rows, int k,
                         const BlockA8 *x0, const BlockA8 *x1,
                         float *y0, float *y1, ThreadPool &pool);
void matvec_q4_super8_m3(const PackedQ4Super8 *panels, int rows, int k,
                         const BlockA8 *x0, const BlockA8 *x1, const BlockA8 *x2,
                         float *y0, float *y1, float *y2, ThreadPool &pool);

void ffn_gate_up_gelu_super8_m1(const PackedQ4Super8 *gu_p, int ffn_dim,
                                const BlockA8 *u_a8, BlockA8 *act_a8, ThreadPool &pool);
void ffn_gate_up_gelu_super8_m2(const PackedQ4Super8 *gu_p, int ffn_dim,
                                const BlockA8 *u0, const BlockA8 *u1,
                                BlockA8 *act0, BlockA8 *act1, ThreadPool &pool);
void ffn_gate_up_gelu_super8_m3(const PackedQ4Super8 *gu_p, int ffn_dim,
                                const BlockA8 *u0, const BlockA8 *u1, const BlockA8 *u2,
                                BlockA8 *act0, BlockA8 *act1, BlockA8 *act2, ThreadPool &pool);

void ffn_down_ktiled_super8_m1(const PackedQ4Super8 *panels, int rows, int k,
                               const BlockA8 *x, float *y, ThreadPool &pool);
void ffn_down_ktiled_super8_m2(const PackedQ4Super8 *panels, int rows, int k,
                               const BlockA8 *x0, const BlockA8 *x1,
                               float *y0, float *y1, ThreadPool &pool);
void ffn_down_ktiled_super8_m3(const PackedQ4Super8 *panels, int rows, int k,
                               const BlockA8 *x0, const BlockA8 *x1, const BlockA8 *x2,
                               float *y0, float *y1, float *y2, ThreadPool &pool);

// Packed Q6<8> LM head (+96 MiB layout winner from UNO Q probe).
void pack_q6_8(const TensorView &W, std::vector<PackedQ6_8> &out, ThreadPool &pool);

struct TopCandidate {
    float val;
    int32_t id;
};

// LM head with fused greedy argmax (no 1 MiB write, no 262k tanh calls!) or top-K candidates.
// If full_logits != nullptr, also writes softcapped logits[262144].
int32_t lm_head_q6_8_m1(const PackedQ6_8 *panels, int vocab, const BlockA8 *x,
                        bool greedy, int top_k, float softcap,
                        std::vector<TopCandidate> *top_out, float *full_logits,
                        ThreadPool &pool);

// Multi-position LM head (M=2 or M=3) for speculative verification!
void lm_head_q6_8_m2(const PackedQ6_8 *panels, int vocab,
                     const BlockA8 *x0, const BlockA8 *x1,
                     bool greedy, int top_k, float softcap,
                     int32_t out_argmax[2],
                     std::vector<TopCandidate> top_out[2],
                     ThreadPool &pool);
void lm_head_q6_8_m3(const PackedQ6_8 *panels, int vocab,
                     const BlockA8 *x0, const BlockA8 *x1, const BlockA8 *x2,
                     bool greedy, int top_k, float softcap,
                     int32_t out_argmax[3],
                     std::vector<TopCandidate> top_out[3],
                     ThreadPool &pool);

// Direct mmap Q6_K LM head (0 extra RAM fallback / comparison).
int32_t lm_head_q6_k_direct_m1(const TensorView &W, const BlockA8 *x,
                               bool greedy, int top_k, float softcap,
                               std::vector<TopCandidate> *top_out, float *full_logits,
                               ThreadPool &pool);

// Direct mmap Q6_K x FP32 LM head (lossless FP32 activation path).
int32_t lm_head_q6_k_f32_m1(const TensorView &W, const float *x,
                            bool greedy, int top_k, float softcap,
                            std::vector<TopCandidate> *top_out, float *full_logits,
                            ThreadPool &pool);

// Vectorized NEON Attention (supports both FP16 and FP32 KV caches, parallel over 8 Q heads).
void attention_single_pos(const Session &sess, int kv_source, bool is_global,
                          int head_dim, int abs_pos,
                          const float *q, float *attn_out, ThreadPool &pool);
// Fused 2-position attention sharing KV reads for overlapping causal range [start1 .. abs_pos0].
void attention_pair_pos(const Session &sess, int kv_source, bool is_global,
                        int head_dim, int abs_pos0,
                        const float *q0, const float *q1,
                        float *out0, float *out1, ThreadPool &pool);

}  // namespace e2b::neon
