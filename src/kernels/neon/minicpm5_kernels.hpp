#pragma once

#include <cstddef>
#include <cstdint>
#include <vector>

#include "cpu/thread_pool.hpp"
#include "minicpm5/model_view.hpp"
#include "minicpm5/session.hpp"

namespace minicpm5 {
using ThreadPool = e2b::ThreadPool;
namespace neon {

// Dynamic symmetric INT8 activation block for Q4_K & Q6_K (32 elements):
//   x[i] ~= scale * q[i], sum_x = exact sum(x[0..31]) for Q4_K min-term subtraction.
struct alignas(16) BlockA8K {
    int8_t q[32];  // Both NEON loads start at 16-byte boundaries.
    float scale;
    float sum_x;
};
static_assert(offsetof(BlockA8K, q) == 0 && sizeof(BlockA8K) == 48);

// Paired dynamic symmetric INT8 activation block for Q4_K (64 elements = 2 contiguous 32-elem sub-blocks):
//   - Single 16 B float load grabs {scale0, sum_x0, scale1, sum_x1} for indexed NEON vfmaq_laneq_f32.
//   - 80 B per 64 elems (vs 96 B for 2x BlockA8K): K=2048 drops 3072 -> 2560 B, K=6144 drops 9216 -> 7680 B.
struct alignas(16) BlockA8K2 {
    int8_t q0[32];   // sub-block 2c (16B aligned)
    int8_t q1[32];   // sub-block 2c+1 (16B aligned)
    float meta[4];   // [scale0, sum_x0, scale1, sum_x1]
};
static_assert(sizeof(BlockA8K2) == 80, "BlockA8K2 must be 80 bytes (16B aligned)");

// Layout Q4-C (v6): Streaming 4-row interleaved Q4_K super-panel (256 inputs x 4 rows = 592 B):
//   - Keeps [sc(8B), mn(8B), qs(128B)] strictly contiguous per chunk c=0..3 so every chunk is read
//     monotonically forward and a single 16 B vld1q_u8 loads both sc[2c..2c+1] and mn[2c..2c+1].
//   - Tight 592 B (37 x 16B, alignas(16), 100% lossless); cache sidecar magic bumped to CPM5Q4K2.
struct alignas(16) PackedQ4K4 {
    uint16_t d[4];          //   8 B: super-block scale per row (FP16)
    uint16_t dmin[4];       //   8 B: super-block min per row (FP16)
    struct Chunk {
        uint8_t sc[2][4];   //   8 B: 6-bit scale [sub 2c, 2c+1][row 0..3]
        uint8_t mn[2][4];   //   8 B: 6-bit min   [sub 2c, 2c+1][row 0..3]
        uint8_t qs[4][32];  // 128 B: [row 0..3][32 bytes (lo=sub 2c, hi=sub 2c+1)]
    } chunks[4];            // 576 B (4 * 144 B)
};
static_assert(sizeof(PackedQ4K4) == 592, "PackedQ4K4 must be 592 bytes (16B aligned)");

// 4-row interleaved unpacked Q6_K panel (256 inputs x 4 rows = 1104 B): lossless signed int8 q [-32..31].
// Tight 1104 B (69 x 16B, alignas(16)): saves 48 B/panel (-25 MB/tok vs 1152 B), every 16B load stays within one 64B line.
struct alignas(16) PackedQ6K8 {
    uint16_t d[4];          //    8 B: FP16 super-block scale per row
    int8_t sc[16][4];       //   64 B: 16 sub-block int8 scales [sub 0..15][row 0..3]
    uint8_t pad[8];         //    8 B -> 80 B header (16B aligned)
    int8_t q[16][4][16];    // 1024 B: [sub 0..15][row 0..3][16 signed int8 values]
};
static_assert(sizeof(PackedQ6K8) == 1104, "PackedQ6K8 must be 1104 bytes (16B aligned)");

// Lossless compact 6-bit Q6_K panel (256 inputs x 4 rows = 848 B, -23.2% DRAM bytes vs PackedQ6K8):
//   - Separate low 4-bit nibbles (ql: 512 B) + high 2-bit planes (qh: 256 B)
//   - 848 B (53 x 16B, alignas(16)): every 16B NEON load stays within one 64B cache line!
//   - Saves 256 B/panel (~129.4 MiB/tok across all Q6_K V, Down, and LM head matrices).
struct alignas(16) PackedQ6K6 {
    uint16_t d[4];          //   8 B: FP16 super-block scale per row
    int8_t sc[16][4];       //  64 B: 16 sub-block int8 scales [sub 0..15][row 0..3]
    uint8_t pad[8];         //   8 B -> 80 B header (16B aligned)
    uint8_t ql[8][4][16];   // 512 B: [b=0..7][row=0..3][16 B: lo4 = sub 2b, hi4 = sub 2b+1]
    uint8_t qh[4][4][16];   // 256 B: [g=0..3][row=0..3][16 B: bits 0..1=4g+0, 2..3=4g+1, 4..5=4g+2, 6..7=4g+3]
};
static_assert(sizeof(PackedQ6K6) == 848, "PackedQ6K6 must be 848 bytes (16B aligned)");

struct TopCandidate {
    int32_t id;
    float logit;
};

void rms_norm_f32(const float *x, const float *w, float *y, int n, float eps);
void quantize_a8k(const float *x, BlockA8K *out, int n);
void quantize_a8k2(const float *x, BlockA8K2 *out, int n);
void quantize_a8k_both(const float *x, BlockA8K *out_a8, BlockA8K2 *out_a82, int n);

// Pack Q4_K [rows, cols] -> (rows/4) * (cols/256) PackedQ4K4 panels
void pack_q4_k_4rows(const TensorView &W, PackedQ4K4 *dst, ThreadPool &pool);
// Pack interleaved Gate + Up Q4_K [6144, 2048] each -> 1536 strips x (2 * 8) panels
void pack_q4_k_gate_up_interleaved(const TensorView &W_gate, const TensorView &W_up,
                                   PackedQ4K4 *dst, ThreadPool &pool);
// Pack Q6_K [rows, cols] -> (rows/4) * (cols/256) PackedQ6K8 or compact PackedQ6K6 panels
void pack_q6_k_8bit(const TensorView &W, PackedQ6K8 *dst, ThreadPool &pool);
void pack_q6_k_6bit(const TensorView &W, PackedQ6K6 *dst, ThreadPool &pool);

// Direct (unpacked) NEON matvecs for reference / zero-extra-RAM fallback
void matvec_q4_k_f32(const TensorView &W, const float *x, float *y, ThreadPool &pool);
void matvec_q6_k_f32(const TensorView &W, const float *x, float *y, ThreadPool &pool);
void matvec_q4_k_a8(const TensorView &W, const BlockA8K *x, float *y, ThreadPool &pool);
void matvec_q6_k_a8(const TensorView &W, const BlockA8K *x, float *y, ThreadPool &pool);

// Packed Q4K4 matvecs: M = 1, 2, 3, 4 (consume paired 80 B BlockA8K2)
void matvec_q4k4_m1(const PackedQ4K4 *W, int rows, int cols, const BlockA8K2 *x, float *y, ThreadPool &pool);
void matvec_q4k4_m2(const PackedQ4K4 *W, int rows, int cols,
                    const BlockA8K2 *x0, const BlockA8K2 *x1, float *y0, float *y1, ThreadPool &pool);
void matvec_q4k4_m3(const PackedQ4K4 *W, int rows, int cols,
                    const BlockA8K2 *x0, const BlockA8K2 *x1, const BlockA8K2 *x2,
                    float *y0, float *y1, float *y2, ThreadPool &pool);
void matvec_q4k4_m4(const PackedQ4K4 *W, int rows, int cols,
                    const BlockA8K2 *x0, const BlockA8K2 *x1, const BlockA8K2 *x2, const BlockA8K2 *x3,
                    float *y0, float *y1, float *y2, float *y3, ThreadPool &pool);

// Fused single-dispatch Q + K + V projection (eliminates 2 thread-pool barriers per layer = 84/token)
void matvec_qkv_m1(const PackedQ4K4 *Wq, const PackedQ4K4 *Wk,
                   const PackedQ4K4 *Wv_q4, const PackedQ6K8 *Wv_q6, const PackedQ6K6 *Wv_q6c,
                   int q_rows, int kv_rows, int cols,
                   const BlockA8K2 *x_q4, const BlockA8K *x_q6,
                   float *yq, float *yk, float *yv, ThreadPool &pool);
void matvec_qkv_batch(const PackedQ4K4 *Wq, const PackedQ4K4 *Wk,
                      const PackedQ4K4 *Wv_q4, const PackedQ6K8 *Wv_q6, const PackedQ6K6 *Wv_q6c,
                      int q_rows, int kv_rows, int cols, int B,
                      const BlockA8K2 *const *xs_q4, const BlockA8K *const *xs_q6,
                      float *const *yqs, float *const *yks, float *const *yvs, ThreadPool &pool);

// Layer-major batched prefill kernels (B = even count 2..16; scans each weight strip ONCE across all B/2 pairs!)
void matvec_q4k4_prefill_batch(const PackedQ4K4 *W, int rows, int cols, int B,
                               const BlockA8K2 *const *xs, float *const *ys, ThreadPool &pool);
void matvec_q6k8_prefill_batch(const PackedQ6K8 *W, int rows, int cols, int B,
                               const BlockA8K *const *xs, float *const *ys, ThreadPool &pool);
void matvec_q6k6_prefill_batch(const PackedQ6K6 *W, int rows, int cols, int B,
                               const BlockA8K *const *xs, float *const *ys, ThreadPool &pool);
void ffn_gate_up_silu_a8_prefill_batch(const PackedQ4K4 *W_gu, int rows, int cols, int B,
                                       const BlockA8K2 *const *xs,
                                       BlockA8K *const *ys_a8, BlockA8K2 *const *ys_a82, ThreadPool &pool);

// Fused Gate + Up (interleaved PackedQ4K4) -> SiLU(gate)*up -> inline BlockA8K (for Q6 Down) or BlockA8K2 (for Q4 Down)!
void ffn_gate_up_silu_a8_m1(const PackedQ4K4 *W_gu, int rows, int cols,
                            const BlockA8K2 *x, BlockA8K *y_a8, BlockA8K2 *y_a82, ThreadPool &pool);
void ffn_gate_up_silu_a8_m2(const PackedQ4K4 *W_gu, int rows, int cols,
                            const BlockA8K2 *x0, const BlockA8K2 *x1,
                            BlockA8K *y0_a8, BlockA8K *y1_a8,
                            BlockA8K2 *y0_a82, BlockA8K2 *y1_a82, ThreadPool &pool);
void ffn_gate_up_silu_a8_m3(const PackedQ4K4 *W_gu, int rows, int cols,
                            const BlockA8K2 *x0, const BlockA8K2 *x1, const BlockA8K2 *x2,
                            BlockA8K *y0_a8, BlockA8K *y1_a8, BlockA8K *y2_a8,
                            BlockA8K2 *y0_a82, BlockA8K2 *y1_a82, BlockA8K2 *y2_a82, ThreadPool &pool);
void ffn_gate_up_silu_a8_m4(const PackedQ4K4 *W_gu, int rows, int cols,
                            const BlockA8K2 *x0, const BlockA8K2 *x1, const BlockA8K2 *x2, const BlockA8K2 *x3,
                            BlockA8K *y0_a8, BlockA8K *y1_a8, BlockA8K *y2_a8, BlockA8K *y3_a8,
                            BlockA8K2 *y0_a82, BlockA8K2 *y1_a82, BlockA8K2 *y2_a82, BlockA8K2 *y3_a82, ThreadPool &pool);

// K-tiled Down Projection (Q4_K packed or Q6_K packed), M = 1..4
void matvec_q4k4_down_m1(const PackedQ4K4 *W, int rows, int cols, const BlockA8K2 *x, float *y, ThreadPool &pool);
void matvec_q4k4_down_m2(const PackedQ4K4 *W, int rows, int cols,
                         const BlockA8K2 *x0, const BlockA8K2 *x1, float *y0, float *y1, ThreadPool &pool);
void matvec_q4k4_down_m3(const PackedQ4K4 *W, int rows, int cols,
                         const BlockA8K2 *x0, const BlockA8K2 *x1, const BlockA8K2 *x2,
                         float *y0, float *y1, float *y2, ThreadPool &pool);
void matvec_q4k4_down_m4(const PackedQ4K4 *W, int rows, int cols,
                         const BlockA8K2 *x0, const BlockA8K2 *x1, const BlockA8K2 *x2, const BlockA8K2 *x3,
                         float *y0, float *y1, float *y2, float *y3, ThreadPool &pool);

void matvec_q6k8_m1(const PackedQ6K8 *W, int rows, int cols, const BlockA8K *x, float *y, ThreadPool &pool);
void matvec_q6k8_m2(const PackedQ6K8 *W, int rows, int cols,
                    const BlockA8K *x0, const BlockA8K *x1, float *y0, float *y1, ThreadPool &pool);
void matvec_q6k8_m3(const PackedQ6K8 *W, int rows, int cols,
                    const BlockA8K *x0, const BlockA8K *x1, const BlockA8K *x2,
                    float *y0, float *y1, float *y2, ThreadPool &pool);
void matvec_q6k8_m4(const PackedQ6K8 *W, int rows, int cols,
                    const BlockA8K *x0, const BlockA8K *x1, const BlockA8K *x2, const BlockA8K *x3,
                    float *y0, float *y1, float *y2, float *y3, ThreadPool &pool);

void matvec_q6k6_m1(const PackedQ6K6 *W, int rows, int cols, const BlockA8K *x, float *y, ThreadPool &pool);
void matvec_q6k6_m2(const PackedQ6K6 *W, int rows, int cols,
                    const BlockA8K *x0, const BlockA8K *x1, float *y0, float *y1, ThreadPool &pool);
void matvec_q6k6_m3(const PackedQ6K6 *W, int rows, int cols,
                    const BlockA8K *x0, const BlockA8K *x1, const BlockA8K *x2,
                    float *y0, float *y1, float *y2, ThreadPool &pool);
void matvec_q6k6_m4(const PackedQ6K6 *W, int rows, int cols,
                    const BlockA8K *x0, const BlockA8K *x1, const BlockA8K *x2, const BlockA8K *x3,
                    float *y0, float *y1, float *y2, float *y3, ThreadPool &pool);

// Fused LM head (PackedQ6K8 or compact PackedQ6K6 [vocab=130560, cols=2048]) with inline argmax / top-K
int32_t lm_head_q6k8_argmax_m1(const PackedQ6K8 *W, int vocab, int cols,
                               const BlockA8K *x, float *full_logits_opt, ThreadPool &pool);
void lm_head_q6k8_argmax_m2(const PackedQ6K8 *W, int vocab, int cols,
                            const BlockA8K *x0, const BlockA8K *x1,
                            int32_t out_ids[2], ThreadPool &pool);
void lm_head_q6k8_argmax_m3(const PackedQ6K8 *W, int vocab, int cols,
                            const BlockA8K *x0, const BlockA8K *x1, const BlockA8K *x2,
                            int32_t out_ids[3], ThreadPool &pool);
void lm_head_q6k8_argmax_m4(const PackedQ6K8 *W, int vocab, int cols,
                            const BlockA8K *x0, const BlockA8K *x1, const BlockA8K *x2, const BlockA8K *x3,
                            int32_t out_ids[4], ThreadPool &pool);
std::vector<TopCandidate> lm_head_q6k8_topk_m1(const PackedQ6K8 *W, int vocab, int cols,
                                               const BlockA8K *x, int top_k,
                                               float *full_logits_opt, ThreadPool &pool);

int32_t lm_head_q6k6_argmax_m1(const PackedQ6K6 *W, int vocab, int cols,
                               const BlockA8K *x, float *full_logits_opt, ThreadPool &pool);
void lm_head_q6k6_argmax_m2(const PackedQ6K6 *W, int vocab, int cols,
                            const BlockA8K *x0, const BlockA8K *x1,
                            int32_t out_ids[2], ThreadPool &pool);
void lm_head_q6k6_argmax_m3(const PackedQ6K6 *W, int vocab, int cols,
                            const BlockA8K *x0, const BlockA8K *x1, const BlockA8K *x2,
                            int32_t out_ids[3], ThreadPool &pool);
void lm_head_q6k6_argmax_m4(const PackedQ6K6 *W, int vocab, int cols,
                            const BlockA8K *x0, const BlockA8K *x1, const BlockA8K *x2, const BlockA8K *x3,
                            int32_t out_ids[4], ThreadPool &pool);
std::vector<TopCandidate> lm_head_q6k6_topk_m1(const PackedQ6K6 *W, int vocab, int cols,
                                               const BlockA8K *x, int top_k,
                                               float *full_logits_opt, ThreadPool &pool);

// GQA-8 causal Flash-Decoding (16 Q heads, 2 KV heads, head_dim=128, scale=1/sqrt(128))
// Supports FP32, FP16, and Q8_0 KV seamlessly for M = 1..4 tokens in one KV scan.
void gqa_attention_single(const Session &sess, int layer, int abs_pos,
                          const float *q, float *attn_out, ThreadPool &pool);
void gqa_attention_batch(const Session &sess, int layer, int abs_pos0, int M,
                         const float *const *qs, float *const *outs, ThreadPool &pool);

}  // namespace neon
}  // namespace minicpm5
