#pragma once

// Shared engine-agnostic Q4_0 / Q6_8 / RMSNorm / RoPE / Residual NEON micro-kernels.
// Reused directly from Gemma 4 E2B (src/kernels/neon/neon_kernels.hpp/.cpp) with
// zero dependency on engine-specific TensorView or Session types, and extended to M=4.

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstring>

#if defined(__aarch64__)
#include <arm_neon.h>
#endif

#include "cpu/thread_pool.hpp"
#include "kernels/scalar/dequant.hpp"

namespace quant::neon {

// Dynamic symmetric INT8 activation block for Q4_0 (32 elements, 40 B):
//   x[i] ~= scale * q[i], sum8 = 8 * sum(q[0..31]) for bias-free unsigned-nibble Q4_0 dot.
// Distinct from Q4_K's BlockA8K (which stores float sum_x); never cast between them.
struct BlockA8 {
    int8_t q[32];
    float scale;
    int32_t sum8;
};
static_assert(sizeof(BlockA8) == 40, "BlockA8 must be 40 bytes");

// Paired 80-byte Q4_0 activation block (64 elements = 2 contiguous 32-elem blocks, 16B aligned)
// for M4 activation layout ablation (LFM3_PLAN.md 5.2 A.3).
struct alignas(16) BlockA8Pair {
    int8_t q0[32];
    int8_t q1[32];
    float scale[2];
    int32_t sum8[2];
};
static_assert(sizeof(BlockA8Pair) == 80, "BlockA8Pair must be 80 bytes (16B aligned)");

// Packed 4-row Q4_0 panel (72 bytes per 4 rows x 32 elems, raw unsigned nibbles [0..15]).
struct PackedQ4_4 {
    uint16_t d[4];
    uint8_t w[4][16];
};
static_assert(sizeof(PackedQ4_4) == 72, "PackedQ4_4 must be 72 bytes");

// 64-byte-aligned Q4_0 super-panel: 4 rows x 256 inputs (8 blocks of 32) = 576 B.
// Separates 64 B of FP16 scales (1 cache line) from 512 B of 64B-aligned packed nibbles (8 cache lines).
struct alignas(64) PackedQ4Super8 {
    uint16_t d[8][4];      //  64 B (1 cache line)
    uint8_t w[8][4][16];   // 512 B (8 cache lines, each block's 4 rows are 64B aligned)
};
static_assert(sizeof(PackedQ4Super8) == 576, "PackedQ4Super8 must be 576 bytes");
static_assert(alignof(PackedQ4Super8) == 64, "PackedQ4Super8 must be 64-byte aligned");

// Packed 4-row Q6<8> panel from Gemma 4 (1096 bytes per 4 rows x 256 elems, signed int8 [-32..31]).
struct PackedQ6_8 {
    uint16_t d[4];
    int8_t scales[8][4][2];
    int8_t w[8][4][32];
};
static_assert(sizeof(PackedQ6_8) == 1096, "PackedQ6_8 must be 1096 bytes");

#if defined(__aarch64__)

struct I8Pair {
    int8x16_t lo;
    int8x16_t hi;
};

static inline I8Pair load_i8_pair(const int8_t *p) {
    return {vld1q_s8(p), vld1q_s8(p + 16)};
}

static inline I8Pair load_q4_u(const uint8_t *w) {
    uint8x16_t u = vld1q_u8(w);
    return {
        vreinterpretq_s8_u8(vandq_u8(u, vdupq_n_u8(0x0Fu))),
        vreinterpretq_s8_u8(vshrq_n_u8(u, 4)),
    };
}

static inline I8Pair load_q4_raw(const uint8_t *qs) {
    uint8x16_t u = vld1q_u8(qs);
    uint8x16_t mask = vdupq_n_u8(0x0Fu);
    int8x16_t bias = vdupq_n_s8(8);
    int8x16_t lo = vsubq_s8(vreinterpretq_s8_u8(vandq_u8(u, mask)), bias);
    int8x16_t hi = vsubq_s8(vreinterpretq_s8_u8(vshrq_n_u8(u, 4)), bias);
    return {lo, hi};
}

static inline int16x8_t dot16_s8_q4(int8x16_t a, int8x16_t b) {
    return vmlal_high_s8(vmull_s8(vget_low_s8(a), vget_low_s8(b)), a, b);
}

static inline int32x4_t dot32_q4(I8Pair w, I8Pair x) {
    int16x8_t acc = vmull_s8(vget_low_s8(w.lo), vget_low_s8(x.lo));
    acc = vmlal_high_s8(acc, w.lo, x.lo);
    acc = vmlal_s8(acc, vget_low_s8(w.hi), vget_low_s8(x.hi));
    acc = vmlal_high_s8(acc, w.hi, x.hi);
    return vpaddlq_s16(acc);
}

static inline int32x4_t dot32_q6(I8Pair w, I8Pair x, const int8_t *s) {
    int16x8_t p = vpaddq_s16(dot16_s8_q4(w.lo, x.lo), dot16_s8_q4(w.hi, x.hi));
    return vmlal_high_n_s16(vmull_n_s16(vget_low_s16(p), s[0]), p, s[1]);
}

static inline float32x4_t load_fp16x4(const uint16_t *p) {
    return vcvt_f32_f16(vreinterpret_f16_u16(vld1_u16(p)));
}

// Fast accurate NEON expf(x) for x in [-87, 88] (< 2e-7 relative error)
static inline float32x4_t neon_exp_f32(float32x4_t x) {
    const float32x4_t lo = vdupq_n_f32(-87.33654475f);
    const float32x4_t hi = vdupq_n_f32(88.72283905f);
    x = vmaxq_f32(vminq_f32(x, hi), lo);
    const float32x4_t log2e = vdupq_n_f32(1.4426950408889634f);
    const float32x4_t ln2_hi = vdupq_n_f32(0.693359375f);
    const float32x4_t ln2_lo = vdupq_n_f32(-2.12194440e-4f);
    float32x4_t fx = vrndnq_f32(vmulq_f32(x, log2e));
    float32x4_t r = vfmsq_f32(vfmsq_f32(x, fx, ln2_hi), fx, ln2_lo);
    float32x4_t p = vdupq_n_f32(1.9875691500e-4f);
    p = vfmaq_f32(vdupq_n_f32(1.3981999507e-3f), p, r);
    p = vfmaq_f32(vdupq_n_f32(8.3334519073e-3f), p, r);
    p = vfmaq_f32(vdupq_n_f32(4.1665795894e-2f), p, r);
    p = vfmaq_f32(vdupq_n_f32(1.6666665459e-1f), p, r);
    p = vfmaq_f32(vdupq_n_f32(5.0000001201e-1f), p, r);
    p = vfmaq_f32(r, vmulq_f32(r, r), p);
    p = vaddq_f32(p, vdupq_n_f32(1.0f));
    int32x4_t emm0 = vaddq_s32(vcvtq_s32_f32(fx), vdupq_n_s32(127));
    float32x4_t pow2n = vreinterpretq_f32_s32(vshlq_n_s32(emm0, 23));
    return vmulq_f32(p, pow2n);
}

// Dynamic per-32-element symmetric A8 quantization for Q4_0 (verbatim from Gemma 4 E2B).
static inline void quantize_a8_neon(const float *x, BlockA8 *out, size_t k) {
    const size_t nb = k / 32;
    for (size_t b = 0; b < nb; ++b) {
        const float *xb = x + b * 32;
        float32x4_t v0 = vld1q_f32(xb + 0);
        float32x4_t v1 = vld1q_f32(xb + 4);
        float32x4_t v2 = vld1q_f32(xb + 8);
        float32x4_t v3 = vld1q_f32(xb + 12);
        float32x4_t v4 = vld1q_f32(xb + 16);
        float32x4_t v5 = vld1q_f32(xb + 20);
        float32x4_t v6 = vld1q_f32(xb + 24);
        float32x4_t v7 = vld1q_f32(xb + 28);

        float32x4_t m0 = vmaxq_f32(vmaxq_f32(vabsq_f32(v0), vabsq_f32(v1)),
                                   vmaxq_f32(vabsq_f32(v2), vabsq_f32(v3)));
        float32x4_t m1 = vmaxq_f32(vmaxq_f32(vabsq_f32(v4), vabsq_f32(v5)),
                                   vmaxq_f32(vabsq_f32(v6), vabsq_f32(v7)));
        float amax = vmaxvq_f32(vmaxq_f32(m0, m1));
        if (amax == 0.0f) {
            out[b].scale = 0.0f;
            out[b].sum8 = 0;
            std::memset(out[b].q, 0, 32);
            continue;
        }
        const float scale = amax / 127.0f;
        const float inv = 127.0f / amax;
        out[b].scale = scale;

        auto q16 = [&](float32x4_t a, float32x4_t c, float32x4_t d, float32x4_t e) -> int8x16_t {
            int16x4_t s0 = vqmovn_s32(vcvtnq_s32_f32(vmulq_n_f32(a, inv)));
            int16x4_t s1 = vqmovn_s32(vcvtnq_s32_f32(vmulq_n_f32(c, inv)));
            int16x4_t s2 = vqmovn_s32(vcvtnq_s32_f32(vmulq_n_f32(d, inv)));
            int16x4_t s3 = vqmovn_s32(vcvtnq_s32_f32(vmulq_n_f32(e, inv)));
            int8x8_t lo = vqmovn_s16(vcombine_s16(s0, s1));
            int8x8_t hi = vqmovn_s16(vcombine_s16(s2, s3));
            int8x16_t res = vcombine_s8(lo, hi);
            return vmaxq_s8(res, vdupq_n_s8(-127));
        };
        int8x16_t ql = q16(v0, v1, v2, v3);
        int8x16_t qh = q16(v4, v5, v6, v7);
        vst1q_s8(out[b].q + 0, ql);
        vst1q_s8(out[b].q + 16, qh);
        int16x8_t sum16 = vaddq_s16(vpaddlq_s8(ql), vpaddlq_s8(qh));
        out[b].sum8 = int32_t(vaddlvq_s16(sum16)) * 8;
    }
}

static inline void quantize_a8_pair_neon(const float *x, BlockA8Pair *out, size_t k) {
    const size_t np = k / 64;
    for (size_t p = 0; p < np; ++p) {
        const float *xp = x + p * 64;
        for (int half = 0; half < 2; ++half) {
            const float *xb = xp + half * 32;
            int8_t *qd = (half == 0) ? out[p].q0 : out[p].q1;
            float32x4_t v0 = vld1q_f32(xb + 0), v1 = vld1q_f32(xb + 4);
            float32x4_t v2 = vld1q_f32(xb + 8), v3 = vld1q_f32(xb + 12);
            float32x4_t v4 = vld1q_f32(xb + 16), v5 = vld1q_f32(xb + 20);
            float32x4_t v6 = vld1q_f32(xb + 24), v7 = vld1q_f32(xb + 28);
            float32x4_t m0 = vmaxq_f32(vmaxq_f32(vabsq_f32(v0), vabsq_f32(v1)),
                                       vmaxq_f32(vabsq_f32(v2), vabsq_f32(v3)));
            float32x4_t m1 = vmaxq_f32(vmaxq_f32(vabsq_f32(v4), vabsq_f32(v5)),
                                       vmaxq_f32(vabsq_f32(v6), vabsq_f32(v7)));
            float amax = vmaxvq_f32(vmaxq_f32(m0, m1));
            if (amax == 0.0f) {
                out[p].scale[half] = 0.0f;
                out[p].sum8[half] = 0;
                std::memset(qd, 0, 32);
                continue;
            }
            out[p].scale[half] = amax / 127.0f;
            const float inv = 127.0f / amax;
            auto q16 = [&](float32x4_t a, float32x4_t c, float32x4_t d, float32x4_t e) -> int8x16_t {
                int16x4_t s0 = vqmovn_s32(vcvtnq_s32_f32(vmulq_n_f32(a, inv)));
                int16x4_t s1 = vqmovn_s32(vcvtnq_s32_f32(vmulq_n_f32(c, inv)));
                int16x4_t s2 = vqmovn_s32(vcvtnq_s32_f32(vmulq_n_f32(d, inv)));
                int16x4_t s3 = vqmovn_s32(vcvtnq_s32_f32(vmulq_n_f32(e, inv)));
                return vmaxq_s8(vcombine_s8(vqmovn_s16(vcombine_s16(s0, s1)),
                                            vqmovn_s16(vcombine_s16(s2, s3))), vdupq_n_s8(-127));
            };
            int8x16_t ql = q16(v0, v1, v2, v3);
            int8x16_t qh = q16(v4, v5, v6, v7);
            vst1q_s8(qd + 0, ql);
            vst1q_s8(qd + 16, qh);
            int16x8_t sum16 = vaddq_s16(vpaddlq_s8(ql), vpaddlq_s8(qh));
            out[p].sum8[half] = int32_t(vaddlvq_s16(sum16)) * 8;
        }
    }
}

static inline void rms_norm_f32_neon(const float *x, const float *w, float *y, int n, float eps) {
    float32x4_t s0 = vdupq_n_f32(0.0f);
    float32x4_t s1 = vdupq_n_f32(0.0f);
    int i = 0;
    for (; i + 8 <= n; i += 8) {
        float32x4_t a = vld1q_f32(x + i);
        float32x4_t b = vld1q_f32(x + i + 4);
        s0 = vfmaq_f32(s0, a, a);
        s1 = vfmaq_f32(s1, b, b);
    }
    float ss = vaddvq_f32(vaddq_f32(s0, s1));
    for (; i < n; ++i) ss += x[i] * x[i];
    float inv = 1.0f / std::sqrt(ss / float(n) + eps);
    float32x4_t vinv = vdupq_n_f32(inv);
    i = 0;
    if (w) {
        for (; i + 8 <= n; i += 8) {
            float32x4_t a = vmulq_f32(vmulq_f32(vld1q_f32(x + i), vinv), vld1q_f32(w + i));
            float32x4_t b = vmulq_f32(vmulq_f32(vld1q_f32(x + i + 4), vinv), vld1q_f32(w + i + 4));
            vst1q_f32(y + i, a);
            vst1q_f32(y + i + 4, b);
        }
        for (; i < n; ++i) y[i] = x[i] * inv * w[i];
    } else {
        for (; i + 8 <= n; i += 8) {
            vst1q_f32(y + i, vmulq_f32(vld1q_f32(x + i), vinv));
            vst1q_f32(y + i + 4, vmulq_f32(vld1q_f32(x + i + 4), vinv));
        }
        for (; i < n; ++i) y[i] = x[i] * inv;
    }
}

// Fused post-operator/post-FFN sandwich norm + residual add: x[i] += rms_norm(op_out, w)[i]
static inline void residual_add_rmsnorm_f32_neon(float *x, const float *op_out, const float *w, int n, float eps) {
    float32x4_t s0 = vdupq_n_f32(0.0f);
    float32x4_t s1 = vdupq_n_f32(0.0f);
    int i = 0;
    for (; i + 8 <= n; i += 8) {
        float32x4_t a = vld1q_f32(op_out + i);
        float32x4_t b = vld1q_f32(op_out + i + 4);
        s0 = vfmaq_f32(s0, a, a);
        s1 = vfmaq_f32(s1, b, b);
    }
    float ss = vaddvq_f32(vaddq_f32(s0, s1));
    for (; i < n; ++i) ss += op_out[i] * op_out[i];
    float inv = 1.0f / std::sqrt(ss / float(n) + eps);
    float32x4_t vinv = vdupq_n_f32(inv);
    i = 0;
    for (; i + 8 <= n; i += 8) {
        float32x4_t na = vmulq_f32(vmulq_f32(vld1q_f32(op_out + i), vinv), vld1q_f32(w + i));
        float32x4_t nb = vmulq_f32(vmulq_f32(vld1q_f32(op_out + i + 4), vinv), vld1q_f32(w + i + 4));
        vst1q_f32(x + i, vaddq_f32(vld1q_f32(x + i), na));
        vst1q_f32(x + i + 4, vaddq_f32(vld1q_f32(x + i + 4), nb));
    }
    for (; i < n; ++i) x[i] += op_out[i] * inv * w[i];
}

// Half-split RoPE (pairs j and j + head_dim/2), supports partial rotation (rot_pairs=32 or 64).
static inline void apply_rope_head_neon(float *vec, int head_dim, int rot_pairs,
                                        const float *cos_t, const float *sin_t) {
    const int half = head_dim / 2;
    int j = 0;
    for (; j + 4 <= rot_pairs; j += 4) {
        float32x4_t x1 = vld1q_f32(vec + j);
        float32x4_t x2 = vld1q_f32(vec + j + half);
        float32x4_t c = vld1q_f32(cos_t + j);
        float32x4_t s = vld1q_f32(sin_t + j);
        float32x4_t y1 = vfmsq_f32(vmulq_f32(x1, c), x2, s);
        float32x4_t y2 = vfmaq_f32(vmulq_f32(x2, c), x1, s);
        vst1q_f32(vec + j, y1);
        vst1q_f32(vec + j + half, y2);
    }
    for (; j < rot_pairs; ++j) {
        float x1 = vec[j], x2 = vec[j + half];
        vec[j] = x1 * cos_t[j] - x2 * sin_t[j];
        vec[j + half] = x2 * cos_t[j] + x1 * sin_t[j];
    }
}

static inline void residual_add_f32_neon(float *x, const float *r, int n) {
    int i = 0;
    for (; i + 8 <= n; i += 8) {
        vst1q_f32(x + i, vaddq_f32(vld1q_f32(x + i), vld1q_f32(r + i)));
        vst1q_f32(x + i + 4, vaddq_f32(vld1q_f32(x + i + 4), vld1q_f32(r + i + 4)));
    }
    for (; i < n; ++i) x[i] += r[i];
}

// Gemma 4 raw GGUF Q4_0 4-row micro-kernel against M BlockA8 inputs.
template <int M>
static inline void kernel_q4_raw_4rows(const uint8_t *r0, const uint8_t *r1,
                                       const uint8_t *r2, const uint8_t *r3,
                                       int nb, const BlockA8 *const x[M],
                                       float32x4_t out[M]) {
    float32x4_t acc[M];
    for (int m = 0; m < M; ++m) acc[m] = vdupq_n_f32(0.0f);

    const uint8_t *ptrs[4] = {r0, r1, r2, r3};
    for (int b = 0; b < nb; ++b) {
        const size_t boff = size_t(b) * 18;
        if (b + 4 < nb) {
            __builtin_prefetch(r0 + boff + 72, 0, 0);
            __builtin_prefetch(r1 + boff + 72, 0, 0);
            __builtin_prefetch(r2 + boff + 72, 0, 0);
            __builtin_prefetch(r3 + boff + 72, 0, 0);
        }
        uint16_t d4[4] = {
            e2b::scalar::read_u16_le(r0 + boff),
            e2b::scalar::read_u16_le(r1 + boff),
            e2b::scalar::read_u16_le(r2 + boff),
            e2b::scalar::read_u16_le(r3 + boff),
        };
        float32x4_t d = load_fp16x4(d4);

        I8Pair vx[M];
        for (int m = 0; m < M; ++m) vx[m] = load_i8_pair(x[m][b].q);

        int32x4_t partial[M][4];
        for (int r = 0; r < 4; ++r) {
            I8Pair w = load_q4_raw(ptrs[r] + boff + 2);
            for (int m = 0; m < M; ++m) {
                partial[m][r] = dot32_q4(w, vx[m]);
            }
        }
        for (int m = 0; m < M; ++m) {
            auto p = partial[m];
            int32x4_t sum = vpaddq_s32(vpaddq_s32(p[0], p[1]), vpaddq_s32(p[2], p[3]));
            float32x4_t sc = vmulq_n_f32(d, x[m][b].scale);
            acc[m] = vfmaq_f32(acc[m], vcvtq_f32_s32(sum), sc);
        }
    }
    for (int m = 0; m < M; ++m) out[m] = acc[m];
}

// P2 Cortex-A53 Software-Pipelined 16B-Aligned BlockA8Pair M=1 Super8 Kernel.
// Overlaps every block's horizontal reduction + FP32 scale/FMLA with the NEXT block's loads & unpack,
// eliminating the 25-cycle serial tail stall while preserving exact left-to-right FP32 summation order.
// Touches only caller-saved NEON regs (v1..v7, v16..v31) -> zero callee-saved spills; pf=0 (8.26 GB/s on UNO Q).
static inline void kernel_q4_super8_accum_pair_m1(const PackedQ4Super8 *__restrict__ sp, int n_sp,
                                                  const BlockA8Pair *__restrict__ xp,
                                                  float32x4_t &acc) {
    if (n_sp <= 0) return;
    const uint8_t *p_sp = reinterpret_cast<const uint8_t *>(sp);
    const uint8_t *p_xp = reinterpret_cast<const uint8_t *>(xp);
    int64_t cnt = n_sp;
    asm volatile(
        "movi   v1.16b, #15                         \n"
        "mov    x9, %[sp]                           \n"
        "add    x10, %[sp], #64                     \n"
        "ldr    q24, [x9], #16                      \n"
        "ldp    q2, q3, [x10]                       \n"
        "ldp    q4, q5, [x10, #32]                  \n"
        "ldp    q18, q19, [%[xp]]                   \n"
        "ldp    d26, d27, [%[xp], #64]              \n"
        "fcvtl2 v25.4s, v24.8h                      \n"
        "fcvtl  v24.4s, v24.4h                      \n"
        "and    v6.16b, v2.16b, v1.16b              \n"
        "and    v7.16b, v3.16b, v1.16b              \n"
        "and    v16.16b, v4.16b, v1.16b             \n"
        "and    v17.16b, v5.16b, v1.16b             \n"
        "fmul   v24.4s, v24.4s, v26.s[0]            \n"
        "ushr   v2.16b, v2.16b, #4                  \n"
        "ushr   v3.16b, v3.16b, #4                  \n"
        "fmul   v25.4s, v25.4s, v26.s[1]            \n"
        "ushr   v4.16b, v4.16b, #4                  \n"
        "ushr   v5.16b, v5.16b, #4                  \n"
        "smull  v20.8h, v6.8b, v18.8b               \n"
        "smull  v21.8h, v7.8b, v18.8b               \n"
        "smull  v22.8h, v16.8b, v18.8b              \n"
        "smull  v23.8h, v17.8b, v18.8b              \n"
        "smlal2 v20.8h, v6.16b, v18.16b             \n"
        "smlal2 v21.8h, v7.16b, v18.16b             \n"
        "smlal2 v22.8h, v16.16b, v18.16b            \n"
        "smlal2 v23.8h, v17.16b, v18.16b            \n"
        "smlal  v20.8h, v2.8b, v19.8b               \n"
        "smlal  v21.8h, v3.8b, v19.8b               \n"
        "smlal  v22.8h, v4.8b, v19.8b               \n"
        "smlal  v23.8h, v5.8b, v19.8b               \n"
        "smlal2 v20.8h, v2.16b, v19.16b             \n"
        "smlal2 v21.8h, v3.16b, v19.16b             \n"
        "smlal2 v22.8h, v4.16b, v19.16b             \n"
        "smlal2 v23.8h, v5.16b, v19.16b             \n"
        "mov    w11, #4                             \n"
        "2:                                         \n"
        "ldp    q2, q3, [x10, #64]                  \n"
        "addp   v28.8h, v20.8h, v21.8h              \n"
        "ldp    q4, q5, [x10, #96]                  \n"
        "addp   v29.8h, v22.8h, v23.8h              \n"
        "ldp    q18, q19, [%[xp], #32]              \n"
        "dup    v30.4s, v27.s[0]                    \n"
        "add    x10, x10, #128                      \n"
        "addp   v28.8h, v28.8h, v29.8h              \n"
        "and    v6.16b, v2.16b, v1.16b              \n"
        "and    v7.16b, v3.16b, v1.16b              \n"
        "saddlp v28.4s, v28.8h                      \n"
        "and    v16.16b, v4.16b, v1.16b             \n"
        "and    v17.16b, v5.16b, v1.16b             \n"
        "sub    v28.4s, v28.4s, v30.4s              \n"
        "ushr   v2.16b, v2.16b, #4                  \n"
        "ushr   v3.16b, v3.16b, #4                  \n"
        "scvtf  v28.4s, v28.4s                      \n"
        "ushr   v4.16b, v4.16b, #4                  \n"
        "ushr   v5.16b, v5.16b, #4                  \n"
        "fmla   %[acc].4s, v28.4s, v24.4s           \n"
        "smull  v20.8h, v6.8b, v18.8b               \n"
        "smull  v21.8h, v7.8b, v18.8b               \n"
        "smull  v22.8h, v16.8b, v18.8b              \n"
        "smull  v23.8h, v17.8b, v18.8b              \n"
        "smlal2 v20.8h, v6.16b, v18.16b             \n"
        "smlal2 v21.8h, v7.16b, v18.16b             \n"
        "smlal2 v22.8h, v16.16b, v18.16b            \n"
        "smlal2 v23.8h, v17.16b, v18.16b            \n"
        "smlal  v20.8h, v2.8b, v19.8b               \n"
        "smlal  v21.8h, v3.8b, v19.8b               \n"
        "smlal  v22.8h, v4.8b, v19.8b               \n"
        "smlal  v23.8h, v5.8b, v19.8b               \n"
        "smlal2 v20.8h, v2.16b, v19.16b             \n"
        "smlal2 v21.8h, v3.16b, v19.16b             \n"
        "smlal2 v22.8h, v4.16b, v19.16b             \n"
        "smlal2 v23.8h, v5.16b, v19.16b             \n"
        "add    %[xp], %[xp], #80                   \n"
        "subs   w11, w11, #1                        \n"
        "b.ne   3f                                  \n"
        "add    %[sp], %[sp], #576                  \n"
        "subs   %[cnt], %[cnt], #1                  \n"
        "b.eq   4f                                  \n"
        "mov    x9, %[sp]                           \n"
        "add    x10, %[sp], #64                     \n"
        "mov    w11, #4                             \n"
        "3:                                         \n"
        "ldr    q24, [x9], #16                      \n"
        "addp   v28.8h, v20.8h, v21.8h              \n"
        "ldp    q2, q3, [x10]                       \n"
        "addp   v29.8h, v22.8h, v23.8h              \n"
        "ldp    q4, q5, [x10, #32]                  \n"
        "dup    v31.4s, v27.s[1]                    \n"
        "ldp    q18, q19, [%[xp]]                   \n"
        "addp   v28.8h, v28.8h, v29.8h              \n"
        "ldp    d26, d27, [%[xp], #64]              \n"
        "saddlp v28.4s, v28.8h                      \n"
        "and    v6.16b, v2.16b, v1.16b              \n"
        "and    v7.16b, v3.16b, v1.16b              \n"
        "sub    v28.4s, v28.4s, v31.4s              \n"
        "and    v16.16b, v4.16b, v1.16b             \n"
        "and    v17.16b, v5.16b, v1.16b             \n"
        "scvtf  v28.4s, v28.4s                      \n"
        "ushr   v2.16b, v2.16b, #4                  \n"
        "ushr   v3.16b, v3.16b, #4                  \n"
        "fmla   %[acc].4s, v28.4s, v25.4s           \n"
        "fcvtl2 v25.4s, v24.8h                      \n"
        "fcvtl  v24.4s, v24.4h                      \n"
        "ushr   v4.16b, v4.16b, #4                  \n"
        "ushr   v5.16b, v5.16b, #4                  \n"
        "fmul   v24.4s, v24.4s, v26.s[0]            \n"
        "fmul   v25.4s, v25.4s, v26.s[1]            \n"
        "smull  v20.8h, v6.8b, v18.8b               \n"
        "smull  v21.8h, v7.8b, v18.8b               \n"
        "smull  v22.8h, v16.8b, v18.8b              \n"
        "smull  v23.8h, v17.8b, v18.8b              \n"
        "smlal2 v20.8h, v6.16b, v18.16b             \n"
        "smlal2 v21.8h, v7.16b, v18.16b             \n"
        "smlal2 v22.8h, v16.16b, v18.16b            \n"
        "smlal2 v23.8h, v17.16b, v18.16b            \n"
        "smlal  v20.8h, v2.8b, v19.8b               \n"
        "smlal  v21.8h, v3.8b, v19.8b               \n"
        "smlal  v22.8h, v4.8b, v19.8b               \n"
        "smlal  v23.8h, v5.8b, v19.8b               \n"
        "smlal2 v20.8h, v2.16b, v19.16b             \n"
        "smlal2 v21.8h, v3.16b, v19.16b             \n"
        "smlal2 v22.8h, v4.16b, v19.16b             \n"
        "smlal2 v23.8h, v5.16b, v19.16b             \n"
        "b      2b                                  \n"
        "4:                                         \n"
        "dup    v31.4s, v27.s[1]                    \n"
        "addp   v28.8h, v20.8h, v21.8h              \n"
        "addp   v29.8h, v22.8h, v23.8h              \n"
        "addp   v28.8h, v28.8h, v29.8h              \n"
        "saddlp v28.4s, v28.8h                      \n"
        "sub    v28.4s, v28.4s, v31.4s              \n"
        "scvtf  v28.4s, v28.4s                      \n"
        "fmla   %[acc].4s, v28.4s, v25.4s           \n"
        : [acc] "+w"(acc), [sp] "+r"(p_sp), [xp] "+r"(p_xp), [cnt] "+r"(cnt)
        :
        : "x9", "x10", "w11", "cc", "memory",
          "v1", "v2", "v3", "v4", "v5", "v6", "v7",
          "v16", "v17", "v18", "v19", "v20", "v21", "v22", "v23",
          "v24", "v25", "v26", "v27", "v28", "v29", "v30", "v31"
    );
}

// Gemma 4 v3 Cortex-A53 Hand-Scheduled 64B-Aligned Q4Super8 Micro-Kernels (M=1, 2, 3, 4).
// Parameterized by PrefetchPanels (0, 1, 2, 4); default = 0 (UNO Q Kryo-V2/A53 winner: +25% vs pf=1).
template <int M, int PrefetchPanels = 0>
static inline void kernel_q4_super8_accum(const PackedQ4Super8 *__restrict__ sp, int n_sp,
                                          const BlockA8 *const x[M],
                                          float32x4_t acc[M]) {
    const uint8x16_t mask0f = vdupq_n_u8(0x0Fu);

    if constexpr (M == 1) {
        const BlockA8 *__restrict__ x0 = x[0];
        float32x4_t a0 = acc[0];
        const PackedQ4Super8 *__restrict__ end = sp + n_sp;
        for (const PackedQ4Super8 *__restrict__ cur = sp; cur < end; ++cur, x0 += 8) {
            if constexpr (PrefetchPanels > 0) {
                const char *pf = reinterpret_cast<const char *>(cur + PrefetchPanels);
                __builtin_prefetch(pf + 0, 0, 0);
                __builtin_prefetch(pf + 64, 0, 0);
                __builtin_prefetch(pf + 192, 0, 0);
                __builtin_prefetch(pf + 320, 0, 0);
                __builtin_prefetch(pf + 448, 0, 0);
            }

            for (int b = 0; b < 8; ++b) {
                const BlockA8 &xb = x0[b];
                const uint8_t *__restrict__ wb = cur->w[b][0];
                uint8x16_t u0 = vld1q_u8(wb + 0);
                uint8x16_t u1 = vld1q_u8(wb + 16);
                uint8x16_t u2 = vld1q_u8(wb + 32);
                uint8x16_t u3 = vld1q_u8(wb + 48);

                float32x4_t sc0 = vmulq_n_f32(load_fp16x4(cur->d[b]), xb.scale);
                int8x16_t xlo = vld1q_s8(xb.q);
                int8x16_t xhi = vld1q_s8(xb.q + 16);
                int8x8_t xlo_l = vget_low_s8(xlo);
                int8x8_t xhi_l = vget_low_s8(xhi);

                int8x16_t l0 = vreinterpretq_s8_u8(vandq_u8(u0, mask0f));
                int8x16_t l1 = vreinterpretq_s8_u8(vandq_u8(u1, mask0f));
                int8x16_t l2 = vreinterpretq_s8_u8(vandq_u8(u2, mask0f));
                int8x16_t l3 = vreinterpretq_s8_u8(vandq_u8(u3, mask0f));

                int16x8_t p0 = vmull_s8(vget_low_s8(l0), xlo_l);
                int16x8_t p1 = vmull_s8(vget_low_s8(l1), xlo_l);
                int16x8_t p2 = vmull_s8(vget_low_s8(l2), xlo_l);
                int16x8_t p3 = vmull_s8(vget_low_s8(l3), xlo_l);

                int8x16_t h0 = vreinterpretq_s8_u8(vshrq_n_u8(u0, 4));
                int8x16_t h1 = vreinterpretq_s8_u8(vshrq_n_u8(u1, 4));
                int8x16_t h2 = vreinterpretq_s8_u8(vshrq_n_u8(u2, 4));
                int8x16_t h3 = vreinterpretq_s8_u8(vshrq_n_u8(u3, 4));

                p0 = vmlal_high_s8(p0, l0, xlo);
                p1 = vmlal_high_s8(p1, l1, xlo);
                p2 = vmlal_high_s8(p2, l2, xlo);
                p3 = vmlal_high_s8(p3, l3, xlo);

                p0 = vmlal_s8(p0, vget_low_s8(h0), xhi_l);
                p1 = vmlal_s8(p1, vget_low_s8(h1), xhi_l);
                p2 = vmlal_s8(p2, vget_low_s8(h2), xhi_l);
                p3 = vmlal_s8(p3, vget_low_s8(h3), xhi_l);

                p0 = vmlal_high_s8(p0, h0, xhi);
                p1 = vmlal_high_s8(p1, h1, xhi);
                p2 = vmlal_high_s8(p2, h2, xhi);
                p3 = vmlal_high_s8(p3, h3, xhi);

                // Bound before widening: 4 lanes x 4 products x 15 x 128 = 30720 <= 32767.
                int32x4_t sum = vpaddlq_s16(vpaddq_s16(vpaddq_s16(p0, p1), vpaddq_s16(p2, p3)));
                sum = vsubq_s32(sum, vdupq_n_s32(xb.sum8));
                a0 = vfmaq_f32(a0, vcvtq_f32_s32(sum), sc0);
            }
        }
        acc[0] = a0;
        return;
    }

    if constexpr (M == 2) {
        const BlockA8 *__restrict__ x0 = x[0];
        const BlockA8 *__restrict__ x1 = x[1];
        float32x4_t a0 = acc[0];
        float32x4_t a1 = acc[1];
        const PackedQ4Super8 *__restrict__ end = sp + n_sp;
        for (const PackedQ4Super8 *__restrict__ cur = sp; cur < end; ++cur, x0 += 8, x1 += 8) {
            if constexpr (PrefetchPanels > 0) __builtin_prefetch(cur + PrefetchPanels, 0, 0);

            for (int b = 0; b < 8; ++b) {
                const BlockA8 &xb0 = x0[b];
                const BlockA8 &xb1 = x1[b];
                const uint8_t *__restrict__ wb = cur->w[b][0];
                if constexpr (PrefetchPanels > 0) __builtin_prefetch(wb + 320, 0, 0);
                uint8x16_t u0 = vld1q_u8(wb + 0);
                uint8x16_t u1 = vld1q_u8(wb + 16);
                uint8x16_t u2 = vld1q_u8(wb + 32);
                uint8x16_t u3 = vld1q_u8(wb + 48);

                int8x16_t x0lo = vld1q_s8(xb0.q);
                int8x16_t x1lo = vld1q_s8(xb1.q);
                int8x8_t x0lo_l = vget_low_s8(x0lo);
                int8x8_t x1lo_l = vget_low_s8(x1lo);

                int8x16_t l0 = vreinterpretq_s8_u8(vandq_u8(u0, mask0f));
                int8x16_t l1 = vreinterpretq_s8_u8(vandq_u8(u1, mask0f));
                int8x16_t l2 = vreinterpretq_s8_u8(vandq_u8(u2, mask0f));
                int8x16_t l3 = vreinterpretq_s8_u8(vandq_u8(u3, mask0f));

                int16x8_t p0 = vmull_s8(vget_low_s8(l0), x0lo_l);
                int16x8_t q0 = vmull_s8(vget_low_s8(l0), x1lo_l);
                int16x8_t p1 = vmull_s8(vget_low_s8(l1), x0lo_l);
                int16x8_t q1 = vmull_s8(vget_low_s8(l1), x1lo_l);
                int16x8_t p2 = vmull_s8(vget_low_s8(l2), x0lo_l);
                int16x8_t q2 = vmull_s8(vget_low_s8(l2), x1lo_l);
                int16x8_t p3 = vmull_s8(vget_low_s8(l3), x0lo_l);
                int16x8_t q3 = vmull_s8(vget_low_s8(l3), x1lo_l);

                p0 = vmlal_high_s8(p0, l0, x0lo);
                q0 = vmlal_high_s8(q0, l0, x1lo);
                p1 = vmlal_high_s8(p1, l1, x0lo);
                q1 = vmlal_high_s8(q1, l1, x1lo);
                p2 = vmlal_high_s8(p2, l2, x0lo);
                q2 = vmlal_high_s8(q2, l2, x1lo);
                p3 = vmlal_high_s8(p3, l3, x0lo);
                q3 = vmlal_high_s8(q3, l3, x1lo);

                int8x16_t h0 = vreinterpretq_s8_u8(vshrq_n_u8(u0, 4));
                int8x16_t h1 = vreinterpretq_s8_u8(vshrq_n_u8(u1, 4));
                int8x16_t h2 = vreinterpretq_s8_u8(vshrq_n_u8(u2, 4));
                int8x16_t h3 = vreinterpretq_s8_u8(vshrq_n_u8(u3, 4));
                int8x16_t x0hi = vld1q_s8(xb0.q + 16);
                int8x16_t x1hi = vld1q_s8(xb1.q + 16);
                int8x8_t x0hi_l = vget_low_s8(x0hi);
                int8x8_t x1hi_l = vget_low_s8(x1hi);

                float32x4_t d = load_fp16x4(cur->d[b]);

                p0 = vmlal_s8(p0, vget_low_s8(h0), x0hi_l);
                q0 = vmlal_s8(q0, vget_low_s8(h0), x1hi_l);
                p1 = vmlal_s8(p1, vget_low_s8(h1), x0hi_l);
                q1 = vmlal_s8(q1, vget_low_s8(h1), x1hi_l);
                p2 = vmlal_s8(p2, vget_low_s8(h2), x0hi_l);
                q2 = vmlal_s8(q2, vget_low_s8(h2), x1hi_l);
                p3 = vmlal_s8(p3, vget_low_s8(h3), x0hi_l);
                q3 = vmlal_s8(q3, vget_low_s8(h3), x1hi_l);

                p0 = vmlal_high_s8(p0, h0, x0hi);
                q0 = vmlal_high_s8(q0, h0, x1hi);
                p1 = vmlal_high_s8(p1, h1, x0hi);
                q1 = vmlal_high_s8(q1, h1, x1hi);
                p2 = vmlal_high_s8(p2, h2, x0hi);
                q2 = vmlal_high_s8(q2, h2, x1hi);
                p3 = vmlal_high_s8(p3, h3, x0hi);
                q3 = vmlal_high_s8(q3, h3, x1hi);

                int16x8_t r0a = vpaddq_s16(p0, p1);
                int16x8_t r1a = vpaddq_s16(q0, q1);
                int16x8_t r0b = vpaddq_s16(p2, p3);
                int16x8_t r1b = vpaddq_s16(q2, q3);

                float32x4_t sc0 = vmulq_n_f32(d, xb0.scale);
                float32x4_t sc1 = vmulq_n_f32(d, xb1.scale);

                int32x4_t s0 = vsubq_s32(vpaddlq_s16(vpaddq_s16(r0a, r0b)), vdupq_n_s32(xb0.sum8));
                int32x4_t s1 = vsubq_s32(vpaddlq_s16(vpaddq_s16(r1a, r1b)), vdupq_n_s32(xb1.sum8));

                a0 = vfmaq_f32(a0, vcvtq_f32_s32(s0), sc0);
                a1 = vfmaq_f32(a1, vcvtq_f32_s32(s1), sc1);
            }
        }
        acc[0] = a0;
        acc[1] = a1;
        return;
    }

    // M == 4: run two zero-spill M=2 passes over the L1-resident strip (n_sp <= 8 => <= 4.6 KiB)
    if constexpr (M == 4) {
        const BlockA8 *xa[2] = {x[0], x[1]};
        const BlockA8 *xb[2] = {x[2], x[3]};
        float32x4_t aa[2] = {acc[0], acc[1]};
        float32x4_t ab[2] = {acc[2], acc[3]};
        kernel_q4_super8_accum<2, PrefetchPanels>(sp, n_sp, xa, aa);
        kernel_q4_super8_accum<2, 0>(sp, n_sp, xb, ab);
        acc[0] = aa[0]; acc[1] = aa[1]; acc[2] = ab[0]; acc[3] = ab[1];
        return;
    }

    // M == 3: load & unpack weights once per block, reuse across all 3 positions!
    const PackedQ4Super8 *__restrict__ end = sp + n_sp;
    int blk_off = 0;
    for (const PackedQ4Super8 *__restrict__ cur = sp; cur < end; ++cur, blk_off += 8) {
        if constexpr (PrefetchPanels > 0) __builtin_prefetch(cur + PrefetchPanels, 0, 0);

        for (int b = 0; b < 8; ++b) {
            const uint8_t *__restrict__ wb = cur->w[b][0];
            if constexpr (PrefetchPanels > 0) __builtin_prefetch(wb + 320, 0, 0);
            uint8x16_t u0 = vld1q_u8(wb + 0);
            uint8x16_t u1 = vld1q_u8(wb + 16);
            uint8x16_t u2 = vld1q_u8(wb + 32);
            uint8x16_t u3 = vld1q_u8(wb + 48);
            float32x4_t d = load_fp16x4(cur->d[b]);

            int8x16_t l0 = vreinterpretq_s8_u8(vandq_u8(u0, mask0f));
            int8x16_t l1 = vreinterpretq_s8_u8(vandq_u8(u1, mask0f));
            int8x16_t l2 = vreinterpretq_s8_u8(vandq_u8(u2, mask0f));
            int8x16_t l3 = vreinterpretq_s8_u8(vandq_u8(u3, mask0f));
            int8x16_t h0 = vreinterpretq_s8_u8(vshrq_n_u8(u0, 4));
            int8x16_t h1 = vreinterpretq_s8_u8(vshrq_n_u8(u1, 4));
            int8x16_t h2 = vreinterpretq_s8_u8(vshrq_n_u8(u2, 4));
            int8x16_t h3 = vreinterpretq_s8_u8(vshrq_n_u8(u3, 4));

            auto run_pos = [&](const BlockA8 &xb, float32x4_t &a) {
                int8x16_t xlo = vld1q_s8(xb.q);
                int8x16_t xhi = vld1q_s8(xb.q + 16);
                int8x8_t xlo_l = vget_low_s8(xlo);
                int8x8_t xhi_l = vget_low_s8(xhi);
                int16x8_t p0 = vmull_s8(vget_low_s8(l0), xlo_l);
                int16x8_t p1 = vmull_s8(vget_low_s8(l1), xlo_l);
                int16x8_t p2 = vmull_s8(vget_low_s8(l2), xlo_l);
                int16x8_t p3 = vmull_s8(vget_low_s8(l3), xlo_l);
                p0 = vmlal_high_s8(p0, l0, xlo);
                p1 = vmlal_high_s8(p1, l1, xlo);
                p2 = vmlal_high_s8(p2, l2, xlo);
                p3 = vmlal_high_s8(p3, l3, xlo);
                p0 = vmlal_s8(p0, vget_low_s8(h0), xhi_l);
                p1 = vmlal_s8(p1, vget_low_s8(h1), xhi_l);
                p2 = vmlal_s8(p2, vget_low_s8(h2), xhi_l);
                p3 = vmlal_s8(p3, vget_low_s8(h3), xhi_l);
                p0 = vmlal_high_s8(p0, h0, xhi);
                p1 = vmlal_high_s8(p1, h1, xhi);
                p2 = vmlal_high_s8(p2, h2, xhi);
                p3 = vmlal_high_s8(p3, h3, xhi);
                int32x4_t sum = vpaddlq_s16(vpaddq_s16(vpaddq_s16(p0, p1), vpaddq_s16(p2, p3)));
                sum = vsubq_s32(sum, vdupq_n_s32(xb.sum8));
                a = vfmaq_f32(a, vcvtq_f32_s32(sum), vmulq_n_f32(d, xb.scale));
            };
            for (int m = 0; m < M; ++m) {
                run_pos(x[m][blk_off + b], acc[m]);
            }
        }
    }
}

// Gemma 4 PackedQ4_4 4-row micro-kernel (72 B panels) for M=1..4
template <int M>
static inline void kernel_q4_packed_4rows(const PackedQ4_4 *__restrict__ t, int nb,
                                          const BlockA8 *const x[M],
                                          float32x4_t out[M]) {
    float32x4_t acc[M];
    for (int m = 0; m < M; ++m) acc[m] = vdupq_n_f32(0.0f);
    const uint8x16_t mask0f = vdupq_n_u8(0x0Fu);

    for (int b = 0; b < nb; ++b) {
        if (b + 3 < nb) {
            __builtin_prefetch(&t[b + 3], 0, 0);
            __builtin_prefetch(reinterpret_cast<const char *>(&t[b + 3]) + 64, 0, 0);
        }
        uint8x16_t u0 = vld1q_u8(t[b].w[0]);
        uint8x16_t u1 = vld1q_u8(t[b].w[1]);
        uint8x16_t u2 = vld1q_u8(t[b].w[2]);
        uint8x16_t u3 = vld1q_u8(t[b].w[3]);
        float32x4_t d = load_fp16x4(t[b].d);

        int8x16_t l0 = vreinterpretq_s8_u8(vandq_u8(u0, mask0f));
        int8x16_t l1 = vreinterpretq_s8_u8(vandq_u8(u1, mask0f));
        int8x16_t l2 = vreinterpretq_s8_u8(vandq_u8(u2, mask0f));
        int8x16_t l3 = vreinterpretq_s8_u8(vandq_u8(u3, mask0f));
        int8x16_t h0 = vreinterpretq_s8_u8(vshrq_n_u8(u0, 4));
        int8x16_t h1 = vreinterpretq_s8_u8(vshrq_n_u8(u1, 4));
        int8x16_t h2 = vreinterpretq_s8_u8(vshrq_n_u8(u2, 4));
        int8x16_t h3 = vreinterpretq_s8_u8(vshrq_n_u8(u3, 4));

        for (int m = 0; m < M; ++m) {
            const BlockA8 &xb = x[m][b];
            int8x16_t xlo = vld1q_s8(xb.q);
            int8x16_t xhi = vld1q_s8(xb.q + 16);
            int8x8_t xlo_l = vget_low_s8(xlo);
            int8x8_t xhi_l = vget_low_s8(xhi);
            int16x8_t p0 = vmull_s8(vget_low_s8(l0), xlo_l);
            int16x8_t p1 = vmull_s8(vget_low_s8(l1), xlo_l);
            int16x8_t p2 = vmull_s8(vget_low_s8(l2), xlo_l);
            int16x8_t p3 = vmull_s8(vget_low_s8(l3), xlo_l);
            p0 = vmlal_high_s8(p0, l0, xlo);
            p1 = vmlal_high_s8(p1, l1, xlo);
            p2 = vmlal_high_s8(p2, l2, xlo);
            p3 = vmlal_high_s8(p3, l3, xlo);
            p0 = vmlal_s8(p0, vget_low_s8(h0), xhi_l);
            p1 = vmlal_s8(p1, vget_low_s8(h1), xhi_l);
            p2 = vmlal_s8(p2, vget_low_s8(h2), xhi_l);
            p3 = vmlal_s8(p3, vget_low_s8(h3), xhi_l);
            p0 = vmlal_high_s8(p0, h0, xhi);
            p1 = vmlal_high_s8(p1, h1, xhi);
            p2 = vmlal_high_s8(p2, h2, xhi);
            p3 = vmlal_high_s8(p3, h3, xhi);
            int32x4_t sum = vpaddlq_s16(vpaddq_s16(vpaddq_s16(p0, p1), vpaddq_s16(p2, p3)));
            sum = vsubq_s32(sum, vdupq_n_s32(xb.sum8));
            acc[m] = vfmaq_f32(acc[m], vcvtq_f32_s32(sum), vmulq_n_f32(d, xb.scale));
        }
    }
    for (int m = 0; m < M; ++m) out[m] = acc[m];
}

// Gemma 4 PackedQ6_8 4-row micro-kernel (1096 B panels, consumes BlockA8) for M=1..4
template <int M>
static inline void kernel_q6_8_4rows(const PackedQ6_8 *__restrict__ t, int count,
                                     const BlockA8 *const x[M],
                                     float32x4_t out[M]) {
    float32x4_t acc[M];
    for (int m = 0; m < M; ++m) acc[m] = vdupq_n_f32(0.0f);

    for (int i = 0; i < count; ++i) {
        if (i + 1 < count) {
            __builtin_prefetch(&t[i + 1], 0, 0);
            __builtin_prefetch(reinterpret_cast<const char *>(&t[i + 1]) + 256, 0, 0);
        }
        float32x4_t d = load_fp16x4(t[i].d);
        for (int g = 0; g < 8; ++g) {
            const int blk = i * 8 + g;
            int8x16_t w0l = vld1q_s8(t[i].w[g][0]);
            int8x16_t w1l = vld1q_s8(t[i].w[g][1]);
            int8x16_t w2l = vld1q_s8(t[i].w[g][2]);
            int8x16_t w3l = vld1q_s8(t[i].w[g][3]);
            int8x16_t w0h = vld1q_s8(t[i].w[g][0] + 16);
            int8x16_t w1h = vld1q_s8(t[i].w[g][1] + 16);
            int8x16_t w2h = vld1q_s8(t[i].w[g][2] + 16);
            int8x16_t w3h = vld1q_s8(t[i].w[g][3] + 16);

            for (int m = 0; m < M; ++m) {
                const BlockA8 &xb = x[m][blk];
                int8x16_t xlo = vld1q_s8(xb.q);
                int8x16_t xhi = vld1q_s8(xb.q + 16);
                int8x8_t xlo_l = vget_low_s8(xlo);
                int8x8_t xhi_l = vget_low_s8(xhi);
                int16x8_t a0l = vmlal_high_s8(vmull_s8(vget_low_s8(w0l), xlo_l), w0l, xlo);
                int16x8_t a1l = vmlal_high_s8(vmull_s8(vget_low_s8(w1l), xlo_l), w1l, xlo);
                int16x8_t a2l = vmlal_high_s8(vmull_s8(vget_low_s8(w2l), xlo_l), w2l, xlo);
                int16x8_t a3l = vmlal_high_s8(vmull_s8(vget_low_s8(w3l), xlo_l), w3l, xlo);
                int16x8_t a0h = vmlal_high_s8(vmull_s8(vget_low_s8(w0h), xhi_l), w0h, xhi);
                int16x8_t a1h = vmlal_high_s8(vmull_s8(vget_low_s8(w1h), xhi_l), w1h, xhi);
                int16x8_t a2h = vmlal_high_s8(vmull_s8(vget_low_s8(w2h), xhi_l), w2h, xhi);
                int16x8_t a3h = vmlal_high_s8(vmull_s8(vget_low_s8(w3h), xhi_l), w3h, xhi);
                int16x8_t p0 = vpaddq_s16(a0l, a0h);
                int16x8_t p1 = vpaddq_s16(a1l, a1h);
                int16x8_t p2 = vpaddq_s16(a2l, a2h);
                int16x8_t p3 = vpaddq_s16(a3l, a3h);
                int32x4_t q0 = vmlal_high_n_s16(vmull_n_s16(vget_low_s16(p0), t[i].scales[g][0][0]), p0, t[i].scales[g][0][1]);
                int32x4_t q1 = vmlal_high_n_s16(vmull_n_s16(vget_low_s16(p1), t[i].scales[g][1][0]), p1, t[i].scales[g][1][1]);
                int32x4_t q2 = vmlal_high_n_s16(vmull_n_s16(vget_low_s16(p2), t[i].scales[g][2][0]), p2, t[i].scales[g][2][1]);
                int32x4_t q3 = vmlal_high_n_s16(vmull_n_s16(vget_low_s16(p3), t[i].scales[g][3][0]), p3, t[i].scales[g][3][1]);
                int32x4_t sum = vpaddq_s32(vpaddq_s32(q0, q1), vpaddq_s32(q2, q3));
                acc[m] = vfmaq_f32(acc[m], vcvtq_f32_s32(sum), vmulq_n_f32(d, xb.scale));
            }
        }
    }
    for (int m = 0; m < M; ++m) out[m] = acc[m];
}

// Gemma 4 raw GGUF Q6_K 4-row micro-kernel against 1 BlockA8 input (0 extra RAM).
static inline float32x4_t kernel_q6_k_raw_4rows(const uint8_t *r0, const uint8_t *r1,
                                                const uint8_t *r2, const uint8_t *r3,
                                                int nb256, const BlockA8 *x) {
    float32x4_t acc = vdupq_n_f32(0.0f);
    const uint8_t *rows[4] = {r0, r1, r2, r3};
    const uint8x16_t mask0f = vdupq_n_u8(0x0Fu);
    const uint8x16_t mask03 = vdupq_n_u8(0x03u);
    const uint8x16_t sub32 = vdupq_n_u8(32);

    for (int i = 0; i < nb256; ++i) {
        const size_t boff = size_t(i) * 210;
        uint16_t d4[4] = {
            e2b::scalar::read_u16_le(r0 + boff + 208),
            e2b::scalar::read_u16_le(r1 + boff + 208),
            e2b::scalar::read_u16_le(r2 + boff + 208),
            e2b::scalar::read_u16_le(r3 + boff + 208),
        };
        float32x4_t d = load_fp16x4(d4);

        for (int g = 0; g < 8; ++g) {
            const int h = g >> 2;
            const int c = g & 3;
            const int ql_off = 64 * h + 32 * (c & 1);
            const int ql_sh = 4 * (c >> 1);
            const int qh_off = 128 + 32 * h;
            const int qh_sh = 2 * c;
            const int sc_off = 192 + 2 * g;

            I8Pair vx = load_i8_pair(x[i * 8 + g].q);
            int32x4_t partial[4];
            for (int r = 0; r < 4; ++r) {
                const uint8_t *p = rows[r] + boff;
                uint8x16_t ql0 = vld1q_u8(p + ql_off);
                uint8x16_t ql1 = vld1q_u8(p + ql_off + 16);
                uint8x16_t qh0 = vld1q_u8(p + qh_off);
                uint8x16_t qh1 = vld1q_u8(p + qh_off + 16);
                if (ql_sh == 4) {
                    ql0 = vshrq_n_u8(ql0, 4);
                    ql1 = vshrq_n_u8(ql1, 4);
                } else {
                    ql0 = vandq_u8(ql0, mask0f);
                    ql1 = vandq_u8(ql1, mask0f);
                }
                if (qh_sh == 2) {
                    qh0 = vshrq_n_u8(qh0, 2);
                    qh1 = vshrq_n_u8(qh1, 2);
                } else if (qh_sh == 4) {
                    qh0 = vshrq_n_u8(qh0, 4);
                    qh1 = vshrq_n_u8(qh1, 4);
                } else if (qh_sh == 6) {
                    qh0 = vshrq_n_u8(qh0, 6);
                    qh1 = vshrq_n_u8(qh1, 6);
                }
                qh0 = vshlq_n_u8(vandq_u8(qh0, mask03), 4);
                qh1 = vshlq_n_u8(vandq_u8(qh1, mask03), 4);
                I8Pair w{
                    vreinterpretq_s8_u8(vsubq_u8(vorrq_u8(ql0, qh0), sub32)),
                    vreinterpretq_s8_u8(vsubq_u8(vorrq_u8(ql1, qh1), sub32)),
                };
                const int8_t *sc = reinterpret_cast<const int8_t *>(p + sc_off);
                partial[r] = dot32_q6(w, vx, sc);
            }
            int32x4_t sum = vpaddq_s32(vpaddq_s32(partial[0], partial[1]),
                                       vpaddq_s32(partial[2], partial[3]));
            float32x4_t sc = vmulq_n_f32(d, x[i * 8 + g].scale);
            acc = vfmaq_f32(acc, vcvtq_f32_s32(sum), sc);
        }
    }
    return acc;
}

#endif  // __aarch64__

// Engine-agnostic raw-pointer packers (verbatim Gemma 4 layouts).
static inline int q6_code_raw(const uint8_t *p, int j) {
    int h = j >> 7;
    int c = (j >> 5) & 3;
    int l = j & 31;
    int lo = (p[h * 64 + (c & 1) * 32 + l] >> (4 * (c >> 1))) & 15;
    int hi = (p[128 + h * 32 + l] >> (2 * c)) & 3;
    return lo + 16 * hi - 32;
}

static inline void pack_one_super8_raw(const uint8_t *base, size_t rb, int row_base, int sp_idx,
                                       PackedQ4Super8 &dst) {
    for (int r = 0; r < 4; ++r) {
        const uint8_t *rp = base + size_t(row_base + r) * rb + size_t(sp_idx * 8) * 18;
        for (int b = 0; b < 8; ++b) {
            const uint8_t *p = rp + size_t(b) * 18;
            dst.d[b][r] = e2b::scalar::read_u16_le(p);
            std::memcpy(dst.w[b][r], p + 2, 16);
        }
    }
}

static inline void pack_q4_super8_raw(const uint8_t *base, size_t rb, int rows, int k,
                                      PackedQ4Super8 *dst_all, e2b::ThreadPool &pool) {
    const int n_sp = k / 256;
    const int groups = rows / 4;
    pool.parallel_for([&](int tid, int nt) {
        const int g0 = groups * tid / nt;
        const int g1 = groups * (tid + 1) / nt;
        for (int g = g0; g < g1; ++g) {
            PackedQ4Super8 *dst = &dst_all[size_t(g) * size_t(n_sp)];
            for (int s = 0; s < n_sp; ++s) {
                pack_one_super8_raw(base, rb, g * 4, s, dst[s]);
            }
        }
    });
}

static inline void pack_q4_super8_gate_up_raw(const uint8_t *bg, const uint8_t *bu, size_t rb,
                                              int rows, int k, PackedQ4Super8 *dst_all,
                                              e2b::ThreadPool &pool) {
    const int n_sp = k / 256;
    const int groups = rows / 4;
    pool.parallel_for([&](int tid, int nt) {
        const int g0 = groups * tid / nt;
        const int g1 = groups * (tid + 1) / nt;
        for (int g = g0; g < g1; ++g) {
            PackedQ4Super8 *dst_g = &dst_all[size_t(g * 2 + 0) * size_t(n_sp)];
            PackedQ4Super8 *dst_u = &dst_all[size_t(g * 2 + 1) * size_t(n_sp)];
            for (int s = 0; s < n_sp; ++s) {
                pack_one_super8_raw(bg, rb, g * 4, s, dst_g[s]);
                pack_one_super8_raw(bu, rb, g * 4, s, dst_u[s]);
            }
        }
    });
}

// K-tiled Q4Super8 packer for FFN down projection with configurable row_strip & k_tile.
static inline void pack_q4_super8_ktiled_raw(const uint8_t *base, size_t rb, int rows, int k,
                                             int row_strip, int k_tile,
                                             PackedQ4Super8 *dst_all, e2b::ThreadPool &pool) {
    const int n_strips = rows / row_strip;
    const int groups_per_strip = row_strip / 4;
    const int n_ktiles = k / k_tile;
    const int sp_per_ktile = k_tile / 256;
    pool.parallel_for([&](int tid, int nt) {
        const int s0 = n_strips * tid / nt;
        const int s1 = n_strips * (tid + 1) / nt;
        for (int strip = s0; strip < s1; ++strip) {
            PackedQ4Super8 *dst = &dst_all[size_t(strip) * size_t(n_ktiles) *
                                           size_t(groups_per_strip) * size_t(sp_per_ktile)];
            for (int kt = 0; kt < n_ktiles; ++kt) {
                for (int g = 0; g < groups_per_strip; ++g) {
                    int row_base = strip * row_strip + g * 4;
                    for (int s = 0; s < sp_per_ktile; ++s) {
                        pack_one_super8_raw(base, rb, row_base, kt * sp_per_ktile + s, *dst++);
                    }
                }
            }
        }
    });
}

static inline void pack_q4_4_raw(const uint8_t *base, size_t rb, int rows, int k,
                                 PackedQ4_4 *dst_all, e2b::ThreadPool &pool) {
    const int nb = k / 32;
    const int groups = rows / 4;
    pool.parallel_for([&](int tid, int nt) {
        const int g0 = groups * tid / nt;
        const int g1 = groups * (tid + 1) / nt;
        for (int g = g0; g < g1; ++g) {
            PackedQ4_4 *dst = &dst_all[size_t(g) * size_t(nb)];
            for (int r = 0; r < 4; ++r) {
                const uint8_t *rp = base + size_t(g * 4 + r) * rb;
                for (int b = 0; b < nb; ++b) {
                    const uint8_t *p = rp + size_t(b) * 18;
                    dst[b].d[r] = e2b::scalar::read_u16_le(p);
                    std::memcpy(dst[b].w[r], p + 2, 16);
                }
            }
        }
    });
}

static inline void pack_q6_8_raw(const uint8_t *base, size_t rb, int rows, int k,
                                 PackedQ6_8 *dst_all, e2b::ThreadPool &pool) {
    const int nb = k / 256;
    const int groups = rows / 4;
    pool.parallel_for([&](int tid, int nt) {
        const int g0 = groups * tid / nt;
        const int g1 = groups * (tid + 1) / nt;
        for (int g = g0; g < g1; ++g) {
            PackedQ6_8 *dst = &dst_all[size_t(g) * size_t(nb)];
            for (int r = 0; r < 4; ++r) {
                const uint8_t *rp = base + size_t(g * 4 + r) * rb;
                for (int i = 0; i < nb; ++i) {
                    const uint8_t *p = rp + size_t(i) * 210;
                    dst[i].d[r] = e2b::scalar::read_u16_le(p + 208);
                    const int8_t *sc = reinterpret_cast<const int8_t *>(p + 192);
                    for (int grp = 0; grp < 8; ++grp) {
                        dst[i].scales[grp][r][0] = sc[grp * 2 + 0];
                        dst[i].scales[grp][r][1] = sc[grp * 2 + 1];
                    }
                    for (int j = 0; j < 256; ++j) {
                        dst[i].w[j >> 5][r][j & 31] = int8_t(q6_code_raw(p, j));
                    }
                }
            }
        }
    });
}

// Lossless embedding row extraction directly from PackedQ6_8 (LFM3_PLAN.md 5.2 C.2).
static inline void extract_row_q6_8(const PackedQ6_8 *panels, int cols, int row, float *out) {
    const int nb = cols / 256;
    const int g = row / 4;
    const int r = row & 3;
    const PackedQ6_8 *src = panels + size_t(g) * size_t(nb);
    for (int i = 0; i < nb; ++i) {
        const float d = e2b::scalar::fp16_to_f32(src[i].d[r]);
        for (int grp = 0; grp < 8; ++grp) {
            const float s0 = d * float(src[i].scales[grp][r][0]);
            const float s1 = d * float(src[i].scales[grp][r][1]);
            const int8_t *w = src[i].w[grp][r];
            float *dst = out + i * 256 + grp * 32;
            for (int l = 0; l < 16; ++l) dst[l] = s0 * float(w[l]);
            for (int l = 0; l < 16; ++l) dst[16 + l] = s1 * float(w[16 + l]);
        }
    }
}

}  // namespace quant::neon
