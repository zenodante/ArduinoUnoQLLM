#pragma once

// Shared engine-agnostic Q4_K / Q6_K / SiLU NEON micro-kernels.
// Reused directly from MiniCPM5 v6 (src/kernels/neon/minicpm5_kernels.hpp/.cpp) with
// zero dependency on engine-specific TensorView or Session types.

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstring>

#if defined(__aarch64__)
#include <arm_neon.h>
#endif

#include "cpu/thread_pool.hpp"
#include "kernels/neon/q4_0_common.hpp"
#include "kernels/scalar/minicpm5_quant.hpp"

namespace quant::neon {

// Dynamic symmetric INT8 activation block for Q4_K & Q6_K (32 elements, 48 B):
//   x[i] ~= scale * q[i], sum_x = scale * sum(q[0..31]) for bias-cancelled Q4_K min subtraction.
struct alignas(16) BlockA8K {
    int8_t q[32];
    float scale;
    float sum_x;
};
static_assert(offsetof(BlockA8K, q) == 0 && sizeof(BlockA8K) == 48);

// Paired dynamic symmetric INT8 activation block for Q4_K (64 elements, 80 B, 16B aligned).
struct alignas(16) BlockA8K2 {
    int8_t q0[32];
    int8_t q1[32];
    float meta[4];  // [scale0, sum_x0, scale1, sum_x1]
};
static_assert(sizeof(BlockA8K2) == 80);

// MiniCPM5 v6 Q4-C streaming 4-row interleaved Q4_K super-panel (256 inputs x 4 rows = 592 B).
struct alignas(16) PackedQ4K4 {
    uint16_t d[4];
    uint16_t dmin[4];
    struct Chunk {
        uint8_t sc[2][4];
        uint8_t mn[2][4];
        uint8_t qs[4][32];
    } chunks[4];
};
static_assert(sizeof(PackedQ4K4) == 592);

// MiniCPM5 v6 4-row unpacked Q6_K panel (256 inputs x 4 rows = 1104 B).
struct alignas(16) PackedQ6K8 {
    uint16_t d[4];
    int8_t sc[16][4];
    uint8_t pad[8];
    int8_t q[16][4][16];
};
static_assert(sizeof(PackedQ6K8) == 1104);

// MiniCPM5 v6 lossless compact 6-bit Q6_K panel (256 inputs x 4 rows = 848 B).
struct alignas(16) PackedQ6K6 {
    uint16_t d[4];
    int8_t sc[16][4];
    uint8_t pad[8];
    uint8_t ql[8][4][16];
    uint8_t qh[4][4][16];
};
static_assert(sizeof(PackedQ6K6) == 848);

#if defined(__aarch64__)

static inline int32x4_t load_i8x4_s32(const int8_t *p) {
    uint32_t raw;
    std::memcpy(&raw, p, 4);
    int8x8_t s8 = vreinterpret_s8_u32(vdup_n_u32(raw));
    int16x8_t s16 = vmovl_s8(s8);
    return vmovl_s16(vget_low_s16(s16));
}

static inline int16x8_t dot16_s8_k(int8x16_t a, int8x16_t b) {
    return vmlal_high_s8(vmull_s8(vget_low_s8(a), vget_low_s8(b)), a, b);
}

static inline int16x8_t dot32_u4_s8_dual(int8x16_t w0, int8x16_t w1, I8Pair x) {
    int16x8_t a = vmull_s8(vget_low_s8(w0), vget_low_s8(x.lo));
    int16x8_t b = vmull_s8(vget_low_s8(w1), vget_low_s8(x.hi));
    a = vmlal_high_s8(a, w0, x.lo);
    b = vmlal_high_s8(b, w1, x.hi);
    return vaddq_s16(a, b);
}

static inline int16x8_t dot32_u4_s8_compact(int8x16_t w0, int8x16_t w1, I8Pair x) {
    int16x8_t acc = vmull_s8(vget_low_s8(w0), vget_low_s8(x.lo));
    acc = vmlal_high_s8(acc, w0, x.lo);
    acc = vmlal_s8(acc, vget_low_s8(w1), vget_low_s8(x.hi));
    acc = vmlal_high_s8(acc, w1, x.hi);
    return acc;
}

static inline int32x4_t reduce4_q4(int16x8_t r0, int16x8_t r1, int16x8_t r2, int16x8_t r3) {
    return vpaddlq_s16(vpaddq_s16(vpaddq_s16(r0, r1), vpaddq_s16(r2, r3)));
}

// Q6_K includes -32 -> widen before summing 8 products (overflow-safe even at x=-128).
static inline int32x4_t reduce4_q6(int16x8_t r0, int16x8_t r1, int16x8_t r2, int16x8_t r3) {
    const int32x4_t lo = vpaddlq_s16(vpaddq_s16(r0, r1));
    const int32x4_t hi = vpaddlq_s16(vpaddq_s16(r2, r3));
    return vpaddq_s32(lo, hi);
}

// Overflow-free vectorized SiLU(g) * u (verbatim from MiniCPM5).
static inline float32x4_t neon_silu_mul(float32x4_t g, float32x4_t u) {
    const float32x4_t zero = vdupq_n_f32(0.0f);
    const float32x4_t one = vdupq_n_f32(1.0f);
    float32x4_t neg_abs = vnegq_f32(vabsq_f32(g));
    float32x4_t e = neon_exp_f32(neg_abs);
    uint32x4_t is_pos = vcgeq_f32(g, zero);
    float32x4_t num = vbslq_f32(is_pos, one, e);
    float32x4_t sig = vdivq_f32(num, vaddq_f32(one, e));
    return vmulq_f32(vmulq_f32(g, sig), u);
}

static inline void quantize_block32_a8k_raw(const float *src, int8_t *dst_q, float &dst_scale, float &dst_sum_x) {
    float32x4_t v0 = vld1q_f32(src + 0);
    float32x4_t v1 = vld1q_f32(src + 4);
    float32x4_t v2 = vld1q_f32(src + 8);
    float32x4_t v3 = vld1q_f32(src + 12);
    float32x4_t v4 = vld1q_f32(src + 16);
    float32x4_t v5 = vld1q_f32(src + 20);
    float32x4_t v6 = vld1q_f32(src + 24);
    float32x4_t v7 = vld1q_f32(src + 28);

    float32x4_t vmax0 = vmaxq_f32(vmaxq_f32(vabsq_f32(v0), vabsq_f32(v1)),
                                  vmaxq_f32(vabsq_f32(v2), vabsq_f32(v3)));
    float32x4_t vmax1 = vmaxq_f32(vmaxq_f32(vabsq_f32(v4), vabsq_f32(v5)),
                                  vmaxq_f32(vabsq_f32(v6), vabsq_f32(v7)));
    float amax = vmaxvq_f32(vmaxq_f32(vmax0, vmax1));
    if (amax == 0.0f) {
        dst_scale = 0.0f;
        dst_sum_x = 0.0f;
        std::memset(dst_q, 0, 32);
        return;
    }
    dst_scale = amax / 127.0f;
    float32x4_t vinv = vdupq_n_f32(127.0f / amax);

    auto cvt8 = [&](float32x4_t a, float32x4_t b, float32x4_t c, float32x4_t d, int32x4_t &qsum) -> int8x16_t {
        int32x4_t ia = vcvtnq_s32_f32(vmulq_f32(a, vinv));
        int32x4_t ib = vcvtnq_s32_f32(vmulq_f32(b, vinv));
        int32x4_t ic = vcvtnq_s32_f32(vmulq_f32(c, vinv));
        int32x4_t id = vcvtnq_s32_f32(vmulq_f32(d, vinv));
        qsum = vaddq_s32(qsum, vaddq_s32(vaddq_s32(ia, ib), vaddq_s32(ic, id)));
        int16x8_t ab = vcombine_s16(vqmovn_s32(ia), vqmovn_s32(ib));
        int16x8_t cd = vcombine_s16(vqmovn_s32(ic), vqmovn_s32(id));
        return vcombine_s8(vqmovn_s16(ab), vqmovn_s16(cd));
    };
    int32x4_t qsum = vdupq_n_s32(0);
    vst1q_s8(dst_q + 0, cvt8(v0, v1, v2, v3, qsum));
    vst1q_s8(dst_q + 16, cvt8(v4, v5, v6, v7, qsum));
    dst_sum_x = dst_scale * float(vaddvq_s32(qsum));
}

static inline void quantize_a8k_neon(const float *x, BlockA8K *out, int n) {
    const int nb = n / 32;
    for (int b = 0; b < nb; ++b) {
        quantize_block32_a8k_raw(x + b * 32, out[b].q, out[b].scale, out[b].sum_x);
    }
}

static inline void quantize_a8k2_neon(const float *x, BlockA8K2 *out, int n) {
    const int np = n / 64;
    for (int p = 0; p < np; ++p) {
        quantize_block32_a8k_raw(x + p * 64 + 0, out[p].q0, out[p].meta[0], out[p].meta[1]);
        quantize_block32_a8k_raw(x + p * 64 + 32, out[p].q1, out[p].meta[2], out[p].meta[3]);
    }
}

static inline void quantize_a8k_both_neon(const float *x, BlockA8K *out_a8, BlockA8K2 *out_a82, int n) {
    const int np = n / 64;
    for (int p = 0; p < np; ++p) {
        quantize_block32_a8k_raw(x + p * 64 + 0, out_a82[p].q0, out_a82[p].meta[0], out_a82[p].meta[1]);
        quantize_block32_a8k_raw(x + p * 64 + 32, out_a82[p].q1, out_a82[p].meta[2], out_a82[p].meta[3]);
        if (out_a8) {
            std::memcpy(out_a8[2 * p + 0].q, out_a82[p].q0, 32);
            out_a8[2 * p + 0].scale = out_a82[p].meta[0];
            out_a8[2 * p + 0].sum_x = out_a82[p].meta[1];
            std::memcpy(out_a8[2 * p + 1].q, out_a82[p].q1, 32);
            out_a8[2 * p + 1].scale = out_a82[p].meta[2];
            out_a8[2 * p + 1].sum_x = out_a82[p].meta[3];
        }
    }
}

static inline void accum_q4k4_panel_m1(const PackedQ4K4 *__restrict p,
                                       const BlockA8K2 *__restrict xp,
                                       float32x4_t &acc) {
    const uint8x16_t mask = vdupq_n_u8(0x0Fu);
    float32x4_t sum_d = vdupq_n_f32(0.0f);
    float32x4_t sum_m = vdupq_n_f32(0.0f);

    for (int c = 0; c < 4; ++c) {
        const auto &ch = p->chunks[c];
        const auto &xpair = xp[c];
        const uint8x16_t scmn = vld1q_u8(ch.sc[0]);
        const I8Pair x0 = load_i8_pair(xpair.q0);
        const I8Pair x1 = load_i8_pair(xpair.q1);
        const float32x4_t xmeta = vld1q_f32(xpair.meta);

        const uint16x8_t sc16 = vmovl_u8(vget_low_u8(scmn));
        const uint16x8_t mn16 = vmovl_high_u8(scmn);
        const uint8x16_t u0a = vld1q_u8(ch.qs[0]);
        const uint8x16_t u0b = vld1q_u8(ch.qs[0] + 16);
        const float32x4_t mn0_f = vcvtq_f32_u32(vmovl_u16(vget_low_u16(mn16)));
        const uint8x16_t u1a = vld1q_u8(ch.qs[1]);
        const uint8x16_t u1b = vld1q_u8(ch.qs[1] + 16);
        const float32x4_t mn1_f = vcvtq_f32_u32(vmovl_high_u16(mn16));
        sum_m = vfmaq_laneq_f32(sum_m, mn0_f, xmeta, 1);

        int16x8_t d0_0 = dot32_u4_s8_dual(vreinterpretq_s8_u8(vandq_u8(u0a, mask)),
                                          vreinterpretq_s8_u8(vandq_u8(u0b, mask)), x0);
        int16x8_t d0_1 = dot32_u4_s8_dual(vreinterpretq_s8_u8(vandq_u8(u1a, mask)),
                                          vreinterpretq_s8_u8(vandq_u8(u1b, mask)), x0);
        int16x8_t d1_0 = dot32_u4_s8_dual(vreinterpretq_s8_u8(vshrq_n_u8(u0a, 4)),
                                          vreinterpretq_s8_u8(vshrq_n_u8(u0b, 4)), x1);
        int16x8_t d1_1 = dot32_u4_s8_dual(vreinterpretq_s8_u8(vshrq_n_u8(u1a, 4)),
                                          vreinterpretq_s8_u8(vshrq_n_u8(u1b, 4)), x1);

        const uint8x16_t u2a = vld1q_u8(ch.qs[2]);
        const uint8x16_t u2b = vld1q_u8(ch.qs[2] + 16);
        const uint8x16_t u3a = vld1q_u8(ch.qs[3]);
        const uint8x16_t u3b = vld1q_u8(ch.qs[3] + 16);
        sum_m = vfmaq_laneq_f32(sum_m, mn1_f, xmeta, 3);

        int16x8_t d0_2 = dot32_u4_s8_dual(vreinterpretq_s8_u8(vandq_u8(u2a, mask)),
                                          vreinterpretq_s8_u8(vandq_u8(u2b, mask)), x0);
        int16x8_t d0_3 = dot32_u4_s8_dual(vreinterpretq_s8_u8(vandq_u8(u3a, mask)),
                                          vreinterpretq_s8_u8(vandq_u8(u3b, mask)), x0);
        const int32x4_t sc0_i = vreinterpretq_s32_u32(vmovl_u16(vget_low_u16(sc16)));
        int16x8_t d1_2 = dot32_u4_s8_dual(vreinterpretq_s8_u8(vshrq_n_u8(u2a, 4)),
                                          vreinterpretq_s8_u8(vshrq_n_u8(u2b, 4)), x1);
        int16x8_t d1_3 = dot32_u4_s8_dual(vreinterpretq_s8_u8(vshrq_n_u8(u3a, 4)),
                                          vreinterpretq_s8_u8(vshrq_n_u8(u3b, 4)), x1);
        const int32x4_t sc1_i = vreinterpretq_s32_u32(vmovl_high_u16(sc16));

        const int32x4_t dot0 = vmulq_s32(reduce4_q4(d0_0, d0_1, d0_2, d0_3), sc0_i);
        const int32x4_t dot1 = vmulq_s32(reduce4_q4(d1_0, d1_1, d1_2, d1_3), sc1_i);

        sum_d = vfmaq_laneq_f32(sum_d, vcvtq_f32_s32(dot0), xmeta, 0);
        sum_d = vfmaq_laneq_f32(sum_d, vcvtq_f32_s32(dot1), xmeta, 2);
    }

    acc = vfmaq_f32(acc, load_fp16x4(p->d), sum_d);
    acc = vfmsq_f32(acc, load_fp16x4(p->dmin), sum_m);
}

static inline void accum_q4k4_panel_m2(const PackedQ4K4 *__restrict p,
                                       const BlockA8K2 *__restrict xp0,
                                       const BlockA8K2 *__restrict xp1,
                                       float32x4_t &acc0,
                                       float32x4_t &acc1) {
    const uint8x16_t mask = vdupq_n_u8(0x0Fu);
    float32x4_t sum_d0 = vdupq_n_f32(0.0f), sum_m0 = vdupq_n_f32(0.0f);
    float32x4_t sum_d1 = vdupq_n_f32(0.0f), sum_m1 = vdupq_n_f32(0.0f);

    for (int c = 0; c < 4; ++c) {
        const auto &ch = p->chunks[c];
        const auto &a0 = xp0[c];
        const auto &a1 = xp1[c];
        const I8Pair x0_m0 = load_i8_pair(a0.q0);
        const I8Pair x0_m1 = load_i8_pair(a1.q0);
        const I8Pair x1_m0 = load_i8_pair(a0.q1);
        const I8Pair x1_m1 = load_i8_pair(a1.q1);
        const uint8x16_t scmn = vld1q_u8(ch.sc[0]);

        int16x8_t d0_m0[4], d0_m1[4], d1_m0[4], d1_m1[4];
#if defined(__clang__)
#pragma clang loop unroll(full)
#elif defined(__GNUC__)
#pragma GCC unroll 4
#endif
        for (int r = 0; r < 4; ++r) {
            const uint8x16_t ua = vld1q_u8(ch.qs[r]);
            const uint8x16_t ub = vld1q_u8(ch.qs[r] + 16);
            const int8x16_t la = vreinterpretq_s8_u8(vandq_u8(ua, mask));
            const int8x16_t lb = vreinterpretq_s8_u8(vandq_u8(ub, mask));
            d0_m0[r] = dot32_u4_s8_compact(la, lb, x0_m0);
            d0_m1[r] = dot32_u4_s8_compact(la, lb, x0_m1);
            const int8x16_t ha = vreinterpretq_s8_u8(vshrq_n_u8(ua, 4));
            const int8x16_t hb = vreinterpretq_s8_u8(vshrq_n_u8(ub, 4));
            d1_m0[r] = dot32_u4_s8_compact(ha, hb, x1_m0);
            d1_m1[r] = dot32_u4_s8_compact(ha, hb, x1_m1);
        }

        const uint16x8_t sc16 = vmovl_u8(vget_low_u8(scmn));
        const uint16x8_t mn16 = vmovl_high_u8(scmn);
        const int32x4_t sc0_i = vreinterpretq_s32_u32(vmovl_u16(vget_low_u16(sc16)));
        const int32x4_t sc1_i = vreinterpretq_s32_u32(vmovl_high_u16(sc16));
        const float32x4_t mn0_f = vcvtq_f32_u32(vmovl_u16(vget_low_u16(mn16)));
        const float32x4_t mn1_f = vcvtq_f32_u32(vmovl_high_u16(mn16));
        const float32x4_t xm0 = vld1q_f32(a0.meta);
        const float32x4_t xm1 = vld1q_f32(a1.meta);

        sum_d0 = vfmaq_laneq_f32(sum_d0, vcvtq_f32_s32(vmulq_s32(reduce4_q4(d0_m0[0], d0_m0[1], d0_m0[2], d0_m0[3]), sc0_i)), xm0, 0);
        sum_m0 = vfmaq_laneq_f32(sum_m0, mn0_f, xm0, 1);
        sum_d0 = vfmaq_laneq_f32(sum_d0, vcvtq_f32_s32(vmulq_s32(reduce4_q4(d1_m0[0], d1_m0[1], d1_m0[2], d1_m0[3]), sc1_i)), xm0, 2);
        sum_m0 = vfmaq_laneq_f32(sum_m0, mn1_f, xm0, 3);

        sum_d1 = vfmaq_laneq_f32(sum_d1, vcvtq_f32_s32(vmulq_s32(reduce4_q4(d0_m1[0], d0_m1[1], d0_m1[2], d0_m1[3]), sc0_i)), xm1, 0);
        sum_m1 = vfmaq_laneq_f32(sum_m1, mn0_f, xm1, 1);
        sum_d1 = vfmaq_laneq_f32(sum_d1, vcvtq_f32_s32(vmulq_s32(reduce4_q4(d1_m1[0], d1_m1[1], d1_m1[2], d1_m1[3]), sc1_i)), xm1, 2);
        sum_m1 = vfmaq_laneq_f32(sum_m1, mn1_f, xm1, 3);
    }

    const float32x4_t df = load_fp16x4(p->d);
    const float32x4_t dmf = load_fp16x4(p->dmin);
    acc0 = vfmsq_f32(vfmaq_f32(acc0, df, sum_d0), dmf, sum_m0);
    acc1 = vfmsq_f32(vfmaq_f32(acc1, df, sum_d1), dmf, sum_m1);
}

template <int M>
static inline void accum_q4k4_panel_m(const PackedQ4K4 *__restrict p,
                                      const BlockA8K2 *const xb[M],
                                      float32x4_t acc[M]) {
    if constexpr (M == 1) {
        accum_q4k4_panel_m1(p, xb[0], acc[0]);
    } else if constexpr (M == 2) {
        accum_q4k4_panel_m2(p, xb[0], xb[1], acc[0], acc[1]);
    } else if constexpr (M == 3) {
        accum_q4k4_panel_m2(p, xb[0], xb[1], acc[0], acc[1]);
        accum_q4k4_panel_m1(p, xb[2], acc[2]);
    } else {
        accum_q4k4_panel_m2(p, xb[0], xb[1], acc[0], acc[1]);
        accum_q4k4_panel_m2(p, xb[2], xb[3], acc[2], acc[3]);
    }
}

template <int M>
static inline void accum_q6k8_panel_m(const PackedQ6K8 *__restrict p,
                                      const BlockA8K *const xb[M],
                                      float32x4_t acc[M]) {
    float32x4_t sum_d[M];
    for (int m = 0; m < M; ++m) sum_d[m] = vdupq_n_f32(0.0f);

    for (int b = 0; b < 8; ++b) {
        const int s0 = 2 * b;
        const int s1 = 2 * b + 1;
        const int32x4_t sc0 = load_i8x4_s32(p->sc[s0]);
        const int32x4_t sc1 = load_i8x4_s32(p->sc[s1]);

        if constexpr (M == 1) {
            const int8x16_t x0 = vld1q_s8(xb[0][b].q);
            const int8x16_t x1 = vld1q_s8(xb[0][b].q + 16);
            int16x8_t a0 = dot16_s8_k(vld1q_s8(p->q[s0][0]), x0);
            int16x8_t a1 = dot16_s8_k(vld1q_s8(p->q[s0][1]), x0);
            int16x8_t a2 = dot16_s8_k(vld1q_s8(p->q[s0][2]), x0);
            int16x8_t a3 = dot16_s8_k(vld1q_s8(p->q[s0][3]), x0);
            int16x8_t b0 = dot16_s8_k(vld1q_s8(p->q[s1][0]), x1);
            int16x8_t b1 = dot16_s8_k(vld1q_s8(p->q[s1][1]), x1);
            int16x8_t b2 = dot16_s8_k(vld1q_s8(p->q[s1][2]), x1);
            int16x8_t b3 = dot16_s8_k(vld1q_s8(p->q[s1][3]), x1);
            int32x4_t dot0 = reduce4_q6(a0, a1, a2, a3);
            int32x4_t dot1 = reduce4_q6(b0, b1, b2, b3);
            int32x4_t comb = vmlaq_s32(vmulq_s32(dot0, sc0), dot1, sc1);
            sum_d[0] = vfmaq_f32(sum_d[0], vcvtq_f32_s32(comb), vdupq_n_f32(xb[0][b].scale));
        } else {
            const int8x16_t w0_0 = vld1q_s8(p->q[s0][0]);
            const int8x16_t w0_1 = vld1q_s8(p->q[s0][1]);
            const int8x16_t w0_2 = vld1q_s8(p->q[s0][2]);
            const int8x16_t w0_3 = vld1q_s8(p->q[s0][3]);
            const int8x16_t w1_0 = vld1q_s8(p->q[s1][0]);
            const int8x16_t w1_1 = vld1q_s8(p->q[s1][1]);
            const int8x16_t w1_2 = vld1q_s8(p->q[s1][2]);
            const int8x16_t w1_3 = vld1q_s8(p->q[s1][3]);
            for (int m = 0; m < M; ++m) {
                const int8x16_t x0 = vld1q_s8(xb[m][b].q);
                const int8x16_t x1 = vld1q_s8(xb[m][b].q + 16);
                int32x4_t dot0 = reduce4_q6(dot16_s8_k(w0_0, x0), dot16_s8_k(w0_1, x0),
                                            dot16_s8_k(w0_2, x0), dot16_s8_k(w0_3, x0));
                int32x4_t dot1 = reduce4_q6(dot16_s8_k(w1_0, x1), dot16_s8_k(w1_1, x1),
                                            dot16_s8_k(w1_2, x1), dot16_s8_k(w1_3, x1));
                int32x4_t comb = vmlaq_s32(vmulq_s32(dot0, sc0), dot1, sc1);
                sum_d[m] = vfmaq_f32(sum_d[m], vcvtq_f32_s32(comb), vdupq_n_f32(xb[m][b].scale));
            }
        }
    }

    const float32x4_t df = load_fp16x4(p->d);
    for (int m = 0; m < M; ++m) {
        acc[m] = vfmaq_f32(acc[m], df, sum_d[m]);
    }
}

template <int M>
static inline void accum_q6k6_panel_m(const PackedQ6K6 *__restrict p,
                                      const BlockA8K *const xb[M],
                                      float32x4_t acc[M]) {
    const uint8x16_t m0f = vdupq_n_u8(0x0Fu);
    const uint8x16_t m03 = vdupq_n_u8(0x03u);
    const uint8x16_t m0c = vdupq_n_u8(0x0Cu);
    const uint8x16_t m30 = vdupq_n_u8(0x30u);
    const int8x16_t c32 = vdupq_n_s8(32);

    float32x4_t sum_d[M];
    for (int m = 0; m < M; ++m) sum_d[m] = vdupq_n_f32(0.0f);

    for (int g = 0; g < 4; ++g) {
        const uint8x16_t h0 = vld1q_u8(p->qh[g][0]);
        const uint8x16_t h1 = vld1q_u8(p->qh[g][1]);
        const uint8x16_t h2 = vld1q_u8(p->qh[g][2]);
        const uint8x16_t h3 = vld1q_u8(p->qh[g][3]);

        {
            const int b = 2 * g;
            const int s0 = 2 * b;
            const int s1 = 2 * b + 1;
            const int32x4_t sc0 = load_i8x4_s32(p->sc[s0]);
            const int32x4_t sc1 = load_i8x4_s32(p->sc[s1]);
            const uint8x16_t l0 = vld1q_u8(p->ql[b][0]);
            const uint8x16_t l1 = vld1q_u8(p->ql[b][1]);
            const uint8x16_t l2 = vld1q_u8(p->ql[b][2]);
            const uint8x16_t l3 = vld1q_u8(p->ql[b][3]);
            const int8x16_t w0_0 = vsubq_s8(vreinterpretq_s8_u8(vorrq_u8(vandq_u8(l0, m0f), vshlq_n_u8(vandq_u8(h0, m03), 4))), c32);
            const int8x16_t w0_1 = vsubq_s8(vreinterpretq_s8_u8(vorrq_u8(vandq_u8(l1, m0f), vshlq_n_u8(vandq_u8(h1, m03), 4))), c32);
            const int8x16_t w0_2 = vsubq_s8(vreinterpretq_s8_u8(vorrq_u8(vandq_u8(l2, m0f), vshlq_n_u8(vandq_u8(h2, m03), 4))), c32);
            const int8x16_t w0_3 = vsubq_s8(vreinterpretq_s8_u8(vorrq_u8(vandq_u8(l3, m0f), vshlq_n_u8(vandq_u8(h3, m03), 4))), c32);
            const int8x16_t w1_0 = vsubq_s8(vreinterpretq_s8_u8(vorrq_u8(vshrq_n_u8(l0, 4), vshlq_n_u8(vandq_u8(h0, m0c), 2))), c32);
            const int8x16_t w1_1 = vsubq_s8(vreinterpretq_s8_u8(vorrq_u8(vshrq_n_u8(l1, 4), vshlq_n_u8(vandq_u8(h1, m0c), 2))), c32);
            const int8x16_t w1_2 = vsubq_s8(vreinterpretq_s8_u8(vorrq_u8(vshrq_n_u8(l2, 4), vshlq_n_u8(vandq_u8(h2, m0c), 2))), c32);
            const int8x16_t w1_3 = vsubq_s8(vreinterpretq_s8_u8(vorrq_u8(vshrq_n_u8(l3, 4), vshlq_n_u8(vandq_u8(h3, m0c), 2))), c32);
            for (int m = 0; m < M; ++m) {
                const int8x16_t x0 = vld1q_s8(xb[m][b].q);
                const int8x16_t x1 = vld1q_s8(xb[m][b].q + 16);
                int32x4_t dot0 = reduce4_q6(dot16_s8_k(w0_0, x0), dot16_s8_k(w0_1, x0),
                                            dot16_s8_k(w0_2, x0), dot16_s8_k(w0_3, x0));
                int32x4_t dot1 = reduce4_q6(dot16_s8_k(w1_0, x1), dot16_s8_k(w1_1, x1),
                                            dot16_s8_k(w1_2, x1), dot16_s8_k(w1_3, x1));
                int32x4_t comb = vmlaq_s32(vmulq_s32(dot0, sc0), dot1, sc1);
                sum_d[m] = vfmaq_n_f32(sum_d[m], vcvtq_f32_s32(comb), xb[m][b].scale);
            }
        }
        {
            const int b = 2 * g + 1;
            const int s0 = 2 * b;
            const int s1 = 2 * b + 1;
            const int32x4_t sc0 = load_i8x4_s32(p->sc[s0]);
            const int32x4_t sc1 = load_i8x4_s32(p->sc[s1]);
            const uint8x16_t l0 = vld1q_u8(p->ql[b][0]);
            const uint8x16_t l1 = vld1q_u8(p->ql[b][1]);
            const uint8x16_t l2 = vld1q_u8(p->ql[b][2]);
            const uint8x16_t l3 = vld1q_u8(p->ql[b][3]);
            const int8x16_t w0_0 = vsubq_s8(vreinterpretq_s8_u8(vorrq_u8(vandq_u8(l0, m0f), vandq_u8(h0, m30))), c32);
            const int8x16_t w0_1 = vsubq_s8(vreinterpretq_s8_u8(vorrq_u8(vandq_u8(l1, m0f), vandq_u8(h1, m30))), c32);
            const int8x16_t w0_2 = vsubq_s8(vreinterpretq_s8_u8(vorrq_u8(vandq_u8(l2, m0f), vandq_u8(h2, m30))), c32);
            const int8x16_t w0_3 = vsubq_s8(vreinterpretq_s8_u8(vorrq_u8(vandq_u8(l3, m0f), vandq_u8(h3, m30))), c32);
            const int8x16_t w1_0 = vsubq_s8(vreinterpretq_s8_u8(vorrq_u8(vshrq_n_u8(l0, 4), vandq_u8(vshrq_n_u8(h0, 2), m30))), c32);
            const int8x16_t w1_1 = vsubq_s8(vreinterpretq_s8_u8(vorrq_u8(vshrq_n_u8(l1, 4), vandq_u8(vshrq_n_u8(h1, 2), m30))), c32);
            const int8x16_t w1_2 = vsubq_s8(vreinterpretq_s8_u8(vorrq_u8(vshrq_n_u8(l2, 4), vandq_u8(vshrq_n_u8(h2, 2), m30))), c32);
            const int8x16_t w1_3 = vsubq_s8(vreinterpretq_s8_u8(vorrq_u8(vshrq_n_u8(l3, 4), vandq_u8(vshrq_n_u8(h3, 2), m30))), c32);
            for (int m = 0; m < M; ++m) {
                const int8x16_t x0 = vld1q_s8(xb[m][b].q);
                const int8x16_t x1 = vld1q_s8(xb[m][b].q + 16);
                int32x4_t dot0 = reduce4_q6(dot16_s8_k(w0_0, x0), dot16_s8_k(w0_1, x0),
                                            dot16_s8_k(w0_2, x0), dot16_s8_k(w0_3, x0));
                int32x4_t dot1 = reduce4_q6(dot16_s8_k(w1_0, x1), dot16_s8_k(w1_1, x1),
                                            dot16_s8_k(w1_2, x1), dot16_s8_k(w1_3, x1));
                int32x4_t comb = vmlaq_s32(vmulq_s32(dot0, sc0), dot1, sc1);
                sum_d[m] = vfmaq_n_f32(sum_d[m], vcvtq_f32_s32(comb), xb[m][b].scale);
            }
        }
    }

    const float32x4_t df = load_fp16x4(p->d);
    for (int m = 0; m < M; ++m) {
        acc[m] = vfmaq_f32(acc[m], df, sum_d[m]);
    }
}

#endif  // __aarch64__

// Raw-pointer Q4_K / Q6_K packers (verbatim MiniCPM5 v6 layouts)
static inline void pack_q4k4_strip_raw(const uint8_t *base, size_t rb, size_t r0, size_t n_sb, PackedQ4K4 *dst) {
    const uint8_t *rows[4] = {
        base + (r0 + 0) * rb, base + (r0 + 1) * rb,
        base + (r0 + 2) * rb, base + (r0 + 3) * rb};
    for (size_t sb = 0; sb < n_sb; ++sb) {
        PackedQ4K4 &p = dst[sb];
        for (int r = 0; r < 4; ++r) {
            const auto *blk = reinterpret_cast<const minicpm5::scalar::BlockQ4K *>(
                rows[r] + sb * sizeof(minicpm5::scalar::BlockQ4K));
            p.d[r] = blk->d;
            p.dmin[r] = blk->dmin;
            for (int c = 0; c < 4; ++c) {
                uint8_t sc0, m0, sc1, m1;
                minicpm5::scalar::get_scale_min_k4(2 * c + 0, blk->scales, sc0, m0);
                minicpm5::scalar::get_scale_min_k4(2 * c + 1, blk->scales, sc1, m1);
                p.chunks[c].sc[0][r] = sc0;
                p.chunks[c].sc[1][r] = sc1;
                p.chunks[c].mn[0][r] = m0;
                p.chunks[c].mn[1][r] = m1;
                std::memcpy(p.chunks[c].qs[r], blk->qs + c * 32, 32);
            }
        }
    }
}

static inline void pack_q6k8_strip_raw(const uint8_t *base, size_t rb, size_t r0, size_t n_sb, PackedQ6K8 *dst) {
    const uint8_t *rows[4] = {
        base + (r0 + 0) * rb, base + (r0 + 1) * rb,
        base + (r0 + 2) * rb, base + (r0 + 3) * rb};
    for (size_t sb = 0; sb < n_sb; ++sb) {
        PackedQ6K8 &p = dst[sb];
        std::memset(p.pad, 0, sizeof(p.pad));
        for (int r = 0; r < 4; ++r) {
            const auto *blk = reinterpret_cast<const minicpm5::scalar::BlockQ6K *>(
                rows[r] + sb * sizeof(minicpm5::scalar::BlockQ6K));
            p.d[r] = blk->d;
            for (int s = 0; s < 16; ++s) p.sc[s][r] = blk->scales[s];
            const uint8_t *ql = blk->ql;
            const uint8_t *qh = blk->qh;
            for (int n = 0; n < 2; ++n) {
                const int base_sub = n * 8;
                for (int l = 0; l < 32; ++l) {
                    const int is = l / 16;
                    const int off = l % 16;
                    p.q[base_sub + is + 0][r][off] = int8_t((ql[l] & 0x0F) | (((qh[l] >> 0) & 3) << 4)) - 32;
                    p.q[base_sub + is + 2][r][off] = int8_t((ql[l + 32] & 0x0F) | (((qh[l] >> 2) & 3) << 4)) - 32;
                    p.q[base_sub + is + 4][r][off] = int8_t((ql[l] >> 4) | (((qh[l] >> 4) & 3) << 4)) - 32;
                    p.q[base_sub + is + 6][r][off] = int8_t((ql[l + 32] >> 4) | (((qh[l] >> 6) & 3) << 4)) - 32;
                }
                ql += 64;
                qh += 32;
            }
        }
    }
}

static inline void pack_q6k6_strip_raw(const uint8_t *base, size_t rb, size_t r0, size_t n_sb, PackedQ6K6 *dst) {
    const uint8_t *rows[4] = {
        base + (r0 + 0) * rb, base + (r0 + 1) * rb,
        base + (r0 + 2) * rb, base + (r0 + 3) * rb};
    for (size_t sb = 0; sb < n_sb; ++sb) {
        PackedQ6K6 &p = dst[sb];
        std::memset(p.pad, 0, sizeof(p.pad));
        for (int r = 0; r < 4; ++r) {
            const auto *blk = reinterpret_cast<const minicpm5::scalar::BlockQ6K *>(
                rows[r] + sb * sizeof(minicpm5::scalar::BlockQ6K));
            p.d[r] = blk->d;
            for (int s = 0; s < 16; ++s) p.sc[s][r] = blk->scales[s];
            uint8_t u6[16][16];
            const uint8_t *ql = blk->ql;
            const uint8_t *qh = blk->qh;
            for (int n = 0; n < 2; ++n) {
                const int base_sub = n * 8;
                for (int l = 0; l < 32; ++l) {
                    const int is = l / 16;
                    const int off = l % 16;
                    u6[base_sub + is + 0][off] = uint8_t((ql[l] & 0x0Fu) | (((qh[l] >> 0) & 3u) << 4));
                    u6[base_sub + is + 2][off] = uint8_t((ql[l + 32] & 0x0Fu) | (((qh[l] >> 2) & 3u) << 4));
                    u6[base_sub + is + 4][off] = uint8_t((ql[l] >> 4) | (((qh[l] >> 4) & 3u) << 4));
                    u6[base_sub + is + 6][off] = uint8_t((ql[l + 32] >> 4) | (((qh[l] >> 6) & 3u) << 4));
                }
                ql += 64;
                qh += 32;
            }
            for (int b = 0; b < 8; ++b) {
                for (int l = 0; l < 16; ++l) {
                    p.ql[b][r][l] = uint8_t((u6[2 * b][l] & 0x0Fu) | ((u6[2 * b + 1][l] & 0x0Fu) << 4));
                }
            }
            for (int g = 0; g < 4; ++g) {
                for (int l = 0; l < 16; ++l) {
                    p.qh[g][r][l] = uint8_t(((u6[4 * g + 0][l] >> 4) & 3u) |
                                            (((u6[4 * g + 1][l] >> 4) & 3u) << 2) |
                                            (((u6[4 * g + 2][l] >> 4) & 3u) << 4) |
                                            (((u6[4 * g + 3][l] >> 4) & 3u) << 6));
                }
            }
        }
    }
}

// Lossless embedding row extraction directly from PackedQ6K8 / PackedQ6K6 (LFM3_PLAN.md 5.2 C.2)
static inline void extract_row_q6k8(const PackedQ6K8 *panels, int cols, int row, float *out) {
    const int nb = cols / 256;
    const int g = row / 4;
    const int r = row & 3;
    const PackedQ6K8 *src = panels + size_t(g) * size_t(nb);
    for (int sb = 0; sb < nb; ++sb) {
        const float d = e2b::scalar::fp16_to_f32(src[sb].d[r]);
        for (int s = 0; s < 16; ++s) {
            const float sc = d * float(src[sb].sc[s][r]);
            const int8_t *q = src[sb].q[s][r];
            float *dst = out + sb * 256 + s * 16;
            for (int l = 0; l < 16; ++l) dst[l] = sc * float(q[l]);
        }
    }
}

static inline void extract_row_q6k6(const PackedQ6K6 *panels, int cols, int row, float *out) {
    const int nb = cols / 256;
    const int g = row / 4;
    const int r = row & 3;
    const PackedQ6K6 *src = panels + size_t(g) * size_t(nb);
    for (int sb = 0; sb < nb; ++sb) {
        const float d = e2b::scalar::fp16_to_f32(src[sb].d[r]);
        for (int g4 = 0; g4 < 4; ++g4) {
            for (int p2 = 0; p2 < 2; ++p2) {
                const int b = 2 * g4 + p2;
                const int s0 = 2 * b;
                const int s1 = 2 * b + 1;
                const int sh0 = p2 * 4 + 0;
                const int sh1 = p2 * 4 + 2;
                const float sc0 = d * float(src[sb].sc[s0][r]);
                const float sc1 = d * float(src[sb].sc[s1][r]);
                float *dst0 = out + sb * 256 + s0 * 16;
                float *dst1 = out + sb * 256 + s1 * 16;
                for (int l = 0; l < 16; ++l) {
                    const uint8_t ql = src[sb].ql[b][r][l];
                    const uint8_t qh = src[sb].qh[g4][r][l];
                    const int8_t q0 = int8_t((ql & 0x0Fu) | (((qh >> sh0) & 3u) << 4)) - 32;
                    const int8_t q1 = int8_t((ql >> 4) | (((qh >> sh1) & 3u) << 4)) - 32;
                    dst0[l] = sc0 * float(q0);
                    dst1[l] = sc1 * float(q1);
                }
            }
        }
    }
}

}  // namespace quant::neon
