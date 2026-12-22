#include "kernels/neon/minicpm5_kernels.hpp"

#include <algorithm>
#include <array>
#include <cmath>
#include <cstring>
#include <limits>
#include <vector>

#if defined(__aarch64__)
#include <arm_neon.h>
#endif

#include "kernels/scalar/minicpm5_quant.hpp"

namespace minicpm5::neon {

namespace {

static constexpr int kHeadDim = 128;
static constexpr int kNumQHeads = 16;
static constexpr int kNumKvHeads = 2;
static constexpr int kGqaGroup = kNumQHeads / kNumKvHeads;  // 8
static constexpr int kFlashBlock = 256;

static inline float fp16_to_f32_scalar(uint16_t h) {
    return scalar::fp16_to_f32(h);
}

template <typename Fn>
static inline void parallel_range(ThreadPool &pool, int begin, int end, Fn &&fn) {
    const int total = end - begin;
    if (total <= 0) return;
    pool.parallel_for([&](int tid, int nt) {
        const int i0 = begin + int((int64_t(total) * tid) / nt);
        const int i1 = begin + int((int64_t(total) * (tid + 1)) / nt);
        if (i0 < i1) fn(i0, i1);
    });
}

#if defined(__aarch64__)

struct I8Pair {
    int8x16_t lo;
    int8x16_t hi;
};

static inline I8Pair load_i8_pair(const int8_t *p) {
    return {vld1q_s8(p), vld1q_s8(p + 16)};
}

static inline float32x4_t load_fp16x4(const uint16_t *p) {
    return vcvt_f32_f16(vreinterpret_f16_u16(vld1_u16(p)));
}

static inline int32x4_t load_i8x4_s32(const int8_t *p) {
    uint32_t raw;
    std::memcpy(&raw, p, 4);
    int8x8_t s8 = vreinterpret_s8_u32(vdup_n_u32(raw));
    int16x8_t s16 = vmovl_s8(s8);
    return vmovl_s16(vget_low_s16(s16));
}

static inline int16x8_t dot16_s8(int8x16_t a, int8x16_t b) {
    return vmlal_high_s8(vmull_s8(vget_low_s8(a), vget_low_s8(b)), a, b);
}

// Dual-accumulator 32-element dot for M=1. Keep four products per lane.
static inline int16x8_t dot32_u4_s8_dual(int8x16_t w0, int8x16_t w1, I8Pair x) {
    int16x8_t a = vmull_s8(vget_low_s8(w0), vget_low_s8(x.lo));
    int16x8_t b = vmull_s8(vget_low_s8(w1), vget_low_s8(x.hi));
    a = vmlal_high_s8(a, w0, x.lo);
    b = vmlal_high_s8(b, w1, x.hi);
    return vaddq_s16(a, b);
}

// Single-accumulator 32-element dot for M=2. Keep four products per lane.
static inline int16x8_t dot32_u4_s8_compact(int8x16_t w0, int8x16_t w1, I8Pair x) {
    int16x8_t acc = vmull_s8(vget_low_s8(w0), vget_low_s8(x.lo));
    acc = vmlal_high_s8(acc, w0, x.lo);
    acc = vmlal_s8(acc, vget_low_s8(w1), vget_low_s8(x.hi));
    acc = vmlal_high_s8(acc, w1, x.hi);
    return acc;
}

// Q4_K only. Each lane contains 4 products. Two pairwise adds combine at
// most 16 products, bounded by 16 * 15 * 128 = 30720. Widen for the final sum.
static inline int32x4_t reduce4_q4(int16x8_t r0, int16x8_t r1, int16x8_t r2, int16x8_t r3) {
    return vpaddlq_s16(vpaddq_s16(vpaddq_s16(r0, r1), vpaddq_s16(r2, r3)));
}

[[maybe_unused]] static inline int32x4_t reduce4_s32(int32x4_t r0, int32x4_t r1, int32x4_t r2, int32x4_t r3) {
    return vpaddq_s32(vpaddq_s32(r0, r1), vpaddq_s32(r2, r3));
}

// Q6_K includes -32. Even for x=-128, four products fit in int16.
// Eight products may reach +32768, so widen before summing eight.
static inline int32x4_t reduce4_q6(int16x8_t r0, int16x8_t r1, int16x8_t r2, int16x8_t r3) {
    const int32x4_t lo = vpaddlq_s16(vpaddq_s16(r0, r1));
    const int32x4_t hi = vpaddlq_s16(vpaddq_s16(r2, r3));
    return vpaddq_s32(lo, hi);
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

// Overflow-free vectorized SiLU(g) * u = (g * sigmoid(g)) * u
static inline float32x4_t neon_silu_mul(float32x4_t g, float32x4_t u) {
    const float32x4_t zero = vdupq_n_f32(0.0f);
    const float32x4_t one = vdupq_n_f32(1.0f);
    float32x4_t neg_abs = vnegq_f32(vabsq_f32(g));
    float32x4_t e = neon_exp_f32(neg_abs);  // in (0, 1]
    uint32x4_t is_pos = vcgeq_f32(g, zero);
    float32x4_t num = vbslq_f32(is_pos, one, e);
    float32x4_t sig = vdivq_f32(num, vaddq_f32(one, e));
    return vmulq_f32(vmulq_f32(g, sig), u);
}

static inline void quantize_block32_neon_raw(const float *src, int8_t *dst_q, float &dst_scale, float &dst_sum_x) {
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
    // Use exact quantized sum (scale * sum(q[0..31])) so Q4_K's +d*sc*q and -dmin*mn cancel
    // quantization rounding bias identically (matches ggml Q8_K bsums)!
    dst_sum_x = dst_scale * float(vaddvq_s32(qsum));
}

static inline void quantize_block32_neon(const float *src, BlockA8K &dst) {
    quantize_block32_neon_raw(src, dst.q, dst.scale, dst.sum_x);
}

// Q4-C (v6): Streaming 592 B PackedQ4K4 + paired 80 B BlockA8K2 + scheduled mn/sc overlap (M = 1).
// Bit-exact to v5; saves 5-14% on Cortex-A53 by loading [sc, mn] contiguously before qs and
// accumulating sum_m while weight loads are in flight.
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
        const float32x4_t xmeta = vld1q_f32(xpair.meta);  // [scale0, sum0, scale1, sum1]

        // Start widening mn early (independent of dot products) and overlap with weight loads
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

// Inlined M=1 strip accumulator (no per-strip call overhead or PRFM line-fill contention on Cortex-A53)
static inline float32x4_t accum_q4k4_strip_m1(const PackedQ4K4 *__restrict p, int n_sb,
                                              const BlockA8K2 *__restrict xp) {
    float32x4_t acc = vdupq_n_f32(0.0f);
    for (int sb = 0; sb < n_sb; ++sb) {
        accum_q4k4_panel_m1(p + sb, xp + sb * 4, acc);
    }
    return acc;
}

// 4-row PackedQ4K4 panel accumulator (M = 2, streaming layout + BlockA8K2).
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

// Whole-strip M=2 Q4_K kernel: saves/restores d8-d15 ONCE per strip instead of once per panel!
__attribute__((noinline))
static void accum_q4k4_strip_m2(const PackedQ4K4 *__restrict p, int n_sb,
                                const BlockA8K2 *__restrict x0,
                                const BlockA8K2 *__restrict x1,
                                float32x4_t &acc0, float32x4_t &acc1) {
    for (int sb = 0; sb < n_sb; ++sb) {
        accum_q4k4_panel_m2(p + sb, x0 + sb * 4, x1 + sb * 4, acc0, acc1);
    }
}

// Generic M = 1..4 PackedQ4K4 panel accumulator:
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

// 4-row PackedQ6K8 panel accumulator (M = 1..4): int32-fused scale pairs -> 1 float FMA per 32 elems!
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
            int16x8_t a0 = dot16_s8(vld1q_s8(p->q[s0][0]), x0);
            int16x8_t a1 = dot16_s8(vld1q_s8(p->q[s0][1]), x0);
            int16x8_t a2 = dot16_s8(vld1q_s8(p->q[s0][2]), x0);
            int16x8_t a3 = dot16_s8(vld1q_s8(p->q[s0][3]), x0);
            int16x8_t b0 = dot16_s8(vld1q_s8(p->q[s1][0]), x1);
            int16x8_t b1 = dot16_s8(vld1q_s8(p->q[s1][1]), x1);
            int16x8_t b2 = dot16_s8(vld1q_s8(p->q[s1][2]), x1);
            int16x8_t b3 = dot16_s8(vld1q_s8(p->q[s1][3]), x1);
            int32x4_t dot0 = reduce4_q6(a0, a1, a2, a3);
            int32x4_t dot1 = reduce4_q6(b0, b1, b2, b3);
            int32x4_t comb = vmlaq_s32(vmulq_s32(dot0, sc0), dot1, sc1);
            sum_d[0] = vfmaq_f32(sum_d[0], vcvtq_f32_s32(comb), vdupq_n_f32(xb[0][b].scale));
        } else {
            // Load 4 rows of s0 (64 B) and s1 (64 B) once into registers, reuse across all M tokens!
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
                int32x4_t dot0 = reduce4_q6(dot16_s8(w0_0, x0),
                                          dot16_s8(w0_1, x0),
                                          dot16_s8(w0_2, x0),
                                          dot16_s8(w0_3, x0));
                int32x4_t dot1 = reduce4_q6(dot16_s8(w1_0, x1),
                                          dot16_s8(w1_1, x1),
                                          dot16_s8(w1_2, x1),
                                          dot16_s8(w1_3, x1));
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

// 4-row lossless compact 6-bit PackedQ6K6 panel accumulator (848 B, -23.2% DRAM traffic vs PackedQ6K8!)
// Bit-exact to PackedQ6K8: unpacks ql (4b) + qh (2b) -> signed int8 [-32..31] in NEON registers.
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

        // Pair b0 = 2*g (sub-blocks 4g+0, 4g+1)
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
                int32x4_t dot0 = reduce4_q6(dot16_s8(w0_0, x0), dot16_s8(w0_1, x0),
                                            dot16_s8(w0_2, x0), dot16_s8(w0_3, x0));
                int32x4_t dot1 = reduce4_q6(dot16_s8(w1_0, x1), dot16_s8(w1_1, x1),
                                            dot16_s8(w1_2, x1), dot16_s8(w1_3, x1));
                int32x4_t comb = vmlaq_s32(vmulq_s32(dot0, sc0), dot1, sc1);
                sum_d[m] = vfmaq_n_f32(sum_d[m], vcvtq_f32_s32(comb), xb[m][b].scale);
            }
        }
        // Pair b1 = 2*g + 1 (sub-blocks 4g+2, 4g+3)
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
                int32x4_t dot0 = reduce4_q6(dot16_s8(w0_0, x0), dot16_s8(w0_1, x0),
                                            dot16_s8(w0_2, x0), dot16_s8(w0_3, x0));
                int32x4_t dot1 = reduce4_q6(dot16_s8(w1_0, x1), dot16_s8(w1_1, x1),
                                            dot16_s8(w1_2, x1), dot16_s8(w1_3, x1));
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

static inline float dot_f32_f32_128(const float *q, const float *k) {
    float32x4_t a0 = vdupq_n_f32(0.0f), a1 = vdupq_n_f32(0.0f);
    float32x4_t a2 = vdupq_n_f32(0.0f), a3 = vdupq_n_f32(0.0f);
    for (int i = 0; i < 128; i += 16) {
        a0 = vfmaq_f32(a0, vld1q_f32(q + i + 0), vld1q_f32(k + i + 0));
        a1 = vfmaq_f32(a1, vld1q_f32(q + i + 4), vld1q_f32(k + i + 4));
        a2 = vfmaq_f32(a2, vld1q_f32(q + i + 8), vld1q_f32(k + i + 8));
        a3 = vfmaq_f32(a3, vld1q_f32(q + i + 12), vld1q_f32(k + i + 12));
    }
    return vaddvq_f32(vaddq_f32(vaddq_f32(a0, a1), vaddq_f32(a2, a3)));
}

static inline void axpy_f32_128(float *out, const float *v, float w) {
    const float32x4_t vw = vdupq_n_f32(w);
    for (int i = 0; i < 128; i += 16) {
        vst1q_f32(out + i + 0, vfmaq_f32(vld1q_f32(out + i + 0), vld1q_f32(v + i + 0), vw));
        vst1q_f32(out + i + 4, vfmaq_f32(vld1q_f32(out + i + 4), vld1q_f32(v + i + 4), vw));
        vst1q_f32(out + i + 8, vfmaq_f32(vld1q_f32(out + i + 8), vld1q_f32(v + i + 8), vw));
        vst1q_f32(out + i + 12, vfmaq_f32(vld1q_f32(out + i + 12), vld1q_f32(v + i + 12), vw));
    }
}

static inline void scale_128(float *out, float s) {
    const float32x4_t vs = vdupq_n_f32(s);
    for (int i = 0; i < 128; i += 16) {
        vst1q_f32(out + i + 0, vmulq_f32(vld1q_f32(out + i + 0), vs));
        vst1q_f32(out + i + 4, vmulq_f32(vld1q_f32(out + i + 4), vs));
        vst1q_f32(out + i + 8, vmulq_f32(vld1q_f32(out + i + 8), vs));
        vst1q_f32(out + i + 12, vmulq_f32(vld1q_f32(out + i + 12), vs));
    }
}

static inline void scale_copy_128(float *dst, const float *src, float s) {
    const float32x4_t vs = vdupq_n_f32(s);
    for (int i = 0; i < 128; i += 16) {
        vst1q_f32(dst + i + 0, vmulq_f32(vld1q_f32(src + i + 0), vs));
        vst1q_f32(dst + i + 4, vmulq_f32(vld1q_f32(src + i + 4), vs));
        vst1q_f32(dst + i + 8, vmulq_f32(vld1q_f32(src + i + 8), vs));
        vst1q_f32(dst + i + 12, vmulq_f32(vld1q_f32(src + i + 12), vs));
    }
}

#else  // Portable scalar fallback for non-AArch64 builds

static inline void quantize_block32_scalar_raw(const float *src, int8_t *dst_q, float &dst_scale, float &dst_sum_x) {
    float amax = 0.0f;
    float sum = 0.0f;
    for (int i = 0; i < 32; ++i) {
        amax = std::max(amax, std::fabs(src[i]));
        sum += src[i];
    }
    dst_sum_x = sum;
    if (amax == 0.0f) {
        dst_scale = 0.0f;
        std::memset(dst_q, 0, 32);
        return;
    }
    dst_scale = amax / 127.0f;
    const float inv = 127.0f / amax;
    int32_t qsum = 0;
    for (int i = 0; i < 32; ++i) {
        int q = int(std::lrintf(src[i] * inv));
        int8_t qc = int8_t(std::max(-127, std::min(127, q)));
        dst_q[i] = qc;
        qsum += qc;
    }
    dst_sum_x = dst_scale * float(qsum);
}

static inline void quantize_block32_scalar(const float *src, BlockA8K &dst) {
    quantize_block32_scalar_raw(src, dst.q, dst.scale, dst.sum_x);
}

static inline void accum_q4k4_panel_scalar(const PackedQ4K4 *p, const BlockA8K2 *xp, float acc[4]) {
    float sum_d[4] = {0, 0, 0, 0};
    float sum_m[4] = {0, 0, 0, 0};
    for (int c = 0; c < 4; ++c) {
        const auto &ch = p->chunks[c];
        const auto &a = xp[c];
        for (int r = 0; r < 4; ++r) {
            int32_t dot0 = 0, dot1 = 0;
            for (int l = 0; l < 32; ++l) {
                uint8_t u = ch.qs[r][l];
                dot0 += int32_t(u & 0x0Fu) * int32_t(a.q0[l]);
                dot1 += int32_t(u >> 4) * int32_t(a.q1[l]);
            }
            sum_d[r] += float(dot0) * float(ch.sc[0][r]) * a.meta[0];
            sum_m[r] += float(ch.mn[0][r]) * a.meta[1];
            sum_d[r] += float(dot1) * float(ch.sc[1][r]) * a.meta[2];
            sum_m[r] += float(ch.mn[1][r]) * a.meta[3];
        }
    }
    for (int r = 0; r < 4; ++r) {
        acc[r] += fp16_to_f32_scalar(p->d[r]) * sum_d[r] - fp16_to_f32_scalar(p->dmin[r]) * sum_m[r];
    }
}

static inline void accum_q6k8_panel_scalar(const PackedQ6K8 *p, const BlockA8K *xb, float acc[4]) {
    float sum_d[4] = {0, 0, 0, 0};
    for (int b = 0; b < 8; ++b) {
        const int s0 = 2 * b;
        const int s1 = 2 * b + 1;
        for (int r = 0; r < 4; ++r) {
            int32_t dot0 = 0, dot1 = 0;
            for (int l = 0; l < 16; ++l) {
                dot0 += int32_t(p->q[s0][r][l]) * int32_t(xb[b].q[l]);
                dot1 += int32_t(p->q[s1][r][l]) * int32_t(xb[b].q[16 + l]);
            }
            int32_t comb = dot0 * int32_t(p->sc[s0][r]) + dot1 * int32_t(p->sc[s1][r]);
            sum_d[r] += float(comb) * xb[b].scale;
        }
    }
    for (int r = 0; r < 4; ++r) acc[r] += fp16_to_f32_scalar(p->d[r]) * sum_d[r];
}

static inline void accum_q6k6_panel_scalar(const PackedQ6K6 *p, const BlockA8K *xb, float acc[4]) {
    float sum_d[4] = {0, 0, 0, 0};
    for (int g = 0; g < 4; ++g) {
        for (int p2 = 0; p2 < 2; ++p2) {
            const int b = 2 * g + p2;
            const int s0 = 2 * b;
            const int s1 = 2 * b + 1;
            const int shift0 = p2 * 4 + 0;
            const int shift1 = p2 * 4 + 2;
            for (int r = 0; r < 4; ++r) {
                int32_t dot0 = 0, dot1 = 0;
                for (int l = 0; l < 16; ++l) {
                    const uint8_t ql = p->ql[b][r][l];
                    const uint8_t qh = p->qh[g][r][l];
                    const int8_t q0 = int8_t((ql & 0x0Fu) | (((qh >> shift0) & 3u) << 4)) - 32;
                    const int8_t q1 = int8_t((ql >> 4) | (((qh >> shift1) & 3u) << 4)) - 32;
                    dot0 += int32_t(q0) * int32_t(xb[b].q[l]);
                    dot1 += int32_t(q1) * int32_t(xb[b].q[16 + l]);
                }
                int32_t comb = dot0 * int32_t(p->sc[s0][r]) + dot1 * int32_t(p->sc[s1][r]);
                sum_d[r] += float(comb) * xb[b].scale;
            }
        }
    }
    for (int r = 0; r < 4; ++r) acc[r] += fp16_to_f32_scalar(p->d[r]) * sum_d[r];
}

static inline float dot_f32_fp16_128(const float *q, const uint16_t *k16) {
    float s = 0.0f;
    for (int i = 0; i < 128; ++i) s += q[i] * fp16_to_f32_scalar(k16[i]);
    return s;
}
static inline void axpy_fp16_128(float *out, const uint16_t *v16, float w) {
    for (int i = 0; i < 128; ++i) out[i] += w * fp16_to_f32_scalar(v16[i]);
}
static inline float dot_f32_q8_128(const float *q, const int8_t *k8, const float *ks) {
    float s = 0.0f;
    for (int b = 0; b < 4; ++b) {
        float bs = 0.0f;
        for (int i = 0; i < 32; ++i) bs += q[b * 32 + i] * float(k8[b * 32 + i]);
        s += bs * ks[b];
    }
    return s;
}
static inline void axpy_q8_128(float *out, const int8_t *v8, const float *vs, float w) {
    for (int b = 0; b < 4; ++b) {
        const float ws = w * vs[b];
        for (int i = 0; i < 32; ++i) out[b * 32 + i] += ws * float(v8[b * 32 + i]);
    }
}
static inline float dot_f32_f32_128(const float *q, const float *k) {
    float s = 0.0f;
    for (int i = 0; i < 128; ++i) s += q[i] * k[i];
    return s;
}
static inline void axpy_f32_128(float *out, const float *v, float w) {
    for (int i = 0; i < 128; ++i) out[i] += w * v[i];
}
static inline void scale_128(float *out, float s) {
    for (int i = 0; i < 128; ++i) out[i] *= s;
}
static inline void scale_copy_128(float *dst, const float *src, float s) {
    for (int i = 0; i < 128; ++i) dst[i] = src[i] * s;
}

#endif  // __aarch64__

// Pack 4 consecutive Q4_K rows into `n_sb` streaming PackedQ4K4 panels (CPM5Q4K2)
static inline void pack_q4k4_strip(const TensorView &W, size_t r0, size_t n_sb, PackedQ4K4 *dst) {
    const uint8_t *row0 = W.row_ptr(r0 + 0);
    const uint8_t *row1 = W.row_ptr(r0 + 1);
    const uint8_t *row2 = W.row_ptr(r0 + 2);
    const uint8_t *row3 = W.row_ptr(r0 + 3);
    const uint8_t *rows[4] = {row0, row1, row2, row3};

    for (size_t sb = 0; sb < n_sb; ++sb) {
        PackedQ4K4 &p = dst[sb];
        for (int r = 0; r < 4; ++r) {
            const auto *blk = reinterpret_cast<const scalar::BlockQ4K *>(rows[r] + sb * sizeof(scalar::BlockQ4K));
            p.d[r] = blk->d;
            p.dmin[r] = blk->dmin;
            for (int c = 0; c < 4; ++c) {
                uint8_t sc0, m0, sc1, m1;
                scalar::get_scale_min_k4(2 * c + 0, blk->scales, sc0, m0);
                scalar::get_scale_min_k4(2 * c + 1, blk->scales, sc1, m1);
                p.chunks[c].sc[0][r] = sc0;
                p.chunks[c].sc[1][r] = sc1;
                p.chunks[c].mn[0][r] = m0;
                p.chunks[c].mn[1][r] = m1;
                std::memcpy(p.chunks[c].qs[r], blk->qs + c * 32, 32);
            }
        }
    }
}

// Pack 4 consecutive Q6_K rows into `n_sb` PackedQ6K8 panels
static inline void pack_q6k8_strip(const TensorView &W, size_t r0, size_t n_sb, PackedQ6K8 *dst) {
    const uint8_t *rows[4] = {
        W.row_ptr(r0 + 0), W.row_ptr(r0 + 1), W.row_ptr(r0 + 2), W.row_ptr(r0 + 3)};

    for (size_t sb = 0; sb < n_sb; ++sb) {
        PackedQ6K8 &p = dst[sb];
        std::memset(p.pad, 0, sizeof(p.pad));
        for (int r = 0; r < 4; ++r) {
            const auto *blk = reinterpret_cast<const scalar::BlockQ6K *>(rows[r] + sb * sizeof(scalar::BlockQ6K));
            p.d[r] = blk->d;
            for (int s = 0; s < 16; ++s) {
                p.sc[s][r] = blk->scales[s];
            }
            // Exact GGUF Q6_K unpack into [16 sub-blocks][16 signed int8 in -32..31]
            const uint8_t *ql = blk->ql;
            const uint8_t *qh = blk->qh;
            for (int n = 0; n < 2; ++n) {
                const int base_sub = n * 8;
                for (int l = 0; l < 32; ++l) {
                    const int is = l / 16;
                    const int off = l % 16;
                    const int8_t q1 = int8_t((ql[l] & 0x0F) | (((qh[l] >> 0) & 3) << 4)) - 32;
                    const int8_t q2 = int8_t((ql[l + 32] & 0x0F) | (((qh[l] >> 2) & 3) << 4)) - 32;
                    const int8_t q3 = int8_t((ql[l] >> 4) | (((qh[l] >> 4) & 3) << 4)) - 32;
                    const int8_t q4 = int8_t((ql[l + 32] >> 4) | (((qh[l] >> 6) & 3) << 4)) - 32;
                    p.q[base_sub + is + 0][r][off] = q1;
                    p.q[base_sub + is + 2][r][off] = q2;
                    p.q[base_sub + is + 4][r][off] = q3;
                    p.q[base_sub + is + 6][r][off] = q4;
                }
                ql += 64;
                qh += 32;
            }
        }
    }
}

// Pack 4 consecutive Q6_K rows into `n_sb` compact 6-bit PackedQ6K6 panels (848 B each, lossless)
static inline void pack_q6k6_strip(const TensorView &W, size_t r0, size_t n_sb, PackedQ6K6 *dst) {
    const uint8_t *rows[4] = {
        W.row_ptr(r0 + 0), W.row_ptr(r0 + 1), W.row_ptr(r0 + 2), W.row_ptr(r0 + 3)};

    for (size_t sb = 0; sb < n_sb; ++sb) {
        PackedQ6K6 &p = dst[sb];
        std::memset(p.pad, 0, sizeof(p.pad));
        for (int r = 0; r < 4; ++r) {
            const auto *blk = reinterpret_cast<const scalar::BlockQ6K *>(rows[r] + sb * sizeof(scalar::BlockQ6K));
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

template <int M>
static void matvec_q4k4_impl(const PackedQ4K4 *W, int rows, int cols,
                             const BlockA8K2 *const xs[M], float *const ys[M],
                             ThreadPool &pool) {
    const int n_strips = rows / 4;
    const int n_sb = cols / 256;
    parallel_range(pool, 0, n_strips, [&](int s0, int s1) {
        for (int s = s0; s < s1; ++s) {
            const PackedQ4K4 *p = W + size_t(s) * size_t(n_sb);
#if defined(__aarch64__)
            if constexpr (M == 1) {
                vst1q_f32(ys[0] + s * 4, accum_q4k4_strip_m1(p, n_sb, xs[0]));
            } else if constexpr (M == 2) {
                float32x4_t a0 = vdupq_n_f32(0.0f), a1 = vdupq_n_f32(0.0f);
                accum_q4k4_strip_m2(p, n_sb, xs[0], xs[1], a0, a1);
                vst1q_f32(ys[0] + s * 4, a0);
                vst1q_f32(ys[1] + s * 4, a1);
            } else if constexpr (M == 3) {
                float32x4_t a0 = vdupq_n_f32(0.0f), a1 = vdupq_n_f32(0.0f);
                accum_q4k4_strip_m2(p, n_sb, xs[0], xs[1], a0, a1);
                vst1q_f32(ys[0] + s * 4, a0);
                vst1q_f32(ys[1] + s * 4, a1);
                vst1q_f32(ys[2] + s * 4, accum_q4k4_strip_m1(p, n_sb, xs[2]));
            } else {
                float32x4_t a0 = vdupq_n_f32(0.0f), a1 = vdupq_n_f32(0.0f);
                float32x4_t a2 = vdupq_n_f32(0.0f), a3 = vdupq_n_f32(0.0f);
                accum_q4k4_strip_m2(p, n_sb, xs[0], xs[1], a0, a1);
                accum_q4k4_strip_m2(p, n_sb, xs[2], xs[3], a2, a3);
                vst1q_f32(ys[0] + s * 4, a0);
                vst1q_f32(ys[1] + s * 4, a1);
                vst1q_f32(ys[2] + s * 4, a2);
                vst1q_f32(ys[3] + s * 4, a3);
            }
#else
            float acc[M][4] = {};
            for (int sb = 0; sb < n_sb; ++sb) {
                for (int m = 0; m < M; ++m) accum_q4k4_panel_scalar(p + sb, xs[m] + sb * 4, acc[m]);
            }
            for (int m = 0; m < M; ++m) std::memcpy(ys[m] + s * 4, acc[m], 16);
#endif
        }
    });
}

// Hybrid Down Projection:
// - M <= 2: BlockA8K2[96] = 7.68-15.36 KiB fits in Cortex-A53's 32 KiB L1D -> pure linear scan wins.
// - M >= 3: K-tiling (kSbPerTile=4) keeps active slice inside L1D.
template <int M>
static void matvec_q4k4_down_impl(const PackedQ4K4 *W, int rows, int cols,
                                  const BlockA8K2 *const xs[M], float *const ys[M],
                                  ThreadPool &pool) {
    if constexpr (M <= 2) {
        matvec_q4k4_impl<M>(W, rows, cols, xs, ys, pool);
        return;
    } else {
        const int n_strips = rows / 4;
        const int n_sb = cols / 256;
        constexpr int kStripsPerTile = 16;
        constexpr int kSbPerTile = 4;
        const int n_rtiles = (n_strips + kStripsPerTile - 1) / kStripsPerTile;
        parallel_range(pool, 0, n_rtiles, [&](int rt0, int rt1) {
            for (int rt = rt0; rt < rt1; ++rt) {
                const int s_beg = rt * kStripsPerTile;
                const int s_end = std::min(s_beg + kStripsPerTile, n_strips);
                const int cnt = s_end - s_beg;
#if defined(__aarch64__)
                float32x4_t tile_acc[M][kStripsPerTile];
                for (int m = 0; m < M; ++m) {
                    for (int i = 0; i < cnt; ++i) tile_acc[m][i] = vdupq_n_f32(0.0f);
                }
                for (int kb = 0; kb < n_sb; kb += kSbPerTile) {
                    const int kb_end = std::min(kb + kSbPerTile, n_sb);
                    for (int i = 0; i < cnt; ++i) {
                        const PackedQ4K4 *row_p = W + size_t(s_beg + i) * size_t(n_sb);
                        float32x4_t acc[M];
                        for (int m = 0; m < M; ++m) acc[m] = tile_acc[m][i];
                        for (int sb = kb; sb < kb_end; ++sb) {
                            const BlockA8K2 *xb[M];
                            for (int m = 0; m < M; ++m) xb[m] = xs[m] + sb * 4;
                            accum_q4k4_panel_m<M>(row_p + sb, xb, acc);
                        }
                        for (int m = 0; m < M; ++m) tile_acc[m][i] = acc[m];
                    }
                }
                for (int m = 0; m < M; ++m) {
                    for (int i = 0; i < cnt; ++i) vst1q_f32(ys[m] + (s_beg + i) * 4, tile_acc[m][i]);
                }
#else
                float tile_acc[M][kStripsPerTile][4] = {};
                for (int kb = 0; kb < n_sb; kb += kSbPerTile) {
                    const int kb_end = std::min(kb + kSbPerTile, n_sb);
                    for (int i = 0; i < cnt; ++i) {
                        const PackedQ4K4 *row_p = W + size_t(s_beg + i) * size_t(n_sb);
                        for (int sb = kb; sb < kb_end; ++sb) {
                            for (int m = 0; m < M; ++m) accum_q4k4_panel_scalar(row_p + sb, xs[m] + sb * 4, tile_acc[m][i]);
                        }
                    }
                }
                for (int m = 0; m < M; ++m) {
                    for (int i = 0; i < cnt; ++i) std::memcpy(ys[m] + (s_beg + i) * 4, tile_acc[m][i], 16);
                }
#endif
            }
        });
    }
}

// Hybrid Q6K8 matvec (linear for M <= 2 or cols <= 2048; K-tiled for M >= 3 & cols > 2048)
template <int M>
static void matvec_q6k8_impl(const PackedQ6K8 *W, int rows, int cols,
                             const BlockA8K *const xs[M], float *const ys[M],
                             ThreadPool &pool) {
    const int n_strips = rows / 4;
    const int n_sb = cols / 256;
    if constexpr (M >= 3) {
        if (cols > 2048) {
            constexpr int kStripsPerTile = 16;
            constexpr int kSbPerTile = 4;
            const int n_rtiles = (n_strips + kStripsPerTile - 1) / kStripsPerTile;
            parallel_range(pool, 0, n_rtiles, [&](int rt0, int rt1) {
                for (int rt = rt0; rt < rt1; ++rt) {
                    const int s_beg = rt * kStripsPerTile;
                    const int s_end = std::min(s_beg + kStripsPerTile, n_strips);
                    const int cnt = s_end - s_beg;
#if defined(__aarch64__)
                    float32x4_t tile_acc[M][kStripsPerTile];
                    for (int m = 0; m < M; ++m) {
                        for (int i = 0; i < cnt; ++i) tile_acc[m][i] = vdupq_n_f32(0.0f);
                    }
                    for (int kb = 0; kb < n_sb; kb += kSbPerTile) {
                        const int kb_end = std::min(kb + kSbPerTile, n_sb);
                        for (int i = 0; i < cnt; ++i) {
                            const PackedQ6K8 *row_p = W + size_t(s_beg + i) * size_t(n_sb);
                            float32x4_t acc[M];
                            for (int m = 0; m < M; ++m) acc[m] = tile_acc[m][i];
                            for (int sb = kb; sb < kb_end; ++sb) {
                                const BlockA8K *xb[M];
                                for (int m = 0; m < M; ++m) xb[m] = xs[m] + sb * 8;
                                accum_q6k8_panel_m<M>(row_p + sb, xb, acc);
                            }
                            for (int m = 0; m < M; ++m) tile_acc[m][i] = acc[m];
                        }
                    }
                    for (int m = 0; m < M; ++m) {
                        for (int i = 0; i < cnt; ++i) vst1q_f32(ys[m] + (s_beg + i) * 4, tile_acc[m][i]);
                    }
#else
                    float tile_acc[M][kStripsPerTile][4] = {};
                    for (int kb = 0; kb < n_sb; kb += kSbPerTile) {
                        const int kb_end = std::min(kb + kSbPerTile, n_sb);
                        for (int i = 0; i < cnt; ++i) {
                            const PackedQ6K8 *row_p = W + size_t(s_beg + i) * size_t(n_sb);
                            for (int sb = kb; sb < kb_end; ++sb) {
                                for (int m = 0; m < M; ++m) accum_q6k8_panel_scalar(row_p + sb, xs[m] + sb * 8, tile_acc[m][i]);
                            }
                        }
                    }
                    for (int m = 0; m < M; ++m) {
                        for (int i = 0; i < cnt; ++i) std::memcpy(ys[m] + (s_beg + i) * 4, tile_acc[m][i], 16);
                    }
#endif
                }
            });
            return;
        }
    }
    parallel_range(pool, 0, n_strips, [&](int s0, int s1) {
        for (int s = s0; s < s1; ++s) {
            const PackedQ6K8 *p = W + size_t(s) * size_t(n_sb);
#if defined(__aarch64__)
            float32x4_t acc[M];
            for (int m = 0; m < M; ++m) acc[m] = vdupq_n_f32(0.0f);
            for (int sb = 0; sb < n_sb; ++sb) {
                const BlockA8K *xb[M];
                for (int m = 0; m < M; ++m) xb[m] = xs[m] + sb * 8;
                accum_q6k8_panel_m<M>(p + sb, xb, acc);
            }
            for (int m = 0; m < M; ++m) vst1q_f32(ys[m] + s * 4, acc[m]);
#else
            float acc[M][4] = {};
            for (int sb = 0; sb < n_sb; ++sb) {
                for (int m = 0; m < M; ++m) accum_q6k8_panel_scalar(p + sb, xs[m] + sb * 8, acc[m]);
            }
            for (int m = 0; m < M; ++m) std::memcpy(ys[m] + s * 4, acc[m], 16);
#endif
        }
    });
}

// Hybrid Q6K6 matvec (compact 848 B layout: linear for M <= 2 or cols <= 2048; K-tiled for M >= 3 & cols > 2048)
template <int M>
static void matvec_q6k6_impl(const PackedQ6K6 *W, int rows, int cols,
                             const BlockA8K *const xs[M], float *const ys[M],
                             ThreadPool &pool) {
    const int n_strips = rows / 4;
    const int n_sb = cols / 256;
    if constexpr (M >= 3) {
        if (cols > 2048) {
            constexpr int kStripsPerTile = 16;
            constexpr int kSbPerTile = 4;
            const int n_rtiles = (n_strips + kStripsPerTile - 1) / kStripsPerTile;
            parallel_range(pool, 0, n_rtiles, [&](int rt0, int rt1) {
                for (int rt = rt0; rt < rt1; ++rt) {
                    const int s_beg = rt * kStripsPerTile;
                    const int s_end = std::min(s_beg + kStripsPerTile, n_strips);
                    const int cnt = s_end - s_beg;
#if defined(__aarch64__)
                    float32x4_t tile_acc[M][kStripsPerTile];
                    for (int m = 0; m < M; ++m) {
                        for (int i = 0; i < cnt; ++i) tile_acc[m][i] = vdupq_n_f32(0.0f);
                    }
                    for (int kb = 0; kb < n_sb; kb += kSbPerTile) {
                        const int kb_end = std::min(kb + kSbPerTile, n_sb);
                        for (int i = 0; i < cnt; ++i) {
                            const PackedQ6K6 *row_p = W + size_t(s_beg + i) * size_t(n_sb);
                            float32x4_t acc[M];
                            for (int m = 0; m < M; ++m) acc[m] = tile_acc[m][i];
                            for (int sb = kb; sb < kb_end; ++sb) {
                                const BlockA8K *xb[M];
                                for (int m = 0; m < M; ++m) xb[m] = xs[m] + sb * 8;
                                accum_q6k6_panel_m<M>(row_p + sb, xb, acc);
                            }
                            for (int m = 0; m < M; ++m) tile_acc[m][i] = acc[m];
                        }
                    }
                    for (int m = 0; m < M; ++m) {
                        for (int i = 0; i < cnt; ++i) vst1q_f32(ys[m] + (s_beg + i) * 4, tile_acc[m][i]);
                    }
#else
                    float tile_acc[M][kStripsPerTile][4] = {};
                    for (int kb = 0; kb < n_sb; kb += kSbPerTile) {
                        const int kb_end = std::min(kb + kSbPerTile, n_sb);
                        for (int i = 0; i < cnt; ++i) {
                            const PackedQ6K6 *row_p = W + size_t(s_beg + i) * size_t(n_sb);
                            for (int sb = kb; sb < kb_end; ++sb) {
                                for (int m = 0; m < M; ++m) accum_q6k6_panel_scalar(row_p + sb, xs[m] + sb * 8, tile_acc[m][i]);
                            }
                        }
                    }
                    for (int m = 0; m < M; ++m) {
                        for (int i = 0; i < cnt; ++i) std::memcpy(ys[m] + (s_beg + i) * 4, tile_acc[m][i], 16);
                    }
#endif
                }
            });
            return;
        }
    }
    parallel_range(pool, 0, n_strips, [&](int s0, int s1) {
        for (int s = s0; s < s1; ++s) {
            const PackedQ6K6 *p = W + size_t(s) * size_t(n_sb);
#if defined(__aarch64__)
            float32x4_t acc[M];
            for (int m = 0; m < M; ++m) acc[m] = vdupq_n_f32(0.0f);
            for (int sb = 0; sb < n_sb; ++sb) {
                const BlockA8K *xb[M];
                for (int m = 0; m < M; ++m) xb[m] = xs[m] + sb * 8;
                accum_q6k6_panel_m<M>(p + sb, xb, acc);
            }
            for (int m = 0; m < M; ++m) vst1q_f32(ys[m] + s * 4, acc[m]);
#else
            float acc[M][4] = {};
            for (int sb = 0; sb < n_sb; ++sb) {
                for (int m = 0; m < M; ++m) accum_q6k6_panel_scalar(p + sb, xs[m] + sb * 8, acc[m]);
            }
            for (int m = 0; m < M; ++m) std::memcpy(ys[m] + s * 4, acc[m], 16);
#endif
        }
    });
}

// Fused Gate + Up (interleaved streaming PackedQ4K4) -> SiLU(gate)*up -> inline BlockA8K or BlockA8K2!
// Parallelized over 64-channel pairs (96 pairs for 6144 rows) so each thread owns both halves of BlockA8K2.
template <int M>
static void ffn_gate_up_silu_a8_impl(const PackedQ4K4 *W_gu, int rows, int cols,
                                     const BlockA8K2 *const xs[M],
                                     BlockA8K *const ys_a8[M],
                                     BlockA8K2 *const ys_a82[M],
                                     ThreadPool &pool) {
    const int n_pairs = rows / 64;   // 6144 / 64 = 96
    const int n_sb = cols / 256;     // 2048 / 256 = 8
    const bool write_a82 = (ys_a82 != nullptr && ys_a82[0] != nullptr);
    parallel_range(pool, 0, n_pairs, [&](int p0, int p1) {
        alignas(16) float buf[M][32];
        for (int pr = p0; pr < p1; ++pr) {
            for (int half = 0; half < 2; ++half) {
                const int b = pr * 2 + half;
                const int base_strip = b * 8;
                for (int sub = 0; sub < 8; ++sub) {
                    const int s = base_strip + sub;
                    const PackedQ4K4 *pg = W_gu + size_t(2 * s + 0) * size_t(n_sb);
                    const PackedQ4K4 *pu = W_gu + size_t(2 * s + 1) * size_t(n_sb);
#if defined(__aarch64__)
                    float32x4_t g[M], u[M];
                    if constexpr (M == 1) {
                        g[0] = accum_q4k4_strip_m1(pg, n_sb, xs[0]);
                        u[0] = accum_q4k4_strip_m1(pu, n_sb, xs[0]);
                    } else if constexpr (M == 2) {
                        g[0] = g[1] = vdupq_n_f32(0.0f);
                        u[0] = u[1] = vdupq_n_f32(0.0f);
                        accum_q4k4_strip_m2(pg, n_sb, xs[0], xs[1], g[0], g[1]);
                        accum_q4k4_strip_m2(pu, n_sb, xs[0], xs[1], u[0], u[1]);
                    } else {
                        for (int m = 0; m < M; ++m) {
                            g[m] = vdupq_n_f32(0.0f);
                            u[m] = vdupq_n_f32(0.0f);
                        }
                        for (int sb = 0; sb < n_sb; ++sb) {
                            const BlockA8K2 *xb[M];
                            for (int m = 0; m < M; ++m) xb[m] = xs[m] + sb * 4;
                            accum_q4k4_panel_m<M>(pg + sb, xb, g);
                        }
                        for (int sb = 0; sb < n_sb; ++sb) {
                            const BlockA8K2 *xb[M];
                            for (int m = 0; m < M; ++m) xb[m] = xs[m] + sb * 4;
                            accum_q4k4_panel_m<M>(pu + sb, xb, u);
                        }
                    }
                    for (int m = 0; m < M; ++m) {
                        vst1q_f32(buf[m] + sub * 4, neon_silu_mul(g[m], u[m]));
                    }
#else
                    float g[M][4] = {};
                    float u[M][4] = {};
                    for (int sb = 0; sb < n_sb; ++sb) {
                        for (int m = 0; m < M; ++m) accum_q4k4_panel_scalar(pg + sb, xs[m] + sb * 4, g[m]);
                    }
                    for (int sb = 0; sb < n_sb; ++sb) {
                        for (int m = 0; m < M; ++m) accum_q4k4_panel_scalar(pu + sb, xs[m] + sb * 4, u[m]);
                    }
                    for (int m = 0; m < M; ++m) {
                        for (int r = 0; r < 4; ++r) {
                            float gv = g[m][r];
                            float sig = 1.0f / (1.0f + std::exp(-gv));
                            buf[m][sub * 4 + r] = gv * sig * u[m][r];
                        }
                    }
#endif
                }
                for (int m = 0; m < M; ++m) {
                    if (write_a82) {
                        BlockA8K2 &dst = ys_a82[m][pr];
                        int8_t *dq = (half == 0) ? dst.q0 : dst.q1;
                        float &ds = dst.meta[half * 2 + 0];
                        float &dx = dst.meta[half * 2 + 1];
#if defined(__aarch64__)
                        quantize_block32_neon_raw(buf[m], dq, ds, dx);
#else
                        quantize_block32_scalar_raw(buf[m], dq, ds, dx);
#endif
                    } else {
#if defined(__aarch64__)
                        quantize_block32_neon(buf[m], ys_a8[m][b]);
#else
                        quantize_block32_scalar(buf[m], ys_a8[m][b]);
#endif
                    }
                }
            }
        }
    });
}

template <int M>
static void lm_head_q6k8_argmax_impl(const PackedQ6K8 *W, int vocab, int cols,
                                     const BlockA8K *const xs[M], int32_t out_ids[M],
                                     float *full_logits_m0_opt, ThreadPool &pool) {
    const int n_strips = vocab / 4;
    const int n_sb = cols / 256;
    const int nt = pool.num_threads();

    struct ThreadBest {
        float val[M];
        int32_t id[M];
        ThreadBest() {
            for (int m = 0; m < M; ++m) {
                val[m] = -std::numeric_limits<float>::infinity();
                id[m] = 0;
            }
        }
    };
    std::vector<ThreadBest> bests(static_cast<size_t>(nt));

    pool.parallel_for([&](int tid, int nthreads) {
        const int s0 = int((int64_t(n_strips) * tid) / nthreads);
        const int s1 = int((int64_t(n_strips) * (tid + 1)) / nthreads);
        ThreadBest &tb = bests[size_t(tid)];
        for (int s = s0; s < s1; ++s) {
            const PackedQ6K8 *p = W + size_t(s) * size_t(n_sb);
            alignas(16) float out4[M][4];
#if defined(__aarch64__)
            float32x4_t acc[M];
            for (int m = 0; m < M; ++m) acc[m] = vdupq_n_f32(0.0f);
            for (int sb = 0; sb < n_sb; ++sb) {
                const BlockA8K *xb[M];
                for (int m = 0; m < M; ++m) xb[m] = xs[m] + sb * 8;
                accum_q6k8_panel_m<M>(p + sb, xb, acc);
            }
            for (int m = 0; m < M; ++m) vst1q_f32(out4[m], acc[m]);
#else
            for (int m = 0; m < M; ++m) out4[m][0] = out4[m][1] = out4[m][2] = out4[m][3] = 0.0f;
            for (int sb = 0; sb < n_sb; ++sb) {
                for (int m = 0; m < M; ++m) accum_q6k8_panel_scalar(p + sb, xs[m] + sb * 8, out4[m]);
            }
#endif
            const int base_row = s * 4;
            if (full_logits_m0_opt) {
                std::memcpy(full_logits_m0_opt + base_row, out4[0], 16);
            }
            for (int m = 0; m < M; ++m) {
                for (int r = 0; r < 4; ++r) {
                    if (out4[m][r] > tb.val[m]) {
                        tb.val[m] = out4[m][r];
                        tb.id[m] = base_row + r;
                    }
                }
            }
        }
    });

    for (int m = 0; m < M; ++m) {
        float best_v = -std::numeric_limits<float>::infinity();
        int32_t best_id = 0;
        for (int t = 0; t < nt; ++t) {
            if (bests[size_t(t)].val[m] > best_v ||
                (bests[size_t(t)].val[m] == best_v && bests[size_t(t)].id[m] < best_id)) {
                best_v = bests[size_t(t)].val[m];
                best_id = bests[size_t(t)].id[m];
            }
        }
        out_ids[m] = best_id;
    }
}

template <int M>
static void lm_head_q6k6_argmax_impl(const PackedQ6K6 *W, int vocab, int cols,
                                     const BlockA8K *const xs[M], int32_t out_ids[M],
                                     float *full_logits_m0_opt, ThreadPool &pool) {
    const int n_strips = vocab / 4;
    const int n_sb = cols / 256;
    const int nt = pool.num_threads();

    struct ThreadBest {
        float val[M];
        int32_t id[M];
        ThreadBest() {
            for (int m = 0; m < M; ++m) {
                val[m] = -std::numeric_limits<float>::infinity();
                id[m] = 0;
            }
        }
    };
    std::vector<ThreadBest> bests(static_cast<size_t>(nt));

    pool.parallel_for([&](int tid, int nthreads) {
        const int s0 = int((int64_t(n_strips) * tid) / nthreads);
        const int s1 = int((int64_t(n_strips) * (tid + 1)) / nthreads);
        ThreadBest &tb = bests[size_t(tid)];
        for (int s = s0; s < s1; ++s) {
            const PackedQ6K6 *p = W + size_t(s) * size_t(n_sb);
            alignas(16) float out4[M][4];
#if defined(__aarch64__)
            float32x4_t acc[M];
            for (int m = 0; m < M; ++m) acc[m] = vdupq_n_f32(0.0f);
            for (int sb = 0; sb < n_sb; ++sb) {
                const BlockA8K *xb[M];
                for (int m = 0; m < M; ++m) xb[m] = xs[m] + sb * 8;
                accum_q6k6_panel_m<M>(p + sb, xb, acc);
            }
            for (int m = 0; m < M; ++m) vst1q_f32(out4[m], acc[m]);
#else
            for (int m = 0; m < M; ++m) out4[m][0] = out4[m][1] = out4[m][2] = out4[m][3] = 0.0f;
            for (int sb = 0; sb < n_sb; ++sb) {
                for (int m = 0; m < M; ++m) accum_q6k6_panel_scalar(p + sb, xs[m] + sb * 8, out4[m]);
            }
#endif
            const int base_row = s * 4;
            if (full_logits_m0_opt) std::memcpy(full_logits_m0_opt + base_row, out4[0], 16);
            for (int m = 0; m < M; ++m) {
                for (int r = 0; r < 4; ++r) {
                    if (out4[m][r] > tb.val[m]) {
                        tb.val[m] = out4[m][r];
                        tb.id[m] = base_row + r;
                    }
                }
            }
        }
    });

    for (int m = 0; m < M; ++m) {
        float best_v = -std::numeric_limits<float>::infinity();
        int32_t best_id = 0;
        for (int t = 0; t < nt; ++t) {
            if (bests[size_t(t)].val[m] > best_v ||
                (bests[size_t(t)].val[m] == best_v && bests[size_t(t)].id[m] < best_id)) {
                best_v = bests[size_t(t)].val[m];
                best_id = bests[size_t(t)].id[m];
            }
        }
        out_ids[m] = best_id;
    }
}

struct PartialAttnTile {
    float max_val = -std::numeric_limits<float>::infinity();
    float sum_exp = 0.0f;
    alignas(16) float acc[kHeadDim] = {};
};

static inline void merge_tiles_into_out(const PartialAttnTile *tiles, int n_tiles, float *out) {
    if (n_tiles <= 0) {
        std::memset(out, 0, kHeadDim * sizeof(float));
        return;
    }
    float gmax = tiles[0].max_val;
    for (int b = 1; b < n_tiles; ++b) {
        if (tiles[b].max_val > gmax) gmax = tiles[b].max_val;
    }
    float gsum = 0.0f;
    std::memset(out, 0, kHeadDim * sizeof(float));
    for (int b = 0; b < n_tiles; ++b) {
        if (tiles[b].sum_exp == 0.0f) continue;
        float w = std::exp(tiles[b].max_val - gmax);
        gsum += tiles[b].sum_exp * w;
        axpy_f32_128(out, tiles[b].acc, w);
    }
    if (gsum > 0.0f) scale_128(out, 1.0f / gsum);
}

static inline void dequant_fp16_128(const uint16_t *src, float *dst) {
#if defined(__aarch64__)
    for (int i = 0; i < 128; i += 16) {
        vst1q_f32(dst + i + 0, load_fp16x4(src + i + 0));
        vst1q_f32(dst + i + 4, load_fp16x4(src + i + 4));
        vst1q_f32(dst + i + 8, load_fp16x4(src + i + 8));
        vst1q_f32(dst + i + 12, load_fp16x4(src + i + 12));
    }
#else
    for (int i = 0; i < 128; ++i) dst[i] = fp16_to_f32_scalar(src[i]);
#endif
}

static inline void dequant_q8_128(const int8_t *q8, const float *qs, float *dst) {
#if defined(__aarch64__)
    for (int b = 0; b < 4; ++b) {
        const int8_t *qb = q8 + b * 32;
        float *ob = dst + b * 32;
        const float32x4_t vs = vdupq_n_f32(qs[b]);
        for (int i = 0; i < 32; i += 16) {
            int8x16_t v8 = vld1q_s8(qb + i);
            int16x8_t lo16 = vmovl_s8(vget_low_s8(v8));
            int16x8_t hi16 = vmovl_high_s8(v8);
            vst1q_f32(ob + i + 0, vmulq_f32(vcvtq_f32_s32(vmovl_s16(vget_low_s16(lo16))), vs));
            vst1q_f32(ob + i + 4, vmulq_f32(vcvtq_f32_s32(vmovl_high_s16(lo16)), vs));
            vst1q_f32(ob + i + 8, vmulq_f32(vcvtq_f32_s32(vmovl_s16(vget_low_s16(hi16))), vs));
            vst1q_f32(ob + i + 12, vmulq_f32(vcvtq_f32_s32(vmovl_high_s16(hi16)), vs));
        }
    }
#else
    for (int b = 0; b < 4; ++b) {
        for (int i = 0; i < 32; ++i) dst[b * 32 + i] = float(q8[b * 32 + i]) * qs[b];
    }
#endif
}

// Fused multi-head tile evaluation for a group of Q heads sharing the same KV head `kvh`:
// Dequantizes K[t] and V[t] ONCE into L1 (512 B) and reuses across all 4 or 8 Q heads!
// Contiguous scores[kFlashBlock][8] eliminates 1 KiB-strided L1D set conflicts on Cortex-A53.
static inline void compute_attn_group_tile(const Session &sess, int layer, int kvh,
                                           const float *q_base, int h_start, int n_heads,
                                           int t0, int t1, float scale,
                                           PartialAttnTile *tiles_out) {
    const int len = t1 - t0;
    alignas(16) float scores[kFlashBlock][8];
    alignas(16) float max_v[8];
    for (int h = 0; h < 8; ++h) max_v[h] = -std::numeric_limits<float>::infinity();
    alignas(16) float kv_buf[kHeadDim];

    if (sess.kv_precision() == KvPrecision::FP32) {
        for (int i = 0; i < len; ++i) {
            float ktmp[256];
            const float *krow = sess.read_k_f32(layer, t0 + i, ktmp) + kvh * kHeadDim;
            for (int h = 0; h < n_heads; ++h) {
                float sc = dot_f32_f32_128(q_base + (h_start + h) * kHeadDim, krow) * scale;
                scores[i][h] = sc;
                if (sc > max_v[h]) max_v[h] = sc;
            }
        }
    } else if (sess.is_q8()) {
        for (int i = 0; i < len; ++i) {
            dequant_q8_128(sess.k_q8_ptr(layer, t0 + i, kvh), sess.k_q8_scales(layer, t0 + i, kvh), kv_buf);
            for (int h = 0; h < n_heads; ++h) {
                float sc = dot_f32_f32_128(q_base + (h_start + h) * kHeadDim, kv_buf) * scale;
                scores[i][h] = sc;
                if (sc > max_v[h]) max_v[h] = sc;
            }
        }
    } else {
        for (int i = 0; i < len; ++i) {
            dequant_fp16_128(sess.k_fp16_ptr(layer, t0 + i, kvh), kv_buf);
            for (int h = 0; h < n_heads; ++h) {
                float sc = dot_f32_f32_128(q_base + (h_start + h) * kHeadDim, kv_buf) * scale;
                scores[i][h] = sc;
                if (sc > max_v[h]) max_v[h] = sc;
            }
        }
    }

    for (int h = 0; h < n_heads; ++h) {
        tiles_out[h].max_val = max_v[h];
        tiles_out[h].sum_exp = 0.0f;
        std::memset(tiles_out[h].acc, 0, sizeof(tiles_out[h].acc));
    }

    auto accum_v_heads = [&](const float *vrow, int i) {
#if defined(__aarch64__)
        alignas(16) float wbuf[8];
        float32x4_t w0 = neon_exp_f32(vsubq_f32(vld1q_f32(scores[i] + 0), vld1q_f32(max_v + 0)));
        vst1q_f32(wbuf + 0, w0);
        if (n_heads == 8) {
            float32x4_t w1 = neon_exp_f32(vsubq_f32(vld1q_f32(scores[i] + 4), vld1q_f32(max_v + 4)));
            vst1q_f32(wbuf + 4, w1);
        }
        for (int h = 0; h < n_heads; ++h) {
            tiles_out[h].sum_exp += wbuf[h];
            axpy_f32_128(tiles_out[h].acc, vrow, wbuf[h]);
        }
#else
        for (int h = 0; h < n_heads; ++h) {
            float w = std::exp(scores[i][h] - max_v[h]);
            tiles_out[h].sum_exp += w;
            axpy_f32_128(tiles_out[h].acc, vrow, w);
        }
#endif
    };

    if (sess.kv_precision() == KvPrecision::FP32) {
        for (int i = 0; i < len; ++i) {
            float vtmp[256];
            const float *vrow = sess.read_v_f32(layer, t0 + i, vtmp) + kvh * kHeadDim;
            accum_v_heads(vrow, i);
        }
    } else if (sess.is_q8()) {
        for (int i = 0; i < len; ++i) {
            dequant_q8_128(sess.v_q8_ptr(layer, t0 + i, kvh), sess.v_q8_scales(layer, t0 + i, kvh), kv_buf);
            accum_v_heads(kv_buf, i);
        }
    } else {
        for (int i = 0; i < len; ++i) {
            dequant_fp16_128(sess.v_fp16_ptr(layer, t0 + i, kvh), kv_buf);
            accum_v_heads(kv_buf, i);
        }
    }
}

}  // namespace

void rms_norm_f32(const float *x, const float *w, float *y, int n, float eps) {
#if defined(__aarch64__)
    float32x4_t s0 = vdupq_n_f32(0.0f), s1 = vdupq_n_f32(0.0f);
    float32x4_t s2 = vdupq_n_f32(0.0f), s3 = vdupq_n_f32(0.0f);
    int i = 0;
    for (; i + 16 <= n; i += 16) {
        float32x4_t a0 = vld1q_f32(x + i + 0);
        float32x4_t a1 = vld1q_f32(x + i + 4);
        float32x4_t a2 = vld1q_f32(x + i + 8);
        float32x4_t a3 = vld1q_f32(x + i + 12);
        s0 = vfmaq_f32(s0, a0, a0);
        s1 = vfmaq_f32(s1, a1, a1);
        s2 = vfmaq_f32(s2, a2, a2);
        s3 = vfmaq_f32(s3, a3, a3);
    }
    double ss = double(vaddvq_f32(vaddq_f32(vaddq_f32(s0, s1), vaddq_f32(s2, s3))));
    for (; i < n; ++i) ss += double(x[i]) * double(x[i]);
    const float inv = float(1.0 / std::sqrt(ss / double(n) + double(eps)));
    const float32x4_t vinv = vdupq_n_f32(inv);
    i = 0;
    for (; i + 16 <= n; i += 16) {
        vst1q_f32(y + i + 0, vmulq_f32(vmulq_f32(vld1q_f32(x + i + 0), vinv), vld1q_f32(w + i + 0)));
        vst1q_f32(y + i + 4, vmulq_f32(vmulq_f32(vld1q_f32(x + i + 4), vinv), vld1q_f32(w + i + 4)));
        vst1q_f32(y + i + 8, vmulq_f32(vmulq_f32(vld1q_f32(x + i + 8), vinv), vld1q_f32(w + i + 8)));
        vst1q_f32(y + i + 12, vmulq_f32(vmulq_f32(vld1q_f32(x + i + 12), vinv), vld1q_f32(w + i + 12)));
    }
    for (; i < n; ++i) y[i] = x[i] * inv * w[i];
#else
    double ss = 0.0;
    for (int i = 0; i < n; ++i) ss += double(x[i]) * double(x[i]);
    const float inv = float(1.0 / std::sqrt(ss / double(n) + double(eps)));
    for (int i = 0; i < n; ++i) y[i] = x[i] * inv * w[i];
#endif
}

void quantize_a8k(const float *x, BlockA8K *out, int n) {
    const int nb = n / 32;
    for (int b = 0; b < nb; ++b) {
#if defined(__aarch64__)
        quantize_block32_neon(x + b * 32, out[b]);
#else
        quantize_block32_scalar(x + b * 32, out[b]);
#endif
    }
}

void quantize_a8k2(const float *x, BlockA8K2 *out, int n) {
    const int np = n / 64;
    for (int p = 0; p < np; ++p) {
#if defined(__aarch64__)
        quantize_block32_neon_raw(x + p * 64 + 0, out[p].q0, out[p].meta[0], out[p].meta[1]);
        quantize_block32_neon_raw(x + p * 64 + 32, out[p].q1, out[p].meta[2], out[p].meta[3]);
#else
        quantize_block32_scalar_raw(x + p * 64 + 0, out[p].q0, out[p].meta[0], out[p].meta[1]);
        quantize_block32_scalar_raw(x + p * 64 + 32, out[p].q1, out[p].meta[2], out[p].meta[3]);
#endif
    }
}

void quantize_a8k_both(const float *x, BlockA8K *out_a8, BlockA8K2 *out_a82, int n) {
    const int np = n / 64;
    for (int p = 0; p < np; ++p) {
        BlockA8K &a0 = out_a8[2 * p + 0];
        BlockA8K &a1 = out_a8[2 * p + 1];
#if defined(__aarch64__)
        quantize_block32_neon(x + p * 64 + 0, a0);
        quantize_block32_neon(x + p * 64 + 32, a1);
#else
        quantize_block32_scalar(x + p * 64 + 0, a0);
        quantize_block32_scalar(x + p * 64 + 32, a1);
#endif
        std::memcpy(out_a82[p].q0, a0.q, 32);
        std::memcpy(out_a82[p].q1, a1.q, 32);
        out_a82[p].meta[0] = a0.scale;
        out_a82[p].meta[1] = a0.sum_x;
        out_a82[p].meta[2] = a1.scale;
        out_a82[p].meta[3] = a1.sum_x;
    }
}

void pack_q4_k_4rows(const TensorView &W, PackedQ4K4 *dst, ThreadPool &pool) {
    const int rows = int(W.ne[1]);
    const int cols = int(W.ne[0]);
    const int n_strips = rows / 4;
    const size_t n_sb = size_t(cols / 256);
    parallel_range(pool, 0, n_strips, [&](int s0, int s1) {
        for (int s = s0; s < s1; ++s) {
            pack_q4k4_strip(W, size_t(s) * 4, n_sb, dst + size_t(s) * n_sb);
        }
    });
}

void pack_q4_k_gate_up_interleaved(const TensorView &W_gate, const TensorView &W_up,
                                   PackedQ4K4 *dst, ThreadPool &pool) {
    const int rows = int(W_gate.ne[1]);
    const int cols = int(W_gate.ne[0]);
    const int n_strips = rows / 4;
    const size_t n_sb = size_t(cols / 256);
    parallel_range(pool, 0, n_strips, [&](int s0, int s1) {
        for (int s = s0; s < s1; ++s) {
            pack_q4k4_strip(W_gate, size_t(s) * 4, n_sb, dst + size_t(2 * s + 0) * n_sb);
            pack_q4k4_strip(W_up, size_t(s) * 4, n_sb, dst + size_t(2 * s + 1) * n_sb);
        }
    });
}

void pack_q6_k_8bit(const TensorView &W, PackedQ6K8 *dst, ThreadPool &pool) {
    const int rows = int(W.ne[1]);
    const int cols = int(W.ne[0]);
    const int n_strips = rows / 4;
    const size_t n_sb = size_t(cols / 256);
    parallel_range(pool, 0, n_strips, [&](int s0, int s1) {
        for (int s = s0; s < s1; ++s) {
            pack_q6k8_strip(W, size_t(s) * 4, n_sb, dst + size_t(s) * n_sb);
        }
    });
}

void pack_q6_k_6bit(const TensorView &W, PackedQ6K6 *dst, ThreadPool &pool) {
    const int rows = int(W.ne[1]);
    const int cols = int(W.ne[0]);
    const int n_strips = rows / 4;
    const size_t n_sb = size_t(cols / 256);
    parallel_range(pool, 0, n_strips, [&](int s0, int s1) {
        for (int s = s0; s < s1; ++s) {
            pack_q6k6_strip(W, size_t(s) * 4, n_sb, dst + size_t(s) * n_sb);
        }
    });
}

// Direct unpacked matvecs (fallback / reference)
void matvec_q4_k_f32(const TensorView &W, const float *x, float *y, ThreadPool &pool) {
    const int rows = int(W.ne[1]);
    const int cols = int(W.ne[0]);
    parallel_range(pool, 0, rows, [&](int r0, int r1) {
        for (int r = r0; r < r1; ++r) {
            y[r] = scalar::dot_q4_k_f32(W.row_ptr(size_t(r)), x, size_t(cols));
        }
    });
}

void matvec_q6_k_f32(const TensorView &W, const float *x, float *y, ThreadPool &pool) {
    const int rows = int(W.ne[1]);
    const int cols = int(W.ne[0]);
    parallel_range(pool, 0, rows, [&](int r0, int r1) {
        for (int r = r0; r < r1; ++r) {
            y[r] = scalar::dot_q6_k_f32(W.row_ptr(size_t(r)), x, size_t(cols));
        }
    });
}

void matvec_q4_k_a8(const TensorView &W, const BlockA8K *x, float *y, ThreadPool &pool) {
    const int rows = int(W.ne[1]);
    const int cols = int(W.ne[0]);
    const int n_sb = cols / 256;
    parallel_range(pool, 0, rows, [&](int r0, int r1) {
        for (int r = r0; r < r1; ++r) {
            const auto *blks = reinterpret_cast<const scalar::BlockQ4K *>(W.row_ptr(size_t(r)));
            float acc = 0.0f;
            for (int sb = 0; sb < n_sb; ++sb) {
                const scalar::BlockQ4K &b = blks[sb];
                const float d = fp16_to_f32_scalar(b.d);
                const float dmin = fp16_to_f32_scalar(b.dmin);
                float sum_d = 0.0f, sum_m = 0.0f;
                for (int c = 0; c < 4; ++c) {
                    uint8_t sc0, m0, sc1, m1;
                    scalar::get_scale_min_k4(2 * c + 0, b.scales, sc0, m0);
                    scalar::get_scale_min_k4(2 * c + 1, b.scales, sc1, m1);
                    const BlockA8K &a0 = x[sb * 8 + 2 * c + 0];
                    const BlockA8K &a1 = x[sb * 8 + 2 * c + 1];
                    const uint8_t *q = b.qs + c * 32;
                    int32_t dot0 = 0, dot1 = 0;
                    for (int l = 0; l < 32; ++l) {
                        dot0 += int32_t(q[l] & 0x0Fu) * int32_t(a0.q[l]);
                        dot1 += int32_t(q[l] >> 4) * int32_t(a1.q[l]);
                    }
                    sum_d += float(dot0) * float(sc0) * a0.scale + float(dot1) * float(sc1) * a1.scale;
                    sum_m += float(m0) * a0.sum_x + float(m1) * a1.sum_x;
                }
                acc += d * sum_d - dmin * sum_m;
            }
            y[r] = acc;
        }
    });
}

void matvec_q6_k_a8(const TensorView &W, const BlockA8K *x, float *y, ThreadPool &pool) {
    const int rows = int(W.ne[1]);
    const int cols = int(W.ne[0]);
    const int n_sb = cols / 256;
    parallel_range(pool, 0, rows, [&](int r0, int r1) {
        for (int r = r0; r < r1; ++r) {
            const auto *blks = reinterpret_cast<const scalar::BlockQ6K *>(W.row_ptr(size_t(r)));
            float acc = 0.0f;
            for (int sb = 0; sb < n_sb; ++sb) {
                const scalar::BlockQ6K &b = blks[sb];
                const float d = fp16_to_f32_scalar(b.d);
                float sum_d = 0.0f;
                const uint8_t *ql = b.ql;
                const uint8_t *qh = b.qh;
                const int8_t *sc = b.scales;
                for (int n = 0; n < 2; ++n) {
                    const int base_blk = sb * 8 + n * 4;
                    int32_t sub_dots[8] = {};
                    for (int l = 0; l < 32; ++l) {
                        const int is = l / 16;
                        const int off = l % 16;
                        const int8_t q1 = int8_t((ql[l] & 0x0F) | (((qh[l] >> 0) & 3) << 4)) - 32;
                        const int8_t q2 = int8_t((ql[l + 32] & 0x0F) | (((qh[l] >> 2) & 3) << 4)) - 32;
                        const int8_t q3 = int8_t((ql[l] >> 4) | (((qh[l] >> 4) & 3) << 4)) - 32;
                        const int8_t q4 = int8_t((ql[l + 32] >> 4) | (((qh[l] >> 6) & 3) << 4)) - 32;
                        sub_dots[is + 0] += int32_t(q1) * int32_t(x[base_blk + 0].q[is * 16 + off]);
                        sub_dots[is + 2] += int32_t(q2) * int32_t(x[base_blk + 1].q[is * 16 + off]);
                        sub_dots[is + 4] += int32_t(q3) * int32_t(x[base_blk + 2].q[is * 16 + off]);
                        sub_dots[is + 6] += int32_t(q4) * int32_t(x[base_blk + 3].q[is * 16 + off]);
                    }
                    for (int blk_i = 0; blk_i < 4; ++blk_i) {
                        int32_t comb = sub_dots[blk_i * 2 + 0] * int32_t(sc[blk_i * 2 + 0]) +
                                       sub_dots[blk_i * 2 + 1] * int32_t(sc[blk_i * 2 + 1]);
                        sum_d += float(comb) * x[base_blk + blk_i].scale;
                    }
                    ql += 64;
                    qh += 32;
                    sc += 8;
                }
                acc += d * sum_d;
            }
            y[r] = acc;
        }
    });
}

// Public M=1..4 wrappers (BlockA8K2)
void matvec_q4k4_m1(const PackedQ4K4 *W, int rows, int cols, const BlockA8K2 *x, float *y, ThreadPool &pool) {
    const BlockA8K2 *xs[1] = {x};
    float *ys[1] = {y};
    matvec_q4k4_impl<1>(W, rows, cols, xs, ys, pool);
}
void matvec_q4k4_m2(const PackedQ4K4 *W, int rows, int cols,
                    const BlockA8K2 *x0, const BlockA8K2 *x1, float *y0, float *y1, ThreadPool &pool) {
    const BlockA8K2 *xs[2] = {x0, x1};
    float *ys[2] = {y0, y1};
    matvec_q4k4_impl<2>(W, rows, cols, xs, ys, pool);
}
void matvec_q4k4_m3(const PackedQ4K4 *W, int rows, int cols,
                    const BlockA8K2 *x0, const BlockA8K2 *x1, const BlockA8K2 *x2,
                    float *y0, float *y1, float *y2, ThreadPool &pool) {
    const BlockA8K2 *xs[3] = {x0, x1, x2};
    float *ys[3] = {y0, y1, y2};
    matvec_q4k4_impl<3>(W, rows, cols, xs, ys, pool);
}
void matvec_q4k4_m4(const PackedQ4K4 *W, int rows, int cols,
                    const BlockA8K2 *x0, const BlockA8K2 *x1, const BlockA8K2 *x2, const BlockA8K2 *x3,
                    float *y0, float *y1, float *y2, float *y3, ThreadPool &pool) {
    const BlockA8K2 *xs[4] = {x0, x1, x2, x3};
    float *ys[4] = {y0, y1, y2, y3};
    matvec_q4k4_impl<4>(W, rows, cols, xs, ys, pool);
}

// Helper to run one strip range for Q4K4 across B tokens using whole-strip M=1/M=2 kernels
static inline void run_q4k4_strips_batch(const PackedQ4K4 *W, int s0, int s1, int n_sb,
                                         int B, const BlockA8K2 *const *xs, float *const *ys) {
    for (int s = s0; s < s1; ++s) {
        const PackedQ4K4 *p = W + size_t(s) * size_t(n_sb);
        int b = 0;
        for (; b + 2 <= B; b += 2) {
#if defined(__aarch64__)
            float32x4_t acc0 = vdupq_n_f32(0.0f), acc1 = vdupq_n_f32(0.0f);
            accum_q4k4_strip_m2(p, n_sb, xs[b], xs[b + 1], acc0, acc1);
            vst1q_f32(ys[b] + s * 4, acc0);
            vst1q_f32(ys[b + 1] + s * 4, acc1);
#else
            float acc0[4] = {}, acc1[4] = {};
            for (int sb = 0; sb < n_sb; ++sb) {
                accum_q4k4_panel_scalar(p + sb, xs[b] + sb * 4, acc0);
                accum_q4k4_panel_scalar(p + sb, xs[b + 1] + sb * 4, acc1);
            }
            std::memcpy(ys[b] + s * 4, acc0, 16);
            std::memcpy(ys[b + 1] + s * 4, acc1, 16);
#endif
        }
        if (b < B) {
#if defined(__aarch64__)
            vst1q_f32(ys[b] + s * 4, accum_q4k4_strip_m1(p, n_sb, xs[b]));
#else
            float acc0[4] = {};
            for (int sb = 0; sb < n_sb; ++sb) accum_q4k4_panel_scalar(p + sb, xs[b] + sb * 4, acc0);
            std::memcpy(ys[b] + s * 4, acc0, 16);
#endif
        }
    }
}

static inline void run_q6k8_strips_batch(const PackedQ6K8 *W, int s0, int s1, int n_sb,
                                         int B, const BlockA8K *const *xs, float *const *ys) {
    for (int s = s0; s < s1; ++s) {
        const PackedQ6K8 *p = W + size_t(s) * size_t(n_sb);
        int b = 0;
        for (; b + 2 <= B; b += 2) {
#if defined(__aarch64__)
            float32x4_t acc[2] = {vdupq_n_f32(0.0f), vdupq_n_f32(0.0f)};
            for (int sb = 0; sb < n_sb; ++sb) {
                const BlockA8K *xb[2] = {xs[b] + sb * 8, xs[b + 1] + sb * 8};
                accum_q6k8_panel_m<2>(p + sb, xb, acc);
            }
            vst1q_f32(ys[b] + s * 4, acc[0]);
            vst1q_f32(ys[b + 1] + s * 4, acc[1]);
#else
            float acc0[4] = {}, acc1[4] = {};
            for (int sb = 0; sb < n_sb; ++sb) {
                accum_q6k8_panel_scalar(p + sb, xs[b] + sb * 8, acc0);
                accum_q6k8_panel_scalar(p + sb, xs[b + 1] + sb * 8, acc1);
            }
            std::memcpy(ys[b] + s * 4, acc0, 16);
            std::memcpy(ys[b + 1] + s * 4, acc1, 16);
#endif
        }
        if (b < B) {
#if defined(__aarch64__)
            float32x4_t acc[1] = {vdupq_n_f32(0.0f)};
            for (int sb = 0; sb < n_sb; ++sb) {
                const BlockA8K *xb[1] = {xs[b] + sb * 8};
                accum_q6k8_panel_m<1>(p + sb, xb, acc);
            }
            vst1q_f32(ys[b] + s * 4, acc[0]);
#else
            float acc0[4] = {};
            for (int sb = 0; sb < n_sb; ++sb) accum_q6k8_panel_scalar(p + sb, xs[b] + sb * 8, acc0);
            std::memcpy(ys[b] + s * 4, acc0, 16);
#endif
        }
    }
}

static inline void run_q6k6_strips_batch(const PackedQ6K6 *W, int s0, int s1, int n_sb,
                                         int B, const BlockA8K *const *xs, float *const *ys) {
    for (int s = s0; s < s1; ++s) {
        const PackedQ6K6 *p = W + size_t(s) * size_t(n_sb);
        int b = 0;
        for (; b + 2 <= B; b += 2) {
#if defined(__aarch64__)
            float32x4_t acc[2] = {vdupq_n_f32(0.0f), vdupq_n_f32(0.0f)};
            for (int sb = 0; sb < n_sb; ++sb) {
                const BlockA8K *xb[2] = {xs[b] + sb * 8, xs[b + 1] + sb * 8};
                accum_q6k6_panel_m<2>(p + sb, xb, acc);
            }
            vst1q_f32(ys[b] + s * 4, acc[0]);
            vst1q_f32(ys[b + 1] + s * 4, acc[1]);
#else
            float acc0[4] = {}, acc1[4] = {};
            for (int sb = 0; sb < n_sb; ++sb) {
                accum_q6k6_panel_scalar(p + sb, xs[b] + sb * 8, acc0);
                accum_q6k6_panel_scalar(p + sb, xs[b + 1] + sb * 8, acc1);
            }
            std::memcpy(ys[b] + s * 4, acc0, 16);
            std::memcpy(ys[b + 1] + s * 4, acc1, 16);
#endif
        }
        if (b < B) {
#if defined(__aarch64__)
            float32x4_t acc[1] = {vdupq_n_f32(0.0f)};
            for (int sb = 0; sb < n_sb; ++sb) {
                const BlockA8K *xb[1] = {xs[b] + sb * 8};
                accum_q6k6_panel_m<1>(p + sb, xb, acc);
            }
            vst1q_f32(ys[b] + s * 4, acc[0]);
#else
            float acc0[4] = {};
            for (int sb = 0; sb < n_sb; ++sb) accum_q6k6_panel_scalar(p + sb, xs[b] + sb * 8, acc0);
            std::memcpy(ys[b] + s * 4, acc0, 16);
#endif
        }
    }
}

// Fast dedicated M=1 Q+K+V dispatch (Q4_K uses BlockA8K2, Q6_K-V uses BlockA8K)
void matvec_qkv_m1(const PackedQ4K4 *Wq, const PackedQ4K4 *Wk,
                   const PackedQ4K4 *Wv_q4, const PackedQ6K8 *Wv_q6, const PackedQ6K6 *Wv_q6c,
                   int q_rows, int kv_rows, int cols,
                   const BlockA8K2 *x_q4, const BlockA8K *x_q6,
                   float *yq, float *yk, float *yv, ThreadPool &pool) {
    const int q_strips = q_rows / 4;
    const int kv_strips = kv_rows / 4;
    const int n_sb = cols / 256;
    pool.parallel_for([&](int tid, int nt) {
        const int qs0 = int((int64_t(q_strips) * tid) / nt);
        const int qs1 = int((int64_t(q_strips) * (tid + 1)) / nt);
        for (int s = qs0; s < qs1; ++s) {
            const PackedQ4K4 *p = Wq + size_t(s) * size_t(n_sb);
#if defined(__aarch64__)
            vst1q_f32(yq + s * 4, accum_q4k4_strip_m1(p, n_sb, x_q4));
#else
            float acc[4] = {};
            for (int sb = 0; sb < n_sb; ++sb) accum_q4k4_panel_scalar(p + sb, x_q4 + sb * 4, acc);
            std::memcpy(yq + s * 4, acc, 16);
#endif
        }
        const int ks0 = int((int64_t(kv_strips) * tid) / nt);
        const int ks1 = int((int64_t(kv_strips) * (tid + 1)) / nt);
        for (int s = ks0; s < ks1; ++s) {
            const PackedQ4K4 *pk = Wk + size_t(s) * size_t(n_sb);
#if defined(__aarch64__)
            vst1q_f32(yk + s * 4, accum_q4k4_strip_m1(pk, n_sb, x_q4));
#else
            float acc[4] = {};
            for (int sb = 0; sb < n_sb; ++sb) accum_q4k4_panel_scalar(pk + sb, x_q4 + sb * 4, acc);
            std::memcpy(yk + s * 4, acc, 16);
#endif
        }
        if (Wv_q4) {
            for (int s = ks0; s < ks1; ++s) {
                const PackedQ4K4 *pv = Wv_q4 + size_t(s) * size_t(n_sb);
#if defined(__aarch64__)
                vst1q_f32(yv + s * 4, accum_q4k4_strip_m1(pv, n_sb, x_q4));
#else
                float acc[4] = {};
                for (int sb = 0; sb < n_sb; ++sb) accum_q4k4_panel_scalar(pv + sb, x_q4 + sb * 4, acc);
                std::memcpy(yv + s * 4, acc, 16);
#endif
            }
        } else if (Wv_q6c) {
            for (int s = ks0; s < ks1; ++s) {
                const PackedQ6K6 *pv = Wv_q6c + size_t(s) * size_t(n_sb);
#if defined(__aarch64__)
                float32x4_t acc[1] = {vdupq_n_f32(0.0f)};
                for (int sb = 0; sb < n_sb; ++sb) {
                    const BlockA8K *xb[1] = {x_q6 + sb * 8};
                    accum_q6k6_panel_m<1>(pv + sb, xb, acc);
                }
                vst1q_f32(yv + s * 4, acc[0]);
#else
                float acc[4] = {};
                for (int sb = 0; sb < n_sb; ++sb) accum_q6k6_panel_scalar(pv + sb, x_q6 + sb * 8, acc);
                std::memcpy(yv + s * 4, acc, 16);
#endif
            }
        } else {
            for (int s = ks0; s < ks1; ++s) {
                const PackedQ6K8 *pv = Wv_q6 + size_t(s) * size_t(n_sb);
#if defined(__aarch64__)
                float32x4_t acc[1] = {vdupq_n_f32(0.0f)};
                for (int sb = 0; sb < n_sb; ++sb) {
                    const BlockA8K *xb[1] = {x_q6 + sb * 8};
                    accum_q6k8_panel_m<1>(pv + sb, xb, acc);
                }
                vst1q_f32(yv + s * 4, acc[0]);
#else
                float acc[4] = {};
                for (int sb = 0; sb < n_sb; ++sb) accum_q6k8_panel_scalar(pv + sb, x_q6 + sb * 8, acc);
                std::memcpy(yv + s * 4, acc, 16);
#endif
            }
        }
    });
}

void matvec_qkv_batch(const PackedQ4K4 *Wq, const PackedQ4K4 *Wk,
                      const PackedQ4K4 *Wv_q4, const PackedQ6K8 *Wv_q6, const PackedQ6K6 *Wv_q6c,
                      int q_rows, int kv_rows, int cols, int B,
                      const BlockA8K2 *const *xs_q4, const BlockA8K *const *xs_q6,
                      float *const *yqs, float *const *yks, float *const *yvs, ThreadPool &pool) {
    if (B == 1) {
        matvec_qkv_m1(Wq, Wk, Wv_q4, Wv_q6, Wv_q6c, q_rows, kv_rows, cols,
                      xs_q4[0], xs_q6 ? xs_q6[0] : nullptr, yqs[0], yks[0], yvs[0], pool);
        return;
    }
    const int q_strips = q_rows / 4;
    const int kv_strips = kv_rows / 4;
    const int n_sb = cols / 256;
    pool.parallel_for([&](int tid, int nt) {
        const int qs0 = int((int64_t(q_strips) * tid) / nt);
        const int qs1 = int((int64_t(q_strips) * (tid + 1)) / nt);
        if (qs0 < qs1) run_q4k4_strips_batch(Wq, qs0, qs1, n_sb, B, xs_q4, yqs);

        const int ks0 = int((int64_t(kv_strips) * tid) / nt);
        const int ks1 = int((int64_t(kv_strips) * (tid + 1)) / nt);
        if (ks0 < ks1) {
            run_q4k4_strips_batch(Wk, ks0, ks1, n_sb, B, xs_q4, yks);
            if (Wv_q4) run_q4k4_strips_batch(Wv_q4, ks0, ks1, n_sb, B, xs_q4, yvs);
            else if (Wv_q6c) run_q6k6_strips_batch(Wv_q6c, ks0, ks1, n_sb, B, xs_q6, yvs);
            else run_q6k8_strips_batch(Wv_q6, ks0, ks1, n_sb, B, xs_q6, yvs);
        }
    });
}

// K-tiled B=4..16 prefill Down Projection (4 strips x 2 panels x B tokens < 20 KiB L1D)
void matvec_q4k4_prefill_batch(const PackedQ4K4 *W, int rows, int cols, int B,
                               const BlockA8K2 *const *xs, float *const *ys, ThreadPool &pool) {
    const int n_strips = rows / 4;
    const int n_sb = cols / 256;
    if (cols > 2048 && B >= 4) {
        constexpr int kTileStrips = 4;
        constexpr int kTileSb = 2;
        const int n_tiles = (n_strips + kTileStrips - 1) / kTileStrips;
        parallel_range(pool, 0, n_tiles, [&](int t0, int t1) {
            for (int t = t0; t < t1; ++t) {
                const int s_beg = t * kTileStrips;
                const int s_end = std::min(s_beg + kTileStrips, n_strips);
                const int cnt = s_end - s_beg;
#if defined(__aarch64__)
                float32x4_t acc[16][kTileStrips];
                for (int b = 0; b < B; ++b)
                    for (int i = 0; i < cnt; ++i) acc[b][i] = vdupq_n_f32(0.0f);
                for (int kb = 0; kb < n_sb; kb += kTileSb) {
                    const int klen = std::min(kTileSb, n_sb - kb);
                    for (int i = 0; i < cnt; ++i) {
                        const PackedQ4K4 *p = W + size_t(s_beg + i) * size_t(n_sb) + kb;
                        int b = 0;
                        for (; b + 2 <= B; b += 2) {
                            accum_q4k4_strip_m2(p, klen, xs[b] + kb * 4, xs[b + 1] + kb * 4, acc[b][i], acc[b + 1][i]);
                        }
                        if (b < B) {
                            for (int sb = 0; sb < klen; ++sb) {
                                accum_q4k4_panel_m1(p + sb, xs[b] + (kb + sb) * 4, acc[b][i]);
                            }
                        }
                    }
                }
                for (int b = 0; b < B; ++b)
                    for (int i = 0; i < cnt; ++i) vst1q_f32(ys[b] + (s_beg + i) * 4, acc[b][i]);
#else
                float acc[16][kTileStrips][4] = {};
                for (int kb = 0; kb < n_sb; kb += kTileSb) {
                    const int kb_end = std::min(kb + kTileSb, n_sb);
                    for (int i = 0; i < cnt; ++i) {
                        const PackedQ4K4 *row_p = W + size_t(s_beg + i) * size_t(n_sb);
                        for (int b = 0; b < B; ++b)
                            for (int sb = kb; sb < kb_end; ++sb)
                                accum_q4k4_panel_scalar(row_p + sb, xs[b] + sb * 4, acc[b][i]);
                    }
                }
                for (int b = 0; b < B; ++b)
                    for (int i = 0; i < cnt; ++i) std::memcpy(ys[b] + (s_beg + i) * 4, acc[b][i], 16);
#endif
            }
        });
        return;
    }
    parallel_range(pool, 0, n_strips, [&](int s0, int s1) {
        run_q4k4_strips_batch(W, s0, s1, n_sb, B, xs, ys);
    });
}

void matvec_q6k8_prefill_batch(const PackedQ6K8 *W, int rows, int cols, int B,
                               const BlockA8K *const *xs, float *const *ys, ThreadPool &pool) {
    const int n_strips = rows / 4;
    const int n_sb = cols / 256;
    if (cols > 2048 && B >= 4) {
        constexpr int kTileStrips = 4;
        constexpr int kTileSb = 2;
        const int n_tiles = (n_strips + kTileStrips - 1) / kTileStrips;
        parallel_range(pool, 0, n_tiles, [&](int t0, int t1) {
            for (int t = t0; t < t1; ++t) {
                const int s_beg = t * kTileStrips;
                const int s_end = std::min(s_beg + kTileStrips, n_strips);
                const int cnt = s_end - s_beg;
#if defined(__aarch64__)
                float32x4_t acc[16][kTileStrips];
                for (int b = 0; b < B; ++b)
                    for (int i = 0; i < cnt; ++i) acc[b][i] = vdupq_n_f32(0.0f);
                for (int kb = 0; kb < n_sb; kb += kTileSb) {
                    const int kb_end = std::min(kb + kTileSb, n_sb);
                    for (int i = 0; i < cnt; ++i) {
                        const PackedQ6K8 *row_p = W + size_t(s_beg + i) * size_t(n_sb);
                        int b = 0;
                        for (; b + 2 <= B; b += 2) {
                            float32x4_t pair_acc[2] = {acc[b][i], acc[b + 1][i]};
                            for (int sb = kb; sb < kb_end; ++sb) {
                                const BlockA8K *xb[2] = {xs[b] + sb * 8, xs[b + 1] + sb * 8};
                                accum_q6k8_panel_m<2>(row_p + sb, xb, pair_acc);
                            }
                            acc[b][i] = pair_acc[0];
                            acc[b + 1][i] = pair_acc[1];
                        }
                        if (b < B) {
                            float32x4_t single_acc[1] = {acc[b][i]};
                            for (int sb = kb; sb < kb_end; ++sb) {
                                const BlockA8K *xb[1] = {xs[b] + sb * 8};
                                accum_q6k8_panel_m<1>(row_p + sb, xb, single_acc);
                            }
                            acc[b][i] = single_acc[0];
                        }
                    }
                }
                for (int b = 0; b < B; ++b)
                    for (int i = 0; i < cnt; ++i) vst1q_f32(ys[b] + (s_beg + i) * 4, acc[b][i]);
#else
                float acc[16][kTileStrips][4] = {};
                for (int kb = 0; kb < n_sb; kb += kTileSb) {
                    const int kb_end = std::min(kb + kTileSb, n_sb);
                    for (int i = 0; i < cnt; ++i) {
                        const PackedQ6K8 *row_p = W + size_t(s_beg + i) * size_t(n_sb);
                        for (int b = 0; b < B; ++b)
                            for (int sb = kb; sb < kb_end; ++sb)
                                accum_q6k8_panel_scalar(row_p + sb, xs[b] + sb * 8, acc[b][i]);
                    }
                }
                for (int b = 0; b < B; ++b)
                    for (int i = 0; i < cnt; ++i) std::memcpy(ys[b] + (s_beg + i) * 4, acc[b][i], 16);
#endif
            }
        });
        return;
    }
    parallel_range(pool, 0, n_strips, [&](int s0, int s1) {
        run_q6k8_strips_batch(W, s0, s1, n_sb, B, xs, ys);
    });
}

void matvec_q6k6_prefill_batch(const PackedQ6K6 *W, int rows, int cols, int B,
                               const BlockA8K *const *xs, float *const *ys, ThreadPool &pool) {
    const int n_strips = rows / 4;
    const int n_sb = cols / 256;
    if (cols > 2048 && B >= 4) {
        constexpr int kTileStrips = 4;
        constexpr int kTileSb = 2;
        const int n_tiles = (n_strips + kTileStrips - 1) / kTileStrips;
        parallel_range(pool, 0, n_tiles, [&](int t0, int t1) {
            for (int t = t0; t < t1; ++t) {
                const int s_beg = t * kTileStrips;
                const int s_end = std::min(s_beg + kTileStrips, n_strips);
                const int cnt = s_end - s_beg;
#if defined(__aarch64__)
                float32x4_t acc[16][kTileStrips];
                for (int b = 0; b < B; ++b)
                    for (int i = 0; i < cnt; ++i) acc[b][i] = vdupq_n_f32(0.0f);
                for (int kb = 0; kb < n_sb; kb += kTileSb) {
                    const int kb_end = std::min(kb + kTileSb, n_sb);
                    for (int i = 0; i < cnt; ++i) {
                        const PackedQ6K6 *row_p = W + size_t(s_beg + i) * size_t(n_sb);
                        int b = 0;
                        for (; b + 2 <= B; b += 2) {
                            float32x4_t pair_acc[2] = {acc[b][i], acc[b + 1][i]};
                            for (int sb = kb; sb < kb_end; ++sb) {
                                const BlockA8K *xb[2] = {xs[b] + sb * 8, xs[b + 1] + sb * 8};
                                accum_q6k6_panel_m<2>(row_p + sb, xb, pair_acc);
                            }
                            acc[b][i] = pair_acc[0];
                            acc[b + 1][i] = pair_acc[1];
                        }
                        if (b < B) {
                            float32x4_t single_acc[1] = {acc[b][i]};
                            for (int sb = kb; sb < kb_end; ++sb) {
                                const BlockA8K *xb[1] = {xs[b] + sb * 8};
                                accum_q6k6_panel_m<1>(row_p + sb, xb, single_acc);
                            }
                            acc[b][i] = single_acc[0];
                        }
                    }
                }
                for (int b = 0; b < B; ++b)
                    for (int i = 0; i < cnt; ++i) vst1q_f32(ys[b] + (s_beg + i) * 4, acc[b][i]);
#else
                float acc[16][kTileStrips][4] = {};
                for (int kb = 0; kb < n_sb; kb += kTileSb) {
                    const int kb_end = std::min(kb + kTileSb, n_sb);
                    for (int i = 0; i < cnt; ++i) {
                        const PackedQ6K6 *row_p = W + size_t(s_beg + i) * size_t(n_sb);
                        for (int b = 0; b < B; ++b)
                            for (int sb = kb; sb < kb_end; ++sb)
                                accum_q6k6_panel_scalar(row_p + sb, xs[b] + sb * 8, acc[b][i]);
                    }
                }
                for (int b = 0; b < B; ++b)
                    for (int i = 0; i < cnt; ++i) std::memcpy(ys[b] + (s_beg + i) * 4, acc[b][i], 16);
#endif
            }
        });
        return;
    }
    parallel_range(pool, 0, n_strips, [&](int s0, int s1) {
        run_q6k6_strips_batch(W, s0, s1, n_sb, B, xs, ys);
    });
}

void ffn_gate_up_silu_a8_prefill_batch(const PackedQ4K4 *W_gu, int rows, int cols, int B,
                                       const BlockA8K2 *const *xs,
                                       BlockA8K *const *ys_a8, BlockA8K2 *const *ys_a82, ThreadPool &pool) {
    const int n_pairs = rows / 64;
    const int n_sb = cols / 256;
    const bool write_a82 = (ys_a82 != nullptr && ys_a82[0] != nullptr);
    parallel_range(pool, 0, n_pairs, [&](int p0, int p1) {
        alignas(16) float buf[16][32];
        alignas(16) float g_tmp[16][4];
        alignas(16) float u_tmp[16][4];
        for (int pr = p0; pr < p1; ++pr) {
            for (int half = 0; half < 2; ++half) {
                const int blk = pr * 2 + half;
                const int base_strip = blk * 8;
                for (int sub = 0; sub < 8; ++sub) {
                    const int s = base_strip + sub;
                    const PackedQ4K4 *pg = W_gu + size_t(2 * s + 0) * size_t(n_sb);
                    const PackedQ4K4 *pu = W_gu + size_t(2 * s + 1) * size_t(n_sb);
                    for (int b = 0; b + 2 <= B; b += 2) {
#if defined(__aarch64__)
                        float32x4_t g0 = vdupq_n_f32(0.0f), g1 = vdupq_n_f32(0.0f);
                        accum_q4k4_strip_m2(pg, n_sb, xs[b], xs[b + 1], g0, g1);
                        vst1q_f32(g_tmp[b], g0);
                        vst1q_f32(g_tmp[b + 1], g1);
#else
                        float g0[4] = {}, g1[4] = {};
                        for (int sb = 0; sb < n_sb; ++sb) {
                            accum_q4k4_panel_scalar(pg + sb, xs[b] + sb * 4, g0);
                            accum_q4k4_panel_scalar(pg + sb, xs[b + 1] + sb * 4, g1);
                        }
                        std::memcpy(g_tmp[b], g0, 16);
                        std::memcpy(g_tmp[b + 1], g1, 16);
#endif
                    }
                    for (int b = 0; b + 2 <= B; b += 2) {
#if defined(__aarch64__)
                        float32x4_t u0 = vdupq_n_f32(0.0f), u1 = vdupq_n_f32(0.0f);
                        accum_q4k4_strip_m2(pu, n_sb, xs[b], xs[b + 1], u0, u1);
                        vst1q_f32(u_tmp[b], u0);
                        vst1q_f32(u_tmp[b + 1], u1);
#else
                        float u0[4] = {}, u1[4] = {};
                        for (int sb = 0; sb < n_sb; ++sb) {
                            accum_q4k4_panel_scalar(pu + sb, xs[b] + sb * 4, u0);
                            accum_q4k4_panel_scalar(pu + sb, xs[b + 1] + sb * 4, u1);
                        }
                        std::memcpy(u_tmp[b], u0, 16);
                        std::memcpy(u_tmp[b + 1], u1, 16);
#endif
                    }
                    for (int b = 0; b < B; ++b) {
#if defined(__aarch64__)
                        vst1q_f32(buf[b] + sub * 4, neon_silu_mul(vld1q_f32(g_tmp[b]), vld1q_f32(u_tmp[b])));
#else
                        for (int r = 0; r < 4; ++r) {
                            float gv = g_tmp[b][r];
                            buf[b][sub * 4 + r] = gv * (1.0f / (1.0f + std::exp(-gv))) * u_tmp[b][r];
                        }
#endif
                    }
                }
                for (int b = 0; b < B; ++b) {
                    if (write_a82) {
                        BlockA8K2 &dst = ys_a82[b][pr];
                        int8_t *dq = (half == 0) ? dst.q0 : dst.q1;
                        float &ds = dst.meta[half * 2 + 0];
                        float &dx = dst.meta[half * 2 + 1];
#if defined(__aarch64__)
                        quantize_block32_neon_raw(buf[b], dq, ds, dx);
#else
                        quantize_block32_scalar_raw(buf[b], dq, ds, dx);
#endif
                    } else {
#if defined(__aarch64__)
                        quantize_block32_neon(buf[b], ys_a8[b][blk]);
#else
                        quantize_block32_scalar(buf[b], ys_a8[b][blk]);
#endif
                    }
                }
            }
        }
    });
}

void ffn_gate_up_silu_a8_m1(const PackedQ4K4 *W_gu, int rows, int cols,
                            const BlockA8K2 *x, BlockA8K *y_a8, BlockA8K2 *y_a82, ThreadPool &pool) {
    const BlockA8K2 *xs[1] = {x};
    BlockA8K *ys[1] = {y_a8};
    BlockA8K2 *ys2[1] = {y_a82};
    ffn_gate_up_silu_a8_impl<1>(W_gu, rows, cols, xs, ys, ys2, pool);
}
void ffn_gate_up_silu_a8_m2(const PackedQ4K4 *W_gu, int rows, int cols,
                            const BlockA8K2 *x0, const BlockA8K2 *x1,
                            BlockA8K *y0_a8, BlockA8K *y1_a8,
                            BlockA8K2 *y0_a82, BlockA8K2 *y1_a82, ThreadPool &pool) {
    const BlockA8K2 *xs[2] = {x0, x1};
    BlockA8K *ys[2] = {y0_a8, y1_a8};
    BlockA8K2 *ys2[2] = {y0_a82, y1_a82};
    ffn_gate_up_silu_a8_impl<2>(W_gu, rows, cols, xs, ys, ys2, pool);
}
void ffn_gate_up_silu_a8_m3(const PackedQ4K4 *W_gu, int rows, int cols,
                            const BlockA8K2 *x0, const BlockA8K2 *x1, const BlockA8K2 *x2,
                            BlockA8K *y0_a8, BlockA8K *y1_a8, BlockA8K *y2_a8,
                            BlockA8K2 *y0_a82, BlockA8K2 *y1_a82, BlockA8K2 *y2_a82, ThreadPool &pool) {
    const BlockA8K2 *xs[3] = {x0, x1, x2};
    BlockA8K *ys[3] = {y0_a8, y1_a8, y2_a8};
    BlockA8K2 *ys2[3] = {y0_a82, y1_a82, y2_a82};
    ffn_gate_up_silu_a8_impl<3>(W_gu, rows, cols, xs, ys, ys2, pool);
}
void ffn_gate_up_silu_a8_m4(const PackedQ4K4 *W_gu, int rows, int cols,
                            const BlockA8K2 *x0, const BlockA8K2 *x1, const BlockA8K2 *x2, const BlockA8K2 *x3,
                            BlockA8K *y0_a8, BlockA8K *y1_a8, BlockA8K *y2_a8, BlockA8K *y3_a8,
                            BlockA8K2 *y0_a82, BlockA8K2 *y1_a82, BlockA8K2 *y2_a82, BlockA8K2 *y3_a82, ThreadPool &pool) {
    const BlockA8K2 *xs[4] = {x0, x1, x2, x3};
    BlockA8K *ys[4] = {y0_a8, y1_a8, y2_a8, y3_a8};
    BlockA8K2 *ys2[4] = {y0_a82, y1_a82, y2_a82, y3_a82};
    ffn_gate_up_silu_a8_impl<4>(W_gu, rows, cols, xs, ys, ys2, pool);
}

void matvec_q4k4_down_m1(const PackedQ4K4 *W, int rows, int cols, const BlockA8K2 *x, float *y, ThreadPool &pool) {
    const BlockA8K2 *xs[1] = {x};
    float *ys[1] = {y};
    matvec_q4k4_down_impl<1>(W, rows, cols, xs, ys, pool);
}
void matvec_q4k4_down_m2(const PackedQ4K4 *W, int rows, int cols,
                         const BlockA8K2 *x0, const BlockA8K2 *x1, float *y0, float *y1, ThreadPool &pool) {
    const BlockA8K2 *xs[2] = {x0, x1};
    float *ys[2] = {y0, y1};
    matvec_q4k4_down_impl<2>(W, rows, cols, xs, ys, pool);
}
void matvec_q4k4_down_m3(const PackedQ4K4 *W, int rows, int cols,
                         const BlockA8K2 *x0, const BlockA8K2 *x1, const BlockA8K2 *x2,
                         float *y0, float *y1, float *y2, ThreadPool &pool) {
    const BlockA8K2 *xs[3] = {x0, x1, x2};
    float *ys[3] = {y0, y1, y2};
    matvec_q4k4_down_impl<3>(W, rows, cols, xs, ys, pool);
}
void matvec_q4k4_down_m4(const PackedQ4K4 *W, int rows, int cols,
                         const BlockA8K2 *x0, const BlockA8K2 *x1, const BlockA8K2 *x2, const BlockA8K2 *x3,
                         float *y0, float *y1, float *y2, float *y3, ThreadPool &pool) {
    const BlockA8K2 *xs[4] = {x0, x1, x2, x3};
    float *ys[4] = {y0, y1, y2, y3};
    matvec_q4k4_down_impl<4>(W, rows, cols, xs, ys, pool);
}

void matvec_q6k8_m1(const PackedQ6K8 *W, int rows, int cols, const BlockA8K *x, float *y, ThreadPool &pool) {
    const BlockA8K *xs[1] = {x};
    float *ys[1] = {y};
    matvec_q6k8_impl<1>(W, rows, cols, xs, ys, pool);
}
void matvec_q6k8_m2(const PackedQ6K8 *W, int rows, int cols,
                    const BlockA8K *x0, const BlockA8K *x1, float *y0, float *y1, ThreadPool &pool) {
    const BlockA8K *xs[2] = {x0, x1};
    float *ys[2] = {y0, y1};
    matvec_q6k8_impl<2>(W, rows, cols, xs, ys, pool);
}
void matvec_q6k8_m3(const PackedQ6K8 *W, int rows, int cols,
                    const BlockA8K *x0, const BlockA8K *x1, const BlockA8K *x2,
                    float *y0, float *y1, float *y2, ThreadPool &pool) {
    const BlockA8K *xs[3] = {x0, x1, x2};
    float *ys[3] = {y0, y1, y2};
    matvec_q6k8_impl<3>(W, rows, cols, xs, ys, pool);
}
void matvec_q6k8_m4(const PackedQ6K8 *W, int rows, int cols,
                    const BlockA8K *x0, const BlockA8K *x1, const BlockA8K *x2, const BlockA8K *x3,
                    float *y0, float *y1, float *y2, float *y3, ThreadPool &pool) {
    const BlockA8K *xs[4] = {x0, x1, x2, x3};
    float *ys[4] = {y0, y1, y2, y3};
    matvec_q6k8_impl<4>(W, rows, cols, xs, ys, pool);
}

void matvec_q6k6_m1(const PackedQ6K6 *W, int rows, int cols, const BlockA8K *x, float *y, ThreadPool &pool) {
    const BlockA8K *xs[1] = {x};
    float *ys[1] = {y};
    matvec_q6k6_impl<1>(W, rows, cols, xs, ys, pool);
}
void matvec_q6k6_m2(const PackedQ6K6 *W, int rows, int cols,
                    const BlockA8K *x0, const BlockA8K *x1, float *y0, float *y1, ThreadPool &pool) {
    const BlockA8K *xs[2] = {x0, x1};
    float *ys[2] = {y0, y1};
    matvec_q6k6_impl<2>(W, rows, cols, xs, ys, pool);
}
void matvec_q6k6_m3(const PackedQ6K6 *W, int rows, int cols,
                    const BlockA8K *x0, const BlockA8K *x1, const BlockA8K *x2,
                    float *y0, float *y1, float *y2, ThreadPool &pool) {
    const BlockA8K *xs[3] = {x0, x1, x2};
    float *ys[3] = {y0, y1, y2};
    matvec_q6k6_impl<3>(W, rows, cols, xs, ys, pool);
}
void matvec_q6k6_m4(const PackedQ6K6 *W, int rows, int cols,
                    const BlockA8K *x0, const BlockA8K *x1, const BlockA8K *x2, const BlockA8K *x3,
                    float *y0, float *y1, float *y2, float *y3, ThreadPool &pool) {
    const BlockA8K *xs[4] = {x0, x1, x2, x3};
    float *ys[4] = {y0, y1, y2, y3};
    matvec_q6k6_impl<4>(W, rows, cols, xs, ys, pool);
}

int32_t lm_head_q6k8_argmax_m1(const PackedQ6K8 *W, int vocab, int cols,
                               const BlockA8K *x, float *full_logits_opt, ThreadPool &pool) {
    const BlockA8K *xs[1] = {x};
    int32_t out_id[1] = {0};
    lm_head_q6k8_argmax_impl<1>(W, vocab, cols, xs, out_id, full_logits_opt, pool);
    return out_id[0];
}
void lm_head_q6k8_argmax_m2(const PackedQ6K8 *W, int vocab, int cols,
                            const BlockA8K *x0, const BlockA8K *x1,
                            int32_t out_ids[2], ThreadPool &pool) {
    const BlockA8K *xs[2] = {x0, x1};
    lm_head_q6k8_argmax_impl<2>(W, vocab, cols, xs, out_ids, nullptr, pool);
}
void lm_head_q6k8_argmax_m3(const PackedQ6K8 *W, int vocab, int cols,
                            const BlockA8K *x0, const BlockA8K *x1, const BlockA8K *x2,
                            int32_t out_ids[3], ThreadPool &pool) {
    const BlockA8K *xs[3] = {x0, x1, x2};
    lm_head_q6k8_argmax_impl<3>(W, vocab, cols, xs, out_ids, nullptr, pool);
}
void lm_head_q6k8_argmax_m4(const PackedQ6K8 *W, int vocab, int cols,
                            const BlockA8K *x0, const BlockA8K *x1, const BlockA8K *x2, const BlockA8K *x3,
                            int32_t out_ids[4], ThreadPool &pool) {
    const BlockA8K *xs[4] = {x0, x1, x2, x3};
    lm_head_q6k8_argmax_impl<4>(W, vocab, cols, xs, out_ids, nullptr, pool);
}

std::vector<TopCandidate> lm_head_q6k8_topk_m1(const PackedQ6K8 *W, int vocab, int cols,
                                               const BlockA8K *x, int top_k,
                                               float *full_logits_opt, ThreadPool &pool) {
    top_k = std::max(1, std::min(top_k, vocab));
    const int n_strips = vocab / 4;
    const int n_sb = cols / 256;
    const int nt = pool.num_threads();
    std::vector<std::vector<TopCandidate>> local(static_cast<size_t>(nt));

    pool.parallel_for([&](int tid, int nthreads) {
        const int s0 = int((int64_t(n_strips) * tid) / nthreads);
        const int s1 = int((int64_t(n_strips) * (tid + 1)) / nthreads);
        auto &heap = local[size_t(tid)];
        heap.reserve(size_t(top_k) + 1);
        auto cmp = [](const TopCandidate &a, const TopCandidate &b) {
            return a.logit > b.logit || (a.logit == b.logit && a.id < b.id);
        };
        const BlockA8K *xs[1] = {x};
        for (int s = s0; s < s1; ++s) {
            const PackedQ6K8 *p = W + size_t(s) * size_t(n_sb);
            alignas(16) float out4[4];
#if defined(__aarch64__)
            float32x4_t acc[1] = {vdupq_n_f32(0.0f)};
            for (int sb = 0; sb < n_sb; ++sb) {
                const BlockA8K *xb[1] = {xs[0] + sb * 8};
                accum_q6k8_panel_m<1>(p + sb, xb, acc);
            }
            vst1q_f32(out4, acc[0]);
#else
            out4[0] = out4[1] = out4[2] = out4[3] = 0.0f;
            for (int sb = 0; sb < n_sb; ++sb) accum_q6k8_panel_scalar(p + sb, x + sb * 8, out4);
#endif
            const int base_row = s * 4;
            if (full_logits_opt) std::memcpy(full_logits_opt + base_row, out4, 16);
            for (int r = 0; r < 4; ++r) {
                TopCandidate cand{base_row + r, out4[r]};
                if (int(heap.size()) < top_k) {
                    heap.push_back(cand);
                    std::push_heap(heap.begin(), heap.end(), cmp);
                } else if (cmp(cand, heap.front())) {
                    std::pop_heap(heap.begin(), heap.end(), cmp);
                    heap.back() = cand;
                    std::push_heap(heap.begin(), heap.end(), cmp);
                }
            }
        }
    });

    std::vector<TopCandidate> merged;
    merged.reserve(size_t(nt) * size_t(top_k));
    for (auto &v : local) merged.insert(merged.end(), v.begin(), v.end());
    std::sort(merged.begin(), merged.end(), [](const TopCandidate &a, const TopCandidate &b) {
        return a.logit > b.logit || (a.logit == b.logit && a.id < b.id);
    });
    if (int(merged.size()) > top_k) merged.resize(size_t(top_k));
    return merged;
}

int32_t lm_head_q6k6_argmax_m1(const PackedQ6K6 *W, int vocab, int cols,
                               const BlockA8K *x, float *full_logits_opt, ThreadPool &pool) {
    const BlockA8K *xs[1] = {x};
    int32_t out_id[1] = {0};
    lm_head_q6k6_argmax_impl<1>(W, vocab, cols, xs, out_id, full_logits_opt, pool);
    return out_id[0];
}
void lm_head_q6k6_argmax_m2(const PackedQ6K6 *W, int vocab, int cols,
                            const BlockA8K *x0, const BlockA8K *x1,
                            int32_t out_ids[2], ThreadPool &pool) {
    const BlockA8K *xs[2] = {x0, x1};
    lm_head_q6k6_argmax_impl<2>(W, vocab, cols, xs, out_ids, nullptr, pool);
}
void lm_head_q6k6_argmax_m3(const PackedQ6K6 *W, int vocab, int cols,
                            const BlockA8K *x0, const BlockA8K *x1, const BlockA8K *x2,
                            int32_t out_ids[3], ThreadPool &pool) {
    const BlockA8K *xs[3] = {x0, x1, x2};
    lm_head_q6k6_argmax_impl<3>(W, vocab, cols, xs, out_ids, nullptr, pool);
}
void lm_head_q6k6_argmax_m4(const PackedQ6K6 *W, int vocab, int cols,
                            const BlockA8K *x0, const BlockA8K *x1, const BlockA8K *x2, const BlockA8K *x3,
                            int32_t out_ids[4], ThreadPool &pool) {
    const BlockA8K *xs[4] = {x0, x1, x2, x3};
    lm_head_q6k6_argmax_impl<4>(W, vocab, cols, xs, out_ids, nullptr, pool);
}

std::vector<TopCandidate> lm_head_q6k6_topk_m1(const PackedQ6K6 *W, int vocab, int cols,
                                               const BlockA8K *x, int top_k,
                                               float *full_logits_opt, ThreadPool &pool) {
    top_k = std::max(1, std::min(top_k, vocab));
    const int n_strips = vocab / 4;
    const int n_sb = cols / 256;
    const int nt = pool.num_threads();
    std::vector<std::vector<TopCandidate>> local(static_cast<size_t>(nt));

    pool.parallel_for([&](int tid, int nthreads) {
        const int s0 = int((int64_t(n_strips) * tid) / nthreads);
        const int s1 = int((int64_t(n_strips) * (tid + 1)) / nthreads);
        auto &heap = local[size_t(tid)];
        heap.reserve(size_t(top_k) + 1);
        auto cmp = [](const TopCandidate &a, const TopCandidate &b) {
            return a.logit > b.logit || (a.logit == b.logit && a.id < b.id);
        };
        for (int s = s0; s < s1; ++s) {
            const PackedQ6K6 *p = W + size_t(s) * size_t(n_sb);
            alignas(16) float out4[4];
#if defined(__aarch64__)
            float32x4_t acc[1] = {vdupq_n_f32(0.0f)};
            for (int sb = 0; sb < n_sb; ++sb) {
                if (sb + 1 < n_sb) __builtin_prefetch(p + sb + 1, 0, 0);
                const BlockA8K *xb[1] = {x + sb * 8};
                accum_q6k6_panel_m<1>(p + sb, xb, acc);
            }
            vst1q_f32(out4, acc[0]);
#else
            out4[0] = out4[1] = out4[2] = out4[3] = 0.0f;
            for (int sb = 0; sb < n_sb; ++sb) accum_q6k6_panel_scalar(p + sb, x + sb * 8, out4);
#endif
            const int base_row = s * 4;
            if (full_logits_opt) std::memcpy(full_logits_opt + base_row, out4, 16);
            for (int r = 0; r < 4; ++r) {
                TopCandidate cand{base_row + r, out4[r]};
                if (int(heap.size()) < top_k) {
                    heap.push_back(cand);
                    std::push_heap(heap.begin(), heap.end(), cmp);
                } else if (cmp(cand, heap.front())) {
                    std::pop_heap(heap.begin(), heap.end(), cmp);
                    heap.back() = cand;
                    std::push_heap(heap.begin(), heap.end(), cmp);
                }
            }
        }
    });

    std::vector<TopCandidate> merged;
    merged.reserve(size_t(nt) * size_t(top_k));
    for (auto &v : local) merged.insert(merged.end(), v.begin(), v.end());
    std::sort(merged.begin(), merged.end(), [](const TopCandidate &a, const TopCandidate &b) {
        return a.logit > b.logit || (a.logit == b.logit && a.id < b.id);
    });
    if (int(merged.size()) > top_k) merged.resize(size_t(top_k));
    return merged;
}

// GQA-8 causal Flash-Decoding (16 Q heads, 2 KV heads, head_dim=128, scale=1/sqrt(128))
// Uses identical 256-token online-softmax blocks across short/long context and M=1..4!
static inline PartialAttnTile *ensure_tile_scratch(const Session &sess, size_t count) {
    const size_t need = count * sizeof(PartialAttnTile);
    if (sess.attn_tile_scratch.size() < need) {
        sess.attn_tile_scratch.resize(need);
    }
    return reinterpret_cast<PartialAttnTile *>(sess.attn_tile_scratch.data());
}

void gqa_attention_single(const Session &sess, int layer, int abs_pos,
                          const float *q, float *attn_out, ThreadPool &pool) {
    const int seq_len = abs_pos + 1;
    const float scale = 1.0f / std::sqrt(float(kHeadDim));
    const int n_tiles = (seq_len + kFlashBlock - 1) / kFlashBlock;

    if (n_tiles == 1) {
        // Direct single-tile fast path (<= 256 tokens): normalizes cur[h].acc straight into attn_out
        // with zero intermediate tile copies, zero exp(0), and zero redundant axpy.
        parallel_range(pool, 0, 4, [&](int g0, int g1) {
            PartialAttnTile cur[4];
            for (int g = g0; g < g1; ++g) {
                const int kvh = g / 2;
                const int h_start = g * 4;
                compute_attn_group_tile(sess, layer, kvh, q, h_start, 4, 0, seq_len, scale, cur);
                for (int h = 0; h < 4; ++h) {
                    float *dst = attn_out + (h_start + h) * kHeadDim;
                    if (cur[h].sum_exp > 0.0f) scale_copy_128(dst, cur[h].acc, 1.0f / cur[h].sum_exp);
                    else std::memset(dst, 0, kHeadDim * sizeof(float));
                }
            }
        });
        return;
    }

    if (n_tiles == 2) {
        // Short 2-tile context (257..512): parallelize across 4 subgroups of 4 Q heads each
        parallel_range(pool, 0, 4, [&](int g0, int g1) {
            PartialAttnTile tiles[4][2];
            for (int g = g0; g < g1; ++g) {
                const int kvh = g / 2;
                const int h_start = g * 4;
                for (int b = 0; b < 2; ++b) {
                    const int t0 = b * kFlashBlock;
                    const int t1 = std::min(t0 + kFlashBlock, seq_len);
                    PartialAttnTile cur[4];
                    compute_attn_group_tile(sess, layer, kvh, q, h_start, 4, t0, t1, scale, cur);
                    for (int h = 0; h < 4; ++h) tiles[h][b] = cur[h];
                }
                for (int h = 0; h < 4; ++h) {
                    merge_tiles_into_out(tiles[h], 2, attn_out + (h_start + h) * kHeadDim);
                }
            }
        });
        return;
    }

    // Long context (> 512): Flash-Decoding across (kvh, block) pairs using reusable Session scratch!
    PartialAttnTile *all_tiles = ensure_tile_scratch(sess, size_t(kNumQHeads) * size_t(n_tiles));
    parallel_range(pool, 0, kNumKvHeads * n_tiles, [&](int task0, int task1) {
        PartialAttnTile cur[kGqaGroup];
        for (int task = task0; task < task1; ++task) {
            const int kvh = task / n_tiles;
            const int b = task % n_tiles;
            const int t0 = b * kFlashBlock;
            const int t1 = std::min(t0 + kFlashBlock, seq_len);
            const int h_start = kvh * kGqaGroup;
            compute_attn_group_tile(sess, layer, kvh, q, h_start, kGqaGroup, t0, t1, scale, cur);
            for (int h = 0; h < kGqaGroup; ++h) {
                all_tiles[size_t(h_start + h) * size_t(n_tiles) + size_t(b)] = cur[h];
            }
        }
    });

    if (n_tiles >= 8) {
        parallel_range(pool, 0, kNumQHeads, [&](int h0, int h1) {
            for (int h = h0; h < h1; ++h) {
                merge_tiles_into_out(&all_tiles[size_t(h) * size_t(n_tiles)], n_tiles, attn_out + h * kHeadDim);
            }
        });
    } else {
        for (int h = 0; h < kNumQHeads; ++h) {
            merge_tiles_into_out(&all_tiles[size_t(h) * size_t(n_tiles)], n_tiles, attn_out + h * kHeadDim);
        }
    }
}

void gqa_attention_batch(const Session &sess, int layer, int abs_pos0, int M,
                         const float *const *qs, float *const *outs, ThreadPool &pool) {
    if (M <= 1) {
        gqa_attention_single(sess, layer, abs_pos0, qs[0], outs[0], pool);
        return;
    }
    const float scale = 1.0f / std::sqrt(float(kHeadDim));
    const int max_seq_len = abs_pos0 + M;
    const int max_tiles = (max_seq_len + kFlashBlock - 1) / kFlashBlock;
    const bool kv_is_f32 = (sess.kv_precision() == KvPrecision::FP32);
    const bool kv_is_q8 = (!kv_is_f32 && sess.is_q8());

    // Short context (<= 512): parallelize across 4 subgroups of 4 Q heads each,
    // sharing K/V dequant across 2 query tokens per pass (scores[256][2][4]=8 KiB in L1D!)
    // while keeping exact per-token causal bounds and identical 256-token tile merge order.
    if (max_tiles <= 2) {
        parallel_range(pool, 0, 4, [&](int g0, int g1) {
            alignas(16) float scores[kFlashBlock][2][4];
            alignas(16) float max_v[2][4];
            PartialAttnTile tiles[2][4][2];
            alignas(16) float kv_buf[kHeadDim];
            for (int g = g0; g < g1; ++g) {
                const int kvh = g / 2;
                const int h_start = g * 4;
                for (int m_beg = 0; m_beg < M; m_beg += 2) {
                    const int chunk_m = std::min(2, M - m_beg);
                    const int last_seq_len = abs_pos0 + m_beg + chunk_m;
                    const int nt_max = (last_seq_len + kFlashBlock - 1) / kFlashBlock;
                    for (int b = 0; b < nt_max; ++b) {
                        const int t0 = b * kFlashBlock;
                        const int t1_max = std::min(t0 + kFlashBlock, last_seq_len);
                        const int len_max = t1_max - t0;
                        const bool full_tile = (t1_max - 1 <= abs_pos0 + m_beg);

                        for (int cm = 0; cm < chunk_m; ++cm)
                            for (int h = 0; h < 4; ++h) max_v[cm][h] = -std::numeric_limits<float>::infinity();

                        auto score_k4 = [&](const float *krow, int i, int pos_t) {
                            for (int cm = 0; cm < chunk_m; ++cm) {
                                if (!full_tile && pos_t > abs_pos0 + m_beg + cm) continue;
                                const float *qm = qs[m_beg + cm] + h_start * kHeadDim;
                                for (int h = 0; h < 4; ++h) {
                                    float sc = dot_f32_f32_128(qm + h * kHeadDim, krow) * scale;
                                    scores[i][cm][h] = sc;
                                    if (sc > max_v[cm][h]) max_v[cm][h] = sc;
                                }
                            }
                        };

                        if (kv_is_f32) {
                            float ktmp[256];
                            for (int i = 0; i < len_max; ++i)
                                score_k4(sess.read_k_f32(layer, t0 + i, ktmp) + kvh * kHeadDim, i, t0 + i);
                        } else if (kv_is_q8) {
                            for (int i = 0; i < len_max; ++i) {
                                dequant_q8_128(sess.k_q8_ptr(layer, t0 + i, kvh), sess.k_q8_scales(layer, t0 + i, kvh), kv_buf);
                                score_k4(kv_buf, i, t0 + i);
                            }
                        } else {
                            for (int i = 0; i < len_max; ++i) {
                                dequant_fp16_128(sess.k_fp16_ptr(layer, t0 + i, kvh), kv_buf);
                                score_k4(kv_buf, i, t0 + i);
                            }
                        }

                        for (int cm = 0; cm < chunk_m; ++cm) {
                            for (int h = 0; h < 4; ++h) {
                                tiles[cm][h][b].max_val = max_v[cm][h];
                                tiles[cm][h][b].sum_exp = 0.0f;
                                std::memset(tiles[cm][h][b].acc, 0, sizeof(tiles[cm][h][b].acc));
                            }
                        }

                        auto accum_v4 = [&](const float *vrow, int i, int pos_t) {
                            for (int cm = 0; cm < chunk_m; ++cm) {
                                if (!full_tile && pos_t > abs_pos0 + m_beg + cm) continue;
#if defined(__aarch64__)
                                alignas(16) float wbuf[4];
                                vst1q_f32(wbuf, neon_exp_f32(vsubq_f32(vld1q_f32(scores[i][cm]), vld1q_f32(max_v[cm]))));
                                for (int h = 0; h < 4; ++h) {
                                    tiles[cm][h][b].sum_exp += wbuf[h];
                                    axpy_f32_128(tiles[cm][h][b].acc, vrow, wbuf[h]);
                                }
#else
                                for (int h = 0; h < 4; ++h) {
                                    float w = std::exp(scores[i][cm][h] - max_v[cm][h]);
                                    tiles[cm][h][b].sum_exp += w;
                                    axpy_f32_128(tiles[cm][h][b].acc, vrow, w);
                                }
#endif
                            }
                        };

                        if (kv_is_f32) {
                            float vtmp[256];
                            for (int i = 0; i < len_max; ++i)
                                accum_v4(sess.read_v_f32(layer, t0 + i, vtmp) + kvh * kHeadDim, i, t0 + i);
                        } else if (kv_is_q8) {
                            for (int i = 0; i < len_max; ++i) {
                                dequant_q8_128(sess.v_q8_ptr(layer, t0 + i, kvh), sess.v_q8_scales(layer, t0 + i, kvh), kv_buf);
                                accum_v4(kv_buf, i, t0 + i);
                            }
                        } else {
                            for (int i = 0; i < len_max; ++i) {
                                dequant_fp16_128(sess.v_fp16_ptr(layer, t0 + i, kvh), kv_buf);
                                accum_v4(kv_buf, i, t0 + i);
                            }
                        }
                    }

                    for (int cm = 0; cm < chunk_m; ++cm) {
                        const int seq_len = abs_pos0 + m_beg + cm + 1;
                        const int nt = (seq_len + kFlashBlock - 1) / kFlashBlock;
                        if (nt == 1) {
                            for (int h = 0; h < 4; ++h) {
                                float *dst = outs[m_beg + cm] + (h_start + h) * kHeadDim;
                                if (tiles[cm][h][0].sum_exp > 0.0f)
                                    scale_copy_128(dst, tiles[cm][h][0].acc, 1.0f / tiles[cm][h][0].sum_exp);
                                else
                                    std::memset(dst, 0, kHeadDim * sizeof(float));
                            }
                        } else {
                            for (int h = 0; h < 4; ++h) {
                                merge_tiles_into_out(tiles[cm][h], nt, outs[m_beg + cm] + (h_start + h) * kHeadDim);
                            }
                        }
                    }
                }
            }
        });
        return;
    }

    // Long context (> 512): process 2 query tokens per shared K/V pass across (kvh, tile)
    // using reusable Session tile scratch (zero per-layer heap allocs at 32K)!
    for (int m_beg = 0; m_beg < M; m_beg += 2) {
        const int chunk_m = std::min(2, M - m_beg);
        const int last_seq_len = abs_pos0 + m_beg + chunk_m;
        const int n_tiles = (last_seq_len + kFlashBlock - 1) / kFlashBlock;
        PartialAttnTile *all_tiles = ensure_tile_scratch(sess, size_t(chunk_m) * size_t(kNumQHeads) * size_t(n_tiles));

        parallel_range(pool, 0, kNumKvHeads * n_tiles, [&](int task0, int task1) {
            alignas(16) float scores[kFlashBlock][2][kGqaGroup];
            alignas(16) float max_v[2][kGqaGroup];
            PartialAttnTile local_tiles[2][kGqaGroup];
            alignas(16) float kv_buf[kHeadDim];
            for (int task = task0; task < task1; ++task) {
                const int kvh = task / n_tiles;
                const int b = task % n_tiles;
                const int t0 = b * kFlashBlock;
                const int t1_max = std::min(t0 + kFlashBlock, last_seq_len);
                const int len_max = t1_max - t0;
                const int h_start = kvh * kGqaGroup;
                const bool full_tile = (t1_max - 1 <= abs_pos0 + m_beg);

                for (int cm = 0; cm < chunk_m; ++cm) {
                    for (int h = 0; h < kGqaGroup; ++h) max_v[cm][h] = -std::numeric_limits<float>::infinity();
                }

                auto score_k_row = [&](const float *krow, int i, int pos_t) {
                    if (full_tile) {
                        for (int cm = 0; cm < chunk_m; ++cm) {
                            const float *qm = qs[m_beg + cm] + h_start * kHeadDim;
                            for (int h = 0; h < kGqaGroup; ++h) {
                                float sc = dot_f32_f32_128(qm + h * kHeadDim, krow) * scale;
                                scores[i][cm][h] = sc;
                                if (sc > max_v[cm][h]) max_v[cm][h] = sc;
                            }
                        }
                    } else {
                        for (int cm = 0; cm < chunk_m; ++cm) {
                            if (pos_t > abs_pos0 + m_beg + cm) continue;
                            const float *qm = qs[m_beg + cm] + h_start * kHeadDim;
                            for (int h = 0; h < kGqaGroup; ++h) {
                                float sc = dot_f32_f32_128(qm + h * kHeadDim, krow) * scale;
                                scores[i][cm][h] = sc;
                                if (sc > max_v[cm][h]) max_v[cm][h] = sc;
                            }
                        }
                    }
                };

                // Pass 1: Dequant K[t] ONCE across chunk_m query positions & all 8 Q heads!
                if (kv_is_f32) {
                    float ktmp[256];
                    for (int i = 0; i < len_max; ++i) {
                        const float *krow = sess.read_k_f32(layer, t0 + i, ktmp) + kvh * kHeadDim;
                        score_k_row(krow, i, t0 + i);
                    }
                } else if (kv_is_q8) {
                    for (int i = 0; i < len_max; ++i) {
                        dequant_q8_128(sess.k_q8_ptr(layer, t0 + i, kvh), sess.k_q8_scales(layer, t0 + i, kvh), kv_buf);
                        score_k_row(kv_buf, i, t0 + i);
                    }
                } else {
                    for (int i = 0; i < len_max; ++i) {
                        dequant_fp16_128(sess.k_fp16_ptr(layer, t0 + i, kvh), kv_buf);
                        score_k_row(kv_buf, i, t0 + i);
                    }
                }

                for (int cm = 0; cm < chunk_m; ++cm) {
                    for (int h = 0; h < kGqaGroup; ++h) {
                        local_tiles[cm][h].max_val = max_v[cm][h];
                        local_tiles[cm][h].sum_exp = 0.0f;
                        std::memset(local_tiles[cm][h].acc, 0, sizeof(local_tiles[cm][h].acc));
                    }
                }

                auto accum_v_row = [&](const float *vrow, int i, int pos_t) {
                    for (int cm = 0; cm < chunk_m; ++cm) {
                        if (!full_tile && pos_t > abs_pos0 + m_beg + cm) continue;
#if defined(__aarch64__)
                        alignas(16) float wbuf[kGqaGroup];
                        vst1q_f32(wbuf + 0, neon_exp_f32(vsubq_f32(vld1q_f32(scores[i][cm] + 0), vld1q_f32(max_v[cm] + 0))));
                        vst1q_f32(wbuf + 4, neon_exp_f32(vsubq_f32(vld1q_f32(scores[i][cm] + 4), vld1q_f32(max_v[cm] + 4))));
                        for (int h = 0; h < kGqaGroup; ++h) {
                            local_tiles[cm][h].sum_exp += wbuf[h];
                            axpy_f32_128(local_tiles[cm][h].acc, vrow, wbuf[h]);
                        }
#else
                        for (int h = 0; h < kGqaGroup; ++h) {
                            float w = std::exp(scores[i][cm][h] - max_v[cm][h]);
                            local_tiles[cm][h].sum_exp += w;
                            axpy_f32_128(local_tiles[cm][h].acc, vrow, w);
                        }
#endif
                    }
                };

                // Pass 2: Dequant V[t] ONCE and accumulate into L1-resident local_tiles[cm][h]!
                if (kv_is_f32) {
                    float vtmp[256];
                    for (int i = 0; i < len_max; ++i) {
                        const float *vrow = sess.read_v_f32(layer, t0 + i, vtmp) + kvh * kHeadDim;
                        accum_v_row(vrow, i, t0 + i);
                    }
                } else if (kv_is_q8) {
                    for (int i = 0; i < len_max; ++i) {
                        dequant_q8_128(sess.v_q8_ptr(layer, t0 + i, kvh), sess.v_q8_scales(layer, t0 + i, kvh), kv_buf);
                        accum_v_row(kv_buf, i, t0 + i);
                    }
                } else {
                    for (int i = 0; i < len_max; ++i) {
                        dequant_fp16_128(sess.v_fp16_ptr(layer, t0 + i, kvh), kv_buf);
                        accum_v_row(kv_buf, i, t0 + i);
                    }
                }

                for (int cm = 0; cm < chunk_m; ++cm) {
                    for (int h = 0; h < kGqaGroup; ++h) {
                        all_tiles[(size_t(cm) * kNumQHeads + size_t(h_start + h)) * size_t(n_tiles) + size_t(b)] =
                            local_tiles[cm][h];
                    }
                }
            }
        });

        for (int cm = 0; cm < chunk_m; ++cm) {
            const int seq_len = abs_pos0 + m_beg + cm + 1;
            const int nt_m = (seq_len + kFlashBlock - 1) / kFlashBlock;
            for (int h = 0; h < kNumQHeads; ++h) {
                merge_tiles_into_out(&all_tiles[(size_t(cm) * kNumQHeads + size_t(h)) * size_t(n_tiles)],
                                     nt_m, outs[m_beg + cm] + h * kHeadDim);
            }
        }
    }
}

}  // namespace minicpm5::neon
