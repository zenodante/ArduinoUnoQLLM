#include "kernels/neon/lfm3_kernels.hpp"

#include <algorithm>
#include <array>
#include <cmath>
#include <cstring>
#include <limits>

#if defined(__aarch64__)
#include <arm_neon.h>
#endif

#include "kernels/scalar/lfm3_quant.hpp"

namespace lfm3::neon {

// P1: Shared-unpack Q4_0 Super8 micro-kernel (unpack 4x32 nibbles + 4xFP16 scale ONCE, reuse across M tokens).
// Preserves exact left-to-right K accumulation order and identical FP32 FMA rounding vs kernel_q4_super8_accum<2>.
template <int M>
static inline __attribute__((always_inline)) void kernel_q4_super8_accum_shared(
    const PackedQ4Super8 *__restrict__ sp, int n_sp,
    const BlockA8 *const x[M], float32x4_t acc[M]) {
    const uint8x16_t mask0f = vdupq_n_u8(0x0Fu);
    const PackedQ4Super8 *__restrict__ end = sp + n_sp;
    int blk_off = 0;
    for (const PackedQ4Super8 *__restrict__ cur = sp; cur < end; ++cur, blk_off += 8) {
        for (int b = 0; b < 8; ++b) {
            const uint8_t *__restrict__ wb = cur->w[b][0];
            uint8x16_t u0 = vld1q_u8(wb + 0);
            uint8x16_t u1 = vld1q_u8(wb + 16);
            uint8x16_t u2 = vld1q_u8(wb + 32);
            uint8x16_t u3 = vld1q_u8(wb + 48);
            float32x4_t d = ::quant::neon::load_fp16x4(cur->d[b]);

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
#if defined(__clang__)
#pragma clang loop unroll(full)
#endif
            for (int m = 0; m < M; ++m) {
                run_pos(x[m][blk_off + b], acc[m]);
            }
        }
    }
}

namespace {

static inline float apply_rep_penalty_val(float v, int32_t id, float rep_penalty, const uint8_t *seen_bits) {
    if (rep_penalty == 1.0f || !seen_bits) return v;
    if ((seen_bits[size_t(id) >> 3] >> (id & 7)) & 1u) {
        return (v > 0.0f) ? (v / rep_penalty) : (v * rep_penalty);
    }
    return v;
}

static inline void insert_topk(std::vector<TopCandidate> &top, float v, int32_t id, size_t k) {
    if (top.size() < k) {
        top.push_back({id, v});
        if (top.size() == k) {
            std::sort(top.begin(), top.end(), [](const TopCandidate &a, const TopCandidate &b) {
                return a.logit != b.logit ? a.logit > b.logit : a.id < b.id;
            });
        }
    } else if (v > top.back().logit || (v == top.back().logit && id < top.back().id)) {
        top.back() = {id, v};
        size_t j = k - 1;
        while (j > 0 && (top[j].logit > top[j - 1].logit ||
                         (top[j].logit == top[j - 1].logit && top[j].id < top[j - 1].id))) {
            std::swap(top[j], top[j - 1]);
            --j;
        }
    }
}

#if defined(__aarch64__)

// Compute Q*K for all 4 Q heads sharing 1 FP16 K head (128 dims) in a single K load!
static inline void dot_fp16_4heads_128(const float *q0, const float *q1,
                                       const float *q2, const float *q3,
                                       const uint16_t *__restrict kp, float out4[4]) {
    float32x4_t a0 = vdupq_n_f32(0.0f), a1 = vdupq_n_f32(0.0f);
    float32x4_t a2 = vdupq_n_f32(0.0f), a3 = vdupq_n_f32(0.0f);
    for (int d = 0; d < 128; d += 8) {
        float16x8_t kh = vreinterpretq_f16_u16(vld1q_u16(kp + d));
        float32x4_t kl = vcvt_f32_f16(vget_low_f16(kh));
        float32x4_t k2 = vcvt_f32_f16(vget_high_f16(kh));
        a0 = vfmaq_f32(a0, vld1q_f32(q0 + d), kl);
        a1 = vfmaq_f32(a1, vld1q_f32(q1 + d), kl);
        a2 = vfmaq_f32(a2, vld1q_f32(q2 + d), kl);
        a3 = vfmaq_f32(a3, vld1q_f32(q3 + d), kl);
        a0 = vfmaq_f32(a0, vld1q_f32(q0 + d + 4), k2);
        a1 = vfmaq_f32(a1, vld1q_f32(q1 + d + 4), k2);
        a2 = vfmaq_f32(a2, vld1q_f32(q2 + d + 4), k2);
        a3 = vfmaq_f32(a3, vld1q_f32(q3 + d + 4), k2);
    }
    float32x4_t s01 = vpaddq_f32(a0, a1);
    float32x4_t s23 = vpaddq_f32(a2, a3);
    vst1q_f32(out4, vpaddq_f32(s01, s23));
}

static inline void dot_f32_4heads_128(const float *q0, const float *q1,
                                      const float *q2, const float *q3,
                                      const float *__restrict kp, float out4[4]) {
    float32x4_t a0 = vdupq_n_f32(0.0f), a1 = vdupq_n_f32(0.0f);
    float32x4_t a2 = vdupq_n_f32(0.0f), a3 = vdupq_n_f32(0.0f);
    for (int d = 0; d < 128; d += 8) {
        float32x4_t kl = vld1q_f32(kp + d);
        float32x4_t k2 = vld1q_f32(kp + d + 4);
        a0 = vfmaq_f32(a0, vld1q_f32(q0 + d), kl);
        a1 = vfmaq_f32(a1, vld1q_f32(q1 + d), kl);
        a2 = vfmaq_f32(a2, vld1q_f32(q2 + d), kl);
        a3 = vfmaq_f32(a3, vld1q_f32(q3 + d), kl);
        a0 = vfmaq_f32(a0, vld1q_f32(q0 + d + 4), k2);
        a1 = vfmaq_f32(a1, vld1q_f32(q1 + d + 4), k2);
        a2 = vfmaq_f32(a2, vld1q_f32(q2 + d + 4), k2);
        a3 = vfmaq_f32(a3, vld1q_f32(q3 + d + 4), k2);
    }
    vst1q_f32(out4, vpaddq_f32(vpaddq_f32(a0, a1), vpaddq_f32(a2, a3)));
}

static inline void dot_q8_4heads_128(const float *q0, const float *q1,
                                     const float *q2, const float *q3,
                                     const int8_t *__restrict k8, const float *__restrict ks4,
                                     float out4[4]) {
    float32x4_t tot = vdupq_n_f32(0.0f);
    for (int b = 0; b < 4; ++b) {
        float32x4_t a0 = vdupq_n_f32(0.0f), a1 = vdupq_n_f32(0.0f);
        float32x4_t a2 = vdupq_n_f32(0.0f), a3 = vdupq_n_f32(0.0f);
        const int off = b * 32;
        for (int half = 0; half < 2; ++half) {
            const int d = off + half * 16;
            int8x16_t kb = vld1q_s8(k8 + d);
            int16x8_t kl = vmovl_s8(vget_low_s8(kb));
            int16x8_t kh = vmovl_s8(vget_high_s8(kb));
            float32x4_t f0 = vcvtq_f32_s32(vmovl_s16(vget_low_s16(kl)));
            float32x4_t f1 = vcvtq_f32_s32(vmovl_s16(vget_high_s16(kl)));
            float32x4_t f2 = vcvtq_f32_s32(vmovl_s16(vget_low_s16(kh)));
            float32x4_t f3 = vcvtq_f32_s32(vmovl_s16(vget_high_s16(kh)));
            a0 = vfmaq_f32(vfmaq_f32(a0, vld1q_f32(q0 + d + 0), f0), vld1q_f32(q0 + d + 4), f1);
            a0 = vfmaq_f32(vfmaq_f32(a0, vld1q_f32(q0 + d + 8), f2), vld1q_f32(q0 + d + 12), f3);
            a1 = vfmaq_f32(vfmaq_f32(a1, vld1q_f32(q1 + d + 0), f0), vld1q_f32(q1 + d + 4), f1);
            a1 = vfmaq_f32(vfmaq_f32(a1, vld1q_f32(q1 + d + 8), f2), vld1q_f32(q1 + d + 12), f3);
            a2 = vfmaq_f32(vfmaq_f32(a2, vld1q_f32(q2 + d + 0), f0), vld1q_f32(q2 + d + 4), f1);
            a2 = vfmaq_f32(vfmaq_f32(a2, vld1q_f32(q2 + d + 8), f2), vld1q_f32(q2 + d + 12), f3);
            a3 = vfmaq_f32(vfmaq_f32(a3, vld1q_f32(q3 + d + 0), f0), vld1q_f32(q3 + d + 4), f1);
            a3 = vfmaq_f32(vfmaq_f32(a3, vld1q_f32(q3 + d + 8), f2), vld1q_f32(q3 + d + 12), f3);
        }
        float32x4_t s = vpaddq_f32(vpaddq_f32(a0, a1), vpaddq_f32(a2, a3));
        tot = vfmaq_n_f32(tot, s, ks4[b]);
    }
    vst1q_f32(out4, tot);
}

static inline void accum_v_fp16_4heads_128(const uint16_t *__restrict vp, const float w4[4],
                                           float *o0, float *o1, float *o2, float *o3) {
    float32x4_t w0 = vdupq_n_f32(w4[0]);
    float32x4_t w1 = vdupq_n_f32(w4[1]);
    float32x4_t w2 = vdupq_n_f32(w4[2]);
    float32x4_t w3 = vdupq_n_f32(w4[3]);
    for (int d = 0; d < 128; d += 8) {
        float16x8_t vh = vreinterpretq_f16_u16(vld1q_u16(vp + d));
        float32x4_t vl = vcvt_f32_f16(vget_low_f16(vh));
        float32x4_t v2 = vcvt_f32_f16(vget_high_f16(vh));
        vst1q_f32(o0 + d, vfmaq_f32(vld1q_f32(o0 + d), vl, w0));
        vst1q_f32(o1 + d, vfmaq_f32(vld1q_f32(o1 + d), vl, w1));
        vst1q_f32(o2 + d, vfmaq_f32(vld1q_f32(o2 + d), vl, w2));
        vst1q_f32(o3 + d, vfmaq_f32(vld1q_f32(o3 + d), vl, w3));
        vst1q_f32(o0 + d + 4, vfmaq_f32(vld1q_f32(o0 + d + 4), v2, w0));
        vst1q_f32(o1 + d + 4, vfmaq_f32(vld1q_f32(o1 + d + 4), v2, w1));
        vst1q_f32(o2 + d + 4, vfmaq_f32(vld1q_f32(o2 + d + 4), v2, w2));
        vst1q_f32(o3 + d + 4, vfmaq_f32(vld1q_f32(o3 + d + 4), v2, w3));
    }
}

static inline void accum_v_f32_4heads_128(const float *__restrict vp, const float w4[4],
                                          float *o0, float *o1, float *o2, float *o3) {
    float32x4_t w0 = vdupq_n_f32(w4[0]);
    float32x4_t w1 = vdupq_n_f32(w4[1]);
    float32x4_t w2 = vdupq_n_f32(w4[2]);
    float32x4_t w3 = vdupq_n_f32(w4[3]);
    for (int d = 0; d < 128; d += 4) {
        float32x4_t vf = vld1q_f32(vp + d);
        vst1q_f32(o0 + d, vfmaq_f32(vld1q_f32(o0 + d), vf, w0));
        vst1q_f32(o1 + d, vfmaq_f32(vld1q_f32(o1 + d), vf, w1));
        vst1q_f32(o2 + d, vfmaq_f32(vld1q_f32(o2 + d), vf, w2));
        vst1q_f32(o3 + d, vfmaq_f32(vld1q_f32(o3 + d), vf, w3));
    }
}

static inline void accum_v_q8_4heads_128(const int8_t *__restrict v8, const float *__restrict vs4,
                                         const float w4[4],
                                         float *o0, float *o1, float *o2, float *o3) {
    for (int b = 0; b < 4; ++b) {
        const float s = vs4[b];
        float32x4_t w0 = vdupq_n_f32(w4[0] * s);
        float32x4_t w1 = vdupq_n_f32(w4[1] * s);
        float32x4_t w2 = vdupq_n_f32(w4[2] * s);
        float32x4_t w3 = vdupq_n_f32(w4[3] * s);
        const int off = b * 32;
        for (int half = 0; half < 2; ++half) {
            const int d = off + half * 16;
            int8x16_t vb = vld1q_s8(v8 + d);
            int16x8_t vl = vmovl_s8(vget_low_s8(vb));
            int16x8_t vh = vmovl_s8(vget_high_s8(vb));
            float32x4_t f[4] = {
                vcvtq_f32_s32(vmovl_s16(vget_low_s16(vl))),
                vcvtq_f32_s32(vmovl_s16(vget_high_s16(vl))),
                vcvtq_f32_s32(vmovl_s16(vget_low_s16(vh))),
                vcvtq_f32_s32(vmovl_s16(vget_high_s16(vh))),
            };
            for (int k = 0; k < 4; ++k) {
                const int dk = d + k * 4;
                vst1q_f32(o0 + dk, vfmaq_f32(vld1q_f32(o0 + dk), f[k], w0));
                vst1q_f32(o1 + dk, vfmaq_f32(vld1q_f32(o1 + dk), f[k], w1));
                vst1q_f32(o2 + dk, vfmaq_f32(vld1q_f32(o2 + dk), f[k], w2));
                vst1q_f32(o3 + dk, vfmaq_f32(vld1q_f32(o3 + dk), f[k], w3));
            }
        }
    }
}

static inline void scale_128(float *o, float s) {
    float32x4_t vs = vdupq_n_f32(s);
    for (int d = 0; d < 128; d += 16) {
        vst1q_f32(o + d + 0, vmulq_f32(vld1q_f32(o + d + 0), vs));
        vst1q_f32(o + d + 4, vmulq_f32(vld1q_f32(o + d + 4), vs));
        vst1q_f32(o + d + 8, vmulq_f32(vld1q_f32(o + d + 8), vs));
        vst1q_f32(o + d + 12, vmulq_f32(vld1q_f32(o + d + 12), vs));
    }
}

// P4: Dual-query GQA-4 helpers — load & convert each K/V vector ONCE and share across 2 adjacent
// queries (8 Q heads total), preserving exact same per-head FMA order as single-query helpers.
static inline void dot_fp16_8heads_128(const float *qa, const float *qb,
                                       const uint16_t *__restrict kp,
                                       float outA[4], float outB[4]) {
    const float *qa0 = qa + 0 * 128, *qa1 = qa + 1 * 128, *qa2 = qa + 2 * 128, *qa3 = qa + 3 * 128;
    const float *qb0 = qb + 0 * 128, *qb1 = qb + 1 * 128, *qb2 = qb + 2 * 128, *qb3 = qb + 3 * 128;
    float32x4_t a0 = vdupq_n_f32(0.0f), a1 = vdupq_n_f32(0.0f), a2 = vdupq_n_f32(0.0f), a3 = vdupq_n_f32(0.0f);
    float32x4_t b0 = vdupq_n_f32(0.0f), b1 = vdupq_n_f32(0.0f), b2 = vdupq_n_f32(0.0f), b3 = vdupq_n_f32(0.0f);
    for (int d = 0; d < 128; d += 8) {
        float16x8_t kh = vreinterpretq_f16_u16(vld1q_u16(kp + d));
        float32x4_t kl = vcvt_f32_f16(vget_low_f16(kh));
        float32x4_t k2 = vcvt_f32_f16(vget_high_f16(kh));
        a0 = vfmaq_f32(a0, vld1q_f32(qa0 + d), kl);
        a1 = vfmaq_f32(a1, vld1q_f32(qa1 + d), kl);
        a2 = vfmaq_f32(a2, vld1q_f32(qa2 + d), kl);
        a3 = vfmaq_f32(a3, vld1q_f32(qa3 + d), kl);
        b0 = vfmaq_f32(b0, vld1q_f32(qb0 + d), kl);
        b1 = vfmaq_f32(b1, vld1q_f32(qb1 + d), kl);
        b2 = vfmaq_f32(b2, vld1q_f32(qb2 + d), kl);
        b3 = vfmaq_f32(b3, vld1q_f32(qb3 + d), kl);
        a0 = vfmaq_f32(a0, vld1q_f32(qa0 + d + 4), k2);
        a1 = vfmaq_f32(a1, vld1q_f32(qa1 + d + 4), k2);
        a2 = vfmaq_f32(a2, vld1q_f32(qa2 + d + 4), k2);
        a3 = vfmaq_f32(a3, vld1q_f32(qa3 + d + 4), k2);
        b0 = vfmaq_f32(b0, vld1q_f32(qb0 + d + 4), k2);
        b1 = vfmaq_f32(b1, vld1q_f32(qb1 + d + 4), k2);
        b2 = vfmaq_f32(b2, vld1q_f32(qb2 + d + 4), k2);
        b3 = vfmaq_f32(b3, vld1q_f32(qb3 + d + 4), k2);
    }
    vst1q_f32(outA, vpaddq_f32(vpaddq_f32(a0, a1), vpaddq_f32(a2, a3)));
    vst1q_f32(outB, vpaddq_f32(vpaddq_f32(b0, b1), vpaddq_f32(b2, b3)));
}

static inline void dot_q8_8heads_128(const float *qa, const float *qb,
                                     const int8_t *__restrict k8, const float *__restrict ks4,
                                     float outA[4], float outB[4]) {
    const float *qa0 = qa + 0 * 128, *qa1 = qa + 1 * 128, *qa2 = qa + 2 * 128, *qa3 = qa + 3 * 128;
    const float *qb0 = qb + 0 * 128, *qb1 = qb + 1 * 128, *qb2 = qb + 2 * 128, *qb3 = qb + 3 * 128;
    float32x4_t totA = vdupq_n_f32(0.0f), totB = vdupq_n_f32(0.0f);
    for (int b = 0; b < 4; ++b) {
        float32x4_t a0 = vdupq_n_f32(0.0f), a1 = vdupq_n_f32(0.0f), a2 = vdupq_n_f32(0.0f), a3 = vdupq_n_f32(0.0f);
        float32x4_t b0 = vdupq_n_f32(0.0f), b1 = vdupq_n_f32(0.0f), b2 = vdupq_n_f32(0.0f), b3 = vdupq_n_f32(0.0f);
        const int off = b * 32;
        for (int half = 0; half < 2; ++half) {
            const int d = off + half * 16;
            int8x16_t kb = vld1q_s8(k8 + d);
            int16x8_t kl = vmovl_s8(vget_low_s8(kb));
            int16x8_t kh = vmovl_s8(vget_high_s8(kb));
            float32x4_t f0 = vcvtq_f32_s32(vmovl_s16(vget_low_s16(kl)));
            float32x4_t f1 = vcvtq_f32_s32(vmovl_s16(vget_high_s16(kl)));
            float32x4_t f2 = vcvtq_f32_s32(vmovl_s16(vget_low_s16(kh)));
            float32x4_t f3 = vcvtq_f32_s32(vmovl_s16(vget_high_s16(kh)));
            a0 = vfmaq_f32(vfmaq_f32(a0, vld1q_f32(qa0 + d + 0), f0), vld1q_f32(qa0 + d + 4), f1);
            a0 = vfmaq_f32(vfmaq_f32(a0, vld1q_f32(qa0 + d + 8), f2), vld1q_f32(qa0 + d + 12), f3);
            a1 = vfmaq_f32(vfmaq_f32(a1, vld1q_f32(qa1 + d + 0), f0), vld1q_f32(qa1 + d + 4), f1);
            a1 = vfmaq_f32(vfmaq_f32(a1, vld1q_f32(qa1 + d + 8), f2), vld1q_f32(qa1 + d + 12), f3);
            a2 = vfmaq_f32(vfmaq_f32(a2, vld1q_f32(qa2 + d + 0), f0), vld1q_f32(qa2 + d + 4), f1);
            a2 = vfmaq_f32(vfmaq_f32(a2, vld1q_f32(qa2 + d + 8), f2), vld1q_f32(qa2 + d + 12), f3);
            a3 = vfmaq_f32(vfmaq_f32(a3, vld1q_f32(qa3 + d + 0), f0), vld1q_f32(qa3 + d + 4), f1);
            a3 = vfmaq_f32(vfmaq_f32(a3, vld1q_f32(qa3 + d + 8), f2), vld1q_f32(qa3 + d + 12), f3);
            b0 = vfmaq_f32(vfmaq_f32(b0, vld1q_f32(qb0 + d + 0), f0), vld1q_f32(qb0 + d + 4), f1);
            b0 = vfmaq_f32(vfmaq_f32(b0, vld1q_f32(qb0 + d + 8), f2), vld1q_f32(qb0 + d + 12), f3);
            b1 = vfmaq_f32(vfmaq_f32(b1, vld1q_f32(qb1 + d + 0), f0), vld1q_f32(qb1 + d + 4), f1);
            b1 = vfmaq_f32(vfmaq_f32(b1, vld1q_f32(qb1 + d + 8), f2), vld1q_f32(qb1 + d + 12), f3);
            b2 = vfmaq_f32(vfmaq_f32(b2, vld1q_f32(qb2 + d + 0), f0), vld1q_f32(qb2 + d + 4), f1);
            b2 = vfmaq_f32(vfmaq_f32(b2, vld1q_f32(qb2 + d + 8), f2), vld1q_f32(qb2 + d + 12), f3);
            b3 = vfmaq_f32(vfmaq_f32(b3, vld1q_f32(qb3 + d + 0), f0), vld1q_f32(qb3 + d + 4), f1);
            b3 = vfmaq_f32(vfmaq_f32(b3, vld1q_f32(qb3 + d + 8), f2), vld1q_f32(qb3 + d + 12), f3);
        }
        totA = vfmaq_n_f32(totA, vpaddq_f32(vpaddq_f32(a0, a1), vpaddq_f32(a2, a3)), ks4[b]);
        totB = vfmaq_n_f32(totB, vpaddq_f32(vpaddq_f32(b0, b1), vpaddq_f32(b2, b3)), ks4[b]);
    }
    vst1q_f32(outA, totA);
    vst1q_f32(outB, totB);
}

static inline void dot_f32_8heads_128(const float *qa, const float *qb,
                                      const float *__restrict kp,
                                      float outA[4], float outB[4]) {
    const float *qa0 = qa + 0 * 128, *qa1 = qa + 1 * 128, *qa2 = qa + 2 * 128, *qa3 = qa + 3 * 128;
    const float *qb0 = qb + 0 * 128, *qb1 = qb + 1 * 128, *qb2 = qb + 2 * 128, *qb3 = qb + 3 * 128;
    float32x4_t a0 = vdupq_n_f32(0.0f), a1 = vdupq_n_f32(0.0f), a2 = vdupq_n_f32(0.0f), a3 = vdupq_n_f32(0.0f);
    float32x4_t b0 = vdupq_n_f32(0.0f), b1 = vdupq_n_f32(0.0f), b2 = vdupq_n_f32(0.0f), b3 = vdupq_n_f32(0.0f);
    for (int d = 0; d < 128; d += 8) {
        float32x4_t kl = vld1q_f32(kp + d);
        float32x4_t k2 = vld1q_f32(kp + d + 4);
        a0 = vfmaq_f32(a0, vld1q_f32(qa0 + d), kl);
        a1 = vfmaq_f32(a1, vld1q_f32(qa1 + d), kl);
        a2 = vfmaq_f32(a2, vld1q_f32(qa2 + d), kl);
        a3 = vfmaq_f32(a3, vld1q_f32(qa3 + d), kl);
        b0 = vfmaq_f32(b0, vld1q_f32(qb0 + d), kl);
        b1 = vfmaq_f32(b1, vld1q_f32(qb1 + d), kl);
        b2 = vfmaq_f32(b2, vld1q_f32(qb2 + d), kl);
        b3 = vfmaq_f32(b3, vld1q_f32(qb3 + d), kl);
        a0 = vfmaq_f32(a0, vld1q_f32(qa0 + d + 4), k2);
        a1 = vfmaq_f32(a1, vld1q_f32(qa1 + d + 4), k2);
        a2 = vfmaq_f32(a2, vld1q_f32(qa2 + d + 4), k2);
        a3 = vfmaq_f32(a3, vld1q_f32(qa3 + d + 4), k2);
        b0 = vfmaq_f32(b0, vld1q_f32(qb0 + d + 4), k2);
        b1 = vfmaq_f32(b1, vld1q_f32(qb1 + d + 4), k2);
        b2 = vfmaq_f32(b2, vld1q_f32(qb2 + d + 4), k2);
        b3 = vfmaq_f32(b3, vld1q_f32(qb3 + d + 4), k2);
    }
    vst1q_f32(outA, vpaddq_f32(vpaddq_f32(a0, a1), vpaddq_f32(a2, a3)));
    vst1q_f32(outB, vpaddq_f32(vpaddq_f32(b0, b1), vpaddq_f32(b2, b3)));
}

static inline void accum_v_fp16_8heads_128(const uint16_t *__restrict vp,
                                           const float wa[4], const float wb[4],
                                           float outA[4][128], float outB[4][128]) {
    float32x4_t wa0 = vdupq_n_f32(wa[0]), wa1 = vdupq_n_f32(wa[1]), wa2 = vdupq_n_f32(wa[2]), wa3 = vdupq_n_f32(wa[3]);
    float32x4_t wb0 = vdupq_n_f32(wb[0]), wb1 = vdupq_n_f32(wb[1]), wb2 = vdupq_n_f32(wb[2]), wb3 = vdupq_n_f32(wb[3]);
    for (int d = 0; d < 128; d += 8) {
        float16x8_t vh = vreinterpretq_f16_u16(vld1q_u16(vp + d));
        float32x4_t vl = vcvt_f32_f16(vget_low_f16(vh));
        float32x4_t v2 = vcvt_f32_f16(vget_high_f16(vh));
        vst1q_f32(outA[0] + d, vfmaq_f32(vld1q_f32(outA[0] + d), vl, wa0));
        vst1q_f32(outA[1] + d, vfmaq_f32(vld1q_f32(outA[1] + d), vl, wa1));
        vst1q_f32(outA[2] + d, vfmaq_f32(vld1q_f32(outA[2] + d), vl, wa2));
        vst1q_f32(outA[3] + d, vfmaq_f32(vld1q_f32(outA[3] + d), vl, wa3));
        vst1q_f32(outB[0] + d, vfmaq_f32(vld1q_f32(outB[0] + d), vl, wb0));
        vst1q_f32(outB[1] + d, vfmaq_f32(vld1q_f32(outB[1] + d), vl, wb1));
        vst1q_f32(outB[2] + d, vfmaq_f32(vld1q_f32(outB[2] + d), vl, wb2));
        vst1q_f32(outB[3] + d, vfmaq_f32(vld1q_f32(outB[3] + d), vl, wb3));
        vst1q_f32(outA[0] + d + 4, vfmaq_f32(vld1q_f32(outA[0] + d + 4), v2, wa0));
        vst1q_f32(outA[1] + d + 4, vfmaq_f32(vld1q_f32(outA[1] + d + 4), v2, wa1));
        vst1q_f32(outA[2] + d + 4, vfmaq_f32(vld1q_f32(outA[2] + d + 4), v2, wa2));
        vst1q_f32(outA[3] + d + 4, vfmaq_f32(vld1q_f32(outA[3] + d + 4), v2, wa3));
        vst1q_f32(outB[0] + d + 4, vfmaq_f32(vld1q_f32(outB[0] + d + 4), v2, wb0));
        vst1q_f32(outB[1] + d + 4, vfmaq_f32(vld1q_f32(outB[1] + d + 4), v2, wb1));
        vst1q_f32(outB[2] + d + 4, vfmaq_f32(vld1q_f32(outB[2] + d + 4), v2, wb2));
        vst1q_f32(outB[3] + d + 4, vfmaq_f32(vld1q_f32(outB[3] + d + 4), v2, wb3));
    }
}

static inline void accum_v_q8_8heads_128(const int8_t *__restrict v8, const float *__restrict vs4,
                                         const float wa[4], const float wb[4],
                                         float outA[4][128], float outB[4][128]) {
    for (int b = 0; b < 4; ++b) {
        const float s = vs4[b];
        float32x4_t wa0 = vdupq_n_f32(wa[0] * s), wa1 = vdupq_n_f32(wa[1] * s);
        float32x4_t wa2 = vdupq_n_f32(wa[2] * s), wa3 = vdupq_n_f32(wa[3] * s);
        float32x4_t wb0 = vdupq_n_f32(wb[0] * s), wb1 = vdupq_n_f32(wb[1] * s);
        float32x4_t wb2 = vdupq_n_f32(wb[2] * s), wb3 = vdupq_n_f32(wb[3] * s);
        const int off = b * 32;
        for (int half = 0; half < 2; ++half) {
            const int d = off + half * 16;
            int8x16_t vb = vld1q_s8(v8 + d);
            int16x8_t vl = vmovl_s8(vget_low_s8(vb));
            int16x8_t vh = vmovl_s8(vget_high_s8(vb));
            float32x4_t f[4] = {
                vcvtq_f32_s32(vmovl_s16(vget_low_s16(vl))),
                vcvtq_f32_s32(vmovl_s16(vget_high_s16(vl))),
                vcvtq_f32_s32(vmovl_s16(vget_low_s16(vh))),
                vcvtq_f32_s32(vmovl_s16(vget_high_s16(vh))),
            };
            for (int k = 0; k < 4; ++k) {
                const int dk = d + k * 4;
                vst1q_f32(outA[0] + dk, vfmaq_f32(vld1q_f32(outA[0] + dk), f[k], wa0));
                vst1q_f32(outA[1] + dk, vfmaq_f32(vld1q_f32(outA[1] + dk), f[k], wa1));
                vst1q_f32(outA[2] + dk, vfmaq_f32(vld1q_f32(outA[2] + dk), f[k], wa2));
                vst1q_f32(outA[3] + dk, vfmaq_f32(vld1q_f32(outA[3] + dk), f[k], wa3));
                vst1q_f32(outB[0] + dk, vfmaq_f32(vld1q_f32(outB[0] + dk), f[k], wb0));
                vst1q_f32(outB[1] + dk, vfmaq_f32(vld1q_f32(outB[1] + dk), f[k], wb1));
                vst1q_f32(outB[2] + dk, vfmaq_f32(vld1q_f32(outB[2] + dk), f[k], wb2));
                vst1q_f32(outB[3] + dk, vfmaq_f32(vld1q_f32(outB[3] + dk), f[k], wb3));
            }
        }
    }
}

static inline void accum_v_f32_8heads_128(const float *__restrict vp,
                                          const float wa[4], const float wb[4],
                                          float outA[4][128], float outB[4][128]) {
    float32x4_t wa0 = vdupq_n_f32(wa[0]), wa1 = vdupq_n_f32(wa[1]), wa2 = vdupq_n_f32(wa[2]), wa3 = vdupq_n_f32(wa[3]);
    float32x4_t wb0 = vdupq_n_f32(wb[0]), wb1 = vdupq_n_f32(wb[1]), wb2 = vdupq_n_f32(wb[2]), wb3 = vdupq_n_f32(wb[3]);
    for (int d = 0; d < 128; d += 4) {
        float32x4_t vf = vld1q_f32(vp + d);
        vst1q_f32(outA[0] + d, vfmaq_f32(vld1q_f32(outA[0] + d), vf, wa0));
        vst1q_f32(outA[1] + d, vfmaq_f32(vld1q_f32(outA[1] + d), vf, wa1));
        vst1q_f32(outA[2] + d, vfmaq_f32(vld1q_f32(outA[2] + d), vf, wa2));
        vst1q_f32(outA[3] + d, vfmaq_f32(vld1q_f32(outA[3] + d), vf, wa3));
        vst1q_f32(outB[0] + d, vfmaq_f32(vld1q_f32(outB[0] + d), vf, wb0));
        vst1q_f32(outB[1] + d, vfmaq_f32(vld1q_f32(outB[1] + d), vf, wb1));
        vst1q_f32(outB[2] + d, vfmaq_f32(vld1q_f32(outB[2] + d), vf, wb2));
        vst1q_f32(outB[3] + d, vfmaq_f32(vld1q_f32(outB[3] + d), vf, wb3));
    }
}

#endif  // __aarch64__

}  // namespace

// --- Basic NEON wrappers ---
void quantize_a8(const float *x, BlockA8 *out, size_t k) {
    ::quant::neon::quantize_a8_neon(x, out, k);
}
void quantize_a8_pair(const float *x, BlockA8Pair *out, size_t k) {
    ::quant::neon::quantize_a8_pair_neon(x, out, k);
}
void quantize_a8x4(const float *const x[4], BlockA8x4 *out, size_t k) {
    quantize_a8x4_neon(x, out, k);
}
void quantize_a8k(const float *x, BlockA8K *out, int n) {
    ::quant::neon::quantize_a8k_neon(x, out, n);
}
void quantize_a8k2(const float *x, BlockA8K2 *out, int n) {
    ::quant::neon::quantize_a8k2_neon(x, out, n);
}
void quantize_a8k_both(const float *x, BlockA8K *out_a8, BlockA8K2 *out_a82, int n) {
    ::quant::neon::quantize_a8k_both_neon(x, out_a8, out_a82, n);
}
void rms_norm_f32(const float *x, const float *w, float *y, int n, float eps) {
    ::quant::neon::rms_norm_f32_neon(x, w, y, n, eps);
}
void residual_add_f32(float *x, const float *r, int n) {
    ::quant::neon::residual_add_f32_neon(x, r, n);
}
void residual_add_rmsnorm_f32(float *x, const float *op_out, const float *w, int n, float eps) {
    ::quant::neon::residual_add_rmsnorm_f32_neon(x, op_out, w, n, eps);
}
void apply_rope_head(float *vec, int head_dim, int rot_pairs, const float *cos_t, const float *sin_t) {
    ::quant::neon::apply_rope_head_neon(vec, head_dim, rot_pairs, cos_t, sin_t);
}

// --- Packing helpers ---
void pack_q4_super8(const TensorView &W, PackedQ4Super8 *dst, ThreadPool &pool) {
    ::quant::neon::pack_q4_super8_raw(W.data, size_t(W.row_bytes), int(W.ne[1]), int(W.ne[0]), dst, pool);
}

void pack_q4_super8_gate_up(const TensorView &W_gate, const TensorView &W_up,
                            PackedQ4Super8 *dst, ThreadPool &pool) {
    ::quant::neon::pack_q4_super8_gate_up_raw(W_gate.data, W_up.data, size_t(W_gate.row_bytes),
                                              int(W_gate.ne[1]), int(W_gate.ne[0]), dst, pool);
}

void pack_q4_super8_bcx_interleaved(const TensorView &W_in_proj, PackedQ4Super8 *dst, ThreadPool &pool) {
    // W_in_proj has 6144 rows: [0..2047]=B, [2048..4095]=C, [4096..6143]=X; cols=2048 -> n_sp=8
    // Pack by 32-channel output block ob=0..63: for each ob, pack 8 groups of 4 rows of (B, C, X) interleaved!
    // Layout: for ob in 0..63, t in 0..7: [B_4rows(8 sp), C_4rows(8 sp), X_4rows(8 sp)]
    const int n_sp = int(W_in_proj.ne[0] / 256);
    const size_t rb = size_t(W_in_proj.row_bytes);
    const uint8_t *base = W_in_proj.data;
    const int nb_out = kHiddenSize / 32;  // 64

    pool.parallel_for([&](int tid, int nt) {
        const int ob0 = nb_out * tid / nt;
        const int ob1 = nb_out * (tid + 1) / nt;
        for (int ob = ob0; ob < ob1; ++ob) {
            for (int t = 0; t < 8; ++t) {
                const int row = ob * 32 + t * 4;
                const size_t tile_idx = size_t(ob * 8 + t) * 3 * size_t(n_sp);
                for (int s = 0; s < n_sp; ++s) {
                    ::quant::neon::pack_one_super8_raw(base, rb, row + 0, s, dst[tile_idx + 0 * n_sp + s]);
                    ::quant::neon::pack_one_super8_raw(base, rb, row + kHiddenSize, s, dst[tile_idx + 1 * n_sp + s]);
                    ::quant::neon::pack_one_super8_raw(base, rb, row + 2 * kHiddenSize, s, dst[tile_idx + 2 * n_sp + s]);
                }
            }
        }
    });
}

void pack_q4_super8_down_ktiled(const TensorView &W_down, int row_strip, int k_tile,
                                PackedQ4Super8 *dst, ThreadPool &pool) {
    ::quant::neon::pack_q4_super8_ktiled_raw(W_down.data, size_t(W_down.row_bytes),
                                             int(W_down.ne[1]), int(W_down.ne[0]),
                                             row_strip, k_tile, dst, pool);
}

void pack_q4_4(const TensorView &W, PackedQ4_4 *dst, ThreadPool &pool) {
    ::quant::neon::pack_q4_4_raw(W.data, size_t(W.row_bytes), int(W.ne[1]), int(W.ne[0]), dst, pool);
}

void pack_q6_8(const TensorView &W, PackedQ6_8 *dst, ThreadPool &pool) {
    ::quant::neon::pack_q6_8_raw(W.data, size_t(W.row_bytes), int(W.ne[1]), int(W.ne[0]), dst, pool);
}

void pack_q4k4(const TensorView &W, PackedQ4K4 *dst, ThreadPool &pool) {
    const int groups = int(W.ne[1] / 4);
    const size_t n_sb = size_t(W.ne[0] / 256);
    pool.parallel_for([&](int tid, int nt) {
        const int g0 = groups * tid / nt;
        const int g1 = groups * (tid + 1) / nt;
        for (int g = g0; g < g1; ++g) {
            ::quant::neon::pack_q4k4_strip_raw(W.data, size_t(W.row_bytes), size_t(g) * 4, n_sb,
                                               dst + size_t(g) * n_sb);
        }
    });
}

void pack_q4k4_gate_up(const TensorView &W_gate, const TensorView &W_up,
                       PackedQ4K4 *dst, ThreadPool &pool) {
    const int groups = int(W_gate.ne[1] / 4);
    const size_t n_sb = size_t(W_gate.ne[0] / 256);
    pool.parallel_for([&](int tid, int nt) {
        const int g0 = groups * tid / nt;
        const int g1 = groups * (tid + 1) / nt;
        for (int g = g0; g < g1; ++g) {
            PackedQ4K4 *d = dst + size_t(g) * 2 * n_sb;
            ::quant::neon::pack_q4k4_strip_raw(W_gate.data, size_t(W_gate.row_bytes), size_t(g) * 4, n_sb, d);
            ::quant::neon::pack_q4k4_strip_raw(W_up.data, size_t(W_up.row_bytes), size_t(g) * 4, n_sb, d + n_sb);
        }
    });
}

void pack_q6k8(const TensorView &W, PackedQ6K8 *dst, ThreadPool &pool) {
    const int groups = int(W.ne[1] / 4);
    const size_t n_sb = size_t(W.ne[0] / 256);
    pool.parallel_for([&](int tid, int nt) {
        const int g0 = groups * tid / nt;
        const int g1 = groups * (tid + 1) / nt;
        for (int g = g0; g < g1; ++g) {
            ::quant::neon::pack_q6k8_strip_raw(W.data, size_t(W.row_bytes), size_t(g) * 4, n_sb,
                                               dst + size_t(g) * n_sb);
        }
    });
}

void pack_q6k6(const TensorView &W, PackedQ6K6 *dst, ThreadPool &pool) {
    const int groups = int(W.ne[1] / 4);
    const size_t n_sb = size_t(W.ne[0] / 256);
    pool.parallel_for([&](int tid, int nt) {
        const int g0 = groups * tid / nt;
        const int g1 = groups * (tid + 1) / nt;
        for (int g = g0; g < g1; ++g) {
            ::quant::neon::pack_q6k6_strip_raw(W.data, size_t(W.row_bytes), size_t(g) * 4, n_sb,
                                               dst + size_t(g) * n_sb);
        }
    });
}

void extract_embed_q6_8(const PackedQ6_8 *panels, int cols, int32_t token_id, float *out) {
    ::quant::neon::extract_row_q6_8(panels, cols, int(token_id), out);
}
void extract_embed_q6k8(const PackedQ6K8 *panels, int cols, int32_t token_id, float *out) {
    ::quant::neon::extract_row_q6k8(panels, cols, int(token_id), out);
}
void extract_embed_q6k6(const PackedQ6K6 *panels, int cols, int32_t token_id, float *out) {
    ::quant::neon::extract_row_q6k6(panels, cols, int(token_id), out);
}

// ============================================================================
// Q4_0 PackedQ4Super8 Matvecs (M=1..4 & Prefill Batch) — Reusing Gemma 4 kernel
// ============================================================================
template <int M, int PrefetchPanels = 0>
static void matvec_q4_super8_impl(const PackedQ4Super8 *W, int rows, int cols,
                                  const BlockA8 *const xs[M], float *const ys[M],
                                  ThreadPool &pool) {
    const int n_sp = cols / 256;
    const int groups = rows / 4;
    pool.parallel_for([&](int tid, int nt) {
        const int g0 = groups * tid / nt;
        const int g1 = groups * (tid + 1) / nt;
        for (int g = g0; g < g1; ++g) {
            float32x4_t acc[M];
            for (int m = 0; m < M; ++m) acc[m] = vdupq_n_f32(0.0f);
            ::quant::neon::kernel_q4_super8_accum<M, PrefetchPanels>(&W[size_t(g) * size_t(n_sp)], n_sp, xs, acc);
            for (int m = 0; m < M; ++m) vst1q_f32(ys[m] + g * 4, acc[m]);
        }
    });
}

void matvec_q4_super8_m1(const PackedQ4Super8 *W, int rows, int cols, const BlockA8 *x, float *y, ThreadPool &pool) {
    const BlockA8 *xs[1] = {x};
    float *ys[1] = {y};
    matvec_q4_super8_impl<1>(W, rows, cols, xs, ys, pool);
}

void matvec_q4_super8_pair_m1(const PackedQ4Super8 *W, int rows, int cols, const BlockA8Pair *x, float *y, ThreadPool &pool) {
    const int n_sp = cols / 256;
    const int groups = rows / 4;
    pool.parallel_for([&](int tid, int nt) {
        const int g0 = groups * tid / nt;
        const int g1 = groups * (tid + 1) / nt;
        for (int g = g0; g < g1; ++g) {
            float32x4_t acc = vdupq_n_f32(0.0f);
            ::quant::neon::kernel_q4_super8_accum_pair_m1(&W[size_t(g) * size_t(n_sp)], n_sp, x, acc);
            vst1q_f32(y + g * 4, acc);
        }
    });
}

void matvec_q4_super8_m1_pf(const PackedQ4Super8 *W, int rows, int cols, const BlockA8 *x, float *y,
                            int prefetch_panels, ThreadPool &pool) {
    const BlockA8 *xs[1] = {x};
    float *ys[1] = {y};
    if (prefetch_panels == 0) matvec_q4_super8_impl<1, 0>(W, rows, cols, xs, ys, pool);
    else if (prefetch_panels == 2) matvec_q4_super8_impl<1, 2>(W, rows, cols, xs, ys, pool);
    else if (prefetch_panels == 4) matvec_q4_super8_impl<1, 4>(W, rows, cols, xs, ys, pool);
    else matvec_q4_super8_impl<1, 1>(W, rows, cols, xs, ys, pool);
}

void matvec_q4_super8_m2(const PackedQ4Super8 *W, int rows, int cols,
                         const BlockA8 *x0, const BlockA8 *x1, float *y0, float *y1, ThreadPool &pool) {
    const BlockA8 *xs[2] = {x0, x1};
    float *ys[2] = {y0, y1};
    matvec_q4_super8_impl<2>(W, rows, cols, xs, ys, pool);
}

void matvec_q4_super8_m3(const PackedQ4Super8 *W, int rows, int cols,
                         const BlockA8 *x0, const BlockA8 *x1, const BlockA8 *x2,
                         float *y0, float *y1, float *y2, ThreadPool &pool) {
    const BlockA8 *xs[3] = {x0, x1, x2};
    float *ys[3] = {y0, y1, y2};
    matvec_q4_super8_impl<3>(W, rows, cols, xs, ys, pool);
}

void matvec_q4_super8_m4(const PackedQ4Super8 *W, int rows, int cols,
                         const BlockA8 *x0, const BlockA8 *x1, const BlockA8 *x2, const BlockA8 *x3,
                         float *y0, float *y1, float *y2, float *y3, ThreadPool &pool) {
    const BlockA8 *xs[4] = {x0, x1, x2, x3};
    float *ys[4] = {y0, y1, y2, y3};
    matvec_q4_super8_impl<4>(W, rows, cols, xs, ys, pool);
}

void matvec_q4_super8_prefill_batch(const PackedQ4Super8 *W, int rows, int cols, int B,
                                    const BlockA8 *const *xs, float *const *ys, ThreadPool &pool) {
    if (B == 1) { matvec_q4_super8_m1(W, rows, cols, xs[0], ys[0], pool); return; }
    if (B == 2) { matvec_q4_super8_m2(W, rows, cols, xs[0], xs[1], ys[0], ys[1], pool); return; }
    const int n_sp = cols / 256;
    const int groups = rows / 4;
    pool.parallel_for([&](int tid, int nt) {
        const int g0 = groups * tid / nt;
        const int g1 = groups * (tid + 1) / nt;
        for (int g = g0; g < g1; ++g) {
            const PackedQ4Super8 *strip = &W[size_t(g) * size_t(n_sp)];
            int b = 0;
            for (; b + 2 <= B; b += 2) {
                const BlockA8 *xp[2] = {xs[b], xs[b + 1]};
                float32x4_t acc[2] = {vdupq_n_f32(0.0f), vdupq_n_f32(0.0f)};
                ::quant::neon::kernel_q4_super8_accum<2>(strip, n_sp, xp, acc);
                vst1q_f32(ys[b] + g * 4, acc[0]);
                vst1q_f32(ys[b + 1] + g * 4, acc[1]);
            }
            if (b < B) {
                const BlockA8 *xp[1] = {xs[b]};
                float32x4_t acc[1] = {vdupq_n_f32(0.0f)};
                ::quant::neon::kernel_q4_super8_accum<1>(strip, n_sp, xp, acc);
                vst1q_f32(ys[b] + g * 4, acc[0]);
            }
        }
    });
}

// Unified single-strip dispatcher for P1/P2/P3.1/P3.4 Q4Super8 prefill kernels.
static inline void accum_q4_super8_strip_opt(
    const PackedQ4Super8 *strip, int n_sp, int B, size_t xoff,
    int tile_m, bool use_asm, bool use_a8x4,
    const BlockA8 *const *xs, const BlockA8x4 *const *xs4,
    float32x4_t *acc_all) {
    int b = 0;
#if defined(__aarch64__)
    if (tile_m == 8 && use_asm && use_a8x4 && xs4 != nullptr) {
        for (; b + 8 <= B; b += 8) {
            kernel_q4_super8_accum_m8_a8x4_a53(strip, n_sp, xs4[b >> 2] + xoff, xs4[(b >> 2) + 1] + xoff, acc_all + b);
        }
        for (; b + 4 <= B; b += 4) {
            kernel_q4_super8_accum_m4_a8x4_a53(strip, n_sp, xs4[b >> 2] + xoff, acc_all + b);
        }
    } else if (tile_m >= 4 && use_asm && use_a8x4 && xs4 != nullptr) {
        for (; b + 4 <= B; b += 4) {
            kernel_q4_super8_accum_m4_a8x4_a53(strip, n_sp, xs4[b >> 2] + xoff, acc_all + b);
        }
    } else if (tile_m >= 4 && use_asm) {
        for (; b + 4 <= B; b += 4) {
            const BlockA8 *xp[4] = {xs[b] + xoff, xs[b + 1] + xoff, xs[b + 2] + xoff, xs[b + 3] + xoff};
            kernel_q4_super8_accum_m4_a53(strip, n_sp, xp, acc_all + b);
        }
    } else
#endif
    if (tile_m == 8) {
        for (; b + 8 <= B; b += 8) {
            const BlockA8 *xp[8];
            for (int j = 0; j < 8; ++j) xp[j] = xs[b + j] + xoff;
            kernel_q4_super8_accum_shared<8>(strip, n_sp, xp, acc_all + b);
        }
        for (; b + 4 <= B; b += 4) {
            const BlockA8 *xp[4] = {xs[b] + xoff, xs[b + 1] + xoff, xs[b + 2] + xoff, xs[b + 3] + xoff};
            kernel_q4_super8_accum_shared<4>(strip, n_sp, xp, acc_all + b);
        }
    } else if (tile_m == 4) {
        for (; b + 4 <= B; b += 4) {
            const BlockA8 *xp[4] = {xs[b] + xoff, xs[b + 1] + xoff, xs[b + 2] + xoff, xs[b + 3] + xoff};
            kernel_q4_super8_accum_shared<4>(strip, n_sp, xp, acc_all + b);
        }
    }
    for (; b + 2 <= B; b += 2) {
        const BlockA8 *xp[2] = {xs[b] + xoff, xs[b + 1] + xoff};
        float32x4_t a2[2] = {acc_all[b], acc_all[b + 1]};
        ::quant::neon::kernel_q4_super8_accum<2>(strip, n_sp, xp, a2);
        acc_all[b] = a2[0];
        acc_all[b + 1] = a2[1];
    }
    if (b < B) {
        const BlockA8 *xp[1] = {xs[b] + xoff};
        float32x4_t a1[1] = {acc_all[b]};
        ::quant::neon::kernel_q4_super8_accum<1>(strip, n_sp, xp, a1);
        acc_all[b] = a1[0];
    }
}

void matvec_q4_super8_prefill_opt(const PackedQ4Super8 *W, int rows, int cols, int B,
                                  int tile_m, bool use_asm, bool use_a8x4,
                                  const BlockA8 *const *xs, const BlockA8x4 *const *xs4,
                                  float *const *ys, ThreadPool &pool) {
    if (B == 1) { matvec_q4_super8_m1(W, rows, cols, xs[0], ys[0], pool); return; }
    if (B == 2) { matvec_q4_super8_m2(W, rows, cols, xs[0], xs[1], ys[0], ys[1], pool); return; }
    const int n_sp = cols / 256;
    const int groups = rows / 4;
    pool.parallel_for([&](int tid, int nt) {
        const int g0 = groups * tid / nt;
        const int g1 = groups * (tid + 1) / nt;
        for (int g = g0; g < g1; ++g) {
            const PackedQ4Super8 *strip = &W[size_t(g) * size_t(n_sp)];
            alignas(16) float32x4_t acc[16];
            for (int b = 0; b < B; ++b) acc[b] = vdupq_n_f32(0.0f);
            accum_q4_super8_strip_opt(strip, n_sp, B, 0, tile_m, use_asm, use_a8x4, xs, xs4, acc);
            for (int b = 0; b < B; ++b) vst1q_f32(ys[b] + g * 4, acc[b]);
        }
    });
}

void shortconv_bcx_interleaved_prefill_opt(const PackedQ4Super8 *W_bcx, int cols, int B,
                                           int tile_m, bool use_asm, bool use_a8x4,
                                           const BlockA8 *const *xs, const BlockA8x4 *const *xs4,
                                           float *const *y_bcx, ThreadPool &pool) {
    const int n_sp = cols / 256;
    const int nb_out = cols / 32;
    pool.parallel_for([&](int tid, int nt) {
        const int ob0 = nb_out * tid / nt;
        const int ob1 = nb_out * (tid + 1) / nt;
        for (int ob = ob0; ob < ob1; ++ob) {
            for (int t = 0; t < 8; ++t) {
                const int c = ob * 32 + t * 4;
                const size_t tile_idx = size_t(ob * 8 + t) * 3 * size_t(n_sp);
                for (int s = 0; s < 3; ++s) {
                    const PackedQ4Super8 *strip = &W_bcx[tile_idx + size_t(s) * size_t(n_sp)];
                    const int off_c = s * cols + c;
                    alignas(16) float32x4_t acc[16];
                    for (int b = 0; b < B; ++b) acc[b] = vdupq_n_f32(0.0f);
                    accum_q4_super8_strip_opt(strip, n_sp, B, 0, tile_m, use_asm, use_a8x4, xs, xs4, acc);
                    for (int b = 0; b < B; ++b) vst1q_f32(y_bcx[b] + off_c, acc[b]);
                }
            }
        }
    });
}

// Fused Q(2048) + K(512) + V(512) + Gate(16) = 3088 rows = 772 4-row groups in 1 dispatch!
void matvec_qkvg_q4_super8_m1(const PackedQ4Super8 *Wq, const PackedQ4Super8 *Wk,
                              const PackedQ4Super8 *Wv, const PackedQ4Super8 *Wg,
                              int cols, const BlockA8 *x,
                              float *yq, float *yk, float *yv, float *yg, ThreadPool &pool) {
    const int n_sp = cols / 256;
    const int gQ = (kNumQHeads * kHeadDim) / 4;   // 512
    const int gK = (kNumKvHeads * kHeadDim) / 4;  // 128
    const int gV = (kNumKvHeads * kHeadDim) / 4;  // 128
    const int gG = kNumQHeads / 4;                // 4
    const int g_total = gQ + gK + gV + gG;        // 772
    const BlockA8 *xs[1] = {x};

    pool.parallel_for([&](int tid, int nt) {
        const int g0 = g_total * tid / nt;
        const int g1 = g_total * (tid + 1) / nt;
        for (int g = g0; g < g1; ++g) {
            float32x4_t acc[1] = {vdupq_n_f32(0.0f)};
            if (g < gQ) {
                ::quant::neon::kernel_q4_super8_accum<1>(&Wq[size_t(g) * size_t(n_sp)], n_sp, xs, acc);
                vst1q_f32(yq + g * 4, acc[0]);
            } else if (g < gQ + gK) {
                const int lg = g - gQ;
                ::quant::neon::kernel_q4_super8_accum<1>(&Wk[size_t(lg) * size_t(n_sp)], n_sp, xs, acc);
                vst1q_f32(yk + lg * 4, acc[0]);
            } else if (g < gQ + gK + gV) {
                const int lg = g - gQ - gK;
                ::quant::neon::kernel_q4_super8_accum<1>(&Wv[size_t(lg) * size_t(n_sp)], n_sp, xs, acc);
                vst1q_f32(yv + lg * 4, acc[0]);
            } else {
                const int lg = g - gQ - gK - gV;
                ::quant::neon::kernel_q4_super8_accum<1>(&Wg[size_t(lg) * size_t(n_sp)], n_sp, xs, acc);
                vst1q_f32(yg + lg * 4, acc[0]);
            }
        }
    });
}

void matvec_qkvg_q4_super8_pair_m1(const PackedQ4Super8 *Wq, const PackedQ4Super8 *Wk,
                                   const PackedQ4Super8 *Wv, const PackedQ4Super8 *Wg,
                                   int cols, const BlockA8Pair *x,
                                   float *yq, float *yk, float *yv, float *yg, ThreadPool &pool) {
    const int n_sp = cols / 256;
    const int gQ = (kNumQHeads * kHeadDim) / 4;
    const int gK = (kNumKvHeads * kHeadDim) / 4;
    const int gV = (kNumKvHeads * kHeadDim) / 4;
    const int gG = kNumQHeads / 4;
    const int g_total = gQ + gK + gV + gG;

    pool.parallel_for([&](int tid, int nt) {
        const int g0 = g_total * tid / nt;
        const int g1 = g_total * (tid + 1) / nt;
        for (int g = g0; g < g1; ++g) {
            float32x4_t acc = vdupq_n_f32(0.0f);
            if (g < gQ) {
                ::quant::neon::kernel_q4_super8_accum_pair_m1(&Wq[size_t(g) * size_t(n_sp)], n_sp, x, acc);
                vst1q_f32(yq + g * 4, acc);
            } else if (g < gQ + gK) {
                const int lg = g - gQ;
                ::quant::neon::kernel_q4_super8_accum_pair_m1(&Wk[size_t(lg) * size_t(n_sp)], n_sp, x, acc);
                vst1q_f32(yk + lg * 4, acc);
            } else if (g < gQ + gK + gV) {
                const int lg = g - gQ - gK;
                ::quant::neon::kernel_q4_super8_accum_pair_m1(&Wv[size_t(lg) * size_t(n_sp)], n_sp, x, acc);
                vst1q_f32(yv + lg * 4, acc);
            } else {
                const int lg = g - gQ - gK - gV;
                ::quant::neon::kernel_q4_super8_accum_pair_m1(&Wg[size_t(lg) * size_t(n_sp)], n_sp, x, acc);
                vst1q_f32(yg + lg * 4, acc);
            }
        }
    });
}

void matvec_qkvg_q4_super8_batch(const PackedQ4Super8 *Wq, const PackedQ4Super8 *Wk,
                                 const PackedQ4Super8 *Wv, const PackedQ4Super8 *Wg,
                                 int cols, int B, const BlockA8 *const *xs,
                                 float *const *yqs, float *const *yks, float *const *yvs, float *const *ygs,
                                 ThreadPool &pool) {
    if (B == 1) {
        matvec_qkvg_q4_super8_m1(Wq, Wk, Wv, Wg, cols, xs[0], yqs[0], yks[0], yvs[0], ygs[0], pool);
        return;
    }
    const int n_sp = cols / 256;
    const int gQ = (kNumQHeads * kHeadDim) / 4;
    const int gK = (kNumKvHeads * kHeadDim) / 4;
    const int gV = (kNumKvHeads * kHeadDim) / 4;
    const int gG = kNumQHeads / 4;
    const int g_total = gQ + gK + gV + gG;

    pool.parallel_for([&](int tid, int nt) {
        const int g0 = g_total * tid / nt;
        const int g1 = g_total * (tid + 1) / nt;
        for (int g = g0; g < g1; ++g) {
            const PackedQ4Super8 *strip = nullptr;
            float *const *ys = nullptr;
            int lg = 0;
            if (g < gQ) { strip = &Wq[size_t(g) * size_t(n_sp)]; ys = yqs; lg = g; }
            else if (g < gQ + gK) { lg = g - gQ; strip = &Wk[size_t(lg) * size_t(n_sp)]; ys = yks; }
            else if (g < gQ + gK + gV) { lg = g - gQ - gK; strip = &Wv[size_t(lg) * size_t(n_sp)]; ys = yvs; }
            else { lg = g - gQ - gK - gV; strip = &Wg[size_t(lg) * size_t(n_sp)]; ys = ygs; }

            int b = 0;
            for (; b + 2 <= B; b += 2) {
                const BlockA8 *xp[2] = {xs[b], xs[b + 1]};
                float32x4_t acc[2] = {vdupq_n_f32(0.0f), vdupq_n_f32(0.0f)};
                ::quant::neon::kernel_q4_super8_accum<2>(strip, n_sp, xp, acc);
                vst1q_f32(ys[b] + lg * 4, acc[0]);
                vst1q_f32(ys[b + 1] + lg * 4, acc[1]);
            }
            if (b < B) {
                const BlockA8 *xp[1] = {xs[b]};
                float32x4_t acc[1] = {vdupq_n_f32(0.0f)};
                ::quant::neon::kernel_q4_super8_accum<1>(strip, n_sp, xp, acc);
                vst1q_f32(ys[b] + lg * 4, acc[0]);
            }
        }
    });
}

void matvec_qkvg_q4_super8_prefill_opt(const PackedQ4Super8 *Wq, const PackedQ4Super8 *Wk,
                                       const PackedQ4Super8 *Wv, const PackedQ4Super8 *Wg,
                                       int cols, int B, int tile_m, bool use_asm, bool use_a8x4,
                                       const BlockA8 *const *xs, const BlockA8x4 *const *xs4,
                                       float *const *yqs, float *const *yks, float *const *yvs, float *const *ygs,
                                       ThreadPool &pool) {
    if (B == 1) {
        matvec_qkvg_q4_super8_m1(Wq, Wk, Wv, Wg, cols, xs[0], yqs[0], yks[0], yvs[0], ygs[0], pool);
        return;
    }
    const int n_sp = cols / 256;
    const int gQ = (kNumQHeads * kHeadDim) / 4;
    const int gK = (kNumKvHeads * kHeadDim) / 4;
    const int gV = (kNumKvHeads * kHeadDim) / 4;
    const int gG = kNumQHeads / 4;
    const int g_total = gQ + gK + gV + gG;

    pool.parallel_for([&](int tid, int nt) {
        const int g0 = g_total * tid / nt;
        const int g1 = g_total * (tid + 1) / nt;
        for (int g = g0; g < g1; ++g) {
            const PackedQ4Super8 *strip = nullptr;
            float *const *ys = nullptr;
            int lg = 0;
            if (g < gQ) { strip = &Wq[size_t(g) * size_t(n_sp)]; ys = yqs; lg = g; }
            else if (g < gQ + gK) { lg = g - gQ; strip = &Wk[size_t(lg) * size_t(n_sp)]; ys = yks; }
            else if (g < gQ + gK + gV) { lg = g - gQ - gK; strip = &Wv[size_t(lg) * size_t(n_sp)]; ys = yvs; }
            else { lg = g - gQ - gK - gV; strip = &Wg[size_t(lg) * size_t(n_sp)]; ys = ygs; }

            alignas(16) float32x4_t acc[16];
            for (int b = 0; b < B; ++b) acc[b] = vdupq_n_f32(0.0f);
            accum_q4_super8_strip_opt(strip, n_sp, B, 0, tile_m, use_asm, use_a8x4, xs, xs4, acc);
            for (int b = 0; b < B; ++b) vst1q_f32(ys[b] + lg * 4, acc[b]);
        }
    });
}

// Fused Gate+Up (Gemma 4 PackedQ4Super8 interleaved) + MiniCPM5 SiLU + inline BlockA8 quant!
template <int M>
static void ffn_gate_up_silu_super8_impl(const PackedQ4Super8 *W_gu, int ffn_dim, int cols,
                                         const BlockA8 *const xs[M], BlockA8 *const ys[M],
                                         ThreadPool &pool) {
    const int n_sp = cols / 256;
    const int nb_out = ffn_dim / 32;
    pool.parallel_for([&](int tid, int nt) {
        const int b0 = nb_out * tid / nt;
        const int b1 = nb_out * (tid + 1) / nt;
        alignas(16) float act[M][32];
        for (int ob = b0; ob < b1; ++ob) {
            const int g_base = ob * 8;
            for (int t = 0; t < 8; ++t) {
                const PackedQ4Super8 *tile = &W_gu[size_t((g_base + t) * 2) * size_t(n_sp)];
                float32x4_t og[M], ou[M];
                for (int m = 0; m < M; ++m) {
                    og[m] = vdupq_n_f32(0.0f);
                    ou[m] = vdupq_n_f32(0.0f);
                }
                ::quant::neon::kernel_q4_super8_accum<M>(tile, n_sp, xs, og);
                ::quant::neon::kernel_q4_super8_accum<M>(tile + n_sp, n_sp, xs, ou);
                for (int m = 0; m < M; ++m) {
                    vst1q_f32(act[m] + t * 4, ::quant::neon::neon_silu_mul(og[m], ou[m]));
                }
            }
            for (int m = 0; m < M; ++m) {
                ::quant::neon::quantize_a8_neon(act[m], &ys[m][ob], 32);
            }
        }
    });
}

void ffn_gate_up_silu_super8_m1(const PackedQ4Super8 *W_gu, int ffn_dim, int cols,
                                const BlockA8 *x, BlockA8 *y_a8, ThreadPool &pool) {
    const BlockA8 *xs[1] = {x};
    BlockA8 *ys[1] = {y_a8};
    ffn_gate_up_silu_super8_impl<1>(W_gu, ffn_dim, cols, xs, ys, pool);
}

void ffn_gate_up_silu_super8_pair_m1(const PackedQ4Super8 *W_gu, int ffn_dim, int cols,
                                     const BlockA8Pair *x, BlockA8Pair *y_a8p, ThreadPool &pool) {
    const int n_sp = cols / 256;
    const int np_out = ffn_dim / 64;
    pool.parallel_for([&](int tid, int nt) {
        const int p0 = np_out * tid / nt;
        const int p1 = np_out * (tid + 1) / nt;
        alignas(16) float act[64];
        for (int op = p0; op < p1; ++op) {
            const int g_base = op * 16;
            for (int t = 0; t < 16; ++t) {
                const PackedQ4Super8 *tile = &W_gu[size_t((g_base + t) * 2) * size_t(n_sp)];
                float32x4_t og = vdupq_n_f32(0.0f);
                float32x4_t ou = vdupq_n_f32(0.0f);
                ::quant::neon::kernel_q4_super8_accum_pair_m1(tile, n_sp, x, og);
                ::quant::neon::kernel_q4_super8_accum_pair_m1(tile + n_sp, n_sp, x, ou);
                vst1q_f32(act + t * 4, ::quant::neon::neon_silu_mul(og, ou));
            }
            ::quant::neon::quantize_a8_pair_neon(act, &y_a8p[op], 64);
        }
    });
}

void ffn_gate_up_silu_super8_m2(const PackedQ4Super8 *W_gu, int ffn_dim, int cols,
                                const BlockA8 *x0, const BlockA8 *x1,
                                BlockA8 *y0_a8, BlockA8 *y1_a8, ThreadPool &pool) {
    const BlockA8 *xs[2] = {x0, x1};
    BlockA8 *ys[2] = {y0_a8, y1_a8};
    ffn_gate_up_silu_super8_impl<2>(W_gu, ffn_dim, cols, xs, ys, pool);
}

void ffn_gate_up_silu_super8_m3(const PackedQ4Super8 *W_gu, int ffn_dim, int cols,
                                const BlockA8 *x0, const BlockA8 *x1, const BlockA8 *x2,
                                BlockA8 *y0_a8, BlockA8 *y1_a8, BlockA8 *y2_a8, ThreadPool &pool) {
    const BlockA8 *xs[3] = {x0, x1, x2};
    BlockA8 *ys[3] = {y0_a8, y1_a8, y2_a8};
    ffn_gate_up_silu_super8_impl<3>(W_gu, ffn_dim, cols, xs, ys, pool);
}

void ffn_gate_up_silu_super8_m4(const PackedQ4Super8 *W_gu, int ffn_dim, int cols,
                                const BlockA8 *x0, const BlockA8 *x1, const BlockA8 *x2, const BlockA8 *x3,
                                BlockA8 *y0_a8, BlockA8 *y1_a8, BlockA8 *y2_a8, BlockA8 *y3_a8, ThreadPool &pool) {
    const BlockA8 *xs[4] = {x0, x1, x2, x3};
    BlockA8 *ys[4] = {y0_a8, y1_a8, y2_a8, y3_a8};
    ffn_gate_up_silu_super8_impl<4>(W_gu, ffn_dim, cols, xs, ys, pool);
}

void ffn_gate_up_silu_super8_prefill_batch(const PackedQ4Super8 *W_gu, int ffn_dim, int cols, int B,
                                           const BlockA8 *const *xs, BlockA8 *const *ys_a8, ThreadPool &pool) {
    if (B == 1) { ffn_gate_up_silu_super8_m1(W_gu, ffn_dim, cols, xs[0], ys_a8[0], pool); return; }
    if (B == 2) { ffn_gate_up_silu_super8_m2(W_gu, ffn_dim, cols, xs[0], xs[1], ys_a8[0], ys_a8[1], pool); return; }
    const int n_sp = cols / 256;
    const int nb_out = ffn_dim / 32;
    pool.parallel_for([&](int tid, int nt) {
        const int b0 = nb_out * tid / nt;
        const int b1 = nb_out * (tid + 1) / nt;
        alignas(16) float act[16][32];
        for (int ob = b0; ob < b1; ++ob) {
            const int g_base = ob * 8;
            for (int t = 0; t < 8; ++t) {
                const PackedQ4Super8 *tile = &W_gu[size_t((g_base + t) * 2) * size_t(n_sp)];
                float32x4_t og_all[16];
                // L1-hot order: finish all B positions on gate strip (4.6 KiB) before loading up strip!
                int b = 0;
                for (; b + 2 <= B; b += 2) {
                    const BlockA8 *xp[2] = {xs[b], xs[b + 1]};
                    float32x4_t og[2] = {vdupq_n_f32(0.0f), vdupq_n_f32(0.0f)};
                    ::quant::neon::kernel_q4_super8_accum<2>(tile, n_sp, xp, og);
                    og_all[b] = og[0];
                    og_all[b + 1] = og[1];
                }
                if (b < B) {
                    const BlockA8 *xp[1] = {xs[b]};
                    float32x4_t og[1] = {vdupq_n_f32(0.0f)};
                    ::quant::neon::kernel_q4_super8_accum<1>(tile, n_sp, xp, og);
                    og_all[b] = og[0];
                }
                b = 0;
                for (; b + 2 <= B; b += 2) {
                    const BlockA8 *xp[2] = {xs[b], xs[b + 1]};
                    float32x4_t ou[2] = {vdupq_n_f32(0.0f), vdupq_n_f32(0.0f)};
                    ::quant::neon::kernel_q4_super8_accum<2>(tile + n_sp, n_sp, xp, ou);
                    vst1q_f32(act[b] + t * 4, ::quant::neon::neon_silu_mul(og_all[b], ou[0]));
                    vst1q_f32(act[b + 1] + t * 4, ::quant::neon::neon_silu_mul(og_all[b + 1], ou[1]));
                }
                if (b < B) {
                    const BlockA8 *xp[1] = {xs[b]};
                    float32x4_t ou[1] = {vdupq_n_f32(0.0f)};
                    ::quant::neon::kernel_q4_super8_accum<1>(tile + n_sp, n_sp, xp, ou);
                    vst1q_f32(act[b] + t * 4, ::quant::neon::neon_silu_mul(og_all[b], ou[0]));
                }
            }
            for (int b = 0; b < B; ++b) {
                ::quant::neon::quantize_a8_neon(act[b], &ys_a8[b][ob], 32);
            }
        }
    });
}

template <int T>
static void ffn_gate_up_silu_super8_prefill_tiled_impl(
    const PackedQ4Super8 *W_gu, int ffn_dim, int cols, int B,
    const BlockA8 *const *xs, BlockA8 *const *ys_a8, ThreadPool &pool) {
    if (B == 1) { ffn_gate_up_silu_super8_m1(W_gu, ffn_dim, cols, xs[0], ys_a8[0], pool); return; }
    if (B == 2) { ffn_gate_up_silu_super8_m2(W_gu, ffn_dim, cols, xs[0], xs[1], ys_a8[0], ys_a8[1], pool); return; }
    const int n_sp = cols / 256;
    const int nb_out = ffn_dim / 32;
    pool.parallel_for([&](int tid, int nt) {
        const int b0 = nb_out * tid / nt;
        const int b1 = nb_out * (tid + 1) / nt;
        alignas(16) float act[16][32];
        for (int ob = b0; ob < b1; ++ob) {
            const int g_base = ob * 8;
            for (int t = 0; t < 8; ++t) {
                const PackedQ4Super8 *tile = &W_gu[size_t((g_base + t) * 2) * size_t(n_sp)];
                float32x4_t og_all[16];
                int b = 0;
                for (; b + T <= B; b += T) {
                    float32x4_t og[T];
                    for (int j = 0; j < T; ++j) og[j] = vdupq_n_f32(0.0f);
                    kernel_q4_super8_accum_shared<T>(tile, n_sp, xs + b, og);
                    for (int j = 0; j < T; ++j) og_all[b + j] = og[j];
                }
                for (; b + 2 <= B; b += 2) {
                    const BlockA8 *xp[2] = {xs[b], xs[b + 1]};
                    float32x4_t og[2] = {vdupq_n_f32(0.0f), vdupq_n_f32(0.0f)};
                    ::quant::neon::kernel_q4_super8_accum<2>(tile, n_sp, xp, og);
                    og_all[b] = og[0];
                    og_all[b + 1] = og[1];
                }
                if (b < B) {
                    const BlockA8 *xp[1] = {xs[b]};
                    float32x4_t og[1] = {vdupq_n_f32(0.0f)};
                    ::quant::neon::kernel_q4_super8_accum<1>(tile, n_sp, xp, og);
                    og_all[b] = og[0];
                }
                b = 0;
                for (; b + T <= B; b += T) {
                    float32x4_t ou[T];
                    for (int j = 0; j < T; ++j) ou[j] = vdupq_n_f32(0.0f);
                    kernel_q4_super8_accum_shared<T>(tile + n_sp, n_sp, xs + b, ou);
                    for (int j = 0; j < T; ++j) {
                        vst1q_f32(act[b + j] + t * 4, ::quant::neon::neon_silu_mul(og_all[b + j], ou[j]));
                    }
                }
                for (; b + 2 <= B; b += 2) {
                    const BlockA8 *xp[2] = {xs[b], xs[b + 1]};
                    float32x4_t ou[2] = {vdupq_n_f32(0.0f), vdupq_n_f32(0.0f)};
                    ::quant::neon::kernel_q4_super8_accum<2>(tile + n_sp, n_sp, xp, ou);
                    vst1q_f32(act[b] + t * 4, ::quant::neon::neon_silu_mul(og_all[b], ou[0]));
                    vst1q_f32(act[b + 1] + t * 4, ::quant::neon::neon_silu_mul(og_all[b + 1], ou[1]));
                }
                if (b < B) {
                    const BlockA8 *xp[1] = {xs[b]};
                    float32x4_t ou[1] = {vdupq_n_f32(0.0f)};
                    ::quant::neon::kernel_q4_super8_accum<1>(tile + n_sp, n_sp, xp, ou);
                    vst1q_f32(act[b] + t * 4, ::quant::neon::neon_silu_mul(og_all[b], ou[0]));
                }
            }
            for (int b = 0; b < B; ++b) {
                ::quant::neon::quantize_a8_neon(act[b], &ys_a8[b][ob], 32);
            }
        }
    });
}

void ffn_gate_up_silu_super8_prefill_tiled(const PackedQ4Super8 *W_gu, int ffn_dim, int cols, int B, int tile_m,
                                           const BlockA8 *const *xs, BlockA8 *const *ys_a8, ThreadPool &pool) {
    if (tile_m == 4) {
        ffn_gate_up_silu_super8_prefill_tiled_impl<4>(W_gu, ffn_dim, cols, B, xs, ys_a8, pool);
    } else if (tile_m == 8) {
        ffn_gate_up_silu_super8_prefill_tiled_impl<8>(W_gu, ffn_dim, cols, B, xs, ys_a8, pool);
    } else {
        ffn_gate_up_silu_super8_prefill_batch(W_gu, ffn_dim, cols, B, xs, ys_a8, pool);
    }
}

void ffn_gate_up_silu_super8_prefill_opt(const PackedQ4Super8 *W_gu, int ffn_dim, int cols, int B,
                                         int tile_m, bool use_asm, bool use_a8x4,
                                         const BlockA8 *const *xs, const BlockA8x4 *const *xs4,
                                         BlockA8 *const *ys_a8, BlockA8x4 *const *ys_a8x4,
                                         ThreadPool &pool) {
    if (B == 1) { ffn_gate_up_silu_super8_m1(W_gu, ffn_dim, cols, xs[0], ys_a8[0], pool); return; }
    if (B == 2) { ffn_gate_up_silu_super8_m2(W_gu, ffn_dim, cols, xs[0], xs[1], ys_a8[0], ys_a8[1], pool); return; }
    const int n_sp = cols / 256;
    const int nb_out = ffn_dim / 32;
    const bool write_a8x4 = (use_a8x4 && ys_a8x4 != nullptr);
    // Process in groups of <=8 tokens per ob so 8 tokens' BlockA8x4 (20.48 KiB) stay L1D-resident
    // across all 16 Gate+Up strips while W_gu[ob] (73.7 KiB) stays L2-resident across groups!
    const int grp_step = (tile_m == 8 && use_a8x4 && B > 8) ? 8 : B;
    pool.parallel_for([&](int tid, int nt) {
        const int b0 = nb_out * tid / nt;
        const int b1 = nb_out * (tid + 1) / nt;
        alignas(16) float act[16][32];
        for (int ob = b0; ob < b1; ++ob) {
            const int g_base = ob * 8;
            for (int bg = 0; bg < B; bg += grp_step) {
                const int bw = std::min(grp_step, B - bg);
                const BlockA8 *const *xs_g = xs + bg;
                const BlockA8x4 *const *xs4_g = xs4 ? (xs4 + (bg >> 2)) : nullptr;
                for (int t = 0; t < 8; ++t) {
                    const PackedQ4Super8 *tile = &W_gu[size_t((g_base + t) * 2) * size_t(n_sp)];
                    alignas(16) float32x4_t og_all[16];
                    alignas(16) float32x4_t ou_all[16];
                    for (int b = 0; b < bw; ++b) {
                        og_all[b] = vdupq_n_f32(0.0f);
                        ou_all[b] = vdupq_n_f32(0.0f);
                    }
                    accum_q4_super8_strip_opt(tile, n_sp, bw, 0, tile_m, use_asm, use_a8x4, xs_g, xs4_g, og_all);
                    accum_q4_super8_strip_opt(tile + n_sp, n_sp, bw, 0, tile_m, use_asm, use_a8x4, xs_g, xs4_g, ou_all);
                    for (int b = 0; b < bw; ++b) {
                        vst1q_f32(act[b] + t * 4, ::quant::neon::neon_silu_mul(og_all[b], ou_all[b]));
                    }
                }
                const int n_g4 = write_a8x4 ? (bw / 4) : 0;
                if (n_g4 > 0) {
                    for (int g4 = 0; g4 < n_g4; ++g4) {
                        quantize_a8x4_block32(&act[g4 * 4], ys_a8x4[(bg >> 2) + g4][ob]);
                    }
                    for (int b = n_g4 * 4; b < bw; ++b) {
                        ::quant::neon::quantize_a8_neon(act[b], &ys_a8[bg + b][ob], 32);
                    }
                } else {
                    for (int b = 0; b < bw; ++b) {
                        ::quant::neon::quantize_a8_neon(act[b], &ys_a8[bg + b][ob], 32);
                    }
                }
            }
        }
    });
}

// K-tiled Down Projection (preserves exact left-to-right K accumulation order!)
template <int M>
static void ffn_down_ktiled_super8_impl(const PackedQ4Super8 *panels, int rows, int cols,
                                        int row_strip, int k_tile,
                                        const BlockA8 *const x[M], float *const y[M],
                                        ThreadPool &pool) {
    const int n_strips = rows / row_strip;
    const int G = row_strip / 4;  // <= 16
    const int n_ktiles = cols / k_tile;
    const int SP = k_tile / 256;
    const int BLK_PER_KT = k_tile / 32;

    pool.parallel_for([&](int tid, int nt) {
        const int s0 = n_strips * tid / nt;
        const int s1 = n_strips * (tid + 1) / nt;
        for (int strip = s0; strip < s1; ++strip) {
            alignas(64) float32x4_t acc[32][M];
            for (int g = 0; g < G; ++g) {
                for (int m = 0; m < M; ++m) acc[g][m] = vdupq_n_f32(0.0f);
            }
            const PackedQ4Super8 *p = &panels[size_t(strip) * size_t(n_ktiles) * size_t(G) * size_t(SP)];
            for (int kt = 0; kt < n_ktiles; ++kt) {
                const BlockA8 *xk[M];
                for (int m = 0; m < M; ++m) xk[m] = x[m] + size_t(kt) * size_t(BLK_PER_KT);
                for (int g = 0; g < G; ++g) {
                    ::quant::neon::kernel_q4_super8_accum<M>(p, SP, xk, acc[g]);
                    p += SP;
                }
            }
            const int row_base = strip * row_strip;
            for (int g = 0; g < G; ++g) {
                for (int m = 0; m < M; ++m) {
                    vst1q_f32(y[m] + row_base + g * 4, acc[g][m]);
                }
            }
        }
    });
}

void ffn_down_ktiled_super8_m1(const PackedQ4Super8 *W, int rows, int cols, int row_strip, int k_tile,
                               const BlockA8 *x, float *y, ThreadPool &pool) {
    const BlockA8 *xs[1] = {x};
    float *ys[1] = {y};
    ffn_down_ktiled_super8_impl<1>(W, rows, cols, row_strip, k_tile, xs, ys, pool);
}

void ffn_down_ktiled_super8_pair_m1(const PackedQ4Super8 *panels, int rows, int cols, int row_strip, int k_tile,
                                    const BlockA8Pair *x, float *y, ThreadPool &pool) {
    const int n_strips = rows / row_strip;
    const int G = row_strip / 4;  // <= 16
    const int n_ktiles = cols / k_tile;
    const int SP = k_tile / 256;
    const int PAIR_PER_KT = k_tile / 64;

    pool.parallel_for([&](int tid, int nt) {
        const int s0 = n_strips * tid / nt;
        const int s1 = n_strips * (tid + 1) / nt;
        for (int strip = s0; strip < s1; ++strip) {
            alignas(64) float32x4_t acc[16];
            for (int g = 0; g < G; ++g) acc[g] = vdupq_n_f32(0.0f);
            const PackedQ4Super8 *p = &panels[size_t(strip) * size_t(n_ktiles) * size_t(G) * size_t(SP)];
            for (int kt = 0; kt < n_ktiles; ++kt) {
                const BlockA8Pair *xk = x + size_t(kt) * size_t(PAIR_PER_KT);
                for (int g = 0; g < G; ++g) {
                    ::quant::neon::kernel_q4_super8_accum_pair_m1(p, SP, xk, acc[g]);
                    p += SP;
                }
            }
            const int row_base = strip * row_strip;
            for (int g = 0; g < G; ++g) vst1q_f32(y + row_base + g * 4, acc[g]);
        }
    });
}

void ffn_down_ktiled_super8_m2(const PackedQ4Super8 *W, int rows, int cols, int row_strip, int k_tile,
                               const BlockA8 *x0, const BlockA8 *x1, float *y0, float *y1, ThreadPool &pool) {
    const BlockA8 *xs[2] = {x0, x1};
    float *ys[2] = {y0, y1};
    ffn_down_ktiled_super8_impl<2>(W, rows, cols, row_strip, k_tile, xs, ys, pool);
}

void ffn_down_ktiled_super8_m3(const PackedQ4Super8 *W, int rows, int cols, int row_strip, int k_tile,
                               const BlockA8 *x0, const BlockA8 *x1, const BlockA8 *x2,
                               float *y0, float *y1, float *y2, ThreadPool &pool) {
    const BlockA8 *xs[3] = {x0, x1, x2};
    float *ys[3] = {y0, y1, y2};
    ffn_down_ktiled_super8_impl<3>(W, rows, cols, row_strip, k_tile, xs, ys, pool);
}

void ffn_down_ktiled_super8_m4(const PackedQ4Super8 *W, int rows, int cols, int row_strip, int k_tile,
                               const BlockA8 *x0, const BlockA8 *x1, const BlockA8 *x2, const BlockA8 *x3,
                               float *y0, float *y1, float *y2, float *y3, ThreadPool &pool) {
    const BlockA8 *xs[4] = {x0, x1, x2, x3};
    float *ys[4] = {y0, y1, y2, y3};
    ffn_down_ktiled_super8_impl<4>(W, rows, cols, row_strip, k_tile, xs, ys, pool);
}

void ffn_down_ktiled_super8_prefill_batch(const PackedQ4Super8 *panels, int rows, int cols,
                                          int row_strip, int k_tile, int B,
                                          const BlockA8 *const *xs, float *const *ys, ThreadPool &pool) {
    if (B == 1) { ffn_down_ktiled_super8_m1(panels, rows, cols, row_strip, k_tile, xs[0], ys[0], pool); return; }
    if (B == 2) { ffn_down_ktiled_super8_m2(panels, rows, cols, row_strip, k_tile, xs[0], xs[1], ys[0], ys[1], pool); return; }
    const int n_strips = rows / row_strip;
    const int G = row_strip / 4;
    const int n_ktiles = cols / k_tile;
    const int SP = k_tile / 256;
    const int BLK_PER_KT = k_tile / 32;

    pool.parallel_for([&](int tid, int nt) {
        const int s0 = n_strips * tid / nt;
        const int s1 = n_strips * (tid + 1) / nt;
        for (int strip = s0; strip < s1; ++strip) {
            alignas(64) float32x4_t acc[16][16];
            for (int g = 0; g < G; ++g) {
                for (int b = 0; b < B; ++b) acc[g][b] = vdupq_n_f32(0.0f);
            }
            const PackedQ4Super8 *p = &panels[size_t(strip) * size_t(n_ktiles) * size_t(G) * size_t(SP)];
            for (int kt = 0; kt < n_ktiles; ++kt) {
                const size_t xoff = size_t(kt) * size_t(BLK_PER_KT);
                for (int g = 0; g < G; ++g) {
                    int b = 0;
                    for (; b + 2 <= B; b += 2) {
                        const BlockA8 *xp[2] = {xs[b] + xoff, xs[b + 1] + xoff};
                        float32x4_t a2[2] = {acc[g][b], acc[g][b + 1]};
                        ::quant::neon::kernel_q4_super8_accum<2>(p, SP, xp, a2);
                        acc[g][b] = a2[0];
                        acc[g][b + 1] = a2[1];
                    }
                    if (b < B) {
                        const BlockA8 *xp[1] = {xs[b] + xoff};
                        float32x4_t a1[1] = {acc[g][b]};
                        ::quant::neon::kernel_q4_super8_accum<1>(p, SP, xp, a1);
                        acc[g][b] = a1[0];
                    }
                    p += SP;
                }
            }
            const int row_base = strip * row_strip;
            for (int g = 0; g < G; ++g) {
                for (int b = 0; b < B; ++b) vst1q_f32(ys[b] + row_base + g * 4, acc[g][b]);
            }
        }
    });
}

template <int T>
static void ffn_down_ktiled_super8_prefill_tiled_impl(
    const PackedQ4Super8 *panels, int rows, int cols, int row_strip, int k_tile, int B,
    const BlockA8 *const *xs, float *const *ys, ThreadPool &pool) {
    if (B == 1) { ffn_down_ktiled_super8_m1(panels, rows, cols, row_strip, k_tile, xs[0], ys[0], pool); return; }
    if (B == 2) { ffn_down_ktiled_super8_m2(panels, rows, cols, row_strip, k_tile, xs[0], xs[1], ys[0], ys[1], pool); return; }
    const int n_strips = rows / row_strip;
    const int G = row_strip / 4;
    const int n_ktiles = cols / k_tile;
    const int SP = k_tile / 256;
    const int BLK_PER_KT = k_tile / 32;

    pool.parallel_for([&](int tid, int nt) {
        const int s0 = n_strips * tid / nt;
        const int s1 = n_strips * (tid + 1) / nt;
        for (int strip = s0; strip < s1; ++strip) {
            alignas(64) float32x4_t acc[16][16];
            for (int g = 0; g < G; ++g) {
                for (int b = 0; b < B; ++b) acc[g][b] = vdupq_n_f32(0.0f);
            }
            const PackedQ4Super8 *p = &panels[size_t(strip) * size_t(n_ktiles) * size_t(G) * size_t(SP)];
            for (int kt = 0; kt < n_ktiles; ++kt) {
                const size_t xoff = size_t(kt) * size_t(BLK_PER_KT);
                for (int g = 0; g < G; ++g) {
                    int b = 0;
                    for (; b + T <= B; b += T) {
                        const BlockA8 *xp[T];
                        float32x4_t sm[T];
                        for (int j = 0; j < T; ++j) {
                            xp[j] = xs[b + j] + xoff;
                            sm[j] = acc[g][b + j];
                        }
                        kernel_q4_super8_accum_shared<T>(p, SP, xp, sm);
                        for (int j = 0; j < T; ++j) acc[g][b + j] = sm[j];
                    }
                    for (; b + 2 <= B; b += 2) {
                        const BlockA8 *xp[2] = {xs[b] + xoff, xs[b + 1] + xoff};
                        float32x4_t a2[2] = {acc[g][b], acc[g][b + 1]};
                        ::quant::neon::kernel_q4_super8_accum<2>(p, SP, xp, a2);
                        acc[g][b] = a2[0];
                        acc[g][b + 1] = a2[1];
                    }
                    if (b < B) {
                        const BlockA8 *xp[1] = {xs[b] + xoff};
                        float32x4_t a1[1] = {acc[g][b]};
                        ::quant::neon::kernel_q4_super8_accum<1>(p, SP, xp, a1);
                        acc[g][b] = a1[0];
                    }
                    p += SP;
                }
            }
            const int row_base = strip * row_strip;
            for (int g = 0; g < G; ++g) {
                for (int b = 0; b < B; ++b) vst1q_f32(ys[b] + row_base + g * 4, acc[g][b]);
            }
        }
    });
}

void ffn_down_ktiled_super8_prefill_tiled(const PackedQ4Super8 *panels, int rows, int cols,
                                          int row_strip, int k_tile, int B, int tile_m,
                                          const BlockA8 *const *xs, float *const *ys, ThreadPool &pool) {
    if (tile_m == 4) {
        ffn_down_ktiled_super8_prefill_tiled_impl<4>(panels, rows, cols, row_strip, k_tile, B, xs, ys, pool);
    } else if (tile_m == 8) {
        ffn_down_ktiled_super8_prefill_tiled_impl<8>(panels, rows, cols, row_strip, k_tile, B, xs, ys, pool);
    } else {
        ffn_down_ktiled_super8_prefill_batch(panels, rows, cols, row_strip, k_tile, B, xs, ys, pool);
    }
}

void ffn_down_ktiled_super8_prefill_opt(const PackedQ4Super8 *panels, int rows, int cols,
                                        int row_strip, int k_tile, int sub_k_tile, int B,
                                        int tile_m, bool use_asm, bool use_a8x4,
                                        const BlockA8 *const *xs, const BlockA8x4 *const *xs4,
                                        float *const *ys, ThreadPool &pool) {
    if (B == 1) { ffn_down_ktiled_super8_m1(panels, rows, cols, row_strip, k_tile, xs[0], ys[0], pool); return; }
    if (B == 2) { ffn_down_ktiled_super8_m2(panels, rows, cols, row_strip, k_tile, xs[0], xs[1], ys[0], ys[1], pool); return; }
    const int n_strips = rows / row_strip;
    const int G = row_strip / 4;
    const int n_ktiles = cols / k_tile;
    const int SP = k_tile / 256;
    const int BLK_PER_KT = k_tile / 32;
    const int eff_sub_k = (sub_k_tile > 0 && (sub_k_tile % 256) == 0 && (k_tile % sub_k_tile) == 0)
                              ? sub_k_tile
                              : k_tile;
    const int n_sub = k_tile / eff_sub_k;
    const int sub_SP = eff_sub_k / 256;
    const int sub_BLK = eff_sub_k / 32;

    pool.parallel_for([&](int tid, int nt) {
        const int s0 = n_strips * tid / nt;
        const int s1 = n_strips * (tid + 1) / nt;
        for (int strip = s0; strip < s1; ++strip) {
            alignas(64) float32x4_t acc[16][16];
            for (int g = 0; g < G; ++g) {
                for (int b = 0; b < B; ++b) acc[g][b] = vdupq_n_f32(0.0f);
            }
            const PackedQ4Super8 *p = &panels[size_t(strip) * size_t(n_ktiles) * size_t(G) * size_t(SP)];
            for (int kt = 0; kt < n_ktiles; ++kt) {
                if (n_sub == 1) {
                    const size_t xoff = size_t(kt) * size_t(BLK_PER_KT);
                    for (int g = 0; g < G; ++g) {
                        accum_q4_super8_strip_opt(p, SP, B, xoff, tile_m, use_asm, use_a8x4, xs, xs4, acc[g]);
                        p += SP;
                    }
                } else {
                    const PackedQ4Super8 *p_kt = p;
                    for (int sk = 0; sk < n_sub; ++sk) {
                        const size_t xoff = size_t(kt) * size_t(BLK_PER_KT) + size_t(sk) * size_t(sub_BLK);
                        for (int g = 0; g < G; ++g) {
                            const PackedQ4Super8 *pg = p_kt + size_t(g) * size_t(SP) + size_t(sk) * size_t(sub_SP);
                            accum_q4_super8_strip_opt(pg, sub_SP, B, xoff, tile_m, use_asm, use_a8x4, xs, xs4, acc[g]);
                        }
                    }
                    p += size_t(G) * size_t(SP);
                }
            }
            const int row_base = strip * row_strip;
            for (int g = 0; g < G; ++g) {
                for (int b = 0; b < B; ++b) vst1q_f32(ys[b] + row_base + g * 4, acc[g][b]);
            }
        }
    });
}

void matvec_q4_packed_m1(const PackedQ4_4 *W, int rows, int cols, const BlockA8 *x, float *y, ThreadPool &pool) {
    const int nb = cols / 32;
    const int groups = rows / 4;
    const BlockA8 *xs[1] = {x};
    pool.parallel_for([&](int tid, int nt) {
        const int g0 = groups * tid / nt;
        const int g1 = groups * (tid + 1) / nt;
        for (int g = g0; g < g1; ++g) {
            float32x4_t out[1];
            ::quant::neon::kernel_q4_packed_4rows<1>(&W[size_t(g) * size_t(nb)], nb, xs, out);
            vst1q_f32(y + g * 4, out[0]);
        }
    });
}

void matvec_q4_raw_a8_m1(const TensorView &W, const BlockA8 *x, float *y, ThreadPool &pool) {
    const int rows = int(W.ne[1]);
    const int nb = int(W.ne[0] / 32);
    const size_t rb = size_t(W.row_bytes);
    const uint8_t *base = W.data;
    const BlockA8 *xs[1] = {x};
    pool.parallel_for([&](int tid, int nt) {
        const int g_total = rows / 4;
        const int g0 = g_total * tid / nt;
        const int g1 = g_total * (tid + 1) / nt;
        for (int g = g0; g < g1; ++g) {
            const int r = g * 4;
            float32x4_t out[1];
            ::quant::neon::kernel_q4_raw_4rows<1>(base + size_t(r + 0) * rb, base + size_t(r + 1) * rb,
                                                  base + size_t(r + 2) * rb, base + size_t(r + 3) * rb,
                                                  nb, xs, out);
            vst1q_f32(y + r, out[0]);
        }
    });
}

void matvec_q4_f32_m1(const TensorView &W, const float *x, float *y, ThreadPool &pool) {
    const int rows = int(W.ne[1]);
    const int nb = int(W.ne[0] / 32);
    const size_t rb = size_t(W.row_bytes);
    const uint8_t *base = W.data;
    pool.parallel_for([&](int tid, int nt) {
        const int r0 = rows * tid / nt;
        const int r1 = rows * (tid + 1) / nt;
        for (int r = r0; r < r1; ++r) {
            const uint8_t *rp = base + size_t(r) * rb;
            float acc = 0.0f;
            for (int b = 0; b < nb; ++b) {
                const uint8_t *blk = rp + size_t(b) * 18;
                const float d = scalar::fp16_to_f32(scalar::read_u16_le(blk));
                ::quant::neon::I8Pair w = ::quant::neon::load_q4_raw(blk + 2);
                const float *xb = x + size_t(b) * 32;
                auto dot_half = [&](int8x16_t wi, const float *xp) -> float32x4_t {
                    int16x8_t lo16 = vmovl_s8(vget_low_s8(wi));
                    int16x8_t hi16 = vmovl_s8(vget_high_s8(wi));
                    float32x4_t s = vmulq_f32(vcvtq_f32_s32(vmovl_s16(vget_low_s16(lo16))), vld1q_f32(xp + 0));
                    s = vfmaq_f32(s, vcvtq_f32_s32(vmovl_s16(vget_high_s16(lo16))), vld1q_f32(xp + 4));
                    s = vfmaq_f32(s, vcvtq_f32_s32(vmovl_s16(vget_low_s16(hi16))), vld1q_f32(xp + 8));
                    s = vfmaq_f32(s, vcvtq_f32_s32(vmovl_s16(vget_high_s16(hi16))), vld1q_f32(xp + 12));
                    return s;
                };
                acc += d * vaddvq_f32(vaddq_f32(dot_half(w.lo, xb), dot_half(w.hi, xb + 16)));
            }
            y[r] = acc;
        }
    });
}

// ============================================================================
// Q4_K / Q6_K Matvecs (Reusing MiniCPM5 v6 kernels for LFM3-Q4_K_M support)
// ============================================================================
void matvec_q4k4_m1(const PackedQ4K4 *W, int rows, int cols, const BlockA8K2 *x, float *y, ThreadPool &pool) {
    const int n_sb = cols / 256;
    const int groups = rows / 4;
    pool.parallel_for([&](int tid, int nt) {
        const int g0 = groups * tid / nt;
        const int g1 = groups * (tid + 1) / nt;
        for (int g = g0; g < g1; ++g) {
            const PackedQ4K4 *p = &W[size_t(g) * size_t(n_sb)];
            float32x4_t acc = vdupq_n_f32(0.0f);
            for (int sb = 0; sb < n_sb; ++sb) ::quant::neon::accum_q4k4_panel_m1(p + sb, x + sb * 4, acc);
            vst1q_f32(y + g * 4, acc);
        }
    });
}

void matvec_q4k4_batch(const PackedQ4K4 *W, int rows, int cols, int B,
                       const BlockA8K2 *const *xs, float *const *ys, ThreadPool &pool) {
    if (B == 1) { matvec_q4k4_m1(W, rows, cols, xs[0], ys[0], pool); return; }
    const int n_sb = cols / 256;
    const int groups = rows / 4;
    pool.parallel_for([&](int tid, int nt) {
        const int g0 = groups * tid / nt;
        const int g1 = groups * (tid + 1) / nt;
        for (int g = g0; g < g1; ++g) {
            const PackedQ4K4 *p = &W[size_t(g) * size_t(n_sb)];
            int b = 0;
            for (; b + 2 <= B; b += 2) {
                float32x4_t a0 = vdupq_n_f32(0.0f), a1 = vdupq_n_f32(0.0f);
                for (int sb = 0; sb < n_sb; ++sb) {
                    ::quant::neon::accum_q4k4_panel_m2(p + sb, xs[b] + sb * 4, xs[b + 1] + sb * 4, a0, a1);
                }
                vst1q_f32(ys[b] + g * 4, a0);
                vst1q_f32(ys[b + 1] + g * 4, a1);
            }
            if (b < B) {
                float32x4_t a0 = vdupq_n_f32(0.0f);
                for (int sb = 0; sb < n_sb; ++sb) ::quant::neon::accum_q4k4_panel_m1(p + sb, xs[b] + sb * 4, a0);
                vst1q_f32(ys[b] + g * 4, a0);
            }
        }
    });
}

void ffn_gate_up_silu_q4k4_m1(const PackedQ4K4 *W_gu, int ffn_dim, int cols,
                              const BlockA8K2 *x, BlockA8K *y_a8, BlockA8K2 *y_a82, ThreadPool &pool) {
    const int n_sb = cols / 256;
    const int nb_out = ffn_dim / 64;  // 64-elem pairs so BlockA8K2 writes cleanly
    pool.parallel_for([&](int tid, int nt) {
        const int p0 = nb_out * tid / nt;
        const int p1 = nb_out * (tid + 1) / nt;
        alignas(16) float act[64];
        for (int op = p0; op < p1; ++op) {
            const int g_base = op * 16;
            for (int t = 0; t < 16; ++t) {
                const PackedQ4K4 *pg = &W_gu[size_t((g_base + t) * 2 + 0) * size_t(n_sb)];
                const PackedQ4K4 *pu = pg + n_sb;
                float32x4_t ag = vdupq_n_f32(0.0f), au = vdupq_n_f32(0.0f);
                for (int sb = 0; sb < n_sb; ++sb) {
                    ::quant::neon::accum_q4k4_panel_m1(pg + sb, x + sb * 4, ag);
                    ::quant::neon::accum_q4k4_panel_m1(pu + sb, x + sb * 4, au);
                }
                vst1q_f32(act + t * 4, ::quant::neon::neon_silu_mul(ag, au));
            }
            if (y_a82) {
                ::quant::neon::quantize_a8k_both_neon(act, y_a8 ? &y_a8[op * 2] : nullptr, &y_a82[op], 64);
            } else if (y_a8) {
                ::quant::neon::quantize_a8k_neon(act, &y_a8[op * 2], 64);
            }
        }
    });
}

void ffn_gate_up_silu_q4k4_batch(const PackedQ4K4 *W_gu, int ffn_dim, int cols, int B,
                                 const BlockA8K2 *const *xs,
                                 BlockA8K *const *ys_a8, BlockA8K2 *const *ys_a82, ThreadPool &pool) {
    if (B == 1) {
        ffn_gate_up_silu_q4k4_m1(W_gu, ffn_dim, cols, xs[0],
                                 ys_a8 ? ys_a8[0] : nullptr, ys_a82 ? ys_a82[0] : nullptr, pool);
        return;
    }
    const int n_sb = cols / 256;
    const int nb_out = ffn_dim / 64;
    pool.parallel_for([&](int tid, int nt) {
        const int p0 = nb_out * tid / nt;
        const int p1 = nb_out * (tid + 1) / nt;
        alignas(16) float act[16][64];
        for (int op = p0; op < p1; ++op) {
            const int g_base = op * 16;
            for (int t = 0; t < 16; ++t) {
                const PackedQ4K4 *pg = &W_gu[size_t((g_base + t) * 2 + 0) * size_t(n_sb)];
                const PackedQ4K4 *pu = pg + n_sb;
                int b = 0;
                for (; b + 2 <= B; b += 2) {
                    float32x4_t ag0 = vdupq_n_f32(0.0f), ag1 = vdupq_n_f32(0.0f);
                    float32x4_t au0 = vdupq_n_f32(0.0f), au1 = vdupq_n_f32(0.0f);
                    for (int sb = 0; sb < n_sb; ++sb) {
                        ::quant::neon::accum_q4k4_panel_m2(pg + sb, xs[b] + sb * 4, xs[b + 1] + sb * 4, ag0, ag1);
                        ::quant::neon::accum_q4k4_panel_m2(pu + sb, xs[b] + sb * 4, xs[b + 1] + sb * 4, au0, au1);
                    }
                    vst1q_f32(act[b] + t * 4, ::quant::neon::neon_silu_mul(ag0, au0));
                    vst1q_f32(act[b + 1] + t * 4, ::quant::neon::neon_silu_mul(ag1, au1));
                }
                if (b < B) {
                    float32x4_t ag = vdupq_n_f32(0.0f), au = vdupq_n_f32(0.0f);
                    for (int sb = 0; sb < n_sb; ++sb) {
                        ::quant::neon::accum_q4k4_panel_m1(pg + sb, xs[b] + sb * 4, ag);
                        ::quant::neon::accum_q4k4_panel_m1(pu + sb, xs[b] + sb * 4, au);
                    }
                    vst1q_f32(act[b] + t * 4, ::quant::neon::neon_silu_mul(ag, au));
                }
            }
            for (int b = 0; b < B; ++b) {
                if (ys_a82 && ys_a82[b]) {
                    ::quant::neon::quantize_a8k_both_neon(act[b], (ys_a8 && ys_a8[b]) ? &ys_a8[b][op * 2] : nullptr,
                                                          &ys_a82[b][op], 64);
                } else if (ys_a8 && ys_a8[b]) {
                    ::quant::neon::quantize_a8k_neon(act[b], &ys_a8[b][op * 2], 64);
                }
            }
        }
    });
}

void matvec_q6k8_m1(const PackedQ6K8 *W, int rows, int cols, const BlockA8K *x, float *y, ThreadPool &pool) {
    const int n_sb = cols / 256;
    const int groups = rows / 4;
    pool.parallel_for([&](int tid, int nt) {
        const int g0 = groups * tid / nt;
        const int g1 = groups * (tid + 1) / nt;
        for (int g = g0; g < g1; ++g) {
            const PackedQ6K8 *p = &W[size_t(g) * size_t(n_sb)];
            float32x4_t acc[1] = {vdupq_n_f32(0.0f)};
            for (int sb = 0; sb < n_sb; ++sb) {
                const BlockA8K *xb[1] = {x + sb * 8};
                ::quant::neon::accum_q6k8_panel_m<1>(p + sb, xb, acc);
            }
            vst1q_f32(y + g * 4, acc[0]);
        }
    });
}

void matvec_q6k8_batch(const PackedQ6K8 *W, int rows, int cols, int B,
                       const BlockA8K *const *xs, float *const *ys, ThreadPool &pool) {
    if (B == 1) { matvec_q6k8_m1(W, rows, cols, xs[0], ys[0], pool); return; }
    const int n_sb = cols / 256;
    const int groups = rows / 4;
    pool.parallel_for([&](int tid, int nt) {
        const int g0 = groups * tid / nt;
        const int g1 = groups * (tid + 1) / nt;
        for (int g = g0; g < g1; ++g) {
            const PackedQ6K8 *p = &W[size_t(g) * size_t(n_sb)];
            int b = 0;
            for (; b + 2 <= B; b += 2) {
                float32x4_t acc[2] = {vdupq_n_f32(0.0f), vdupq_n_f32(0.0f)};
                for (int sb = 0; sb < n_sb; ++sb) {
                    const BlockA8K *xb[2] = {xs[b] + sb * 8, xs[b + 1] + sb * 8};
                    ::quant::neon::accum_q6k8_panel_m<2>(p + sb, xb, acc);
                }
                vst1q_f32(ys[b] + g * 4, acc[0]);
                vst1q_f32(ys[b + 1] + g * 4, acc[1]);
            }
            if (b < B) {
                float32x4_t acc[1] = {vdupq_n_f32(0.0f)};
                for (int sb = 0; sb < n_sb; ++sb) {
                    const BlockA8K *xb[1] = {xs[b] + sb * 8};
                    ::quant::neon::accum_q6k8_panel_m<1>(p + sb, xb, acc);
                }
                vst1q_f32(ys[b] + g * 4, acc[0]);
            }
        }
    });
}

void matvec_q6k6_m1(const PackedQ6K6 *W, int rows, int cols, const BlockA8K *x, float *y, ThreadPool &pool) {
    const int n_sb = cols / 256;
    const int groups = rows / 4;
    pool.parallel_for([&](int tid, int nt) {
        const int g0 = groups * tid / nt;
        const int g1 = groups * (tid + 1) / nt;
        for (int g = g0; g < g1; ++g) {
            const PackedQ6K6 *p = &W[size_t(g) * size_t(n_sb)];
            float32x4_t acc[1] = {vdupq_n_f32(0.0f)};
            for (int sb = 0; sb < n_sb; ++sb) {
                const BlockA8K *xb[1] = {x + sb * 8};
                ::quant::neon::accum_q6k6_panel_m<1>(p + sb, xb, acc);
            }
            vst1q_f32(y + g * 4, acc[0]);
        }
    });
}

void matvec_q6k6_batch(const PackedQ6K6 *W, int rows, int cols, int B,
                       const BlockA8K *const *xs, float *const *ys, ThreadPool &pool) {
    if (B == 1) { matvec_q6k6_m1(W, rows, cols, xs[0], ys[0], pool); return; }
    const int n_sb = cols / 256;
    const int groups = rows / 4;
    pool.parallel_for([&](int tid, int nt) {
        const int g0 = groups * tid / nt;
        const int g1 = groups * (tid + 1) / nt;
        for (int g = g0; g < g1; ++g) {
            const PackedQ6K6 *p = &W[size_t(g) * size_t(n_sb)];
            int b = 0;
            for (; b + 2 <= B; b += 2) {
                float32x4_t acc[2] = {vdupq_n_f32(0.0f), vdupq_n_f32(0.0f)};
                for (int sb = 0; sb < n_sb; ++sb) {
                    const BlockA8K *xb[2] = {xs[b] + sb * 8, xs[b + 1] + sb * 8};
                    ::quant::neon::accum_q6k6_panel_m<2>(p + sb, xb, acc);
                }
                vst1q_f32(ys[b] + g * 4, acc[0]);
                vst1q_f32(ys[b + 1] + g * 4, acc[1]);
            }
            if (b < B) {
                float32x4_t acc[1] = {vdupq_n_f32(0.0f)};
                for (int sb = 0; sb < n_sb; ++sb) {
                    const BlockA8K *xb[1] = {xs[b] + sb * 8};
                    ::quant::neon::accum_q6k6_panel_m<1>(p + sb, xb, acc);
                }
                vst1q_f32(ys[b] + g * 4, acc[0]);
            }
        }
    });
}

// ============================================================================
// Tied Q6_K LM Head (PackedQ6_8, PackedQ6K8, PackedQ6K6, Direct Raw)
// ============================================================================
template <typename Eval4RowsFn>
static int32_t lm_head_generic_m1(int vocab, bool greedy, int top_k,
                                  float rep_penalty, const uint8_t *seen_bitset,
                                  std::vector<TopCandidate> *top_out, float *full_logits,
                                  ThreadPool &pool, Eval4RowsFn &&eval4) {
    const int groups = vocab / 4;
    const int nt = pool.num_threads();

    struct alignas(64) LocalRes {
        float best_val = -std::numeric_limits<float>::infinity();
        int32_t best_id = 0;
        std::vector<TopCandidate> top;
    };
    std::vector<LocalRes> locals(static_cast<size_t>(nt));

    pool.parallel_for([&](int tid, int n_t) {
        const int g0 = groups * tid / n_t;
        const int g1 = groups * (tid + 1) / n_t;
        float best_v = -std::numeric_limits<float>::infinity();
        int32_t best_i = g0 * 4;
        auto &ltop = locals[size_t(tid)].top;
        if (!greedy) ltop.reserve(size_t(top_k) + 1);

        if (greedy && !full_logits && (!seen_bitset || rep_penalty == 1.0f)) {
            for (int g = g0; g < g1; ++g) {
                float vals[4];
                eval4(g, vals);
                const int base_id = g * 4;
                if (vals[0] > best_v) { best_v = vals[0]; best_i = base_id + 0; }
                if (vals[1] > best_v) { best_v = vals[1]; best_i = base_id + 1; }
                if (vals[2] > best_v) { best_v = vals[2]; best_i = base_id + 2; }
                if (vals[3] > best_v) { best_v = vals[3]; best_i = base_id + 3; }
            }
        } else {
            for (int g = g0; g < g1; ++g) {
                float vals[4];
                eval4(g, vals);
                const int base_id = g * 4;
                for (int r = 0; r < 4; ++r) {
                    const int32_t id = base_id + r;
                    const float raw_v = vals[r];
                    if (full_logits) full_logits[id] = raw_v;
                    const float v = apply_rep_penalty_val(raw_v, id, rep_penalty, seen_bitset);
                    if (greedy) {
                        if (v > best_v) { best_v = v; best_i = id; }
                    } else {
                        insert_topk(ltop, v, id, size_t(top_k));
                    }
                }
            }
        }
        locals[size_t(tid)].best_val = best_v;
        locals[size_t(tid)].best_id = best_i;
    });

    if (greedy) {
        float bv = locals[0].best_val;
        int32_t bi = locals[0].best_id;
        for (int t = 1; t < nt; ++t) {
            if (locals[size_t(t)].best_val > bv ||
                (locals[size_t(t)].best_val == bv && locals[size_t(t)].best_id < bi)) {
                bv = locals[size_t(t)].best_val;
                bi = locals[size_t(t)].best_id;
            }
        }
        return bi;
    }

    std::vector<TopCandidate> merged;
    merged.reserve(size_t(top_k) + 1);
    for (int t = 0; t < nt; ++t) {
        for (const auto &c : locals[size_t(t)].top) insert_topk(merged, c.logit, c.id, size_t(top_k));
    }
    std::sort(merged.begin(), merged.end(), [](const TopCandidate &a, const TopCandidate &b) {
        return a.logit != b.logit ? a.logit > b.logit : a.id < b.id;
    });
    if (top_out) *top_out = std::move(merged);
    return (top_out && !top_out->empty()) ? (*top_out)[0].id : 0;
}

template <int M, typename EvalM4RowsFn>
static void lm_head_generic_batch_argmax(int vocab, int32_t out_ids[4], ThreadPool &pool,
                                         EvalM4RowsFn &&eval4m) {
    const int groups = vocab / 4;
    const int nt = pool.num_threads();
    struct alignas(64) LocalRes {
        float best_val[M];
        int32_t best_id[M];
    };
    std::vector<LocalRes> locals(static_cast<size_t>(nt));

    pool.parallel_for([&](int tid, int n_t) {
        const int g0 = groups * tid / n_t;
        const int g1 = groups * (tid + 1) / n_t;
        float bv[M];
        int32_t bi[M];
        for (int m = 0; m < M; ++m) { bv[m] = -std::numeric_limits<float>::infinity(); bi[m] = g0 * 4; }
        for (int g = g0; g < g1; ++g) {
            float vals[M][4];
            eval4m(g, vals);
            const int base_id = g * 4;
            for (int m = 0; m < M; ++m) {
                for (int r = 0; r < 4; ++r) {
                    if (vals[m][r] > bv[m]) { bv[m] = vals[m][r]; bi[m] = base_id + r; }
                }
            }
        }
        for (int m = 0; m < M; ++m) {
            locals[size_t(tid)].best_val[m] = bv[m];
            locals[size_t(tid)].best_id[m] = bi[m];
        }
    });

    for (int m = 0; m < M; ++m) {
        float bv = locals[0].best_val[m];
        int32_t bi = locals[0].best_id[m];
        for (int t = 1; t < nt; ++t) {
            if (locals[size_t(t)].best_val[m] > bv ||
                (locals[size_t(t)].best_val[m] == bv && locals[size_t(t)].best_id[m] < bi)) {
                bv = locals[size_t(t)].best_val[m];
                bi = locals[size_t(t)].best_id[m];
            }
        }
        out_ids[m] = bi;
    }
}

int32_t lm_head_q6_8_m1(const PackedQ6_8 *W, int vocab, int cols, const BlockA8 *x,
                        bool greedy, int top_k, float rep_penalty, const uint8_t *seen_bitset,
                        std::vector<TopCandidate> *top_out, float *full_logits, ThreadPool &pool) {
    const int nb = cols / 256;
    const BlockA8 *xs[1] = {x};
    return lm_head_generic_m1(vocab, greedy, top_k, rep_penalty, seen_bitset, top_out, full_logits, pool,
                              [&](int g, float vals[4]) {
                                  float32x4_t out[1];
                                  ::quant::neon::kernel_q6_8_4rows<1>(&W[size_t(g) * size_t(nb)], nb, xs, out);
                                  vst1q_f32(vals, out[0]);
                              });
}

void lm_head_q6_8_batch_argmax(const PackedQ6_8 *W, int vocab, int cols, int M,
                               const BlockA8 *const xs[4], int32_t out_ids[4], ThreadPool &pool) {
    const int nb = cols / 256;
    auto run = [&](auto tag) {
        constexpr int MM = decltype(tag)::value;
        const BlockA8 *xm[MM];
        for (int m = 0; m < MM; ++m) xm[m] = xs[m];
        lm_head_generic_batch_argmax<MM>(vocab, out_ids, pool, [&](int g, float vals[MM][4]) {
            float32x4_t out[MM];
            ::quant::neon::kernel_q6_8_4rows<MM>(&W[size_t(g) * size_t(nb)], nb, xm, out);
            for (int m = 0; m < MM; ++m) vst1q_f32(vals[m], out[m]);
        });
    };
    if (M == 1) run(std::integral_constant<int, 1>{});
    else if (M == 2) run(std::integral_constant<int, 2>{});
    else if (M == 3) run(std::integral_constant<int, 3>{});
    else run(std::integral_constant<int, 4>{});
}

int32_t lm_head_q6k8_m1(const PackedQ6K8 *W, int vocab, int cols, const BlockA8K *x,
                        bool greedy, int top_k, float rep_penalty, const uint8_t *seen_bitset,
                        std::vector<TopCandidate> *top_out, float *full_logits, ThreadPool &pool) {
    const int nb = cols / 256;
    return lm_head_generic_m1(vocab, greedy, top_k, rep_penalty, seen_bitset, top_out, full_logits, pool,
                              [&](int g, float vals[4]) {
                                  const PackedQ6K8 *p = &W[size_t(g) * size_t(nb)];
                                  float32x4_t acc[1] = {vdupq_n_f32(0.0f)};
                                  for (int sb = 0; sb < nb; ++sb) {
                                      const BlockA8K *xb[1] = {x + sb * 8};
                                      ::quant::neon::accum_q6k8_panel_m<1>(p + sb, xb, acc);
                                  }
                                  vst1q_f32(vals, acc[0]);
                              });
}

void lm_head_q6k8_batch_argmax(const PackedQ6K8 *W, int vocab, int cols, int M,
                               const BlockA8K *const xs[4], int32_t out_ids[4], ThreadPool &pool) {
    const int nb = cols / 256;
    auto run = [&](auto tag) {
        constexpr int MM = decltype(tag)::value;
        lm_head_generic_batch_argmax<MM>(vocab, out_ids, pool, [&](int g, float vals[MM][4]) {
            const PackedQ6K8 *p = &W[size_t(g) * size_t(nb)];
            float32x4_t acc[MM];
            for (int m = 0; m < MM; ++m) acc[m] = vdupq_n_f32(0.0f);
            for (int sb = 0; sb < nb; ++sb) {
                const BlockA8K *xb[MM];
                for (int m = 0; m < MM; ++m) xb[m] = xs[m] + sb * 8;
                ::quant::neon::accum_q6k8_panel_m<MM>(p + sb, xb, acc);
            }
            for (int m = 0; m < MM; ++m) vst1q_f32(vals[m], acc[m]);
        });
    };
    if (M == 1) run(std::integral_constant<int, 1>{});
    else if (M == 2) run(std::integral_constant<int, 2>{});
    else if (M == 3) run(std::integral_constant<int, 3>{});
    else run(std::integral_constant<int, 4>{});
}

int32_t lm_head_q6k6_m1(const PackedQ6K6 *W, int vocab, int cols, const BlockA8K *x,
                        bool greedy, int top_k, float rep_penalty, const uint8_t *seen_bitset,
                        std::vector<TopCandidate> *top_out, float *full_logits, ThreadPool &pool) {
    const int nb = cols / 256;
    return lm_head_generic_m1(vocab, greedy, top_k, rep_penalty, seen_bitset, top_out, full_logits, pool,
                              [&](int g, float vals[4]) {
                                  const PackedQ6K6 *p = &W[size_t(g) * size_t(nb)];
                                  float32x4_t acc[1] = {vdupq_n_f32(0.0f)};
                                  for (int sb = 0; sb < nb; ++sb) {
                                      const BlockA8K *xb[1] = {x + sb * 8};
                                      ::quant::neon::accum_q6k6_panel_m<1>(p + sb, xb, acc);
                                  }
                                  vst1q_f32(vals, acc[0]);
                              });
}

void lm_head_q6k6_batch_argmax(const PackedQ6K6 *W, int vocab, int cols, int M,
                               const BlockA8K *const xs[4], int32_t out_ids[4], ThreadPool &pool) {
    const int nb = cols / 256;
    auto run = [&](auto tag) {
        constexpr int MM = decltype(tag)::value;
        lm_head_generic_batch_argmax<MM>(vocab, out_ids, pool, [&](int g, float vals[MM][4]) {
            const PackedQ6K6 *p = &W[size_t(g) * size_t(nb)];
            float32x4_t acc[MM];
            for (int m = 0; m < MM; ++m) acc[m] = vdupq_n_f32(0.0f);
            for (int sb = 0; sb < nb; ++sb) {
                const BlockA8K *xb[MM];
                for (int m = 0; m < MM; ++m) xb[m] = xs[m] + sb * 8;
                ::quant::neon::accum_q6k6_panel_m<MM>(p + sb, xb, acc);
            }
            for (int m = 0; m < MM; ++m) vst1q_f32(vals[m], acc[m]);
        });
    };
    if (M == 1) run(std::integral_constant<int, 1>{});
    else if (M == 2) run(std::integral_constant<int, 2>{});
    else if (M == 3) run(std::integral_constant<int, 3>{});
    else run(std::integral_constant<int, 4>{});
}

int32_t lm_head_q6_raw_a8_m1(const TensorView &W, const BlockA8 *x,
                             bool greedy, int top_k, float rep_penalty, const uint8_t *seen_bitset,
                             std::vector<TopCandidate> *top_out, float *full_logits, ThreadPool &pool) {
    const int vocab = int(W.ne[1]);
    const int nb = int(W.ne[0] / 256);
    const size_t rb = size_t(W.row_bytes);
    const uint8_t *base = W.data;
    return lm_head_generic_m1(vocab, greedy, top_k, rep_penalty, seen_bitset, top_out, full_logits, pool,
                              [&](int g, float vals[4]) {
                                  const int r = g * 4;
                                  float32x4_t out = ::quant::neon::kernel_q6_k_raw_4rows(
                                      base + size_t(r + 0) * rb, base + size_t(r + 1) * rb,
                                      base + size_t(r + 2) * rb, base + size_t(r + 3) * rb, nb, x);
                                  vst1q_f32(vals, out);
                              });
}

// ============================================================================
// LFM3 ShortConv (7-tap causal depthwise conv along contiguous 2048 channels)
// ============================================================================
void shortconv_step_neon(const float *B, const float *C, const float *X,
                         const float *conv_w_t, const float *h_ptrs[6],
                         float *a_out, float *y_out) {
    const float *w0 = conv_w_t + 0 * kHiddenSize;
    const float *w1 = conv_w_t + 1 * kHiddenSize;
    const float *w2 = conv_w_t + 2 * kHiddenSize;
    const float *w3 = conv_w_t + 3 * kHiddenSize;
    const float *w4 = conv_w_t + 4 * kHiddenSize;
    const float *w5 = conv_w_t + 5 * kHiddenSize;
    const float *w6 = conv_w_t + 6 * kHiddenSize;

    const float *h0 = h_ptrs[0];
    const float *h1 = h_ptrs[1];
    const float *h2 = h_ptrs[2];
    const float *h3 = h_ptrs[3];
    const float *h4 = h_ptrs[4];
    const float *h5 = h_ptrs[5];

    if (h0 && h1 && h2 && h3 && h4 && h5) {
        // Fast steady-state path (t >= 6): zero branches inside vector loop!
        for (int c = 0; c < kHiddenSize; c += 8) {
            float32x4_t a0 = vmulq_f32(vld1q_f32(B + c), vld1q_f32(X + c));
            float32x4_t a1 = vmulq_f32(vld1q_f32(B + c + 4), vld1q_f32(X + c + 4));
            vst1q_f32(a_out + c, a0);
            vst1q_f32(a_out + c + 4, a1);

            float32x4_t s0 = vmulq_f32(vld1q_f32(w0 + c), vld1q_f32(h0 + c));
            float32x4_t s1 = vmulq_f32(vld1q_f32(w0 + c + 4), vld1q_f32(h0 + c + 4));
            s0 = vfmaq_f32(s0, vld1q_f32(w1 + c), vld1q_f32(h1 + c));
            s1 = vfmaq_f32(s1, vld1q_f32(w1 + c + 4), vld1q_f32(h1 + c + 4));
            s0 = vfmaq_f32(s0, vld1q_f32(w2 + c), vld1q_f32(h2 + c));
            s1 = vfmaq_f32(s1, vld1q_f32(w2 + c + 4), vld1q_f32(h2 + c + 4));
            s0 = vfmaq_f32(s0, vld1q_f32(w3 + c), vld1q_f32(h3 + c));
            s1 = vfmaq_f32(s1, vld1q_f32(w3 + c + 4), vld1q_f32(h3 + c + 4));
            s0 = vfmaq_f32(s0, vld1q_f32(w4 + c), vld1q_f32(h4 + c));
            s1 = vfmaq_f32(s1, vld1q_f32(w4 + c + 4), vld1q_f32(h4 + c + 4));
            s0 = vfmaq_f32(s0, vld1q_f32(w5 + c), vld1q_f32(h5 + c));
            s1 = vfmaq_f32(s1, vld1q_f32(w5 + c + 4), vld1q_f32(h5 + c + 4));
            s0 = vfmaq_f32(s0, vld1q_f32(w6 + c), a0);
            s1 = vfmaq_f32(s1, vld1q_f32(w6 + c + 4), a1);

            vst1q_f32(y_out + c, vmulq_f32(vld1q_f32(C + c), s0));
            vst1q_f32(y_out + c + 4, vmulq_f32(vld1q_f32(C + c + 4), s1));
        }
    } else {
        // Early positions t < 6 (zero-padded missing history)
        for (int c = 0; c < kHiddenSize; c += 4) {
            float32x4_t a = vmulq_f32(vld1q_f32(B + c), vld1q_f32(X + c));
            vst1q_f32(a_out + c, a);
            float32x4_t s = vmulq_f32(vld1q_f32(w6 + c), a);
            if (h0) s = vfmaq_f32(s, vld1q_f32(w0 + c), vld1q_f32(h0 + c));
            if (h1) s = vfmaq_f32(s, vld1q_f32(w1 + c), vld1q_f32(h1 + c));
            if (h2) s = vfmaq_f32(s, vld1q_f32(w2 + c), vld1q_f32(h2 + c));
            if (h3) s = vfmaq_f32(s, vld1q_f32(w3 + c), vld1q_f32(h3 + c));
            if (h4) s = vfmaq_f32(s, vld1q_f32(w4 + c), vld1q_f32(h4 + c));
            if (h5) s = vfmaq_f32(s, vld1q_f32(w5 + c), vld1q_f32(h5 + c));
            vst1q_f32(y_out + c, vmulq_f32(vld1q_f32(C + c), s));
        }
    }
}

void shortconv_fused_q4_super8_m1(const PackedQ4Super8 *W_bcx_interleaved,
                                  const float *conv_w_t, const float *h_ptrs[6],
                                  const BlockA8 *u_a8, float *a_out, BlockA8 *out_a8,
                                  ThreadPool &pool) {
    const int n_sp = kHiddenSize / 256;  // 8
    const int nb_out = kHiddenSize / 32; // 64
    const BlockA8 *xs[1] = {u_a8};
    const bool full_hist = (h_ptrs[0] && h_ptrs[1] && h_ptrs[2] && h_ptrs[3] && h_ptrs[4] && h_ptrs[5]);

    pool.parallel_for([&](int tid, int nt) {
        const int ob0 = nb_out * tid / nt;
        const int ob1 = nb_out * (tid + 1) / nt;
        alignas(16) float y32[32];
        for (int ob = ob0; ob < ob1; ++ob) {
            for (int t = 0; t < 8; ++t) {
                const int c = ob * 32 + t * 4;
                const size_t tile_idx = size_t(ob * 8 + t) * 3 * size_t(n_sp);
                float32x4_t vb[1] = {vdupq_n_f32(0.0f)};
                float32x4_t vc[1] = {vdupq_n_f32(0.0f)};
                float32x4_t vx[1] = {vdupq_n_f32(0.0f)};
                ::quant::neon::kernel_q4_super8_accum<1>(&W_bcx_interleaved[tile_idx + 0 * n_sp], n_sp, xs, vb);
                ::quant::neon::kernel_q4_super8_accum<1>(&W_bcx_interleaved[tile_idx + 1 * n_sp], n_sp, xs, vc);
                ::quant::neon::kernel_q4_super8_accum<1>(&W_bcx_interleaved[tile_idx + 2 * n_sp], n_sp, xs, vx);

                float32x4_t va = vmulq_f32(vb[0], vx[0]);
                vst1q_f32(a_out + c, va);
                float32x4_t vs;
                if (full_hist) {
                    vs = vmulq_f32(vld1q_f32(conv_w_t + 0 * kHiddenSize + c), vld1q_f32(h_ptrs[0] + c));
                    vs = vfmaq_f32(vs, vld1q_f32(conv_w_t + 1 * kHiddenSize + c), vld1q_f32(h_ptrs[1] + c));
                    vs = vfmaq_f32(vs, vld1q_f32(conv_w_t + 2 * kHiddenSize + c), vld1q_f32(h_ptrs[2] + c));
                    vs = vfmaq_f32(vs, vld1q_f32(conv_w_t + 3 * kHiddenSize + c), vld1q_f32(h_ptrs[3] + c));
                    vs = vfmaq_f32(vs, vld1q_f32(conv_w_t + 4 * kHiddenSize + c), vld1q_f32(h_ptrs[4] + c));
                    vs = vfmaq_f32(vs, vld1q_f32(conv_w_t + 5 * kHiddenSize + c), vld1q_f32(h_ptrs[5] + c));
                    vs = vfmaq_f32(vs, vld1q_f32(conv_w_t + 6 * kHiddenSize + c), va);
                } else {
                    vs = vmulq_f32(vld1q_f32(conv_w_t + 6 * kHiddenSize + c), va);
                    for (int j = 0; j < 6; ++j) {
                        if (h_ptrs[j]) {
                            vs = vfmaq_f32(vs, vld1q_f32(conv_w_t + j * kHiddenSize + c), vld1q_f32(h_ptrs[j] + c));
                        }
                    }
                }
                vst1q_f32(y32 + t * 4, vmulq_f32(vc[0], vs));
            }
            ::quant::neon::quantize_a8_neon(y32, &out_a8[ob], 32);
        }
    });
}

void shortconv_fused_q4_super8_pair_m1(const PackedQ4Super8 *W_bcx_interleaved,
                                       const float *conv_w_t, const float *h_ptrs[6],
                                       const BlockA8Pair *u_a8p, float *a_out, BlockA8Pair *out_a8p,
                                       ThreadPool &pool) {
    const int n_sp = kHiddenSize / 256;  // 8
    const int np_out = kHiddenSize / 64; // 32
    const bool full_hist = (h_ptrs[0] && h_ptrs[1] && h_ptrs[2] && h_ptrs[3] && h_ptrs[4] && h_ptrs[5]);

    pool.parallel_for([&](int tid, int nt) {
        const int p0 = np_out * tid / nt;
        const int p1 = np_out * (tid + 1) / nt;
        alignas(16) float y64[64];
        for (int op = p0; op < p1; ++op) {
            for (int t = 0; t < 16; ++t) {
                const int c = op * 64 + t * 4;
                const size_t tile_idx = size_t(op * 16 + t) * 3 * size_t(n_sp);
                float32x4_t vb = vdupq_n_f32(0.0f);
                float32x4_t vc = vdupq_n_f32(0.0f);
                float32x4_t vx = vdupq_n_f32(0.0f);
                ::quant::neon::kernel_q4_super8_accum_pair_m1(&W_bcx_interleaved[tile_idx + 0 * n_sp], n_sp, u_a8p, vb);
                ::quant::neon::kernel_q4_super8_accum_pair_m1(&W_bcx_interleaved[tile_idx + 1 * n_sp], n_sp, u_a8p, vc);
                ::quant::neon::kernel_q4_super8_accum_pair_m1(&W_bcx_interleaved[tile_idx + 2 * n_sp], n_sp, u_a8p, vx);

                float32x4_t va = vmulq_f32(vb, vx);
                vst1q_f32(a_out + c, va);
                float32x4_t vs;
                if (full_hist) {
                    vs = vmulq_f32(vld1q_f32(conv_w_t + 0 * kHiddenSize + c), vld1q_f32(h_ptrs[0] + c));
                    vs = vfmaq_f32(vs, vld1q_f32(conv_w_t + 1 * kHiddenSize + c), vld1q_f32(h_ptrs[1] + c));
                    vs = vfmaq_f32(vs, vld1q_f32(conv_w_t + 2 * kHiddenSize + c), vld1q_f32(h_ptrs[2] + c));
                    vs = vfmaq_f32(vs, vld1q_f32(conv_w_t + 3 * kHiddenSize + c), vld1q_f32(h_ptrs[3] + c));
                    vs = vfmaq_f32(vs, vld1q_f32(conv_w_t + 4 * kHiddenSize + c), vld1q_f32(h_ptrs[4] + c));
                    vs = vfmaq_f32(vs, vld1q_f32(conv_w_t + 5 * kHiddenSize + c), vld1q_f32(h_ptrs[5] + c));
                    vs = vfmaq_f32(vs, vld1q_f32(conv_w_t + 6 * kHiddenSize + c), va);
                } else {
                    vs = vmulq_f32(vld1q_f32(conv_w_t + 6 * kHiddenSize + c), va);
                    for (int j = 0; j < 6; ++j) {
                        if (h_ptrs[j]) {
                            vs = vfmaq_f32(vs, vld1q_f32(conv_w_t + j * kHiddenSize + c), vld1q_f32(h_ptrs[j] + c));
                        }
                    }
                }
                vst1q_f32(y64 + t * 4, vmulq_f32(vc, vs));
            }
            ::quant::neon::quantize_a8_pair_neon(y64, &out_a8p[op], 64);
        }
    });
}

// ============================================================================
// LFM3 GQA-4 Attention (16 Q heads, 4 KV heads, head_dim=128, scale=1/sqrt(128))
// Fuses per-head sigmoid(gate_logits16[h]) directly into output.
// ============================================================================
static inline void run_gqa4_group_range(const Session &sess, bool is_sliding, int type_idx,
                                        int kvh, int lo, int hi_incl, bool allow_staged,
                                        const float *q_group, float scale,
                                        float out4[4][128], float max4[4], float sum4[4]) {
    const float *q0 = q_group + 0 * 128;
    const float *q1 = q_group + 1 * 128;
    const float *q2 = q_group + 2 * 128;
    const float *q3 = q_group + 3 * 128;
    for (int h = 0; h < 4; ++h) {
        max4[h] = -std::numeric_limits<float>::infinity();
        sum4[h] = 0.0f;
        std::memset(out4[h], 0, 128 * sizeof(float));
    }
    const int len = hi_incl - lo + 1;
    if (len <= 0) return;

    const int committed_pos = sess.pos();
    // Online softmax in 256-token tiles (zero heap allocation, exact numerical stability!)
    constexpr int kTile = 256;
    float sc[4][kTile];

    for (int t0 = lo; t0 <= hi_incl; t0 += kTile) {
        const int t1 = std::min(hi_incl, t0 + kTile - 1);
        const int tlen = t1 - t0 + 1;
        float tile_max[4] = {
            -std::numeric_limits<float>::infinity(), -std::numeric_limits<float>::infinity(),
            -std::numeric_limits<float>::infinity(), -std::numeric_limits<float>::infinity()
        };

        for (int i = 0; i < tlen; ++i) {
            const int p = t0 + i;
            float d4[4];
            if (allow_staged && p >= committed_pos) {
                const int m = p - committed_pos;
                if (is_sliding) {
                    if (sess.swa_prec() == PagePrec::FP32) {
                        dot_f32_4heads_128(q0, q1, q2, q3,
                                           sess.swa_k_staged_f32_ptr(type_idx, m) + kvh * 128, d4);
                    } else {
                        dot_fp16_4heads_128(q0, q1, q2, q3,
                                            sess.swa_k_staged_fp16_ptr(type_idx, m) + kvh * 128, d4);
                    }
                } else {
                    const PagePrec sprec = sess.staged_global_prec();
                    if (sprec == PagePrec::FP16) {
                        dot_fp16_4heads_128(q0, q1, q2, q3,
                                            sess.global_k_staged_fp16_ptr(type_idx, m) + kvh * 128, d4);
                    } else if (sprec == PagePrec::Q8_0) {
                        dot_q8_4heads_128(q0, q1, q2, q3,
                                          sess.global_k_staged_q8_ptr(type_idx, m) + kvh * 128,
                                          sess.global_k_staged_q8_scale_ptr(type_idx, m) + kvh * 4, d4);
                    } else {
                        dot_f32_4heads_128(q0, q1, q2, q3,
                                           sess.global_k_staged_f32_ptr(type_idx, m) + kvh * 128, d4);
                    }
                }
            } else if (is_sliding) {
                if (sess.swa_prec() == PagePrec::FP32) {
                    dot_f32_4heads_128(q0, q1, q2, q3, sess.swa_k_fp32_ptr(type_idx, p, kvh), d4);
                } else {
                    dot_fp16_4heads_128(q0, q1, q2, q3, sess.swa_k_fp16_ptr(type_idx, p, kvh), d4);
                }
            } else {
                const int pi = p / kKvPageSize;
                const int po = p % kKvPageSize;
                const GlobalKvPage *pg = sess.global_page(type_idx, pi);
                const size_t base = size_t(po) * (kNumKvHeads * kHeadDim) + size_t(kvh) * kHeadDim;
                if (pg->prec == PagePrec::FP16) {
                    dot_fp16_4heads_128(q0, q1, q2, q3, pg->k16.data() + base, d4);
                } else if (pg->prec == PagePrec::Q8_0) {
                    dot_q8_4heads_128(q0, q1, q2, q3, pg->k8.data() + base,
                                      pg->k8_s.data() + size_t(po) * 16 + size_t(kvh) * 4, d4);
                } else {
                    dot_f32_4heads_128(q0, q1, q2, q3, pg->k32.data() + base, d4);
                }
            }
            for (int h = 0; h < 4; ++h) {
                float s = d4[h] * scale;
                sc[h][i] = s;
                if (s > tile_max[h]) tile_max[h] = s;
            }
        }

        // Rescale previous running accumulators if tile_max > max4
        float new_max[4];
        for (int h = 0; h < 4; ++h) {
            new_max[h] = std::max(max4[h], tile_max[h]);
            if (sum4[h] > 0.0f && new_max[h] > max4[h]) {
                const float alpha = std::exp(max4[h] - new_max[h]);
                sum4[h] *= alpha;
                scale_128(out4[h], alpha);
            }
            max4[h] = new_max[h];
        }

        // Vectorized exp(sc - new_max) & V accumulation
        for (int h = 0; h < 4; ++h) {
            float32x4_t vmax = vdupq_n_f32(new_max[h]);
            float se = 0.0f;
            int i = 0;
            for (; i + 4 <= tlen; i += 4) {
                float32x4_t e = ::quant::neon::neon_exp_f32(vsubq_f32(vld1q_f32(&sc[h][i]), vmax));
                vst1q_f32(&sc[h][i], e);
                se += vaddvq_f32(e);
            }
            for (; i < tlen; ++i) {
                float e = std::exp(sc[h][i] - new_max[h]);
                sc[h][i] = e;
                se += e;
            }
            sum4[h] += se;
        }

        for (int i = 0; i < tlen; ++i) {
            const int p = t0 + i;
            const float w4[4] = {sc[0][i], sc[1][i], sc[2][i], sc[3][i]};
            if (allow_staged && p >= committed_pos) {
                const int m = p - committed_pos;
                if (is_sliding) {
                    if (sess.swa_prec() == PagePrec::FP32) {
                        accum_v_f32_4heads_128(sess.swa_v_staged_f32_ptr(type_idx, m) + kvh * 128,
                                               w4, out4[0], out4[1], out4[2], out4[3]);
                    } else {
                        accum_v_fp16_4heads_128(sess.swa_v_staged_fp16_ptr(type_idx, m) + kvh * 128,
                                                w4, out4[0], out4[1], out4[2], out4[3]);
                    }
                } else {
                    const PagePrec sprec = sess.staged_global_prec();
                    if (sprec == PagePrec::FP16) {
                        accum_v_fp16_4heads_128(sess.global_v_staged_fp16_ptr(type_idx, m) + kvh * 128,
                                                w4, out4[0], out4[1], out4[2], out4[3]);
                    } else if (sprec == PagePrec::Q8_0) {
                        accum_v_q8_4heads_128(sess.global_v_staged_q8_ptr(type_idx, m) + kvh * 128,
                                              sess.global_v_staged_q8_scale_ptr(type_idx, m) + kvh * 4,
                                              w4, out4[0], out4[1], out4[2], out4[3]);
                    } else {
                        accum_v_f32_4heads_128(sess.global_v_staged_f32_ptr(type_idx, m) + kvh * 128,
                                               w4, out4[0], out4[1], out4[2], out4[3]);
                    }
                }
            } else if (is_sliding) {
                if (sess.swa_prec() == PagePrec::FP32) {
                    accum_v_f32_4heads_128(sess.swa_v_fp32_ptr(type_idx, p, kvh), w4,
                                           out4[0], out4[1], out4[2], out4[3]);
                } else {
                    accum_v_fp16_4heads_128(sess.swa_v_fp16_ptr(type_idx, p, kvh), w4,
                                            out4[0], out4[1], out4[2], out4[3]);
                }
            } else {
                const int pi = p / kKvPageSize;
                const int po = p % kKvPageSize;
                const GlobalKvPage *pg = sess.global_page(type_idx, pi);
                const size_t base = size_t(po) * (kNumKvHeads * kHeadDim) + size_t(kvh) * kHeadDim;
                if (pg->prec == PagePrec::FP16) {
                    accum_v_fp16_4heads_128(pg->v16.data() + base, w4, out4[0], out4[1], out4[2], out4[3]);
                } else if (pg->prec == PagePrec::Q8_0) {
                    accum_v_q8_4heads_128(pg->v8.data() + base,
                                          pg->v8_s.data() + size_t(po) * 16 + size_t(kvh) * 4,
                                          w4, out4[0], out4[1], out4[2], out4[3]);
                } else {
                    accum_v_f32_4heads_128(pg->v32.data() + base, w4, out4[0], out4[1], out4[2], out4[3]);
                }
            }
        }
    }
}

void gqa4_attention_single(const Session &sess, bool is_sliding, int type_idx, int abs_pos,
                           bool allow_staged, const float *q, const float *gate_logits16,
                           float *attn_out, ThreadPool &pool) {
    const float scale = 1.0f / std::sqrt(float(kHeadDim));
    const int lo = is_sliding ? std::max(0, abs_pos - (kSlidingWindow - 1)) : 0;
    const int hi = abs_pos;
    const int total_len = hi - lo + 1;

    // Precompute sigmoid(gate[0..15])
    float gsig[16];
    for (int h = 0; h < 16; ++h) {
        gsig[h] = 1.0f / (1.0f + std::exp(-gate_logits16[h]));
    }

    // Short context (<= 256) or 4 KV groups mapped directly to 4 threads (1 KV group per thread!)
    // Since LFM3 has 4 KV heads and UNO Q has 4 cores, mapping kvh 0..3 -> tid 0..3 gives
    // 100% balanced 4-core parallelism even at 32K with ZERO split-K merge overhead!
    // For nt > 4 or very long contexts on <4 threads we still map cleanly via loop over kvh.
    const int nt = pool.num_threads();
    if (nt <= 4 || total_len <= 512) {
        pool.parallel_for([&](int tid, int n_t) {
            for (int kvh = tid; kvh < kNumKvHeads; kvh += n_t) {
                alignas(16) float out4[4][128];
                float max4[4], sum4[4];
                const float *qg = q + size_t(kvh * 4) * 128;
                run_gqa4_group_range(sess, is_sliding, type_idx, kvh, lo, hi, allow_staged,
                                     qg, scale, out4, max4, sum4);
                for (int r = 0; r < 4; ++r) {
                    const int h = kvh * 4 + r;
                    const float mult = (sum4[r] > 0.0f) ? (gsig[h] / sum4[r]) : 0.0f;
                    float *dst = attn_out + size_t(h) * 128;
                    float32x4_t vm = vdupq_n_f32(mult);
                    for (int d = 0; d < 128; d += 4) {
                        vst1q_f32(dst + d, vmulq_f32(vld1q_f32(out4[r] + d), vm));
                    }
                }
            }
        });
    } else {
        // Fallback for >4 threads on long context: split-K per KV head with deterministic merge
        struct alignas(64) Part {
            float max4[4];
            float sum4[4];
            alignas(16) float out4[4][128];
        };
        std::vector<Part> parts(static_cast<size_t>(nt));
        for (int kvh = 0; kvh < kNumKvHeads; ++kvh) {
            const float *qg = q + size_t(kvh * 4) * 128;
            pool.parallel_for([&](int tid, int n_t) {
                const int p0 = lo + total_len * tid / n_t;
                const int p1 = lo + total_len * (tid + 1) / n_t - 1;
                run_gqa4_group_range(sess, is_sliding, type_idx, kvh, p0, p1, allow_staged,
                                     qg, scale, parts[size_t(tid)].out4,
                                     parts[size_t(tid)].max4, parts[size_t(tid)].sum4);
            });
            for (int r = 0; r < 4; ++r) {
                const int h = kvh * 4 + r;
                float gmax = -std::numeric_limits<float>::infinity();
                for (int t = 0; t < nt; ++t) {
                    if (parts[size_t(t)].sum4[r] > 0.0f && parts[size_t(t)].max4[r] > gmax) {
                        gmax = parts[size_t(t)].max4[r];
                    }
                }
                float gsum = 0.0f;
                std::vector<float> a(size_t(nt), 0.0f);
                for (int t = 0; t < nt; ++t) {
                    if (parts[size_t(t)].sum4[r] > 0.0f) {
                        a[size_t(t)] = std::exp(parts[size_t(t)].max4[r] - gmax);
                        gsum += parts[size_t(t)].sum4[r] * a[size_t(t)];
                    }
                }
                float *dst = attn_out + size_t(h) * 128;
                std::memset(dst, 0, 128 * sizeof(float));
                const float inv = (gsum > 0.0f) ? (gsig[h] / gsum) : 0.0f;
                for (int t = 0; t < nt; ++t) {
                    if (a[size_t(t)] == 0.0f) continue;
                    float32x4_t vw = vdupq_n_f32(a[size_t(t)] * inv);
                    for (int d = 0; d < 128; d += 4) {
                        vst1q_f32(dst + d, vfmaq_f32(vld1q_f32(dst + d), vw, vld1q_f32(parts[size_t(t)].out4[r] + d)));
                    }
                }
            }
        }
    }
}

// P4: Dual-query Global GQA-4 sharing K/V loads & FP16/Q8 decode across (abs_pos0, abs_pos0+1).
// Preserves exact 256-token tile boundaries and identical per-head reduction order (0 logit diff!).
static void run_gqa4_group_dual_global(const Session &sess, int type_idx, int kvh, int abs_pos0,
                                       const float *qa, const float *qb, float scale,
                                       float outA[4][128], float maxA[4], float sumA[4],
                                       float outB[4][128], float maxB[4], float sumB[4]) {
    for (int h = 0; h < 4; ++h) {
        maxA[h] = -std::numeric_limits<float>::infinity();
        sumA[h] = 0.0f;
        std::memset(outA[h], 0, 128 * sizeof(float));
        maxB[h] = -std::numeric_limits<float>::infinity();
        sumB[h] = 0.0f;
        std::memset(outB[h], 0, 128 * sizeof(float));
    }
    const int hiA = abs_pos0;
    const int hiB = abs_pos0 + 1;
    constexpr int kTile = 256;
    float scA[4][kTile], scB[4][kTile];

    for (int t0 = 0; t0 <= hiB; t0 += kTile) {
        const int t1A = std::min(hiA, t0 + kTile - 1);
        const int t1B = std::min(hiB, t0 + kTile - 1);
        const int lenA = (t0 <= hiA) ? (t1A - t0 + 1) : 0;
        const int lenB = t1B - t0 + 1;
        const int pi = t0 / kKvPageSize;
        const GlobalKvPage *pg = sess.global_page(type_idx, pi);
        const PagePrec pprec = pg->prec;

        float tmaxA[4] = {-std::numeric_limits<float>::infinity(), -std::numeric_limits<float>::infinity(),
                          -std::numeric_limits<float>::infinity(), -std::numeric_limits<float>::infinity()};
        float tmaxB[4] = {-std::numeric_limits<float>::infinity(), -std::numeric_limits<float>::infinity(),
                          -std::numeric_limits<float>::infinity(), -std::numeric_limits<float>::infinity()};

        // Shared history positions [0 .. lenA-1]
        for (int i = 0; i < lenA; ++i) {
            const int po = (t0 + i) % kKvPageSize;
            const size_t base = size_t(po) * (kNumKvHeads * kHeadDim) + size_t(kvh) * kHeadDim;
            float dA[4], dB[4];
            if (pprec == PagePrec::FP16) {
                dot_fp16_8heads_128(qa, qb, pg->k16.data() + base, dA, dB);
            } else if (pprec == PagePrec::Q8_0) {
                dot_q8_8heads_128(qa, qb, pg->k8.data() + base,
                                  pg->k8_s.data() + size_t(po) * 16 + size_t(kvh) * 4, dA, dB);
            } else {
                dot_f32_8heads_128(qa, qb, pg->k32.data() + base, dA, dB);
            }
            for (int h = 0; h < 4; ++h) {
                float sA = dA[h] * scale;
                scA[h][i] = sA;
                if (sA > tmaxA[h]) tmaxA[h] = sA;
                float sB = dB[h] * scale;
                scB[h][i] = sB;
                if (sB > tmaxB[h]) tmaxB[h] = sB;
            }
        }
        // Exclusive final position for query B (when lenB > lenA)
        for (int i = lenA; i < lenB; ++i) {
            const int po = (t0 + i) % kKvPageSize;
            const size_t base = size_t(po) * (kNumKvHeads * kHeadDim) + size_t(kvh) * kHeadDim;
            float dB[4];
            if (pprec == PagePrec::FP16) {
                dot_fp16_4heads_128(qb, qb + 128, qb + 256, qb + 384, pg->k16.data() + base, dB);
            } else if (pprec == PagePrec::Q8_0) {
                dot_q8_4heads_128(qb, qb + 128, qb + 256, qb + 384, pg->k8.data() + base,
                                  pg->k8_s.data() + size_t(po) * 16 + size_t(kvh) * 4, dB);
            } else {
                dot_f32_4heads_128(qb, qb + 128, qb + 256, qb + 384, pg->k32.data() + base, dB);
            }
            for (int h = 0; h < 4; ++h) {
                float sB = dB[h] * scale;
                scB[h][i] = sB;
                if (sB > tmaxB[h]) tmaxB[h] = sB;
            }
        }

        // Rescale & vectorized exp for query A (if active in this tile)
        if (lenA > 0) {
            for (int h = 0; h < 4; ++h) {
                float nm = std::max(maxA[h], tmaxA[h]);
                if (sumA[h] > 0.0f && nm > maxA[h]) {
                    const float alpha = std::exp(maxA[h] - nm);
                    sumA[h] *= alpha;
                    scale_128(outA[h], alpha);
                }
                maxA[h] = nm;
                float32x4_t vmax = vdupq_n_f32(nm);
                float se = 0.0f;
                int i = 0;
                for (; i + 4 <= lenA; i += 4) {
                    float32x4_t e = ::quant::neon::neon_exp_f32(vsubq_f32(vld1q_f32(&scA[h][i]), vmax));
                    vst1q_f32(&scA[h][i], e);
                    se += vaddvq_f32(e);
                }
                for (; i < lenA; ++i) {
                    float e = std::exp(scA[h][i] - nm);
                    scA[h][i] = e;
                    se += e;
                }
                sumA[h] += se;
            }
        }
        // Rescale & vectorized exp for query B
        for (int h = 0; h < 4; ++h) {
            float nm = std::max(maxB[h], tmaxB[h]);
            if (sumB[h] > 0.0f && nm > maxB[h]) {
                const float alpha = std::exp(maxB[h] - nm);
                sumB[h] *= alpha;
                scale_128(outB[h], alpha);
            }
            maxB[h] = nm;
            float32x4_t vmax = vdupq_n_f32(nm);
            float se = 0.0f;
            int i = 0;
            for (; i + 4 <= lenB; i += 4) {
                float32x4_t e = ::quant::neon::neon_exp_f32(vsubq_f32(vld1q_f32(&scB[h][i]), vmax));
                vst1q_f32(&scB[h][i], e);
                se += vaddvq_f32(e);
            }
            for (; i < lenB; ++i) {
                float e = std::exp(scB[h][i] - nm);
                scB[h][i] = e;
                se += e;
            }
            sumB[h] += se;
        }

        // Shared V accumulation for [0 .. lenA-1]
        for (int i = 0; i < lenA; ++i) {
            const int po = (t0 + i) % kKvPageSize;
            const size_t base = size_t(po) * (kNumKvHeads * kHeadDim) + size_t(kvh) * kHeadDim;
            const float wA[4] = {scA[0][i], scA[1][i], scA[2][i], scA[3][i]};
            const float wB[4] = {scB[0][i], scB[1][i], scB[2][i], scB[3][i]};
            if (pprec == PagePrec::FP16) {
                accum_v_fp16_8heads_128(pg->v16.data() + base, wA, wB, outA, outB);
            } else if (pprec == PagePrec::Q8_0) {
                accum_v_q8_8heads_128(pg->v8.data() + base,
                                      pg->v8_s.data() + size_t(po) * 16 + size_t(kvh) * 4,
                                      wA, wB, outA, outB);
            } else {
                accum_v_f32_8heads_128(pg->v32.data() + base, wA, wB, outA, outB);
            }
        }
        // Exclusive V accumulation for query B
        for (int i = lenA; i < lenB; ++i) {
            const int po = (t0 + i) % kKvPageSize;
            const size_t base = size_t(po) * (kNumKvHeads * kHeadDim) + size_t(kvh) * kHeadDim;
            const float wB[4] = {scB[0][i], scB[1][i], scB[2][i], scB[3][i]};
            if (pprec == PagePrec::FP16) {
                accum_v_fp16_4heads_128(pg->v16.data() + base, wB, outB[0], outB[1], outB[2], outB[3]);
            } else if (pprec == PagePrec::Q8_0) {
                accum_v_q8_4heads_128(pg->v8.data() + base,
                                      pg->v8_s.data() + size_t(po) * 16 + size_t(kvh) * 4,
                                      wB, outB[0], outB[1], outB[2], outB[3]);
            } else {
                accum_v_f32_4heads_128(pg->v32.data() + base, wB, outB[0], outB[1], outB[2], outB[3]);
            }
        }
    }
}

void gqa4_attention_batch(const Session &sess, bool is_sliding, int type_idx, int abs_pos0, int M,
                          bool allow_staged, const float *const *qs, const float *const *gates16,
                          float *const *outs, ThreadPool &pool, bool dual_query_global) {
    if (M == 1) {
        gqa4_attention_single(sess, is_sliding, type_idx, abs_pos0, allow_staged, qs[0], gates16[0], outs[0], pool);
        return;
    }
    const float scale = 1.0f / std::sqrt(float(kHeadDim));
    if (dual_query_global && !is_sliding && !allow_staged && M >= 2) {
        const int n_pairs = M / 2;
        const int has_odd = M & 1;
        const int total_tasks = (n_pairs + has_odd) * kNumKvHeads;
        pool.parallel_for([&](int tid, int nt) {
            for (int task = tid; task < total_tasks; task += nt) {
                const int unit = task / kNumKvHeads;
                const int kvh = task % kNumKvHeads;
                if (unit < n_pairs) {
                    const int ma = unit * 2;
                    const int mb = ma + 1;
                    alignas(16) float outA[4][128], outB[4][128];
                    float maxA[4], sumA[4], maxB[4], sumB[4];
                    run_gqa4_group_dual_global(sess, type_idx, kvh, abs_pos0 + ma,
                                               qs[ma] + size_t(kvh * 4) * 128,
                                               qs[mb] + size_t(kvh * 4) * 128,
                                               scale, outA, maxA, sumA, outB, maxB, sumB);
                    for (int r = 0; r < 4; ++r) {
                        const int h = kvh * 4 + r;
                        const float multA = (sumA[r] > 0.0f) ? ((1.0f / (1.0f + std::exp(-gates16[ma][h]))) / sumA[r]) : 0.0f;
                        const float multB = (sumB[r] > 0.0f) ? ((1.0f / (1.0f + std::exp(-gates16[mb][h]))) / sumB[r]) : 0.0f;
                        float *dstA = outs[ma] + size_t(h) * 128;
                        float *dstB = outs[mb] + size_t(h) * 128;
                        float32x4_t vmA = vdupq_n_f32(multA), vmB = vdupq_n_f32(multB);
                        for (int d = 0; d < 128; d += 4) {
                            vst1q_f32(dstA + d, vmulq_f32(vld1q_f32(outA[r] + d), vmA));
                            vst1q_f32(dstB + d, vmulq_f32(vld1q_f32(outB[r] + d), vmB));
                        }
                    }
                } else {
                    const int m = M - 1;
                    alignas(16) float out4[4][128];
                    float max4[4], sum4[4];
                    run_gqa4_group_range(sess, false, type_idx, kvh, 0, abs_pos0 + m, false,
                                         qs[m] + size_t(kvh * 4) * 128, scale, out4, max4, sum4);
                    for (int r = 0; r < 4; ++r) {
                        const int h = kvh * 4 + r;
                        const float gsig = 1.0f / (1.0f + std::exp(-gates16[m][h]));
                        const float mult = (sum4[r] > 0.0f) ? (gsig / sum4[r]) : 0.0f;
                        float *dst = outs[m] + size_t(h) * 128;
                        float32x4_t vm = vdupq_n_f32(mult);
                        for (int d = 0; d < 128; d += 4) {
                            vst1q_f32(dst + d, vmulq_f32(vld1q_f32(out4[r] + d), vm));
                        }
                    }
                }
            }
        });
        return;
    }
    const int total_tasks = M * kNumKvHeads;
    pool.parallel_for([&](int tid, int nt) {
        for (int task = tid; task < total_tasks; task += nt) {
            const int m = task / kNumKvHeads;
            const int kvh = task % kNumKvHeads;
            const int abs_pos = abs_pos0 + m;
            const int lo = is_sliding ? std::max(0, abs_pos - (kSlidingWindow - 1)) : 0;
            alignas(16) float out4[4][128];
            float max4[4], sum4[4];
            run_gqa4_group_range(sess, is_sliding, type_idx, kvh, lo, abs_pos, allow_staged,
                                 qs[m] + size_t(kvh * 4) * 128, scale, out4, max4, sum4);
            for (int r = 0; r < 4; ++r) {
                const int h = kvh * 4 + r;
                const float gsig = 1.0f / (1.0f + std::exp(-gates16[m][h]));
                const float mult = (sum4[r] > 0.0f) ? (gsig / sum4[r]) : 0.0f;
                float *dst = outs[m] + size_t(h) * 128;
                float32x4_t vm = vdupq_n_f32(mult);
                for (int d = 0; d < 128; d += 4) {
                    vst1q_f32(dst + d, vmulq_f32(vld1q_f32(out4[r] + d), vm));
                }
            }
        }
    });
}

}  // namespace lfm3::neon
