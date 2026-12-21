#include "kernels/neon/neon_kernels.hpp"

#include <algorithm>
#include <array>
#include <cmath>
#include <cstring>
#include <limits>

#include "kernels/scalar/dequant.hpp"

namespace e2b::neon {

namespace {

struct I8Pair {
    int8x16_t lo;
    int8x16_t hi;
};

static inline I8Pair load_i8_pair(const int8_t *p) {
    return {vld1q_s8(p), vld1q_s8(p + 16)};
}

// Load 16 bytes of raw unsigned Q4 nibbles -> signed int8 in [0, 15] (2 NEON insns instead of 3!).
static inline I8Pair load_q4_u(const uint8_t *w) {
    uint8x16_t u = vld1q_u8(w);
    return {
        vreinterpretq_s8_u8(vandq_u8(u, vdupq_n_u8(0x0Fu))),
        vreinterpretq_s8_u8(vshrq_n_u8(u, 4)),
    };
}

// Load 16 bytes of raw GGUF Q4_0 nibbles -> signed int8 [-8, 7].
static inline I8Pair load_q4_raw(const uint8_t *qs) {
    uint8x16_t u = vld1q_u8(qs);
    uint8x16_t mask = vdupq_n_u8(0x0Fu);
    int8x16_t bias = vdupq_n_s8(8);
    int8x16_t lo = vsubq_s8(vreinterpretq_s8_u8(vandq_u8(u, mask)), bias);
    int8x16_t hi = vsubq_s8(vreinterpretq_s8_u8(vshrq_n_u8(u, 4)), bias);
    return {lo, hi};
}

static inline int16x8_t dot16(int8x16_t a, int8x16_t b) {
    return vmlal_high_s8(vmull_s8(vget_low_s8(a), vget_low_s8(b)), a, b);
}

static inline int32x4_t dot32_q4(I8Pair w, I8Pair x) {
    // Accumulate all 32 products directly into int16x8_t: max |lane| = 4 * 8 * 127 = 4064 << 32767.
    int16x8_t acc = vmull_s8(vget_low_s8(w.lo), vget_low_s8(x.lo));
    acc = vmlal_high_s8(acc, w.lo, x.lo);
    acc = vmlal_s8(acc, vget_low_s8(w.hi), vget_low_s8(x.hi));
    acc = vmlal_high_s8(acc, w.hi, x.hi);
    return vpaddlq_s16(acc);
}

static inline int32x4_t dot32_q6(I8Pair w, I8Pair x, const int8_t *s) {
    int16x8_t p = vpaddq_s16(dot16(w.lo, x.lo), dot16(w.hi, x.hi));
    return vmlal_high_n_s16(vmull_n_s16(vget_low_s16(p), s[0]), p, s[1]);
}

static inline float32x4_t load_fp16x4(const uint16_t *p) {
    return vcvt_f32_f16(vreinterpret_f16_u16(vld1_u16(p)));
}

// Fast accurate NEON expf(x) for x in [-80, 80] (< 2e-7 relative error)
static inline float32x4_t neon_exp_f32(float32x4_t x) {
    const float32x4_t lo = vdupq_n_f32(-87.33654475f);
    const float32x4_t hi = vdupq_n_f32(88.72283905f);
    x = vmaxq_f32(vminq_f32(x, hi), lo);
    const float32x4_t log2e = vdupq_n_f32(1.4426950408889634f);
    const float32x4_t ln2_hi = vdupq_n_f32(0.693359375f);
    const float32x4_t ln2_lo = vdupq_n_f32(-2.12194440e-4f);
    float32x4_t fx = vrndnq_f32(vmulq_f32(x, log2e));
    float32x4_t r = vfmsq_f32(vfmsq_f32(x, fx, ln2_hi), fx, ln2_lo);
    // Degree-5 minimax polynomial for exp(r) on [-ln2/2, ln2/2]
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

// Vectorized GELU_tanh(g) * u on 4 floats using tanh(z) = 1 - 2 / (exp(2z) + 1) for z >= 0
// and symmetric formula for z < 0 via exp(-2|z|) to prevent overflow!
static inline float32x4_t neon_gelu_mul_f32(float32x4_t g, float32x4_t u) {
    const float32x4_t c0 = vdupq_n_f32(0.7978845608028654f);
    const float32x4_t c1 = vdupq_n_f32(0.044715f);
    float32x4_t g2 = vmulq_f32(g, g);
    float32x4_t z = vmulq_f32(c0, vfmaq_f32(g, vmulq_f32(c1, g2), g));
    // Compute 0.5 * (1 + tanh(z)) = sigmoid(2z) = 1 / (1 + exp(-2z))!
    // WAIT: 0.5 * (1 + tanh(z)) == 1 / (1 + exp(-2z)) IDENTICALLY!!
    // Clamp -2z to [-40, 40] so exp(-2z) never overflows or produces NaN!
    float32x4_t neg2z = vmulq_n_f32(z, -2.0f);
    neg2z = vmaxq_f32(vminq_f32(neg2z, vdupq_n_f32(40.0f)), vdupq_n_f32(-40.0f));
    float32x4_t e = neon_exp_f32(neg2z);
    float32x4_t denom = vaddq_f32(vdupq_n_f32(1.0f), e);
    float32x4_t sig = vdivq_f32(vdupq_n_f32(1.0f), denom);
    return vmulq_f32(vmulq_f32(g, sig), u);
}

static inline float gelu_tanh_f(float x) {
    constexpr float kSqrt2OverPi = 0.7978845608028654f;
    return 0.5f * x * (1.0f + std::tanh(kSqrt2OverPi * (x + 0.044715f * x * x * x)));
}

static inline int q6_code(const uint8_t *p, int j) {
    int h = j >> 7;
    int c = (j >> 5) & 3;
    int l = j & 31;
    int lo = (p[h * 64 + (c & 1) * 32 + l] >> (4 * (c >> 1))) & 15;
    int hi = (p[128 + h * 32 + l] >> (2 * c)) & 3;
    return lo + 16 * hi - 32;
}

static inline void insert_topk(std::vector<TopCandidate> &top, float v, int32_t id, size_t k) {
    if (top.size() < k) {
        top.push_back({v, id});
        if (top.size() == k) {
            std::sort(top.begin(), top.end(), [](const TopCandidate &a, const TopCandidate &b) {
                return a.val != b.val ? a.val > b.val : a.id < b.id;
            });
        }
    } else if (v > top.back().val || (v == top.back().val && id < top.back().id)) {
        top.back() = {v, id};
        size_t j = k - 1;
        while (j > 0 && (top[j].val > top[j - 1].val ||
                         (top[j].val == top[j - 1].val && top[j].id < top[j - 1].id))) {
            std::swap(top[j], top[j - 1]);
            --j;
        }
    }
}

// Compute 4 output rows for a raw GGUF Q4_0 matrix against M={1,2,3} BlockA8 inputs.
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
        uint16_t d4[4];
        d4[0] = scalar::read_u16_le(r0 + boff);
        d4[1] = scalar::read_u16_le(r1 + boff);
        d4[2] = scalar::read_u16_le(r2 + boff);
        d4[3] = scalar::read_u16_le(r3 + boff);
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

// ============================================================================
// v3 Cortex-A53 Hand-Scheduled 64B-Aligned Q4Super8 Micro-Kernels (M=1, 2, 3)
// Accumulates `n_sp` super-panels (each = 4 rows x 256 inputs = 8 blocks of 32)
// into existing FP32 accumulators `acc[0..M-1]` so both standard and K-tiled
// down projection share the exact same bit-exact accumulation order.
// ============================================================================
template <int M>
static inline void kernel_q4_super8_accum(const PackedQ4Super8 *__restrict__ sp, int n_sp,
                                          const BlockA8 *const x[M],
                                          float32x4_t acc[M]) {
    const uint8x16_t mask0f = vdupq_n_u8(0x0Fu);

    if constexpr (M == 1) {
        const BlockA8 *__restrict__ x0 = x[0];
        float32x4_t a0 = acc[0];
        const PackedQ4Super8 *__restrict__ end = sp + n_sp;
        for (const PackedQ4Super8 *__restrict__ cur = sp; cur < end; ++cur, x0 += 8) {
            // M=1 consumes 64B in ~22ns, so prefetch 1 full super-panel (+576..1024B) ahead
            // to cover 4-core LPDDR4X latency (~160ns).
            const char *pf = reinterpret_cast<const char *>(cur + 1);
            __builtin_prefetch(pf + 0, 0, 0);
            __builtin_prefetch(pf + 64, 0, 0);
            __builtin_prefetch(pf + 192, 0, 0);
            __builtin_prefetch(pf + 320, 0, 0);
            __builtin_prefetch(pf + 448, 0, 0);

            for (int b = 0; b < 8; ++b) {
                const BlockA8 &xb = x0[b];
                // Aligned 64B cache line load (2 x LDP Q on AArch64)
                const uint8_t *__restrict__ wb = cur->w[b][0];
                uint8x16_t u0 = vld1q_u8(wb + 0);
                uint8x16_t u1 = vld1q_u8(wb + 16);
                uint8x16_t u2 = vld1q_u8(wb + 32);
                uint8x16_t u3 = vld1q_u8(wb + 48);

                // Early scale conversion hides FCVTL + FMUL latency behind integer MACs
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
            __builtin_prefetch(cur + 1, 0, 0);

            for (int b = 0; b < 8; ++b) {
                const BlockA8 &xb0 = x0[b];
                const BlockA8 &xb1 = x1[b];

                // Aligned 64B weight load (2 x LDP Q) + smooth 1-line/block prefetch (no A53 LFB overflow)
                const uint8_t *__restrict__ wb = cur->w[b][0];
                __builtin_prefetch(wb + 320, 0, 0);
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

                // Interleave ALL 8 independent int16x8 accumulators (4 rows x 2 positions)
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

                // Unpack high nibbles & load high activations while low MACs drain
                int8x16_t h0 = vreinterpretq_s8_u8(vshrq_n_u8(u0, 4));
                int8x16_t h1 = vreinterpretq_s8_u8(vshrq_n_u8(u1, 4));
                int8x16_t h2 = vreinterpretq_s8_u8(vshrq_n_u8(u2, 4));
                int8x16_t h3 = vreinterpretq_s8_u8(vshrq_n_u8(u3, 4));
                int8x16_t x0hi = vld1q_s8(xb0.q + 16);
                int8x16_t x1hi = vld1q_s8(xb1.q + 16);
                int8x8_t x0hi_l = vget_low_s8(x0hi);
                int8x8_t x1hi_l = vget_low_s8(x1hi);

                // Early FP16 scale conversion + multiply (zero dep on integer MACs)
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

                // Interleaved dual-position reduction (hides addp/saddlp/sub/scvtf latency)
                int16x8_t r0a = vpaddq_s16(p0, p1);
                int16x8_t r1a = vpaddq_s16(q0, q1);
                int16x8_t r0b = vpaddq_s16(p2, p3);
                int16x8_t r1b = vpaddq_s16(q2, q3);

                float32x4_t sc0 = vmulq_n_f32(d, xb0.scale);
                float32x4_t sc1 = vmulq_n_f32(d, xb1.scale);

                int16x8_t r0 = vpaddq_s16(r0a, r0b);
                int16x8_t r1 = vpaddq_s16(r1a, r1b);

                int32x4_t s0 = vpaddlq_s16(r0);
                int32x4_t s1 = vpaddlq_s16(r1);

                s0 = vsubq_s32(s0, vdupq_n_s32(xb0.sum8));
                s1 = vsubq_s32(s1, vdupq_n_s32(xb1.sum8));

                float32x4_t f0 = vcvtq_f32_s32(s0);
                float32x4_t f1 = vcvtq_f32_s32(s1);

                a0 = vfmaq_f32(a0, f0, sc0);
                a1 = vfmaq_f32(a1, f1, sc1);
            }
        }
        acc[0] = a0;
        acc[1] = a1;
        return;
    }

    // M == 3
    const BlockA8 *__restrict__ x0 = x[0];
    const BlockA8 *__restrict__ x1 = x[1];
    const BlockA8 *__restrict__ x2 = x[2];
    const PackedQ4Super8 *__restrict__ end = sp + n_sp;
    for (const PackedQ4Super8 *__restrict__ cur = sp; cur < end; ++cur, x0 += 8, x1 += 8, x2 += 8) {
        __builtin_prefetch(cur + 1, 0, 0);

        for (int b = 0; b < 8; ++b) {
            const uint8_t *__restrict__ wb = cur->w[b][0];
            __builtin_prefetch(wb + 320, 0, 0);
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
            run_pos(x0[b], acc[0]);
            run_pos(x1[b], acc[1]);
            run_pos(x2[b], acc[2]);
        }
    }
}

// Compute 4 output rows for packed Q4_4 panels against M={1,2,3} BlockA8 inputs.
// Uses unsigned-nibble unpack (2 insns/row) + precomputed sum8 bias correction
// AND full 4-row interleaving for M=1 and M=2 to hide Cortex-A53 in-order latencies.
template <int M>
static inline void kernel_q4_packed_4rows(const PackedQ4_4 *__restrict__ t, int nb,
                                          const BlockA8 *const x[M],
                                          float32x4_t out[M]) {
    float32x4_t acc[M];
    for (int m = 0; m < M; ++m) acc[m] = vdupq_n_f32(0.0f);
    const uint8x16_t mask0f = vdupq_n_u8(0x0Fu);

    if constexpr (M == 1) {
        const BlockA8 *__restrict__ x0 = x[0];
        for (int b = 0; b < nb; ++b) {
            if (b + 4 < nb) {
                __builtin_prefetch(&t[b + 4], 0, 0);
                __builtin_prefetch(reinterpret_cast<const char *>(&t[b + 4]) + 64, 0, 0);
            }
            uint8x16_t u0 = vld1q_u8(t[b].w[0]);
            uint8x16_t u1 = vld1q_u8(t[b].w[1]);
            uint8x16_t u2 = vld1q_u8(t[b].w[2]);
            uint8x16_t u3 = vld1q_u8(t[b].w[3]);
            int8x16_t xlo = vld1q_s8(x0[b].q);
            int8x16_t xhi = vld1q_s8(x0[b].q + 16);
            float32x4_t d = load_fp16x4(t[b].d);
            int8x8_t xlo_l = vget_low_s8(xlo);
            int8x8_t xhi_l = vget_low_s8(xhi);

            int8x16_t l0 = vreinterpretq_s8_u8(vandq_u8(u0, mask0f));
            int8x16_t l1 = vreinterpretq_s8_u8(vandq_u8(u1, mask0f));
            int8x16_t l2 = vreinterpretq_s8_u8(vandq_u8(u2, mask0f));
            int8x16_t l3 = vreinterpretq_s8_u8(vandq_u8(u3, mask0f));

            int8x16_t h0 = vreinterpretq_s8_u8(vshrq_n_u8(u0, 4));
            int8x16_t h1 = vreinterpretq_s8_u8(vshrq_n_u8(u1, 4));
            int8x16_t h2 = vreinterpretq_s8_u8(vshrq_n_u8(u2, 4));
            int8x16_t h3 = vreinterpretq_s8_u8(vshrq_n_u8(u3, 4));

            // Max |lane| = 4 * 15 * 127 = 7620 << 32767 (zero int16 overflow!)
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

            // Bound before widening: 4 lanes x 4 products x 15 x 128 = 30720.
            int32x4_t sum = vpaddlq_s16(vpaddq_s16(vpaddq_s16(p0, p1), vpaddq_s16(p2, p3)));
            sum = vsubq_s32(sum, vdupq_n_s32(x0[b].sum8));
            float32x4_t sc = vmulq_n_f32(d, x0[b].scale);
            acc[0] = vfmaq_f32(acc[0], vcvtq_f32_s32(sum), sc);
        }
        out[0] = acc[0];
        return;
    }

    if constexpr (M == 2 || M == 3) {
        const BlockA8 *__restrict__ x0 = x[0];
        const BlockA8 *__restrict__ x1 = x[1];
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
            run_pos(x0[b], acc[0]);
            run_pos(x1[b], acc[1]);
            if constexpr (M == 3) run_pos(x[2][b], acc[2]);
        }
        out[0] = acc[0];
        out[1] = acc[1];
        if constexpr (M == 3) out[2] = acc[2];
        return;
    }

    for (int b = 0; b < nb; ++b) {
        if (b + 3 < nb) {
            __builtin_prefetch(&t[b + 3], 0, 0);
            __builtin_prefetch(reinterpret_cast<const char *>(&t[b + 3]) + 64, 0, 0);
        }
        float32x4_t d = load_fp16x4(t[b].d);
        I8Pair vx[M];
        for (int m = 0; m < M; ++m) vx[m] = load_i8_pair(x[m][b].q);

        int32x4_t partial[M][4];
        for (int r = 0; r < 4; ++r) {
            I8Pair w = load_q4_u(t[b].w[r]);
            for (int m = 0; m < M; ++m) {
                partial[m][r] = dot32_q4(w, vx[m]);
            }
        }
        for (int m = 0; m < M; ++m) {
            auto p = partial[m];
            int32x4_t sum = vpaddq_s32(vpaddq_s32(p[0], p[1]), vpaddq_s32(p[2], p[3]));
            sum = vsubq_s32(sum, vdupq_n_s32(x[m][b].sum8));
            float32x4_t sc = vmulq_n_f32(d, x[m][b].scale);
            acc[m] = vfmaq_f32(acc[m], vcvtq_f32_s32(sum), sc);
        }
    }
    for (int m = 0; m < M; ++m) out[m] = acc[m];
}

// Compute 4 output rows for packed Q6<8> panels (K=1536 -> 6 blocks of 256) against M={1,2,3} inputs.
template <int M>
static inline void kernel_q6_8_4rows(const PackedQ6_8 *__restrict__ t, int count,
                                     const BlockA8 *const x[M],
                                     float32x4_t out[M]) {
    float32x4_t acc[M];
    for (int m = 0; m < M; ++m) acc[m] = vdupq_n_f32(0.0f);

    if constexpr (M == 1) {
        const BlockA8 *__restrict__ x0 = x[0];
        for (int i = 0; i < count; ++i) {
            if (i + 1 < count) {
                __builtin_prefetch(&t[i + 1], 0, 0);
                __builtin_prefetch(reinterpret_cast<const char *>(&t[i + 1]) + 256, 0, 0);
            }
            float32x4_t d = load_fp16x4(t[i].d);
            for (int g = 0; g < 8; ++g) {
                const int blk = i * 8 + g;
                int8x16_t xlo = vld1q_s8(x0[blk].q);
                int8x16_t xhi = vld1q_s8(x0[blk].q + 16);
                int8x8_t xlo_l = vget_low_s8(xlo);
                int8x8_t xhi_l = vget_low_s8(xhi);

                int8x16_t w0l = vld1q_s8(t[i].w[g][0]);
                int8x16_t w1l = vld1q_s8(t[i].w[g][1]);
                int8x16_t w2l = vld1q_s8(t[i].w[g][2]);
                int8x16_t w3l = vld1q_s8(t[i].w[g][3]);

                int16x8_t a0l = vmull_s8(vget_low_s8(w0l), xlo_l);
                int16x8_t a1l = vmull_s8(vget_low_s8(w1l), xlo_l);
                int16x8_t a2l = vmull_s8(vget_low_s8(w2l), xlo_l);
                int16x8_t a3l = vmull_s8(vget_low_s8(w3l), xlo_l);

                int8x16_t w0h = vld1q_s8(t[i].w[g][0] + 16);
                int8x16_t w1h = vld1q_s8(t[i].w[g][1] + 16);
                int8x16_t w2h = vld1q_s8(t[i].w[g][2] + 16);
                int8x16_t w3h = vld1q_s8(t[i].w[g][3] + 16);

                a0l = vmlal_high_s8(a0l, w0l, xlo);
                a1l = vmlal_high_s8(a1l, w1l, xlo);
                a2l = vmlal_high_s8(a2l, w2l, xlo);
                a3l = vmlal_high_s8(a3l, w3l, xlo);

                int16x8_t a0h = vmull_s8(vget_low_s8(w0h), xhi_l);
                int16x8_t a1h = vmull_s8(vget_low_s8(w1h), xhi_l);
                int16x8_t a2h = vmull_s8(vget_low_s8(w2h), xhi_l);
                int16x8_t a3h = vmull_s8(vget_low_s8(w3h), xhi_l);

                a0h = vmlal_high_s8(a0h, w0h, xhi);
                a1h = vmlal_high_s8(a1h, w1h, xhi);
                a2h = vmlal_high_s8(a2h, w2h, xhi);
                a3h = vmlal_high_s8(a3h, w3h, xhi);

                int16x8_t p0 = vpaddq_s16(a0l, a0h);
                int16x8_t p1 = vpaddq_s16(a1l, a1h);
                int16x8_t p2 = vpaddq_s16(a2l, a2h);
                int16x8_t p3 = vpaddq_s16(a3l, a3h);

                int32x4_t q0 = vmlal_high_n_s16(vmull_n_s16(vget_low_s16(p0), t[i].scales[g][0][0]), p0, t[i].scales[g][0][1]);
                int32x4_t q1 = vmlal_high_n_s16(vmull_n_s16(vget_low_s16(p1), t[i].scales[g][1][0]), p1, t[i].scales[g][1][1]);
                int32x4_t q2 = vmlal_high_n_s16(vmull_n_s16(vget_low_s16(p2), t[i].scales[g][2][0]), p2, t[i].scales[g][2][1]);
                int32x4_t q3 = vmlal_high_n_s16(vmull_n_s16(vget_low_s16(p3), t[i].scales[g][3][0]), p3, t[i].scales[g][3][1]);

                int32x4_t sum = vpaddq_s32(vpaddq_s32(q0, q1), vpaddq_s32(q2, q3));
                float32x4_t sc = vmulq_n_f32(d, x0[blk].scale);
                acc[0] = vfmaq_f32(acc[0], vcvtq_f32_s32(sum), sc);
            }
        }
        out[0] = acc[0];
        return;
    }

    if constexpr (M == 2 || M == 3) {
        const BlockA8 *__restrict__ x0 = x[0];
        const BlockA8 *__restrict__ x1 = x[1];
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

                auto run_pos = [&](const BlockA8 &xb, float32x4_t &a) {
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
                    a = vfmaq_f32(a, vcvtq_f32_s32(sum), vmulq_n_f32(d, xb.scale));
                };
                run_pos(x0[blk], acc[0]);
                run_pos(x1[blk], acc[1]);
                if constexpr (M == 3) run_pos(x[2][blk], acc[2]);
            }
        }
        out[0] = acc[0];
        out[1] = acc[1];
        if constexpr (M == 3) out[2] = acc[2];
        return;
    }

    for (int i = 0; i < count; ++i) {
        if (i + 1 < count) __builtin_prefetch(&t[i + 1], 0, 0);
        float32x4_t d = load_fp16x4(t[i].d);
        for (int g = 0; g < 8; ++g) {
            const int blk = i * 8 + g;
            I8Pair vx[M];
            for (int m = 0; m < M; ++m) vx[m] = load_i8_pair(x[m][blk].q);

            int32x4_t partial[M][4];
            for (int r = 0; r < 4; ++r) {
                I8Pair w = load_i8_pair(t[i].w[g][r]);
                for (int m = 0; m < M; ++m) {
                    partial[m][r] = dot32_q6(w, vx[m], t[i].scales[g][r]);
                }
            }
            for (int m = 0; m < M; ++m) {
                auto p = partial[m];
                int32x4_t sum = vpaddq_s32(vpaddq_s32(p[0], p[1]), vpaddq_s32(p[2], p[3]));
                float32x4_t sc = vmulq_n_f32(d, x[m][blk].scale);
                acc[m] = vfmaq_f32(acc[m], vcvtq_f32_s32(sum), sc);
            }
        }
    }
    for (int m = 0; m < M; ++m) out[m] = acc[m];
}

// Compute 4 output rows for raw GGUF Q6_K against 1 BlockA8 input (0 extra RAM).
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
            scalar::read_u16_le(r0 + boff + 208),
            scalar::read_u16_le(r1 + boff + 208),
            scalar::read_u16_le(r2 + boff + 208),
            scalar::read_u16_le(r3 + boff + 208),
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

}  // namespace

void quantize_a8(const float *x, BlockA8 *out, size_t k) {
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

void rms_norm_f32(const float *x, const float *w, float *y, int n, float eps) {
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

void apply_rope_head(float *vec, int head_dim, int rot_pairs,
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

void residual_add_f32(float *x, const float *r, int n) {
    int i = 0;
    for (; i + 8 <= n; i += 8) {
        vst1q_f32(x + i, vaddq_f32(vld1q_f32(x + i), vld1q_f32(r + i)));
        vst1q_f32(x + i + 4, vaddq_f32(vld1q_f32(x + i + 4), vld1q_f32(r + i + 4)));
    }
    for (; i < n; ++i) x[i] += r[i];
}

void residual_add_scale_f32(float *x, const float *r, float scale, int n) {
    float32x4_t vs = vdupq_n_f32(scale);
    int i = 0;
    for (; i + 8 <= n; i += 8) {
        vst1q_f32(x + i, vmulq_f32(vaddq_f32(vld1q_f32(x + i), vld1q_f32(r + i)), vs));
        vst1q_f32(x + i + 4, vmulq_f32(vaddq_f32(vld1q_f32(x + i + 4), vld1q_f32(r + i + 4)), vs));
    }
    for (; i < n; ++i) x[i] = (x[i] + r[i]) * scale;
}

void matvec_f16_rows(const TensorView &W, int row_begin, int row_end,
                     const float *x, float *y, ThreadPool &pool) {
    const int n_rows = row_end - row_begin;
    const int k = int(W.ne[0]);
    const size_t rb = size_t(W.row_bytes);
    const uint8_t *base = W.data;

    pool.parallel_for([&](int tid, int nt) {
        const int g_total = n_rows / 4;
        const int g0 = g_total * tid / nt;
        const int g1 = g_total * (tid + 1) / nt;
        for (int g = g0; g < g1; ++g) {
            const int r = row_begin + g * 4;
            const uint16_t *p0 = reinterpret_cast<const uint16_t *>(base + size_t(r + 0) * rb);
            const uint16_t *p1 = reinterpret_cast<const uint16_t *>(base + size_t(r + 1) * rb);
            const uint16_t *p2 = reinterpret_cast<const uint16_t *>(base + size_t(r + 2) * rb);
            const uint16_t *p3 = reinterpret_cast<const uint16_t *>(base + size_t(r + 3) * rb);
            float32x4_t a0 = vdupq_n_f32(0.0f);
            float32x4_t a1 = vdupq_n_f32(0.0f);
            float32x4_t a2 = vdupq_n_f32(0.0f);
            float32x4_t a3 = vdupq_n_f32(0.0f);
            for (int j = 0; j < k; j += 8) {
                float32x4_t xl = vld1q_f32(x + j);
                float32x4_t xh = vld1q_f32(x + j + 4);
                auto acc8 = [&](float32x4_t &a, const uint16_t *p) {
                    float16x8_t h = vreinterpretq_f16_u16(vld1q_u16(p + j));
                    a = vfmaq_f32(a, vcvt_f32_f16(vget_low_f16(h)), xl);
                    a = vfmaq_f32(a, vcvt_f32_f16(vget_high_f16(h)), xh);
                };
                acc8(a0, p0);
                acc8(a1, p1);
                acc8(a2, p2);
                acc8(a3, p3);
            }
            y[r + 0] = vaddvq_f32(a0);
            y[r + 1] = vaddvq_f32(a1);
            y[r + 2] = vaddvq_f32(a2);
            y[r + 3] = vaddvq_f32(a3);
        }
    });
}

void matvec_f16_rows_m2(const TensorView &W, int row_begin, int row_end,
                        const float *x0, const float *x1,
                        float *y0, float *y1, ThreadPool &pool) {
    const int n_rows = row_end - row_begin;
    const int k = int(W.ne[0]);
    const size_t rb = size_t(W.row_bytes);
    const uint8_t *base = W.data;

    pool.parallel_for([&](int tid, int nt) {
        const int g_total = n_rows / 4;
        const int g0 = g_total * tid / nt;
        const int g1 = g_total * (tid + 1) / nt;
        for (int g = g0; g < g1; ++g) {
            const int r = row_begin + g * 4;
            const uint16_t *p0 = reinterpret_cast<const uint16_t *>(base + size_t(r + 0) * rb);
            const uint16_t *p1 = reinterpret_cast<const uint16_t *>(base + size_t(r + 1) * rb);
            const uint16_t *p2 = reinterpret_cast<const uint16_t *>(base + size_t(r + 2) * rb);
            const uint16_t *p3 = reinterpret_cast<const uint16_t *>(base + size_t(r + 3) * rb);
            float32x4_t a0 = vdupq_n_f32(0.0f), a1 = vdupq_n_f32(0.0f);
            float32x4_t a2 = vdupq_n_f32(0.0f), a3 = vdupq_n_f32(0.0f);
            float32x4_t b0 = vdupq_n_f32(0.0f), b1 = vdupq_n_f32(0.0f);
            float32x4_t b2 = vdupq_n_f32(0.0f), b3 = vdupq_n_f32(0.0f);
            for (int j = 0; j < k; j += 8) {
                float32x4_t x0l = vld1q_f32(x0 + j), x0h = vld1q_f32(x0 + j + 4);
                float32x4_t x1l = vld1q_f32(x1 + j), x1h = vld1q_f32(x1 + j + 4);
                auto acc8 = [&](float32x4_t &aa, float32x4_t &bb, const uint16_t *p) {
                    __builtin_prefetch(p + j + 64, 0, 0);
                    float16x8_t h = vreinterpretq_f16_u16(vld1q_u16(p + j));
                    float32x4_t wl = vcvt_f32_f16(vget_low_f16(h));
                    float32x4_t wh = vcvt_f32_f16(vget_high_f16(h));
                    aa = vfmaq_f32(aa, wl, x0l);
                    bb = vfmaq_f32(bb, wl, x1l);
                    aa = vfmaq_f32(aa, wh, x0h);
                    bb = vfmaq_f32(bb, wh, x1h);
                };
                acc8(a0, b0, p0);
                acc8(a1, b1, p1);
                acc8(a2, b2, p2);
                acc8(a3, b3, p3);
            }
            y0[r + 0] = vaddvq_f32(a0); y0[r + 1] = vaddvq_f32(a1);
            y0[r + 2] = vaddvq_f32(a2); y0[r + 3] = vaddvq_f32(a3);
            y1[r + 0] = vaddvq_f32(b0); y1[r + 1] = vaddvq_f32(b1);
            y1[r + 2] = vaddvq_f32(b2); y1[r + 3] = vaddvq_f32(b3);
        }
    });
}

void matvec_f16_rows_m3(const TensorView &W, int row_begin, int row_end,
                        const float *x0, const float *x1, const float *x2,
                        float *y0, float *y1, float *y2, ThreadPool &pool) {
    const int n_rows = row_end - row_begin;
    const int k = int(W.ne[0]);
    const size_t rb = size_t(W.row_bytes);
    const uint8_t *base = W.data;

    pool.parallel_for([&](int tid, int nt) {
        const int g_total = n_rows / 4;
        const int g0 = g_total * tid / nt;
        const int g1 = g_total * (tid + 1) / nt;
        for (int g = g0; g < g1; ++g) {
            const int r = row_begin + g * 4;
            const uint16_t *p0 = reinterpret_cast<const uint16_t *>(base + size_t(r + 0) * rb);
            const uint16_t *p1 = reinterpret_cast<const uint16_t *>(base + size_t(r + 1) * rb);
            const uint16_t *p2 = reinterpret_cast<const uint16_t *>(base + size_t(r + 2) * rb);
            const uint16_t *p3 = reinterpret_cast<const uint16_t *>(base + size_t(r + 3) * rb);
            float32x4_t a0 = vdupq_n_f32(0.0f), a1 = vdupq_n_f32(0.0f), a2 = vdupq_n_f32(0.0f), a3 = vdupq_n_f32(0.0f);
            float32x4_t b0 = vdupq_n_f32(0.0f), b1 = vdupq_n_f32(0.0f), b2 = vdupq_n_f32(0.0f), b3 = vdupq_n_f32(0.0f);
            float32x4_t c0 = vdupq_n_f32(0.0f), c1 = vdupq_n_f32(0.0f), c2 = vdupq_n_f32(0.0f), c3 = vdupq_n_f32(0.0f);
            for (int j = 0; j < k; j += 8) {
                float32x4_t x0l = vld1q_f32(x0 + j), x0h = vld1q_f32(x0 + j + 4);
                float32x4_t x1l = vld1q_f32(x1 + j), x1h = vld1q_f32(x1 + j + 4);
                float32x4_t x2l = vld1q_f32(x2 + j), x2h = vld1q_f32(x2 + j + 4);
                auto acc8 = [&](float32x4_t &aa, float32x4_t &bb, float32x4_t &cc, const uint16_t *p) {
                    __builtin_prefetch(p + j + 64, 0, 0);
                    float16x8_t h = vreinterpretq_f16_u16(vld1q_u16(p + j));
                    float32x4_t wl = vcvt_f32_f16(vget_low_f16(h));
                    float32x4_t wh = vcvt_f32_f16(vget_high_f16(h));
                    aa = vfmaq_f32(aa, wl, x0l); bb = vfmaq_f32(bb, wl, x1l); cc = vfmaq_f32(cc, wl, x2l);
                    aa = vfmaq_f32(aa, wh, x0h); bb = vfmaq_f32(bb, wh, x1h); cc = vfmaq_f32(cc, wh, x2h);
                };
                acc8(a0, b0, c0, p0);
                acc8(a1, b1, c1, p1);
                acc8(a2, b2, c2, p2);
                acc8(a3, b3, c3, p3);
            }
            y0[r + 0] = vaddvq_f32(a0); y0[r + 1] = vaddvq_f32(a1); y0[r + 2] = vaddvq_f32(a2); y0[r + 3] = vaddvq_f32(a3);
            y1[r + 0] = vaddvq_f32(b0); y1[r + 1] = vaddvq_f32(b1); y1[r + 2] = vaddvq_f32(b2); y1[r + 3] = vaddvq_f32(b3);
            y2[r + 0] = vaddvq_f32(c0); y2[r + 1] = vaddvq_f32(c1); y2[r + 2] = vaddvq_f32(c2); y2[r + 3] = vaddvq_f32(c3);
        }
    });
}

void matvec_q4_0_a8_m1(const TensorView &W, const BlockA8 *x, float *y, ThreadPool &pool) {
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
            kernel_q4_raw_4rows<1>(base + size_t(r + 0) * rb, base + size_t(r + 1) * rb,
                                   base + size_t(r + 2) * rb, base + size_t(r + 3) * rb,
                                   nb, xs, out);
            vst1q_f32(y + r, out[0]);
        }
    });
}

void matvec_q4_0_a8_m2(const TensorView &W, const BlockA8 *x0, const BlockA8 *x1,
                       float *y0, float *y1, ThreadPool &pool) {
    const int rows = int(W.ne[1]);
    const int nb = int(W.ne[0] / 32);
    const size_t rb = size_t(W.row_bytes);
    const uint8_t *base = W.data;
    const BlockA8 *xs[2] = {x0, x1};

    pool.parallel_for([&](int tid, int nt) {
        const int g_total = rows / 4;
        const int g0 = g_total * tid / nt;
        const int g1 = g_total * (tid + 1) / nt;
        for (int g = g0; g < g1; ++g) {
            const int r = g * 4;
            float32x4_t out[2];
            kernel_q4_raw_4rows<2>(base + size_t(r + 0) * rb, base + size_t(r + 1) * rb,
                                   base + size_t(r + 2) * rb, base + size_t(r + 3) * rb,
                                   nb, xs, out);
            vst1q_f32(y0 + r, out[0]);
            vst1q_f32(y1 + r, out[1]);
        }
    });
}

void matvec_q4_0_a8_m3(const TensorView &W, const BlockA8 *x0, const BlockA8 *x1, const BlockA8 *x2,
                       float *y0, float *y1, float *y2, ThreadPool &pool) {
    const int rows = int(W.ne[1]);
    const int nb = int(W.ne[0] / 32);
    const size_t rb = size_t(W.row_bytes);
    const uint8_t *base = W.data;
    const BlockA8 *xs[3] = {x0, x1, x2};

    pool.parallel_for([&](int tid, int nt) {
        const int g_total = rows / 4;
        const int g0 = g_total * tid / nt;
        const int g1 = g_total * (tid + 1) / nt;
        for (int g = g0; g < g1; ++g) {
            const int r = g * 4;
            float32x4_t out[3];
            kernel_q4_raw_4rows<3>(base + size_t(r + 0) * rb, base + size_t(r + 1) * rb,
                                   base + size_t(r + 2) * rb, base + size_t(r + 3) * rb,
                                   nb, xs, out);
            vst1q_f32(y0 + r, out[0]);
            vst1q_f32(y1 + r, out[1]);
            vst1q_f32(y2 + r, out[2]);
        }
    });
}

void matvec_q4_0_f32_m1(const TensorView &W, const float *x, float *y, ThreadPool &pool) {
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
                I8Pair w = load_q4_raw(blk + 2);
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
                float32x4_t sum = vaddq_f32(dot_half(w.lo, xb), dot_half(w.hi, xb + 16));
                acc += d * vaddvq_f32(sum);
            }
            y[r] = acc;
        }
    });
}

void ffn_gate_up_gelu_a8_m1(const TensorView &W_gate, const TensorView &W_up,
                            const BlockA8 *u_a8, BlockA8 *act_a8, ThreadPool &pool) {
    const int ffn_dim = int(W_gate.ne[1]);
    const int nb_in = int(W_gate.ne[0] / 32);  // 48
    const size_t rb = size_t(W_gate.row_bytes);
    const uint8_t *bg = W_gate.data;
    const uint8_t *bu = W_up.data;
    const BlockA8 *xs[1] = {u_a8};
    const int nb_out = ffn_dim / 32;

    pool.parallel_for([&](int tid, int nt) {
        const int b0 = nb_out * tid / nt;
        const int b1 = nb_out * (tid + 1) / nt;
        alignas(16) float gbuf[32];
        alignas(16) float ubuf[32];
        alignas(16) float act[32];
        for (int ob = b0; ob < b1; ++ob) {
            const int base_row = ob * 32;
            for (int t = 0; t < 8; ++t) {
                const int r = base_row + t * 4;
                float32x4_t og[1], ou[1];
                kernel_q4_raw_4rows<1>(bg + size_t(r + 0) * rb, bg + size_t(r + 1) * rb,
                                       bg + size_t(r + 2) * rb, bg + size_t(r + 3) * rb,
                                       nb_in, xs, og);
                kernel_q4_raw_4rows<1>(bu + size_t(r + 0) * rb, bu + size_t(r + 1) * rb,
                                       bu + size_t(r + 2) * rb, bu + size_t(r + 3) * rb,
                                       nb_in, xs, ou);
                vst1q_f32(gbuf + t * 4, og[0]);
                vst1q_f32(ubuf + t * 4, ou[0]);
            }
            for (int j = 0; j < 32; ++j) act[j] = gelu_tanh_f(gbuf[j]) * ubuf[j];
            quantize_a8(act, &act_a8[ob], 32);
        }
    });
}

void ffn_gate_up_gelu_a8_m2(const TensorView &W_gate, const TensorView &W_up,
                            const BlockA8 *u0, const BlockA8 *u1,
                            BlockA8 *act0, BlockA8 *act1, ThreadPool &pool) {
    const int ffn_dim = int(W_gate.ne[1]);
    const int nb_in = int(W_gate.ne[0] / 32);
    const size_t rb = size_t(W_gate.row_bytes);
    const uint8_t *bg = W_gate.data;
    const uint8_t *bu = W_up.data;
    const BlockA8 *xs[2] = {u0, u1};
    const int nb_out = ffn_dim / 32;

    pool.parallel_for([&](int tid, int nt) {
        const int b0 = nb_out * tid / nt;
        const int b1 = nb_out * (tid + 1) / nt;
        alignas(16) float g0[32], g1[32], v0[32], v1[32], a0[32], a1[32];
        for (int ob = b0; ob < b1; ++ob) {
            const int base_row = ob * 32;
            for (int t = 0; t < 8; ++t) {
                const int r = base_row + t * 4;
                float32x4_t og[2], ou[2];
                kernel_q4_raw_4rows<2>(bg + size_t(r + 0) * rb, bg + size_t(r + 1) * rb,
                                       bg + size_t(r + 2) * rb, bg + size_t(r + 3) * rb,
                                       nb_in, xs, og);
                kernel_q4_raw_4rows<2>(bu + size_t(r + 0) * rb, bu + size_t(r + 1) * rb,
                                       bu + size_t(r + 2) * rb, bu + size_t(r + 3) * rb,
                                       nb_in, xs, ou);
                vst1q_f32(g0 + t * 4, og[0]);
                vst1q_f32(g1 + t * 4, og[1]);
                vst1q_f32(v0 + t * 4, ou[0]);
                vst1q_f32(v1 + t * 4, ou[1]);
            }
            for (int j = 0; j < 32; ++j) {
                a0[j] = gelu_tanh_f(g0[j]) * v0[j];
                a1[j] = gelu_tanh_f(g1[j]) * v1[j];
            }
            quantize_a8(a0, &act0[ob], 32);
            quantize_a8(a1, &act1[ob], 32);
        }
    });
}

void ffn_gate_up_gelu_a8_m3(const TensorView &W_gate, const TensorView &W_up,
                            const BlockA8 *u0, const BlockA8 *u1, const BlockA8 *u2,
                            BlockA8 *act0, BlockA8 *act1, BlockA8 *act2, ThreadPool &pool) {
    const int ffn_dim = int(W_gate.ne[1]);
    const int nb_in = int(W_gate.ne[0] / 32);
    const size_t rb = size_t(W_gate.row_bytes);
    const uint8_t *bg = W_gate.data;
    const uint8_t *bu = W_up.data;
    const BlockA8 *xs[3] = {u0, u1, u2};
    const int nb_out = ffn_dim / 32;

    pool.parallel_for([&](int tid, int nt) {
        const int b0 = nb_out * tid / nt;
        const int b1 = nb_out * (tid + 1) / nt;
        alignas(16) float g[3][32], u[3][32], a[3][32];
        for (int ob = b0; ob < b1; ++ob) {
            const int base_row = ob * 32;
            for (int t = 0; t < 8; ++t) {
                const int r = base_row + t * 4;
                float32x4_t og[3], ou[3];
                kernel_q4_raw_4rows<3>(bg + size_t(r + 0) * rb, bg + size_t(r + 1) * rb,
                                       bg + size_t(r + 2) * rb, bg + size_t(r + 3) * rb,
                                       nb_in, xs, og);
                kernel_q4_raw_4rows<3>(bu + size_t(r + 0) * rb, bu + size_t(r + 1) * rb,
                                       bu + size_t(r + 2) * rb, bu + size_t(r + 3) * rb,
                                       nb_in, xs, ou);
                for (int m = 0; m < 3; ++m) {
                    vst1q_f32(g[m] + t * 4, og[m]);
                    vst1q_f32(u[m] + t * 4, ou[m]);
                }
            }
            for (int m = 0; m < 3; ++m) {
                for (int j = 0; j < 32; ++j) a[m][j] = gelu_tanh_f(g[m][j]) * u[m][j];
            }
            quantize_a8(a[0], &act0[ob], 32);
            quantize_a8(a[1], &act1[ob], 32);
            quantize_a8(a[2], &act2[ob], 32);
        }
    });
}

void pack_q4_4(const TensorView &W, std::vector<PackedQ4_4> &out, ThreadPool &pool) {
    const int rows = int(W.ne[1]);
    const int nb = int(W.ne[0] / 32);
    const int groups = rows / 4;
    const size_t rb = size_t(W.row_bytes);
    const uint8_t *base = W.data;
    out.resize(size_t(groups) * size_t(nb));

    pool.parallel_for([&](int tid, int nt) {
        const int g0 = groups * tid / nt;
        const int g1 = groups * (tid + 1) / nt;
        for (int g = g0; g < g1; ++g) {
            PackedQ4_4 *dst = &out[size_t(g) * size_t(nb)];
            for (int r = 0; r < 4; ++r) {
                const uint8_t *rp = base + size_t(g * 4 + r) * rb;
                for (int b = 0; b < nb; ++b) {
                    const uint8_t *p = rp + size_t(b) * 18;
                    dst[b].d[r] = scalar::read_u16_le(p);
                    std::memcpy(dst[b].w[r], p + 2, 16);
                }
            }
        }
    });
}

void pack_q4_4_gate_up(const TensorView &W_gate, const TensorView &W_up,
                       std::vector<PackedQ4_4> &out, ThreadPool &pool) {
    const int rows = int(W_gate.ne[1]);
    const int nb = int(W_gate.ne[0] / 32);  // 48
    const int groups = rows / 4;
    const size_t rb = size_t(W_gate.row_bytes);
    const uint8_t *bg = W_gate.data;
    const uint8_t *bu = W_up.data;
    out.resize(size_t(groups) * 2 * size_t(nb));

    pool.parallel_for([&](int tid, int nt) {
        const int g0 = groups * tid / nt;
        const int g1 = groups * (tid + 1) / nt;
        for (int g = g0; g < g1; ++g) {
            PackedQ4_4 *dst_g = &out[size_t(g * 2 + 0) * size_t(nb)];
            PackedQ4_4 *dst_u = &out[size_t(g * 2 + 1) * size_t(nb)];
            for (int r = 0; r < 4; ++r) {
                const uint8_t *rpg = bg + size_t(g * 4 + r) * rb;
                const uint8_t *rpu = bu + size_t(g * 4 + r) * rb;
                for (int b = 0; b < nb; ++b) {
                    const uint8_t *pg = rpg + size_t(b) * 18;
                    const uint8_t *pu = rpu + size_t(b) * 18;
                    dst_g[b].d[r] = scalar::read_u16_le(pg);
                    dst_u[b].d[r] = scalar::read_u16_le(pu);
                    std::memcpy(dst_g[b].w[r], pg + 2, 16);
                    std::memcpy(dst_u[b].w[r], pu + 2, 16);
                }
            }
        }
    });
}

void matvec_q4_packed_m1(const PackedQ4_4 *panels, int rows, int k,
                         const BlockA8 *x, float *y, ThreadPool &pool) {
    const int nb = k / 32;
    const int groups = rows / 4;
    const BlockA8 *xs[1] = {x};
    pool.parallel_for([&](int tid, int nt) {
        const int g0 = groups * tid / nt;
        const int g1 = groups * (tid + 1) / nt;
        for (int g = g0; g < g1; ++g) {
            float32x4_t out[1];
            kernel_q4_packed_4rows<1>(&panels[size_t(g) * size_t(nb)], nb, xs, out);
            vst1q_f32(y + g * 4, out[0]);
        }
    });
}

void matvec_q4_packed_m2(const PackedQ4_4 *panels, int rows, int k,
                         const BlockA8 *x0, const BlockA8 *x1,
                         float *y0, float *y1, ThreadPool &pool) {
    const int nb = k / 32;
    const int groups = rows / 4;
    const BlockA8 *xs[2] = {x0, x1};
    pool.parallel_for([&](int tid, int nt) {
        const int g0 = groups * tid / nt;
        const int g1 = groups * (tid + 1) / nt;
        for (int g = g0; g < g1; ++g) {
            float32x4_t out[2];
            kernel_q4_packed_4rows<2>(&panels[size_t(g) * size_t(nb)], nb, xs, out);
            vst1q_f32(y0 + g * 4, out[0]);
            vst1q_f32(y1 + g * 4, out[1]);
        }
    });
}

void matvec_q4_packed_m3(const PackedQ4_4 *panels, int rows, int k,
                         const BlockA8 *x0, const BlockA8 *x1, const BlockA8 *x2,
                         float *y0, float *y1, float *y2, ThreadPool &pool) {
    const int nb = k / 32;
    const int groups = rows / 4;
    const BlockA8 *xs[3] = {x0, x1, x2};
    pool.parallel_for([&](int tid, int nt) {
        const int g0 = groups * tid / nt;
        const int g1 = groups * (tid + 1) / nt;
        for (int g = g0; g < g1; ++g) {
            float32x4_t out[3];
            kernel_q4_packed_4rows<3>(&panels[size_t(g) * size_t(nb)], nb, xs, out);
            vst1q_f32(y0 + g * 4, out[0]);
            vst1q_f32(y1 + g * 4, out[1]);
            vst1q_f32(y2 + g * 4, out[2]);
        }
    });
}

void ffn_gate_up_gelu_interleaved_m1(const PackedQ4_4 *gu_p, int ffn_dim,
                                     const BlockA8 *u_a8, BlockA8 *act_a8, ThreadPool &pool) {
    const int nb_in = 1536 / 32;  // 48
    const int nb_out = ffn_dim / 32;
    const BlockA8 *xs[1] = {u_a8};
    pool.parallel_for([&](int tid, int nt) {
        const int b0 = nb_out * tid / nt;
        const int b1 = nb_out * (tid + 1) / nt;
        alignas(16) float act[32];
        for (int ob = b0; ob < b1; ++ob) {
            const int g_base = ob * 8;
            for (int t = 0; t < 8; ++t) {
                const PackedQ4_4 *tile = &gu_p[size_t((g_base + t) * 2) * nb_in];
                float32x4_t og[1], ou[1];
                kernel_q4_packed_4rows<1>(tile, nb_in, xs, og);
                kernel_q4_packed_4rows<1>(tile + nb_in, nb_in, xs, ou);
                vst1q_f32(act + t * 4, neon_gelu_mul_f32(og[0], ou[0]));
            }
            quantize_a8(act, &act_a8[ob], 32);
        }
    });
}

void ffn_gate_up_gelu_interleaved_m2(const PackedQ4_4 *gu_p, int ffn_dim,
                                     const BlockA8 *u0, const BlockA8 *u1,
                                     BlockA8 *act0, BlockA8 *act1, ThreadPool &pool) {
    const int nb_in = 1536 / 32;
    const int nb_out = ffn_dim / 32;
    const BlockA8 *xs[2] = {u0, u1};
    pool.parallel_for([&](int tid, int nt) {
        const int b0 = nb_out * tid / nt;
        const int b1 = nb_out * (tid + 1) / nt;
        alignas(16) float a0[32], a1[32];
        for (int ob = b0; ob < b1; ++ob) {
            const int g_base = ob * 8;
            for (int t = 0; t < 8; ++t) {
                const PackedQ4_4 *tile = &gu_p[size_t((g_base + t) * 2) * nb_in];
                float32x4_t og[2], ou[2];
                kernel_q4_packed_4rows<2>(tile, nb_in, xs, og);
                kernel_q4_packed_4rows<2>(tile + nb_in, nb_in, xs, ou);
                vst1q_f32(a0 + t * 4, neon_gelu_mul_f32(og[0], ou[0]));
                vst1q_f32(a1 + t * 4, neon_gelu_mul_f32(og[1], ou[1]));
            }
            quantize_a8(a0, &act0[ob], 32);
            quantize_a8(a1, &act1[ob], 32);
        }
    });
}

void ffn_gate_up_gelu_interleaved_m3(const PackedQ4_4 *gu_p, int ffn_dim,
                                     const BlockA8 *u0, const BlockA8 *u1, const BlockA8 *u2,
                                     BlockA8 *act0, BlockA8 *act1, BlockA8 *act2, ThreadPool &pool) {
    const int nb_in = 1536 / 32;
    const int nb_out = ffn_dim / 32;
    const BlockA8 *xs[3] = {u0, u1, u2};
    pool.parallel_for([&](int tid, int nt) {
        const int b0 = nb_out * tid / nt;
        const int b1 = nb_out * (tid + 1) / nt;
        alignas(16) float a[3][32];
        for (int ob = b0; ob < b1; ++ob) {
            const int g_base = ob * 8;
            for (int t = 0; t < 8; ++t) {
                const PackedQ4_4 *tile = &gu_p[size_t((g_base + t) * 2) * nb_in];
                float32x4_t og[3], ou[3];
                kernel_q4_packed_4rows<3>(tile, nb_in, xs, og);
                kernel_q4_packed_4rows<3>(tile + nb_in, nb_in, xs, ou);
                for (int m = 0; m < 3; ++m) {
                    vst1q_f32(a[m] + t * 4, neon_gelu_mul_f32(og[m], ou[m]));
                }
            }
            quantize_a8(a[0], &act0[ob], 32);
            quantize_a8(a[1], &act1[ob], 32);
            quantize_a8(a[2], &act2[ob], 32);
        }
    });
}

// ============================================================================
// v3 Q4Super8 Packing & Dispatch (Standard, Interleaved Gate+Up, K-Tiled Down)
// ============================================================================
static inline void pack_one_super8(const uint8_t *base, size_t rb, int row_base, int sp_idx,
                                   PackedQ4Super8 &dst) {
    for (int r = 0; r < 4; ++r) {
        const uint8_t *rp = base + size_t(row_base + r) * rb + size_t(sp_idx * 8) * 18;
        for (int b = 0; b < 8; ++b) {
            const uint8_t *p = rp + size_t(b) * 18;
            dst.d[b][r] = scalar::read_u16_le(p);
            std::memcpy(dst.w[b][r], p + 2, 16);
        }
    }
}

void pack_q4_super8(const TensorView &W, std::vector<PackedQ4Super8> &out, ThreadPool &pool) {
    const int rows = int(W.ne[1]);
    const int n_sp = int(W.ne[0] / 256);
    const int groups = rows / 4;
    const size_t rb = size_t(W.row_bytes);
    const uint8_t *base = W.data;
    out.resize(size_t(groups) * size_t(n_sp));

    pool.parallel_for([&](int tid, int nt) {
        const int g0 = groups * tid / nt;
        const int g1 = groups * (tid + 1) / nt;
        for (int g = g0; g < g1; ++g) {
            PackedQ4Super8 *dst = &out[size_t(g) * size_t(n_sp)];
            for (int s = 0; s < n_sp; ++s) {
                pack_one_super8(base, rb, g * 4, s, dst[s]);
            }
        }
    });
}

void pack_q4_super8_gate_up(const TensorView &W_gate, const TensorView &W_up,
                            std::vector<PackedQ4Super8> &out, ThreadPool &pool) {
    const int rows = int(W_gate.ne[1]);
    const int n_sp = int(W_gate.ne[0] / 256);  // 6 for K=1536
    const int groups = rows / 4;
    const size_t rb = size_t(W_gate.row_bytes);
    const uint8_t *bg = W_gate.data;
    const uint8_t *bu = W_up.data;
    out.resize(size_t(groups) * 2 * size_t(n_sp));

    pool.parallel_for([&](int tid, int nt) {
        const int g0 = groups * tid / nt;
        const int g1 = groups * (tid + 1) / nt;
        for (int g = g0; g < g1; ++g) {
            PackedQ4Super8 *dst_g = &out[size_t(g * 2 + 0) * size_t(n_sp)];
            PackedQ4Super8 *dst_u = &out[size_t(g * 2 + 1) * size_t(n_sp)];
            for (int s = 0; s < n_sp; ++s) {
                pack_one_super8(bg, rb, g * 4, s, dst_g[s]);
                pack_one_super8(bu, rb, g * 4, s, dst_u[s]);
            }
        }
    });
}

void pack_q4_super8_down_ktiled(const TensorView &W_down,
                                std::vector<PackedQ4Super8> &out, ThreadPool &pool) {
    const int rows = int(W_down.ne[1]);          // 1536
    const int k = int(W_down.ne[0]);             // 6144 or 12288
    const int n_strips = rows / kDownRowStrip;   // 24
    const int groups_per_strip = kDownRowStrip / 4;  // 16
    const int n_ktiles = k / kDownKTile;         // 6 or 12
    const int sp_per_ktile = kDownKTile / 256;   // 4
    const size_t rb = size_t(W_down.row_bytes);
    const uint8_t *base = W_down.data;
    out.resize(size_t(rows / 4) * size_t(k / 256));

    pool.parallel_for([&](int tid, int nt) {
        const int s0 = n_strips * tid / nt;
        const int s1 = n_strips * (tid + 1) / nt;
        for (int strip = s0; strip < s1; ++strip) {
            PackedQ4Super8 *dst = &out[size_t(strip) * size_t(n_ktiles) *
                                       size_t(groups_per_strip) * size_t(sp_per_ktile)];
            for (int kt = 0; kt < n_ktiles; ++kt) {
                for (int g = 0; g < groups_per_strip; ++g) {
                    int row_base = strip * kDownRowStrip + g * 4;
                    for (int s = 0; s < sp_per_ktile; ++s) {
                        pack_one_super8(base, rb, row_base, kt * sp_per_ktile + s, *dst++);
                    }
                }
            }
        }
    });
}

void matvec_q4_super8_m1(const PackedQ4Super8 *panels, int rows, int k,
                         const BlockA8 *x, float *y, ThreadPool &pool) {
    const int n_sp = k / 256;
    const int groups = rows / 4;
    const BlockA8 *xs[1] = {x};
    pool.parallel_for([&](int tid, int nt) {
        const int g0 = groups * tid / nt;
        const int g1 = groups * (tid + 1) / nt;
        for (int g = g0; g < g1; ++g) {
            float32x4_t acc[1] = {vdupq_n_f32(0.0f)};
            kernel_q4_super8_accum<1>(&panels[size_t(g) * size_t(n_sp)], n_sp, xs, acc);
            vst1q_f32(y + g * 4, acc[0]);
        }
    });
}

void matvec_q4_super8_m2(const PackedQ4Super8 *panels, int rows, int k,
                         const BlockA8 *x0, const BlockA8 *x1,
                         float *y0, float *y1, ThreadPool &pool) {
    const int n_sp = k / 256;
    const int groups = rows / 4;
    const BlockA8 *xs[2] = {x0, x1};
    pool.parallel_for([&](int tid, int nt) {
        const int g0 = groups * tid / nt;
        const int g1 = groups * (tid + 1) / nt;
        for (int g = g0; g < g1; ++g) {
            float32x4_t acc[2] = {vdupq_n_f32(0.0f), vdupq_n_f32(0.0f)};
            kernel_q4_super8_accum<2>(&panels[size_t(g) * size_t(n_sp)], n_sp, xs, acc);
            vst1q_f32(y0 + g * 4, acc[0]);
            vst1q_f32(y1 + g * 4, acc[1]);
        }
    });
}

void matvec_q4_super8_m3(const PackedQ4Super8 *panels, int rows, int k,
                         const BlockA8 *x0, const BlockA8 *x1, const BlockA8 *x2,
                         float *y0, float *y1, float *y2, ThreadPool &pool) {
    const int n_sp = k / 256;
    const int groups = rows / 4;
    const BlockA8 *xs[3] = {x0, x1, x2};
    pool.parallel_for([&](int tid, int nt) {
        const int g0 = groups * tid / nt;
        const int g1 = groups * (tid + 1) / nt;
        for (int g = g0; g < g1; ++g) {
            float32x4_t acc[3] = {vdupq_n_f32(0.0f), vdupq_n_f32(0.0f), vdupq_n_f32(0.0f)};
            kernel_q4_super8_accum<3>(&panels[size_t(g) * size_t(n_sp)], n_sp, xs, acc);
            vst1q_f32(y0 + g * 4, acc[0]);
            vst1q_f32(y1 + g * 4, acc[1]);
            vst1q_f32(y2 + g * 4, acc[2]);
        }
    });
}

void ffn_gate_up_gelu_super8_m1(const PackedQ4Super8 *gu_p, int ffn_dim,
                                const BlockA8 *u_a8, BlockA8 *act_a8, ThreadPool &pool) {
    const int n_sp = 1536 / 256;  // 6
    const int nb_out = ffn_dim / 32;
    const BlockA8 *xs[1] = {u_a8};
    pool.parallel_for([&](int tid, int nt) {
        const int b0 = nb_out * tid / nt;
        const int b1 = nb_out * (tid + 1) / nt;
        alignas(16) float act[32];
        for (int ob = b0; ob < b1; ++ob) {
            const int g_base = ob * 8;
            for (int t = 0; t < 8; ++t) {
                const PackedQ4Super8 *tile = &gu_p[size_t((g_base + t) * 2) * n_sp];
                float32x4_t og[1] = {vdupq_n_f32(0.0f)};
                float32x4_t ou[1] = {vdupq_n_f32(0.0f)};
                kernel_q4_super8_accum<1>(tile, n_sp, xs, og);
                kernel_q4_super8_accum<1>(tile + n_sp, n_sp, xs, ou);
                vst1q_f32(act + t * 4, neon_gelu_mul_f32(og[0], ou[0]));
            }
            quantize_a8(act, &act_a8[ob], 32);
        }
    });
}

void ffn_gate_up_gelu_super8_m2(const PackedQ4Super8 *gu_p, int ffn_dim,
                                const BlockA8 *u0, const BlockA8 *u1,
                                BlockA8 *act0, BlockA8 *act1, ThreadPool &pool) {
    const int n_sp = 1536 / 256;  // 6
    const int nb_out = ffn_dim / 32;
    const BlockA8 *xs[2] = {u0, u1};
    pool.parallel_for([&](int tid, int nt) {
        const int b0 = nb_out * tid / nt;
        const int b1 = nb_out * (tid + 1) / nt;
        alignas(16) float a0[32], a1[32];
        for (int ob = b0; ob < b1; ++ob) {
            const int g_base = ob * 8;
            for (int t = 0; t < 8; ++t) {
                const PackedQ4Super8 *tile = &gu_p[size_t((g_base + t) * 2) * n_sp];
                float32x4_t og[2] = {vdupq_n_f32(0.0f), vdupq_n_f32(0.0f)};
                float32x4_t ou[2] = {vdupq_n_f32(0.0f), vdupq_n_f32(0.0f)};
                kernel_q4_super8_accum<2>(tile, n_sp, xs, og);
                kernel_q4_super8_accum<2>(tile + n_sp, n_sp, xs, ou);
                vst1q_f32(a0 + t * 4, neon_gelu_mul_f32(og[0], ou[0]));
                vst1q_f32(a1 + t * 4, neon_gelu_mul_f32(og[1], ou[1]));
            }
            quantize_a8(a0, &act0[ob], 32);
            quantize_a8(a1, &act1[ob], 32);
        }
    });
}

void ffn_gate_up_gelu_super8_m3(const PackedQ4Super8 *gu_p, int ffn_dim,
                                const BlockA8 *u0, const BlockA8 *u1, const BlockA8 *u2,
                                BlockA8 *act0, BlockA8 *act1, BlockA8 *act2, ThreadPool &pool) {
    const int n_sp = 1536 / 256;
    const int nb_out = ffn_dim / 32;
    const BlockA8 *xs[3] = {u0, u1, u2};
    pool.parallel_for([&](int tid, int nt) {
        const int b0 = nb_out * tid / nt;
        const int b1 = nb_out * (tid + 1) / nt;
        alignas(16) float a[3][32];
        for (int ob = b0; ob < b1; ++ob) {
            const int g_base = ob * 8;
            for (int t = 0; t < 8; ++t) {
                const PackedQ4Super8 *tile = &gu_p[size_t((g_base + t) * 2) * n_sp];
                float32x4_t og[3] = {vdupq_n_f32(0.0f), vdupq_n_f32(0.0f), vdupq_n_f32(0.0f)};
                float32x4_t ou[3] = {vdupq_n_f32(0.0f), vdupq_n_f32(0.0f), vdupq_n_f32(0.0f)};
                kernel_q4_super8_accum<3>(tile, n_sp, xs, og);
                kernel_q4_super8_accum<3>(tile + n_sp, n_sp, xs, ou);
                for (int m = 0; m < 3; ++m) {
                    vst1q_f32(a[m] + t * 4, neon_gelu_mul_f32(og[m], ou[m]));
                }
            }
            quantize_a8(a[0], &act0[ob], 32);
            quantize_a8(a[1], &act1[ob], 32);
            quantize_a8(a[2], &act2[ob], 32);
        }
    });
}

template <int M>
static void ffn_down_ktiled_super8_impl(const PackedQ4Super8 *panels, int rows, int k,
                                        const BlockA8 *const x[M], float *const y[M],
                                        ThreadPool &pool) {
    const int n_strips = rows / kDownRowStrip;          // 24
    constexpr int G = kDownRowStrip / 4;                // 16 groups = 64 rows
    const int n_ktiles = k / kDownKTile;                // 6 or 12
    constexpr int SP = kDownKTile / 256;                // 4 super-panels = 1024 elems
    constexpr int BLK_PER_KT = kDownKTile / 32;         // 32 blocks (2.56 KiB for M=2)

    pool.parallel_for([&](int tid, int nt) {
        const int s0 = n_strips * tid / nt;
        const int s1 = n_strips * (tid + 1) / nt;
        for (int strip = s0; strip < s1; ++strip) {
            alignas(64) float32x4_t acc[G][M];
            for (int g = 0; g < G; ++g) {
                for (int m = 0; m < M; ++m) acc[g][m] = vdupq_n_f32(0.0f);
            }
            const PackedQ4Super8 *p = &panels[size_t(strip) * size_t(n_ktiles) * size_t(G) * size_t(SP)];
            for (int kt = 0; kt < n_ktiles; ++kt) {
                const BlockA8 *xk[M];
                for (int m = 0; m < M; ++m) xk[m] = x[m] + size_t(kt) * BLK_PER_KT;
                for (int g = 0; g < G; ++g) {
                    kernel_q4_super8_accum<M>(p, SP, xk, acc[g]);
                    p += SP;
                }
            }
            const int row_base = strip * kDownRowStrip;
            for (int g = 0; g < G; ++g) {
                for (int m = 0; m < M; ++m) {
                    vst1q_f32(y[m] + row_base + g * 4, acc[g][m]);
                }
            }
        }
    });
}

void ffn_down_ktiled_super8_m1(const PackedQ4Super8 *panels, int rows, int k,
                               const BlockA8 *x, float *y, ThreadPool &pool) {
    const BlockA8 *xs[1] = {x};
    float *ys[1] = {y};
    ffn_down_ktiled_super8_impl<1>(panels, rows, k, xs, ys, pool);
}

void ffn_down_ktiled_super8_m2(const PackedQ4Super8 *panels, int rows, int k,
                               const BlockA8 *x0, const BlockA8 *x1,
                               float *y0, float *y1, ThreadPool &pool) {
    const BlockA8 *xs[2] = {x0, x1};
    float *ys[2] = {y0, y1};
    ffn_down_ktiled_super8_impl<2>(panels, rows, k, xs, ys, pool);
}

void ffn_down_ktiled_super8_m3(const PackedQ4Super8 *panels, int rows, int k,
                               const BlockA8 *x0, const BlockA8 *x1, const BlockA8 *x2,
                               float *y0, float *y1, float *y2, ThreadPool &pool) {
    const BlockA8 *xs[3] = {x0, x1, x2};
    float *ys[3] = {y0, y1, y2};
    ffn_down_ktiled_super8_impl<3>(panels, rows, k, xs, ys, pool);
}

void pack_q6_8(const TensorView &W, std::vector<PackedQ6_8> &out, ThreadPool &pool) {
    const int rows = int(W.ne[1]);
    const int nb = int(W.ne[0] / 256);  // 6
    const int groups = rows / 4;
    const size_t rb = size_t(W.row_bytes);
    const uint8_t *base = W.data;
    out.resize(size_t(groups) * size_t(nb));

    pool.parallel_for([&](int tid, int nt) {
        const int g0 = groups * tid / nt;
        const int g1 = groups * (tid + 1) / nt;
        for (int g = g0; g < g1; ++g) {
            PackedQ6_8 *dst = &out[size_t(g) * size_t(nb)];
            for (int r = 0; r < 4; ++r) {
                const uint8_t *rp = base + size_t(g * 4 + r) * rb;
                for (int i = 0; i < nb; ++i) {
                    const uint8_t *p = rp + size_t(i) * 210;
                    dst[i].d[r] = scalar::read_u16_le(p + 208);
                    const int8_t *sc = reinterpret_cast<const int8_t *>(p + 192);
                    for (int grp = 0; grp < 8; ++grp) {
                        dst[i].scales[grp][r][0] = sc[grp * 2 + 0];
                        dst[i].scales[grp][r][1] = sc[grp * 2 + 1];
                    }
                    for (int j = 0; j < 256; ++j) {
                        dst[i].w[j >> 5][r][j & 31] = int8_t(q6_code(p, j));
                    }
                }
            }
        }
    });
}

int32_t lm_head_q6_8_m1(const PackedQ6_8 *panels, int vocab, const BlockA8 *x,
                        bool greedy, int top_k, float softcap,
                        std::vector<TopCandidate> *top_out, float *full_logits,
                        ThreadPool &pool) {
    const int groups = vocab / 4;
    const int nb = 1536 / 256;  // 6
    const BlockA8 *xs[1] = {x};
    const int nt = pool.num_threads();
    const float inv_cap = 1.0f / softcap;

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

        for (int g = g0; g < g1; ++g) {
            float32x4_t out[1];
            kernel_q6_8_4rows<1>(&panels[size_t(g) * nb], nb, xs, out);
            float vals[4];
            vst1q_f32(vals, out[0]);
            const int base_id = g * 4;
            for (int r = 0; r < 4; ++r) {
                float v = vals[r];
                if (full_logits) full_logits[base_id + r] = softcap * std::tanh(v * inv_cap);
                if (greedy) {
                    if (v > best_v) {
                        best_v = v;
                        best_i = base_id + r;
                    }
                } else {
                    insert_topk(ltop, v, base_id + r, size_t(top_k));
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
        for (const auto &c : locals[size_t(t)].top) {
            insert_topk(merged, c.val, c.id, size_t(top_k));
        }
    }
    for (auto &c : merged) c.val = softcap * std::tanh(c.val * inv_cap);
    std::sort(merged.begin(), merged.end(), [](const TopCandidate &a, const TopCandidate &b) {
        return a.val != b.val ? a.val > b.val : a.id < b.id;
    });
    if (top_out) *top_out = std::move(merged);
    return top_out && !top_out->empty() ? (*top_out)[0].id : 0;
}

template <int M>
static void lm_head_q6_8_batch(const PackedQ6_8 *panels, int vocab,
                               const BlockA8 *const xs[M],
                               bool greedy, int top_k, float softcap,
                               int32_t out_argmax[M],
                               std::vector<TopCandidate> *top_out,
                               ThreadPool &pool) {
    const int groups = vocab / 4;
    const int nb = 1536 / 256;
    const int nt = pool.num_threads();
    const float inv_cap = 1.0f / softcap;

    struct alignas(64) LocalRes {
        float best_val[M];
        int32_t best_id[M];
        std::vector<TopCandidate> top[M];
    };
    std::vector<LocalRes> locals(static_cast<size_t>(nt));

    pool.parallel_for([&](int tid, int n_t) {
        const int g0 = groups * tid / n_t;
        const int g1 = groups * (tid + 1) / n_t;
        float bv[M];
        int32_t bi[M];
        for (int m = 0; m < M; ++m) {
            bv[m] = -std::numeric_limits<float>::infinity();
            bi[m] = g0 * 4;
            if (!greedy) locals[size_t(tid)].top[m].reserve(size_t(top_k) + 1);
        }
        for (int g = g0; g < g1; ++g) {
            float32x4_t out[M];
            kernel_q6_8_4rows<M>(&panels[size_t(g) * nb], nb, xs, out);
            const int base_id = g * 4;
            for (int m = 0; m < M; ++m) {
                float vals[4];
                vst1q_f32(vals, out[m]);
                for (int r = 0; r < 4; ++r) {
                    float v = vals[r];
                    if (greedy) {
                        if (v > bv[m]) {
                            bv[m] = v;
                            bi[m] = base_id + r;
                        }
                    } else {
                        insert_topk(locals[size_t(tid)].top[m], v, base_id + r, size_t(top_k));
                    }
                }
            }
        }
        for (int m = 0; m < M; ++m) {
            locals[size_t(tid)].best_val[m] = bv[m];
            locals[size_t(tid)].best_id[m] = bi[m];
        }
    });

    for (int m = 0; m < M; ++m) {
        if (greedy) {
            float bv = locals[0].best_val[m];
            int32_t bi = locals[0].best_id[m];
            for (int t = 1; t < nt; ++t) {
                if (locals[size_t(t)].best_val[m] > bv ||
                    (locals[size_t(t)].best_val[m] == bv && locals[size_t(t)].best_id[m] < bi)) {
                    bv = locals[size_t(t)].best_val[m];
                    bi = locals[size_t(t)].best_id[m];
                }
            }
            out_argmax[m] = bi;
        } else {
            std::vector<TopCandidate> merged;
            merged.reserve(size_t(top_k) + 1);
            for (int t = 0; t < nt; ++t) {
                for (const auto &c : locals[size_t(t)].top[m]) {
                    insert_topk(merged, c.val, c.id, size_t(top_k));
                }
            }
            for (auto &c : merged) c.val = softcap * std::tanh(c.val * inv_cap);
            std::sort(merged.begin(), merged.end(), [](const TopCandidate &a, const TopCandidate &b) {
                return a.val != b.val ? a.val > b.val : a.id < b.id;
            });
            out_argmax[m] = merged.empty() ? 0 : merged[0].id;
            if (top_out) top_out[m] = std::move(merged);
        }
    }
}

void lm_head_q6_8_m2(const PackedQ6_8 *panels, int vocab,
                     const BlockA8 *x0, const BlockA8 *x1,
                     bool greedy, int top_k, float softcap,
                     int32_t out_argmax[2],
                     std::vector<TopCandidate> top_out[2],
                     ThreadPool &pool) {
    const BlockA8 *xs[2] = {x0, x1};
    lm_head_q6_8_batch<2>(panels, vocab, xs, greedy, top_k, softcap, out_argmax, top_out, pool);
}

void lm_head_q6_8_m3(const PackedQ6_8 *panels, int vocab,
                     const BlockA8 *x0, const BlockA8 *x1, const BlockA8 *x2,
                     bool greedy, int top_k, float softcap,
                     int32_t out_argmax[3],
                     std::vector<TopCandidate> top_out[3],
                     ThreadPool &pool) {
    const BlockA8 *xs[3] = {x0, x1, x2};
    lm_head_q6_8_batch<3>(panels, vocab, xs, greedy, top_k, softcap, out_argmax, top_out, pool);
}

int32_t lm_head_q6_k_direct_m1(const TensorView &W, const BlockA8 *x,
                               bool greedy, int top_k, float softcap,
                               std::vector<TopCandidate> *top_out, float *full_logits,
                               ThreadPool &pool) {
    const int vocab = int(W.ne[1]);
    const int groups = vocab / 4;
    const int nb = int(W.ne[0] / 256);
    const size_t rb = size_t(W.row_bytes);
    const uint8_t *base = W.data;
    const int nt = pool.num_threads();
    const float inv_cap = 1.0f / softcap;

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

        for (int g = g0; g < g1; ++g) {
            const int r = g * 4;
            float32x4_t out = kernel_q6_k_raw_4rows(
                base + size_t(r + 0) * rb, base + size_t(r + 1) * rb,
                base + size_t(r + 2) * rb, base + size_t(r + 3) * rb, nb, x);
            float vals[4];
            vst1q_f32(vals, out);
            for (int j = 0; j < 4; ++j) {
                float v = vals[j];
                if (full_logits) full_logits[r + j] = softcap * std::tanh(v * inv_cap);
                if (greedy) {
                    if (v > best_v) {
                        best_v = v;
                        best_i = r + j;
                    }
                } else {
                    insert_topk(ltop, v, r + j, size_t(top_k));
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
        for (const auto &c : locals[size_t(t)].top) {
            insert_topk(merged, c.val, c.id, size_t(top_k));
        }
    }
    for (auto &c : merged) c.val = softcap * std::tanh(c.val * inv_cap);
    std::sort(merged.begin(), merged.end(), [](const TopCandidate &a, const TopCandidate &b) {
        return a.val != b.val ? a.val > b.val : a.id < b.id;
    });
    if (top_out) *top_out = std::move(merged);
    return top_out && !top_out->empty() ? (*top_out)[0].id : 0;
}

int32_t lm_head_q6_k_f32_m1(const TensorView &W, const float *x,
                            bool greedy, int top_k, float softcap,
                            std::vector<TopCandidate> *top_out, float *full_logits,
                            ThreadPool &pool) {
    const int vocab = int(W.ne[1]);
    const size_t rb = size_t(W.row_bytes);
    const uint8_t *base = W.data;
    const int nt = pool.num_threads();
    const float inv_cap = 1.0f / softcap;

    struct alignas(64) LocalRes {
        float best_val = -std::numeric_limits<float>::infinity();
        int32_t best_id = 0;
        std::vector<TopCandidate> top;
    };
    std::vector<LocalRes> locals(static_cast<size_t>(nt));

    pool.parallel_for([&](int tid, int n_t) {
        const int r0 = vocab * tid / n_t;
        const int r1 = vocab * (tid + 1) / n_t;
        float best_v = -std::numeric_limits<float>::infinity();
        int32_t best_i = r0;
        auto &ltop = locals[size_t(tid)].top;
        if (!greedy) ltop.reserve(size_t(top_k) + 1);

        for (int r = r0; r < r1; ++r) {
            float v = scalar::dot_q6_k_f32(base + size_t(r) * rb, x, 1536);
            if (full_logits) full_logits[r] = softcap * std::tanh(v * inv_cap);
            if (greedy) {
                if (v > best_v) {
                    best_v = v;
                    best_i = r;
                }
            } else {
                insert_topk(ltop, v, r, size_t(top_k));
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
        for (const auto &c : locals[size_t(t)].top) {
            insert_topk(merged, c.val, c.id, size_t(top_k));
        }
    }
    for (auto &c : merged) c.val = softcap * std::tanh(c.val * inv_cap);
    std::sort(merged.begin(), merged.end(), [](const TopCandidate &a, const TopCandidate &b) {
        return a.val != b.val ? a.val > b.val : a.id < b.id;
    });
    if (top_out) *top_out = std::move(merged);
    return top_out && !top_out->empty() ? (*top_out)[0].id : 0;
}

// ============================================================================
// GQA 8-Head Fused Flash-Decoding Attention (FP16 & Q8_0 KV, Split-K Online Softmax)
// - Loads each K/V row ONCE for all 8 Q heads (and 16 Q heads in M=2 pair mode).
// - Splits long sequences across threads (1x chip-wide DRAM read instead of 4x8=32x!).
// - Uses 256-token L1D-resident online-softmax tiles (0 heap allocs even at 32K/128K).
// ============================================================================
namespace {

struct alignas(64) Q8Query8Heads {
    alignas(64) int8_t q[8][512];   // [head][dim]
    alignas(64) float s[16][8];     // [block][head] for 1-load float32x4_t scale vectors
};

static inline void quantize_q_8heads(const float *q_f32, int head_dim, Q8Query8Heads &out) {
    const int nb = head_dim / 32;
    for (int h = 0; h < 8; ++h) {
        const float *qh = q_f32 + size_t(h) * size_t(head_dim);
        for (int b = 0; b < nb; ++b) {
            const float *p = qh + b * 32;
            int8_t *dst = out.q[h] + b * 32;
            float32x4_t vmax = vdupq_n_f32(0.0f);
            for (int i = 0; i < 32; i += 4) {
                vmax = vmaxq_f32(vmax, vabsq_f32(vld1q_f32(p + i)));
            }
            float amax = vmaxvq_f32(vmax);
            if (amax == 0.0f) {
                out.s[b][h] = 0.0f;
                int8x16_t z = vdupq_n_s8(0);
                vst1q_s8(dst, z);
                vst1q_s8(dst + 16, z);
            } else {
                const float scale = amax / 127.0f;
                const float inv = 127.0f / amax;
                out.s[b][h] = scale;
                float32x4_t vinv = vdupq_n_f32(inv);
                int8x16_t vmin = vdupq_n_s8(-127);
                for (int half = 0; half < 2; ++half) {
                    const float *hp = p + half * 16;
                    int32x4_t i0 = vcvtnq_s32_f32(vmulq_f32(vld1q_f32(hp + 0), vinv));
                    int32x4_t i1 = vcvtnq_s32_f32(vmulq_f32(vld1q_f32(hp + 4), vinv));
                    int32x4_t i2 = vcvtnq_s32_f32(vmulq_f32(vld1q_f32(hp + 8), vinv));
                    int32x4_t i3 = vcvtnq_s32_f32(vmulq_f32(vld1q_f32(hp + 12), vinv));
                    int16x8_t s01 = vcombine_s16(vqmovn_s32(i0), vqmovn_s32(i1));
                    int16x8_t s23 = vcombine_s16(vqmovn_s32(i2), vqmovn_s32(i3));
                    int8x16_t q16 = vmaxq_s8(vcombine_s8(vqmovn_s16(s01), vqmovn_s16(s23)), vmin);
                    vst1q_s8(dst + half * 16, q16);
                }
            }
        }
    }
}

// Overflow-free int8x32 dot product for 4 Q heads against 1 shared K8 block:
// Each int16 lane sums 2 signed products (max 2*127*127 = 32258 <= 32767), then widens to int32.
static inline int32x4_t dot32_q8_4heads(const int8_t *q0, const int8_t *q1,
                                        const int8_t *q2, const int8_t *q3,
                                        int8x16_t klo, int8x16_t khi,
                                        int8x8_t klo_l, int8x8_t khi_l) {
    auto d1 = [&](const int8_t *qp) -> int32x4_t {
        int8x16_t ql = vld1q_s8(qp);
        int8x16_t qh = vld1q_s8(qp + 16);
        int16x8_t pl = vmlal_high_s8(vmull_s8(vget_low_s8(ql), klo_l), ql, klo);
        int16x8_t ph = vmlal_high_s8(vmull_s8(vget_low_s8(qh), khi_l), qh, khi);
        return vpadalq_s16(vpaddlq_s16(pl), ph);
    };
    int32x4_t s0 = d1(q0);
    int32x4_t s1 = d1(q1);
    int32x4_t s2 = d1(q2);
    int32x4_t s3 = d1(q3);
    return vpaddq_s32(vpaddq_s32(s0, s1), vpaddq_s32(s2, s3));
}

// Compute Q*K for all 8 Q heads against 1 shared Q8_0 K vector.
static inline void dot_q8_8heads(const Q8Query8Heads &qq, const int8_t *__restrict__ k8,
                                 const float *__restrict__ ks, int head_dim, float out8[8]) {
    const int nb = head_dim / 32;
    float32x4_t acc0 = vdupq_n_f32(0.0f);
    float32x4_t acc1 = vdupq_n_f32(0.0f);
    for (int b = 0; b < nb; ++b) {
        const int off = b * 32;
        int8x16_t klo = vld1q_s8(k8 + off);
        int8x16_t khi = vld1q_s8(k8 + off + 16);
        int8x8_t klo_l = vget_low_s8(klo);
        int8x8_t khi_l = vget_low_s8(khi);
        const float ksc = ks[b];
        int32x4_t d0 = dot32_q8_4heads(qq.q[0] + off, qq.q[1] + off, qq.q[2] + off, qq.q[3] + off,
                                       klo, khi, klo_l, khi_l);
        int32x4_t d1 = dot32_q8_4heads(qq.q[4] + off, qq.q[5] + off, qq.q[6] + off, qq.q[7] + off,
                                       klo, khi, klo_l, khi_l);
        acc0 = vfmaq_f32(acc0, vcvtq_f32_s32(d0), vmulq_n_f32(vld1q_f32(&qq.s[b][0]), ksc));
        acc1 = vfmaq_f32(acc1, vcvtq_f32_s32(d1), vmulq_n_f32(vld1q_f32(&qq.s[b][4]), ksc));
    }
    vst1q_f32(out8, acc0);
    vst1q_f32(out8 + 4, acc1);
}

// Compute Q*K for all 8 Q heads against 1 shared FP16 K vector.
static inline void dot_fp16_8heads(const float *q, const uint16_t *__restrict__ kp,
                                   int head_dim, float out8[8]) {
    const float *qh[8];
    float32x4_t a[8];
    for (int h = 0; h < 8; ++h) {
        qh[h] = q + size_t(h) * size_t(head_dim);
        a[h] = vdupq_n_f32(0.0f);
    }
    for (int d = 0; d < head_dim; d += 8) {
        float16x8_t kh = vreinterpretq_f16_u16(vld1q_u16(kp + d));
        float32x4_t kl = vcvt_f32_f16(vget_low_f16(kh));
        float32x4_t k2 = vcvt_f32_f16(vget_high_f16(kh));
        for (int h = 0; h < 8; ++h) {
            a[h] = vfmaq_f32(a[h], vld1q_f32(qh[h] + d), kl);
            a[h] = vfmaq_f32(a[h], vld1q_f32(qh[h] + d + 4), k2);
        }
    }
    float32x4_t s01 = vpaddq_f32(a[0], a[1]);
    float32x4_t s23 = vpaddq_f32(a[2], a[3]);
    float32x4_t s45 = vpaddq_f32(a[4], a[5]);
    float32x4_t s67 = vpaddq_f32(a[6], a[7]);
    vst1q_f32(out8, vpaddq_f32(s01, s23));
    vst1q_f32(out8 + 4, vpaddq_f32(s45, s67));
}

// Accumulate P*V for 8 Q heads from 1 shared Q8_0 V vector (amortizes int8->f32 across all 8 heads).
static inline void accum_v_q8_8heads(const int8_t *__restrict__ v8, const float *__restrict__ vs,
                                     int head_dim, const float w8[8], float out[8][512]) {
    float max_w = 0.0f;
    for (int h = 0; h < 8; ++h) if (w8[h] > max_w) max_w = w8[h];
    if (max_w == 0.0f) return;

    const int nb = head_dim / 32;
    for (int b = 0; b < nb; ++b) {
        const float vsc = vs[b];
        const int off = b * 32;
        for (int half = 0; half < 2; ++half) {
            const int d = off + half * 16;
            int8x16_t vb = vld1q_s8(v8 + d);
            int16x8_t vl = vmovl_s8(vget_low_s8(vb));
            int16x8_t vh = vmovl_s8(vget_high_s8(vb));
            float32x4_t f0 = vcvtq_f32_s32(vmovl_s16(vget_low_s16(vl)));
            float32x4_t f1 = vcvtq_f32_s32(vmovl_s16(vget_high_s16(vl)));
            float32x4_t f2 = vcvtq_f32_s32(vmovl_s16(vget_low_s16(vh)));
            float32x4_t f3 = vcvtq_f32_s32(vmovl_s16(vget_high_s16(vh)));
            for (int h = 0; h < 8; ++h) {
                if (w8[h] == 0.0f) continue;
                float32x4_t wh = vdupq_n_f32(w8[h] * vsc);
                float *oh = out[h] + d;
                vst1q_f32(oh + 0, vfmaq_f32(vld1q_f32(oh + 0), wh, f0));
                vst1q_f32(oh + 4, vfmaq_f32(vld1q_f32(oh + 4), wh, f1));
                vst1q_f32(oh + 8, vfmaq_f32(vld1q_f32(oh + 8), wh, f2));
                vst1q_f32(oh + 12, vfmaq_f32(vld1q_f32(oh + 12), wh, f3));
            }
        }
    }
}

// Accumulate P*V for 8 Q heads from 1 shared FP16 V vector.
static inline void accum_v_fp16_8heads(const uint16_t *__restrict__ vp, int head_dim,
                                       const float w8[8], float out[8][512]) {
    float max_w = 0.0f;
    for (int h = 0; h < 8; ++h) if (w8[h] > max_w) max_w = w8[h];
    if (max_w == 0.0f) return;

    for (int d = 0; d < head_dim; d += 16) {
        float16x8_t v0 = vreinterpretq_f16_u16(vld1q_u16(vp + d));
        float16x8_t v1 = vreinterpretq_f16_u16(vld1q_u16(vp + d + 8));
        float32x4_t f0 = vcvt_f32_f16(vget_low_f16(v0));
        float32x4_t f1 = vcvt_f32_f16(vget_high_f16(v0));
        float32x4_t f2 = vcvt_f32_f16(vget_low_f16(v1));
        float32x4_t f3 = vcvt_f32_f16(vget_high_f16(v1));
        for (int h = 0; h < 8; ++h) {
            if (w8[h] == 0.0f) continue;
            float32x4_t wh = vdupq_n_f32(w8[h]);
            float *oh = out[h] + d;
            vst1q_f32(oh + 0, vfmaq_f32(vld1q_f32(oh + 0), wh, f0));
            vst1q_f32(oh + 4, vfmaq_f32(vld1q_f32(oh + 4), wh, f1));
            vst1q_f32(oh + 8, vfmaq_f32(vld1q_f32(oh + 8), wh, f2));
            vst1q_f32(oh + 12, vfmaq_f32(vld1q_f32(oh + 12), wh, f3));
        }
    }
}

struct alignas(64) AttnPartial {
    float max_s[8];
    float sum_e[8];
    alignas(64) float out[8][512];
};

static inline void init_partial(AttnPartial &p, int head_dim) {
    for (int h = 0; h < 8; ++h) {
        p.max_s[h] = -std::numeric_limits<float>::infinity();
        p.sum_e[h] = 0.0f;
        std::memset(p.out[h], 0, size_t(head_dim) * sizeof(float));
    }
}

static inline void rescale_head(float *oh, int head_dim, float alpha) {
    float32x4_t va = vdupq_n_f32(alpha);
    for (int d = 0; d < head_dim; d += 4) {
        vst1q_f32(oh + d, vmulq_f32(vld1q_f32(oh + d), va));
    }
}

static inline void merge_partials(const AttnPartial *parts, int nt,
                                  int head_dim, float *attn_out) {
    float scales[16]{};
    for (int h = 0; h < 8; ++h) {
        float gmax = -std::numeric_limits<float>::infinity();
        for (int t = 0; t < nt; ++t) {
            if (parts[t].sum_e[h] > 0.0f && parts[t].max_s[h] > gmax) {
                gmax = parts[t].max_s[h];
            }
        }
        float gsum = 0.0f;
        for (int t = 0; t < nt; ++t) {
            if (parts[t].sum_e[h] > 0.0f) {
                float a = std::exp(parts[t].max_s[h] - gmax);
                scales[t] = a;
                gsum += parts[t].sum_e[h] * a;
            } else {
                scales[t] = 0.0f;
            }
        }
        const float inv_gsum = (gsum > 0.0f) ? (1.0f / gsum) : 0.0f;
        float *oh = attn_out + size_t(h) * size_t(head_dim);
        std::memset(oh, 0, size_t(head_dim) * sizeof(float));
        for (int t = 0; t < nt; ++t) {
            if (scales[t] == 0.0f) continue;
            float32x4_t ws = vdupq_n_f32(scales[t] * inv_gsum);
            const float *src = parts[t].out[h];
            for (int d = 0; d < head_dim; d += 4) {
                vst1q_f32(oh + d, vfmaq_f32(vld1q_f32(oh + d), ws, vld1q_f32(src + d)));
            }
        }
    }
}

// Register-clean 2-head local FP16 attention (zero stack spills on Cortex-A53, 1x KV load for 2 heads).
static inline void run_local_2heads_m1(const Session &sess, int kv_source, int head_dim,
                                       int start, int len, const float *q, float *attn_out, int h0) {
    const float *qh0 = q + size_t(h0) * size_t(head_dim);
    const float *qh1 = q + size_t(h0 + 1) * size_t(head_dim);
    float sc0[512], sc1[512];
    float mx0 = -std::numeric_limits<float>::infinity();
    float mx1 = -std::numeric_limits<float>::infinity();
    for (int i = 0; i < len; ++i) {
        const uint16_t *kp = sess.k_fp16_ptr(kv_source, start + i);
        if (i + 2 < len) __builtin_prefetch(sess.k_fp16_ptr(kv_source, start + i + 2), 0, 0);
        float32x4_t a0 = vdupq_n_f32(0.0f), a1 = vdupq_n_f32(0.0f);
        float32x4_t b0 = vdupq_n_f32(0.0f), b1 = vdupq_n_f32(0.0f);
        for (int d = 0; d < head_dim; d += 8) {
            float16x8_t kh = vreinterpretq_f16_u16(vld1q_u16(kp + d));
            float32x4_t kl = vcvt_f32_f16(vget_low_f16(kh));
            float32x4_t k2 = vcvt_f32_f16(vget_high_f16(kh));
            a0 = vfmaq_f32(a0, vld1q_f32(qh0 + d), kl);
            b0 = vfmaq_f32(b0, vld1q_f32(qh1 + d), kl);
            a1 = vfmaq_f32(a1, vld1q_f32(qh0 + d + 4), k2);
            b1 = vfmaq_f32(b1, vld1q_f32(qh1 + d + 4), k2);
        }
        float d0 = vaddvq_f32(vaddq_f32(a0, a1));
        float d1 = vaddvq_f32(vaddq_f32(b0, b1));
        sc0[i] = d0; sc1[i] = d1;
        if (d0 > mx0) mx0 = d0;
        if (d1 > mx1) mx1 = d1;
    }
    float se0 = 0.0f, se1 = 0.0f;
    for (int i = 0; i < len; ++i) {
        float e0 = std::exp(sc0[i] - mx0); sc0[i] = e0; se0 += e0;
        float e1 = std::exp(sc1[i] - mx1); sc1[i] = e1; se1 += e1;
    }
    const float inv0 = 1.0f / se0, inv1 = 1.0f / se1;
    float *oh0 = attn_out + size_t(h0) * size_t(head_dim);
    float *oh1 = attn_out + size_t(h0 + 1) * size_t(head_dim);
    std::memset(oh0, 0, size_t(head_dim) * sizeof(float));
    std::memset(oh1, 0, size_t(head_dim) * sizeof(float));
    for (int i = 0; i < len; ++i) {
        const uint16_t *vp = sess.v_fp16_ptr(kv_source, start + i);
        if (i + 2 < len) __builtin_prefetch(sess.v_fp16_ptr(kv_source, start + i + 2), 0, 0);
        float32x4_t w0 = vdupq_n_f32(sc0[i] * inv0);
        float32x4_t w1 = vdupq_n_f32(sc1[i] * inv1);
        for (int d = 0; d < head_dim; d += 8) {
            float16x8_t vh = vreinterpretq_f16_u16(vld1q_u16(vp + d));
            float32x4_t vl = vcvt_f32_f16(vget_low_f16(vh));
            float32x4_t v2 = vcvt_f32_f16(vget_high_f16(vh));
            vst1q_f32(oh0 + d, vfmaq_f32(vld1q_f32(oh0 + d), w0, vl));
            vst1q_f32(oh1 + d, vfmaq_f32(vld1q_f32(oh1 + d), w1, vl));
            vst1q_f32(oh0 + d + 4, vfmaq_f32(vld1q_f32(oh0 + d + 4), w0, v2));
            vst1q_f32(oh1 + d + 4, vfmaq_f32(vld1q_f32(oh1 + d + 4), w1, v2));
        }
    }
}

// Register-clean 2-head x 2-pos local FP16 attention (1x KV load serves 4 queries, bit-exact to M=1).
static inline void run_local_2heads_m2(const Session &sess, int kv_source, int head_dim,
                                       int start0, int start1, int pos0, int pos1,
                                       const float *q0, const float *q1,
                                       float *out0, float *out1, int h0) {
    const int len0 = pos0 - start0 + 1;
    const int len1 = pos1 - start1 + 1;
    const int off0 = start1 - start0;
    const int shared = pos0 - start1 + 1;
    const float *q0a = q0 + size_t(h0) * size_t(head_dim);
    const float *q0b = q0 + size_t(h0 + 1) * size_t(head_dim);
    const float *q1a = q1 + size_t(h0) * size_t(head_dim);
    const float *q1b = q1 + size_t(h0 + 1) * size_t(head_dim);
    float s0a[512], s0b[512], s1a[512], s1b[512];
    float m0a = -std::numeric_limits<float>::infinity(), m0b = -std::numeric_limits<float>::infinity();
    float m1a = -std::numeric_limits<float>::infinity(), m1b = -std::numeric_limits<float>::infinity();

    auto dot2 = [&](const uint16_t *kp, const float *qa, const float *qb, float &da, float &db) {
        float32x4_t a0 = vdupq_n_f32(0.0f), a1 = vdupq_n_f32(0.0f);
        float32x4_t b0 = vdupq_n_f32(0.0f), b1 = vdupq_n_f32(0.0f);
        for (int d = 0; d < head_dim; d += 8) {
            float16x8_t kh = vreinterpretq_f16_u16(vld1q_u16(kp + d));
            float32x4_t kl = vcvt_f32_f16(vget_low_f16(kh)), k2 = vcvt_f32_f16(vget_high_f16(kh));
            a0 = vfmaq_f32(a0, vld1q_f32(qa + d), kl); b0 = vfmaq_f32(b0, vld1q_f32(qb + d), kl);
            a1 = vfmaq_f32(a1, vld1q_f32(qa + d + 4), k2); b1 = vfmaq_f32(b1, vld1q_f32(qb + d + 4), k2);
        }
        da = vaddvq_f32(vaddq_f32(a0, a1));
        db = vaddvq_f32(vaddq_f32(b0, b1));
    };

    if (start0 < start1) {
        dot2(sess.k_fp16_ptr(kv_source, start0), q0a, q0b, s0a[0], s0b[0]);
        m0a = s0a[0]; m0b = s0b[0];
    }
    for (int i = 0; i < shared; ++i) {
        const uint16_t *kp = sess.k_fp16_ptr(kv_source, start1 + i);
        if (i + 2 < shared) __builtin_prefetch(sess.k_fp16_ptr(kv_source, start1 + i + 2), 0, 0);
        float32x4_t a0 = vdupq_n_f32(0.0f), a1 = vdupq_n_f32(0.0f);
        float32x4_t b0 = vdupq_n_f32(0.0f), b1 = vdupq_n_f32(0.0f);
        float32x4_t c0 = vdupq_n_f32(0.0f), c1 = vdupq_n_f32(0.0f);
        float32x4_t d0v = vdupq_n_f32(0.0f), d1v = vdupq_n_f32(0.0f);
        for (int d = 0; d < head_dim; d += 8) {
            float16x8_t kh = vreinterpretq_f16_u16(vld1q_u16(kp + d));
            float32x4_t kl = vcvt_f32_f16(vget_low_f16(kh)), k2 = vcvt_f32_f16(vget_high_f16(kh));
            a0 = vfmaq_f32(a0, vld1q_f32(q0a + d), kl); b0 = vfmaq_f32(b0, vld1q_f32(q0b + d), kl);
            c0 = vfmaq_f32(c0, vld1q_f32(q1a + d), kl); d0v = vfmaq_f32(d0v, vld1q_f32(q1b + d), kl);
            a1 = vfmaq_f32(a1, vld1q_f32(q0a + d + 4), k2); b1 = vfmaq_f32(b1, vld1q_f32(q0b + d + 4), k2);
            c1 = vfmaq_f32(c1, vld1q_f32(q1a + d + 4), k2); d1v = vfmaq_f32(d1v, vld1q_f32(q1b + d + 4), k2);
        }
        float v0a = vaddvq_f32(vaddq_f32(a0, a1)), v0b = vaddvq_f32(vaddq_f32(b0, b1));
        float v1a = vaddvq_f32(vaddq_f32(c0, c1)), v1b = vaddvq_f32(vaddq_f32(d0v, d1v));
        s0a[off0 + i] = v0a; s0b[off0 + i] = v0b; s1a[i] = v1a; s1b[i] = v1b;
        if (v0a > m0a) m0a = v0a;
        if (v0b > m0b) m0b = v0b;
        if (v1a > m1a) m1a = v1a;
        if (v1b > m1b) m1b = v1b;
    }
    {
        dot2(sess.k_fp16_ptr(kv_source, pos1), q1a, q1b, s1a[len1 - 1], s1b[len1 - 1]);
        if (s1a[len1 - 1] > m1a) m1a = s1a[len1 - 1];
        if (s1b[len1 - 1] > m1b) m1b = s1b[len1 - 1];
    }

    float se0a = 0.0f, se0b = 0.0f, se1a = 0.0f, se1b = 0.0f;
    for (int i = 0; i < len0; ++i) {
        s0a[i] = std::exp(s0a[i] - m0a); se0a += s0a[i];
        s0b[i] = std::exp(s0b[i] - m0b); se0b += s0b[i];
    }
    for (int i = 0; i < len1; ++i) {
        s1a[i] = std::exp(s1a[i] - m1a); se1a += s1a[i];
        s1b[i] = std::exp(s1b[i] - m1b); se1b += s1b[i];
    }
    const float i0a = 1.0f / se0a, i0b = 1.0f / se0b, i1a = 1.0f / se1a, i1b = 1.0f / se1b;
    float *o0a = out0 + size_t(h0) * size_t(head_dim), *o0b = out0 + size_t(h0 + 1) * size_t(head_dim);
    float *o1a = out1 + size_t(h0) * size_t(head_dim), *o1b = out1 + size_t(h0 + 1) * size_t(head_dim);
    std::memset(o0a, 0, size_t(head_dim) * sizeof(float)); std::memset(o0b, 0, size_t(head_dim) * sizeof(float));
    std::memset(o1a, 0, size_t(head_dim) * sizeof(float)); std::memset(o1b, 0, size_t(head_dim) * sizeof(float));

    auto acc2 = [&](const uint16_t *vp, float wa, float wb, float *oa, float *ob) {
        float32x4_t va = vdupq_n_f32(wa), vb = vdupq_n_f32(wb);
        for (int d = 0; d < head_dim; d += 8) {
            float16x8_t vh = vreinterpretq_f16_u16(vld1q_u16(vp + d));
            float32x4_t vl = vcvt_f32_f16(vget_low_f16(vh)), v2 = vcvt_f32_f16(vget_high_f16(vh));
            vst1q_f32(oa + d, vfmaq_f32(vld1q_f32(oa + d), va, vl));
            vst1q_f32(ob + d, vfmaq_f32(vld1q_f32(ob + d), vb, vl));
            vst1q_f32(oa + d + 4, vfmaq_f32(vld1q_f32(oa + d + 4), va, v2));
            vst1q_f32(ob + d + 4, vfmaq_f32(vld1q_f32(ob + d + 4), vb, v2));
        }
    };
    if (start0 < start1) acc2(sess.v_fp16_ptr(kv_source, start0), s0a[0] * i0a, s0b[0] * i0b, o0a, o0b);
    for (int i = 0; i < shared; ++i) {
        const uint16_t *vp = sess.v_fp16_ptr(kv_source, start1 + i);
        if (i + 2 < shared) __builtin_prefetch(sess.v_fp16_ptr(kv_source, start1 + i + 2), 0, 0);
        float32x4_t w0a = vdupq_n_f32(s0a[off0 + i] * i0a), w0b = vdupq_n_f32(s0b[off0 + i] * i0b);
        float32x4_t w1a = vdupq_n_f32(s1a[i] * i1a), w1b = vdupq_n_f32(s1b[i] * i1b);
        for (int d = 0; d < head_dim; d += 8) {
            float16x8_t vh = vreinterpretq_f16_u16(vld1q_u16(vp + d));
            float32x4_t vl = vcvt_f32_f16(vget_low_f16(vh)), v2 = vcvt_f32_f16(vget_high_f16(vh));
            vst1q_f32(o0a + d, vfmaq_f32(vld1q_f32(o0a + d), w0a, vl));
            vst1q_f32(o0b + d, vfmaq_f32(vld1q_f32(o0b + d), w0b, vl));
            vst1q_f32(o1a + d, vfmaq_f32(vld1q_f32(o1a + d), w1a, vl));
            vst1q_f32(o1b + d, vfmaq_f32(vld1q_f32(o1b + d), w1b, vl));
            vst1q_f32(o0a + d + 4, vfmaq_f32(vld1q_f32(o0a + d + 4), w0a, v2));
            vst1q_f32(o0b + d + 4, vfmaq_f32(vld1q_f32(o0b + d + 4), w0b, v2));
            vst1q_f32(o1a + d + 4, vfmaq_f32(vld1q_f32(o1a + d + 4), w1a, v2));
            vst1q_f32(o1b + d + 4, vfmaq_f32(vld1q_f32(o1b + d + 4), w1b, v2));
        }
    }
    acc2(sess.v_fp16_ptr(kv_source, pos1), s1a[len1 - 1] * i1a, s1b[len1 - 1] * i1b, o1a, o1b);
}

}  // namespace

void attention_single_pos(const Session &sess, int kv_source, bool is_global,
                          int head_dim, int abs_pos,
                          const float *q, float *attn_out, ThreadPool &pool) {
    const int start = is_global ? 0 : std::max(0, abs_pos - 511);
    const int len = abs_pos - start + 1;
    const KvPrecision prec = sess.kv_precision();

    // FP32 KV reference path (used only by M3 quality eval)
    if (prec == KvPrecision::FP32) {
        auto run_head = [&](int h, float *scores) {
            const float *qh = q + size_t(h) * size_t(head_dim);
            float max_s = -std::numeric_limits<float>::infinity();
            float dummy[1];
            for (int i = 0; i < len; ++i) {
                const float *kp = sess.read_k_f32(kv_source, start + i, dummy);
                float32x4_t a0 = vdupq_n_f32(0.0f), a1 = vdupq_n_f32(0.0f);
                for (int d = 0; d < head_dim; d += 8) {
                    a0 = vfmaq_f32(a0, vld1q_f32(qh + d), vld1q_f32(kp + d));
                    a1 = vfmaq_f32(a1, vld1q_f32(qh + d + 4), vld1q_f32(kp + d + 4));
                }
                float dot = vaddvq_f32(vaddq_f32(a0, a1));
                scores[i] = dot;
                if (dot > max_s) max_s = dot;
            }
            float sum_exp = 0.0f;
            for (int i = 0; i < len; ++i) { float e = std::exp(scores[i] - max_s); scores[i] = e; sum_exp += e; }
            const float inv_sum = 1.0f / sum_exp;
            float *oh = attn_out + size_t(h) * size_t(head_dim);
            std::memset(oh, 0, size_t(head_dim) * sizeof(float));
            for (int i = 0; i < len; ++i) {
                float32x4_t wp = vdupq_n_f32(scores[i] * inv_sum);
                const float *vp = sess.read_v_f32(kv_source, start + i, dummy);
                for (int d = 0; d < head_dim; d += 8) {
                    vst1q_f32(oh + d, vfmaq_f32(vld1q_f32(oh + d), wp, vld1q_f32(vp + d)));
                    vst1q_f32(oh + d + 4, vfmaq_f32(vld1q_f32(oh + d + 4), wp, vld1q_f32(vp + d + 4)));
                }
            }
        };
        std::vector<float> sp(static_cast<size_t>(len));
        for (int h = 0; h < 8; ++h) run_head(h, sp.data());
        return;
    }

    const bool use_q8 = sess.layer_is_q8(kv_source);
    Q8Query8Heads qq{};
    if (use_q8) quantize_q_8heads(q, head_dim, qq);

    // Deterministic fixed-256-token block Flash-Decoding:
    // - Local layers (len <= 512, always FP16): exact linear pass per head-group so M=1 == M=2 bit-exact!
    // - Global layers (start == 0, up to 32K): fixed 256-token blocks [b*256 .. min((b+1)*256, len))
    //   computed in parallel across threads and merged in deterministic block order 0..B-1 ->
    //   100% bit-exact M=1 == M=2 == M=3 at EVERY position 0..32768!
    constexpr int kTile = 256;

    if (!is_global) {
        if (len < 32 || pool.num_threads() == 1) {
            for (int h = 0; h < 8; h += 2) {
                run_local_2heads_m1(sess, kv_source, head_dim, start, len, q, attn_out, h);
            }
        } else {
            pool.parallel_for([&](int tid, int nt) {
                const int p0 = 4 * tid / nt;
                const int p1 = 4 * (tid + 1) / nt;
                for (int p = p0; p < p1; ++p) {
                    run_local_2heads_m1(sess, kv_source, head_dim, start, len, q, attn_out, p * 2);
                }
            });
        }
        return;
    }

    // Global layers (start == 0, up to 32K, FP16 or Q8_0):
    // Zero-heap-alloc split-K online softmax across <= 4 thread partials (64 KiB total, 1x DRAM read!).
    auto accum_tile = [&](int b_begin, int b_end, AttnPartial &part) {
        const int tlen = b_end - b_begin;
        if (tlen <= 0) return;
        alignas(64) float sc[kTile][8];
        float tmax[8];
        for (int h = 0; h < 8; ++h) tmax[h] = -std::numeric_limits<float>::infinity();
        for (int ti = 0; ti < tlen; ++ti) {
            const int pos = b_begin + ti;
            if (use_q8) {
                if (ti + 2 < tlen) __builtin_prefetch(sess.k_q8_ptr(kv_source, pos + 2), 0, 0);
                dot_q8_8heads(qq, sess.k_q8_ptr(kv_source, pos), sess.k_q8_scales(kv_source, pos),
                              head_dim, sc[ti]);
            } else {
                if (ti + 2 < tlen) __builtin_prefetch(sess.k_fp16_ptr(kv_source, pos + 2), 0, 0);
                dot_fp16_8heads(q, sess.k_fp16_ptr(kv_source, pos), head_dim, sc[ti]);
            }
            for (int h = 0; h < 8; ++h) if (sc[ti][h] > tmax[h]) tmax[h] = sc[ti][h];
        }
        for (int h = 0; h < 8; ++h) {
            if (tmax[h] > part.max_s[h]) {
                if (part.sum_e[h] > 0.0f) {
                    float a = std::exp(part.max_s[h] - tmax[h]);
                    part.sum_e[h] *= a;
                    rescale_head(part.out[h], head_dim, a);
                }
                part.max_s[h] = tmax[h];
            }
        }
        for (int ti = 0; ti < tlen; ++ti) {
            for (int h = 0; h < 8; ++h) {
                float e = std::exp(sc[ti][h] - part.max_s[h]);
                sc[ti][h] = e;
                part.sum_e[h] += e;
            }
        }
        for (int ti = 0; ti < tlen; ++ti) {
            const int pos = b_begin + ti;
            if (use_q8) {
                if (ti + 2 < tlen) __builtin_prefetch(sess.v_q8_ptr(kv_source, pos + 2), 0, 0);
                accum_v_q8_8heads(sess.v_q8_ptr(kv_source, pos), sess.v_q8_scales(kv_source, pos),
                                  head_dim, sc[ti], part.out);
            } else {
                if (ti + 2 < tlen) __builtin_prefetch(sess.v_fp16_ptr(kv_source, pos + 2), 0, 0);
                accum_v_fp16_8heads(sess.v_fp16_ptr(kv_source, pos), head_dim, sc[ti], part.out);
            }
        }
    };

    const int n_blks = (len + kTile - 1) / kTile;
    const int nt = std::min(pool.num_threads(), 16);
    if (n_blks == 1 || nt == 1) {
        AttnPartial part;
        init_partial(part, head_dim);
        for (int b = 0; b < n_blks; ++b) accum_tile(b * kTile, std::min(len, (b + 1) * kTile), part);
        merge_partials(&part, 1, head_dim, attn_out);
    } else {
        const int active = std::min(nt, n_blks);
        AttnPartial parts[16];
        pool.parallel_for([&](int tid, int n_t) {
            const int b0 = n_blks * tid / n_t;
            const int b1 = n_blks * (tid + 1) / n_t;
            init_partial(parts[tid], head_dim);
            for (int b = b0; b < b1; ++b) {
                accum_tile(b * kTile, std::min(len, (b + 1) * kTile), parts[tid]);
            }
        });
        merge_partials(parts, nt, head_dim, attn_out);
        (void)active;
    }
}

void attention_pair_pos(const Session &sess, int kv_source, bool is_global,
                        int head_dim, int abs_pos0,
                        const float *q0, const float *q1,
                        float *out0, float *out1, ThreadPool &pool) {
    const int pos0 = abs_pos0;
    const int pos1 = abs_pos0 + 1;
    const int start0 = is_global ? 0 : std::max(0, pos0 - 511);
    const int start1 = is_global ? 0 : std::max(0, pos1 - 511);
    const KvPrecision prec = sess.kv_precision();

    if (prec == KvPrecision::FP32) {
        attention_single_pos(sess, kv_source, is_global, head_dim, pos0, q0, out0, pool);
        attention_single_pos(sess, kv_source, is_global, head_dim, pos1, q1, out1, pool);
        return;
    }

    if (!is_global) {
        const int len1 = pos1 - start1 + 1;
        if (len1 < 24 || pool.num_threads() == 1) {
            for (int h = 0; h < 8; h += 2) {
                run_local_2heads_m2(sess, kv_source, head_dim, start0, start1, pos0, pos1,
                                    q0, q1, out0, out1, h);
            }
        } else {
            pool.parallel_for([&](int tid, int nt) {
                const int p0 = 4 * tid / nt;
                const int p1 = 4 * (tid + 1) / nt;
                for (int p = p0; p < p1; ++p) {
                    run_local_2heads_m2(sess, kv_source, head_dim, start0, start1, pos0, pos1,
                                        q0, q1, out0, out1, p * 2);
                }
            });
        }
        return;
    }

    // Global layers (start == 0, up to 32K, FP16 or Q8_0):
    // Zero-heap-alloc split-K online softmax across <= 4 thread partials (128 KiB total).
    // Uses exact same per-thread block range as attention_single_pos(pos0) so pos0 is bit-exact!
    const bool use_q8 = sess.layer_is_q8(kv_source);
    Q8Query8Heads qq0{}, qq1{};
    if (use_q8) {
        quantize_q_8heads(q0, head_dim, qq0);
        quantize_q_8heads(q1, head_dim, qq1);
    }

    const int len0 = pos0 + 1;
    const int len1 = pos1 + 1;
    constexpr int kTile = 256;
    const int n_blks0 = (len0 + kTile - 1) / kTile;
    const int n_blks1 = (len1 + kTile - 1) / kTile;

    auto accum_tile_pair = [&](int b, AttnPartial &p0, AttnPartial &p1) {
        const int b_begin = b * kTile;
        const int b_end0 = std::min(len0, b_begin + kTile);
        const int b_end1 = std::min(len1, b_begin + kTile);
        const int tlen1 = b_end1 - b_begin;
        const int tlen0 = std::max(0, b_end0 - b_begin);
        if (tlen1 <= 0) return;

        alignas(64) float sc0[kTile][8];
        alignas(64) float sc1[kTile][8];
        float tm0[8], tm1[8];
        for (int h = 0; h < 8; ++h) {
            tm0[h] = -std::numeric_limits<float>::infinity();
            tm1[h] = -std::numeric_limits<float>::infinity();
        }
        for (int ti = 0; ti < tlen1; ++ti) {
            const int pos = b_begin + ti;
            if (use_q8) {
                const int8_t *k8 = sess.k_q8_ptr(kv_source, pos);
                const float *ks = sess.k_q8_scales(kv_source, pos);
                if (ti + 2 < tlen1) __builtin_prefetch(sess.k_q8_ptr(kv_source, pos + 2), 0, 0);
                if (ti < tlen0) {
                    dot_q8_8heads(qq0, k8, ks, head_dim, sc0[ti]);
                    for (int h = 0; h < 8; ++h) if (sc0[ti][h] > tm0[h]) tm0[h] = sc0[ti][h];
                }
                dot_q8_8heads(qq1, k8, ks, head_dim, sc1[ti]);
                for (int h = 0; h < 8; ++h) if (sc1[ti][h] > tm1[h]) tm1[h] = sc1[ti][h];
            } else {
                const uint16_t *kp = sess.k_fp16_ptr(kv_source, pos);
                if (ti + 2 < tlen1) __builtin_prefetch(sess.k_fp16_ptr(kv_source, pos + 2), 0, 0);
                if (ti < tlen0) {
                    dot_fp16_8heads(q0, kp, head_dim, sc0[ti]);
                    for (int h = 0; h < 8; ++h) if (sc0[ti][h] > tm0[h]) tm0[h] = sc0[ti][h];
                }
                dot_fp16_8heads(q1, kp, head_dim, sc1[ti]);
                for (int h = 0; h < 8; ++h) if (sc1[ti][h] > tm1[h]) tm1[h] = sc1[ti][h];
            }
        }
        if (tlen0 > 0) {
            for (int h = 0; h < 8; ++h) {
                if (tm0[h] > p0.max_s[h]) {
                    if (p0.sum_e[h] > 0.0f) {
                        float a = std::exp(p0.max_s[h] - tm0[h]);
                        p0.sum_e[h] *= a;
                        rescale_head(p0.out[h], head_dim, a);
                    }
                    p0.max_s[h] = tm0[h];
                }
            }
        }
        for (int h = 0; h < 8; ++h) {
            if (tm1[h] > p1.max_s[h]) {
                if (p1.sum_e[h] > 0.0f) {
                    float a = std::exp(p1.max_s[h] - tm1[h]);
                    p1.sum_e[h] *= a;
                    rescale_head(p1.out[h], head_dim, a);
                }
                p1.max_s[h] = tm1[h];
            }
        }
        for (int ti = 0; ti < tlen1; ++ti) {
            if (ti < tlen0) {
                for (int h = 0; h < 8; ++h) { float e = std::exp(sc0[ti][h] - p0.max_s[h]); sc0[ti][h] = e; p0.sum_e[h] += e; }
            }
            for (int h = 0; h < 8; ++h) { float e = std::exp(sc1[ti][h] - p1.max_s[h]); sc1[ti][h] = e; p1.sum_e[h] += e; }
        }
        for (int ti = 0; ti < tlen1; ++ti) {
            const int pos = b_begin + ti;
            if (use_q8) {
                const int8_t *v8 = sess.v_q8_ptr(kv_source, pos);
                const float *vs = sess.v_q8_scales(kv_source, pos);
                if (ti + 2 < tlen1) __builtin_prefetch(sess.v_q8_ptr(kv_source, pos + 2), 0, 0);
                if (ti < tlen0) accum_v_q8_8heads(v8, vs, head_dim, sc0[ti], p0.out);
                accum_v_q8_8heads(v8, vs, head_dim, sc1[ti], p1.out);
            } else {
                const uint16_t *vp = sess.v_fp16_ptr(kv_source, pos);
                if (ti + 2 < tlen1) __builtin_prefetch(sess.v_fp16_ptr(kv_source, pos + 2), 0, 0);
                if (ti < tlen0) accum_v_fp16_8heads(vp, head_dim, sc0[ti], p0.out);
                accum_v_fp16_8heads(vp, head_dim, sc1[ti], p1.out);
            }
        }
    };

    const int nt = std::min(pool.num_threads(), 16);
    if (n_blks1 == 1 || nt == 1) {
        AttnPartial p0, p1;
        init_partial(p0, head_dim);
        init_partial(p1, head_dim);
        for (int b = 0; b < n_blks1; ++b) accum_tile_pair(b, p0, p1);
        merge_partials(&p0, 1, head_dim, out0);
        merge_partials(&p1, 1, head_dim, out1);
    } else {
        AttnPartial parts0[16], parts1[16];
        pool.parallel_for([&](int tid, int n_t) {
            const int b0 = n_blks0 * tid / n_t;
            const int b1 = n_blks0 * (tid + 1) / n_t;
            init_partial(parts0[tid], head_dim);
            init_partial(parts1[tid], head_dim);
            for (int b = b0; b < b1; ++b) accum_tile_pair(b, parts0[tid], parts1[tid]);
            // If pos1 just opened a new 256-token block beyond n_blks0, assign that 1-token block to the last thread
            if (tid == n_t - 1 && n_blks1 > n_blks0) {
                accum_tile_pair(n_blks0, parts0[tid], parts1[tid]);
            }
        });
        merge_partials(parts0, nt, head_dim, out0);
        merge_partials(parts1, nt, head_dim, out1);
    }
}

}  // namespace e2b::neon
