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

            int32x4_t q0 = vpaddlq_s16(p0);
            int32x4_t q1 = vpaddlq_s16(p1);
            int32x4_t q2 = vpaddlq_s16(p2);
            int32x4_t q3 = vpaddlq_s16(p3);
            int32x4_t sum = vpaddq_s32(vpaddq_s32(q0, q1), vpaddq_s32(q2, q3));
            sum = vsubq_s32(sum, vdupq_n_s32(x0[b].sum8));
            float32x4_t sc = vmulq_n_f32(d, x0[b].scale);
            acc[0] = vfmaq_f32(acc[0], vcvtq_f32_s32(sum), sc);
        }
        out[0] = acc[0];
        return;
    }

    if constexpr (M == 2) {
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
                int32x4_t sum = vpaddq_s32(vpaddq_s32(vpaddlq_s16(p0), vpaddlq_s16(p1)),
                                           vpaddq_s32(vpaddlq_s16(p2), vpaddlq_s16(p3)));
                sum = vsubq_s32(sum, vdupq_n_s32(xb.sum8));
                a = vfmaq_f32(a, vcvtq_f32_s32(sum), vmulq_n_f32(d, xb.scale));
            };
            run_pos(x0[b], acc[0]);
            run_pos(x1[b], acc[1]);
        }
        out[0] = acc[0];
        out[1] = acc[1];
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

    if constexpr (M == 2) {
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
            }
        }
        out[0] = acc[0];
        out[1] = acc[1];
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

void attention_single_pos(const Session &sess, int kv_source, bool is_global,
                          int head_dim, int abs_pos,
                          const float *q, float *attn_out, ThreadPool &pool) {
    const int start = is_global ? 0 : std::max(0, abs_pos - 511);
    const int len = abs_pos - start + 1;
    const bool fp16_kv = (sess.kv_precision() == KvPrecision::FP16);

    auto run_head = [&](int h, float *scores) {
        const float *qh = q + size_t(h) * size_t(head_dim);
        float max_s = -std::numeric_limits<float>::infinity();
        if (fp16_kv) {
            for (int i = 0; i < len; ++i) {
                const uint16_t *kp = sess.k_fp16_ptr(kv_source, start + i);
                float32x4_t a0 = vdupq_n_f32(0.0f);
                float32x4_t a1 = vdupq_n_f32(0.0f);
                for (int d = 0; d < head_dim; d += 8) {
                    float16x8_t kh = vreinterpretq_f16_u16(vld1q_u16(kp + d));
                    a0 = vfmaq_f32(a0, vld1q_f32(qh + d), vcvt_f32_f16(vget_low_f16(kh)));
                    a1 = vfmaq_f32(a1, vld1q_f32(qh + d + 4), vcvt_f32_f16(vget_high_f16(kh)));
                }
                float dot = vaddvq_f32(vaddq_f32(a0, a1));
                scores[i] = dot;
                if (dot > max_s) max_s = dot;
            }
        } else {
            float dummy[1];
            for (int i = 0; i < len; ++i) {
                const float *kp = sess.read_k_f32(kv_source, start + i, dummy);
                float32x4_t a0 = vdupq_n_f32(0.0f);
                float32x4_t a1 = vdupq_n_f32(0.0f);
                for (int d = 0; d < head_dim; d += 8) {
                    a0 = vfmaq_f32(a0, vld1q_f32(qh + d), vld1q_f32(kp + d));
                    a1 = vfmaq_f32(a1, vld1q_f32(qh + d + 4), vld1q_f32(kp + d + 4));
                }
                float dot = vaddvq_f32(vaddq_f32(a0, a1));
                scores[i] = dot;
                if (dot > max_s) max_s = dot;
            }
        }

        float sum_exp = 0.0f;
        for (int i = 0; i < len; ++i) {
            float e = std::exp(scores[i] - max_s);
            scores[i] = e;
            sum_exp += e;
        }
        const float inv_sum = 1.0f / sum_exp;
        float *oh = attn_out + size_t(h) * size_t(head_dim);
        std::memset(oh, 0, size_t(head_dim) * sizeof(float));

        if (fp16_kv) {
            for (int i = 0; i < len; ++i) {
                float32x4_t wp = vdupq_n_f32(scores[i] * inv_sum);
                const uint16_t *vp = sess.v_fp16_ptr(kv_source, start + i);
                for (int d = 0; d < head_dim; d += 8) {
                    float16x8_t vh = vreinterpretq_f16_u16(vld1q_u16(vp + d));
                    float32x4_t o0 = vfmaq_f32(vld1q_f32(oh + d), wp, vcvt_f32_f16(vget_low_f16(vh)));
                    float32x4_t o1 = vfmaq_f32(vld1q_f32(oh + d + 4), wp, vcvt_f32_f16(vget_high_f16(vh)));
                    vst1q_f32(oh + d, o0);
                    vst1q_f32(oh + d + 4, o1);
                }
            }
        } else {
            float dummy[1];
            for (int i = 0; i < len; ++i) {
                float32x4_t wp = vdupq_n_f32(scores[i] * inv_sum);
                const float *vp = sess.read_v_f32(kv_source, start + i, dummy);
                for (int d = 0; d < head_dim; d += 8) {
                    vst1q_f32(oh + d, vfmaq_f32(vld1q_f32(oh + d), wp, vld1q_f32(vp + d)));
                    vst1q_f32(oh + d + 4, vfmaq_f32(vld1q_f32(oh + d + 4), wp, vld1q_f32(vp + d + 4)));
                }
            }
        }
    };

    if (len < 32 || pool.num_threads() == 1) {
        float scores[4096];
        std::vector<float> heap_scores;
        float *sp = (len <= 4096) ? scores : (heap_scores.resize(size_t(len)), heap_scores.data());
        for (int h = 0; h < 8; ++h) run_head(h, sp);
    } else {
        pool.parallel_for([&](int tid, int nt) {
            float scores[4096];
            std::vector<float> heap_scores;
            float *sp = (len <= 4096) ? scores : (heap_scores.resize(size_t(len)), heap_scores.data());
            int h0 = 8 * tid / nt;
            int h1 = 8 * (tid + 1) / nt;
            for (int h = h0; h < h1; ++h) run_head(h, sp);
        });
    }
}

}  // namespace e2b::neon
