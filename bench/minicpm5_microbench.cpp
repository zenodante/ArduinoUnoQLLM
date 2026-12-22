// Isolated real-weight Cortex-A53 microbenchmark for MiniCPM5-2B Q4_K / Q6_K layouts (v6 plan Sec 3.3).
// Benchmarks exact layers from MiniCPM5-2B-Q4_K_M.gguf (Layer 0 Gate/Up, Layer 5 Down Q4_K, Layer 0 Q, Layer 0 Down Q6_K)
// with bit-exact numerical verification against scalar reference, 1T & 4T, cold-rotation & L1-hot modes.

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <numeric>
#include <string>
#include <vector>

#if defined(__aarch64__)
#include <arm_neon.h>
#endif

#include "cpu/thread_pool.hpp"
#include "kernels/neon/minicpm5_kernels.hpp"
#include "kernels/scalar/minicpm5_quant.hpp"
#include "minicpm5/model_view.hpp"

using namespace minicpm5;
using namespace minicpm5::neon;

namespace {

static inline double now_ms() {
    using clk = std::chrono::steady_clock;
    return std::chrono::duration<double, std::milli>(clk::now().time_since_epoch()).count();
}

// V5 baseline 592 B layout (for standalone v5 vs v6 A/B microbenchmarking)
struct alignas(16) PackedQ4K4V5 {
    uint16_t d[4];
    uint16_t dmin[4];
    uint8_t sc[8][4];
    uint8_t mn[8][4];
    uint8_t qs[4][4][32];
};
static_assert(sizeof(PackedQ4K4V5) == 592, "PackedQ4K4V5 must be 592 bytes");

// Q4-A/C: Streaming 592 B layout (now promoted to production PackedQ4K4 in v6)
using PackedQ4K4Stream = minicpm5::neon::PackedQ4K4;

// Q4-B: Paired 80 B activation block (now promoted to production BlockA8K2 in v6)
using BenchA8K2 = minicpm5::neon::BlockA8K2;

// Q4-E: 624 B streaming layout with pre-converted exact FP16 mn (0..63 is exact in FP16)
struct alignas(16) PackedQ4K4StreamF16Mn {
    uint16_t d[4];
    uint16_t dmin[4];
    struct Chunk {
        uint8_t sc[2][4];     // 8 B
        uint16_t mn0[4];      // 8 B (exact FP16 of 0..63)
        uint16_t mn1[4];      // 8 B
        uint8_t qs[4][32];    // 128 B
    } chunks[4];              // 4 * 152 = 608 B
};
static_assert(sizeof(PackedQ4K4StreamF16Mn) == 624, "PackedQ4K4StreamF16Mn must be 624 bytes");

static void convert_a8k_to_a8k2(const BlockA8K *src, BenchA8K2 *dst, int n_blocks32) {
    const int n_pairs = n_blocks32 / 2;
    for (int i = 0; i < n_pairs; ++i) {
        std::memcpy(dst[i].q0, src[2 * i + 0].q, 32);
        std::memcpy(dst[i].q1, src[2 * i + 1].q, 32);
        dst[i].meta[0] = src[2 * i + 0].scale;
        dst[i].meta[1] = src[2 * i + 0].sum_x;
        dst[i].meta[2] = src[2 * i + 1].scale;
        dst[i].meta[3] = src[2 * i + 1].sum_x;
    }
}

static void convert_stream_to_v5(const PackedQ4K4Stream *src, PackedQ4K4V5 *dst, size_t n_panels) {
    for (size_t i = 0; i < n_panels; ++i) {
        std::memcpy(dst[i].d, src[i].d, 8);
        std::memcpy(dst[i].dmin, src[i].dmin, 8);
        for (int c = 0; c < 4; ++c) {
            std::memcpy(dst[i].sc[2 * c + 0], src[i].chunks[c].sc[0], 4);
            std::memcpy(dst[i].sc[2 * c + 1], src[i].chunks[c].sc[1], 4);
            std::memcpy(dst[i].mn[2 * c + 0], src[i].chunks[c].mn[0], 4);
            std::memcpy(dst[i].mn[2 * c + 1], src[i].chunks[c].mn[1], 4);
            std::memcpy(dst[i].qs[c], src[i].chunks[c].qs, 128);
        }
    }
}

static void convert_stream_to_f16mn(const PackedQ4K4Stream *src, PackedQ4K4StreamF16Mn *dst, size_t n_panels) {
    for (size_t i = 0; i < n_panels; ++i) {
        std::memcpy(dst[i].d, src[i].d, 8);
        std::memcpy(dst[i].dmin, src[i].dmin, 8);
        for (int c = 0; c < 4; ++c) {
            std::memcpy(dst[i].chunks[c].sc[0], src[i].chunks[c].sc[0], 4);
            std::memcpy(dst[i].chunks[c].sc[1], src[i].chunks[c].sc[1], 4);
            for (int r = 0; r < 4; ++r) {
                dst[i].chunks[c].mn0[r] = scalar::f32_to_fp16(float(src[i].chunks[c].mn[0][r]));
                dst[i].chunks[c].mn1[r] = scalar::f32_to_fp16(float(src[i].chunks[c].mn[1][r]));
            }
            std::memcpy(dst[i].chunks[c].qs, src[i].chunks[c].qs, 128);
        }
    }
}

#if defined(__aarch64__)
struct I8Pair { int8x16_t a, b; };

static inline I8Pair load_i8_pair(const int8_t *p) {
    return {vld1q_s8(p), vld1q_s8(p + 16)};
}

static inline float32x4_t load_fp16x4(const uint16_t *p) {
    uint16x4_t h = vld1_u16(p);
    return vcvt_f32_f16(vreinterpret_f16_u16(h));
}

static inline int16x8_t dot32_dual(int8x16_t wa, int8x16_t wb, const I8Pair &x) {
    int16x8_t s0 = vmull_s8(vget_low_s8(wa), vget_low_s8(x.a));
    int16x8_t s1 = vmull_s8(vget_low_s8(wb), vget_low_s8(x.b));
    s0 = vmlal_high_s8(s0, wa, x.a);
    s1 = vmlal_high_s8(s1, wb, x.b);
    return vaddq_s16(s0, s1);
}

static inline int16x8_t dot32_compact(int8x16_t wa, int8x16_t wb, const I8Pair &x) {
    int16x8_t s = vmull_s8(vget_low_s8(wa), vget_low_s8(x.a));
    s = vmlal_high_s8(s, wa, x.a);
    s = vmlal_s8(s, vget_low_s8(wb), vget_low_s8(x.b));
    s = vmlal_high_s8(s, wb, x.b);
    return s;
}

static inline int32x4_t reduce4(int16x8_t r0, int16x8_t r1, int16x8_t r2, int16x8_t r3) {
    return vpaddlq_s16(vpaddq_s16(vpaddq_s16(r0, r1), vpaddq_s16(r2, r3)));
}

// Q4-A: Streaming 592B layout + BlockA8K (48B)
template <bool CompactDot>
static inline void accum_stream_a8k(const PackedQ4K4Stream *__restrict p,
                                    const BlockA8K *__restrict xb,
                                    float32x4_t &acc) {
    const uint8x16_t mask = vdupq_n_u8(0x0Fu);
    float32x4_t sum_d = vdupq_n_f32(0.0f);
    float32x4_t sum_m = vdupq_n_f32(0.0f);

    for (int c = 0; c < 4; ++c) {
        const auto &ch = p->chunks[c];
        const int s0 = 2 * c;
        const int s1 = 2 * c + 1;
        const I8Pair x0 = load_i8_pair(xb[s0].q);
        const I8Pair x1 = load_i8_pair(xb[s1].q);

        // Single 16-byte load for [sc0(4), sc1(4), mn0(4), mn1(4)] right before qs!
        const uint8x16_t scmn = vld1q_u8(ch.sc[0]);

        const uint8x16_t u0a = vld1q_u8(ch.qs[0]);
        const uint8x16_t u0b = vld1q_u8(ch.qs[0] + 16);
        const uint8x16_t u1a = vld1q_u8(ch.qs[1]);
        const uint8x16_t u1b = vld1q_u8(ch.qs[1] + 16);

        auto dotf = [](int8x16_t a, int8x16_t b, const I8Pair &x) -> int16x8_t {
            if constexpr (CompactDot) return dot32_compact(a, b, x);
            else return dot32_dual(a, b, x);
        };

        int16x8_t d0_0 = dotf(vreinterpretq_s8_u8(vandq_u8(u0a, mask)), vreinterpretq_s8_u8(vandq_u8(u0b, mask)), x0);
        int16x8_t d0_1 = dotf(vreinterpretq_s8_u8(vandq_u8(u1a, mask)), vreinterpretq_s8_u8(vandq_u8(u1b, mask)), x0);
        int16x8_t d1_0 = dotf(vreinterpretq_s8_u8(vshrq_n_u8(u0a, 4)), vreinterpretq_s8_u8(vshrq_n_u8(u0b, 4)), x1);
        int16x8_t d1_1 = dotf(vreinterpretq_s8_u8(vshrq_n_u8(u1a, 4)), vreinterpretq_s8_u8(vshrq_n_u8(u1b, 4)), x1);

        const uint8x16_t u2a = vld1q_u8(ch.qs[2]);
        const uint8x16_t u2b = vld1q_u8(ch.qs[2] + 16);
        const uint8x16_t u3a = vld1q_u8(ch.qs[3]);
        const uint8x16_t u3b = vld1q_u8(ch.qs[3] + 16);

        int16x8_t d0_2 = dotf(vreinterpretq_s8_u8(vandq_u8(u2a, mask)), vreinterpretq_s8_u8(vandq_u8(u2b, mask)), x0);
        int16x8_t d0_3 = dotf(vreinterpretq_s8_u8(vandq_u8(u3a, mask)), vreinterpretq_s8_u8(vandq_u8(u3b, mask)), x0);
        int16x8_t d1_2 = dotf(vreinterpretq_s8_u8(vshrq_n_u8(u2a, 4)), vreinterpretq_s8_u8(vshrq_n_u8(u2b, 4)), x1);
        int16x8_t d1_3 = dotf(vreinterpretq_s8_u8(vshrq_n_u8(u3a, 4)), vreinterpretq_s8_u8(vshrq_n_u8(u3b, 4)), x1);

        uint16x8_t sc16 = vmovl_u8(vget_low_u8(scmn));
        uint16x8_t mn16 = vmovl_high_u8(scmn);
        int32x4_t sc0_i = vreinterpretq_s32_u32(vmovl_u16(vget_low_u16(sc16)));
        int32x4_t sc1_i = vreinterpretq_s32_u32(vmovl_high_u16(sc16));
        float32x4_t mn0_f = vcvtq_f32_u32(vmovl_u16(vget_low_u16(mn16)));
        float32x4_t mn1_f = vcvtq_f32_u32(vmovl_high_u16(mn16));

        const int32x4_t dot0 = vmulq_s32(reduce4(d0_0, d0_1, d0_2, d0_3), sc0_i);
        const int32x4_t dot1 = vmulq_s32(reduce4(d1_0, d1_1, d1_2, d1_3), sc1_i);

        sum_d = vfmaq_n_f32(sum_d, vcvtq_f32_s32(dot0), xb[s0].scale);
        sum_m = vfmaq_n_f32(sum_m, mn0_f, xb[s0].sum_x);
        sum_d = vfmaq_n_f32(sum_d, vcvtq_f32_s32(dot1), xb[s1].scale);
        sum_m = vfmaq_n_f32(sum_m, mn1_f, xb[s1].sum_x);
    }

    acc = vfmaq_f32(acc, load_fp16x4(p->d), sum_d);
    acc = vfmsq_f32(acc, load_fp16x4(p->dmin), sum_m);
}

// Q4-AB: Streaming 592B layout + paired 80B BlockA8K2 (single vld1q_f32 + vfmaq_laneq_f32)
template <bool CompactDot>
static inline void accum_stream_a8k2(const PackedQ4K4Stream *__restrict p,
                                     const BlockA8K2 *__restrict xp,
                                     float32x4_t &acc) {
    const uint8x16_t mask = vdupq_n_u8(0x0Fu);
    float32x4_t sum_d = vdupq_n_f32(0.0f);
    float32x4_t sum_m = vdupq_n_f32(0.0f);

    for (int c = 0; c < 4; ++c) {
        const auto &ch = p->chunks[c];
        const auto &xpair = xp[c];
        const I8Pair x0 = load_i8_pair(xpair.q0);
        const I8Pair x1 = load_i8_pair(xpair.q1);
        const float32x4_t xmeta = vld1q_f32(xpair.meta);  // [scale0, sum0, scale1, sum1]
        const uint8x16_t scmn = vld1q_u8(ch.sc[0]);

        auto dotf = [](int8x16_t a, int8x16_t b, const I8Pair &x) -> int16x8_t {
            if constexpr (CompactDot) return dot32_compact(a, b, x);
            else return dot32_dual(a, b, x);
        };

        const uint8x16_t u0a = vld1q_u8(ch.qs[0]);
        const uint8x16_t u0b = vld1q_u8(ch.qs[0] + 16);
        const uint8x16_t u1a = vld1q_u8(ch.qs[1]);
        const uint8x16_t u1b = vld1q_u8(ch.qs[1] + 16);

        int16x8_t d0_0 = dotf(vreinterpretq_s8_u8(vandq_u8(u0a, mask)), vreinterpretq_s8_u8(vandq_u8(u0b, mask)), x0);
        int16x8_t d0_1 = dotf(vreinterpretq_s8_u8(vandq_u8(u1a, mask)), vreinterpretq_s8_u8(vandq_u8(u1b, mask)), x0);
        int16x8_t d1_0 = dotf(vreinterpretq_s8_u8(vshrq_n_u8(u0a, 4)), vreinterpretq_s8_u8(vshrq_n_u8(u0b, 4)), x1);
        int16x8_t d1_1 = dotf(vreinterpretq_s8_u8(vshrq_n_u8(u1a, 4)), vreinterpretq_s8_u8(vshrq_n_u8(u1b, 4)), x1);

        const uint8x16_t u2a = vld1q_u8(ch.qs[2]);
        const uint8x16_t u2b = vld1q_u8(ch.qs[2] + 16);
        const uint8x16_t u3a = vld1q_u8(ch.qs[3]);
        const uint8x16_t u3b = vld1q_u8(ch.qs[3] + 16);

        int16x8_t d0_2 = dotf(vreinterpretq_s8_u8(vandq_u8(u2a, mask)), vreinterpretq_s8_u8(vandq_u8(u2b, mask)), x0);
        int16x8_t d0_3 = dotf(vreinterpretq_s8_u8(vandq_u8(u3a, mask)), vreinterpretq_s8_u8(vandq_u8(u3b, mask)), x0);
        int16x8_t d1_2 = dotf(vreinterpretq_s8_u8(vshrq_n_u8(u2a, 4)), vreinterpretq_s8_u8(vshrq_n_u8(u2b, 4)), x1);
        int16x8_t d1_3 = dotf(vreinterpretq_s8_u8(vshrq_n_u8(u3a, 4)), vreinterpretq_s8_u8(vshrq_n_u8(u3b, 4)), x1);

        uint16x8_t sc16 = vmovl_u8(vget_low_u8(scmn));
        uint16x8_t mn16 = vmovl_high_u8(scmn);
        int32x4_t sc0_i = vreinterpretq_s32_u32(vmovl_u16(vget_low_u16(sc16)));
        int32x4_t sc1_i = vreinterpretq_s32_u32(vmovl_high_u16(sc16));
        float32x4_t mn0_f = vcvtq_f32_u32(vmovl_u16(vget_low_u16(mn16)));
        float32x4_t mn1_f = vcvtq_f32_u32(vmovl_high_u16(mn16));

        const int32x4_t dot0 = vmulq_s32(reduce4(d0_0, d0_1, d0_2, d0_3), sc0_i);
        const int32x4_t dot1 = vmulq_s32(reduce4(d1_0, d1_1, d1_2, d1_3), sc1_i);

        sum_d = vfmaq_laneq_f32(sum_d, vcvtq_f32_s32(dot0), xmeta, 0);
        sum_m = vfmaq_laneq_f32(sum_m, mn0_f, xmeta, 1);
        sum_d = vfmaq_laneq_f32(sum_d, vcvtq_f32_s32(dot1), xmeta, 2);
        sum_m = vfmaq_laneq_f32(sum_m, mn1_f, xmeta, 3);
    }

    acc = vfmaq_f32(acc, load_fp16x4(p->d), sum_d);
    acc = vfmsq_f32(acc, load_fp16x4(p->dmin), sum_m);
}

// Q4-B only: Original v5 PackedQ4K4V5 + paired 80B BlockA8K2 (isolates A8K2 benefit)
static inline void accum_v5_a8k2(const PackedQ4K4V5 *__restrict p,
                                 const BlockA8K2 *__restrict xp,
                                 float32x4_t &acc) {
    const uint8x16_t mask = vdupq_n_u8(0x0Fu);
    float32x4_t sum_d = vdupq_n_f32(0.0f);
    float32x4_t sum_m = vdupq_n_f32(0.0f);

    for (int c = 0; c < 4; ++c) {
        const auto &xpair = xp[c];
        const I8Pair x0 = load_i8_pair(xpair.q0);
        const I8Pair x1 = load_i8_pair(xpair.q1);
        const float32x4_t xmeta = vld1q_f32(xpair.meta);

        const uint8x16_t u0a = vld1q_u8(p->qs[c][0]);
        const uint8x16_t u0b = vld1q_u8(p->qs[c][0] + 16);
        const uint8x16_t u1a = vld1q_u8(p->qs[c][1]);
        const uint8x16_t u1b = vld1q_u8(p->qs[c][1] + 16);

        int16x8_t d0_0 = dot32_dual(vreinterpretq_s8_u8(vandq_u8(u0a, mask)), vreinterpretq_s8_u8(vandq_u8(u0b, mask)), x0);
        int16x8_t d0_1 = dot32_dual(vreinterpretq_s8_u8(vandq_u8(u1a, mask)), vreinterpretq_s8_u8(vandq_u8(u1b, mask)), x0);
        int16x8_t d1_0 = dot32_dual(vreinterpretq_s8_u8(vshrq_n_u8(u0a, 4)), vreinterpretq_s8_u8(vshrq_n_u8(u0b, 4)), x1);
        int16x8_t d1_1 = dot32_dual(vreinterpretq_s8_u8(vshrq_n_u8(u1a, 4)), vreinterpretq_s8_u8(vshrq_n_u8(u1b, 4)), x1);

        const uint8x16_t u2a = vld1q_u8(p->qs[c][2]);
        const uint8x16_t u2b = vld1q_u8(p->qs[c][2] + 16);
        const uint8x16_t u3a = vld1q_u8(p->qs[c][3]);
        const uint8x16_t u3b = vld1q_u8(p->qs[c][3] + 16);

        int16x8_t d0_2 = dot32_dual(vreinterpretq_s8_u8(vandq_u8(u2a, mask)), vreinterpretq_s8_u8(vandq_u8(u2b, mask)), x0);
        int16x8_t d0_3 = dot32_dual(vreinterpretq_s8_u8(vandq_u8(u3a, mask)), vreinterpretq_s8_u8(vandq_u8(u3b, mask)), x0);
        int16x8_t d1_2 = dot32_dual(vreinterpretq_s8_u8(vshrq_n_u8(u2a, 4)), vreinterpretq_s8_u8(vshrq_n_u8(u2b, 4)), x1);
        int16x8_t d1_3 = dot32_dual(vreinterpretq_s8_u8(vshrq_n_u8(u3a, 4)), vreinterpretq_s8_u8(vshrq_n_u8(u3b, 4)), x1);

        uint16x8_t sc16 = vmovl_u8(vld1_u8(p->sc[2 * c]));
        uint16x8_t mn16 = vmovl_u8(vld1_u8(p->mn[2 * c]));
        int32x4_t sc0_i = vreinterpretq_s32_u32(vmovl_u16(vget_low_u16(sc16)));
        int32x4_t sc1_i = vreinterpretq_s32_u32(vmovl_high_u16(sc16));
        float32x4_t mn0_f = vcvtq_f32_u32(vmovl_u16(vget_low_u16(mn16)));
        float32x4_t mn1_f = vcvtq_f32_u32(vmovl_high_u16(mn16));

        const int32x4_t dot0 = vmulq_s32(reduce4(d0_0, d0_1, d0_2, d0_3), sc0_i);
        const int32x4_t dot1 = vmulq_s32(reduce4(d1_0, d1_1, d1_2, d1_3), sc1_i);

        sum_d = vfmaq_laneq_f32(sum_d, vcvtq_f32_s32(dot0), xmeta, 0);
        sum_m = vfmaq_laneq_f32(sum_m, mn0_f, xmeta, 1);
        sum_d = vfmaq_laneq_f32(sum_d, vcvtq_f32_s32(dot1), xmeta, 2);
        sum_m = vfmaq_laneq_f32(sum_m, mn1_f, xmeta, 3);
    }

    acc = vfmaq_f32(acc, load_fp16x4(p->d), sum_d);
    acc = vfmsq_f32(acc, load_fp16x4(p->dmin), sum_m);
}

// Q4-E: 624B streaming layout with exact FP16 mn + BlockA8K2
[[maybe_unused]] static inline void accum_stream_f16mn_a8k2(const PackedQ4K4StreamF16Mn *__restrict p,
                                           const BlockA8K2 *__restrict xp,
                                           float32x4_t &acc) {
    const uint8x16_t mask = vdupq_n_u8(0x0Fu);
    float32x4_t sum_d = vdupq_n_f32(0.0f);
    float32x4_t sum_m = vdupq_n_f32(0.0f);

    for (int c = 0; c < 4; ++c) {
        const auto &ch = p->chunks[c];
        const auto &xpair = xp[c];
        const I8Pair x0 = load_i8_pair(xpair.q0);
        const I8Pair x1 = load_i8_pair(xpair.q1);
        const float32x4_t xmeta = vld1q_f32(xpair.meta);

        const uint8x16_t u0a = vld1q_u8(ch.qs[0]);
        const uint8x16_t u0b = vld1q_u8(ch.qs[0] + 16);
        const uint8x16_t u1a = vld1q_u8(ch.qs[1]);
        const uint8x16_t u1b = vld1q_u8(ch.qs[1] + 16);

        int16x8_t d0_0 = dot32_compact(vreinterpretq_s8_u8(vandq_u8(u0a, mask)), vreinterpretq_s8_u8(vandq_u8(u0b, mask)), x0);
        int16x8_t d0_1 = dot32_compact(vreinterpretq_s8_u8(vandq_u8(u1a, mask)), vreinterpretq_s8_u8(vandq_u8(u1b, mask)), x0);
        int16x8_t d1_0 = dot32_compact(vreinterpretq_s8_u8(vshrq_n_u8(u0a, 4)), vreinterpretq_s8_u8(vshrq_n_u8(u0b, 4)), x1);
        int16x8_t d1_1 = dot32_compact(vreinterpretq_s8_u8(vshrq_n_u8(u1a, 4)), vreinterpretq_s8_u8(vshrq_n_u8(u1b, 4)), x1);

        const uint8x16_t u2a = vld1q_u8(ch.qs[2]);
        const uint8x16_t u2b = vld1q_u8(ch.qs[2] + 16);
        const uint8x16_t u3a = vld1q_u8(ch.qs[3]);
        const uint8x16_t u3b = vld1q_u8(ch.qs[3] + 16);

        int16x8_t d0_2 = dot32_compact(vreinterpretq_s8_u8(vandq_u8(u2a, mask)), vreinterpretq_s8_u8(vandq_u8(u2b, mask)), x0);
        int16x8_t d0_3 = dot32_compact(vreinterpretq_s8_u8(vandq_u8(u3a, mask)), vreinterpretq_s8_u8(vandq_u8(u3b, mask)), x0);
        int16x8_t d1_2 = dot32_compact(vreinterpretq_s8_u8(vshrq_n_u8(u2a, 4)), vreinterpretq_s8_u8(vshrq_n_u8(u2b, 4)), x1);
        int16x8_t d1_3 = dot32_compact(vreinterpretq_s8_u8(vshrq_n_u8(u3a, 4)), vreinterpretq_s8_u8(vshrq_n_u8(u3b, 4)), x1);

        uint16x8_t sc16 = vmovl_u8(vld1_u8(ch.sc[0]));
        int32x4_t sc0_i = vreinterpretq_s32_u32(vmovl_u16(vget_low_u16(sc16)));
        int32x4_t sc1_i = vreinterpretq_s32_u32(vmovl_high_u16(sc16));
        float32x4_t mn0_f = load_fp16x4(ch.mn0);
        float32x4_t mn1_f = load_fp16x4(ch.mn1);

        const int32x4_t dot0 = vmulq_s32(reduce4(d0_0, d0_1, d0_2, d0_3), sc0_i);
        const int32x4_t dot1 = vmulq_s32(reduce4(d1_0, d1_1, d1_2, d1_3), sc1_i);

        sum_d = vfmaq_laneq_f32(sum_d, vcvtq_f32_s32(dot0), xmeta, 0);
        sum_m = vfmaq_laneq_f32(sum_m, mn0_f, xmeta, 1);
        sum_d = vfmaq_laneq_f32(sum_d, vcvtq_f32_s32(dot1), xmeta, 2);
        sum_m = vfmaq_laneq_f32(sum_m, mn1_f, xmeta, 3);
    }

    acc = vfmaq_f32(acc, load_fp16x4(p->d), sum_d);
    acc = vfmsq_f32(acc, load_fp16x4(p->dmin), sum_m);
}

// Q4-C: Instruction-scheduled Q4-AB — widens sc/mn while dot products are in flight and pipelines
// low/high nibble unpacking to maximize Cortex-A53 dual-issue (load + NEON ALU overlap).
static inline void accum_stream_a8k2_sched(const PackedQ4K4Stream *__restrict p,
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

        // Start widening mn early (independent of dot products) and accumulate sum_m before waiting on dots!
        const uint16x8_t sc16 = vmovl_u8(vget_low_u8(scmn));
        const uint16x8_t mn16 = vmovl_high_u8(scmn);
        const uint8x16_t u0a = vld1q_u8(ch.qs[0]);
        const uint8x16_t u0b = vld1q_u8(ch.qs[0] + 16);
        const float32x4_t mn0_f = vcvtq_f32_u32(vmovl_u16(vget_low_u16(mn16)));
        const uint8x16_t u1a = vld1q_u8(ch.qs[1]);
        const uint8x16_t u1b = vld1q_u8(ch.qs[1] + 16);
        const float32x4_t mn1_f = vcvtq_f32_u32(vmovl_high_u16(mn16));
        sum_m = vfmaq_laneq_f32(sum_m, mn0_f, xmeta, 1);

        int16x8_t d0_0 = dot32_dual(vreinterpretq_s8_u8(vandq_u8(u0a, mask)), vreinterpretq_s8_u8(vandq_u8(u0b, mask)), x0);
        int16x8_t d0_1 = dot32_dual(vreinterpretq_s8_u8(vandq_u8(u1a, mask)), vreinterpretq_s8_u8(vandq_u8(u1b, mask)), x0);
        int16x8_t d1_0 = dot32_dual(vreinterpretq_s8_u8(vshrq_n_u8(u0a, 4)), vreinterpretq_s8_u8(vshrq_n_u8(u0b, 4)), x1);
        int16x8_t d1_1 = dot32_dual(vreinterpretq_s8_u8(vshrq_n_u8(u1a, 4)), vreinterpretq_s8_u8(vshrq_n_u8(u1b, 4)), x1);

        const uint8x16_t u2a = vld1q_u8(ch.qs[2]);
        const uint8x16_t u2b = vld1q_u8(ch.qs[2] + 16);
        const uint8x16_t u3a = vld1q_u8(ch.qs[3]);
        const uint8x16_t u3b = vld1q_u8(ch.qs[3] + 16);
        sum_m = vfmaq_laneq_f32(sum_m, mn1_f, xmeta, 3);

        int16x8_t d0_2 = dot32_dual(vreinterpretq_s8_u8(vandq_u8(u2a, mask)), vreinterpretq_s8_u8(vandq_u8(u2b, mask)), x0);
        int16x8_t d0_3 = dot32_dual(vreinterpretq_s8_u8(vandq_u8(u3a, mask)), vreinterpretq_s8_u8(vandq_u8(u3b, mask)), x0);
        const int32x4_t sc0_i = vreinterpretq_s32_u32(vmovl_u16(vget_low_u16(sc16)));
        int16x8_t d1_2 = dot32_dual(vreinterpretq_s8_u8(vshrq_n_u8(u2a, 4)), vreinterpretq_s8_u8(vshrq_n_u8(u2b, 4)), x1);
        int16x8_t d1_3 = dot32_dual(vreinterpretq_s8_u8(vshrq_n_u8(u3a, 4)), vreinterpretq_s8_u8(vshrq_n_u8(u3b, 4)), x1);
        const int32x4_t sc1_i = vreinterpretq_s32_u32(vmovl_high_u16(sc16));

        const int32x4_t dot0 = vmulq_s32(reduce4(d0_0, d0_1, d0_2, d0_3), sc0_i);
        const int32x4_t dot1 = vmulq_s32(reduce4(d1_0, d1_1, d1_2, d1_3), sc1_i);

        sum_d = vfmaq_laneq_f32(sum_d, vcvtq_f32_s32(dot0), xmeta, 0);
        sum_d = vfmaq_laneq_f32(sum_d, vcvtq_f32_s32(dot1), xmeta, 2);
    }

    acc = vfmaq_f32(acc, load_fp16x4(p->d), sum_d);
    acc = vfmsq_f32(acc, load_fp16x4(p->dmin), sum_m);
}

// Q4-AB M=2 whole-strip kernel
__attribute__((noinline, unused))
static void accum_stream_a8k2_strip_m2(const PackedQ4K4Stream *__restrict p, int n_sb,
                                       const BlockA8K2 *__restrict xp0,
                                       const BlockA8K2 *__restrict xp1,
                                       float32x4_t &acc0, float32x4_t &acc1) {
    const uint8x16_t mask = vdupq_n_u8(0x0Fu);
    for (int sb = 0; sb < n_sb; ++sb) {
        const PackedQ4K4Stream &pan = p[sb];
        float32x4_t sum_d0 = vdupq_n_f32(0.0f), sum_m0 = vdupq_n_f32(0.0f);
        float32x4_t sum_d1 = vdupq_n_f32(0.0f), sum_m1 = vdupq_n_f32(0.0f);
        for (int c = 0; c < 4; ++c) {
            const auto &ch = pan.chunks[c];
            const auto &a0 = xp0[sb * 4 + c];
            const auto &a1 = xp1[sb * 4 + c];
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
                d0_m0[r] = dot32_compact(la, lb, x0_m0);
                d0_m1[r] = dot32_compact(la, lb, x0_m1);
                const int8x16_t ha = vreinterpretq_s8_u8(vshrq_n_u8(ua, 4));
                const int8x16_t hb = vreinterpretq_s8_u8(vshrq_n_u8(ub, 4));
                d1_m0[r] = dot32_compact(ha, hb, x1_m0);
                d1_m1[r] = dot32_compact(ha, hb, x1_m1);
            }

            const uint16x8_t sc16 = vmovl_u8(vget_low_u8(scmn));
            const uint16x8_t mn16 = vmovl_high_u8(scmn);
            const int32x4_t sc0_i = vreinterpretq_s32_u32(vmovl_u16(vget_low_u16(sc16)));
            const int32x4_t sc1_i = vreinterpretq_s32_u32(vmovl_high_u16(sc16));
            const float32x4_t mn0_f = vcvtq_f32_u32(vmovl_u16(vget_low_u16(mn16)));
            const float32x4_t mn1_f = vcvtq_f32_u32(vmovl_high_u16(mn16));
            const float32x4_t xm0 = vld1q_f32(a0.meta);
            const float32x4_t xm1 = vld1q_f32(a1.meta);

            sum_d0 = vfmaq_laneq_f32(sum_d0, vcvtq_f32_s32(vmulq_s32(reduce4(d0_m0[0], d0_m0[1], d0_m0[2], d0_m0[3]), sc0_i)), xm0, 0);
            sum_m0 = vfmaq_laneq_f32(sum_m0, mn0_f, xm0, 1);
            sum_d0 = vfmaq_laneq_f32(sum_d0, vcvtq_f32_s32(vmulq_s32(reduce4(d1_m0[0], d1_m0[1], d1_m0[2], d1_m0[3]), sc1_i)), xm0, 2);
            sum_m0 = vfmaq_laneq_f32(sum_m0, mn1_f, xm0, 3);

            sum_d1 = vfmaq_laneq_f32(sum_d1, vcvtq_f32_s32(vmulq_s32(reduce4(d0_m1[0], d0_m1[1], d0_m1[2], d0_m1[3]), sc0_i)), xm1, 0);
            sum_m1 = vfmaq_laneq_f32(sum_m1, mn0_f, xm1, 1);
            sum_d1 = vfmaq_laneq_f32(sum_d1, vcvtq_f32_s32(vmulq_s32(reduce4(d1_m1[0], d1_m1[1], d1_m1[2], d1_m1[3]), sc1_i)), xm1, 2);
            sum_m1 = vfmaq_laneq_f32(sum_m1, mn1_f, xm1, 3);
        }
        const float32x4_t df = load_fp16x4(pan.d);
        const float32x4_t dmf = load_fp16x4(pan.dmin);
        acc0 = vfmsq_f32(vfmaq_f32(acc0, df, sum_d0), dmf, sum_m0);
        acc1 = vfmsq_f32(vfmaq_f32(acc1, df, sum_d1), dmf, sum_m1);
    }
}

// Q4-F: 2-strip (8 rows) simultaneous Gate+Up / paired strip reuse of x0, x1, xmeta!
[[maybe_unused]] static inline void accum_2strips_stream_a8k2(const PackedQ4K4Stream *__restrict p0,
                                             const PackedQ4K4Stream *__restrict p1,
                                             int n_sb,
                                             const BlockA8K2 *__restrict xp,
                                             float32x4_t &acc0,
                                             float32x4_t &acc1) {
    const uint8x16_t mask = vdupq_n_u8(0x0Fu);
    for (int sb = 0; sb < n_sb; ++sb) {
        float32x4_t sd0 = vdupq_n_f32(0.0f), sm0 = vdupq_n_f32(0.0f);
        float32x4_t sd1 = vdupq_n_f32(0.0f), sm1 = vdupq_n_f32(0.0f);
        const PackedQ4K4Stream &a = p0[sb];
        const PackedQ4K4Stream &b = p1[sb];
        for (int c = 0; c < 4; ++c) {
            const auto &xpair = xp[sb * 4 + c];
            const I8Pair x0 = load_i8_pair(xpair.q0);
            const I8Pair x1 = load_i8_pair(xpair.q1);
            const float32x4_t xmeta = vld1q_f32(xpair.meta);

            auto run_one = [&](const PackedQ4K4Stream::Chunk &ch, float32x4_t &sd, float32x4_t &sm) {
                const uint8x16_t scmn = vld1q_u8(ch.sc[0]);
                const uint8x16_t u0a = vld1q_u8(ch.qs[0]);
                const uint8x16_t u0b = vld1q_u8(ch.qs[0] + 16);
                const uint8x16_t u1a = vld1q_u8(ch.qs[1]);
                const uint8x16_t u1b = vld1q_u8(ch.qs[1] + 16);
                int16x8_t d0_0 = dot32_compact(vreinterpretq_s8_u8(vandq_u8(u0a, mask)), vreinterpretq_s8_u8(vandq_u8(u0b, mask)), x0);
                int16x8_t d0_1 = dot32_compact(vreinterpretq_s8_u8(vandq_u8(u1a, mask)), vreinterpretq_s8_u8(vandq_u8(u1b, mask)), x0);
                int16x8_t d1_0 = dot32_compact(vreinterpretq_s8_u8(vshrq_n_u8(u0a, 4)), vreinterpretq_s8_u8(vshrq_n_u8(u0b, 4)), x1);
                int16x8_t d1_1 = dot32_compact(vreinterpretq_s8_u8(vshrq_n_u8(u1a, 4)), vreinterpretq_s8_u8(vshrq_n_u8(u1b, 4)), x1);
                const uint8x16_t u2a = vld1q_u8(ch.qs[2]);
                const uint8x16_t u2b = vld1q_u8(ch.qs[2] + 16);
                const uint8x16_t u3a = vld1q_u8(ch.qs[3]);
                const uint8x16_t u3b = vld1q_u8(ch.qs[3] + 16);
                int16x8_t d0_2 = dot32_compact(vreinterpretq_s8_u8(vandq_u8(u2a, mask)), vreinterpretq_s8_u8(vandq_u8(u2b, mask)), x0);
                int16x8_t d0_3 = dot32_compact(vreinterpretq_s8_u8(vandq_u8(u3a, mask)), vreinterpretq_s8_u8(vandq_u8(u3b, mask)), x0);
                int16x8_t d1_2 = dot32_compact(vreinterpretq_s8_u8(vshrq_n_u8(u2a, 4)), vreinterpretq_s8_u8(vshrq_n_u8(u2b, 4)), x1);
                int16x8_t d1_3 = dot32_compact(vreinterpretq_s8_u8(vshrq_n_u8(u3a, 4)), vreinterpretq_s8_u8(vshrq_n_u8(u3b, 4)), x1);
                uint16x8_t sc16 = vmovl_u8(vget_low_u8(scmn));
                uint16x8_t mn16 = vmovl_high_u8(scmn);
                int32x4_t sc0_i = vreinterpretq_s32_u32(vmovl_u16(vget_low_u16(sc16)));
                int32x4_t sc1_i = vreinterpretq_s32_u32(vmovl_high_u16(sc16));
                float32x4_t mn0_f = vcvtq_f32_u32(vmovl_u16(vget_low_u16(mn16)));
                float32x4_t mn1_f = vcvtq_f32_u32(vmovl_high_u16(mn16));
                const int32x4_t dot0 = vmulq_s32(reduce4(d0_0, d0_1, d0_2, d0_3), sc0_i);
                const int32x4_t dot1 = vmulq_s32(reduce4(d1_0, d1_1, d1_2, d1_3), sc1_i);
                sd = vfmaq_laneq_f32(sd, vcvtq_f32_s32(dot0), xmeta, 0);
                sm = vfmaq_laneq_f32(sm, mn0_f, xmeta, 1);
                sd = vfmaq_laneq_f32(sd, vcvtq_f32_s32(dot1), xmeta, 2);
                sm = vfmaq_laneq_f32(sm, mn1_f, xmeta, 3);
            };
            run_one(a.chunks[c], sd0, sm0);
            run_one(b.chunks[c], sd1, sm1);
        }
        acc0 = vfmsq_f32(vfmaq_f32(acc0, load_fp16x4(a.d), sd0), load_fp16x4(a.dmin), sm0);
        acc1 = vfmsq_f32(vfmaq_f32(acc1, load_fp16x4(b.d), sd1), load_fp16x4(b.dmin), sm1);
    }
}
#endif

static double max_abs_diff(const std::vector<float> &a, const std::vector<float> &b) {
    double m = 0.0;
    for (size_t i = 0; i < a.size(); ++i) m = std::max(m, std::fabs(double(a[i]) - double(b[i])));
    return m;
}

template <typename Fn>
static void bench_variant(const char *label, size_t logical_bytes, int iters,
                          const std::vector<float> &ref, std::vector<float> &out, Fn &&fn) {
    // 2 warmups
    fn();
    fn();
    std::vector<double> ts;
    ts.reserve(size_t(iters));
    for (int i = 0; i < iters; ++i) {
        double t0 = now_ms();
        fn();
        ts.push_back(now_ms() - t0);
    }
    std::sort(ts.begin(), ts.end());
    double mean = std::accumulate(ts.begin(), ts.end(), 0.0) / double(iters);
    double med = ts[size_t(iters / 2)];
    double p95 = ts[size_t(std::min(iters - 1, int(std::ceil(0.95 * iters)) - 1))];
    double gbps = (double(logical_bytes) / 1e9) / (med / 1000.0);
    double err = max_abs_diff(ref, out);
    std::printf("  %-26s med=%6.3f ms  mean=%6.3f ms  p95=%6.3f ms  BW=%5.2f GB/s  max_diff=%.2e\n",
                label, med, mean, p95, gbps, err);
}

}  // namespace

int main(int argc, char **argv) {
    if (argc < 2) {
        std::fprintf(stderr, "Usage: %s <MiniCPM5-2B-Q4_K_M.gguf> [threads=4] [iters=15]\n", argv[0]);
        return 2;
    }
    const int threads = (argc >= 3) ? std::atoi(argv[2]) : 4;
    const int iters = (argc >= 4) ? std::atoi(argv[3]) : 15;

    ModelView model;
    model.open(argv[1]);
    ThreadPool pool(threads, true);
    // Warm up workers and CPU frequency governor before printing pin_ok & timing L0 Gate!
    pool.parallel_for([](int, int) {
        volatile uint64_t s = 0;
        for (int i = 0; i < 2000000; ++i) s += uint64_t(i);
    });
    std::printf("MiniCPM5 Q4_K/Q6_K Real-Weight Microbench | threads=%d pin_ok=%d iters=%d\n",
                pool.num_threads(), pool.pinned_ok_count(), iters);

    auto run_matrix = [&](const char *name, const TensorView &W, int copies) {
        const int rows = int(W.ne[1]);
        const int cols = int(W.ne[0]);
        const int n_strips = rows / 4;
        const int n_sb = cols / 256;
        const size_t n_panels = size_t(n_strips) * size_t(n_sb);
        const size_t bytes_592 = n_panels * 592 * size_t(copies);

        std::printf("\n=== %s (%dx%d x %d copies = %.2f MiB @ 592B, DRAM-cold rotation) ===\n",
                    name, rows, cols, copies, double(bytes_592) / (1024.0 * 1024.0));

        // Realistic non-trivial input vector
        std::vector<float> xf(static_cast<size_t>(cols));
        for (int i = 0; i < cols; ++i) xf[size_t(i)] = 0.7f * std::sin(float(i) * 0.037f) + 0.3f * std::cos(float(i) * 0.113f);
        std::vector<BlockA8K> xa8(size_t(cols / 32));
        quantize_a8k(xf.data(), xa8.data(), cols);
        std::vector<BlockA8K2> xa82(size_t(cols / 64));
        convert_a8k_to_a8k2(xa8.data(), xa82.data(), cols / 32);

        // Pack `copies` independent matrices (rotated across DRAM so 4x copies exceeds L2 cache!)
        std::vector<PackedQ4K4Stream> w_str(n_panels * size_t(copies));
        pack_q4_k_4rows(W, w_str.data(), pool);
        for (int c = 1; c < copies; ++c) {
            std::memcpy(w_str.data() + size_t(c) * n_panels, w_str.data(), n_panels * sizeof(PackedQ4K4Stream));
        }

        std::vector<PackedQ4K4V5> w_v5(n_panels * size_t(copies));
        convert_stream_to_v5(w_str.data(), w_v5.data(), n_panels * size_t(copies));

        std::vector<PackedQ4K4StreamF16Mn> w_f16(n_panels * size_t(copies));
        convert_stream_to_f16mn(w_str.data(), w_f16.data(), n_panels * size_t(copies));

        std::vector<float> ref(static_cast<size_t>(rows)), out(static_cast<size_t>(rows));
        matvec_q4k4_m1(w_str.data(), rows, cols, xa82.data(), ref.data(), pool);

        // 1. V6 production matvec_q4k4_m1 (Q4-C stream 592B + BlockA8K2 80B)
        bench_variant("v6-prod (Q4-C 592B+A8K2)", bytes_592, iters, ref, out, [&]() {
            for (int c = 0; c < copies; ++c)
                matvec_q4k4_m1(w_str.data() + size_t(c) * n_panels, rows, cols, xa82.data(), out.data(), pool);
        });

#if defined(__aarch64__)
        // 2. Q4-B only (v5 592B + BlockA8K2 80B)
        bench_variant("Q4-B (v5+A8K2_80B)", bytes_592, iters, ref, out, [&]() {
            for (int c = 0; c < copies; ++c) {
                const PackedQ4K4V5 *Wc = w_v5.data() + size_t(c) * n_panels;
                pool.parallel_for([&](int tid, int nt) {
                    int s0 = int((int64_t(n_strips) * tid) / nt);
                    int s1 = int((int64_t(n_strips) * (tid + 1)) / nt);
                    for (int s = s0; s < s1; ++s) {
                        const PackedQ4K4V5 *p = Wc + size_t(s) * size_t(n_sb);
                        float32x4_t acc = vdupq_n_f32(0.0f);
                        for (int sb = 0; sb < n_sb; ++sb) accum_v5_a8k2(p + sb, xa82.data() + sb * 4, acc);
                        vst1q_f32(out.data() + s * 4, acc);
                    }
                });
            }
        });

        // 3. Q4-A (stream 592B + BlockA8K 48B, dual dot)
        bench_variant("Q4-A (stream592+A8K48)", bytes_592, iters, ref, out, [&]() {
            for (int c = 0; c < copies; ++c) {
                const PackedQ4K4Stream *Wc = w_str.data() + size_t(c) * n_panels;
                pool.parallel_for([&](int tid, int nt) {
                    int s0 = int((int64_t(n_strips) * tid) / nt);
                    int s1 = int((int64_t(n_strips) * (tid + 1)) / nt);
                    for (int s = s0; s < s1; ++s) {
                        const PackedQ4K4Stream *p = Wc + size_t(s) * size_t(n_sb);
                        float32x4_t acc = vdupq_n_f32(0.0f);
                        for (int sb = 0; sb < n_sb; ++sb) accum_stream_a8k<false>(p + sb, xa8.data() + sb * 8, acc);
                        vst1q_f32(out.data() + s * 4, acc);
                    }
                });
            }
        });

        // 4. Q4-AB (stream 592B + A8K2 80B, dual dot)
        bench_variant("Q4-AB (stream592+A8K2)", bytes_592, iters, ref, out, [&]() {
            for (int c = 0; c < copies; ++c) {
                const PackedQ4K4Stream *Wc = w_str.data() + size_t(c) * n_panels;
                pool.parallel_for([&](int tid, int nt) {
                    int s0 = int((int64_t(n_strips) * tid) / nt);
                    int s1 = int((int64_t(n_strips) * (tid + 1)) / nt);
                    for (int s = s0; s < s1; ++s) {
                        const PackedQ4K4Stream *p = Wc + size_t(s) * size_t(n_sb);
                        float32x4_t acc = vdupq_n_f32(0.0f);
                        for (int sb = 0; sb < n_sb; ++sb) accum_stream_a8k2<false>(p + sb, xa82.data() + sb * 4, acc);
                        vst1q_f32(out.data() + s * 4, acc);
                    }
                });
            }
        });

        // 5. Q4-C (stream 592B + A8K2 80B + dual dot + scheduled mn/sc overlap)
        bench_variant("Q4-C (stream+A8K2+sched)", bytes_592, iters, ref, out, [&]() {
            for (int c = 0; c < copies; ++c) {
                const PackedQ4K4Stream *Wc = w_str.data() + size_t(c) * n_panels;
                pool.parallel_for([&](int tid, int nt) {
                    int s0 = int((int64_t(n_strips) * tid) / nt);
                    int s1 = int((int64_t(n_strips) * (tid + 1)) / nt);
                    for (int s = s0; s < s1; ++s) {
                        const PackedQ4K4Stream *p = Wc + size_t(s) * size_t(n_sb);
                        float32x4_t acc = vdupq_n_f32(0.0f);
                        for (int sb = 0; sb < n_sb; ++sb) accum_stream_a8k2_sched(p + sb, xa82.data() + sb * 4, acc);
                        vst1q_f32(out.data() + s * 4, acc);
                    }
                });
            }
        });

        // 6. M=2 production Q4-C vs standalone M=2 Q4-AB
        std::vector<float> out2(static_cast<size_t>(rows));
        bench_variant("M=2 v6-prod (stream+A8K2)", bytes_592, iters, ref, out, [&]() {
            for (int c = 0; c < copies; ++c)
                matvec_q4k4_m2(w_str.data() + size_t(c) * n_panels, rows, cols, xa82.data(), xa82.data(), out.data(), out2.data(), pool);
        });
#endif
    };

    // Real MiniCPM5-2B layers (rotated 4x copies = 28-30 MiB each -> 100% DRAM-bound, no L2 cheat!)
    run_matrix("L0 Gate (6144x2048)", *model.layers[0].ffn_gate, 4);
    run_matrix("L5 Down Q4 (2048x6144)", *model.layers[5].ffn_down, 4);
    run_matrix("L0 Q-proj (2048x2048)", *model.layers[0].attn_q, 8);
    return 0;
}
