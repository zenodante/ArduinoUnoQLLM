#pragma once

// P2 / P3.1 Cortex-A53 Hand-Scheduled Software-Pipelined Q4Super8 Prefill Micro-Kernels.
// Isolated from Gemma 4's shared q4_0_common.hpp; preserves exact left-to-right K order
// and identical IEEE-754 FP32 FMA rounding (0 logit diff vs M=2 reference).

#include <cstddef>
#include <cstdint>

#if defined(__aarch64__)
#include <arm_neon.h>
#endif

#include "kernels/neon/q4_0_common.hpp"

namespace lfm3::neon {

using ::quant::neon::BlockA8;
using ::quant::neon::PackedQ4Super8;

// P3.1: 4-row interleaved Q4_0 activation block (160 B, 16B aligned).
// Packs 4 consecutive tokens' 32 int8 activations + 4 FP32 scales + 4 INT32 sum8 values
// contiguously so the A53 4x4 / 4x8 kernel uses a single base pointer and 1 ldp for scales+sum8.
struct alignas(16) BlockA8x4 {
    int8_t q[4][32];    // offset   0..127 (4 tokens x 32 int8)
    float scale[4];     // offset 128..143 (ONE 128b load -> fmul v.4s, v_d.4s, v_sc.s[m])
    int32_t sum8[4];    // offset 144..159 (ONE 128b load -> dup v.4s, v_s8.s[m])
};
static_assert(sizeof(BlockA8x4) == 160, "BlockA8x4 must be 160 bytes");
static_assert(alignof(BlockA8x4) == 16, "BlockA8x4 must be 16-byte aligned");

// Quantize 4 FP32 activation rows directly into BlockA8x4 with bit-exact parity to quantize_a8_neon.
static inline void quantize_a8x4_neon(const float *const x[4], BlockA8x4 *__restrict__ out, size_t k) {
#if defined(__aarch64__)
    const size_t nb = k / 32;
    for (size_t b = 0; b < nb; ++b) {
        BlockA8x4 &dst = out[b];
        const size_t off = b * 32;
        for (int m = 0; m < 4; ++m) {
            const float *__restrict__ src = x[m] + off;
            float32x4_t v0 = vld1q_f32(src + 0);
            float32x4_t v1 = vld1q_f32(src + 4);
            float32x4_t v2 = vld1q_f32(src + 8);
            float32x4_t v3 = vld1q_f32(src + 12);
            float32x4_t v4 = vld1q_f32(src + 16);
            float32x4_t v5 = vld1q_f32(src + 20);
            float32x4_t v6 = vld1q_f32(src + 24);
            float32x4_t v7 = vld1q_f32(src + 28);

            float32x4_t m0 = vmaxq_f32(vmaxq_f32(vabsq_f32(v0), vabsq_f32(v1)),
                                       vmaxq_f32(vabsq_f32(v2), vabsq_f32(v3)));
            float32x4_t m1 = vmaxq_f32(vmaxq_f32(vabsq_f32(v4), vabsq_f32(v5)),
                                       vmaxq_f32(vabsq_f32(v6), vabsq_f32(v7)));
            float amax = vmaxvq_f32(vmaxq_f32(m0, m1));
            if (amax == 0.0f) {
                vst1q_s8(dst.q[m] + 0, vdupq_n_s8(0));
                vst1q_s8(dst.q[m] + 16, vdupq_n_s8(0));
                dst.scale[m] = 0.0f;
                dst.sum8[m] = 0;
                continue;
            }
            const float scale = amax / 127.0f;
            const float32x4_t id = vdupq_n_f32(127.0f / amax);
            int16x8_t q01 = vcombine_s16(vqmovn_s32(vcvtnq_s32_f32(vmulq_f32(v0, id))),
                                         vqmovn_s32(vcvtnq_s32_f32(vmulq_f32(v1, id))));
            int16x8_t q23 = vcombine_s16(vqmovn_s32(vcvtnq_s32_f32(vmulq_f32(v2, id))),
                                         vqmovn_s32(vcvtnq_s32_f32(vmulq_f32(v3, id))));
            int16x8_t q45 = vcombine_s16(vqmovn_s32(vcvtnq_s32_f32(vmulq_f32(v4, id))),
                                         vqmovn_s32(vcvtnq_s32_f32(vmulq_f32(v5, id))));
            int16x8_t q67 = vcombine_s16(vqmovn_s32(vcvtnq_s32_f32(vmulq_f32(v6, id))),
                                         vqmovn_s32(vcvtnq_s32_f32(vmulq_f32(v7, id))));
            int8x16_t lo = vcombine_s8(vqmovn_s16(q01), vqmovn_s16(q23));
            int8x16_t hi = vcombine_s8(vqmovn_s16(q45), vqmovn_s16(q67));
            vst1q_s8(dst.q[m] + 0, lo);
            vst1q_s8(dst.q[m] + 16, hi);
            int32_t s = vaddlvq_s8(lo) + vaddlvq_s8(hi);
            dst.scale[m] = scale;
            dst.sum8[m] = 8 * s;
        }
    }
#else
    (void)x; (void)out; (void)k;
#endif
}

// Quantize one 32-element output block for 4 rows directly into BlockA8x4 (used inside FFN Gate/Up).
static inline void quantize_a8x4_block32(const float act[4][32], BlockA8x4 &dst) {
    const float *ptrs[4] = {act[0], act[1], act[2], act[3]};
    quantize_a8x4_neon(ptrs, &dst, 32);
}

#if defined(__aarch64__)

// ============================================================================
// P2: Hand-scheduled software-pipelined M=4 kernel on existing BlockA8 pointers.
// Pure 1-variable P2 comparison against P1 C++ kernel_q4_super8_accum_shared<4>.
// ============================================================================
static inline __attribute__((noinline)) void kernel_q4_super8_accum_m4_a53(
    const PackedQ4Super8 *__restrict__ sp, int n_sp,
    const BlockA8 *const x[4], float32x4_t acc[4]) {
    if (n_sp <= 0) return;
    const BlockA8 *x0 = x[0];
    const BlockA8 *x1 = x[1];
    const BlockA8 *x2 = x[2];
    const BlockA8 *x3 = x[3];
    float *acc_ptr = reinterpret_cast<float *>(acc);
    const uint8_t *wp;
    const uint16_t *dp;
    int bi;
    int cnt = n_sp;

    asm volatile(
        "movi   v4.16b, #0x0f                       \n"
        "ldp    q0, q1, [%[acc]]                    \n"
        "ldp    q2, q3, [%[acc], #32]               \n"
        // Prologue: load first block weights & token 0 activations
        "mov    %[dp], %[sp]                        \n"
        "add    %[wp], %[sp], #64                   \n"
        "mov    %w[bi], #8                          \n"
        "ldp    q8, q9, [%[wp]]                     \n"
        "ldp    q10, q11, [%[wp], #32]              \n"
        "ldr    d5, [%[dp]], #8                     \n"
        "ldp    q16, q17, [%[x0]]                   \n"
        "add    %[wp], %[wp], #64                   \n"
        "ushr   v12.16b, v8.16b, #4                 \n"
        "ushr   v13.16b, v9.16b, #4                 \n"
        "ushr   v14.16b, v10.16b, #4                \n"
        "ushr   v15.16b, v11.16b, #4                \n"
        "and    v8.16b,  v8.16b,  v4.16b            \n"
        "and    v9.16b,  v9.16b,  v4.16b            \n"
        "and    v10.16b, v10.16b, v4.16b            \n"
        "and    v11.16b, v11.16b, v4.16b            \n"
        "fcvtl  v5.4s, v5.4h                        \n"
        "ldr    d6, [%[x0], #32]                    \n"  // x0.scale (s0), x0.sum8 (s1)
        "b      2f                                  \n"

        // Main per-block steady-state loop
        "2:                                         \n"
        "ldp    q18, q19, [%[x1]]                   \n"  // preload token 1 xlo, xhi
        // Token 0 MACs (v20..v23)
        "smull  v20.8h, v8.8b,  v16.8b              \n"
        "smull  v21.8h, v9.8b,  v16.8b              \n"
        "smull  v22.8h, v10.8b, v16.8b              \n"
        "smull  v23.8h, v11.8b, v16.8b              \n"
        "smlal2 v20.8h, v8.16b,  v16.16b            \n"
        "smlal2 v21.8h, v9.16b,  v16.16b            \n"
        "smlal2 v22.8h, v10.16b, v16.16b            \n"
        "smlal2 v23.8h, v11.16b, v16.16b            \n"
        "smlal  v20.8h, v12.8b, v17.8b              \n"
        "smlal  v21.8h, v13.8b, v17.8b              \n"
        "smlal  v22.8h, v14.8b, v17.8b              \n"
        "smlal  v23.8h, v15.8b, v17.8b              \n"
        "smlal2 v20.8h, v12.16b, v17.16b            \n"
        "smlal2 v21.8h, v13.16b, v17.16b            \n"
        "smlal2 v22.8h, v14.16b, v17.16b            \n"
        "smlal2 v23.8h, v15.16b, v17.16b            \n"
        "ldp    q16, q17, [%[x2]]                   \n"  // preload token 2 xlo, xhi
        "ldr    d7, [%[x1], #32]                    \n"  // preload x1.scale/sum8

        // Token 1 MACs (v24..v27) interleaved with Token 0 reduction (-> v0)
        "smull  v24.8h, v8.8b,  v18.8b              \n"
        "add    %[x0], %[x0], #40                   \n"
        "smull  v25.8h, v9.8b,  v18.8b              \n"
        "addp   v28.8h, v20.8h, v21.8h              \n"
        "smull  v26.8h, v10.8b, v18.8b              \n"
        "addp   v29.8h, v22.8h, v23.8h              \n"
        "smull  v27.8h, v11.8b, v18.8b              \n"
        "dup    v31.4s, v6.s[1]                     \n"  // x0.sum8
        "smlal2 v24.8h, v8.16b,  v18.16b            \n"
        "fmul   v30.4s, v5.4s,  v6.s[0]             \n"  // d * x0.scale
        "smlal2 v25.8h, v9.16b,  v18.16b            \n"
        "addp   v28.8h, v28.8h, v29.8h              \n"
        "smlal2 v26.8h, v10.16b, v18.16b            \n"
        "smlal2 v27.8h, v11.16b, v18.16b            \n"
        "saddlp v28.4s, v28.8h                      \n"
        "smlal  v24.8h, v12.8b, v19.8b              \n"
        "smlal  v25.8h, v13.8b, v19.8b              \n"
        "sub    v28.4s, v28.4s, v31.4s              \n"
        "smlal  v26.8h, v14.8b, v19.8b              \n"
        "smlal  v27.8h, v15.8b, v19.8b              \n"
        "scvtf  v28.4s, v28.4s                      \n"
        "smlal2 v24.8h, v12.16b, v19.16b            \n"
        "ldr    d6, [%[x2], #32]                    \n"  // preload x2.scale/sum8
        "smlal2 v25.8h, v13.16b, v19.16b            \n"
        "add    %[x1], %[x1], #40                   \n"
        "smlal2 v26.8h, v14.16b, v19.16b            \n"
        "smlal2 v27.8h, v15.16b, v19.16b            \n"
        "ldp    q18, q19, [%[x3]]                   \n"  // preload token 3 xlo, xhi
        "fmla   v0.4s,  v28.4s, v30.4s              \n"  // token 0 DONE

        // Token 2 MACs (v20..v23) interleaved with Token 1 reduction (-> v1)
        "smull  v20.8h, v8.8b,  v16.8b              \n"
        "addp   v28.8h, v24.8h, v25.8h              \n"
        "smull  v21.8h, v9.8b,  v16.8b              \n"
        "addp   v29.8h, v26.8h, v27.8h              \n"
        "smull  v22.8h, v10.8b, v16.8b              \n"
        "dup    v31.4s, v7.s[1]                     \n"  // x1.sum8
        "smull  v23.8h, v11.8b, v16.8b              \n"
        "fmul   v30.4s, v5.4s,  v7.s[0]             \n"  // d * x1.scale
        "smlal2 v20.8h, v8.16b,  v16.16b            \n"
        "addp   v28.8h, v28.8h, v29.8h              \n"
        "smlal2 v21.8h, v9.16b,  v16.16b            \n"
        "smlal2 v22.8h, v10.16b, v16.16b            \n"
        "saddlp v28.4s, v28.8h                      \n"
        "smlal2 v23.8h, v11.16b, v16.16b            \n"
        "smlal  v20.8h, v12.8b, v17.8b              \n"
        "sub    v28.4s, v28.4s, v31.4s              \n"
        "smlal  v21.8h, v13.8b, v17.8b              \n"
        "smlal  v22.8h, v14.8b, v17.8b              \n"
        "scvtf  v28.4s, v28.4s                      \n"
        "smlal  v23.8h, v15.8b, v17.8b              \n"
        "ldr    d7, [%[x3], #32]                    \n"  // preload x3.scale/sum8
        "smlal2 v20.8h, v12.16b, v17.16b            \n"
        "add    %[x2], %[x2], #40                   \n"
        "smlal2 v21.8h, v13.16b, v17.16b            \n"
        "smlal2 v22.8h, v14.16b, v17.16b            \n"
        "add    %[x3], %[x3], #40                   \n"
        "smlal2 v23.8h, v15.16b, v17.16b            \n"
        "fmla   v1.4s,  v28.4s, v30.4s              \n"  // token 1 DONE

        // Token 3 MACs (v24..v27) interleaved with Token 2 reduction (-> v2)
        "smull  v24.8h, v8.8b,  v18.8b              \n"
        "addp   v28.8h, v20.8h, v21.8h              \n"
        "smull  v25.8h, v9.8b,  v18.8b              \n"
        "addp   v29.8h, v22.8h, v23.8h              \n"
        "smull  v26.8h, v10.8b, v18.8b              \n"
        "dup    v31.4s, v6.s[1]                     \n"  // x2.sum8
        "smull  v27.8h, v11.8b, v18.8b              \n"
        "fmul   v30.4s, v5.4s,  v6.s[0]             \n"  // d * x2.scale
        "smlal2 v24.8h, v8.16b,  v18.16b            \n"
        "addp   v28.8h, v28.8h, v29.8h              \n"
        "smlal2 v25.8h, v9.16b,  v18.16b            \n"
        "smlal2 v26.8h, v10.16b, v18.16b            \n"
        "saddlp v28.4s, v28.8h                      \n"
        "smlal2 v27.8h, v11.16b, v18.16b            \n"
        "smlal  v24.8h, v12.8b, v19.8b              \n"
        "sub    v28.4s, v28.4s, v31.4s              \n"
        "smlal  v25.8h, v13.8b, v19.8b              \n"
        "smlal  v26.8h, v14.8b, v19.8b              \n"
        "scvtf  v28.4s, v28.4s                      \n"
        "smlal  v27.8h, v15.8b, v19.8b              \n"
        "fmul   v20.4s, v5.4s,  v7.s[0]             \n"  // t3 scale (preserve before next block)
        "smlal2 v24.8h, v12.16b, v19.16b            \n"
        "dup    v21.4s, v7.s[1]                     \n"  // t3 sum8 (preserve before next block)
        "smlal2 v25.8h, v13.16b, v19.16b            \n"
        "smlal2 v26.8h, v14.16b, v19.16b            \n"
        "smlal2 v27.8h, v15.16b, v19.16b            \n"
        "fmla   v2.4s,  v28.4s, v30.4s              \n"  // token 2 DONE

        // Loop advance & check if another block exists
        "subs   %w[bi], %w[bi], #1                  \n"
        "b.ne   3f                                  \n"
        "add    %[sp], %[sp], #576                  \n"
        "subs   %w[cnt], %w[cnt], #1                \n"
        "b.eq   4f                                  \n"
        "mov    %[dp], %[sp]                        \n"
        "add    %[wp], %[sp], #64                   \n"
        "mov    %w[bi], #8                          \n"

        // Overlap Token 3 reduction (-> v3) with NEXT block's loads & unpack!
        "3:                                         \n"
        "ldp    q8, q9, [%[wp]]                     \n"
        "addp   v28.8h, v24.8h, v25.8h              \n"
        "ldp    q10, q11, [%[wp], #32]              \n"
        "addp   v29.8h, v26.8h, v27.8h              \n"
        "ldr    d5, [%[dp]], #8                     \n"
        "ldp    q16, q17, [%[x0]]                   \n"
        "add    %[wp], %[wp], #64                   \n"
        "addp   v28.8h, v28.8h, v29.8h              \n"
        "ushr   v12.16b, v8.16b, #4                 \n"
        "ushr   v13.16b, v9.16b, #4                 \n"
        "saddlp v28.4s, v28.8h                      \n"
        "ushr   v14.16b, v10.16b, #4                \n"
        "ushr   v15.16b, v11.16b, #4                \n"
        "sub    v28.4s, v28.4s, v21.4s              \n"
        "and    v8.16b,  v8.16b,  v4.16b            \n"
        "and    v9.16b,  v9.16b,  v4.16b            \n"
        "scvtf  v28.4s, v28.4s                      \n"
        "and    v10.16b, v10.16b, v4.16b            \n"
        "and    v11.16b, v11.16b, v4.16b            \n"
        "ldr    d6, [%[x0], #32]                    \n"
        "fcvtl  v5.4s, v5.4h                        \n"
        "fmla   v3.4s,  v28.4s, v20.4s              \n"  // token 3 DONE!
        "b      2b                                  \n"

        // Epilogue: finish final block's Token 3 reduction
        "4:                                         \n"
        "addp   v28.8h, v24.8h, v25.8h              \n"
        "addp   v29.8h, v26.8h, v27.8h              \n"
        "addp   v28.8h, v28.8h, v29.8h              \n"
        "saddlp v28.4s, v28.8h                      \n"
        "sub    v28.4s, v28.4s, v21.4s              \n"
        "scvtf  v28.4s, v28.4s                      \n"
        "fmla   v3.4s,  v28.4s, v20.4s              \n"
        "stp    q0, q1, [%[acc]]                    \n"
        "stp    q2, q3, [%[acc], #32]               \n"
        : [sp] "+r"(sp), [cnt] "+r"(cnt),
          [x0] "+r"(x0), [x1] "+r"(x1), [x2] "+r"(x2), [x3] "+r"(x3),
          [wp] "=&r"(wp), [dp] "=&r"(dp), [bi] "=&r"(bi)
        : [acc] "r"(acc_ptr)
        : "cc", "memory",
          "v0", "v1", "v2", "v3", "v4", "v5", "v6", "v7",
          "v8", "v9", "v10", "v11", "v12", "v13", "v14", "v15",
          "v16", "v17", "v18", "v19", "v20", "v21", "v22", "v23",
          "v24", "v25", "v26", "v27", "v28", "v29", "v30", "v31"
    );
}

// ============================================================================
// P3.1: Hand-scheduled software-pipelined M=4 kernel on 160B BlockA8x4 layout.
// Single base pointer, 1 ldp for all 4 scales + 4 sum8, 0 spills, 0 pipeline stalls.
// ============================================================================
static inline __attribute__((noinline)) void kernel_q4_super8_accum_m4_a8x4_a53(
    const PackedQ4Super8 *__restrict__ sp, int n_sp,
    const BlockA8x4 *__restrict__ x4, float32x4_t acc[4]) {
    if (n_sp <= 0) return;
    float *acc_ptr = reinterpret_cast<float *>(acc);
    const uint8_t *wp;
    const uint16_t *dp;
    int bi;
    int cnt = n_sp;

    asm volatile(
        "movi   v4.16b, #0x0f                       \n"
        "ldp    q0, q1, [%[acc]]                    \n"
        "ldp    q2, q3, [%[acc], #32]               \n"
        "mov    %[dp], %[sp]                        \n"
        "add    %[wp], %[sp], #64                   \n"
        "mov    %w[bi], #8                          \n"
        "ldp    q8, q9, [%[wp]]                     \n"
        "ldp    q10, q11, [%[wp], #32]              \n"
        "ldr    d5, [%[dp]], #8                     \n"
        "ldp    q16, q17, [%[x4]]                   \n"
        "ldp    q6, q7, [%[x4], #128]               \n"  // scale[0..3], sum8[0..3]
        "add    %[wp], %[wp], #64                   \n"
        "ushr   v12.16b, v8.16b, #4                 \n"
        "ushr   v13.16b, v9.16b, #4                 \n"
        "ushr   v14.16b, v10.16b, #4                \n"
        "ushr   v15.16b, v11.16b, #4                \n"
        "and    v8.16b,  v8.16b,  v4.16b            \n"
        "and    v9.16b,  v9.16b,  v4.16b            \n"
        "and    v10.16b, v10.16b, v4.16b            \n"
        "and    v11.16b, v11.16b, v4.16b            \n"
        "fcvtl  v5.4s, v5.4h                        \n"
        "b      2f                                  \n"

        "2:                                         \n"
        "ldp    q18, q19, [%[x4], #32]              \n"  // preload token 1
        // Token 0 MACs (v20..v23)
        "smull  v20.8h, v8.8b,  v16.8b              \n"
        "smull  v21.8h, v9.8b,  v16.8b              \n"
        "smull  v22.8h, v10.8b, v16.8b              \n"
        "smull  v23.8h, v11.8b, v16.8b              \n"
        "smlal2 v20.8h, v8.16b,  v16.16b            \n"
        "smlal2 v21.8h, v9.16b,  v16.16b            \n"
        "smlal2 v22.8h, v10.16b, v16.16b            \n"
        "smlal2 v23.8h, v11.16b, v16.16b            \n"
        "smlal  v20.8h, v12.8b, v17.8b              \n"
        "smlal  v21.8h, v13.8b, v17.8b              \n"
        "smlal  v22.8h, v14.8b, v17.8b              \n"
        "smlal  v23.8h, v15.8b, v17.8b              \n"
        "smlal2 v20.8h, v12.16b, v17.16b            \n"
        "smlal2 v21.8h, v13.16b, v17.16b            \n"
        "smlal2 v22.8h, v14.16b, v17.16b            \n"
        "smlal2 v23.8h, v15.16b, v17.16b            \n"
        "ldp    q16, q17, [%[x4], #64]              \n"  // preload token 2

        // Token 1 MACs (v24..v27) interleaved with Token 0 reduction (-> v0)
        "smull  v24.8h, v8.8b,  v18.8b              \n"
        "addp   v28.8h, v20.8h, v21.8h              \n"
        "smull  v25.8h, v9.8b,  v18.8b              \n"
        "addp   v29.8h, v22.8h, v23.8h              \n"
        "smull  v26.8h, v10.8b, v18.8b              \n"
        "dup    v31.4s, v7.s[0]                     \n"
        "smull  v27.8h, v11.8b, v18.8b              \n"
        "fmul   v30.4s, v5.4s,  v6.s[0]             \n"
        "smlal2 v24.8h, v8.16b,  v18.16b            \n"
        "addp   v28.8h, v28.8h, v29.8h              \n"
        "smlal2 v25.8h, v9.16b,  v18.16b            \n"
        "smlal2 v26.8h, v10.16b, v18.16b            \n"
        "saddlp v28.4s, v28.8h                      \n"
        "smlal2 v27.8h, v11.16b, v18.16b            \n"
        "smlal  v24.8h, v12.8b, v19.8b              \n"
        "sub    v28.4s, v28.4s, v31.4s              \n"
        "smlal  v25.8h, v13.8b, v19.8b              \n"
        "smlal  v26.8h, v14.8b, v19.8b              \n"
        "scvtf  v28.4s, v28.4s                      \n"
        "smlal  v27.8h, v15.8b, v19.8b              \n"
        "smlal2 v24.8h, v12.16b, v19.16b            \n"
        "smlal2 v25.8h, v13.16b, v19.16b            \n"
        "smlal2 v26.8h, v14.16b, v19.16b            \n"
        "smlal2 v27.8h, v15.16b, v19.16b            \n"
        "ldp    q18, q19, [%[x4], #96]              \n"  // preload token 3
        "add    %[x4], %[x4], #160                  \n"  // advance x4
        "fmla   v0.4s,  v28.4s, v30.4s              \n"

        // Token 2 MACs (v20..v23) interleaved with Token 1 reduction (-> v1)
        "smull  v20.8h, v8.8b,  v16.8b              \n"
        "addp   v28.8h, v24.8h, v25.8h              \n"
        "smull  v21.8h, v9.8b,  v16.8b              \n"
        "addp   v29.8h, v26.8h, v27.8h              \n"
        "smull  v22.8h, v10.8b, v16.8b              \n"
        "dup    v31.4s, v7.s[1]                     \n"
        "smull  v23.8h, v11.8b, v16.8b              \n"
        "fmul   v30.4s, v5.4s,  v6.s[1]             \n"
        "smlal2 v20.8h, v8.16b,  v16.16b            \n"
        "addp   v28.8h, v28.8h, v29.8h              \n"
        "smlal2 v21.8h, v9.16b,  v16.16b            \n"
        "smlal2 v22.8h, v10.16b, v16.16b            \n"
        "saddlp v28.4s, v28.8h                      \n"
        "smlal2 v23.8h, v11.16b, v16.16b            \n"
        "smlal  v20.8h, v12.8b, v17.8b              \n"
        "sub    v28.4s, v28.4s, v31.4s              \n"
        "smlal  v21.8h, v13.8b, v17.8b              \n"
        "smlal  v22.8h, v14.8b, v17.8b              \n"
        "scvtf  v28.4s, v28.4s                      \n"
        "smlal  v23.8h, v15.8b, v17.8b              \n"
        "smlal2 v20.8h, v12.16b, v17.16b            \n"
        "smlal2 v21.8h, v13.16b, v17.16b            \n"
        "smlal2 v22.8h, v14.16b, v17.16b            \n"
        "smlal2 v23.8h, v15.16b, v17.16b            \n"
        "fmla   v1.4s,  v28.4s, v30.4s              \n"

        // Token 3 MACs (v24..v27) interleaved with Token 2 reduction (-> v2)
        "smull  v24.8h, v8.8b,  v18.8b              \n"
        "addp   v28.8h, v20.8h, v21.8h              \n"
        "smull  v25.8h, v9.8b,  v18.8b              \n"
        "addp   v29.8h, v22.8h, v23.8h              \n"
        "smull  v26.8h, v10.8b, v18.8b              \n"
        "dup    v31.4s, v7.s[2]                     \n"
        "smull  v27.8h, v11.8b, v18.8b              \n"
        "fmul   v30.4s, v5.4s,  v6.s[2]             \n"
        "smlal2 v24.8h, v8.16b,  v18.16b            \n"
        "addp   v28.8h, v28.8h, v29.8h              \n"
        "smlal2 v25.8h, v9.16b,  v18.16b            \n"
        "smlal2 v26.8h, v10.16b, v18.16b            \n"
        "saddlp v28.4s, v28.8h                      \n"
        "smlal2 v27.8h, v11.16b, v18.16b            \n"
        "smlal  v24.8h, v12.8b, v19.8b              \n"
        "sub    v28.4s, v28.4s, v31.4s              \n"
        "smlal  v25.8h, v13.8b, v19.8b              \n"
        "smlal  v26.8h, v14.8b, v19.8b              \n"
        "scvtf  v28.4s, v28.4s                      \n"
        "smlal  v27.8h, v15.8b, v19.8b              \n"
        "fmul   v20.4s, v5.4s,  v6.s[3]             \n"  // t3 scale
        "smlal2 v24.8h, v12.16b, v19.16b            \n"
        "dup    v21.4s, v7.s[3]                     \n"  // t3 sum8
        "smlal2 v25.8h, v13.16b, v19.16b            \n"
        "smlal2 v26.8h, v14.16b, v19.16b            \n"
        "smlal2 v27.8h, v15.16b, v19.16b            \n"
        "fmla   v2.4s,  v28.4s, v30.4s              \n"

        "subs   %w[bi], %w[bi], #1                  \n"
        "b.ne   3f                                  \n"
        "add    %[sp], %[sp], #576                  \n"
        "subs   %w[cnt], %w[cnt], #1                \n"
        "b.eq   4f                                  \n"
        "mov    %[dp], %[sp]                        \n"
        "add    %[wp], %[sp], #64                   \n"
        "mov    %w[bi], #8                          \n"

        // Overlap Token 3 reduction (-> v3) with NEXT block's loads & unpack!
        "3:                                         \n"
        "ldp    q8, q9, [%[wp]]                     \n"
        "addp   v28.8h, v24.8h, v25.8h              \n"
        "ldp    q10, q11, [%[wp], #32]              \n"
        "addp   v29.8h, v26.8h, v27.8h              \n"
        "ldr    d5, [%[dp]], #8                     \n"
        "ldp    q16, q17, [%[x4]]                   \n"
        "addp   v28.8h, v28.8h, v29.8h              \n"
        "ldp    q6, q7, [%[x4], #128]               \n"
        "add    %[wp], %[wp], #64                   \n"
        "ushr   v12.16b, v8.16b, #4                 \n"
        "ushr   v13.16b, v9.16b, #4                 \n"
        "saddlp v28.4s, v28.8h                      \n"
        "ushr   v14.16b, v10.16b, #4                \n"
        "ushr   v15.16b, v11.16b, #4                \n"
        "sub    v28.4s, v28.4s, v21.4s              \n"
        "and    v8.16b,  v8.16b,  v4.16b            \n"
        "and    v9.16b,  v9.16b,  v4.16b            \n"
        "scvtf  v28.4s, v28.4s                      \n"
        "and    v10.16b, v10.16b, v4.16b            \n"
        "and    v11.16b, v11.16b, v4.16b            \n"
        "fcvtl  v5.4s, v5.4h                        \n"
        "fmla   v3.4s,  v28.4s, v20.4s              \n"
        "b      2b                                  \n"

        "4:                                         \n"
        "addp   v28.8h, v24.8h, v25.8h              \n"
        "addp   v29.8h, v26.8h, v27.8h              \n"
        "addp   v28.8h, v28.8h, v29.8h              \n"
        "saddlp v28.4s, v28.8h                      \n"
        "sub    v28.4s, v28.4s, v21.4s              \n"
        "scvtf  v28.4s, v28.4s                      \n"
        "fmla   v3.4s,  v28.4s, v20.4s              \n"
        "stp    q0, q1, [%[acc]]                    \n"
        "stp    q2, q3, [%[acc], #32]               \n"
        : [sp] "+r"(sp), [cnt] "+r"(cnt), [x4] "+r"(x4),
          [wp] "=&r"(wp), [dp] "=&r"(dp), [bi] "=&r"(bi)
        : [acc] "r"(acc_ptr)
        : "cc", "memory",
          "v0", "v1", "v2", "v3", "v4", "v5", "v6", "v7",
          "v8", "v9", "v10", "v11", "v12", "v13", "v14", "v15",
          "v16", "v17", "v18", "v19", "v20", "v21", "v22", "v23",
          "v24", "v25", "v26", "v27", "v28", "v29", "v30", "v31"
    );
}

// ============================================================================
// Zero-spill hand-scheduled Signed-W M=8 kernel on two BlockA8x4 arrays (8 tokens).
// Unpacks each 4x32 Q4 weight block ONCE into signed [-8..+7] (eliminating all 8x
// dup+sub sum8 ops and sum8 loads) and fully pipelines every token's reduction inside
// the next token's 16 smull/smlal/smlal2 instructions (ZERO pipeline stalls!).
// Exact integer identity: sum((w_i - 8)*x_i) == sum(w_i*x_i) - 8*sum(x_i) => 0 logit diff!
// ============================================================================
static inline __attribute__((noinline)) void kernel_q4_super8_accum_m8_a8x4_a53(
    const PackedQ4Super8 *__restrict__ sp, int n_sp,
    const BlockA8x4 *__restrict__ xa, const BlockA8x4 *__restrict__ xb,
    float32x4_t acc[8]) {
    if (n_sp <= 0) return;
    float *acc_ptr = reinterpret_cast<float *>(acc);
    const uint8_t *wp;
    const uint16_t *dp;
    int bi;
    int cnt = n_sp;

    // Register map (exact 32 NEON regs, ZERO spills inside loop!):
    //  v0..v7   : acc[0..7]
    //  v8..v11  : l0..l3 (signed [-8..+7] low nibbles)
    //  v12..v15 : h0..h3 (signed [-8..+7] high nibbles)
    //  v16      : mask0f (0x0F)
    //  v17      : d (4x FP32 weight scales)
    //  v18      : scales[0..3] (loaded once for xa, once for xb)
    //  v19      : const8 (0x08 x 16)
    //  v20, v21 : current token xlo, xhi
    //  v22..v25 : Set A products (even tokens 0,2,4,6)
    //  v26..v29 : Set B products (odd  tokens 1,3,5,7)
    //  v30, v31 : reduction temps (rA, rB / sc)
    asm volatile(
        "movi   v16.16b, #0x0f                      \n"
        "movi   v19.16b, #8                         \n"
        "ldp    q0, q1, [%[acc]]                    \n"
        "ldp    q2, q3, [%[acc], #32]               \n"
        "ldp    q4, q5, [%[acc], #64]               \n"
        "ldp    q6, q7, [%[acc], #96]               \n"
        "mov    %[dp], %[sp]                        \n"
        "add    %[wp], %[sp], #64                   \n"
        "mov    %w[bi], #8                          \n"
        "ldp    q8, q9, [%[wp]]                     \n"
        "ldp    q10, q11, [%[wp], #32]              \n"
        "ldr    d17, [%[dp]], #8                    \n"
        "ldp    q20, q21, [%[xa]]                   \n"
        "ldr    q18, [%[xa], #128]                  \n"
        "add    %[wp], %[wp], #64                   \n"
        "ushr   v12.16b, v8.16b, #4                 \n"
        "ushr   v13.16b, v9.16b, #4                 \n"
        "ushr   v14.16b, v10.16b, #4                \n"
        "ushr   v15.16b, v11.16b, #4                \n"
        "and    v8.16b,  v8.16b,  v16.16b           \n"
        "and    v9.16b,  v9.16b,  v16.16b           \n"
        "and    v10.16b, v10.16b, v16.16b           \n"
        "and    v11.16b, v11.16b, v16.16b           \n"
        "sub    v12.16b, v12.16b, v19.16b           \n"
        "sub    v13.16b, v13.16b, v19.16b           \n"
        "sub    v14.16b, v14.16b, v19.16b           \n"
        "sub    v15.16b, v15.16b, v19.16b           \n"
        "sub    v8.16b,  v8.16b,  v19.16b           \n"
        "sub    v9.16b,  v9.16b,  v19.16b           \n"
        "sub    v10.16b, v10.16b, v19.16b           \n"
        "sub    v11.16b, v11.16b, v19.16b           \n"
        "fcvtl  v17.4s, v17.4h                      \n"
        "b      2f                                  \n"

        "2:                                         \n"
        // --- Token 0 MACs (v22..v25) ---
        "smull  v22.8h, v8.8b,  v20.8b              \n"
        "smull  v23.8h, v9.8b,  v20.8b              \n"
        "smull  v24.8h, v10.8b, v20.8b              \n"
        "smull  v25.8h, v11.8b, v20.8b              \n"
        "smlal2 v22.8h, v8.16b,  v20.16b            \n"
        "smlal2 v23.8h, v9.16b,  v20.16b            \n"
        "smlal2 v24.8h, v10.16b, v20.16b            \n"
        "smlal2 v25.8h, v11.16b, v20.16b            \n"
        "smlal  v22.8h, v12.8b, v21.8b              \n"
        "smlal  v23.8h, v13.8b, v21.8b              \n"
        "smlal  v24.8h, v14.8b, v21.8b              \n"
        "smlal  v25.8h, v15.8b, v21.8b              \n"
        "smlal2 v22.8h, v12.16b, v21.16b            \n"
        "smlal2 v23.8h, v13.16b, v21.16b            \n"
        "smlal2 v24.8h, v14.16b, v21.16b            \n"
        "smlal2 v25.8h, v15.16b, v21.16b            \n"
        "ldp    q20, q21, [%[xa], #32]              \n"  // load token 1 xlo, xhi

        // --- Token 1 MACs (v26..v29) + Token 0 full reduction (-> v0) ---
        "addp   v30.8h, v22.8h, v23.8h              \n"
        "addp   v31.8h, v24.8h, v25.8h              \n"
        "smull  v26.8h, v8.8b,  v20.8b              \n"
        "smull  v27.8h, v9.8b,  v20.8b              \n"
        "smull  v28.8h, v10.8b, v20.8b              \n"
        "addp   v30.8h, v30.8h, v31.8h              \n"
        "smull  v29.8h, v11.8b, v20.8b              \n"
        "smlal2 v26.8h, v8.16b,  v20.16b            \n"
        "smlal2 v27.8h, v9.16b,  v20.16b            \n"
        "saddlp v30.4s, v30.8h                      \n"
        "smlal2 v28.8h, v10.16b, v20.16b            \n"
        "smlal2 v29.8h, v11.16b, v20.16b            \n"
        "fmul   v31.4s, v17.4s, v18.s[0]            \n"
        "smlal  v26.8h, v12.8b, v21.8b              \n"
        "scvtf  v30.4s, v30.4s                      \n"
        "smlal  v27.8h, v13.8b, v21.8b              \n"
        "smlal  v28.8h, v14.8b, v21.8b              \n"
        "smlal  v29.8h, v15.8b, v21.8b              \n"
        "smlal2 v26.8h, v12.16b, v21.16b            \n"
        "fmla   v0.4s,  v30.4s, v31.4s              \n"
        "smlal2 v27.8h, v13.16b, v21.16b            \n"
        "smlal2 v28.8h, v14.16b, v21.16b            \n"
        "smlal2 v29.8h, v15.16b, v21.16b            \n"
        "ldp    q20, q21, [%[xa], #64]              \n"  // load token 2 xlo, xhi

        // --- Token 2 MACs (v22..v25) + Token 1 full reduction (-> v1) ---
        "addp   v30.8h, v26.8h, v27.8h              \n"
        "addp   v31.8h, v28.8h, v29.8h              \n"
        "smull  v22.8h, v8.8b,  v20.8b              \n"
        "smull  v23.8h, v9.8b,  v20.8b              \n"
        "smull  v24.8h, v10.8b, v20.8b              \n"
        "addp   v30.8h, v30.8h, v31.8h              \n"
        "smull  v25.8h, v11.8b, v20.8b              \n"
        "smlal2 v22.8h, v8.16b,  v20.16b            \n"
        "smlal2 v23.8h, v9.16b,  v20.16b            \n"
        "saddlp v30.4s, v30.8h                      \n"
        "smlal2 v24.8h, v10.16b, v20.16b            \n"
        "smlal2 v25.8h, v11.16b, v20.16b            \n"
        "fmul   v31.4s, v17.4s, v18.s[1]            \n"
        "smlal  v22.8h, v12.8b, v21.8b              \n"
        "scvtf  v30.4s, v30.4s                      \n"
        "smlal  v23.8h, v13.8b, v21.8b              \n"
        "smlal  v24.8h, v14.8b, v21.8b              \n"
        "smlal  v25.8h, v15.8b, v21.8b              \n"
        "smlal2 v22.8h, v12.16b, v21.16b            \n"
        "fmla   v1.4s,  v30.4s, v31.4s              \n"
        "smlal2 v23.8h, v13.16b, v21.16b            \n"
        "smlal2 v24.8h, v14.16b, v21.16b            \n"
        "smlal2 v25.8h, v15.16b, v21.16b            \n"
        "ldp    q20, q21, [%[xa], #96]              \n"  // load token 3 xlo, xhi

        // --- Token 3 MACs (v26..v29) + Token 2 full reduction (-> v2) ---
        "addp   v30.8h, v22.8h, v23.8h              \n"
        "add    %[xa], %[xa], #160                  \n"
        "addp   v31.8h, v24.8h, v25.8h              \n"
        "smull  v26.8h, v8.8b,  v20.8b              \n"
        "smull  v27.8h, v9.8b,  v20.8b              \n"
        "smull  v28.8h, v10.8b, v20.8b              \n"
        "addp   v30.8h, v30.8h, v31.8h              \n"
        "smull  v29.8h, v11.8b, v20.8b              \n"
        "smlal2 v26.8h, v8.16b,  v20.16b            \n"
        "smlal2 v27.8h, v9.16b,  v20.16b            \n"
        "saddlp v30.4s, v30.8h                      \n"
        "smlal2 v28.8h, v10.16b, v20.16b            \n"
        "smlal2 v29.8h, v11.16b, v20.16b            \n"
        "fmul   v31.4s, v17.4s, v18.s[2]            \n"
        "smlal  v26.8h, v12.8b, v21.8b              \n"
        "scvtf  v30.4s, v30.4s                      \n"
        "smlal  v27.8h, v13.8b, v21.8b              \n"
        "smlal  v28.8h, v14.8b, v21.8b              \n"
        "smlal  v29.8h, v15.8b, v21.8b              \n"
        "smlal2 v26.8h, v12.16b, v21.16b            \n"
        "fmla   v2.4s,  v30.4s, v31.4s              \n"
        "smlal2 v27.8h, v13.16b, v21.16b            \n"
        "smlal2 v28.8h, v14.16b, v21.16b            \n"
        "smlal2 v29.8h, v15.16b, v21.16b            \n"
        "ldp    q20, q21, [%[xb]]                   \n"  // load token 4 xlo, xhi

        // --- Token 4 MACs (v22..v25) + Token 3 full reduction (-> v3) + load xb scales ---
        "addp   v30.8h, v26.8h, v27.8h              \n"
        "addp   v31.8h, v28.8h, v29.8h              \n"
        "smull  v22.8h, v8.8b,  v20.8b              \n"
        "smull  v23.8h, v9.8b,  v20.8b              \n"
        "smull  v24.8h, v10.8b, v20.8b              \n"
        "addp   v30.8h, v30.8h, v31.8h              \n"
        "smull  v25.8h, v11.8b, v20.8b              \n"
        "smlal2 v22.8h, v8.16b,  v20.16b            \n"
        "smlal2 v23.8h, v9.16b,  v20.16b            \n"
        "saddlp v30.4s, v30.8h                      \n"
        "smlal2 v24.8h, v10.16b, v20.16b            \n"
        "smlal2 v25.8h, v11.16b, v20.16b            \n"
        "fmul   v31.4s, v17.4s, v18.s[3]            \n"  // t3 scale from xa
        "smlal  v22.8h, v12.8b, v21.8b              \n"
        "scvtf  v30.4s, v30.4s                      \n"
        "ldr    q18, [%[xb], #128]                  \n"  // load xb scales[4..7] (dual-issues!)
        "smlal  v23.8h, v13.8b, v21.8b              \n"
        "smlal  v24.8h, v14.8b, v21.8b              \n"
        "smlal  v25.8h, v15.8b, v21.8b              \n"
        "smlal2 v22.8h, v12.16b, v21.16b            \n"
        "fmla   v3.4s,  v30.4s, v31.4s              \n"
        "smlal2 v23.8h, v13.16b, v21.16b            \n"
        "smlal2 v24.8h, v14.16b, v21.16b            \n"
        "smlal2 v25.8h, v15.16b, v21.16b            \n"
        "ldp    q20, q21, [%[xb], #32]              \n"  // load token 5 xlo, xhi

        // --- Token 5 MACs (v26..v29) + Token 4 full reduction (-> v4) ---
        "addp   v30.8h, v22.8h, v23.8h              \n"
        "addp   v31.8h, v24.8h, v25.8h              \n"
        "smull  v26.8h, v8.8b,  v20.8b              \n"
        "smull  v27.8h, v9.8b,  v20.8b              \n"
        "smull  v28.8h, v10.8b, v20.8b              \n"
        "addp   v30.8h, v30.8h, v31.8h              \n"
        "smull  v29.8h, v11.8b, v20.8b              \n"
        "smlal2 v26.8h, v8.16b,  v20.16b            \n"
        "smlal2 v27.8h, v9.16b,  v20.16b            \n"
        "saddlp v30.4s, v30.8h                      \n"
        "smlal2 v28.8h, v10.16b, v20.16b            \n"
        "smlal2 v29.8h, v11.16b, v20.16b            \n"
        "fmul   v31.4s, v17.4s, v18.s[0]            \n"
        "smlal  v26.8h, v12.8b, v21.8b              \n"
        "scvtf  v30.4s, v30.4s                      \n"
        "smlal  v27.8h, v13.8b, v21.8b              \n"
        "smlal  v28.8h, v14.8b, v21.8b              \n"
        "smlal  v29.8h, v15.8b, v21.8b              \n"
        "smlal2 v26.8h, v12.16b, v21.16b            \n"
        "fmla   v4.4s,  v30.4s, v31.4s              \n"
        "smlal2 v27.8h, v13.16b, v21.16b            \n"
        "smlal2 v28.8h, v14.16b, v21.16b            \n"
        "smlal2 v29.8h, v15.16b, v21.16b            \n"
        "ldp    q20, q21, [%[xb], #64]              \n"  // load token 6 xlo, xhi

        // --- Token 6 MACs (v22..v25) + Token 5 full reduction (-> v5) ---
        "addp   v30.8h, v26.8h, v27.8h              \n"
        "addp   v31.8h, v28.8h, v29.8h              \n"
        "smull  v22.8h, v8.8b,  v20.8b              \n"
        "smull  v23.8h, v9.8b,  v20.8b              \n"
        "smull  v24.8h, v10.8b, v20.8b              \n"
        "addp   v30.8h, v30.8h, v31.8h              \n"
        "smull  v25.8h, v11.8b, v20.8b              \n"
        "smlal2 v22.8h, v8.16b,  v20.16b            \n"
        "smlal2 v23.8h, v9.16b,  v20.16b            \n"
        "saddlp v30.4s, v30.8h                      \n"
        "smlal2 v24.8h, v10.16b, v20.16b            \n"
        "smlal2 v25.8h, v11.16b, v20.16b            \n"
        "fmul   v31.4s, v17.4s, v18.s[1]            \n"
        "smlal  v22.8h, v12.8b, v21.8b              \n"
        "scvtf  v30.4s, v30.4s                      \n"
        "smlal  v23.8h, v13.8b, v21.8b              \n"
        "smlal  v24.8h, v14.8b, v21.8b              \n"
        "smlal  v25.8h, v15.8b, v21.8b              \n"
        "smlal2 v22.8h, v12.16b, v21.16b            \n"
        "fmla   v5.4s,  v30.4s, v31.4s              \n"
        "smlal2 v23.8h, v13.16b, v21.16b            \n"
        "smlal2 v24.8h, v14.16b, v21.16b            \n"
        "smlal2 v25.8h, v15.16b, v21.16b            \n"
        "ldp    q20, q21, [%[xb], #96]              \n"  // load token 7 xlo, xhi

        // --- Token 7 MACs (v26..v29) + Token 6 full reduction (-> v6) ---
        "addp   v30.8h, v22.8h, v23.8h              \n"
        "add    %[xb], %[xb], #160                  \n"
        "addp   v31.8h, v24.8h, v25.8h              \n"
        "smull  v26.8h, v8.8b,  v20.8b              \n"
        "smull  v27.8h, v9.8b,  v20.8b              \n"
        "smull  v28.8h, v10.8b, v20.8b              \n"
        "addp   v30.8h, v30.8h, v31.8h              \n"
        "smull  v29.8h, v11.8b, v20.8b              \n"
        "smlal2 v26.8h, v8.16b,  v20.16b            \n"
        "smlal2 v27.8h, v9.16b,  v20.16b            \n"
        "saddlp v30.4s, v30.8h                      \n"
        "smlal2 v28.8h, v10.16b, v20.16b            \n"
        "smlal2 v29.8h, v11.16b, v20.16b            \n"
        "fmul   v31.4s, v17.4s, v18.s[2]            \n"
        "smlal  v26.8h, v12.8b, v21.8b              \n"
        "scvtf  v30.4s, v30.4s                      \n"
        "smlal  v27.8h, v13.8b, v21.8b              \n"
        "smlal  v28.8h, v14.8b, v21.8b              \n"
        "smlal  v29.8h, v15.8b, v21.8b              \n"
        "fmul   v22.4s, v17.4s, v18.s[3]            \n"  // t7 scale saved in v22
        "smlal2 v26.8h, v12.16b, v21.16b            \n"
        "fmla   v6.4s,  v30.4s, v31.4s              \n"
        "smlal2 v27.8h, v13.16b, v21.16b            \n"
        "smlal2 v28.8h, v14.16b, v21.16b            \n"
        "smlal2 v29.8h, v15.16b, v21.16b            \n"

        "subs   %w[bi], %w[bi], #1                  \n"
        "b.ne   3f                                  \n"
        "add    %[sp], %[sp], #576                  \n"
        "subs   %w[cnt], %w[cnt], #1                \n"
        "b.eq   4f                                  \n"
        "mov    %[dp], %[sp]                        \n"
        "add    %[wp], %[sp], #64                   \n"
        "mov    %w[bi], #8                          \n"

        // Overlap Token 7 reduction (-> v7) with NEXT block's loads & signed unpack!
        "3:                                         \n"
        "ldp    q8, q9, [%[wp]]                     \n"
        "addp   v30.8h, v26.8h, v27.8h              \n"
        "ldp    q10, q11, [%[wp], #32]              \n"
        "addp   v31.8h, v28.8h, v29.8h              \n"
        "ldr    d17, [%[dp]], #8                    \n"
        "ldp    q20, q21, [%[xa]]                   \n"
        "ldr    q18, [%[xa], #128]                  \n"
        "add    %[wp], %[wp], #64                   \n"
        "ushr   v12.16b, v8.16b, #4                 \n"
        "ushr   v13.16b, v9.16b, #4                 \n"
        "addp   v30.8h, v30.8h, v31.8h              \n"
        "ushr   v14.16b, v10.16b, #4                \n"
        "ushr   v15.16b, v11.16b, #4                \n"
        "and    v8.16b,  v8.16b,  v16.16b           \n"
        "and    v9.16b,  v9.16b,  v16.16b           \n"
        "saddlp v30.4s, v30.8h                      \n"
        "and    v10.16b, v10.16b, v16.16b           \n"
        "and    v11.16b, v11.16b, v16.16b           \n"
        "sub    v12.16b, v12.16b, v19.16b           \n"
        "sub    v13.16b, v13.16b, v19.16b           \n"
        "scvtf  v30.4s, v30.4s                      \n"
        "sub    v14.16b, v14.16b, v19.16b           \n"
        "sub    v15.16b, v15.16b, v19.16b           \n"
        "sub    v8.16b,  v8.16b,  v19.16b           \n"
        "sub    v9.16b,  v9.16b,  v19.16b           \n"
        "fmla   v7.4s,  v30.4s, v22.4s              \n"
        "sub    v10.16b, v10.16b, v19.16b           \n"
        "sub    v11.16b, v11.16b, v19.16b           \n"
        "fcvtl  v17.4s, v17.4h                      \n"
        "b      2b                                  \n"

        "4:                                         \n"
        "addp   v30.8h, v26.8h, v27.8h              \n"
        "addp   v31.8h, v28.8h, v29.8h              \n"
        "addp   v30.8h, v30.8h, v31.8h              \n"
        "saddlp v30.4s, v30.8h                      \n"
        "scvtf  v30.4s, v30.4s                      \n"
        "fmla   v7.4s,  v30.4s, v22.4s              \n"
        "stp    q0, q1, [%[acc]]                    \n"
        "stp    q2, q3, [%[acc], #32]               \n"
        "stp    q4, q5, [%[acc], #64]               \n"
        "stp    q6, q7, [%[acc], #96]               \n"
        : [sp] "+r"(sp), [cnt] "+r"(cnt), [xa] "+r"(xa), [xb] "+r"(xb),
          [wp] "=&r"(wp), [dp] "=&r"(dp), [bi] "=&r"(bi)
        : [acc] "r"(acc_ptr)
        : "cc", "memory",
          "v0", "v1", "v2", "v3", "v4", "v5", "v6", "v7",
          "v8", "v9", "v10", "v11", "v12", "v13", "v14", "v15",
          "v16", "v17", "v18", "v19", "v20", "v21", "v22", "v23",
          "v24", "v25", "v26", "v27", "v28", "v29", "v30", "v31"
    );
}

#endif  // __aarch64__

}  // namespace lfm3::neon
