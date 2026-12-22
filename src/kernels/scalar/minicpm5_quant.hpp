#pragma once

#include <cstddef>
#include <cstdint>
#include <cstring>

#include "kernels/scalar/dequant.hpp"

namespace minicpm5 {
namespace scalar {

using ::e2b::scalar::fp16_to_f32;
using ::e2b::scalar::f32_to_fp16;
using ::e2b::scalar::dequant_q6_k_block;
using ::e2b::scalar::dequant_q6_k_row;
using ::e2b::scalar::dot_q6_k_f32;

// Exact GGML Q4_K block layout (256 elements, 144 bytes):
//   [0..1]   fp16 d     (super-block scale for quantized scales)
//   [2..3]   fp16 dmin  (super-block scale for quantized mins)
//   [4..15]  uint8 scales[12] (8 x 6-bit scales and 8 x 6-bit mins)
//   [16..143] uint8 qs[128]   (4 chunks of 32 bytes; low nibble = first 32, high nibble = next 32)
constexpr size_t kQ4KBlockElems = 256;
constexpr size_t kQ4KBlockBytes = 144;
constexpr size_t kQ6KBlockElems = 256;
constexpr size_t kQ6KBlockBytes = 210;

#pragma pack(push, 1)
struct BlockQ4K {
    uint16_t d;
    uint16_t dmin;
    uint8_t scales[12];
    uint8_t qs[128];
};
struct BlockQ6K {
    uint8_t ql[128];
    uint8_t qh[64];
    int8_t scales[16];
    uint16_t d;
};
#pragma pack(pop)
static_assert(sizeof(BlockQ4K) == kQ4KBlockBytes, "BlockQ4K must be 144 bytes");
static_assert(sizeof(BlockQ6K) == kQ6KBlockBytes, "BlockQ6K must be 210 bytes");

inline void get_scale_min_k4(int j, const uint8_t *scales, uint8_t &sc, uint8_t &m) {
    if (j < 4) {
        sc = scales[j] & 63u;
        m = scales[j + 4] & 63u;
    } else {
        sc = (scales[j + 4] & 0x0Fu) | ((scales[j - 4] >> 6) << 4);
        m = (scales[j + 4] >> 4) | ((scales[j] >> 6) << 4);
    }
}

inline void dequant_q4_k_block(const uint8_t *blk, float *out) {
    uint16_t d_bits = 0, dmin_bits = 0;
    std::memcpy(&d_bits, blk, 2);
    std::memcpy(&dmin_bits, blk + 2, 2);
    const float d = fp16_to_f32(d_bits);
    const float dmin = fp16_to_f32(dmin_bits);
    const uint8_t *scales = blk + 4;
    const uint8_t *q = blk + 16;

    int is = 0;
    for (int chunk = 0; chunk < 4; ++chunk) {
        uint8_t sc0 = 0, m0 = 0, sc1 = 0, m1 = 0;
        get_scale_min_k4(is + 0, scales, sc0, m0);
        get_scale_min_k4(is + 1, scales, sc1, m1);
        const float d1 = d * float(sc0);
        const float min1 = dmin * float(m0);
        const float d2 = d * float(sc1);
        const float min2 = dmin * float(m1);

        for (int l = 0; l < 32; ++l) {
            out[l] = d1 * float(q[l] & 0x0Fu) - min1;
        }
        for (int l = 0; l < 32; ++l) {
            out[32 + l] = d2 * float(q[l] >> 4) - min2;
        }
        q += 32;
        out += 64;
        is += 2;
    }
}

inline void dequant_q4_k_row(const uint8_t *row, float *out, size_t n) {
    const size_t nb = n / kQ4KBlockElems;
    for (size_t b = 0; b < nb; ++b) {
        dequant_q4_k_block(row + b * kQ4KBlockBytes, out + b * kQ4KBlockElems);
    }
}

inline float dot_q4_k_f32(const uint8_t *row, const float *x, size_t n) {
    const size_t nb = n / kQ4KBlockElems;
    float sum = 0.0f;
    for (size_t b = 0; b < nb; ++b) {
        const uint8_t *blk = row + b * kQ4KBlockBytes;
        const float *xb = x + b * kQ4KBlockElems;
        uint16_t d_bits = 0, dmin_bits = 0;
        std::memcpy(&d_bits, blk, 2);
        std::memcpy(&dmin_bits, blk + 2, 2);
        const float d = fp16_to_f32(d_bits);
        const float dmin = fp16_to_f32(dmin_bits);
        const uint8_t *scales = blk + 4;
        const uint8_t *q = blk + 16;

        int is = 0;
        for (int chunk = 0; chunk < 4; ++chunk) {
            uint8_t sc0 = 0, m0 = 0, sc1 = 0, m1 = 0;
            get_scale_min_k4(is + 0, scales, sc0, m0);
            get_scale_min_k4(is + 1, scales, sc1, m1);
            const float d1 = d * float(sc0);
            const float min1 = dmin * float(m0);
            const float d2 = d * float(sc1);
            const float min2 = dmin * float(m1);

            float qx0 = 0.0f, sx0 = 0.0f;
            float qx1 = 0.0f, sx1 = 0.0f;
            const float *x0 = xb + chunk * 64;
            const float *x1 = x0 + 32;
            for (int l = 0; l < 32; ++l) {
                const uint8_t qv = q[l];
                qx0 += float(qv & 0x0Fu) * x0[l];
                sx0 += x0[l];
                qx1 += float(qv >> 4) * x1[l];
                sx1 += x1[l];
            }
            sum += (d1 * qx0 - min1 * sx0) + (d2 * qx1 - min2 * sx1);
            q += 32;
            is += 2;
        }
    }
    return sum;
}

}  // namespace scalar
}  // namespace minicpm5
