#pragma once

#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstring>

namespace e2b::scalar {

// Exact IEEE-754 binary16 -> binary32 conversion (no hardware FP16 required).
inline float fp16_to_f32(uint16_t h) {
    uint32_t sign = uint32_t(h & 0x8000u) << 16;
    uint32_t exp = (h >> 10) & 0x1Fu;
    uint32_t mant = h & 0x03FFu;
    uint32_t f;
    if (exp == 0) {
        if (mant == 0) {
            f = sign;
        } else {
            // Subnormal
            exp = 127 - 14;
            while ((mant & 0x0400u) == 0) {
                mant <<= 1;
                --exp;
            }
            mant &= 0x03FFu;
            f = sign | (exp << 23) | (mant << 13);
        }
    } else if (exp == 31) {
        f = sign | 0x7F800000u | (mant << 13);
    } else {
        f = sign | ((exp + (127 - 15)) << 23) | (mant << 13);
    }
    float out;
    std::memcpy(&out, &f, sizeof(out));
    return out;
}

inline uint16_t f32_to_fp16(float v) {
    uint32_t f;
    std::memcpy(&f, &v, sizeof(f));
    uint32_t sign = (f >> 16) & 0x8000u;
    int32_t exp = int32_t((f >> 23) & 0xFFu) - 127 + 15;
    uint32_t mant = f & 0x007FFFFFu;
    if (exp <= 0) {
        if (exp < -10) return uint16_t(sign);
        mant |= 0x00800000u;
        uint32_t shift = uint32_t(14 - exp);
        uint32_t half = mant >> shift;
        uint32_t rem = mant & ((1u << shift) - 1u);
        uint32_t mid = 1u << (shift - 1u);
        if (rem > mid || (rem == mid && (half & 1u))) ++half;
        return uint16_t(sign | half);
    } else if (exp >= 31) {
        if (((f >> 23) & 0xFFu) == 0xFFu && mant != 0) {
            return uint16_t(sign | 0x7E00u | (mant >> 13));
        }
        return uint16_t(sign | 0x7C00u);
    }
    uint32_t half = (uint32_t(exp) << 10) | (mant >> 13);
    uint32_t rem = mant & 0x1FFFu;
    if (rem > 0x1000u || (rem == 0x1000u && (half & 1u))) ++half;
    return uint16_t(sign | half);
}

inline uint16_t read_u16_le(const uint8_t *p) {
    return uint16_t(p[0]) | (uint16_t(p[1]) << 8);
}

// Q4_0 block: 18 bytes for 32 elements.
// Bytes 0..1: FP16 scale d (may be negative).
// Bytes 2..17: 16 bytes; low nibble -> elem 0..15, high nibble -> elem 16..31.
// w[j] = d * (nibble - 8).
inline void dequant_q4_0_block(const uint8_t *blk, float *out32) {
    const float d = fp16_to_f32(read_u16_le(blk));
    const uint8_t *qs = blk + 2;
    for (int j = 0; j < 16; ++j) {
        int lo = int(qs[j] & 0x0Fu) - 8;
        int hi = int(qs[j] >> 4) - 8;
        out32[j] = d * float(lo);
        out32[j + 16] = d * float(hi);
    }
}

// Q6_K block: 210 bytes for 256 elements.
// Bytes 0..127: ql[128], 128..191: qh[64], 192..207: int8 scales[16], 208..209: FP16 d.
inline void dequant_q6_k_block(const uint8_t *blk, float *out256) {
    const uint8_t *ql = blk;
    const uint8_t *qh = blk + 128;
    const int8_t *sc = reinterpret_cast<const int8_t *>(blk + 192);
    const float d = fp16_to_f32(read_u16_le(blk + 208));
    for (int j = 0; j < 256; ++j) {
        int h = j >> 7;
        int c = (j >> 5) & 3;
        int l = j & 31;
        int lo = (ql[64 * h + 32 * (c & 1) + l] >> (4 * (c >> 1))) & 0x0F;
        int hi = (qh[32 * h + l] >> (2 * c)) & 0x03;
        int q = lo + 16 * hi - 32;
        out256[j] = d * float(sc[j >> 4]) * float(q);
    }
}

inline void dequant_f16_row(const uint8_t *src, float *out, size_t n) {
    for (size_t i = 0; i < n; ++i) {
        out[i] = fp16_to_f32(read_u16_le(src + i * 2));
    }
}

inline void dequant_q6_k_row(const uint8_t *src, float *out, size_t n) {
    size_t nb = n / 256;
    for (size_t b = 0; b < nb; ++b) {
        dequant_q6_k_block(src + b * 210, out + b * 256);
    }
}

inline void dequant_q4_0_row(const uint8_t *src, float *out, size_t n) {
    size_t nb = n / 32;
    for (size_t b = 0; b < nb; ++b) {
        dequant_q4_0_block(src + b * 18, out + b * 32);
    }
}

// Reference FP32 dot products (exact block dequantization, FP32 accumulation).
inline float dot_q4_0_f32(const uint8_t *row, const float *x, size_t k) {
    float acc = 0.0f;
    size_t nb = k / 32;
    for (size_t b = 0; b < nb; ++b) {
        const uint8_t *blk = row + b * 18;
        const float d = fp16_to_f32(read_u16_le(blk));
        const uint8_t *qs = blk + 2;
        const float *xb = x + b * 32;
        float s = 0.0f;
        for (int j = 0; j < 16; ++j) {
            int lo = int(qs[j] & 0x0Fu) - 8;
            int hi = int(qs[j] >> 4) - 8;
            s += float(lo) * xb[j] + float(hi) * xb[j + 16];
        }
        acc += d * s;
    }
    return acc;
}

inline float dot_q6_k_f32(const uint8_t *row, const float *x, size_t k) {
    float acc = 0.0f;
    size_t nb = k / 256;
    for (size_t b = 0; b < nb; ++b) {
        const uint8_t *blk = row + b * 210;
        const uint8_t *ql = blk;
        const uint8_t *qh = blk + 128;
        const int8_t *sc = reinterpret_cast<const int8_t *>(blk + 192);
        const float d = fp16_to_f32(read_u16_le(blk + 208));
        const float *xb = x + b * 256;
        float bsum = 0.0f;
        for (int sb = 0; sb < 16; ++sb) {
            float s = 0.0f;
            int base = sb * 16;
            for (int t = 0; t < 16; ++t) {
                int j = base + t;
                int h = j >> 7;
                int c = (j >> 5) & 3;
                int l = j & 31;
                int lo = (ql[64 * h + 32 * (c & 1) + l] >> (4 * (c >> 1))) & 0x0F;
                int hi = (qh[32 * h + l] >> (2 * c)) & 0x03;
                int q = lo + 16 * hi - 32;
                s += float(q) * xb[j];
            }
            bsum += float(sc[sb]) * s;
        }
        acc += d * bsum;
    }
    return acc;
}

inline float dot_f16_f32(const uint8_t *row, const float *x, size_t k) {
    float acc = 0.0f;
    for (size_t i = 0; i < k; ++i) {
        acc += fp16_to_f32(read_u16_le(row + i * 2)) * x[i];
    }
    return acc;
}

inline float dot_f32_f32(const float *a, const float *b, size_t k) {
    float acc = 0.0f;
    for (size_t i = 0; i < k; ++i) {
        acc += a[i] * b[i];
    }
    return acc;
}

}  // namespace e2b::scalar
