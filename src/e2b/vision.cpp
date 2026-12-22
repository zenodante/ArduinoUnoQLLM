#include "e2b/vision.hpp"

#include <algorithm>
#include <array>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstring>
#include <fcntl.h>
#include <stdexcept>
#include <sys/mman.h>
#include <sys/stat.h>
#include <unistd.h>

#if defined(__aarch64__)
#include <arm_neon.h>
#endif

#include "kernels/scalar/dequant.hpp"

#define STB_IMAGE_IMPLEMENTATION
#define STBI_NO_HDR
#define STBI_NO_LINEAR
#define STBI_NO_PSD
#define STBI_NO_PIC
#if defined(__clang__) || defined(__GNUC__)
#pragma GCC diagnostic push
#pragma GCC diagnostic ignored "-Wunused-function"
#pragma GCC diagnostic ignored "-Wsign-compare"
#pragma GCC diagnostic ignored "-Wunused-but-set-variable"
#pragma GCC diagnostic ignored "-Wmissing-field-initializers"
#endif
#include "../../third_party/stb_image.h"
#if defined(__clang__) || defined(__GNUC__)
#pragma GCC diagnostic pop
#endif

namespace e2b {

namespace {

using Clock = std::chrono::steady_clock;

inline double ms_since(Clock::time_point t0) {
    return std::chrono::duration<double, std::milli>(Clock::now() - t0).count();
}

template <typename Fn>
inline void pfor(ThreadPool &pool, int n, Fn &&fn) {
    if (n <= 0) return;
    pool.parallel_for([&](int tid, int nt) {
        int a = (n * tid) / nt;
        int b = (n * (tid + 1)) / nt;
        if (a < b) fn(a, b);
    });
}

inline uint64_t fnv1a_bytes(uint64_t h, const void *ptr, size_t nbytes) {
    const uint8_t *p = static_cast<const uint8_t *>(ptr);
    for (size_t i = 0; i < nbytes; ++i) {
        h ^= uint64_t(p[i]);
        h *= 1099511628211ULL;
    }
    return h;
}

inline float bf16_to_f32(uint16_t b) {
    uint32_t u = uint32_t(b) << 16;
    float f = 0.0f;
    std::memcpy(&f, &u, sizeof(f));
    return f;
}

inline float gelu_tanh(float x) {
    constexpr float kS = 0.7978845608028654f;  // sqrt(2/pi)
    constexpr float kC = 0.044715f;
    float x3 = x * x * x;
    return 0.5f * x * (1.0f + std::tanh(kS * (x + kC * x3)));
}

// Minimal GGUF v3 binary cursor for mmproj parsing
struct Cursor {
    const uint8_t *p;
    const uint8_t *end;

    template <typename T>
    T read() {
        if (size_t(end - p) < sizeof(T)) throw std::runtime_error("mmproj GGUF truncated");
        T v{};
        std::memcpy(&v, p, sizeof(T));
        p += sizeof(T);
        return v;
    }

    std::string read_str() {
        uint64_t len = read<uint64_t>();
        if (size_t(end - p) < len) throw std::runtime_error("mmproj GGUF string truncated");
        std::string s(reinterpret_cast<const char *>(p), size_t(len));
        p += len;
        return s;
    }

    void skip_val(uint32_t t) {
        switch (t) {
            case 0: case 1: case 7: p += 1; break;
            case 2: case 3: p += 2; break;
            case 4: case 5: case 6: p += 4; break;
            case 10: case 11: case 12: p += 8; break;
            case 8: (void)read_str(); break;
            case 9: {
                uint32_t at = read<uint32_t>();
                uint64_t an = read<uint64_t>();
                for (uint64_t i = 0; i < an; ++i) skip_val(at);
                break;
            }
            default: throw std::runtime_error("mmproj unknown GGUF kv type");
        }
        if (p > end) throw std::runtime_error("mmproj GGUF truncated");
    }
};

inline size_t gguf_elem_bytes(uint32_t type) {
    switch (type) {
        case 0: return 4;   // F32
        case 1: return 2;   // F16
        case 30: return 2;  // BF16
        default: return 0;
    }
}

// Exact port of transformers.models.gemma4.image_processing_gemma4.get_aspect_ratio_preserving_size
void get_aspect_ratio_preserving_size(int height, int width,
                                      int patch_size, int max_patches, int pooling_kernel_size,
                                      int &target_h, int &target_w) {
    const double total_px = double(height) * double(width);
    const double target_px = double(max_patches) * double(patch_size * patch_size);
    const double factor = std::sqrt(target_px / total_px);
    const double ideal_h = factor * double(height);
    const double ideal_w = factor * double(width);
    const int side_mult = pooling_kernel_size * patch_size;  // 48

    target_h = int(std::floor(ideal_h / double(side_mult))) * side_mult;
    target_w = int(std::floor(ideal_w / double(side_mult))) * side_mult;

    if (target_h == 0 && target_w == 0) {
        throw std::runtime_error("image aspect ratio yields 0x0 resized dimensions");
    }
    const int max_side = (max_patches / (pooling_kernel_size * pooling_kernel_size)) * side_mult;
    if (target_h == 0) {
        target_h = side_mult;
        target_w = std::min(int(std::floor(double(width) / double(height))) * side_mult, max_side);
        if (target_w == 0) target_w = side_mult;
    } else if (target_w == 0) {
        target_w = side_mult;
        target_h = std::min(int(std::floor(double(height) / double(width))) * side_mult, max_side);
        if (target_h == 0) target_h = side_mult;
    }
    if (int64_t(target_h) * int64_t(target_w) > int64_t(max_patches) * int64_t(patch_size) * int64_t(patch_size)) {
        throw std::runtime_error("resized image exceeds max_patches budget");
    }
}

// Catmull-Rom / PIL bicubic filter kernel (a = -0.5)
inline float cubic_weight(float x) {
    x = std::fabs(x);
    if (x < 1.0f) {
        return (1.5f * x - 2.5f) * x * x + 1.0f;
    }
    if (x < 2.0f) {
        return ((-0.5f * x + 2.5f) * x - 4.0f) * x + 2.0f;
    }
    return 0.0f;
}

// Separable 2-pass antialiased bicubic resize matching PILImageResampling.BICUBIC / torchvision(antialias=True).
// Input: RGB uint8 [src_h, src_w, 3]; Output: CHW float [3, dst_h, dst_w] in [-1.0, 1.0].
void resize_bicubic_antialias_chw_m11(const uint8_t *src, int src_h, int src_w,
                                      int dst_h, int dst_w, std::vector<float> &out_chw) {
    out_chw.resize(size_t(3) * size_t(dst_h) * size_t(dst_w));
    if (src_h == dst_h && src_w == dst_w) {
        const size_t plane = size_t(dst_h) * size_t(dst_w);
        for (int y = 0; y < dst_h; ++y) {
            for (int x = 0; x < dst_w; ++x) {
                const size_t si = (size_t(y) * size_t(dst_w) + size_t(x)) * 3;
                const size_t di = size_t(y) * size_t(dst_w) + size_t(x);
                out_chw[0 * plane + di] = float(src[si + 0]) * (2.0f / 255.0f) - 1.0f;
                out_chw[1 * plane + di] = float(src[si + 1]) * (2.0f / 255.0f) - 1.0f;
                out_chw[2 * plane + di] = float(src[si + 2]) * (2.0f / 255.0f) - 1.0f;
            }
        }
        return;
    }

    auto build_coeffs = [](int in_n, int out_n,
                           std::vector<int> &starts, std::vector<int> &counts,
                           std::vector<float> &weights) {
        const float scale = float(in_n) / float(out_n);
        const float support = (scale > 1.0f) ? (2.0f * scale) : 2.0f;
        const float inv_scale = (scale > 1.0f) ? (1.0f / scale) : 1.0f;
        starts.resize(size_t(out_n));
        counts.resize(size_t(out_n));
        weights.clear();
        weights.reserve(size_t(out_n) * size_t(std::ceil(2.0f * support) + 2));
        for (int i = 0; i < out_n; ++i) {
            const float center = (float(i) + 0.5f) * scale;
            const int xmin = std::max(0, int(std::floor(center - support)));
            const int xmax = std::min(in_n, int(std::ceil(center + support)));
            starts[size_t(i)] = xmin;
            counts[size_t(i)] = xmax - xmin;
            const size_t w0 = weights.size();
            float wsum = 0.0f;
            for (int j = xmin; j < xmax; ++j) {
                float w = cubic_weight((float(j) + 0.5f - center) * inv_scale);
                weights.push_back(w);
                wsum += w;
            }
            if (wsum != 0.0f) {
                const float inv = 1.0f / wsum;
                for (size_t k = w0; k < weights.size(); ++k) weights[k] *= inv;
            }
        }
    };

    std::vector<int> x_start, x_cnt, y_start, y_cnt;
    std::vector<float> x_w, y_w;
    build_coeffs(src_w, dst_w, x_start, x_cnt, x_w);
    build_coeffs(src_h, dst_h, y_start, y_cnt, y_w);

    // Horizontal pass: [src_h, dst_w, 3] in [0, 1]
    std::vector<float> tmp(size_t(src_h) * size_t(dst_w) * 3);
    for (int y = 0; y < src_h; ++y) {
        const uint8_t *srow = src + size_t(y) * size_t(src_w) * 3;
        float *drow = tmp.data() + size_t(y) * size_t(dst_w) * 3;
        size_t woff = 0;
        for (int x = 0; x < dst_w; ++x) {
            const int x0 = x_start[size_t(x)];
            const int xc = x_cnt[size_t(x)];
            float r = 0.0f, g = 0.0f, b = 0.0f;
            for (int k = 0; k < xc; ++k) {
                const float w = x_w[woff + size_t(k)];
                const uint8_t *px = srow + size_t(x0 + k) * 3;
                r += w * float(px[0]);
                g += w * float(px[1]);
                b += w * float(px[2]);
            }
            woff += size_t(xc);
            drow[size_t(x) * 3 + 0] = r * (1.0f / 255.0f);
            drow[size_t(x) * 3 + 1] = g * (1.0f / 255.0f);
            drow[size_t(x) * 3 + 2] = b * (1.0f / 255.0f);
        }
    }

    // Vertical pass: output CHW [3, dst_h, dst_w] clamped to [0, 1] then scaled to [-1, 1]
    const size_t plane = size_t(dst_h) * size_t(dst_w);
    size_t woff = 0;
    for (int y = 0; y < dst_h; ++y) {
        const int y0 = y_start[size_t(y)];
        const int yc = y_cnt[size_t(y)];
        float *out_r = out_chw.data() + 0 * plane + size_t(y) * size_t(dst_w);
        float *out_g = out_chw.data() + 1 * plane + size_t(y) * size_t(dst_w);
        float *out_b = out_chw.data() + 2 * plane + size_t(y) * size_t(dst_w);
        std::memset(out_r, 0, size_t(dst_w) * sizeof(float));
        std::memset(out_g, 0, size_t(dst_w) * sizeof(float));
        std::memset(out_b, 0, size_t(dst_w) * sizeof(float));
        for (int k = 0; k < yc; ++k) {
            const float w = y_w[woff + size_t(k)];
            const float *trow = tmp.data() + size_t(y0 + k) * size_t(dst_w) * 3;
            for (int x = 0; x < dst_w; ++x) {
                out_r[x] += w * trow[size_t(x) * 3 + 0];
                out_g[x] += w * trow[size_t(x) * 3 + 1];
                out_b[x] += w * trow[size_t(x) * 3 + 2];
            }
        }
        woff += size_t(yc);
        for (int x = 0; x < dst_w; ++x) {
            auto clamp_m11 = [](float v) {
                if (v < 0.0f) v = 0.0f;
                if (v > 1.0f) v = 1.0f;
                return 2.0f * v - 1.0f;
            };
            out_r[x] = clamp_m11(out_r[x]);
            out_g[x] = clamp_m11(out_g[x]);
            out_b[x] = clamp_m11(out_b[x]);
        }
    }
}

inline void rms_norm_rows(const float *x, const float *w, float *y, int M, int D, float eps) {
    for (int m = 0; m < M; ++m) {
        const float *xm = x + size_t(m) * size_t(D);
        float *ym = y + size_t(m) * size_t(D);
        float ss = 0.0f;
#if defined(__aarch64__)
        float32x4_t acc = vdupq_n_f32(0.0f);
        int d = 0;
        for (; d + 4 <= D; d += 4) {
            float32x4_t v = vld1q_f32(xm + d);
            acc = vfmaq_f32(acc, v, v);
        }
        ss = vaddvq_f32(acc);
        for (; d < D; ++d) ss += xm[d] * xm[d];
#else
        for (int d = 0; d < D; ++d) ss += xm[d] * xm[d];
#endif
        const float inv = 1.0f / std::sqrt(ss / float(D) + eps);
        if (w) {
#if defined(__aarch64__)
            float32x4_t vinv = vdupq_n_f32(inv);
            int d = 0;
            for (; d + 4 <= D; d += 4) {
                float32x4_t vx = vld1q_f32(xm + d);
                float32x4_t vw = vld1q_f32(w + d);
                vst1q_f32(ym + d, vmulq_f32(vmulq_f32(vx, vinv), vw));
            }
            for (; d < D; ++d) ym[d] = xm[d] * inv * w[d];
#else
            for (int d = 0; d < D; ++d) ym[d] = xm[d] * inv * w[d];
#endif
        } else {
#if defined(__aarch64__)
            float32x4_t vinv = vdupq_n_f32(inv);
            int d = 0;
            for (; d + 4 <= D; d += 4) {
                vst1q_f32(ym + d, vmulq_f32(vld1q_f32(xm + d), vinv));
            }
            for (; d < D; ++d) ym[d] = xm[d] * inv;
#else
            for (int d = 0; d < D; ++d) ym[d] = xm[d] * inv;
#endif
        }
    }
}

// Convert a K-element row of weights (BF16, F16, or F32) to FP32 using NEON when available
inline void unpack_weight_slice(const VisionTensorView &W, int row, int k0, int kc, int K, float *dst) {
    const size_t off = size_t(row) * size_t(K) + size_t(k0);
    if (W.type == 30) {  // BF16
        const uint16_t *src = W.u16() + off;
        int k = 0;
#if defined(__aarch64__)
        for (; k + 8 <= kc; k += 8) {
            uint16x8_t v = vld1q_u16(src + k);
            uint32x4_t lo = vshll_n_u16(vget_low_u16(v), 16);
            uint32x4_t hi = vshll_n_u16(vget_high_u16(v), 16);
            vst1q_f32(dst + k, vreinterpretq_f32_u32(lo));
            vst1q_f32(dst + k + 4, vreinterpretq_f32_u32(hi));
        }
#endif
        for (; k < kc; ++k) dst[k] = bf16_to_f32(src[k]);
    } else if (W.type == 1) {  // F16
        const uint16_t *src = W.u16() + off;
        for (int k = 0; k < kc; ++k) dst[k] = scalar::fp16_to_f32(src[k]);
    } else {  // F32
        std::memcpy(dst, W.f32() + off, size_t(kc) * sizeof(float));
    }
}

// High-throughput L1-tiled 4x4 NEON FP32 GEMM:
//   Y[M, N] = clamp_out( clamp_in(X[M, K]) @ W[N, K]^T )
// Converts (N_TILE=32 x K_TILE=128) weight tile from BF16/F16/F32 -> FP32 once in L1D (16 KiB),
// then streams all M tokens in register-blocked 4x4 micro-kernels (zero spills on AArch64 NEON!).
void gemm_clipped(const float *X, const ClippedLinear &lin, float *Y,
                  int M, int K, int N, float *clamped_buf, ThreadPool &pool) {
    const float *A = X;
    if (lin.has_in_clip) {
        const float lo = lin.in_min;
        const float hi = lin.in_max;
        const size_t total = size_t(M) * size_t(K);
        pfor(pool, M, [&](int m0, int m1) {
            const size_t s = size_t(m0) * size_t(K);
            const size_t e = size_t(m1) * size_t(K);
            size_t i = s;
#if defined(__aarch64__)
            float32x4_t vlo = vdupq_n_f32(lo);
            float32x4_t vhi = vdupq_n_f32(hi);
            for (; i + 4 <= e; i += 4) {
                float32x4_t v = vld1q_f32(X + i);
                v = vmaxq_f32(vlo, vminq_f32(vhi, v));
                vst1q_f32(clamped_buf + i, v);
            }
#endif
            for (; i < e; ++i) {
                float v = X[i];
                if (v < lo) v = lo;
                if (v > hi) v = hi;
                clamped_buf[i] = v;
            }
        });
        (void)total;
        A = clamped_buf;
    }

    constexpr int kNTile = 32;
    constexpr int kKTile = 128;
    const VisionTensorView &W = *lin.w;
    const int n_tiles = (N + kNTile - 1) / kNTile;

    pfor(pool, n_tiles, [&](int tb0, int tb1) {
        // Pack B tile as [K_TILE, N_TILE] transposed for contiguous 4-wide NEON loads along N!
        alignas(64) float b_tile[kKTile * kNTile];
        alignas(64) float row_tmp[kKTile];

        for (int tb = tb0; tb < tb1; ++tb) {
            const int n0 = tb * kNTile;
            const int nc = std::min(kNTile, N - n0);

            // Zero Y slice [0..M, n0..n0+nc)
            for (int m = 0; m < M; ++m) {
                std::memset(Y + size_t(m) * size_t(N) + size_t(n0), 0, size_t(nc) * sizeof(float));
            }

            for (int k0 = 0; k0 < K; k0 += kKTile) {
                const int kc = std::min(kKTile, K - k0);
                // Unpack & transpose [nc, kc] -> b_tile[kc, kNTile]
                for (int r = 0; r < nc; ++r) {
                    unpack_weight_slice(W, n0 + r, k0, kc, K, row_tmp);
                    for (int kk = 0; kk < kc; ++kk) {
                        b_tile[kk * kNTile + r] = row_tmp[kk];
                    }
                }
                for (int r = nc; r < kNTile; ++r) {
                    for (int kk = 0; kk < kc; ++kk) b_tile[kk * kNTile + r] = 0.0f;
                }

                // Micro-kernel: 4 rows of M x 4 cols of N (16 FP32 accumulators -> 4 float32x4_t rows)
                int m = 0;
#if defined(__aarch64__)
                for (; m + 4 <= M; m += 4) {
                    const float *a0 = A + size_t(m + 0) * size_t(K) + size_t(k0);
                    const float *a1 = A + size_t(m + 1) * size_t(K) + size_t(k0);
                    const float *a2 = A + size_t(m + 2) * size_t(K) + size_t(k0);
                    const float *a3 = A + size_t(m + 3) * size_t(K) + size_t(k0);
                    float *y0 = Y + size_t(m + 0) * size_t(N) + size_t(n0);
                    float *y1 = Y + size_t(m + 1) * size_t(N) + size_t(n0);
                    float *y2 = Y + size_t(m + 2) * size_t(N) + size_t(n0);
                    float *y3 = Y + size_t(m + 3) * size_t(N) + size_t(n0);

                    int j = 0;
                    for (; j + 8 <= nc; j += 8) {
                        float32x4_t c00 = vld1q_f32(y0 + j),     c01 = vld1q_f32(y0 + j + 4);
                        float32x4_t c10 = vld1q_f32(y1 + j),     c11 = vld1q_f32(y1 + j + 4);
                        float32x4_t c20 = vld1q_f32(y2 + j),     c21 = vld1q_f32(y2 + j + 4);
                        float32x4_t c30 = vld1q_f32(y3 + j),     c31 = vld1q_f32(y3 + j + 4);
                        for (int kk = 0; kk < kc; ++kk) {
                            const float *bp = b_tile + kk * kNTile + j;
                            float32x4_t b0 = vld1q_f32(bp);
                            float32x4_t b1 = vld1q_f32(bp + 4);
                            float32x4_t va0 = vdupq_n_f32(a0[kk]);
                            float32x4_t va1 = vdupq_n_f32(a1[kk]);
                            float32x4_t va2 = vdupq_n_f32(a2[kk]);
                            float32x4_t va3 = vdupq_n_f32(a3[kk]);
                            c00 = vfmaq_f32(c00, va0, b0); c01 = vfmaq_f32(c01, va0, b1);
                            c10 = vfmaq_f32(c10, va1, b0); c11 = vfmaq_f32(c11, va1, b1);
                            c20 = vfmaq_f32(c20, va2, b0); c21 = vfmaq_f32(c21, va2, b1);
                            c30 = vfmaq_f32(c30, va3, b0); c31 = vfmaq_f32(c31, va3, b1);
                        }
                        vst1q_f32(y0 + j, c00); vst1q_f32(y0 + j + 4, c01);
                        vst1q_f32(y1 + j, c10); vst1q_f32(y1 + j + 4, c11);
                        vst1q_f32(y2 + j, c20); vst1q_f32(y2 + j + 4, c21);
                        vst1q_f32(y3 + j, c30); vst1q_f32(y3 + j + 4, c31);
                    }
                    for (; j < nc; ++j) {
                        float s0 = y0[j], s1 = y1[j], s2 = y2[j], s3 = y3[j];
                        for (int kk = 0; kk < kc; ++kk) {
                            float bv = b_tile[kk * kNTile + j];
                            s0 += a0[kk] * bv;
                            s1 += a1[kk] * bv;
                            s2 += a2[kk] * bv;
                            s3 += a3[kk] * bv;
                        }
                        y0[j] = s0; y1[j] = s1; y2[j] = s2; y3[j] = s3;
                    }
                }
                for (; m < M; ++m) {
                    const float *am = A + size_t(m) * size_t(K) + size_t(k0);
                    float *ym = Y + size_t(m) * size_t(N) + size_t(n0);
                    int j = 0;
                    for (; j + 8 <= nc; j += 8) {
                        float32x4_t c0 = vld1q_f32(ym + j);
                        float32x4_t c1 = vld1q_f32(ym + j + 4);
                        for (int kk = 0; kk < kc; ++kk) {
                            const float *bp = b_tile + kk * kNTile + j;
                            float32x4_t va = vdupq_n_f32(am[kk]);
                            c0 = vfmaq_f32(c0, va, vld1q_f32(bp));
                            c1 = vfmaq_f32(c1, va, vld1q_f32(bp + 4));
                        }
                        vst1q_f32(ym + j, c0);
                        vst1q_f32(ym + j + 4, c1);
                    }
                    for (; j < nc; ++j) {
                        float s = ym[j];
                        for (int kk = 0; kk < kc; ++kk) s += am[kk] * b_tile[kk * kNTile + j];
                        ym[j] = s;
                    }
                }
#else
                for (; m < M; ++m) {
                    const float *am = A + size_t(m) * size_t(K) + size_t(k0);
                    float *ym = Y + size_t(m) * size_t(N) + size_t(n0);
                    for (int kk = 0; kk < kc; ++kk) {
                        const float av = am[kk];
                        const float *bp = b_tile + kk * kNTile;
                        for (int j = 0; j < nc; ++j) ym[j] += av * bp[j];
                    }
                }
#endif
            }

            if (lin.has_out_clip) {
                const float lo = lin.out_min;
                const float hi = lin.out_max;
                for (int m = 0; m < M; ++m) {
                    float *ym = Y + size_t(m) * size_t(N) + size_t(n0);
                    int j = 0;
#if defined(__aarch64__)
                    float32x4_t vlo = vdupq_n_f32(lo);
                    float32x4_t vhi = vdupq_n_f32(hi);
                    for (; j + 4 <= nc; j += 4) {
                        float32x4_t v = vld1q_f32(ym + j);
                        vst1q_f32(ym + j, vmaxq_f32(vlo, vminq_f32(vhi, v)));
                    }
#endif
                    for (; j < nc; ++j) {
                        if (ym[j] < lo) ym[j] = lo;
                        if (ym[j] > hi) ym[j] = hi;
                    }
                }
            }
        }
    });
}

// Apply 2D axial NEOX RoPE to [M, n_heads, 64] in-place.
// First 32 dims rotated by px (pairs j, j+16); second 32 dims rotated by py (pairs 32+j, 48+j).
void apply_2d_rope(float *x, int M, int n_heads, int head_dim,
                   const std::vector<int> &pos_x, const std::vector<int> &pos_y,
                   const std::vector<float> &cos_tbl, const std::vector<float> &sin_tbl,
                   int n_freqs) {
    const int half = head_dim / 2;  // 32
    const int qtr = head_dim / 4;   // 16
    for (int m = 0; m < M; ++m) {
        const float *cx = cos_tbl.data() + size_t(pos_x[size_t(m)]) * size_t(n_freqs);
        const float *sx = sin_tbl.data() + size_t(pos_x[size_t(m)]) * size_t(n_freqs);
        const float *cy = cos_tbl.data() + size_t(pos_y[size_t(m)]) * size_t(n_freqs);
        const float *sy = sin_tbl.data() + size_t(pos_y[size_t(m)]) * size_t(n_freqs);
        for (int h = 0; h < n_heads; ++h) {
            float *v = x + (size_t(m) * size_t(n_heads) + size_t(h)) * size_t(head_dim);
            for (int j = 0; j < qtr; ++j) {
                float a = v[j], b = v[j + qtr];
                v[j]       = a * cx[j] - b * sx[j];
                v[j + qtr] = b * cx[j] + a * sx[j];
            }
            for (int j = 0; j < qtr; ++j) {
                float a = v[half + j], b = v[half + j + qtr];
                v[half + j]       = a * cy[j] - b * sy[j];
                v[half + j + qtr] = b * cy[j] + a * sy[j];
            }
        }
    }
}

// Memory-lean bidirectional online-softmax FlashAttention for [M, 12, 64] (scaling = 1.0).
// Parallelized across the 12 heads -> zero O(M^2) memory allocation even at 1120 soft tokens (M=10080)!
void vision_flash_attention(const float *Q, const float *K, const float *V, float *O,
                            int M, int n_heads, int head_dim, ThreadPool &pool) {
    constexpr int kKTile = 128;
    const size_t stride = size_t(n_heads) * size_t(head_dim);

    pfor(pool, n_heads, [&](int h0, int h1) {
        std::vector<float> kh(size_t(M) * size_t(head_dim));
        std::vector<float> vh(size_t(M) * size_t(head_dim));
        alignas(64) float scores[kKTile];
        alignas(64) float acc[64];

        for (int h = h0; h < h1; ++h) {
            // Gather head K/V contiguously for cache-friendly inner loop
            const size_t hoff = size_t(h) * size_t(head_dim);
            for (int j = 0; j < M; ++j) {
                std::memcpy(kh.data() + size_t(j) * size_t(head_dim), K + size_t(j) * stride + hoff,
                            size_t(head_dim) * sizeof(float));
                std::memcpy(vh.data() + size_t(j) * size_t(head_dim), V + size_t(j) * stride + hoff,
                            size_t(head_dim) * sizeof(float));
            }

            for (int i = 0; i < M; ++i) {
                const float *qi = Q + size_t(i) * stride + hoff;
                float m_cur = -1e30f;
                float l_cur = 0.0f;
                std::memset(acc, 0, size_t(head_dim) * sizeof(float));

                for (int j0 = 0; j0 < M; j0 += kKTile) {
                    const int jc = std::min(kKTile, M - j0);
                    float m_blk = -1e30f;
                    for (int k = 0; k < jc; ++k) {
                        const float *kj = kh.data() + size_t(j0 + k) * size_t(head_dim);
                        float dot = 0.0f;
#if defined(__aarch64__)
                        float32x4_t s0 = vdupq_n_f32(0.0f), s1 = vdupq_n_f32(0.0f);
                        for (int d = 0; d < 64; d += 8) {
                            s0 = vfmaq_f32(s0, vld1q_f32(qi + d), vld1q_f32(kj + d));
                            s1 = vfmaq_f32(s1, vld1q_f32(qi + d + 4), vld1q_f32(kj + d + 4));
                        }
                        dot = vaddvq_f32(vaddq_f32(s0, s1));
#else
                        for (int d = 0; d < head_dim; ++d) dot += qi[d] * kj[d];
#endif
                        scores[k] = dot;
                        if (dot > m_blk) m_blk = dot;
                    }

                    const float m_new = std::max(m_cur, m_blk);
                    const float rescale = (l_cur > 0.0f) ? std::exp(m_cur - m_new) : 0.0f;
                    if (l_cur > 0.0f) {
                        l_cur *= rescale;
#if defined(__aarch64__)
                        float32x4_t vr = vdupq_n_f32(rescale);
                        for (int d = 0; d < 64; d += 4) {
                            vst1q_f32(acc + d, vmulq_f32(vld1q_f32(acc + d), vr));
                        }
#else
                        for (int d = 0; d < head_dim; ++d) acc[d] *= rescale;
#endif
                    }

                    for (int k = 0; k < jc; ++k) {
                        const float w = std::exp(scores[k] - m_new);
                        l_cur += w;
                        const float *vj = vh.data() + size_t(j0 + k) * size_t(head_dim);
#if defined(__aarch64__)
                        float32x4_t vw = vdupq_n_f32(w);
                        for (int d = 0; d < 64; d += 4) {
                            vst1q_f32(acc + d, vfmaq_f32(vld1q_f32(acc + d), vw, vld1q_f32(vj + d)));
                        }
#else
                        for (int d = 0; d < head_dim; ++d) acc[d] += w * vj[d];
#endif
                    }
                    m_cur = m_new;
                }

                const float inv_l = 1.0f / l_cur;
                float *oi = O + size_t(i) * stride + hoff;
                for (int d = 0; d < head_dim; ++d) oi[d] = acc[d] * inv_l;
            }
        }
    });
}

}  // namespace

VisionEncoder::~VisionEncoder() {
    close();
}

void VisionEncoder::close() {
    if (base_ && base_ != MAP_FAILED) {
        munmap(base_, file_size_);
    }
    base_ = nullptr;
    if (fd_ >= 0) ::close(fd_);
    fd_ = -1;
    file_size_ = 0;
    tensors_.clear();
    layers_.clear();
    patch_embd_ = pos_embd_ = std_bias_ = std_scale_ = mm_proj_ = nullptr;
}

const VisionTensorView *VisionEncoder::find_tensor(const std::string &name) const {
    for (const auto &t : tensors_) {
        if (t.name == name) return &t;
    }
    return nullptr;
}

ClippedLinear VisionEncoder::bind_clipped(const std::string &prefix) const {
    ClippedLinear cl{};
    cl.w = find_tensor(prefix + ".weight");
    if (!cl.w) throw std::runtime_error("mmproj missing vision tensor: " + prefix + ".weight");
    if (const auto *t = find_tensor(prefix + ".input_min")) {
        cl.in_min = *t->f32();
        cl.has_in_clip = true;
    }
    if (const auto *t = find_tensor(prefix + ".input_max")) {
        cl.in_max = *t->f32();
        cl.has_in_clip = true;
    }
    if (const auto *t = find_tensor(prefix + ".output_min")) {
        cl.out_min = *t->f32();
        cl.has_out_clip = true;
    }
    if (const auto *t = find_tensor(prefix + ".output_max")) {
        cl.out_max = *t->f32();
        cl.has_out_clip = true;
    }
    return cl;
}

void VisionEncoder::init(const std::string &mmproj_path) {
    close();
    auto t0 = Clock::now();

    fd_ = ::open(mmproj_path.c_str(), O_RDONLY);
    if (fd_ < 0) throw std::runtime_error("failed to open mmproj GGUF: " + mmproj_path);
    struct stat st{};
    if (fstat(fd_, &st) != 0 || st.st_size <= 24) {
        close();
        throw std::runtime_error("invalid mmproj file: " + mmproj_path);
    }
    file_size_ = size_t(st.st_size);
    void *m = mmap(nullptr, file_size_, PROT_READ, MAP_PRIVATE, fd_, 0);
    if (m == MAP_FAILED) {
        close();
        throw std::runtime_error("mmap failed for mmproj: " + mmproj_path);
    }
    base_ = static_cast<uint8_t *>(m);

    Cursor cur{base_, base_ + file_size_};
    if (std::memcmp(cur.p, "GGUF", 4) != 0) {
        close();
        throw std::runtime_error("mmproj is not a valid GGUF file: " + mmproj_path);
    }
    cur.p += 4;
    uint32_t ver = cur.read<uint32_t>();
    if (ver != 3) {
        close();
        throw std::runtime_error("unsupported mmproj GGUF version");
    }
    uint64_t n_tensors = cur.read<uint64_t>();
    uint64_t n_kv = cur.read<uint64_t>();

    uint32_t alignment = 32;
    for (uint64_t i = 0; i < n_kv; ++i) {
        std::string k = cur.read_str();
        uint32_t ty = cur.read<uint32_t>();
        if (k == "general.alignment" && ty == 4) alignment = cur.read<uint32_t>();
        else if (k == "clip.vision.embedding_length" && ty == 4) hidden_size_ = int(cur.read<uint32_t>());
        else if (k == "clip.vision.feed_forward_length" && ty == 4) ffn_size_ = int(cur.read<uint32_t>());
        else if (k == "clip.vision.block_count" && ty == 4) num_layers_ = int(cur.read<uint32_t>());
        else if (k == "clip.vision.attention.head_count" && ty == 4) num_heads_ = int(cur.read<uint32_t>());
        else if (k == "clip.vision.patch_size" && ty == 4) patch_size_ = int(cur.read<uint32_t>());
        else if (k == "clip.vision.projection_dim" && ty == 4) proj_dim_ = int(cur.read<uint32_t>());
        else if (k == "clip.vision.attention.layer_norm_epsilon" && ty == 6) eps_ = cur.read<float>();
        else if (k == "clip.vision.pooling_kernel_size" && ty == 4) pooling_kernel_ = int(cur.read<uint32_t>());
        else if (k == "clip.vision.rope_theta" && ty == 6) rope_theta_ = cur.read<float>();
        else cur.skip_val(ty);
    }

    head_dim_ = hidden_size_ / num_heads_;

    tensors_.reserve(size_t(n_tensors));
    for (uint64_t i = 0; i < n_tensors; ++i) {
        VisionTensorView tv;
        tv.name = cur.read_str();
        tv.n_dims = cur.read<uint32_t>();
        uint64_t elems = 1;
        for (uint32_t d = 0; d < tv.n_dims; ++d) {
            uint64_t dim = cur.read<uint64_t>();
            if (d < 4) tv.ne[d] = dim;
            elems *= dim;
        }
        tv.type = cur.read<uint32_t>();
        tv.offset = cur.read<uint64_t>();
        tv.nbytes = elems * gguf_elem_bytes(tv.type);
        // Only keep vision & multimodal vision tensors (audio stays untouched in unmapped pages)
        if (tv.name.rfind("v.", 0) == 0 || tv.name == "mm.input_projection.weight") {
            tensors_.push_back(std::move(tv));
        }
    }

    size_t hdr_bytes = size_t(cur.p - base_);
    size_t data_offset = ((hdr_bytes + alignment - 1) / alignment) * alignment;
    for (auto &tv : tensors_) {
        if (data_offset + tv.offset + tv.nbytes > file_size_) {
            close();
            throw std::runtime_error("mmproj tensor out of bounds: " + tv.name);
        }
        tv.data = base_ + data_offset + tv.offset;
    }

    patch_embd_ = find_tensor("v.patch_embd.weight");
    pos_embd_ = find_tensor("v.position_embd.weight");
    std_bias_ = find_tensor("v.std_bias");
    std_scale_ = find_tensor("v.std_scale");
    mm_proj_ = find_tensor("mm.input_projection.weight");
    if (!patch_embd_ || !pos_embd_ || !mm_proj_) {
        close();
        throw std::runtime_error("mmproj missing core Gemma 4 vision tensors");
    }
    pos_emb_size_ = int(pos_embd_->ne[1]);

    // Advise OS not to read-ahead the huge 60 MiB position_embd table (we only touch rows 0..~90)
    madvise(const_cast<uint8_t *>(pos_embd_->data), size_t(pos_embd_->nbytes), MADV_RANDOM);

    layers_.resize(size_t(num_layers_));
    for (int l = 0; l < num_layers_; ++l) {
        std::string p = "v.blk." + std::to_string(l);
        VisionLayer &L = layers_[size_t(l)];
        L.ln1 = find_tensor(p + ".ln1.weight");
        L.ln2 = find_tensor(p + ".ln2.weight");
        L.attn_post_norm = find_tensor(p + ".attn_post_norm.weight");
        L.ffn_post_norm = find_tensor(p + ".ffn_post_norm.weight");
        L.q_norm = find_tensor(p + ".attn_q_norm.weight");
        L.k_norm = find_tensor(p + ".attn_k_norm.weight");
        if (!L.ln1 || !L.ln2 || !L.attn_post_norm || !L.ffn_post_norm || !L.q_norm || !L.k_norm) {
            close();
            throw std::runtime_error("mmproj missing norm tensors in vision layer " + std::to_string(l));
        }
        L.q = bind_clipped(p + ".attn_q");
        L.k = bind_clipped(p + ".attn_k");
        L.v = bind_clipped(p + ".attn_v");
        L.o = bind_clipped(p + ".attn_out");
        L.gate = bind_clipped(p + ".ffn_gate");
        L.up = bind_clipped(p + ".ffn_up");
        L.down = bind_clipped(p + ".ffn_down");
    }

    init_ms_ = ms_since(t0);
}

VisionImageMeta VisionEncoder::probe_image(const std::string &image_path, int max_soft_tokens) const {
    if (!is_valid_vision_tokens(max_soft_tokens)) {
        throw std::runtime_error("invalid --vision-tokens (must be one of 70, 140, 280, 560, 1120)");
    }
    FILE *f = std::fopen(image_path.c_str(), "rb");
    if (!f) throw std::runtime_error("failed to open image file: " + image_path);

    // Hash raw file bytes + max_soft_tokens tier for flash KV cache key
    uint64_t h = 14695981039346656037ULL;
    h = fnv1a_bytes(h, &max_soft_tokens, sizeof(max_soft_tokens));
    uint8_t buf[16384];
    size_t nr = 0;
    while ((nr = std::fread(buf, 1, sizeof(buf), f)) > 0) {
        h = fnv1a_bytes(h, buf, nr);
    }
    std::fclose(f);

    int w = 0, ht = 0, ch = 0;
    if (!stbi_info(image_path.c_str(), &w, &ht, &ch) || w <= 0 || ht <= 0) {
        throw std::runtime_error("failed to probe image header: " + image_path);
    }

    const int max_patches = max_soft_tokens * pooling_kernel_ * pooling_kernel_;
    int dst_h = 0, dst_w = 0;
    get_aspect_ratio_preserving_size(ht, w, patch_size_, max_patches, pooling_kernel_, dst_h, dst_w);

    VisionImageMeta meta{};
    meta.orig_w = w;
    meta.orig_h = ht;
    meta.resized_w = dst_w;
    meta.resized_h = dst_h;
    meta.patch_w = dst_w / patch_size_;
    meta.patch_h = dst_h / patch_size_;
    meta.n_patches = meta.patch_w * meta.patch_h;
    meta.n_soft_tokens = meta.n_patches / (pooling_kernel_ * pooling_kernel_);
    meta.image_key_hash = h ? h : 1ULL;
    return meta;
}

VisionEncodeResult VisionEncoder::encode_image(const std::string &image_path,
                                               int max_soft_tokens,
                                               ThreadPool &pool) const {
    if (!loaded()) throw std::runtime_error("VisionEncoder not initialized (pass --mmproj)");
    auto t_total = Clock::now();
    VisionEncodeResult res{};
    res.meta = probe_image(image_path, max_soft_tokens);

    // 1. Decode local image (JPG/PNG/BMP/PPM/TGA) & bicubic antialiased resize -> CHW [-1, 1]
    auto t0 = Clock::now();
    int w = 0, h = 0, ch = 0;
    uint8_t *rgb = stbi_load(image_path.c_str(), &w, &h, &ch, 3);
    if (!rgb) {
        throw std::runtime_error("stbi_load failed for " + image_path + ": " +
                                 (stbi_failure_reason() ? stbi_failure_reason() : "unknown"));
    }
    std::vector<float> img_chw;
    resize_bicubic_antialias_chw_m11(rgb, h, w, res.meta.resized_h, res.meta.resized_w, img_chw);
    stbi_image_free(rgb);
    res.decode_resize_ms = ms_since(t0);

    // 2. Patchify (CHW [3, 16, 16] per patch) + patch_embd matmul + 2D learned position embeddings
    auto t_vit = Clock::now();
    const int M = res.meta.n_patches;
    const int n_px = res.meta.patch_w;
    const int n_py = res.meta.patch_h;
    const int D = hidden_size_;  // 768
    const int F = ffn_size_;     // 3072
    const int P = patch_size_;   // 16
    const int patch_dim = 3 * P * P;  // 768

    std::vector<float> patches(size_t(M) * size_t(patch_dim));
    std::vector<int> pos_x(static_cast<size_t>(M));
    std::vector<int> pos_y(static_cast<size_t>(M));
    const size_t img_plane = size_t(res.meta.resized_h) * size_t(res.meta.resized_w);
    for (int py = 0; py < n_py; ++py) {
        for (int px = 0; px < n_px; ++px) {
            const int idx = py * n_px + px;
            pos_x[size_t(idx)] = px;
            pos_y[size_t(idx)] = py;
            float *dst = patches.data() + size_t(idx) * size_t(patch_dim);
            for (int c = 0; c < 3; ++c) {
                const float *plane = img_chw.data() + size_t(c) * img_plane;
                for (int dy = 0; dy < P; ++dy) {
                    const float *srow = plane + size_t(py * P + dy) * size_t(res.meta.resized_w) + size_t(px * P);
                    std::memcpy(dst + (size_t(c) * size_t(P) + size_t(dy)) * size_t(P),
                                srow, size_t(P) * sizeof(float));
                }
            }
        }
    }

    // Patch projection: [M, 768] @ patch_embd [768, 768]^T
    std::vector<float> hidden(size_t(M) * size_t(D));
    std::vector<float> scratch_in(size_t(M) * size_t(std::max(D, F)));
    ClippedLinear patch_lin{};
    patch_lin.w = patch_embd_;
    gemm_clipped(patches.data(), patch_lin, hidden.data(), M, patch_dim, D, scratch_in.data(), pool);

    // Add 2D position embeddings (tbl_x[px] + tbl_y[py])
    const float *tbl_x = pos_embd_->f32();
    const float *tbl_y = pos_embd_->f32() + size_t(pos_emb_size_) * size_t(D);
    for (int m = 0; m < M; ++m) {
        float *hm = hidden.data() + size_t(m) * size_t(D);
        const float *ex = tbl_x + size_t(pos_x[size_t(m)]) * size_t(D);
        const float *ey = tbl_y + size_t(pos_y[size_t(m)]) * size_t(D);
        for (int d = 0; d < D; ++d) hm[d] += ex[d] + ey[d];
    }

    // Precompute 2D axial RoPE cos/sin table for positions 0..max(n_px, n_py)
    const int max_coord = std::max(n_px, n_py);
    const int n_freqs = head_dim_ / 4;  // 16
    const int spatial_dim = head_dim_ / 2;  // 32
    std::vector<float> inv_freq(static_cast<size_t>(n_freqs));
    for (int j = 0; j < n_freqs; ++j) {
        inv_freq[size_t(j)] = 1.0f / std::pow(rope_theta_, float(2 * j) / float(spatial_dim));
    }
    std::vector<float> rope_cos(size_t(max_coord) * size_t(n_freqs));
    std::vector<float> rope_sin(size_t(max_coord) * size_t(n_freqs));
    for (int p = 0; p < max_coord; ++p) {
        for (int j = 0; j < n_freqs; ++j) {
            float ang = float(p) * inv_freq[size_t(j)];
            rope_cos[size_t(p) * size_t(n_freqs) + size_t(j)] = std::cos(ang);
            rope_sin[size_t(p) * size_t(n_freqs) + size_t(j)] = std::sin(ang);
        }
    }

    // Reusable layer buffers
    std::vector<float> normed(size_t(M) * size_t(D));
    std::vector<float> Q(size_t(M) * size_t(D));
    std::vector<float> K(size_t(M) * size_t(D));
    std::vector<float> V(size_t(M) * size_t(D));
    std::vector<float> attn_out(size_t(M) * size_t(D));
    std::vector<float> proj_out(size_t(M) * size_t(D));
    std::vector<float> ffn_gate(size_t(M) * size_t(F));
    std::vector<float> ffn_up(size_t(M) * size_t(F));

    // 3. 16-layer Gemma 4 Vision Transformer
    for (int l = 0; l < num_layers_; ++l) {
        const VisionLayer &L = layers_[size_t(l)];

        // Attention block
        pfor(pool, M, [&](int m0, int m1) {
            rms_norm_rows(hidden.data() + size_t(m0) * size_t(D), L.ln1->f32(),
                          normed.data() + size_t(m0) * size_t(D), m1 - m0, D, eps_);
        });

        gemm_clipped(normed.data(), L.q, Q.data(), M, D, D, scratch_in.data(), pool);
        gemm_clipped(normed.data(), L.k, K.data(), M, D, D, scratch_in.data(), pool);
        gemm_clipped(normed.data(), L.v, V.data(), M, D, D, scratch_in.data(), pool);

        // Per-head RMSNorm (Q, K with scale; V without scale) + 2D RoPE on Q & K
        pfor(pool, M, [&](int m0, int m1) {
            const int cnt = (m1 - m0) * num_heads_;
            rms_norm_rows(Q.data() + size_t(m0) * size_t(D), L.q_norm->f32(),
                          Q.data() + size_t(m0) * size_t(D), cnt, head_dim_, eps_);
            rms_norm_rows(K.data() + size_t(m0) * size_t(D), L.k_norm->f32(),
                          K.data() + size_t(m0) * size_t(D), cnt, head_dim_, eps_);
            rms_norm_rows(V.data() + size_t(m0) * size_t(D), nullptr,
                          V.data() + size_t(m0) * size_t(D), cnt, head_dim_, eps_);
        });
        apply_2d_rope(Q.data(), M, num_heads_, head_dim_, pos_x, pos_y, rope_cos, rope_sin, n_freqs);
        apply_2d_rope(K.data(), M, num_heads_, head_dim_, pos_x, pos_y, rope_cos, rope_sin, n_freqs);

        vision_flash_attention(Q.data(), K.data(), V.data(), attn_out.data(), M, num_heads_, head_dim_, pool);

        gemm_clipped(attn_out.data(), L.o, proj_out.data(), M, D, D, scratch_in.data(), pool);
        pfor(pool, M, [&](int m0, int m1) {
            rms_norm_rows(proj_out.data() + size_t(m0) * size_t(D), L.attn_post_norm->f32(),
                          proj_out.data() + size_t(m0) * size_t(D), m1 - m0, D, eps_);
            const size_t s = size_t(m0) * size_t(D);
            const size_t e = size_t(m1) * size_t(D);
            for (size_t i = s; i < e; ++i) hidden[i] += proj_out[i];
        });

        // FFN block
        pfor(pool, M, [&](int m0, int m1) {
            rms_norm_rows(hidden.data() + size_t(m0) * size_t(D), L.ln2->f32(),
                          normed.data() + size_t(m0) * size_t(D), m1 - m0, D, eps_);
        });

        gemm_clipped(normed.data(), L.gate, ffn_gate.data(), M, D, F, scratch_in.data(), pool);
        gemm_clipped(normed.data(), L.up, ffn_up.data(), M, D, F, scratch_in.data(), pool);

        pfor(pool, M, [&](int m0, int m1) {
            const size_t s = size_t(m0) * size_t(F);
            const size_t e = size_t(m1) * size_t(F);
            for (size_t i = s; i < e; ++i) {
                ffn_gate[i] = gelu_tanh(ffn_gate[i]) * ffn_up[i];
            }
        });

        gemm_clipped(ffn_gate.data(), L.down, proj_out.data(), M, F, D, scratch_in.data(), pool);
        pfor(pool, M, [&](int m0, int m1) {
            rms_norm_rows(proj_out.data() + size_t(m0) * size_t(D), L.ffn_post_norm->f32(),
                          proj_out.data() + size_t(m0) * size_t(D), m1 - m0, D, eps_);
            const size_t s = size_t(m0) * size_t(D);
            const size_t e = size_t(m1) * size_t(D);
            for (size_t i = s; i < e; ++i) hidden[i] += proj_out[i];
        });
    }
    res.vit_ms = ms_since(t_vit);

    // 4. Gemma4VisionPooler (3x3 spatial avg pool * sqrt(hidden_size)) + optional standardize
    //    + Gemma4MultimodalEmbedder (weightless RMSNorm -> mm.input_projection [768 -> 1536])
    auto t_pp = Clock::now();
    const int k = pooling_kernel_;  // 3
    const int out_x = n_px / k;
    const int out_y = n_py / k;
    const int n_soft = out_x * out_y;
    const float pool_scale = std::sqrt(float(D)) / float(k * k);

    std::vector<float> pooled(size_t(n_soft) * size_t(D), 0.0f);
    for (int oy = 0; oy < out_y; ++oy) {
        for (int ox = 0; ox < out_x; ++ox) {
            float *dst = pooled.data() + size_t(oy * out_x + ox) * size_t(D);
            for (int dy = 0; dy < k; ++dy) {
                for (int dx = 0; dx < k; ++dx) {
                    const int src_idx = (oy * k + dy) * n_px + (ox * k + dx);
                    const float *src = hidden.data() + size_t(src_idx) * size_t(D);
                    for (int d = 0; d < D; ++d) dst[d] += src[d];
                }
            }
            for (int d = 0; d < D; ++d) dst[d] *= pool_scale;
            if (std_bias_ && std_scale_) {
                const float *sb = std_bias_->f32();
                const float *ss = std_scale_->f32();
                for (int d = 0; d < D; ++d) dst[d] = (dst[d] - sb[d]) * ss[d];
            }
        }
    }

    // embedding_pre_projection_norm (weightless RMSNorm)
    rms_norm_rows(pooled.data(), nullptr, pooled.data(), n_soft, D, eps_);

    // mm.input_projection [1536, 768]
    res.embeddings.resize(size_t(n_soft) * size_t(proj_dim_));
    ClippedLinear mm_lin{};
    mm_lin.w = mm_proj_;
    gemm_clipped(pooled.data(), mm_lin, res.embeddings.data(), n_soft, D, proj_dim_, scratch_in.data(), pool);

    res.pool_proj_ms = ms_since(t_pp);
    res.total_ms = ms_since(t_total);
    return res;
}

}  // namespace e2b
