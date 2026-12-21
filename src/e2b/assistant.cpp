#include "e2b/assistant.hpp"

#include <arm_neon.h>
#include <fcntl.h>
#include <sys/mman.h>
#include <sys/stat.h>
#include <unistd.h>

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstring>
#include <fstream>
#include <limits>
#include <stdexcept>
#include <unordered_map>

#include "kernels/neon/neon_kernels.hpp"
#include "kernels/scalar/dequant.hpp"

namespace e2b {

namespace {

using Clock = std::chrono::steady_clock;

inline float bf16_to_f32_scalar(uint16_t h) {
    uint32_t u = uint32_t(h) << 16;
    float f;
    std::memcpy(&f, &u, sizeof(f));
    return f;
}

inline float32x4_t bf16x4_to_f32(uint16x4_t h) {
    return vreinterpretq_f32_u32(vshll_n_u16(h, 16));
}

// Fast accurate NEON GELU_tanh(g) * u (same formula as main engine).
static inline float32x4_t neon_exp_f32(float32x4_t x) {
    x = vmaxq_f32(vminq_f32(x, vdupq_n_f32(88.72283905f)), vdupq_n_f32(-87.33654475f));
    float32x4_t fx = vrndnq_f32(vmulq_f32(x, vdupq_n_f32(1.4426950408889634f)));
    float32x4_t r = vfmsq_f32(vfmsq_f32(x, fx, vdupq_n_f32(0.693359375f)), fx, vdupq_n_f32(-2.12194440e-4f));
    float32x4_t p = vdupq_n_f32(1.9875691500e-4f);
    p = vfmaq_f32(vdupq_n_f32(1.3981999507e-3f), p, r);
    p = vfmaq_f32(vdupq_n_f32(8.3334519073e-3f), p, r);
    p = vfmaq_f32(vdupq_n_f32(4.1665795894e-2f), p, r);
    p = vfmaq_f32(vdupq_n_f32(1.6666665459e-1f), p, r);
    p = vfmaq_f32(vdupq_n_f32(5.0000001201e-1f), p, r);
    p = vaddq_f32(vfmaq_f32(r, vmulq_f32(r, r), p), vdupq_n_f32(1.0f));
    int32x4_t emm0 = vaddq_s32(vcvtq_s32_f32(fx), vdupq_n_s32(127));
    return vmulq_f32(p, vreinterpretq_f32_s32(vshlq_n_s32(emm0, 23)));
}

static inline float32x4_t neon_gelu_mul_f32(float32x4_t g, float32x4_t u) {
    float32x4_t g2 = vmulq_f32(g, g);
    float32x4_t z = vmulq_f32(vdupq_n_f32(0.7978845608028654f),
                              vfmaq_f32(g, vmulq_f32(vdupq_n_f32(0.044715f), g2), g));
    float32x4_t neg2z = vmaxq_f32(vminq_f32(vmulq_n_f32(z, -2.0f), vdupq_n_f32(40.0f)), vdupq_n_f32(-40.0f));
    float32x4_t sig = vdivq_f32(vdupq_n_f32(1.0f), vaddq_f32(vdupq_n_f32(1.0f), neon_exp_f32(neg2z)));
    return vmulq_f32(vmulq_f32(g, sig), u);
}

// 4-row interleaved NEON BF16 x FP32 matvec (K must be multiple of 8, rows multiple of 4).
static void matvec_bf16_f32(const uint16_t *__restrict__ W, int rows, int k,
                            const float *__restrict__ x, float *__restrict__ y,
                            ThreadPool &pool) {
    auto run_range = [&](int g0, int g1) {
        for (int g = g0; g < g1; ++g) {
            const int r = g * 4;
            const uint16_t *p0 = W + size_t(r + 0) * size_t(k);
            const uint16_t *p1 = W + size_t(r + 1) * size_t(k);
            const uint16_t *p2 = W + size_t(r + 2) * size_t(k);
            const uint16_t *p3 = W + size_t(r + 3) * size_t(k);
            float32x4_t a0 = vdupq_n_f32(0.0f);
            float32x4_t a1 = vdupq_n_f32(0.0f);
            float32x4_t a2 = vdupq_n_f32(0.0f);
            float32x4_t a3 = vdupq_n_f32(0.0f);
            for (int j = 0; j < k; j += 8) {
                float32x4_t xl = vld1q_f32(x + j);
                float32x4_t xh = vld1q_f32(x + j + 4);
                uint16x8_t w0 = vld1q_u16(p0 + j);
                uint16x8_t w1 = vld1q_u16(p1 + j);
                uint16x8_t w2 = vld1q_u16(p2 + j);
                uint16x8_t w3 = vld1q_u16(p3 + j);
                a0 = vfmaq_f32(a0, bf16x4_to_f32(vget_low_u16(w0)), xl);
                a1 = vfmaq_f32(a1, bf16x4_to_f32(vget_low_u16(w1)), xl);
                a2 = vfmaq_f32(a2, bf16x4_to_f32(vget_low_u16(w2)), xl);
                a3 = vfmaq_f32(a3, bf16x4_to_f32(vget_low_u16(w3)), xl);
                a0 = vfmaq_f32(a0, bf16x4_to_f32(vget_high_u16(w0)), xh);
                a1 = vfmaq_f32(a1, bf16x4_to_f32(vget_high_u16(w1)), xh);
                a2 = vfmaq_f32(a2, bf16x4_to_f32(vget_high_u16(w2)), xh);
                a3 = vfmaq_f32(a3, bf16x4_to_f32(vget_high_u16(w3)), xh);
            }
            float32x4_t s01 = vpaddq_f32(a0, a1);
            float32x4_t s23 = vpaddq_f32(a2, a3);
            vst1q_f32(y + r, vpaddq_f32(s01, s23));
        }
    };

    const int groups = rows / 4;
    if (size_t(rows) * size_t(k) < 131072 || pool.num_threads() == 1) {
        run_range(0, groups);
    } else {
        pool.parallel_for([&](int tid, int nt) {
            run_range(groups * tid / nt, groups * (tid + 1) / nt);
        });
    }
}

// Fused gate + up + GELU_tanh for assistant FFN ([2048, 256] BF16) in one parallel_for!
static void ffn_gate_up_gelu_bf16(const uint16_t *__restrict__ Wg,
                                  const uint16_t *__restrict__ Wu,
                                  int ffn_dim, int k,
                                  const float *__restrict__ x,
                                  float *__restrict__ act_out,
                                  ThreadPool &pool) {
    const int groups = ffn_dim / 4;
    pool.parallel_for([&](int tid, int nt) {
        const int g0 = groups * tid / nt;
        const int g1 = groups * (tid + 1) / nt;
        for (int g = g0; g < g1; ++g) {
            const int r = g * 4;
            auto dot4 = [&](const uint16_t *W) -> float32x4_t {
                const uint16_t *p0 = W + size_t(r + 0) * size_t(k);
                const uint16_t *p1 = W + size_t(r + 1) * size_t(k);
                const uint16_t *p2 = W + size_t(r + 2) * size_t(k);
                const uint16_t *p3 = W + size_t(r + 3) * size_t(k);
                float32x4_t a0 = vdupq_n_f32(0.0f);
                float32x4_t a1 = vdupq_n_f32(0.0f);
                float32x4_t a2 = vdupq_n_f32(0.0f);
                float32x4_t a3 = vdupq_n_f32(0.0f);
                for (int j = 0; j < k; j += 8) {
                    float32x4_t xl = vld1q_f32(x + j);
                    float32x4_t xh = vld1q_f32(x + j + 4);
                    uint16x8_t w0 = vld1q_u16(p0 + j);
                    uint16x8_t w1 = vld1q_u16(p1 + j);
                    uint16x8_t w2 = vld1q_u16(p2 + j);
                    uint16x8_t w3 = vld1q_u16(p3 + j);
                    a0 = vfmaq_f32(a0, bf16x4_to_f32(vget_low_u16(w0)), xl);
                    a1 = vfmaq_f32(a1, bf16x4_to_f32(vget_low_u16(w1)), xl);
                    a2 = vfmaq_f32(a2, bf16x4_to_f32(vget_low_u16(w2)), xl);
                    a3 = vfmaq_f32(a3, bf16x4_to_f32(vget_low_u16(w3)), xl);
                    a0 = vfmaq_f32(a0, bf16x4_to_f32(vget_high_u16(w0)), xh);
                    a1 = vfmaq_f32(a1, bf16x4_to_f32(vget_high_u16(w1)), xh);
                    a2 = vfmaq_f32(a2, bf16x4_to_f32(vget_high_u16(w2)), xh);
                    a3 = vfmaq_f32(a3, bf16x4_to_f32(vget_high_u16(w3)), xh);
                }
                return vpaddq_f32(vpaddq_f32(a0, a1), vpaddq_f32(a2, a3));
            };
            float32x4_t gv = dot4(Wg);
            float32x4_t uv = dot4(Wu);
            vst1q_f32(act_out + r, neon_gelu_mul_f32(gv, uv));
        }
    });
}

// 4-head NEON attention reusing target model's Layer 13 (sliding) or Layer 14 (global) KV cache.
static void assistant_attention_4heads(const Session &sess, int kv_source, bool is_global,
                                       int head_dim, int kv_len,
                                       const float *q, float *attn_out, ThreadPool &pool) {
    const int start = is_global ? 0 : std::max(0, kv_len - 512);
    const int len = kv_len - start;
    const bool fp16_kv = (sess.kv_precision() == KvPrecision::FP16);

    auto run_head = [&](int h) {
        const float *qh = q + size_t(h) * size_t(head_dim);
        float scores_stack[4096];
        std::vector<float> scores_heap;
        float *scores = (len <= 4096) ? scores_stack : (scores_heap.resize(size_t(len)), scores_heap.data());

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
                    vst1q_f32(oh + d, vfmaq_f32(vld1q_f32(oh + d), wp, vcvt_f32_f16(vget_low_f16(vh))));
                    vst1q_f32(oh + d + 4, vfmaq_f32(vld1q_f32(oh + d + 4), wp, vcvt_f32_f16(vget_high_f16(vh))));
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
        for (int h = 0; h < 4; ++h) run_head(h);
    } else {
        pool.parallel_for([&](int tid, int nt) {
            int h0 = 4 * tid / nt;
            int h1 = 4 * (tid + 1) / nt;
            for (int h = h0; h < h1; ++h) run_head(h);
        });
    }
}

// Minimal self-contained safetensors JSON header parser.
struct StTensor {
    std::string dtype;
    std::vector<int64_t> shape;
    uint64_t off_begin = 0;
    uint64_t off_end = 0;
};

struct JsonCur {
    const char *s;
    size_t n;
    size_t p = 0;

    void skip_ws() {
        while (p < n && (s[p] == ' ' || s[p] == '\t' || s[p] == '\r' || s[p] == '\n')) ++p;
    }
    void expect(char c) {
        skip_ws();
        if (p >= n || s[p] != c) throw std::runtime_error(std::string("safetensors JSON expected ") + c);
        ++p;
    }
    std::string read_str() {
        expect('"');
        std::string out;
        while (p < n && s[p] != '"') {
            if (s[p] == '\\' && p + 1 < n) ++p;
            out.push_back(s[p++]);
        }
        expect('"');
        return out;
    }
    uint64_t read_u64() {
        skip_ws();
        uint64_t v = 0;
        if (p >= n || s[p] < '0' || s[p] > '9') throw std::runtime_error("safetensors JSON expected int");
        while (p < n && s[p] >= '0' && s[p] <= '9') {
            v = v * 10 + uint64_t(s[p++] - '0');
        }
        return v;
    }
    void skip_any() {
        skip_ws();
        if (p >= n) return;
        if (s[p] == '"') {
            (void)read_str();
        } else if (s[p] == '{') {
            ++p;
            skip_ws();
            if (p < n && s[p] == '}') { ++p; return; }
            for (;;) {
                (void)read_str();
                expect(':');
                skip_any();
                skip_ws();
                if (p < n && s[p] == ',') { ++p; continue; }
                expect('}');
                return;
            }
        } else if (s[p] == '[') {
            ++p;
            skip_ws();
            if (p < n && s[p] == ']') { ++p; return; }
            for (;;) {
                skip_any();
                skip_ws();
                if (p < n && s[p] == ',') { ++p; continue; }
                expect(']');
                return;
            }
        } else {
            while (p < n && s[p] != ',' && s[p] != '}' && s[p] != ']' && s[p] != ' ') ++p;
        }
    }
};

static std::unordered_map<std::string, StTensor> parse_safetensors_header(const char *json, size_t len) {
    std::unordered_map<std::string, StTensor> map;
    JsonCur c{json, len, 0};
    c.expect('{');
    c.skip_ws();
    if (c.p < c.n && c.s[c.p] == '}') return map;
    for (;;) {
        std::string name = c.read_str();
        c.expect(':');
        if (name == "__metadata__") {
            c.skip_any();
        } else {
            StTensor t;
            c.expect('{');
            c.skip_ws();
            if (c.p < c.n && c.s[c.p] != '}') {
                for (;;) {
                    std::string k = c.read_str();
                    c.expect(':');
                    if (k == "dtype") {
                        t.dtype = c.read_str();
                    } else if (k == "shape") {
                        c.expect('[');
                        c.skip_ws();
                        if (c.p < c.n && c.s[c.p] != ']') {
                            for (;;) {
                                t.shape.push_back(int64_t(c.read_u64()));
                                c.skip_ws();
                                if (c.p < c.n && c.s[c.p] == ',') { ++c.p; continue; }
                                break;
                            }
                        }
                        c.expect(']');
                    } else if (k == "data_offsets") {
                        c.expect('[');
                        t.off_begin = c.read_u64();
                        c.expect(',');
                        t.off_end = c.read_u64();
                        c.expect(']');
                    } else {
                        c.skip_any();
                    }
                    c.skip_ws();
                    if (c.p < c.n && c.s[c.p] == ',') { ++c.p; continue; }
                    break;
                }
            }
            c.expect('}');
            map.emplace(std::move(name), std::move(t));
        }
        c.skip_ws();
        if (c.p < c.n && c.s[c.p] == ',') { ++c.p; continue; }
        break;
    }
    c.expect('}');
    return map;
}

static std::vector<float> bf16_to_f32_vec(const uint16_t *p, size_t n) {
    std::vector<float> out(n);
    for (size_t i = 0; i < n; ++i) out[i] = bf16_to_f32_scalar(p[i]);
    return out;
}

}  // namespace

AssistantModel::~AssistantModel() { close(); }

void AssistantModel::close() {
    if (cl_fd_ >= 0) {
        if (cl_mmap_base_ && cl_mmap_base_ != MAP_FAILED) {
            munmap(const_cast<uint8_t *>(cl_mmap_base_), cl_mmap_bytes_);
        }
        ::close(cl_fd_);
        cl_fd_ = -1;
        cl_mmap_base_ = nullptr;
        cl_mmap_bytes_ = 0;
    }
    cl_emb_ram_.clear();
    cl_ids_ram_.clear();
    cl_emb_ptr_ = nullptr;
    cl_ids_ptr_ = nullptr;

    if (st_fd_ >= 0) {
        if (st_base_ && st_base_ != MAP_FAILED) {
            munmap(const_cast<uint8_t *>(st_base_), st_size_);
        }
        ::close(st_fd_);
        st_fd_ = -1;
        st_base_ = nullptr;
        st_size_ = 0;
    }
    loaded_ = false;
}

void AssistantModel::load(const std::string &safetensors_path,
                          const std::string &cluster_cache_path,
                          ThreadPool &pool) {
    close();
    auto t0 = Clock::now();

    st_fd_ = ::open(safetensors_path.c_str(), O_RDONLY);
    if (st_fd_ < 0) throw std::runtime_error("failed to open assistant safetensors: " + safetensors_path);
    struct stat st{};
    if (fstat(st_fd_, &st) != 0 || st.st_size < 16) {
        close();
        throw std::runtime_error("invalid assistant safetensors file");
    }
    st_size_ = size_t(st.st_size);
    void *mp = mmap(nullptr, st_size_, PROT_READ, MAP_PRIVATE, st_fd_, 0);
    if (mp == MAP_FAILED) {
        close();
        throw std::runtime_error("mmap failed for assistant safetensors");
    }
    st_base_ = static_cast<const uint8_t *>(mp);

    uint64_t hlen = 0;
    std::memcpy(&hlen, st_base_, 8);
    if (hlen == 0 || 8 + hlen > st_size_) {
        close();
        throw std::runtime_error("invalid safetensors header length");
    }
    const size_t data_base = size_t(8 + hlen);
    auto tensors = parse_safetensors_header(reinterpret_cast<const char *>(st_base_ + 8), size_t(hlen));

    auto get_bf16 = [&](const std::string &name, std::initializer_list<int64_t> shape) -> const uint16_t * {
        auto it = tensors.find(name);
        if (it == tensors.end()) throw std::runtime_error("missing assistant tensor: " + name);
        const StTensor &t = it->second;
        if (t.dtype != "BF16") throw std::runtime_error("expected BF16 for " + name);
        std::vector<int64_t> exp(shape);
        if (t.shape != exp) throw std::runtime_error("shape mismatch for " + name);
        if (data_base + t.off_end > st_size_) throw std::runtime_error("OOB tensor " + name);
        return reinterpret_cast<const uint16_t *>(st_base_ + data_base + t.off_begin);
    };

    pre_proj_ = get_bf16("pre_projection.weight", {256, 3072});
    post_proj_ = get_bf16("post_projection.weight", {1536, 256});
    final_norm_ = get_bf16("model.norm.weight", {256});
    centroids_ = get_bf16("masked_embedding.centroids.weight", {2048, 256});
    final_norm_f32_ = bf16_to_f32_vec(final_norm_, 256);

    for (int i = 0; i < 4; ++i) {
        LayerBF16 &L = layers_[size_t(i)];
        L.is_global = (i == 3);
        L.head_dim = L.is_global ? 512 : 256;
        const int qdim = 4 * L.head_dim;
        std::string p = "model.layers." + std::to_string(i) + ".";
        L.in_norm = get_bf16(p + "input_layernorm.weight", {256});
        L.q_proj = get_bf16(p + "self_attn.q_proj.weight", {qdim, 256});
        L.q_norm = get_bf16(p + "self_attn.q_norm.weight", {L.head_dim});
        L.o_proj = get_bf16(p + "self_attn.o_proj.weight", {256, qdim});
        L.post_attn_norm = get_bf16(p + "post_attention_layernorm.weight", {256});
        L.pre_ff_norm = get_bf16(p + "pre_feedforward_layernorm.weight", {256});
        L.gate_proj = get_bf16(p + "mlp.gate_proj.weight", {2048, 256});
        L.up_proj = get_bf16(p + "mlp.up_proj.weight", {2048, 256});
        L.down_proj = get_bf16(p + "mlp.down_proj.weight", {256, 2048});
        L.post_ff_norm = get_bf16(p + "post_feedforward_layernorm.weight", {256});
        const uint16_t *sc = get_bf16(p + "layer_scalar", {1});
        L.layer_scalar = bf16_to_f32_scalar(sc[0]);

        LayerNormsF32 &N = layer_norms_[size_t(i)];
        N.in_norm = bf16_to_f32_vec(L.in_norm, 256);
        N.q_norm = bf16_to_f32_vec(L.q_norm, size_t(L.head_dim));
        N.post_attn_norm = bf16_to_f32_vec(L.post_attn_norm, 256);
        N.pre_ff_norm = bf16_to_f32_vec(L.pre_ff_norm, 256);
        N.post_ff_norm = bf16_to_f32_vec(L.post_ff_norm, 256);
    }

    // Build or mmap the 2048x128 contiguous cluster-reordered embed_tokens table
    constexpr char kClMagic[8] = {'E', '2', 'B', 'A', 'S', 'T', '0', '1'};
    constexpr size_t kHdr = 64;
    constexpr size_t kVocab = 262144;
    constexpr size_t kEmbBytes = kVocab * 256 * sizeof(uint16_t);  // 134,217,728 B
    constexpr size_t kIdsBytes = kVocab * sizeof(uint32_t);        // 1,048,576 B
    constexpr size_t kFileBytes = kHdr + kEmbBytes + kIdsBytes;

    bool loaded_cache = false;
    if (!cluster_cache_path.empty()) {
        struct stat cst{};
        if (stat(cluster_cache_path.c_str(), &cst) == 0 && size_t(cst.st_size) == kFileBytes) {
            int fd = ::open(cluster_cache_path.c_str(), O_RDONLY);
            if (fd >= 0) {
                void *cp = mmap(nullptr, kFileBytes, PROT_READ, MAP_PRIVATE, fd, 0);
                if (cp != MAP_FAILED) {
                    if (std::memcmp(cp, kClMagic, 8) == 0) {
                        cl_fd_ = fd;
                        cl_mmap_base_ = static_cast<const uint8_t *>(cp);
                        cl_mmap_bytes_ = kFileBytes;
                        cl_emb_ptr_ = reinterpret_cast<const uint16_t *>(cl_mmap_base_ + kHdr);
                        cl_ids_ptr_ = reinterpret_cast<const uint32_t *>(cl_mmap_base_ + kHdr + kEmbBytes);
                        madvise(cp, kFileBytes, MADV_RANDOM);
                        loaded_cache = true;
                    } else {
                        munmap(cp, kFileBytes);
                        ::close(fd);
                    }
                } else {
                    ::close(fd);
                }
            }
        }
    }

    auto it_emb = tensors.find("model.embed_tokens.weight");
    auto it_ord = tensors.find("masked_embedding.token_ordering");
    if (it_emb == tensors.end() || it_ord == tensors.end()) {
        throw std::runtime_error("missing embed_tokens or token_ordering in assistant safetensors");
    }

    if (!loaded_cache) {
        const uint16_t *raw_emb = get_bf16("model.embed_tokens.weight", {262144, 256});
        if (it_ord->second.dtype != "I64" || data_base + it_ord->second.off_end > st_size_) {
            throw std::runtime_error("invalid token_ordering tensor");
        }
        const int64_t *ord = reinterpret_cast<const int64_t *>(st_base_ + data_base + it_ord->second.off_begin);

        cl_emb_ram_.resize(kVocab * 256);
        cl_ids_ram_.resize(kVocab);
        pool.parallel_for([&](int tid, int nt) {
            size_t i0 = kVocab * size_t(tid) / size_t(nt);
            size_t i1 = kVocab * size_t(tid + 1) / size_t(nt);
            for (size_t i = i0; i < i1; ++i) {
                int64_t canon = ord[i];
                if (canon < 0 || canon >= int64_t(kVocab)) canon = 0;
                cl_ids_ram_[i] = uint32_t(canon);
                std::memcpy(cl_emb_ram_.data() + i * 256, raw_emb + size_t(canon) * 256, 256 * sizeof(uint16_t));
            }
        });
        cl_emb_ptr_ = cl_emb_ram_.data();
        cl_ids_ptr_ = cl_ids_ram_.data();

        if (!cluster_cache_path.empty()) {
            std::string tmp = cluster_cache_path + ".tmp";
            std::ofstream out(tmp, std::ios::binary);
            if (out) {
                char hdr[kHdr]{};
                std::memcpy(hdr, kClMagic, 8);
                out.write(hdr, kHdr);
                out.write(reinterpret_cast<const char *>(cl_emb_ram_.data()), std::streamsize(kEmbBytes));
                out.write(reinterpret_cast<const char *>(cl_ids_ram_.data()), std::streamsize(kIdsBytes));
                out.close();
                if (out) ::rename(tmp.c_str(), cluster_cache_path.c_str());
            }
        }
    }

    // Drop the raw 128 MiB embed_tokens pages inside safetensors so only ONE clustered copy stays resident
    const size_t ps = size_t(sysconf(_SC_PAGESIZE));
    size_t a = ((data_base + it_emb->second.off_begin + ps - 1) / ps) * ps;
    size_t b = ((data_base + it_emb->second.off_end) / ps) * ps;
    if (b > a && b <= st_size_) {
        madvise(const_cast<uint8_t *>(st_base_ + a), b - a, MADV_DONTNEED);
    }

    loaded_ = true;
    init_ms_ = std::chrono::duration<double, std::milli>(Clock::now() - t0).count();
}

int32_t AssistantModel::draft_one_step(const ModelView &target_model,
                                       const Session &sess,
                                       int32_t tok_id,
                                       const float *hidden_1536,
                                       int kv_len,
                                       int abs_pos,
                                       float *next_hidden_1536,
                                       ThreadPool &pool) const {
    constexpr float kSqrt1536 = 39.191835884530846f;
    constexpr float kEps = 1e-6f;

    // 1. Concatenate [target_scaled_word_embedding(tok_id), hidden_1536] -> [3072]
    alignas(16) float cat[3072];
    scalar::dequant_q6_k_row(target_model.token_embd->row_ptr(size_t(tok_id)), cat, 1536);
    float32x4_t vscale = vdupq_n_f32(kSqrt1536);
    for (int i = 0; i < 1536; i += 4) {
        vst1q_f32(cat + i, vmulq_f32(vld1q_f32(cat + i), vscale));
    }
    std::memcpy(cat + 1536, hidden_1536, 1536 * sizeof(float));

    // 2. Pre-projection: [256, 3072] @ cat -> x[256]
    alignas(16) float x[256];
    matvec_bf16_f32(pre_proj_, 256, 3072, cat, x, pool);

    // 3. 4 Gemma4 decoder layers reusing target Layer 13 (sliding) and Layer 14 (global) KV
    alignas(16) float h[256];
    alignas(16) float q[4 * 512];
    alignas(16) float ao[4 * 512];
    alignas(16) float ff_act[2048];
    alignas(16) float tmp256[256];

    const float *rc_loc = sess.rope_local_cos(abs_pos);
    const float *rs_loc = sess.rope_local_sin(abs_pos);
    const float *rc_glo = sess.rope_global_cos(abs_pos);
    const float *rs_glo = sess.rope_global_sin(abs_pos);

    for (int i = 0; i < 4; ++i) {
        const LayerBF16 &L = layers_[size_t(i)];
        const LayerNormsF32 &N = layer_norms_[size_t(i)];
        const int D = L.head_dim;
        const int rot_pairs = L.is_global ? 64 : 128;
        const float *rc = L.is_global ? rc_glo : rc_loc;
        const float *rs = L.is_global ? rs_glo : rs_loc;

        // Attention
        neon::rms_norm_f32(x, N.in_norm.data(), h, 256, kEps);
        matvec_bf16_f32(L.q_proj, 4 * D, 256, h, q, pool);
        for (int hh = 0; hh < 4; ++hh) {
            float *qh = q + size_t(hh) * size_t(D);
            neon::rms_norm_f32(qh, N.q_norm.data(), qh, D, kEps);
            neon::apply_rope_head(qh, D, rot_pairs, rc, rs);
        }
        assistant_attention_4heads(sess, L.is_global ? 14 : 13, L.is_global, D, kv_len, q, ao, pool);
        matvec_bf16_f32(L.o_proj, 256, 4 * D, ao, tmp256, pool);
        neon::rms_norm_f32(tmp256, N.post_attn_norm.data(), tmp256, 256, kEps);
        neon::residual_add_f32(x, tmp256, 256);

        // FFN (fused gate+up+GELU)
        neon::rms_norm_f32(x, N.pre_ff_norm.data(), h, 256, kEps);
        ffn_gate_up_gelu_bf16(L.gate_proj, L.up_proj, 2048, 256, h, ff_act, pool);
        matvec_bf16_f32(L.down_proj, 256, 2048, ff_act, tmp256, pool);
        neon::rms_norm_f32(tmp256, N.post_ff_norm.data(), tmp256, 256, kEps);
        neon::residual_add_scale_f32(x, tmp256, L.layer_scalar, 256);
    }

    // 4. Final RMSNorm -> [256]
    neon::rms_norm_f32(x, final_norm_f32_.data(), h, 256, kEps);

    // 5. Optional post_projection for multi-step draft feedback
    if (next_hidden_1536) {
        matvec_bf16_f32(post_proj_, 1536, 256, h, next_hidden_1536, pool);
    }

    // 6. Clustered LM head: centroids [2048, 256] -> top-32 clusters -> 4096 rows
    alignas(16) float cent_logits[2048];
    matvec_bf16_f32(centroids_, 2048, 256, h, cent_logits, pool);

    std::array<int, 2048> cidx;
    for (int c = 0; c < 2048; ++c) cidx[size_t(c)] = c;
    std::nth_element(cidx.begin(), cidx.begin() + 32, cidx.end(),
                     [&](int a, int b) { return cent_logits[a] > cent_logits[b]; });

    struct alignas(64) LocalBest {
        float val = -std::numeric_limits<float>::infinity();
        int32_t id = 0;
    };
    const int nt = pool.num_threads();
    std::vector<LocalBest> locals(static_cast<size_t>(nt));

    pool.parallel_for([&](int tid, int n_t) {
        const int ci0 = 32 * tid / n_t;
        const int ci1 = 32 * (tid + 1) / n_t;
        float best_v = -std::numeric_limits<float>::infinity();
        int32_t best_id = 0;

        for (int ci = ci0; ci < ci1; ++ci) {
            const int cl = cidx[size_t(ci)];
            const size_t row_base = size_t(cl) * 128;
            const uint16_t *emb_cl = cl_emb_ptr_ + row_base * 256;
            const uint32_t *ids_cl = cl_ids_ptr_ + row_base;

            for (int r = 0; r < 128; r += 4) {
                const uint16_t *p0 = emb_cl + size_t(r + 0) * 256;
                const uint16_t *p1 = emb_cl + size_t(r + 1) * 256;
                const uint16_t *p2 = emb_cl + size_t(r + 2) * 256;
                const uint16_t *p3 = emb_cl + size_t(r + 3) * 256;
                float32x4_t a0 = vdupq_n_f32(0.0f);
                float32x4_t a1 = vdupq_n_f32(0.0f);
                float32x4_t a2 = vdupq_n_f32(0.0f);
                float32x4_t a3 = vdupq_n_f32(0.0f);
                for (int j = 0; j < 256; j += 8) {
                    float32x4_t xl = vld1q_f32(h + j);
                    float32x4_t xh = vld1q_f32(h + j + 4);
                    uint16x8_t w0 = vld1q_u16(p0 + j);
                    uint16x8_t w1 = vld1q_u16(p1 + j);
                    uint16x8_t w2 = vld1q_u16(p2 + j);
                    uint16x8_t w3 = vld1q_u16(p3 + j);
                    a0 = vfmaq_f32(a0, bf16x4_to_f32(vget_low_u16(w0)), xl);
                    a1 = vfmaq_f32(a1, bf16x4_to_f32(vget_low_u16(w1)), xl);
                    a2 = vfmaq_f32(a2, bf16x4_to_f32(vget_low_u16(w2)), xl);
                    a3 = vfmaq_f32(a3, bf16x4_to_f32(vget_low_u16(w3)), xl);
                    a0 = vfmaq_f32(a0, bf16x4_to_f32(vget_high_u16(w0)), xh);
                    a1 = vfmaq_f32(a1, bf16x4_to_f32(vget_high_u16(w1)), xh);
                    a2 = vfmaq_f32(a2, bf16x4_to_f32(vget_high_u16(w2)), xh);
                    a3 = vfmaq_f32(a3, bf16x4_to_f32(vget_high_u16(w3)), xh);
                }
                float vals[4];
                vst1q_f32(vals, vpaddq_f32(vpaddq_f32(a0, a1), vpaddq_f32(a2, a3)));
                for (int t = 0; t < 4; ++t) {
                    if (vals[t] > best_v) {
                        best_v = vals[t];
                        best_id = int32_t(ids_cl[r + t]);
                    }
                }
            }
        }
        locals[size_t(tid)].val = best_v;
        locals[size_t(tid)].id = best_id;
    });

    float bv = locals[0].val;
    int32_t bid = locals[0].id;
    for (int t = 1; t < nt; ++t) {
        if (locals[size_t(t)].val > bv) {
            bv = locals[size_t(t)].val;
            bid = locals[size_t(t)].id;
        }
    }
    return bid;
}

int AssistantModel::draft_tokens(const ModelView &target_model,
                                 const Session &sess,
                                 int32_t last_tok,
                                 const float *target_x_norm,
                                 int kv_len,
                                 int k,
                                 int32_t *out_draft,
                                 ThreadPool &pool) const {
    if (!loaded_ || k <= 0 || kv_len <= 0 || kv_len >= sess.max_context()) return 0;
    alignas(16) float hid_buf[1536];
    const float *cur_hid = target_x_norm;
    int32_t cur_tok = last_tok;
    int produced = 0;

    for (int step = 0; step < k; ++step) {
        float *next_hid = (step + 1 < k) ? hid_buf : nullptr;
        int32_t pred = draft_one_step(target_model, sess, cur_tok, cur_hid,
                                      kv_len, kv_len, next_hid, pool);
        // Stop drafting if assistant predicts a stop token (let target verify up to here)
        out_draft[produced++] = pred;
        if (pred == 1 || pred == 106 || pred == 50) break;
        cur_tok = pred;
        cur_hid = hid_buf;
    }
    return produced;
}

}  // namespace e2b
