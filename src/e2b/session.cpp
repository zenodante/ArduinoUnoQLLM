#include "e2b/session.hpp"

#include <algorithm>
#include <cmath>
#include <stdexcept>

#include "kernels/scalar/dequant.hpp"

namespace e2b {

void Session::init(const ModelView &model, const SessionConfig &cfg) {
    if (cfg.max_context < 1 || cfg.max_context > 131072) {
        throw std::runtime_error("invalid max_context");
    }
    cfg_ = cfg;
    pos_ = 0;
    rng_.seed(cfg.seed);

    // Local ring buffer has capacity min(max_context, 512) + max_chunk (capped at max_context)
    // so a chunk of up to max_chunk positions can write new KV without overwriting the 512-token
    // window needed by the earliest position in the chunk.
    const int swa = int(model.meta().sliding_window);  // 512
    local_ring_cap_ = std::min(cfg.max_context, swa + cfg.max_chunk);

    for (int i = 0; i < 15; ++i) {
        KvLayer &L = kv_[size_t(i)];
        L.is_global = (i % 5 == 4);
        L.head_dim = L.is_global ? 512 : 256;
        L.capacity = L.is_global ? cfg.max_context : local_ring_cap_;
        const size_t n = size_t(L.capacity) * size_t(L.head_dim);
        const size_t nb = size_t(L.capacity) * size_t(L.head_dim / 32);
        L.k16.clear();
        L.v16.clear();
        L.k8.clear();
        L.k8_s.clear();
        L.v8.clear();
        L.v8_s.clear();
        L.k32.clear();
        L.v32.clear();
        if (cfg.kv_precision == KvPrecision::FP16 ||
            (cfg.kv_precision == KvPrecision::Q8_0 && !L.is_global)) {
            L.k16.assign(n, 0);
            L.v16.assign(n, 0);
        } else if (cfg.kv_precision == KvPrecision::Q8_0) {
            L.k8.assign(n, 0);
            L.k8_s.assign(nb, 0.0f);
            L.v8.assign(n, 0);
            L.v8_s.assign(nb, 0.0f);
        } else {
            L.k32.assign(n, 0.0f);
            L.v32.assign(n, 0.0f);
        }
    }

    // Precompute RoPE sin/cos tables up to min(max_context, 4096) (<= 6 MiB);
    // positions >= 4096 are computed on-demand in 4-slot cache (saves 42 MiB at 32K!).
    const double theta_local = double(model.meta().rope_freq_base_swa);   // 10000.0
    const double theta_global = double(model.meta().rope_freq_base);      // 1000000.0
    const float *rope_freqs = model.rope_freqs->f32();                    // [256]

    rope_table_len_ = std::min(cfg.max_context, 4096);
    rope_local_cos_.resize(size_t(rope_table_len_) * 128);
    rope_local_sin_.resize(size_t(rope_table_len_) * 128);
    rope_global_cos_.resize(size_t(rope_table_len_) * 64);
    rope_global_sin_.resize(size_t(rope_table_len_) * 64);

    for (int j = 0; j < 128; ++j) {
        inv_local_[size_t(j)] = std::pow(theta_local, -2.0 * double(j) / 256.0);
    }
    for (int j = 0; j < 64; ++j) {
        inv_global_[size_t(j)] = std::pow(theta_global, -2.0 * double(j) / 512.0) / double(rope_freqs[j]);
    }
    for (int p = 0; p < rope_table_len_; ++p) {
        for (int j = 0; j < 128; ++j) {
            double ang = double(p) * inv_local_[size_t(j)];
            rope_local_cos_[size_t(p) * 128 + j] = float(std::cos(ang));
            rope_local_sin_[size_t(p) * 128 + j] = float(std::sin(ang));
        }
        for (int j = 0; j < 64; ++j) {
            double ang = double(p) * inv_global_[size_t(j)];
            rope_global_cos_[size_t(p) * 64 + j] = float(std::cos(ang));
            rope_global_sin_[size_t(p) * 64 + j] = float(std::sin(ang));
        }
    }
    loc_cache_pos_ = {-1, -1, -1, -1};
    glo_cache_pos_ = {-1, -1, -1, -1};

    // Pre-allocate decode scratch buffers
    x.resize(1536);
    h.resize(1536);
    ple.resize(35 * 256);
    q.resize(8 * 512);
    k.resize(512);
    v.resize(512);
    attn_out.resize(8 * 512);
    attn_scores.resize(size_t(cfg.max_context));
    ffn_gate.resize(12288);
    ffn_up.resize(12288);
    ffn_out.resize(1536);
    ple_gate.resize(256);
    ple_proj.resize(1536);
    logits.resize(262144);
    for (int m = 0; m < 3; ++m) last_x_norm[size_t(m)].resize(1536);
}

void Session::reset() {
    pos_ = 0;
    rng_.seed(cfg_.seed);
}

void Session::fill_local_rope(int abs_pos) const {
    const size_t s = size_t(abs_pos & 3);
    if (loc_cache_pos_[s] == abs_pos) return;
    for (int j = 0; j < 128; ++j) {
        double ang = double(abs_pos) * inv_local_[size_t(j)];
        loc_cos_cache_[s][size_t(j)] = float(std::cos(ang));
        loc_sin_cache_[s][size_t(j)] = float(std::sin(ang));
    }
    loc_cache_pos_[s] = abs_pos;
}

void Session::fill_global_rope(int abs_pos) const {
    const size_t s = size_t(abs_pos & 3);
    if (glo_cache_pos_[s] == abs_pos) return;
    for (int j = 0; j < 64; ++j) {
        double ang = double(abs_pos) * inv_global_[size_t(j)];
        glo_cos_cache_[s][size_t(j)] = float(std::cos(ang));
        glo_sin_cache_[s][size_t(j)] = float(std::sin(ang));
    }
    glo_cache_pos_[s] = abs_pos;
}

const float *Session::rope_local_cos(int abs_pos) const {
    if (abs_pos < rope_table_len_) return &rope_local_cos_[size_t(abs_pos) * 128];
    fill_local_rope(abs_pos);
    return loc_cos_cache_[size_t(abs_pos & 3)].data();
}

const float *Session::rope_local_sin(int abs_pos) const {
    if (abs_pos < rope_table_len_) return &rope_local_sin_[size_t(abs_pos) * 128];
    fill_local_rope(abs_pos);
    return loc_sin_cache_[size_t(abs_pos & 3)].data();
}

const float *Session::rope_global_cos(int abs_pos) const {
    if (abs_pos < rope_table_len_) return &rope_global_cos_[size_t(abs_pos) * 64];
    fill_global_rope(abs_pos);
    return glo_cos_cache_[size_t(abs_pos & 3)].data();
}

const float *Session::rope_global_sin(int abs_pos) const {
    if (abs_pos < rope_table_len_) return &rope_global_sin_[size_t(abs_pos) * 64];
    fill_global_rope(abs_pos);
    return glo_sin_cache_[size_t(abs_pos & 3)].data();
}

static inline void quantize_q8_row(const float *src, int8_t *dst_q, float *dst_s, int n) {
    const int nb = n / 32;
    for (int b = 0; b < nb; ++b) {
        const float *p = src + b * 32;
        int8_t *q = dst_q + b * 32;
        float amax = 0.0f;
        for (int i = 0; i < 32; ++i) {
            float a = std::fabs(p[i]);
            if (a > amax) amax = a;
        }
        if (amax == 0.0f) {
            dst_s[b] = 0.0f;
            for (int i = 0; i < 32; ++i) q[i] = 0;
        } else {
            const float scale = amax / 127.0f;
            const float inv = 127.0f / amax;
            dst_s[b] = scale;
            for (int i = 0; i < 32; ++i) {
                int v = int(std::lrintf(p[i] * inv));
                if (v > 127) v = 127;
                if (v < -127) v = -127;
                q[i] = int8_t(v);
            }
        }
    }
}

void Session::write_kv(int layer, int abs_pos, const float *k_in, const float *v_in) {
    KvLayer &L = kv_[size_t(layer)];
    const int slot = L.is_global ? abs_pos : (abs_pos % L.capacity);
    const size_t off = size_t(slot) * size_t(L.head_dim);
    if (cfg_.kv_precision == KvPrecision::FP16 ||
        (cfg_.kv_precision == KvPrecision::Q8_0 && !L.is_global)) {
        uint16_t *kd = L.k16.data() + off;
        uint16_t *vd = L.v16.data() + off;
        for (int d = 0; d < L.head_dim; ++d) {
            kd[d] = scalar::f32_to_fp16(k_in[d]);
            vd[d] = scalar::f32_to_fp16(v_in[d]);
        }
    } else if (cfg_.kv_precision == KvPrecision::Q8_0) {
        const size_t soff = size_t(slot) * size_t(L.head_dim / 32);
        quantize_q8_row(k_in, L.k8.data() + off, L.k8_s.data() + soff, L.head_dim);
        quantize_q8_row(v_in, L.v8.data() + off, L.v8_s.data() + soff, L.head_dim);
    } else {
        float *kd = L.k32.data() + off;
        float *vd = L.v32.data() + off;
        for (int d = 0; d < L.head_dim; ++d) {
            kd[d] = k_in[d];
            vd[d] = v_in[d];
        }
    }
}

const float *Session::read_k_f32(int layer, int abs_pos, float *tmp) const {
    const KvLayer &L = kv_[size_t(layer)];
    const int slot = L.is_global ? abs_pos : (abs_pos % L.capacity);
    const size_t off = size_t(slot) * size_t(L.head_dim);
    if (cfg_.kv_precision == KvPrecision::FP32) {
        return L.k32.data() + off;
    }
    if (cfg_.kv_precision == KvPrecision::Q8_0 && L.is_global) {
        const int8_t *ks = L.k8.data() + off;
        const float *sc = L.k8_s.data() + size_t(slot) * size_t(L.head_dim / 32);
        const int nb = L.head_dim / 32;
        for (int b = 0; b < nb; ++b) {
            const float s = sc[b];
            for (int i = 0; i < 32; ++i) tmp[b * 32 + i] = float(ks[b * 32 + i]) * s;
        }
        return tmp;
    }
    const uint16_t *ks = L.k16.data() + off;
    for (int d = 0; d < L.head_dim; ++d) tmp[d] = scalar::fp16_to_f32(ks[d]);
    return tmp;
}

const float *Session::read_v_f32(int layer, int abs_pos, float *tmp) const {
    const KvLayer &L = kv_[size_t(layer)];
    const int slot = L.is_global ? abs_pos : (abs_pos % L.capacity);
    const size_t off = size_t(slot) * size_t(L.head_dim);
    if (cfg_.kv_precision == KvPrecision::FP32) {
        return L.v32.data() + off;
    }
    if (cfg_.kv_precision == KvPrecision::Q8_0 && L.is_global) {
        const int8_t *vs = L.v8.data() + off;
        const float *sc = L.v8_s.data() + size_t(slot) * size_t(L.head_dim / 32);
        const int nb = L.head_dim / 32;
        for (int b = 0; b < nb; ++b) {
            const float s = sc[b];
            for (int i = 0; i < 32; ++i) tmp[b * 32 + i] = float(vs[b * 32 + i]) * s;
        }
        return tmp;
    }
    const uint16_t *vs = L.v16.data() + off;
    for (int d = 0; d < L.head_dim; ++d) tmp[d] = scalar::fp16_to_f32(vs[d]);
    return tmp;
}

const uint16_t *Session::k_fp16_ptr(int layer, int abs_pos) const {
    const KvLayer &L = kv_[size_t(layer)];
    const int slot = L.is_global ? abs_pos : (abs_pos % L.capacity);
    return L.k16.data() + size_t(slot) * size_t(L.head_dim);
}

const uint16_t *Session::v_fp16_ptr(int layer, int abs_pos) const {
    const KvLayer &L = kv_[size_t(layer)];
    const int slot = L.is_global ? abs_pos : (abs_pos % L.capacity);
    return L.v16.data() + size_t(slot) * size_t(L.head_dim);
}

const int8_t *Session::k_q8_ptr(int layer, int abs_pos) const {
    const KvLayer &L = kv_[size_t(layer)];
    const int slot = L.is_global ? abs_pos : (abs_pos % L.capacity);
    return L.k8.data() + size_t(slot) * size_t(L.head_dim);
}

const float *Session::k_q8_scales(int layer, int abs_pos) const {
    const KvLayer &L = kv_[size_t(layer)];
    const int slot = L.is_global ? abs_pos : (abs_pos % L.capacity);
    return L.k8_s.data() + size_t(slot) * size_t(L.head_dim / 32);
}

const int8_t *Session::v_q8_ptr(int layer, int abs_pos) const {
    const KvLayer &L = kv_[size_t(layer)];
    const int slot = L.is_global ? abs_pos : (abs_pos % L.capacity);
    return L.v8.data() + size_t(slot) * size_t(L.head_dim);
}

const float *Session::v_q8_scales(int layer, int abs_pos) const {
    const KvLayer &L = kv_[size_t(layer)];
    const int slot = L.is_global ? abs_pos : (abs_pos % L.capacity);
    return L.v8_s.data() + size_t(slot) * size_t(L.head_dim / 32);
}

size_t Session::kv_bytes() const {
    size_t total = 0;
    for (const auto &L : kv_) {
        total += (L.k16.size() + L.v16.size()) * sizeof(uint16_t);
        total += (L.k8.size() + L.v8.size()) * sizeof(int8_t);
        total += (L.k8_s.size() + L.v8_s.size()) * sizeof(float);
        total += (L.k32.size() + L.v32.size()) * sizeof(float);
    }
    return total;
}

}  // namespace e2b
