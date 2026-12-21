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
        L.k16.clear();
        L.v16.clear();
        L.k32.clear();
        L.v32.clear();
        if (cfg.kv_precision == KvPrecision::FP16) {
            L.k16.assign(n, 0);
            L.v16.assign(n, 0);
        } else {
            L.k32.assign(n, 0.0f);
            L.v32.assign(n, 0.0f);
        }
    }

    // Precompute RoPE sin/cos tables for positions 0..max_context-1
    const double theta_local = double(model.meta().rope_freq_base_swa);   // 10000.0
    const double theta_global = double(model.meta().rope_freq_base);      // 1000000.0
    const float *rope_freqs = model.rope_freqs->f32();                    // [256]

    rope_local_cos_.resize(size_t(cfg.max_context) * 128);
    rope_local_sin_.resize(size_t(cfg.max_context) * 128);
    rope_global_cos_.resize(size_t(cfg.max_context) * 64);
    rope_global_sin_.resize(size_t(cfg.max_context) * 64);

    double inv_local[128];
    for (int j = 0; j < 128; ++j) {
        inv_local[j] = std::pow(theta_local, -2.0 * double(j) / 256.0);
    }
    double inv_global[64];
    for (int j = 0; j < 64; ++j) {
        inv_global[j] = std::pow(theta_global, -2.0 * double(j) / 512.0) / double(rope_freqs[j]);
    }
    for (int p = 0; p < cfg.max_context; ++p) {
        for (int j = 0; j < 128; ++j) {
            double ang = double(p) * inv_local[j];
            rope_local_cos_[size_t(p) * 128 + j] = float(std::cos(ang));
            rope_local_sin_[size_t(p) * 128 + j] = float(std::sin(ang));
        }
        for (int j = 0; j < 64; ++j) {
            double ang = double(p) * inv_global[j];
            rope_global_cos_[size_t(p) * 64 + j] = float(std::cos(ang));
            rope_global_sin_[size_t(p) * 64 + j] = float(std::sin(ang));
        }
    }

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

void Session::write_kv(int layer, int abs_pos, const float *k_in, const float *v_in) {
    KvLayer &L = kv_[size_t(layer)];
    const int slot = L.is_global ? abs_pos : (abs_pos % L.capacity);
    const size_t off = size_t(slot) * size_t(L.head_dim);
    if (cfg_.kv_precision == KvPrecision::FP16) {
        uint16_t *kd = L.k16.data() + off;
        uint16_t *vd = L.v16.data() + off;
        for (int d = 0; d < L.head_dim; ++d) {
            kd[d] = scalar::f32_to_fp16(k_in[d]);
            vd[d] = scalar::f32_to_fp16(v_in[d]);
        }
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

size_t Session::kv_bytes() const {
    size_t total = 0;
    for (const auto &L : kv_) {
        total += (L.k16.size() + L.v16.size()) * sizeof(uint16_t);
        total += (L.k32.size() + L.v32.size()) * sizeof(float);
    }
    return total;
}

}  // namespace e2b
