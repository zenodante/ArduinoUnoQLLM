#include "e2b/session.hpp"

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstring>
#include <stdexcept>
#include <unistd.h>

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
    sliding_window_ = swa;
    local_ring_cap_ = std::min(cfg.max_context, swa + cfg.max_chunk);
    tokens_.clear();
    tokens_.reserve(size_t(std::min(cfg.max_context, 4096)));
    last_greedy_id_ = -1;
    has_last_state_ = false;

    promoted_to_q8_ = false;
    promoted_at_pos_ = -1;
    promote_ms_ = 0.0;
    if (cfg.kv_precision == KvPrecision::Q8_0) {
        global_is_q8_ = true;
        global_cap_ = cfg.max_context;
    } else if (cfg.kv_precision == KvPrecision::Auto) {
        if (cfg.kv_q8_threshold <= 0) {
            global_is_q8_ = true;
            global_cap_ = cfg.max_context;
        } else {
            global_is_q8_ = false;
            global_cap_ = std::min(cfg.max_context, cfg.kv_q8_threshold);
        }
    } else {
        global_is_q8_ = false;
        global_cap_ = cfg.max_context;
    }

    for (int i = 0; i < 15; ++i) {
        KvLayer &L = kv_[size_t(i)];
        L.is_global = (i % 5 == 4);
        L.head_dim = L.is_global ? 512 : 256;
        L.capacity = L.is_global ? global_cap_ : local_ring_cap_;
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
        if (cfg.kv_precision == KvPrecision::FP32) {
            L.k32.assign(n, 0.0f);
            L.v32.assign(n, 0.0f);
        } else if (global_is_q8_ && L.is_global) {
            L.k8.assign(n, 0);
            L.k8_s.assign(nb, 0.0f);
            L.v8.assign(n, 0);
            L.v8_s.assign(nb, 0.0f);
        } else {
            L.k16.assign(n, 0);
            L.v16.assign(n, 0);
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

void Session::alloc_global_fp16(int cap) {
    for (int i = 0; i < 15; ++i) {
        KvLayer &L = kv_[size_t(i)];
        if (!L.is_global) continue;
        std::vector<int8_t>().swap(L.k8);
        std::vector<float>().swap(L.k8_s);
        std::vector<int8_t>().swap(L.v8);
        std::vector<float>().swap(L.v8_s);
        L.capacity = cap;
        const size_t n = size_t(cap) * size_t(L.head_dim);
        L.k16.assign(n, 0);
        L.v16.assign(n, 0);
    }
    global_cap_ = cap;
    global_is_q8_ = false;
}

void Session::alloc_global_q8(int cap) {
    for (int i = 0; i < 15; ++i) {
        KvLayer &L = kv_[size_t(i)];
        if (!L.is_global) continue;
        std::vector<uint16_t>().swap(L.k16);
        std::vector<uint16_t>().swap(L.v16);
        L.capacity = cap;
        const size_t n = size_t(cap) * size_t(L.head_dim);
        const size_t nb = size_t(cap) * size_t(L.head_dim / 32);
        L.k8.assign(n, 0);
        L.k8_s.assign(nb, 0.0f);
        L.v8.assign(n, 0);
        L.v8_s.assign(nb, 0.0f);
    }
    global_cap_ = cap;
    global_is_q8_ = true;
}

void Session::reset() {
    pos_ = 0;
    tokens_.clear();
    last_greedy_id_ = -1;
    has_last_state_ = false;
    rng_.seed(cfg_.seed);
    if (cfg_.kv_precision == KvPrecision::Auto && global_is_q8_ && cfg_.kv_q8_threshold > 0) {
        alloc_global_fp16(std::min(cfg_.max_context, cfg_.kv_q8_threshold));
    }
    promoted_to_q8_ = false;
    promoted_at_pos_ = -1;
    promote_ms_ = 0.0;
}

const char *Session::kv_mode_str() const {
    switch (cfg_.kv_precision) {
        case KvPrecision::FP32: return "fp32";
        case KvPrecision::FP16: return "fp16";
        case KvPrecision::Q8_0: return "q8";
        case KvPrecision::Auto: return global_is_q8_ ? "auto:q8" : "auto:fp16";
    }
    return "fp16";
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

static inline void quantize_q8_row_from_fp16(const uint16_t *src, int8_t *dst_q, float *dst_s, int n) {
    const int nb = n / 32;
    float blk[32];
    for (int b = 0; b < nb; ++b) {
        const uint16_t *p = src + b * 32;
        int8_t *q = dst_q + b * 32;
        float amax = 0.0f;
        for (int i = 0; i < 32; ++i) {
            float v = scalar::fp16_to_f32(p[i]);
            blk[i] = v;
            float a = std::fabs(v);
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
                int v = int(std::lrintf(blk[i] * inv));
                if (v > 127) v = 127;
                if (v < -127) v = -127;
                q[i] = int8_t(v);
            }
        }
    }
}

bool Session::ensure_kv_capacity(int needed_len, int valid_len) {
    if (cfg_.kv_precision != KvPrecision::Auto || global_is_q8_ || needed_len <= global_cap_) {
        return false;
    }
    if (needed_len > cfg_.max_context) {
        throw std::runtime_error("context length exceeded in ensure_kv_capacity");
    }
    const int copy_n = std::max(0, std::min(valid_len >= 0 ? valid_len : pos_, global_cap_));
    auto t0 = std::chrono::steady_clock::now();
    for (int i = 0; i < 15; ++i) {
        KvLayer &L = kv_[size_t(i)];
        if (!L.is_global) continue;
        const size_t n = size_t(cfg_.max_context) * size_t(L.head_dim);
        const size_t nb = size_t(cfg_.max_context) * size_t(L.head_dim / 32);
        L.k8.assign(n, 0);
        L.k8_s.assign(nb, 0.0f);
        L.v8.assign(n, 0);
        L.v8_s.assign(nb, 0.0f);
        const int blocks_per_row = L.head_dim / 32;
        for (int p = 0; p < copy_n; ++p) {
            const size_t off = size_t(p) * size_t(L.head_dim);
            const size_t soff = size_t(p) * size_t(blocks_per_row);
            quantize_q8_row_from_fp16(L.k16.data() + off, L.k8.data() + off, L.k8_s.data() + soff, L.head_dim);
            quantize_q8_row_from_fp16(L.v16.data() + off, L.v8.data() + off, L.v8_s.data() + soff, L.head_dim);
        }
        std::vector<uint16_t>().swap(L.k16);
        std::vector<uint16_t>().swap(L.v16);
        L.capacity = cfg_.max_context;
    }
    global_cap_ = cfg_.max_context;
    global_is_q8_ = true;
    promoted_to_q8_ = true;
    promoted_at_pos_ = copy_n;
    promote_ms_ = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count();
    return true;
}

void Session::write_kv(int layer, int abs_pos, const float *k_in, const float *v_in) {
    KvLayer &L = kv_[size_t(layer)];
    if (L.is_global && abs_pos >= global_cap_) {
        ensure_kv_capacity(abs_pos + 1, std::min(abs_pos, global_cap_));
    }
    const int slot = L.is_global ? abs_pos : (abs_pos % L.capacity);
    const size_t off = size_t(slot) * size_t(L.head_dim);
    if (cfg_.kv_precision == KvPrecision::FP32) {
        float *kd = L.k32.data() + off;
        float *vd = L.v32.data() + off;
        for (int d = 0; d < L.head_dim; ++d) {
            kd[d] = k_in[d];
            vd[d] = v_in[d];
        }
    } else if (global_is_q8_ && L.is_global) {
        const size_t soff = size_t(slot) * size_t(L.head_dim / 32);
        quantize_q8_row(k_in, L.k8.data() + off, L.k8_s.data() + soff, L.head_dim);
        quantize_q8_row(v_in, L.v8.data() + off, L.v8_s.data() + soff, L.head_dim);
    } else {
        uint16_t *kd = L.k16.data() + off;
        uint16_t *vd = L.v16.data() + off;
        for (int d = 0; d < L.head_dim; ++d) {
            kd[d] = scalar::f32_to_fp16(k_in[d]);
            vd[d] = scalar::f32_to_fp16(v_in[d]);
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
    if (global_is_q8_ && L.is_global) {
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
    if (global_is_q8_ && L.is_global) {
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

namespace {

constexpr char kKvCacheMagic[8] = {'E', '2', 'B', 'K', 'V', '0', '0', '1'};
constexpr uint32_t kKvCacheVersion = 1;
constexpr uint32_t kKvFlagGlobalQ8 = 1u << 0;
constexpr uint32_t kKvFlagIsFp32 = 1u << 1;
constexpr uint32_t kKvFlagHasLastState = 1u << 2;

struct KvCacheHeader {
    char magic[8];
    uint32_t version;
    uint32_t flags;
    uint64_t model_hash;
    int32_t pos;
    int32_t local_saved_len;
    int32_t local_start_pos;
    int32_t last_greedy_id;
    uint64_t payload_hash;
    uint64_t reserved[2];
};
static_assert(sizeof(KvCacheHeader) == 64, "KvCacheHeader must be 64 bytes");

inline uint64_t hash_bytes_fast(uint64_t h, const void *ptr, size_t nbytes) {
    const uint8_t *p = static_cast<const uint8_t *>(ptr);
    size_t i = 0;
    for (; i + 8 <= nbytes; i += 8) {
        uint64_t w = 0;
        std::memcpy(&w, p + i, 8);
        h ^= w;
        h *= 1099511628211ULL;
        h ^= h >> 33;
    }
    for (; i < nbytes; ++i) {
        h ^= uint64_t(p[i]);
        h *= 1099511628211ULL;
    }
    return h;
}

inline bool write_and_hash(FILE *f, const void *ptr, size_t nbytes, uint64_t &h, size_t &written) {
    if (nbytes == 0) return true;
    if (std::fwrite(ptr, 1, nbytes, f) != nbytes) return false;
    h = hash_bytes_fast(h, ptr, nbytes);
    written += nbytes;
    return true;
}

inline bool read_and_hash(FILE *f, void *ptr, size_t nbytes, uint64_t &h, size_t &read_tot) {
    if (nbytes == 0) return true;
    if (std::fread(ptr, 1, nbytes, f) != nbytes) return false;
    h = hash_bytes_fast(h, ptr, nbytes);
    read_tot += nbytes;
    return true;
}

inline bool skip_and_hash(FILE *f, size_t nbytes, uint64_t &h, size_t &read_tot) {
    uint8_t buf[16384];
    size_t rem = nbytes;
    while (rem > 0) {
        size_t chunk = std::min(rem, sizeof(buf));
        if (!read_and_hash(f, buf, chunk, h, read_tot)) return false;
        rem -= chunk;
    }
    return true;
}

}  // namespace

uint64_t Session::model_fingerprint(const ModelView &model) {
    uint64_t h = 14695981039346656037ULL;
    const uint64_t fs = model.file_size();
    const uint64_t doff = model.data_offset();
    h = hash_bytes_fast(h, &fs, sizeof(fs));
    h = hash_bytes_fast(h, &doff, sizeof(doff));
    const auto &m = model.meta();
    h = hash_bytes_fast(h, &m.block_count, sizeof(m.block_count));
    h = hash_bytes_fast(h, &m.embedding_length, sizeof(m.embedding_length));
    h = hash_bytes_fast(h, &m.head_count, sizeof(m.head_count));
    h = hash_bytes_fast(h, &m.head_count_kv, sizeof(m.head_count_kv));
    h = hash_bytes_fast(h, &m.key_length, sizeof(m.key_length));
    h = hash_bytes_fast(h, &m.key_length_swa, sizeof(m.key_length_swa));
    h = hash_bytes_fast(h, &m.sliding_window, sizeof(m.sliding_window));
    h = hash_bytes_fast(h, &m.rope_freq_base, sizeof(m.rope_freq_base));
    h = hash_bytes_fast(h, &m.rope_freq_base_swa, sizeof(m.rope_freq_base_swa));
    const uint64_t nt = model.tensors().size();
    h = hash_bytes_fast(h, &nt, sizeof(nt));
    for (const auto &t : model.tensors()) {
        h = hash_bytes_fast(h, t.name.data(), t.name.size());
        uint32_t ty = uint32_t(t.type);
        h = hash_bytes_fast(h, &ty, sizeof(ty));
        h = hash_bytes_fast(h, &t.file_offset, sizeof(t.file_offset));
        h = hash_bytes_fast(h, &t.payload_bytes, sizeof(t.payload_bytes));
    }
    if (model.token_embd && model.token_embd->payload_bytes >= 32) {
        h = hash_bytes_fast(h, model.token_embd->data, 32);
    }
    if (model.layers[0].attn_k && model.layers[0].attn_k->payload_bytes >= 32) {
        h = hash_bytes_fast(h, model.layers[0].attn_k->data, 32);
    }
    return h ? h : 1ULL;
}

KvCacheSaveResult Session::save_kv_cache(const ModelView &model,
                                         const std::string &path,
                                         int hidden_slot,
                                         int32_t override_last_greedy_id,
                                         bool include_last_state) const {
    KvCacheSaveResult res{};
    auto t0 = std::chrono::steady_clock::now();
    if (pos_ <= 0) {
        res.error = "empty_session";
        return res;
    }
    if (int(tokens_.size()) < pos_) {
        res.error = "missing_token_history";
        return res;
    }
    if (hidden_slot < 0 || hidden_slot >= 3) hidden_slot = 0;

    const bool is_fp32 = (cfg_.kv_precision == KvPrecision::FP32);
    const bool is_q8 = (!is_fp32 && global_is_q8_);
    const int32_t greedy_id = (override_last_greedy_id >= 0) ? override_last_greedy_id : last_greedy_id_;
    const bool save_last = include_last_state && (greedy_id >= 0) && last_x_norm[size_t(hidden_slot)].size() == 1536;

    const int local_saved_len = std::min(pos_, local_ring_cap_);
    const int local_start_pos = pos_ - local_saved_len;

    KvCacheHeader hdr{};
    std::memcpy(hdr.magic, kKvCacheMagic, 8);
    hdr.version = kKvCacheVersion;
    hdr.flags = (is_q8 ? kKvFlagGlobalQ8 : 0u) | (is_fp32 ? kKvFlagIsFp32 : 0u) |
                (save_last ? kKvFlagHasLastState : 0u);
    hdr.model_hash = model_fingerprint(model);
    hdr.pos = pos_;
    hdr.local_saved_len = local_saved_len;
    hdr.local_start_pos = local_start_pos;
    hdr.last_greedy_id = save_last ? greedy_id : -1;
    hdr.payload_hash = 0;

    std::string tmp_path = path + ".tmp." + std::to_string(long(getpid()));
    FILE *f = std::fopen(tmp_path.c_str(), "wb");
    if (!f) {
        res.error = "open_failed";
        return res;
    }

    size_t written = 0;
    uint64_t phash = 14695981039346656037ULL;
    bool ok = (std::fwrite(&hdr, 1, sizeof(hdr), f) == sizeof(hdr));
    written += sizeof(hdr);

    // 1. Token IDs
    if (ok) {
        ok = write_and_hash(f, tokens_.data(), size_t(pos_) * sizeof(int32_t), phash, written);
    }
    // 2. Optional last_x_norm for zero-prefill greedy + Assistant MTP resume
    if (ok && save_last) {
        ok = write_and_hash(f, last_x_norm[size_t(hidden_slot)].data(), 1536 * sizeof(float), phash, written);
    }
    // 3. 12 local sliding-window layers in logical chronological order [local_start_pos .. pos_-1]
    for (int i = 0; i < 15 && ok; ++i) {
        const KvLayer &L = kv_[size_t(i)];
        if (L.is_global) continue;
        const int slot0 = local_start_pos % L.capacity;
        const int n1 = std::min(local_saved_len, L.capacity - slot0);
        const int n2 = local_saved_len - n1;
        const size_t hd = size_t(L.head_dim);
        if (is_fp32) {
            ok = write_and_hash(f, L.k32.data() + size_t(slot0) * hd, size_t(n1) * hd * sizeof(float), phash, written) &&
                 write_and_hash(f, L.k32.data(), size_t(n2) * hd * sizeof(float), phash, written) &&
                 write_and_hash(f, L.v32.data() + size_t(slot0) * hd, size_t(n1) * hd * sizeof(float), phash, written) &&
                 write_and_hash(f, L.v32.data(), size_t(n2) * hd * sizeof(float), phash, written);
        } else {
            ok = write_and_hash(f, L.k16.data() + size_t(slot0) * hd, size_t(n1) * hd * sizeof(uint16_t), phash, written) &&
                 write_and_hash(f, L.k16.data(), size_t(n2) * hd * sizeof(uint16_t), phash, written) &&
                 write_and_hash(f, L.v16.data() + size_t(slot0) * hd, size_t(n1) * hd * sizeof(uint16_t), phash, written) &&
                 write_and_hash(f, L.v16.data(), size_t(n2) * hd * sizeof(uint16_t), phash, written);
        }
    }
    // 4. 3 global linear layers [0 .. pos_-1]
    for (int i = 0; i < 15 && ok; ++i) {
        const KvLayer &L = kv_[size_t(i)];
        if (!L.is_global) continue;
        const size_t n = size_t(pos_) * size_t(L.head_dim);
        const size_t nb = size_t(pos_) * size_t(L.head_dim / 32);
        if (is_fp32) {
            ok = write_and_hash(f, L.k32.data(), n * sizeof(float), phash, written) &&
                 write_and_hash(f, L.v32.data(), n * sizeof(float), phash, written);
        } else if (is_q8) {
            ok = write_and_hash(f, L.k8.data(), n * sizeof(int8_t), phash, written) &&
                 write_and_hash(f, L.k8_s.data(), nb * sizeof(float), phash, written) &&
                 write_and_hash(f, L.v8.data(), n * sizeof(int8_t), phash, written) &&
                 write_and_hash(f, L.v8_s.data(), nb * sizeof(float), phash, written);
        } else {
            ok = write_and_hash(f, L.k16.data(), n * sizeof(uint16_t), phash, written) &&
                 write_and_hash(f, L.v16.data(), n * sizeof(uint16_t), phash, written);
        }
    }

    if (ok) {
        hdr.payload_hash = phash;
        ok = (std::fseek(f, 0, SEEK_SET) == 0) &&
             (std::fwrite(&hdr, 1, sizeof(hdr), f) == sizeof(hdr)) &&
             (std::fflush(f) == 0);
    }
    if (std::fclose(f) != 0) ok = false;
    if (!ok) {
        std::remove(tmp_path.c_str());
        res.error = "write_failed";
        return res;
    }
    if (std::rename(tmp_path.c_str(), path.c_str()) != 0) {
        std::remove(tmp_path.c_str());
        res.error = "rename_failed";
        return res;
    }

    res.ok = true;
    res.saved_tokens = pos_;
    res.bytes_written = written;
    res.save_ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count();
    res.mode = is_fp32 ? "fp32" : (is_q8 ? "q8" : "fp16");
    return res;
}

KvCacheLoadResult Session::load_kv_cache(const ModelView &model,
                                         const std::string &path,
                                         const std::vector<int32_t> *target_ids,
                                         bool allow_exact_last_state) {
    KvCacheLoadResult res{};
    auto t0 = std::chrono::steady_clock::now();

    FILE *f = std::fopen(path.c_str(), "rb");
    if (!f) {
        res.reason = "not_found";
        return res;
    }

    KvCacheHeader hdr{};
    if (std::fread(&hdr, 1, sizeof(hdr), f) != sizeof(hdr)) {
        std::fclose(f);
        res.reason = "truncated_header";
        return res;
    }
    if (std::memcmp(hdr.magic, kKvCacheMagic, 8) != 0 || hdr.version != kKvCacheVersion) {
        std::fclose(f);
        res.reason = "bad_magic";
        return res;
    }
    if (hdr.model_hash != model_fingerprint(model)) {
        std::fclose(f);
        res.reason = "model_mismatch";
        return res;
    }
    if (hdr.pos <= 0 || hdr.local_saved_len <= 0 || hdr.local_saved_len > hdr.pos ||
        hdr.local_start_pos != hdr.pos - hdr.local_saved_len) {
        std::fclose(f);
        res.reason = "corrupt_header";
        return res;
    }

    const bool file_fp32 = (hdr.flags & kKvFlagIsFp32) != 0;
    const bool file_q8 = (!file_fp32 && (hdr.flags & kKvFlagGlobalQ8) != 0);
    const bool file_has_last = (hdr.flags & kKvFlagHasLastState) != 0;
    res.cached_tokens = hdr.pos;
    res.mode = file_fp32 ? "fp32" : (file_q8 ? "q8" : "fp16");

    size_t read_tot = sizeof(hdr);
    uint64_t phash = 14695981039346656037ULL;

    std::vector<int32_t> saved_tokens(size_t(hdr.pos));
    if (!read_and_hash(f, saved_tokens.data(), size_t(hdr.pos) * sizeof(int32_t), phash, read_tot)) {
        std::fclose(f);
        res.reason = "truncated_tokens";
        return res;
    }

    int restore_len = hdr.pos;
    bool exact_hit = false;
    if (target_ids != nullptr) {
        const int target_n = int(target_ids->size());
        int lcp = 0;
        const int lim = std::min(hdr.pos, target_n);
        while (lcp < lim && saved_tokens[size_t(lcp)] == (*target_ids)[size_t(lcp)]) ++lcp;
        if (lcp == 0) {
            std::fclose(f);
            res.reason = "prefix_miss";
            return res;
        }
        if (lcp == target_n && lcp == hdr.pos && file_has_last && allow_exact_last_state) {
            restore_len = lcp;
            exact_hit = true;
        } else if (lcp == target_n) {
            // Replay only the final token to compute fresh logits / sampling distribution
            restore_len = lcp - 1;
            if (restore_len <= 0) {
                std::fclose(f);
                res.reason = "prefix_too_short";
                return res;
            }
        } else {
            restore_len = lcp;
        }
    } else {
        exact_hit = file_has_last && allow_exact_last_state;
    }

    if (restore_len > cfg_.max_context) {
        std::fclose(f);
        res.reason = "exceeds_max_context";
        return res;
    }

    // Verify local sliding-window coverage for future tokens starting at abs_pos = restore_len:
    // attention at restore_len requires local KV in [max(0, restore_len - sliding_window_) .. restore_len - 1].
    const int need_local_start = std::max(0, restore_len - sliding_window_);
    if (need_local_start < hdr.local_start_pos) {
        std::fclose(f);
        res.reason = "local_window_evicted";
        return res;
    }

    std::array<float, 1536> loaded_x_norm{};
    if (file_has_last) {
        if (!read_and_hash(f, loaded_x_norm.data(), 1536 * sizeof(float), phash, read_tot)) {
            std::fclose(f);
            res.reason = "truncated_last_state";
            return res;
        }
    }

    // Prepare session storage precision before loading global KV
    reset();
    const int target_total = target_ids ? int(target_ids->size()) : restore_len;
    if (cfg_.kv_precision == KvPrecision::Auto) {
        if (file_q8 || target_total > global_cap_) {
            alloc_global_q8(cfg_.max_context);
        }
    }

    const bool sess_fp32 = (cfg_.kv_precision == KvPrecision::FP32);
    const bool sess_q8 = (!sess_fp32 && global_is_q8_);

    // 3. Read 12 local sliding-window layers
    const int local_keep_start = std::max(hdr.local_start_pos, restore_len - local_ring_cap_);
    std::vector<float> tmp_f32(256);
    std::vector<uint16_t> tmp_f16(256);
    bool ok = true;
    for (int i = 0; i < 15 && ok; ++i) {
        KvLayer &L = kv_[size_t(i)];
        if (L.is_global) continue;
        const size_t hd = size_t(L.head_dim);
        for (int kv_idx = 0; kv_idx < 2 && ok; ++kv_idx) {
            for (int r = 0; r < hdr.local_saved_len && ok; ++r) {
                const int abs_p = hdr.local_start_pos + r;
                const bool keep = (abs_p >= local_keep_start && abs_p < restore_len);
                const size_t slot = size_t(abs_p % L.capacity);
                if (file_fp32) {
                    ok = read_and_hash(f, tmp_f32.data(), hd * sizeof(float), phash, read_tot);
                    if (ok && keep) {
                        if (sess_fp32) {
                            float *dst = (kv_idx == 0 ? L.k32.data() : L.v32.data()) + slot * hd;
                            std::memcpy(dst, tmp_f32.data(), hd * sizeof(float));
                        } else {
                            uint16_t *dst = (kv_idx == 0 ? L.k16.data() : L.v16.data()) + slot * hd;
                            for (size_t d = 0; d < hd; ++d) dst[d] = scalar::f32_to_fp16(tmp_f32[d]);
                        }
                    }
                } else {
                    if (keep && !sess_fp32) {
                        uint16_t *dst = (kv_idx == 0 ? L.k16.data() : L.v16.data()) + slot * hd;
                        ok = read_and_hash(f, dst, hd * sizeof(uint16_t), phash, read_tot);
                    } else {
                        ok = read_and_hash(f, tmp_f16.data(), hd * sizeof(uint16_t), phash, read_tot);
                        if (ok && keep && sess_fp32) {
                            float *dst = (kv_idx == 0 ? L.k32.data() : L.v32.data()) + slot * hd;
                            for (size_t d = 0; d < hd; ++d) dst[d] = scalar::fp16_to_f32(tmp_f16[d]);
                        }
                    }
                }
            }
        }
    }

    // 4. Read 3 global linear layers (bulk fast-path when precision matches; auto-convert otherwise)
    std::vector<float> g_f32(512);
    std::vector<uint16_t> g_f16(512);
    for (int i = 0; i < 15 && ok; ++i) {
        KvLayer &L = kv_[size_t(i)];
        if (!L.is_global) continue;
        const size_t hd = size_t(L.head_dim);        // 512
        const size_t nb = size_t(L.head_dim / 32);   // 16
        const size_t rem_rows = size_t(hdr.pos - restore_len);

        if (file_fp32 && sess_fp32) {
            ok = read_and_hash(f, L.k32.data(), size_t(restore_len) * hd * sizeof(float), phash, read_tot) &&
                 skip_and_hash(f, rem_rows * hd * sizeof(float), phash, read_tot) &&
                 read_and_hash(f, L.v32.data(), size_t(restore_len) * hd * sizeof(float), phash, read_tot) &&
                 skip_and_hash(f, rem_rows * hd * sizeof(float), phash, read_tot);
        } else if (file_q8 && sess_q8) {
            ok = read_and_hash(f, L.k8.data(), size_t(restore_len) * hd * sizeof(int8_t), phash, read_tot) &&
                 skip_and_hash(f, rem_rows * hd * sizeof(int8_t), phash, read_tot) &&
                 read_and_hash(f, L.k8_s.data(), size_t(restore_len) * nb * sizeof(float), phash, read_tot) &&
                 skip_and_hash(f, rem_rows * nb * sizeof(float), phash, read_tot) &&
                 read_and_hash(f, L.v8.data(), size_t(restore_len) * hd * sizeof(int8_t), phash, read_tot) &&
                 skip_and_hash(f, rem_rows * hd * sizeof(int8_t), phash, read_tot) &&
                 read_and_hash(f, L.v8_s.data(), size_t(restore_len) * nb * sizeof(float), phash, read_tot) &&
                 skip_and_hash(f, rem_rows * nb * sizeof(float), phash, read_tot);
        } else if (!file_fp32 && !file_q8 && !sess_fp32 && !sess_q8) {
            ok = read_and_hash(f, L.k16.data(), size_t(restore_len) * hd * sizeof(uint16_t), phash, read_tot) &&
                 skip_and_hash(f, rem_rows * hd * sizeof(uint16_t), phash, read_tot) &&
                 read_and_hash(f, L.v16.data(), size_t(restore_len) * hd * sizeof(uint16_t), phash, read_tot) &&
                 skip_and_hash(f, rem_rows * hd * sizeof(uint16_t), phash, read_tot);
        } else if (file_q8) {
            // File is Q8_0, session is FP16 or FP32
            std::vector<int8_t> rq(size_t(restore_len) * hd);
            std::vector<float> rs(size_t(restore_len) * nb);
            for (int kv_idx = 0; kv_idx < 2 && ok; ++kv_idx) {
                ok = read_and_hash(f, rq.data(), size_t(restore_len) * hd * sizeof(int8_t), phash, read_tot) &&
                     skip_and_hash(f, rem_rows * hd * sizeof(int8_t), phash, read_tot) &&
                     read_and_hash(f, rs.data(), size_t(restore_len) * nb * sizeof(float), phash, read_tot) &&
                     skip_and_hash(f, rem_rows * nb * sizeof(float), phash, read_tot);
                if (ok) {
                    for (int p = 0; p < restore_len; ++p) {
                        const int8_t *src = rq.data() + size_t(p) * hd;
                        const float *sc = rs.data() + size_t(p) * nb;
                        if (sess_fp32) {
                            float *dst = (kv_idx == 0 ? L.k32.data() : L.v32.data()) + size_t(p) * hd;
                            for (size_t b = 0; b < nb; ++b) {
                                for (size_t j = 0; j < 32; ++j) dst[b * 32 + j] = float(src[b * 32 + j]) * sc[b];
                            }
                        } else {
                            uint16_t *dst = (kv_idx == 0 ? L.k16.data() : L.v16.data()) + size_t(p) * hd;
                            for (size_t b = 0; b < nb; ++b) {
                                for (size_t j = 0; j < 32; ++j) {
                                    dst[b * 32 + j] = scalar::f32_to_fp16(float(src[b * 32 + j]) * sc[b]);
                                }
                            }
                        }
                    }
                }
            }
        } else if (file_fp32) {
            // File is FP32, session is FP16 or Q8_0
            for (int kv_idx = 0; kv_idx < 2 && ok; ++kv_idx) {
                for (int p = 0; p < restore_len && ok; ++p) {
                    ok = read_and_hash(f, g_f32.data(), hd * sizeof(float), phash, read_tot);
                    if (ok) {
                        if (sess_q8) {
                            int8_t *dq = (kv_idx == 0 ? L.k8.data() : L.v8.data()) + size_t(p) * hd;
                            float *ds = (kv_idx == 0 ? L.k8_s.data() : L.v8_s.data()) + size_t(p) * nb;
                            quantize_q8_row(g_f32.data(), dq, ds, int(hd));
                        } else {
                            uint16_t *dst = (kv_idx == 0 ? L.k16.data() : L.v16.data()) + size_t(p) * hd;
                            for (size_t d = 0; d < hd; ++d) dst[d] = scalar::f32_to_fp16(g_f32[d]);
                        }
                    }
                }
                if (ok) ok = skip_and_hash(f, rem_rows * hd * sizeof(float), phash, read_tot);
            }
        } else {
            // File is FP16, session is Q8_0 or FP32
            for (int kv_idx = 0; kv_idx < 2 && ok; ++kv_idx) {
                for (int p = 0; p < restore_len && ok; ++p) {
                    ok = read_and_hash(f, g_f16.data(), hd * sizeof(uint16_t), phash, read_tot);
                    if (ok) {
                        if (sess_q8) {
                            int8_t *dq = (kv_idx == 0 ? L.k8.data() : L.v8.data()) + size_t(p) * hd;
                            float *ds = (kv_idx == 0 ? L.k8_s.data() : L.v8_s.data()) + size_t(p) * nb;
                            quantize_q8_row_from_fp16(g_f16.data(), dq, ds, int(hd));
                        } else {
                            float *dst = (kv_idx == 0 ? L.k32.data() : L.v32.data()) + size_t(p) * hd;
                            for (size_t d = 0; d < hd; ++d) dst[d] = scalar::fp16_to_f32(g_f16[d]);
                        }
                    }
                }
                if (ok) ok = skip_and_hash(f, rem_rows * hd * sizeof(uint16_t), phash, read_tot);
            }
        }
    }

    std::fclose(f);
    if (!ok) {
        reset();
        res.reason = "truncated_payload";
        return res;
    }
    if (phash != hdr.payload_hash) {
        reset();
        res.reason = "checksum_mismatch";
        return res;
    }

    pos_ = restore_len;
    tokens_.assign(saved_tokens.begin(), saved_tokens.begin() + restore_len);
    if (exact_hit) {
        std::memcpy(last_x_norm[0].data(), loaded_x_norm.data(), 1536 * sizeof(float));
        last_greedy_id_ = hdr.last_greedy_id;
        has_last_state_ = true;
    } else {
        last_greedy_id_ = -1;
        has_last_state_ = false;
    }

    res.hit = true;
    res.exact_hit = exact_hit;
    res.restored_tokens = restore_len;
    res.last_greedy_id = exact_hit ? hdr.last_greedy_id : -1;
    res.bytes_read = read_tot;
    res.load_ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count();
    return res;
}

}  // namespace e2b
