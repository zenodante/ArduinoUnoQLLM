#include "minicpm5/session.hpp"

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstring>
#include <stdexcept>
#include <unistd.h>

#if defined(__aarch64__)
#include <arm_neon.h>
#endif

#include "kernels/scalar/minicpm5_quant.hpp"

namespace minicpm5 {

namespace {

constexpr int kKvRowElems = 256;    // 2 KV heads x 128 head_dim
constexpr int kKvRowBlocks = 8;     // 256 / 32
constexpr char kCacheMagicLegacy[8] = {'C', 'P', 'M', '5', 'K', 'V', '0', '1'};
constexpr char kCacheMagic[8] = {'C', 'P', 'M', '5', 'K', 'V', '0', '2'};
constexpr uint32_t kCacheVersion = 2;
constexpr uint32_t kFlagQ8 = 1u << 0;
constexpr uint32_t kFlagFp32 = 1u << 1;
constexpr uint32_t kFlagHasLast = 1u << 2;

struct CacheHeader {
    char magic[8];
    uint32_t version;
    uint32_t flags;
    uint64_t model_hash;
    int32_t pos;
    int32_t last_greedy_id;
    uint64_t payload_hash;
    uint32_t backend_id;      // 1=ScalarFP32, 2=NeonFP32, 3=NeonA8
    uint32_t math_version;    // kComputeMathVersion (attention exp / quant / reduction semantics)
    uint32_t kv_policy;       // uint32_t(KvPrecision)
    int32_t kv_q8_threshold;  // Auto threshold in tokens
    int32_t promoted_at_pos;  // -1 if never promoted; exact pos where Auto promoted FP16->Q8
    uint32_t reserved0;
};
static_assert(sizeof(CacheHeader) == 64, "CacheHeader must be 64 bytes");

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

inline bool write_hash(FILE *f, const void *ptr, size_t nbytes, uint64_t &h, size_t &written) {
    if (nbytes == 0) return true;
    if (std::fwrite(ptr, 1, nbytes, f) != nbytes) return false;
    h = hash_bytes_fast(h, ptr, nbytes);
    written += nbytes;
    return true;
}

inline bool read_hash(FILE *f, void *ptr, size_t nbytes, uint64_t &h, size_t &read_tot) {
    if (nbytes == 0) return true;
    if (std::fread(ptr, 1, nbytes, f) != nbytes) return false;
    h = hash_bytes_fast(h, ptr, nbytes);
    read_tot += nbytes;
    return true;
}

inline bool skip_hash(FILE *f, size_t nbytes, uint64_t &h, size_t &read_tot) {
    uint8_t buf[16384];
    size_t rem = nbytes;
    while (rem > 0) {
        size_t chunk = std::min(rem, sizeof(buf));
        if (!read_hash(f, buf, chunk, h, read_tot)) return false;
        rem -= chunk;
    }
    return true;
}

inline void quantize_q8_row(const float *src, int8_t *dst_q, float *dst_s, int n) {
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

inline void quantize_q8_row_from_fp16(const uint16_t *src, int8_t *dst_q, float *dst_s, int n) {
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

}  // namespace

void Session::init(const ModelView &model, const SessionConfig &cfg) {
    if (cfg.max_context < 1 || cfg.max_context > 131072) {
        throw std::runtime_error("invalid max_context");
    }
    cfg_ = cfg;
    pos_ = 0;
    tokens_.clear();
    tokens_.reserve(size_t(std::min(cfg.max_context, 4096)));
    last_greedy_id_ = -1;
    has_last_state_ = false;
    promoted_to_q8_ = false;
    promoted_at_pos_ = -1;
    promote_ms_ = 0.0;
    rng_.seed(cfg.seed);

    if (cfg.kv_precision == KvPrecision::Q8_0) {
        is_q8_ = true;
        kv_cap_ = cfg.max_context;
    } else if (cfg.kv_precision == KvPrecision::Auto) {
        if (cfg.kv_q8_threshold <= 0) {
            is_q8_ = true;
            kv_cap_ = cfg.max_context;
        } else {
            is_q8_ = false;
            kv_cap_ = std::min(cfg.max_context, cfg.kv_q8_threshold);
        }
    } else {
        is_q8_ = false;
        kv_cap_ = cfg.max_context;
    }

    for (auto &L : kv_) {
        L.k16.clear(); L.v16.clear();
        L.k8.clear();  L.k8_s.clear();
        L.v8.clear();  L.v8_s.clear();
        L.k32.clear(); L.v32.clear();
        const size_t n = size_t(kv_cap_) * size_t(kKvRowElems);
        const size_t nb = size_t(kv_cap_) * size_t(kKvRowBlocks);
        if (cfg.kv_precision == KvPrecision::FP32) {
            L.k32.assign(n, 0.0f);
            L.v32.assign(n, 0.0f);
        } else if (is_q8_) {
            L.k8.assign(n, 0);
            L.k8_s.assign(nb, 0.0f);
            L.v8.assign(n, 0);
            L.v8_s.assign(nb, 0.0f);
        } else {
            L.k16.assign(n, 0);
            L.v16.assign(n, 0);
        }
    }

    const double base = double(model.meta().rope_freq_base);  // 5000000.0
    for (int j = 0; j < 64; ++j) {
        inv_freq_[size_t(j)] = std::pow(base, -2.0 * double(j) / 128.0);
    }
    rope_table_len_ = std::min(cfg.max_context, 4096);
    rope_cos_.resize(size_t(rope_table_len_) * 64);
    rope_sin_.resize(size_t(rope_table_len_) * 64);
    for (int p = 0; p < rope_table_len_; ++p) {
        for (int j = 0; j < 64; ++j) {
            double ang = double(p) * inv_freq_[size_t(j)];
            rope_cos_[size_t(p) * 64 + size_t(j)] = float(std::cos(ang));
            rope_sin_[size_t(p) * 64 + size_t(j)] = float(std::sin(ang));
        }
    }
    rope_cache_pos_.fill(-1);

    x.resize(2048);
    h.resize(2048);
    q.resize(2048);
    k.resize(256);
    v.resize(256);
    attn_out.resize(2048);
    attn_scores.resize(size_t(cfg.max_context));
    ffn_gate.resize(6144);
    ffn_up.resize(6144);
    ffn_out.resize(2048);
    logits.resize(model.meta().vocab_size);
}

void Session::alloc_fp16(int cap) {
    for (auto &L : kv_) {
        std::vector<int8_t>().swap(L.k8);
        std::vector<float>().swap(L.k8_s);
        std::vector<int8_t>().swap(L.v8);
        std::vector<float>().swap(L.v8_s);
        const size_t n = size_t(cap) * size_t(kKvRowElems);
        L.k16.assign(n, 0);
        L.v16.assign(n, 0);
    }
    kv_cap_ = cap;
    is_q8_ = false;
}

void Session::alloc_q8(int cap) {
    for (auto &L : kv_) {
        std::vector<uint16_t>().swap(L.k16);
        std::vector<uint16_t>().swap(L.v16);
        const size_t n = size_t(cap) * size_t(kKvRowElems);
        const size_t nb = size_t(cap) * size_t(kKvRowBlocks);
        L.k8.assign(n, 0);
        L.k8_s.assign(nb, 0.0f);
        L.v8.assign(n, 0);
        L.v8_s.assign(nb, 0.0f);
    }
    kv_cap_ = cap;
    is_q8_ = true;
}

void Session::reset() {
    pos_ = 0;
    tokens_.clear();
    last_greedy_id_ = -1;
    has_last_state_ = false;
    rng_.seed(cfg_.seed);
    if (cfg_.kv_precision == KvPrecision::Auto && is_q8_ && cfg_.kv_q8_threshold > 0) {
        alloc_fp16(std::min(cfg_.max_context, cfg_.kv_q8_threshold));
    }
    promoted_to_q8_ = false;
    promoted_at_pos_ = -1;
    promote_ms_ = 0.0;
    compute_backend_id_ = 0;
    compute_math_version_ = kComputeMathVersion;
}

const char *Session::kv_mode_str() const {
    switch (cfg_.kv_precision) {
        case KvPrecision::FP32: return "fp32";
        case KvPrecision::FP16: return "fp16";
        case KvPrecision::Q8_0: return "q8";
        case KvPrecision::Auto: return is_q8_ ? "auto:q8" : "auto:fp16";
    }
    return "fp16";
}

bool Session::ensure_kv_capacity(int needed_len, int valid_len) {
    if (cfg_.kv_precision != KvPrecision::Auto || is_q8_ || needed_len <= kv_cap_) {
        return false;
    }
    if (needed_len > cfg_.max_context) {
        throw std::runtime_error("context length exceeded in ensure_kv_capacity");
    }
    const int copy_n = std::max(0, std::min(valid_len >= 0 ? valid_len : pos_, kv_cap_));
    auto t0 = std::chrono::steady_clock::now();
    // Convert layer by layer, freeing each layer's FP16 buffer immediately to avoid peak RAM spike
    for (auto &L : kv_) {
        const size_t n = size_t(cfg_.max_context) * size_t(kKvRowElems);
        const size_t nb = size_t(cfg_.max_context) * size_t(kKvRowBlocks);
        L.k8.assign(n, 0);
        L.k8_s.assign(nb, 0.0f);
        L.v8.assign(n, 0);
        L.v8_s.assign(nb, 0.0f);
        for (int p = 0; p < copy_n; ++p) {
            const size_t off = size_t(p) * size_t(kKvRowElems);
            const size_t soff = size_t(p) * size_t(kKvRowBlocks);
            quantize_q8_row_from_fp16(L.k16.data() + off, L.k8.data() + off, L.k8_s.data() + soff, kKvRowElems);
            quantize_q8_row_from_fp16(L.v16.data() + off, L.v8.data() + off, L.v8_s.data() + soff, kKvRowElems);
        }
        std::vector<uint16_t>().swap(L.k16);
        std::vector<uint16_t>().swap(L.v16);
    }
    kv_cap_ = cfg_.max_context;
    is_q8_ = true;
    promoted_to_q8_ = true;
    promoted_at_pos_ = copy_n;
    promote_ms_ = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count();
    return true;
}

void Session::fill_rope(int abs_pos) const {
    const size_t s = size_t(abs_pos & 31);
    if (rope_cache_pos_[s] == abs_pos) return;
    for (int j = 0; j < 64; ++j) {
        double ang = double(abs_pos) * inv_freq_[size_t(j)];
        rope_cos_cache_[s][size_t(j)] = float(std::cos(ang));
        rope_sin_cache_[s][size_t(j)] = float(std::sin(ang));
    }
    rope_cache_pos_[s] = abs_pos;
}

const float *Session::rope_cos(int abs_pos) const {
    if (abs_pos < rope_table_len_) return &rope_cos_[size_t(abs_pos) * 64];
    fill_rope(abs_pos);
    return rope_cos_cache_[size_t(abs_pos & 31)].data();
}

const float *Session::rope_sin(int abs_pos) const {
    if (abs_pos < rope_table_len_) return &rope_sin_[size_t(abs_pos) * 64];
    fill_rope(abs_pos);
    return rope_sin_cache_[size_t(abs_pos & 31)].data();
}

void Session::write_kv(int layer, int abs_pos, const float *k_in, const float *v_in) {
    if (abs_pos >= kv_cap_) {
        ensure_kv_capacity(abs_pos + 1, std::min(abs_pos, kv_cap_));
    }
    KvLayer &L = kv_[size_t(layer)];
    const size_t off = size_t(abs_pos) * size_t(kKvRowElems);
    if (cfg_.kv_precision == KvPrecision::FP32) {
        std::memcpy(L.k32.data() + off, k_in, size_t(kKvRowElems) * sizeof(float));
        std::memcpy(L.v32.data() + off, v_in, size_t(kKvRowElems) * sizeof(float));
    } else if (is_q8_) {
        const size_t soff = size_t(abs_pos) * size_t(kKvRowBlocks);
        quantize_q8_row(k_in, L.k8.data() + off, L.k8_s.data() + soff, kKvRowElems);
        quantize_q8_row(v_in, L.v8.data() + off, L.v8_s.data() + soff, kKvRowElems);
    } else {
        uint16_t *kd = L.k16.data() + off;
        uint16_t *vd = L.v16.data() + off;
#if defined(__aarch64__)
        for (int d = 0; d < kKvRowElems; d += 16) {
            vst1_u16(kd + d + 0, vreinterpret_u16_f16(vcvt_f16_f32(vld1q_f32(k_in + d + 0))));
            vst1_u16(kd + d + 4, vreinterpret_u16_f16(vcvt_f16_f32(vld1q_f32(k_in + d + 4))));
            vst1_u16(kd + d + 8, vreinterpret_u16_f16(vcvt_f16_f32(vld1q_f32(k_in + d + 8))));
            vst1_u16(kd + d + 12, vreinterpret_u16_f16(vcvt_f16_f32(vld1q_f32(k_in + d + 12))));
            vst1_u16(vd + d + 0, vreinterpret_u16_f16(vcvt_f16_f32(vld1q_f32(v_in + d + 0))));
            vst1_u16(vd + d + 4, vreinterpret_u16_f16(vcvt_f16_f32(vld1q_f32(v_in + d + 4))));
            vst1_u16(vd + d + 8, vreinterpret_u16_f16(vcvt_f16_f32(vld1q_f32(v_in + d + 8))));
            vst1_u16(vd + d + 12, vreinterpret_u16_f16(vcvt_f16_f32(vld1q_f32(v_in + d + 12))));
        }
#else
        for (int d = 0; d < kKvRowElems; ++d) {
            kd[d] = scalar::f32_to_fp16(k_in[d]);
            vd[d] = scalar::f32_to_fp16(v_in[d]);
        }
#endif
    }
}

const float *Session::read_k_f32(int layer, int abs_pos, float *tmp) const {
    const KvLayer &L = kv_[size_t(layer)];
    const size_t off = size_t(abs_pos) * size_t(kKvRowElems);
    if (cfg_.kv_precision == KvPrecision::FP32) return L.k32.data() + off;
    if (is_q8_) {
        const int8_t *ks = L.k8.data() + off;
        const float *sc = L.k8_s.data() + size_t(abs_pos) * size_t(kKvRowBlocks);
        for (int b = 0; b < kKvRowBlocks; ++b) {
            const float s = sc[b];
            for (int i = 0; i < 32; ++i) tmp[b * 32 + i] = float(ks[b * 32 + i]) * s;
        }
        return tmp;
    }
    const uint16_t *ks = L.k16.data() + off;
    for (int d = 0; d < kKvRowElems; ++d) tmp[d] = scalar::fp16_to_f32(ks[d]);
    return tmp;
}

const float *Session::read_v_f32(int layer, int abs_pos, float *tmp) const {
    const KvLayer &L = kv_[size_t(layer)];
    const size_t off = size_t(abs_pos) * size_t(kKvRowElems);
    if (cfg_.kv_precision == KvPrecision::FP32) return L.v32.data() + off;
    if (is_q8_) {
        const int8_t *vs = L.v8.data() + off;
        const float *sc = L.v8_s.data() + size_t(abs_pos) * size_t(kKvRowBlocks);
        for (int b = 0; b < kKvRowBlocks; ++b) {
            const float s = sc[b];
            for (int i = 0; i < 32; ++i) tmp[b * 32 + i] = float(vs[b * 32 + i]) * s;
        }
        return tmp;
    }
    const uint16_t *vs = L.v16.data() + off;
    for (int d = 0; d < kKvRowElems; ++d) tmp[d] = scalar::fp16_to_f32(vs[d]);
    return tmp;
}

const uint16_t *Session::k_fp16_ptr(int layer, int abs_pos, int kvh) const {
    return kv_[size_t(layer)].k16.data() + size_t(abs_pos) * size_t(kKvRowElems) + size_t(kvh) * 128;
}

const uint16_t *Session::v_fp16_ptr(int layer, int abs_pos, int kvh) const {
    return kv_[size_t(layer)].v16.data() + size_t(abs_pos) * size_t(kKvRowElems) + size_t(kvh) * 128;
}

const int8_t *Session::k_q8_ptr(int layer, int abs_pos, int kvh) const {
    return kv_[size_t(layer)].k8.data() + size_t(abs_pos) * size_t(kKvRowElems) + size_t(kvh) * 128;
}

const float *Session::k_q8_scales(int layer, int abs_pos, int kvh) const {
    return kv_[size_t(layer)].k8_s.data() + size_t(abs_pos) * size_t(kKvRowBlocks) + size_t(kvh) * 4;
}

const int8_t *Session::v_q8_ptr(int layer, int abs_pos, int kvh) const {
    return kv_[size_t(layer)].v8.data() + size_t(abs_pos) * size_t(kKvRowElems) + size_t(kvh) * 128;
}

const float *Session::v_q8_scales(int layer, int abs_pos, int kvh) const {
    return kv_[size_t(layer)].v8_s.data() + size_t(abs_pos) * size_t(kKvRowBlocks) + size_t(kvh) * 4;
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

KvCacheSaveResult Session::save_kv_cache(const ModelView &model,
                                         const std::string &path,
                                         int32_t override_last_greedy_id,
                                         bool include_last_state) const {
    KvCacheSaveResult res{};
    auto t0 = std::chrono::steady_clock::now();
    if (pos_ <= 0) { res.error = "empty_session"; return res; }
    if (int(tokens_.size()) < pos_) { res.error = "missing_token_history"; return res; }

    const bool is_fp32 = (cfg_.kv_precision == KvPrecision::FP32);
    const bool is_q8 = (!is_fp32 && is_q8_);
    const int32_t greedy_id = (override_last_greedy_id >= 0) ? override_last_greedy_id : last_greedy_id_;
    const bool save_last = include_last_state && (greedy_id >= 0);

    CacheHeader hdr{};
    std::memcpy(hdr.magic, kCacheMagic, 8);
    hdr.version = kCacheVersion;
    hdr.flags = (is_q8 ? kFlagQ8 : 0u) | (is_fp32 ? kFlagFp32 : 0u) | (save_last ? kFlagHasLast : 0u);
    hdr.model_hash = model.fingerprint();
    hdr.pos = pos_;
    hdr.last_greedy_id = save_last ? greedy_id : -1;
    hdr.backend_id = compute_backend_id_;
    hdr.math_version = compute_math_version_;
    hdr.kv_policy = uint32_t(cfg_.kv_precision);
    hdr.kv_q8_threshold = cfg_.kv_q8_threshold;
    hdr.promoted_at_pos = promoted_at_pos_;
    hdr.reserved0 = 0;

    std::string tmp_path = path + ".tmp." + std::to_string(long(getpid()));
    FILE *f = std::fopen(tmp_path.c_str(), "wb");
    if (!f) { res.error = "open_failed"; return res; }

    size_t written = 0;
    uint64_t phash = 14695981039346656037ULL;
    bool ok = (std::fwrite(&hdr, 1, sizeof(hdr), f) == sizeof(hdr));
    written += sizeof(hdr);

    if (ok) ok = write_hash(f, tokens_.data(), size_t(pos_) * sizeof(int32_t), phash, written);

    const size_t n = size_t(pos_) * size_t(kKvRowElems);
    const size_t nb = size_t(pos_) * size_t(kKvRowBlocks);
    for (int i = 0; i < 42 && ok; ++i) {
        const KvLayer &L = kv_[size_t(i)];
        if (is_fp32) {
            ok = write_hash(f, L.k32.data(), n * sizeof(float), phash, written) &&
                 write_hash(f, L.v32.data(), n * sizeof(float), phash, written);
        } else if (is_q8) {
            ok = write_hash(f, L.k8.data(), n * sizeof(int8_t), phash, written) &&
                 write_hash(f, L.k8_s.data(), nb * sizeof(float), phash, written) &&
                 write_hash(f, L.v8.data(), n * sizeof(int8_t), phash, written) &&
                 write_hash(f, L.v8_s.data(), nb * sizeof(float), phash, written);
        } else {
            ok = write_hash(f, L.k16.data(), n * sizeof(uint16_t), phash, written) &&
                 write_hash(f, L.v16.data(), n * sizeof(uint16_t), phash, written);
        }
    }

    if (ok) {
        hdr.payload_hash = phash;
        ok = (std::fseek(f, 0, SEEK_SET) == 0) &&
             (std::fwrite(&hdr, 1, sizeof(hdr), f) == sizeof(hdr)) &&
             (std::fflush(f) == 0);
    }
    if (std::fclose(f) != 0) ok = false;
    if (!ok || std::rename(tmp_path.c_str(), path.c_str()) != 0) {
        std::remove(tmp_path.c_str());
        res.error = ok ? "rename_failed" : "write_failed";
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
    if (!f) { res.reason = "not_found"; return res; }

    CacheHeader hdr{};
    if (std::fread(&hdr, 1, sizeof(hdr), f) != sizeof(hdr)) {
        std::fclose(f); res.reason = "truncated_header"; return res;
    }
    if (std::memcmp(hdr.magic, kCacheMagicLegacy, 8) == 0) {
        std::fclose(f); res.reason = "legacy_kv_version"; return res;
    }
    if (std::memcmp(hdr.magic, kCacheMagic, 8) != 0 || hdr.version != kCacheVersion) {
        std::fclose(f); res.reason = "bad_magic"; return res;
    }
    if (hdr.model_hash != model.fingerprint()) {
        std::fclose(f); res.reason = "model_mismatch"; return res;
    }
    if (hdr.math_version != kComputeMathVersion) {
        std::fclose(f); res.reason = "math_version_mismatch"; return res;
    }
    if (compute_backend_id_ != 0 && hdr.backend_id != 0 && hdr.backend_id != compute_backend_id_) {
        std::fclose(f); res.reason = "backend_mismatch"; return res;
    }
    if (hdr.kv_policy != uint32_t(cfg_.kv_precision)) {
        std::fclose(f); res.reason = "kv_policy_mismatch"; return res;
    }
    if (hdr.pos <= 0) {
        std::fclose(f); res.reason = "corrupt_header"; return res;
    }

    const bool file_fp32 = (hdr.flags & kFlagFp32) != 0;
    const bool file_q8 = (!file_fp32 && (hdr.flags & kFlagQ8) != 0);
    const bool file_has_last = (hdr.flags & kFlagHasLast) != 0;
    if (cfg_.kv_precision == KvPrecision::Auto) {
        if (hdr.kv_q8_threshold != cfg_.kv_q8_threshold) {
            std::fclose(f); res.reason = "auto_threshold_mismatch"; return res;
        }
        if (file_q8 && cfg_.kv_q8_threshold > 0 &&
            (hdr.promoted_at_pos < 0 || hdr.promoted_at_pos > cfg_.kv_q8_threshold)) {
            std::fclose(f); res.reason = "auto_promotion_mismatch"; return res;
        }
        if (!file_q8 && hdr.promoted_at_pos >= 0) {
            std::fclose(f); res.reason = "auto_promotion_mismatch"; return res;
        }
    }
    res.cached_tokens = hdr.pos;
    res.mode = file_fp32 ? "fp32" : (file_q8 ? "q8" : "fp16");

    size_t read_tot = sizeof(hdr);
    uint64_t phash = 14695981039346656037ULL;

    std::vector<int32_t> saved_tokens(size_t(hdr.pos));
    if (!read_hash(f, saved_tokens.data(), size_t(hdr.pos) * sizeof(int32_t), phash, read_tot)) {
        std::fclose(f); res.reason = "truncated_tokens"; return res;
    }

    int restore_len = hdr.pos;
    bool exact_hit = false;
    if (target_ids != nullptr) {
        const int target_n = int(target_ids->size());
        int lcp = 0;
        const int lim = std::min(hdr.pos, target_n);
        while (lcp < lim && saved_tokens[size_t(lcp)] == (*target_ids)[size_t(lcp)]) ++lcp;
        if (lcp == 0) { std::fclose(f); res.reason = "prefix_miss"; return res; }
        if (lcp == target_n && lcp == hdr.pos && file_has_last && allow_exact_last_state) {
            restore_len = lcp;
            exact_hit = true;
        } else if (lcp == target_n) {
            restore_len = lcp - 1;
            if (restore_len <= 0) { std::fclose(f); res.reason = "prefix_too_short"; return res; }
        } else {
            restore_len = lcp;
        }
    } else {
        exact_hit = file_has_last && allow_exact_last_state;
    }

    if (restore_len > cfg_.max_context) {
        std::fclose(f); res.reason = "exceeds_max_context"; return res;
    }

    // Never use a compressed prefix to emulate an earlier FP16 branch.
    if (cfg_.kv_precision == KvPrecision::Auto && file_q8 &&
        cfg_.kv_q8_threshold > 0 && restore_len <= cfg_.kv_q8_threshold) {
        std::fclose(f);
        res.reason = "auto_precision_miss";
        return res;
    }
    reset();
    if (cfg_.kv_precision == KvPrecision::Auto && !is_q8_) {
        // Promote on the first committed suffix token beyond the threshold,
        // not when the requested prompt first becomes known.
        if (file_q8 || restore_len > kv_cap_) alloc_q8(cfg_.max_context);
    }

    const bool sess_fp32 = (cfg_.kv_precision == KvPrecision::FP32);
    const bool sess_q8 = (!sess_fp32 && is_q8_);
    const size_t rem_rows = size_t(hdr.pos - restore_len);
    std::vector<float> tmp_f32(kKvRowElems);
    std::vector<uint16_t> tmp_f16(kKvRowElems);
    bool ok = true;

    for (int i = 0; i < 42 && ok; ++i) {
        KvLayer &L = kv_[size_t(i)];
        if (file_fp32 && sess_fp32) {
            ok = read_hash(f, L.k32.data(), size_t(restore_len) * kKvRowElems * sizeof(float), phash, read_tot) &&
                 skip_hash(f, rem_rows * kKvRowElems * sizeof(float), phash, read_tot) &&
                 read_hash(f, L.v32.data(), size_t(restore_len) * kKvRowElems * sizeof(float), phash, read_tot) &&
                 skip_hash(f, rem_rows * kKvRowElems * sizeof(float), phash, read_tot);
        } else if (file_q8 && sess_q8) {
            ok = read_hash(f, L.k8.data(), size_t(restore_len) * kKvRowElems, phash, read_tot) &&
                 skip_hash(f, rem_rows * kKvRowElems, phash, read_tot) &&
                 read_hash(f, L.k8_s.data(), size_t(restore_len) * kKvRowBlocks * sizeof(float), phash, read_tot) &&
                 skip_hash(f, rem_rows * kKvRowBlocks * sizeof(float), phash, read_tot) &&
                 read_hash(f, L.v8.data(), size_t(restore_len) * kKvRowElems, phash, read_tot) &&
                 skip_hash(f, rem_rows * kKvRowElems, phash, read_tot) &&
                 read_hash(f, L.v8_s.data(), size_t(restore_len) * kKvRowBlocks * sizeof(float), phash, read_tot) &&
                 skip_hash(f, rem_rows * kKvRowBlocks * sizeof(float), phash, read_tot);
        } else if (!file_fp32 && !file_q8 && !sess_fp32 && !sess_q8) {
            ok = read_hash(f, L.k16.data(), size_t(restore_len) * kKvRowElems * sizeof(uint16_t), phash, read_tot) &&
                 skip_hash(f, rem_rows * kKvRowElems * sizeof(uint16_t), phash, read_tot) &&
                 read_hash(f, L.v16.data(), size_t(restore_len) * kKvRowElems * sizeof(uint16_t), phash, read_tot) &&
                 skip_hash(f, rem_rows * kKvRowElems * sizeof(uint16_t), phash, read_tot);
        } else if (file_q8) {
            std::vector<int8_t> rq(size_t(restore_len) * kKvRowElems);
            std::vector<float> rs(size_t(restore_len) * kKvRowBlocks);
            for (int kv_idx = 0; kv_idx < 2 && ok; ++kv_idx) {
                ok = read_hash(f, rq.data(), rq.size(), phash, read_tot) &&
                     skip_hash(f, rem_rows * kKvRowElems, phash, read_tot) &&
                     read_hash(f, rs.data(), rs.size() * sizeof(float), phash, read_tot) &&
                     skip_hash(f, rem_rows * kKvRowBlocks * sizeof(float), phash, read_tot);
                if (ok) {
                    for (int p = 0; p < restore_len; ++p) {
                        const int8_t *src = rq.data() + size_t(p) * kKvRowElems;
                        const float *sc = rs.data() + size_t(p) * kKvRowBlocks;
                        if (sess_fp32) {
                            float *dst = (kv_idx == 0 ? L.k32.data() : L.v32.data()) + size_t(p) * kKvRowElems;
                            for (int b = 0; b < kKvRowBlocks; ++b)
                                for (int j = 0; j < 32; ++j) dst[b * 32 + j] = float(src[b * 32 + j]) * sc[b];
                        } else {
                            uint16_t *dst = (kv_idx == 0 ? L.k16.data() : L.v16.data()) + size_t(p) * kKvRowElems;
                            for (int b = 0; b < kKvRowBlocks; ++b)
                                for (int j = 0; j < 32; ++j) dst[b * 32 + j] = scalar::f32_to_fp16(float(src[b * 32 + j]) * sc[b]);
                        }
                    }
                }
            }
        } else if (file_fp32) {
            for (int kv_idx = 0; kv_idx < 2 && ok; ++kv_idx) {
                for (int p = 0; p < restore_len && ok; ++p) {
                    ok = read_hash(f, tmp_f32.data(), kKvRowElems * sizeof(float), phash, read_tot);
                    if (ok) {
                        if (sess_q8) {
                            int8_t *dq = (kv_idx == 0 ? L.k8.data() : L.v8.data()) + size_t(p) * kKvRowElems;
                            float *ds = (kv_idx == 0 ? L.k8_s.data() : L.v8_s.data()) + size_t(p) * kKvRowBlocks;
                            quantize_q8_row(tmp_f32.data(), dq, ds, kKvRowElems);
                        } else {
                            uint16_t *dst = (kv_idx == 0 ? L.k16.data() : L.v16.data()) + size_t(p) * kKvRowElems;
                            for (int d = 0; d < kKvRowElems; ++d) dst[d] = scalar::f32_to_fp16(tmp_f32[size_t(d)]);
                        }
                    }
                }
                if (ok) ok = skip_hash(f, rem_rows * kKvRowElems * sizeof(float), phash, read_tot);
            }
        } else {
            for (int kv_idx = 0; kv_idx < 2 && ok; ++kv_idx) {
                for (int p = 0; p < restore_len && ok; ++p) {
                    ok = read_hash(f, tmp_f16.data(), kKvRowElems * sizeof(uint16_t), phash, read_tot);
                    if (ok) {
                        if (sess_q8) {
                            int8_t *dq = (kv_idx == 0 ? L.k8.data() : L.v8.data()) + size_t(p) * kKvRowElems;
                            float *ds = (kv_idx == 0 ? L.k8_s.data() : L.v8_s.data()) + size_t(p) * kKvRowBlocks;
                            quantize_q8_row_from_fp16(tmp_f16.data(), dq, ds, kKvRowElems);
                        } else {
                            float *dst = (kv_idx == 0 ? L.k32.data() : L.v32.data()) + size_t(p) * kKvRowElems;
                            for (int d = 0; d < kKvRowElems; ++d) dst[d] = scalar::fp16_to_f32(tmp_f16[size_t(d)]);
                        }
                    }
                }
                if (ok) ok = skip_hash(f, rem_rows * kKvRowElems * sizeof(uint16_t), phash, read_tot);
            }
        }
    }

    std::fclose(f);
    if (!ok || phash != hdr.payload_hash) {
        reset();
        res.reason = ok ? "checksum_mismatch" : "truncated_payload";
        return res;
    }

    pos_ = restore_len;
    tokens_.assign(saved_tokens.begin(), saved_tokens.begin() + restore_len);
    last_greedy_id_ = exact_hit ? hdr.last_greedy_id : -1;
    has_last_state_ = exact_hit;
    compute_backend_id_ = hdr.backend_id;
    compute_math_version_ = hdr.math_version;
    if (cfg_.kv_precision == KvPrecision::Auto && file_q8) {
        promoted_at_pos_ = hdr.promoted_at_pos;
        promoted_to_q8_ = (promoted_at_pos_ >= 0);
    } else {
        promoted_at_pos_ = -1;
        promoted_to_q8_ = false;
    }

    res.hit = true;
    res.exact_hit = exact_hit;
    res.restored_tokens = restore_len;
    res.last_greedy_id = last_greedy_id_;
    res.bytes_read = read_tot;
    res.load_ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count();
    return res;
}

}  // namespace minicpm5
