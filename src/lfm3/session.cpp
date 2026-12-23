#include "lfm3/session.hpp"

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstring>
#include <limits>
#include <stdexcept>
#include <unordered_set>

#include "kernels/scalar/lfm3_quant.hpp"

namespace lfm3 {

namespace {

constexpr char kCacheMagic[8] = {'L', 'F', 'M', '3', 'K', 'V', '0', '2'};
constexpr uint32_t kCacheFormatVersion = 2;

inline KvPrecision normalize_kv_policy(KvPrecision p) {
    return (p == KvPrecision::Q8_0) ? KvPrecision::GlobalQ8SwaFP16 : p;
}

inline uint64_t fnv1a_update(uint64_t h, const void *ptr, size_t nbytes) {
    const uint8_t *p = static_cast<const uint8_t *>(ptr);
    for (size_t i = 0; i < nbytes; ++i) {
        h ^= uint64_t(p[i]);
        h *= 1099511628211ULL;
    }
    return h;
}

inline void quantize_q8_kv_vec(const float *src512, int8_t *dst512, float *scales16) {
    for (int b = 0; b < 16; ++b) {
        const float *p = src512 + b * 32;
        float amax = 0.0f;
        for (int i = 0; i < 32; ++i) amax = std::max(amax, std::fabs(p[i]));
        if (amax == 0.0f) {
            scales16[b] = 0.0f;
            std::memset(dst512 + b * 32, 0, 32);
        } else {
            const float sc = amax / 127.0f;
            const float inv = 127.0f / amax;
            scales16[b] = sc;
            for (int i = 0; i < 32; ++i) {
                int q = int(std::lrintf(p[i] * inv));
                dst512[b * 32 + i] = int8_t(std::max(-127, std::min(127, q)));
            }
        }
    }
}

inline void dequantize_q8_kv_vec(const int8_t *src512, const float *scales16, float *dst512) {
    for (int b = 0; b < 16; ++b) {
        const float sc = scales16[b];
        for (int i = 0; i < 32; ++i) {
            dst512[b * 32 + i] = float(src512[b * 32 + i]) * sc;
        }
    }
}

struct CacheHeader {
    char magic[8];
    uint32_t format_version;
    uint32_t compute_backend_id;
    uint32_t compute_math_version;
    uint32_t kv_precision;
    int32_t kv_q8_threshold;
    uint32_t sliding_always_fp16;
    uint64_t model_fingerprint;
    uint64_t template_hash;
    int32_t pos;
    int32_t last_greedy_id;
    uint32_t has_last_state;
    uint32_t global_is_q8;
    uint32_t swa_prec;
    uint32_t num_global_pages;
    uint64_t payload_checksum;
};

}  // namespace

void GlobalKvPage::alloc(PagePrec p) {
    prec = p;
    k16.clear(); v16.clear();
    k8.clear(); k8_s.clear(); v8.clear(); v8_s.clear();
    k32.clear(); v32.clear();
    const size_t elems = size_t(kKvPageSize) * (kNumKvHeads * kHeadDim);
    if (p == PagePrec::FP16) {
        k16.assign(elems, 0);
        v16.assign(elems, 0);
    } else if (p == PagePrec::Q8_0) {
        k8.assign(elems, 0);
        k8_s.assign(size_t(kKvPageSize) * 16, 0.0f);
        v8.assign(elems, 0);
        v8_s.assign(size_t(kKvPageSize) * 16, 0.0f);
    } else {
        k32.assign(elems, 0.0f);
        v32.assign(elems, 0.0f);
    }
}

void GlobalKvPage::promote_fp16_to_q8(int valid_in_page) {
    if (prec != PagePrec::FP16) return;
    const size_t elems = size_t(kKvPageSize) * (kNumKvHeads * kHeadDim);
    k8.assign(elems, 0);
    k8_s.assign(size_t(kKvPageSize) * 16, 0.0f);
    v8.assign(elems, 0);
    v8_s.assign(size_t(kKvPageSize) * 16, 0.0f);
    float tmp[kNumKvHeads * kHeadDim];
    const int n = std::min(valid_in_page, kKvPageSize);
    for (int i = 0; i < n; ++i) {
        const size_t base = size_t(i) * (kNumKvHeads * kHeadDim);
        for (int j = 0; j < kNumKvHeads * kHeadDim; ++j) tmp[j] = scalar::fp16_to_f32(k16[base + j]);
        quantize_q8_kv_vec(tmp, k8.data() + base, k8_s.data() + size_t(i) * 16);
        for (int j = 0; j < kNumKvHeads * kHeadDim; ++j) tmp[j] = scalar::fp16_to_f32(v16[base + j]);
        quantize_q8_kv_vec(tmp, v8.data() + base, v8_s.data() + size_t(i) * 16);
    }
    k16.clear(); k16.shrink_to_fit();
    v16.clear(); v16.shrink_to_fit();
    prec = PagePrec::Q8_0;
}

size_t GlobalKvPage::mem_bytes() const {
    return k16.size() * 2 + v16.size() * 2 +
           k8.size() + v8.size() + (k8_s.size() + v8_s.size()) * 4 +
           (k32.size() + v32.size()) * 4;
}

const char *Session::kv_mode_str() const {
    if (cfg_.kv_precision == KvPrecision::FP32) return "fp32";
    if (cfg_.kv_precision == KvPrecision::FP16) return "fp16";
    if (cfg_.kv_precision == KvPrecision::Q8_0 || cfg_.kv_precision == KvPrecision::GlobalQ8SwaFP16) {
        return "global-q8/swa-fp16";
    }
    return global_is_q8_ ? "auto(global-q8/swa-fp16)" : "auto(fp16)";
}

void Session::init(const ModelView &model, const SessionConfig &cfg) {
    cfg_ = cfg;
    model_fingerprint_ = model.fingerprint();
    template_hash_ = model.meta().chat_template_hash;
    if (cfg_.max_context < 1) cfg_.max_context = 4096;
    if (cfg_.max_context > int(model.meta().context_length)) {
        cfg_.max_context = int(model.meta().context_length);
    }

    // Allocate reusable single-step scratch
    x.assign(kHiddenSize, 0.0f);
    u.assign(kHiddenSize, 0.0f);
    bcx.assign(3 * kHiddenSize, 0.0f);
    conv_y.assign(kHiddenSize, 0.0f);
    q.assign(kNumQHeads * kHeadDim, 0.0f);
    k.assign(kNumKvHeads * kHeadDim, 0.0f);
    v.assign(kNumKvHeads * kHeadDim, 0.0f);
    gate.assign(kNumQHeads, 0.0f);
    attn_out.assign(kNumQHeads * kHeadDim, 0.0f);
    op_out.assign(kHiddenSize, 0.0f);
    ffn_gate.assign(kFfnSize, 0.0f);
    ffn_up.assign(kFfnSize, 0.0f);
    ffn_out.assign(kHiddenSize, 0.0f);
    logits.assign(kVocabSize, 0.0f);

    // 1) ShortConv state & staging
    for (int ci = 0; ci < kNumConvLayers; ++ci) {
        conv_hist_[size_t(ci)].assign(size_t(kConvHistoryLen) * kHiddenSize, 0.0f);
        conv_stage_[size_t(ci)].assign(size_t(kMaxVerifyM) * kHiddenSize, 0.0f);
    }

    // 2) Global KV staging (precision-matched buffers: FP32 / FP16 / Q8_0)
    const size_t st_elems = size_t(kMaxVerifyM) * kNumKvHeads * kHeadDim;
    for (int fi = 0; fi < kNumFullAttnLayers; ++fi) {
        global_k_stage_f32_[size_t(fi)].assign(st_elems, 0.0f);
        global_v_stage_f32_[size_t(fi)].assign(st_elems, 0.0f);
        global_k_stage_f16_[size_t(fi)].assign(st_elems, 0);
        global_v_stage_f16_[size_t(fi)].assign(st_elems, 0);
        global_k_stage_q8_[size_t(fi)].assign(st_elems, 0);
        global_v_stage_q8_[size_t(fi)].assign(st_elems, 0);
        global_k_stage_q8_s_[size_t(fi)].assign(size_t(kMaxVerifyM) * 16, 0.0f);
        global_v_stage_q8_s_[size_t(fi)].assign(size_t(kMaxVerifyM) * 16, 0.0f);
    }

    // 3) Sliding Window KV ring (256 slots) & precision-matched staging
    swa_prec_ = (cfg_.kv_precision == KvPrecision::FP32) ? PagePrec::FP32 : PagePrec::FP16;
    const size_t swa_elems = size_t(kSlidingWindow) * kNumKvHeads * kHeadDim;
    for (int si = 0; si < kNumSlidingAttnLayers; ++si) {
        if (swa_prec_ == PagePrec::FP32) {
            swa_k32_[size_t(si)].assign(swa_elems, 0.0f);
            swa_v32_[size_t(si)].assign(swa_elems, 0.0f);
            swa_k16_[size_t(si)].clear();
            swa_v16_[size_t(si)].clear();
        } else {
            swa_k16_[size_t(si)].assign(swa_elems, 0);
            swa_v16_[size_t(si)].assign(swa_elems, 0);
            swa_k32_[size_t(si)].clear();
            swa_v32_[size_t(si)].clear();
        }
        swa_k_stage_f32_[size_t(si)].assign(st_elems, 0.0f);
        swa_v_stage_f32_[size_t(si)].assign(st_elems, 0.0f);
        swa_k_stage_f16_[size_t(si)].assign(st_elems, 0);
        swa_v_stage_f16_[size_t(si)].assign(st_elems, 0);
    }

    // 4) Dual RoPE inverse frequencies (computed in double, exact match to modeling_lfm3.py)
    const double base_g = double(model.meta().rope_freq_base);
    const double base_s = double(model.meta().rope_freq_base_swa);
    for (int i = 0; i < 32; ++i) {
        inv_freq_global_[size_t(i)] = 1.0 / std::pow(base_g, double(2 * i) / double(kHeadDim));
    }
    for (int i = 0; i < 64; ++i) {
        inv_freq_swa_[size_t(i)] = 1.0 / std::pow(base_s, double(2 * i) / double(kHeadDim));
    }

    rope_table_len_ = std::min(cfg_.max_context, 4096);
    rope_g_cos_.resize(size_t(rope_table_len_) * 32);
    rope_g_sin_.resize(size_t(rope_table_len_) * 32);
    rope_s_cos_.resize(size_t(rope_table_len_) * 64);
    rope_s_sin_.resize(size_t(rope_table_len_) * 64);
    for (int p = 0; p < rope_table_len_; ++p) {
        for (int i = 0; i < 32; ++i) {
            double ang = double(p) * inv_freq_global_[size_t(i)];
            rope_g_cos_[size_t(p) * 32 + size_t(i)] = float(std::cos(ang));
            rope_g_sin_[size_t(p) * 32 + size_t(i)] = float(std::sin(ang));
        }
        for (int i = 0; i < 64; ++i) {
            double ang = double(p) * inv_freq_swa_[size_t(i)];
            rope_s_cos_[size_t(p) * 64 + size_t(i)] = float(std::cos(ang));
            rope_s_sin_[size_t(p) * 64 + size_t(i)] = float(std::sin(ang));
        }
    }
    rope_g_cache_pos_.fill(-1);
    rope_s_cache_pos_.fill(-1);

    reset();
}

void Session::reset() {
    pos_ = 0;
    staged_m_ = 0;
    tokens_.clear();
    last_greedy_id_ = -1;
    has_last_state_ = false;
    rng_.seed(cfg_.seed);

    global_is_q8_ = (cfg_.kv_precision == KvPrecision::Q8_0 ||
                     cfg_.kv_precision == KvPrecision::GlobalQ8SwaFP16);

    for (int ci = 0; ci < kNumConvLayers; ++ci) {
        std::fill(conv_hist_[size_t(ci)].begin(), conv_hist_[size_t(ci)].end(), 0.0f);
    }
    for (int fi = 0; fi < kNumFullAttnLayers; ++fi) {
        global_pages_[size_t(fi)].clear();
    }
    for (int si = 0; si < kNumSlidingAttnLayers; ++si) {
        std::fill(swa_k16_[size_t(si)].begin(), swa_k16_[size_t(si)].end(), uint16_t(0));
        std::fill(swa_v16_[size_t(si)].begin(), swa_v16_[size_t(si)].end(), uint16_t(0));
        std::fill(swa_k32_[size_t(si)].begin(), swa_k32_[size_t(si)].end(), 0.0f);
        std::fill(swa_v32_[size_t(si)].begin(), swa_v32_[size_t(si)].end(), 0.0f);
    }
}

void Session::ensure_page_writable(int fi, int page_idx) {
    auto &sp = global_pages_[size_t(fi)][size_t(page_idx)];
    if (sp.use_count() > 1) {
        sp = std::make_shared<GlobalKvPage>(*sp);
    }
}

void Session::ensure_global_capacity(int needed_len) {
    if (needed_len > cfg_.max_context) {
        throw std::runtime_error("LFM3 session exceeded max_context=" + std::to_string(cfg_.max_context));
    }
    const int need_pages = (needed_len + kKvPageSize - 1) / kKvPageSize;
    PagePrec p = PagePrec::FP16;
    if (cfg_.kv_precision == KvPrecision::FP32) p = PagePrec::FP32;
    else if (global_is_q8_) p = PagePrec::Q8_0;

    for (int fi = 0; fi < kNumFullAttnLayers; ++fi) {
        auto &vec = global_pages_[size_t(fi)];
        while (int(vec.size()) < need_pages) {
            auto pg = std::make_shared<GlobalKvPage>();
            pg->alloc(p);
            vec.push_back(std::move(pg));
        }
    }
}

void Session::maybe_promote_global_q8(int committed_len) {
    if (cfg_.kv_precision != KvPrecision::Auto || global_is_q8_) return;
    if (committed_len < cfg_.kv_q8_threshold) return;
    global_is_q8_ = true;
    for (int fi = 0; fi < kNumFullAttnLayers; ++fi) {
        auto &vec = global_pages_[size_t(fi)];
        for (size_t pi = 0; pi < vec.size(); ++pi) {
            ensure_page_writable(fi, int(pi));
            int valid = std::min(kKvPageSize, std::max(0, committed_len - int(pi) * kKvPageSize));
            vec[pi]->promote_fp16_to_q8(valid);
        }
    }
}

void Session::commit_token_id(int abs_pos, int32_t token_id) {
    if (abs_pos < 0) return;
    if (abs_pos >= int(tokens_.size())) tokens_.resize(size_t(abs_pos + 1), -1);
    tokens_[size_t(abs_pos)] = token_id;
    if (abs_pos + 1 > pos_) pos_ = abs_pos + 1;
}

void Session::begin_stage(int M, const int32_t *token_ids) {
    if (M < 1 || M > kMaxVerifyM) throw std::runtime_error("invalid verify stage width M");
    if (pos_ + M > cfg_.max_context) {
        throw std::runtime_error("verify stage exceeds max_context");
    }
    staged_m_ = M;
    staged_global_prec_ = active_global_prec();
    for (int m = 0; m < M; ++m) staged_tokens_[size_t(m)] = token_ids[m];
}

void Session::commit_stage(int n_accept, int32_t next_greedy_id) {
    if (n_accept < 0 || n_accept > staged_m_) {
        throw std::runtime_error("invalid commit_stage count");
    }
    if (n_accept > 0) {
        const int base_pos = pos_;
        ensure_global_capacity(base_pos + n_accept);
        constexpr size_t kKvRowElems = size_t(kNumKvHeads * kHeadDim);
        for (int m = 0; m < n_accept; ++m) {
            const int abs_pos = base_pos + m;
            for (int ci = 0; ci < kNumConvLayers; ++ci) {
                write_conv_committed(ci, abs_pos, conv_stage_[size_t(ci)].data() + size_t(m) * kHiddenSize);
            }
            const int pi = abs_pos / kKvPageSize;
            const int po = abs_pos % kKvPageSize;
            const size_t dst_base = size_t(po) * kKvRowElems;
            for (int fi = 0; fi < kNumFullAttnLayers; ++fi) {
                ensure_page_writable(fi, pi);
                GlobalKvPage &pg = *global_pages_[size_t(fi)][size_t(pi)];
                if (pg.prec != staged_global_prec_) {
                    throw std::runtime_error("staged global KV precision mismatch on commit");
                }
                if (pg.prec == PagePrec::FP32) {
                    std::memcpy(pg.k32.data() + dst_base, global_k_staged_f32_ptr(fi, m), kKvRowElems * sizeof(float));
                    std::memcpy(pg.v32.data() + dst_base, global_v_staged_f32_ptr(fi, m), kKvRowElems * sizeof(float));
                } else if (pg.prec == PagePrec::FP16) {
                    std::memcpy(pg.k16.data() + dst_base, global_k_staged_fp16_ptr(fi, m), kKvRowElems * sizeof(uint16_t));
                    std::memcpy(pg.v16.data() + dst_base, global_v_staged_fp16_ptr(fi, m), kKvRowElems * sizeof(uint16_t));
                } else {
                    std::memcpy(pg.k8.data() + dst_base, global_k_staged_q8_ptr(fi, m), kKvRowElems);
                    std::memcpy(pg.k8_s.data() + size_t(po) * 16, global_k_staged_q8_scale_ptr(fi, m), 16 * sizeof(float));
                    std::memcpy(pg.v8.data() + dst_base, global_v_staged_q8_ptr(fi, m), kKvRowElems);
                    std::memcpy(pg.v8_s.data() + size_t(po) * 16, global_v_staged_q8_scale_ptr(fi, m), 16 * sizeof(float));
                }
            }
            const int swa_slot = abs_pos % kSlidingWindow;
            const size_t swa_dst = size_t(swa_slot) * kKvRowElems;
            for (int si = 0; si < kNumSlidingAttnLayers; ++si) {
                if (swa_prec_ == PagePrec::FP32) {
                    std::memcpy(swa_k32_[size_t(si)].data() + swa_dst, swa_k_staged_f32_ptr(si, m), kKvRowElems * sizeof(float));
                    std::memcpy(swa_v32_[size_t(si)].data() + swa_dst, swa_v_staged_f32_ptr(si, m), kKvRowElems * sizeof(float));
                } else {
                    std::memcpy(swa_k16_[size_t(si)].data() + swa_dst, swa_k_staged_fp16_ptr(si, m), kKvRowElems * sizeof(uint16_t));
                    std::memcpy(swa_v16_[size_t(si)].data() + swa_dst, swa_v_staged_fp16_ptr(si, m), kKvRowElems * sizeof(uint16_t));
                }
            }
            commit_token_id(abs_pos, staged_tokens_[size_t(m)]);
        }
        maybe_promote_global_q8(pos_);
        if (next_greedy_id >= 0) {
            set_last_greedy_state(next_greedy_id);
        } else {
            clear_last_greedy_state();
        }
    } else if (next_greedy_id >= 0) {
        set_last_greedy_state(next_greedy_id);
    }
    staged_m_ = 0;
}

void Session::discard_stage() {
    staged_m_ = 0;
}

void Session::write_conv_committed(int ci, int abs_pos, const float *a2048) {
    const int slot = abs_pos % kConvHistoryLen;
    std::memcpy(conv_hist_[size_t(ci)].data() + size_t(slot) * kHiddenSize,
                a2048, size_t(kHiddenSize) * sizeof(float));
}

void Session::write_conv_staged(int ci, int m, const float *a2048) {
    std::memcpy(conv_stage_[size_t(ci)].data() + size_t(m) * kHiddenSize,
                a2048, size_t(kHiddenSize) * sizeof(float));
}

const float *Session::read_conv_hist(int ci, int abs_pos, bool allow_staged) const {
    if (abs_pos < 0) return nullptr;
    if (abs_pos < pos_) {
        const int slot = abs_pos % kConvHistoryLen;
        return conv_hist_[size_t(ci)].data() + size_t(slot) * kHiddenSize;
    }
    if (allow_staged && abs_pos < pos_ + staged_m_) {
        const int m = abs_pos - pos_;
        return conv_stage_[size_t(ci)].data() + size_t(m) * kHiddenSize;
    }
    return nullptr;
}

void Session::write_global_kv_committed(int fi, int abs_pos, const float *k512, const float *v512) {
    const int pi = abs_pos / kKvPageSize;
    const int off = abs_pos % kKvPageSize;
    ensure_page_writable(fi, pi);
    GlobalKvPage &pg = *global_pages_[size_t(fi)][size_t(pi)];
    const size_t base = size_t(off) * (kNumKvHeads * kHeadDim);
    if (pg.prec == PagePrec::FP32) {
        std::memcpy(pg.k32.data() + base, k512, (kNumKvHeads * kHeadDim) * sizeof(float));
        std::memcpy(pg.v32.data() + base, v512, (kNumKvHeads * kHeadDim) * sizeof(float));
    } else if (pg.prec == PagePrec::FP16) {
        for (int i = 0; i < kNumKvHeads * kHeadDim; ++i) {
            pg.k16[base + size_t(i)] = scalar::f32_to_fp16(k512[i]);
            pg.v16[base + size_t(i)] = scalar::f32_to_fp16(v512[i]);
        }
    } else {
        quantize_q8_kv_vec(k512, pg.k8.data() + base, pg.k8_s.data() + size_t(off) * 16);
        quantize_q8_kv_vec(v512, pg.v8.data() + base, pg.v8_s.data() + size_t(off) * 16);
    }
}

void Session::write_global_kv_staged(int fi, int m, const float *k512, const float *v512) {
    const size_t base = size_t(m) * (kNumKvHeads * kHeadDim);
    if (staged_global_prec_ == PagePrec::FP32) {
        std::memcpy(global_k_stage_f32_[size_t(fi)].data() + base, k512, (kNumKvHeads * kHeadDim) * sizeof(float));
        std::memcpy(global_v_stage_f32_[size_t(fi)].data() + base, v512, (kNumKvHeads * kHeadDim) * sizeof(float));
    } else if (staged_global_prec_ == PagePrec::FP16) {
        uint16_t *kd = global_k_stage_f16_[size_t(fi)].data() + base;
        uint16_t *vd = global_v_stage_f16_[size_t(fi)].data() + base;
        for (int i = 0; i < kNumKvHeads * kHeadDim; ++i) {
            kd[i] = scalar::f32_to_fp16(k512[i]);
            vd[i] = scalar::f32_to_fp16(v512[i]);
        }
    } else {
        quantize_q8_kv_vec(k512, global_k_stage_q8_[size_t(fi)].data() + base,
                           global_k_stage_q8_s_[size_t(fi)].data() + size_t(m) * 16);
        quantize_q8_kv_vec(v512, global_v_stage_q8_[size_t(fi)].data() + base,
                           global_v_stage_q8_s_[size_t(fi)].data() + size_t(m) * 16);
    }
}

const float *Session::read_global_k_f32(int fi, int abs_pos, float *tmp512, bool allow_staged) const {
    if (allow_staged && abs_pos >= pos_) {
        const int m = abs_pos - pos_;
        if (staged_global_prec_ == PagePrec::FP32) return global_k_staged_f32_ptr(fi, m);
        if (staged_global_prec_ == PagePrec::FP16) {
            const uint16_t *ks = global_k_staged_fp16_ptr(fi, m);
            for (int i = 0; i < kNumKvHeads * kHeadDim; ++i) tmp512[i] = scalar::fp16_to_f32(ks[i]);
            return tmp512;
        }
        dequantize_q8_kv_vec(global_k_staged_q8_ptr(fi, m), global_k_staged_q8_scale_ptr(fi, m), tmp512);
        return tmp512;
    }
    const int pi = abs_pos / kKvPageSize;
    const int off = abs_pos % kKvPageSize;
    const GlobalKvPage &pg = *global_pages_[size_t(fi)][size_t(pi)];
    const size_t base = size_t(off) * (kNumKvHeads * kHeadDim);
    if (pg.prec == PagePrec::FP32) return pg.k32.data() + base;
    if (pg.prec == PagePrec::FP16) {
        for (int i = 0; i < kNumKvHeads * kHeadDim; ++i) tmp512[i] = scalar::fp16_to_f32(pg.k16[base + size_t(i)]);
        return tmp512;
    }
    dequantize_q8_kv_vec(pg.k8.data() + base, pg.k8_s.data() + size_t(off) * 16, tmp512);
    return tmp512;
}

const float *Session::read_global_v_f32(int fi, int abs_pos, float *tmp512, bool allow_staged) const {
    if (allow_staged && abs_pos >= pos_) {
        const int m = abs_pos - pos_;
        if (staged_global_prec_ == PagePrec::FP32) return global_v_staged_f32_ptr(fi, m);
        if (staged_global_prec_ == PagePrec::FP16) {
            const uint16_t *vs = global_v_staged_fp16_ptr(fi, m);
            for (int i = 0; i < kNumKvHeads * kHeadDim; ++i) tmp512[i] = scalar::fp16_to_f32(vs[i]);
            return tmp512;
        }
        dequantize_q8_kv_vec(global_v_staged_q8_ptr(fi, m), global_v_staged_q8_scale_ptr(fi, m), tmp512);
        return tmp512;
    }
    const int pi = abs_pos / kKvPageSize;
    const int off = abs_pos % kKvPageSize;
    const GlobalKvPage &pg = *global_pages_[size_t(fi)][size_t(pi)];
    const size_t base = size_t(off) * (kNumKvHeads * kHeadDim);
    if (pg.prec == PagePrec::FP32) return pg.v32.data() + base;
    if (pg.prec == PagePrec::FP16) {
        for (int i = 0; i < kNumKvHeads * kHeadDim; ++i) tmp512[i] = scalar::fp16_to_f32(pg.v16[base + size_t(i)]);
        return tmp512;
    }
    dequantize_q8_kv_vec(pg.v8.data() + base, pg.v8_s.data() + size_t(off) * 16, tmp512);
    return tmp512;
}

void Session::write_swa_kv_committed(int si, int abs_pos, const float *k512, const float *v512) {
    const int slot = abs_pos % kSlidingWindow;
    const size_t base = size_t(slot) * (kNumKvHeads * kHeadDim);
    if (swa_prec_ == PagePrec::FP32) {
        std::memcpy(swa_k32_[size_t(si)].data() + base, k512, (kNumKvHeads * kHeadDim) * sizeof(float));
        std::memcpy(swa_v32_[size_t(si)].data() + base, v512, (kNumKvHeads * kHeadDim) * sizeof(float));
    } else {
        uint16_t *kd = swa_k16_[size_t(si)].data() + base;
        uint16_t *vd = swa_v16_[size_t(si)].data() + base;
        for (int i = 0; i < kNumKvHeads * kHeadDim; ++i) {
            kd[i] = scalar::f32_to_fp16(k512[i]);
            vd[i] = scalar::f32_to_fp16(v512[i]);
        }
    }
}

void Session::write_swa_kv_staged(int si, int m, const float *k512, const float *v512) {
    const size_t base = size_t(m) * (kNumKvHeads * kHeadDim);
    if (swa_prec_ == PagePrec::FP32) {
        std::memcpy(swa_k_stage_f32_[size_t(si)].data() + base, k512, (kNumKvHeads * kHeadDim) * sizeof(float));
        std::memcpy(swa_v_stage_f32_[size_t(si)].data() + base, v512, (kNumKvHeads * kHeadDim) * sizeof(float));
    } else {
        uint16_t *kd = swa_k_stage_f16_[size_t(si)].data() + base;
        uint16_t *vd = swa_v_stage_f16_[size_t(si)].data() + base;
        for (int i = 0; i < kNumKvHeads * kHeadDim; ++i) {
            kd[i] = scalar::f32_to_fp16(k512[i]);
            vd[i] = scalar::f32_to_fp16(v512[i]);
        }
    }
}

const float *Session::read_swa_k_f32(int si, int abs_pos, float *tmp512, bool allow_staged) const {
    if (allow_staged && abs_pos >= pos_) {
        const int m = abs_pos - pos_;
        if (swa_prec_ == PagePrec::FP32) return swa_k_staged_f32_ptr(si, m);
        const uint16_t *ks = swa_k_staged_fp16_ptr(si, m);
        for (int i = 0; i < kNumKvHeads * kHeadDim; ++i) tmp512[i] = scalar::fp16_to_f32(ks[i]);
        return tmp512;
    }
    const int slot = abs_pos % kSlidingWindow;
    const size_t base = size_t(slot) * (kNumKvHeads * kHeadDim);
    if (swa_prec_ == PagePrec::FP32) return swa_k32_[size_t(si)].data() + base;
    const uint16_t *ks = swa_k16_[size_t(si)].data() + base;
    for (int i = 0; i < kNumKvHeads * kHeadDim; ++i) tmp512[i] = scalar::fp16_to_f32(ks[i]);
    return tmp512;
}

const float *Session::read_swa_v_f32(int si, int abs_pos, float *tmp512, bool allow_staged) const {
    if (allow_staged && abs_pos >= pos_) {
        const int m = abs_pos - pos_;
        if (swa_prec_ == PagePrec::FP32) return swa_v_staged_f32_ptr(si, m);
        const uint16_t *vs = swa_v_staged_fp16_ptr(si, m);
        for (int i = 0; i < kNumKvHeads * kHeadDim; ++i) tmp512[i] = scalar::fp16_to_f32(vs[i]);
        return tmp512;
    }
    const int slot = abs_pos % kSlidingWindow;
    const size_t base = size_t(slot) * (kNumKvHeads * kHeadDim);
    if (swa_prec_ == PagePrec::FP32) return swa_v32_[size_t(si)].data() + base;
    const uint16_t *vs = swa_v16_[size_t(si)].data() + base;
    for (int i = 0; i < kNumKvHeads * kHeadDim; ++i) tmp512[i] = scalar::fp16_to_f32(vs[i]);
    return tmp512;
}

const uint16_t *Session::swa_k_fp16_ptr(int si, int abs_pos, int kvh) const {
    const int slot = abs_pos % kSlidingWindow;
    return swa_k16_[size_t(si)].data() + size_t(slot) * (kNumKvHeads * kHeadDim) + size_t(kvh) * kHeadDim;
}

const uint16_t *Session::swa_v_fp16_ptr(int si, int abs_pos, int kvh) const {
    const int slot = abs_pos % kSlidingWindow;
    return swa_v16_[size_t(si)].data() + size_t(slot) * (kNumKvHeads * kHeadDim) + size_t(kvh) * kHeadDim;
}

const float *Session::swa_k_fp32_ptr(int si, int abs_pos, int kvh) const {
    const int slot = abs_pos % kSlidingWindow;
    return swa_k32_[size_t(si)].data() + size_t(slot) * (kNumKvHeads * kHeadDim) + size_t(kvh) * kHeadDim;
}

const float *Session::swa_v_fp32_ptr(int si, int abs_pos, int kvh) const {
    const int slot = abs_pos % kSlidingWindow;
    return swa_v32_[size_t(si)].data() + size_t(slot) * (kNumKvHeads * kHeadDim) + size_t(kvh) * kHeadDim;
}

void Session::fill_rope_global(int abs_pos) const {
    const size_t slot = size_t(abs_pos) & 31u;
    if (rope_g_cache_pos_[slot] == abs_pos) return;
    rope_g_cache_pos_[slot] = abs_pos;
    for (int i = 0; i < 32; ++i) {
        double ang = double(abs_pos) * inv_freq_global_[size_t(i)];
        rope_g_cos_cache_[slot][size_t(i)] = float(std::cos(ang));
        rope_g_sin_cache_[slot][size_t(i)] = float(std::sin(ang));
    }
}

void Session::fill_rope_swa(int abs_pos) const {
    const size_t slot = size_t(abs_pos) & 31u;
    if (rope_s_cache_pos_[slot] == abs_pos) return;
    rope_s_cache_pos_[slot] = abs_pos;
    for (int i = 0; i < 64; ++i) {
        double ang = double(abs_pos) * inv_freq_swa_[size_t(i)];
        rope_s_cos_cache_[slot][size_t(i)] = float(std::cos(ang));
        rope_s_sin_cache_[slot][size_t(i)] = float(std::sin(ang));
    }
}

const float *Session::rope_global_cos(int abs_pos) const {
    if (abs_pos >= 0 && abs_pos < rope_table_len_) return rope_g_cos_.data() + size_t(abs_pos) * 32;
    fill_rope_global(abs_pos);
    return rope_g_cos_cache_[size_t(abs_pos) & 31u].data();
}

const float *Session::rope_global_sin(int abs_pos) const {
    if (abs_pos >= 0 && abs_pos < rope_table_len_) return rope_g_sin_.data() + size_t(abs_pos) * 32;
    fill_rope_global(abs_pos);
    return rope_g_sin_cache_[size_t(abs_pos) & 31u].data();
}

const float *Session::rope_swa_cos(int abs_pos) const {
    if (abs_pos >= 0 && abs_pos < rope_table_len_) return rope_s_cos_.data() + size_t(abs_pos) * 64;
    fill_rope_swa(abs_pos);
    return rope_s_cos_cache_[size_t(abs_pos) & 31u].data();
}

const float *Session::rope_swa_sin(int abs_pos) const {
    if (abs_pos >= 0 && abs_pos < rope_table_len_) return rope_s_sin_.data() + size_t(abs_pos) * 64;
    fill_rope_swa(abs_pos);
    return rope_s_sin_cache_[size_t(abs_pos) & 31u].data();
}

size_t Session::state_bytes() const {
    size_t total = 0;
    for (int ci = 0; ci < kNumConvLayers; ++ci) total += conv_hist_[size_t(ci)].size() * sizeof(float);
    for (int fi = 0; fi < kNumFullAttnLayers; ++fi) {
        for (const auto &pg : global_pages_[size_t(fi)]) total += pg->mem_bytes();
    }
    for (int si = 0; si < kNumSlidingAttnLayers; ++si) {
        total += (swa_k16_[size_t(si)].size() + swa_v16_[size_t(si)].size()) * 2 +
                 (swa_k32_[size_t(si)].size() + swa_v32_[size_t(si)].size()) * 4;
    }
    return total;
}

SessionSnapshot Session::snapshot() const {
    SessionSnapshot s;
    s.model_fingerprint = model_fingerprint_;
    s.template_hash = template_hash_;
    s.pos = pos_;
    s.tokens = tokens_;
    s.last_greedy_id = last_greedy_id_;
    s.has_last_state = has_last_state_;
    s.compute_backend_id = compute_backend_id_;
    s.compute_math_version = compute_math_version_;
    s.kv_precision = cfg_.kv_precision;
    s.kv_q8_threshold = cfg_.kv_q8_threshold;
    s.global_is_q8 = global_is_q8_;
    s.rng = rng_;
    s.conv_hist = conv_hist_;
    s.swa_prec = swa_prec_;
    s.swa_k16 = swa_k16_;
    s.swa_v16 = swa_v16_;
    s.swa_k32 = swa_k32_;
    s.swa_v32 = swa_v32_;
    s.global_pages = global_pages_;
    return s;
}

void Session::restore_snapshot(const SessionSnapshot &snap) {
    if (snap.model_fingerprint != model_fingerprint_ || snap.template_hash != template_hash_) {
        throw std::runtime_error("snapshot model fingerprint or template hash mismatch");
    }
    if (snap.pos < 0 || snap.pos > cfg_.max_context) {
        throw std::runtime_error("snapshot pos out of session max_context");
    }
    if (snap.swa_prec != swa_prec_ ||
        normalize_kv_policy(snap.kv_precision) != normalize_kv_policy(cfg_.kv_precision)) {
        throw std::runtime_error("snapshot KV precision policy mismatch");
    }
    if (cfg_.kv_precision == KvPrecision::Auto && snap.kv_q8_threshold != cfg_.kv_q8_threshold) {
        throw std::runtime_error("snapshot Auto KV Q8 threshold mismatch");
    }
    if (compute_backend_id_ != 0 && snap.compute_backend_id != 0 &&
        snap.compute_backend_id != compute_backend_id_) {
        throw std::runtime_error("snapshot compute backend mismatch");
    }
    if (snap.compute_math_version != compute_math_version_) {
        throw std::runtime_error("snapshot compute math version mismatch");
    }
    pos_ = snap.pos;
    staged_m_ = 0;
    tokens_ = snap.tokens;
    last_greedy_id_ = snap.last_greedy_id;
    has_last_state_ = snap.has_last_state;
    compute_backend_id_ = snap.compute_backend_id;
    compute_math_version_ = snap.compute_math_version;
    global_is_q8_ = snap.global_is_q8;
    rng_ = snap.rng;
    conv_hist_ = snap.conv_hist;
    swa_prec_ = snap.swa_prec;
    swa_k16_ = snap.swa_k16;
    swa_v16_ = snap.swa_v16;
    swa_k32_ = snap.swa_k32;
    swa_v32_ = snap.swa_v32;
    global_pages_ = snap.global_pages;
}

KvCacheSaveResult Session::save_cache(const ModelView &model,
                                      const std::string &path,
                                      int32_t override_last_greedy_id,
                                      bool include_last_state) const {
    KvCacheSaveResult res;
    res.mode = kv_mode_str();
    auto t0 = std::chrono::steady_clock::now();

    const int32_t save_gid = (override_last_greedy_id >= 0)
                                 ? override_last_greedy_id
                                 : (include_last_state && has_last_state_ ? last_greedy_id_ : -1);
    const uint32_t save_has = (save_gid >= 0 && include_last_state) ? 1u : 0u;
    const uint32_t n_pages = uint32_t((pos_ + kKvPageSize - 1) / kKvPageSize);

    // Serialize payload into a memory buffer first so we compute exact checksum and write atomically
    std::vector<uint8_t> payload;
    auto append = [&](const void *src, size_t n) {
        const uint8_t *p = static_cast<const uint8_t *>(src);
        payload.insert(payload.end(), p, p + n);
    };

    // 1) Token IDs
    if (pos_ > 0) append(tokens_.data(), size_t(pos_) * sizeof(int32_t));
    // 2) ShortConv history (13 x 6 x 2048 floats)
    for (int ci = 0; ci < kNumConvLayers; ++ci) {
        append(conv_hist_[size_t(ci)].data(), conv_hist_[size_t(ci)].size() * sizeof(float));
    }
    // 3) Sliding Window ring KV (5 x 256 x 512)
    for (int si = 0; si < kNumSlidingAttnLayers; ++si) {
        if (swa_prec_ == PagePrec::FP32) {
            append(swa_k32_[size_t(si)].data(), swa_k32_[size_t(si)].size() * sizeof(float));
            append(swa_v32_[size_t(si)].data(), swa_v32_[size_t(si)].size() * sizeof(float));
        } else {
            append(swa_k16_[size_t(si)].data(), swa_k16_[size_t(si)].size() * sizeof(uint16_t));
            append(swa_v16_[size_t(si)].data(), swa_v16_[size_t(si)].size() * sizeof(uint16_t));
        }
    }
    // 4) Global Attention KV pages (6 layers x n_pages)
    for (int fi = 0; fi < kNumFullAttnLayers; ++fi) {
        for (uint32_t pi = 0; pi < n_pages; ++pi) {
            const GlobalKvPage &pg = *global_pages_[size_t(fi)][size_t(pi)];
            const uint8_t pprec = uint8_t(pg.prec);
            const int valid = std::min(kKvPageSize, pos_ - int(pi) * kKvPageSize);
            append(&pprec, 1);
            const size_t elems = size_t(valid) * (kNumKvHeads * kHeadDim);
            if (pg.prec == PagePrec::FP32) {
                append(pg.k32.data(), elems * sizeof(float));
                append(pg.v32.data(), elems * sizeof(float));
            } else if (pg.prec == PagePrec::FP16) {
                append(pg.k16.data(), elems * sizeof(uint16_t));
                append(pg.v16.data(), elems * sizeof(uint16_t));
            } else {
                append(pg.k8.data(), elems);
                append(pg.k8_s.data(), size_t(valid) * 16 * sizeof(float));
                append(pg.v8.data(), elems);
                append(pg.v8_s.data(), size_t(valid) * 16 * sizeof(float));
            }
        }
    }

    CacheHeader hdr{};
    std::memcpy(hdr.magic, kCacheMagic, 8);
    hdr.format_version = kCacheFormatVersion;
    hdr.compute_backend_id = compute_backend_id_;
    hdr.compute_math_version = compute_math_version_;
    hdr.kv_precision = uint32_t(cfg_.kv_precision);
    hdr.kv_q8_threshold = cfg_.kv_q8_threshold;
    hdr.sliding_always_fp16 = cfg_.sliding_always_fp16 ? 1u : 0u;
    hdr.model_fingerprint = model.fingerprint();
    hdr.template_hash = model.meta().chat_template_hash;
    hdr.pos = pos_;
    hdr.last_greedy_id = save_gid;
    hdr.has_last_state = save_has;
    hdr.global_is_q8 = global_is_q8_ ? 1u : 0u;
    hdr.swa_prec = uint32_t(swa_prec_);
    hdr.num_global_pages = n_pages;
    hdr.payload_checksum = fnv1a_update(14695981039346656037ULL, payload.data(), payload.size());

    const std::string tmp_path = path + ".tmp";
    FILE *fp = std::fopen(tmp_path.c_str(), "wb");
    if (!fp) {
        res.error = "failed to open temp cache file for write";
        return res;
    }
    bool ok = (std::fwrite(&hdr, 1, sizeof(hdr), fp) == sizeof(hdr)) &&
              (payload.empty() || std::fwrite(payload.data(), 1, payload.size(), fp) == payload.size()) &&
              (std::fflush(fp) == 0);
    std::fclose(fp);
    if (!ok || std::rename(tmp_path.c_str(), path.c_str()) != 0) {
        std::remove(tmp_path.c_str());
        res.error = "failed to write/rename cache file";
        return res;
    }

    res.ok = true;
    res.saved_tokens = pos_;
    res.bytes_written = sizeof(hdr) + payload.size();
    res.save_ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count();
    return res;
}

KvCacheLoadResult Session::load_cache(const ModelView &model,
                                      const std::string &path,
                                      const std::vector<int32_t> *target_ids,
                                      bool allow_exact_last_state) {
    KvCacheLoadResult res;
    auto t0 = std::chrono::steady_clock::now();

    FILE *fp = std::fopen(path.c_str(), "rb");
    if (!fp) {
        res.reason = "cache file not found";
        return res;
    }
    std::fseek(fp, 0, SEEK_END);
    long fsz = std::ftell(fp);
    std::fseek(fp, 0, SEEK_SET);
    if (fsz < long(sizeof(CacheHeader))) {
        std::fclose(fp);
        res.reason = "truncated cache header";
        return res;
    }

    CacheHeader hdr{};
    if (std::fread(&hdr, 1, sizeof(hdr), fp) != sizeof(hdr)) {
        std::fclose(fp);
        res.reason = "failed to read cache header";
        return res;
    }
    if (std::memcmp(hdr.magic, kCacheMagic, 8) != 0 || hdr.format_version != kCacheFormatVersion) {
        std::fclose(fp);
        res.reason = "cache magic/version mismatch";
        return res;
    }
    if (hdr.model_fingerprint != model.fingerprint() ||
        hdr.template_hash != model.meta().chat_template_hash) {
        std::fclose(fp);
        res.reason = "model fingerprint or template hash mismatch";
        return res;
    }
    if (compute_backend_id_ != 0 && hdr.compute_backend_id != compute_backend_id_) {
        std::fclose(fp);
        res.reason = "compute backend mismatch";
        return res;
    }
    if (hdr.compute_math_version != compute_math_version_) {
        std::fclose(fp);
        res.reason = "compute math version mismatch";
        return res;
    }
    if (hdr.pos < 0 || hdr.pos > cfg_.max_context) {
        std::fclose(fp);
        res.reason = "cached pos out of session max_context";
        return res;
    }
    if (PagePrec(hdr.swa_prec) != swa_prec_) {
        std::fclose(fp);
        res.reason = "sliding window precision mismatch";
        return res;
    }
    if (normalize_kv_policy(KvPrecision(hdr.kv_precision)) != normalize_kv_policy(cfg_.kv_precision)) {
        std::fclose(fp);
        res.reason = "global KV precision policy mismatch";
        return res;
    }
    if (cfg_.kv_precision == KvPrecision::Auto) {
        if (hdr.kv_q8_threshold != cfg_.kv_q8_threshold) {
            std::fclose(fp);
            res.reason = "Auto KV Q8 threshold mismatch";
            return res;
        }
        const bool expected_q8 = (hdr.pos >= cfg_.kv_q8_threshold);
        if ((hdr.global_is_q8 != 0) != expected_q8) {
            std::fclose(fp);
            res.reason = "Auto KV promoted state inconsistent with pos/threshold";
            return res;
        }
    } else {
        const bool expected_q8 = (cfg_.kv_precision == KvPrecision::Q8_0 ||
                                  cfg_.kv_precision == KvPrecision::GlobalQ8SwaFP16);
        if ((hdr.global_is_q8 != 0) != expected_q8) {
            std::fclose(fp);
            res.reason = "global Q8 flag mismatch with session policy";
            return res;
        }
    }

    const size_t payload_sz = size_t(fsz) - sizeof(CacheHeader);
    std::vector<uint8_t> payload(payload_sz);
    if (payload_sz > 0 && std::fread(payload.data(), 1, payload_sz, fp) != payload_sz) {
        std::fclose(fp);
        res.reason = "truncated cache payload";
        return res;
    }
    std::fclose(fp);

    const uint64_t chk = fnv1a_update(14695981039346656037ULL, payload.data(), payload.size());
    if (chk != hdr.payload_checksum) {
        res.reason = "cache checksum mismatch";
        return res;
    }

    // Parse into temporary structures BEFORE mutating *this (atomic swap on success!)
    size_t off = 0;
    auto read_bytes = [&](void *dst, size_t n) -> bool {
        if (n > payload.size() - off) return false;
        if (n > 0) std::memcpy(dst, payload.data() + off, n);
        off += n;
        return true;
    };

    std::vector<int32_t> loaded_toks(size_t(hdr.pos));
    if (hdr.pos > 0 && !read_bytes(loaded_toks.data(), size_t(hdr.pos) * sizeof(int32_t))) {
        res.reason = "truncated token list";
        return res;
    }

    // Because LFM3 has bounded ShortConv & SlidingWindow state, we can ONLY reuse a cached state
    // if target_ids starts with the ENTIRE cached token sequence (no mid-sequence truncation without snapshot!).
    res.cached_tokens = hdr.pos;
    if (target_ids != nullptr) {
        if (int(target_ids->size()) < hdr.pos) {
            res.reason = "target prompt shorter than cached prefix";
            return res;
        }
        for (int i = 0; i < hdr.pos; ++i) {
            if ((*target_ids)[size_t(i)] != loaded_toks[size_t(i)]) {
                res.reason = "cached prefix token mismatch at pos " + std::to_string(i);
                return res;
            }
        }
    }

    std::array<std::vector<float>, kNumConvLayers> new_conv;
    for (int ci = 0; ci < kNumConvLayers; ++ci) {
        new_conv[size_t(ci)].resize(size_t(kConvHistoryLen) * kHiddenSize);
        if (!read_bytes(new_conv[size_t(ci)].data(), new_conv[size_t(ci)].size() * sizeof(float))) {
            res.reason = "truncated conv history";
            return res;
        }
    }

    const size_t swa_elems = size_t(kSlidingWindow) * kNumKvHeads * kHeadDim;
    std::array<std::vector<uint16_t>, kNumSlidingAttnLayers> new_swa_k16, new_swa_v16;
    std::array<std::vector<float>, kNumSlidingAttnLayers> new_swa_k32, new_swa_v32;
    for (int si = 0; si < kNumSlidingAttnLayers; ++si) {
        if (swa_prec_ == PagePrec::FP32) {
            new_swa_k32[size_t(si)].resize(swa_elems);
            new_swa_v32[size_t(si)].resize(swa_elems);
            if (!read_bytes(new_swa_k32[size_t(si)].data(), swa_elems * sizeof(float)) ||
                !read_bytes(new_swa_v32[size_t(si)].data(), swa_elems * sizeof(float))) {
                res.reason = "truncated swa fp32 kv";
                return res;
            }
        } else {
            new_swa_k16[size_t(si)].resize(swa_elems);
            new_swa_v16[size_t(si)].resize(swa_elems);
            if (!read_bytes(new_swa_k16[size_t(si)].data(), swa_elems * sizeof(uint16_t)) ||
                !read_bytes(new_swa_v16[size_t(si)].data(), swa_elems * sizeof(uint16_t))) {
                res.reason = "truncated swa fp16 kv";
                return res;
            }
        }
    }

    const uint32_t expected_pages = uint32_t((hdr.pos + kKvPageSize - 1) / kKvPageSize);
    if (hdr.num_global_pages != expected_pages) {
        res.reason = "page count mismatch";
        return res;
    }

    std::array<std::vector<std::shared_ptr<GlobalKvPage>>, kNumFullAttnLayers> new_global;
    for (int fi = 0; fi < kNumFullAttnLayers; ++fi) {
        new_global[size_t(fi)].reserve(expected_pages);
        for (uint32_t pi = 0; pi < expected_pages; ++pi) {
            uint8_t pprec_u8 = 0;
            if (!read_bytes(&pprec_u8, 1) || pprec_u8 > 2) {
                res.reason = "invalid global page precision";
                return res;
            }
            const PagePrec pprec = PagePrec(pprec_u8);
            const PagePrec expected_page_prec =
                (cfg_.kv_precision == KvPrecision::FP32)
                    ? PagePrec::FP32
                    : ((hdr.global_is_q8 != 0) ? PagePrec::Q8_0 : PagePrec::FP16);
            if (pprec != expected_page_prec) {
                res.reason = "global page precision inconsistent with header policy";
                return res;
            }
            const int valid = std::min(kKvPageSize, hdr.pos - int(pi) * kKvPageSize);
            const size_t elems = size_t(valid) * (kNumKvHeads * kHeadDim);
            auto pg = std::make_shared<GlobalKvPage>();
            pg->alloc(pprec);
            bool ok = false;
            if (pprec == PagePrec::FP32) {
                ok = read_bytes(pg->k32.data(), elems * sizeof(float)) &&
                     read_bytes(pg->v32.data(), elems * sizeof(float));
            } else if (pprec == PagePrec::FP16) {
                ok = read_bytes(pg->k16.data(), elems * sizeof(uint16_t)) &&
                     read_bytes(pg->v16.data(), elems * sizeof(uint16_t));
            } else {
                ok = read_bytes(pg->k8.data(), elems) &&
                     read_bytes(pg->k8_s.data(), size_t(valid) * 16 * sizeof(float)) &&
                     read_bytes(pg->v8.data(), elems) &&
                     read_bytes(pg->v8_s.data(), size_t(valid) * 16 * sizeof(float));
            }
            if (!ok) {
                res.reason = "truncated global kv page";
                return res;
            }
            new_global[size_t(fi)].push_back(std::move(pg));
        }
    }

    if (off != payload.size()) {
        res.reason = "trailing bytes in cache payload";
        return res;
    }

    // All validation passed -> atomically replace session state!
    pos_ = hdr.pos;
    staged_m_ = 0;
    tokens_ = std::move(loaded_toks);
    global_is_q8_ = (hdr.global_is_q8 != 0);
    conv_hist_ = std::move(new_conv);
    swa_k16_ = std::move(new_swa_k16);
    swa_v16_ = std::move(new_swa_v16);
    swa_k32_ = std::move(new_swa_k32);
    swa_v32_ = std::move(new_swa_v32);
    global_pages_ = std::move(new_global);

    const bool exact = (target_ids != nullptr && int(target_ids->size()) == hdr.pos);
    if (allow_exact_last_state && hdr.has_last_state && hdr.last_greedy_id >= 0) {
        set_last_greedy_state(hdr.last_greedy_id);
    } else {
        clear_last_greedy_state();
    }

    res.hit = true;
    res.exact_hit = exact && has_last_state_;
    res.restored_tokens = pos_;
    res.last_greedy_id = has_last_state_ ? last_greedy_id_ : -1;
    res.bytes_read = size_t(fsz);
    res.mode = kv_mode_str();
    res.load_ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count();
    return res;
}

// ============================================================================
// P5: Bounded-memory multi-boundary PrefixSnapshotCache (LRU eviction)
// ============================================================================
size_t PrefixSnapshotCache::measure_conv_swa_bytes(const SessionSnapshot &snap) {
    size_t total = sizeof(SessionSnapshot) + snap.tokens.size() * sizeof(int32_t);
    for (int ci = 0; ci < kNumConvLayers; ++ci) {
        total += snap.conv_hist[size_t(ci)].size() * sizeof(float);
    }
    for (int si = 0; si < kNumSlidingAttnLayers; ++si) {
        total += (snap.swa_k16[size_t(si)].size() + snap.swa_v16[size_t(si)].size()) * sizeof(uint16_t);
        total += (snap.swa_k32[size_t(si)].size() + snap.swa_v32[size_t(si)].size()) * sizeof(float);
    }
    return total;
}

void PrefixSnapshotCache::recompute_memory_locked() const {
    size_t cs_bytes = 0;
    size_t g_bytes = 0;
    std::unordered_set<const GlobalKvPage *> seen;
    for (const auto &e : entries_) {
        cs_bytes += e.conv_swa_bytes;
        for (int fi = 0; fi < kNumFullAttnLayers; ++fi) {
            for (const auto &pg : e.snap.global_pages[size_t(fi)]) {
                if (pg && seen.insert(pg.get()).second) {
                    g_bytes += pg->mem_bytes();
                }
            }
        }
    }
    stats_.entry_count = entries_.size();
    stats_.max_bytes = max_bytes_;
    stats_.conv_swa_bytes = cs_bytes;
    stats_.shared_global_bytes = g_bytes;
    stats_.unique_global_pages = seen.size();
    stats_.total_bytes = cs_bytes + g_bytes;
}

void PrefixSnapshotCache::set_max_bytes(size_t max_bytes) {
    max_bytes_ = max_bytes;
    if (max_bytes_ == 0) {
        clear();
        return;
    }
    evict_to_budget(size_t(-1));
}

void PrefixSnapshotCache::clear() {
    entries_.clear();
    recompute_memory_locked();
}

void PrefixSnapshotCache::evict_to_budget(size_t keep_idx) {
    auto t0 = std::chrono::steady_clock::now();
    bool evicted_any = false;
    recompute_memory_locked();
    while (stats_.total_bytes > max_bytes_ && !entries_.empty()) {
        size_t victim = size_t(-1);
        uint64_t best_seq = std::numeric_limits<uint64_t>::max();
        for (size_t i = 0; i < entries_.size(); ++i) {
            if (i == keep_idx || entries_[i].pinned) continue;
            if (entries_[i].last_used_seq < best_seq) {
                best_seq = entries_[i].last_used_seq;
                victim = i;
            }
        }
        if (victim == size_t(-1)) {
            for (size_t i = 0; i < entries_.size(); ++i) {
                if (i == keep_idx) continue;
                if (entries_[i].last_used_seq < best_seq) {
                    best_seq = entries_[i].last_used_seq;
                    victim = i;
                }
            }
        }
        if (victim == size_t(-1)) break;
        entries_.erase(entries_.begin() + ptrdiff_t(victim));
        if (keep_idx != size_t(-1) && victim < keep_idx) --keep_idx;
        stats_.evictions++;
        evicted_any = true;
        recompute_memory_locked();
    }
    if (evicted_any) {
        stats_.last_evict_ms =
            std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count();
    }
}

bool PrefixSnapshotCache::put(const Session &sess, const std::string &label, bool pin) {
    if (max_bytes_ == 0 || sess.pos() <= 0 || sess.staged_m() != 0) return false;
    auto t0 = std::chrono::steady_clock::now();

    SessionSnapshot snap = sess.snapshot();
    const size_t cs_bytes = measure_conv_swa_bytes(snap);

    size_t idx = size_t(-1);
    for (size_t i = 0; i < entries_.size(); ++i) {
        const auto &es = entries_[i].snap;
        if (es.pos == snap.pos &&
            es.model_fingerprint == snap.model_fingerprint &&
            es.template_hash == snap.template_hash &&
            normalize_kv_policy(es.kv_precision) == normalize_kv_policy(snap.kv_precision) &&
            es.kv_q8_threshold == snap.kv_q8_threshold &&
            es.compute_backend_id == snap.compute_backend_id &&
            es.compute_math_version == snap.compute_math_version &&
            es.tokens == snap.tokens) {
            idx = i;
            break;
        }
    }

    if (idx != size_t(-1)) {
        entries_[idx].snap = std::move(snap);
        entries_[idx].conv_swa_bytes = cs_bytes;
        if (!label.empty()) entries_[idx].label = label;
        entries_[idx].pinned = entries_[idx].pinned || pin;
        entries_[idx].last_used_seq = ++use_clock_;
    } else {
        Entry e;
        e.label = label;
        e.pinned = pin;
        e.last_used_seq = ++use_clock_;
        e.conv_swa_bytes = cs_bytes;
        e.snap = std::move(snap);
        entries_.push_back(std::move(e));
        idx = entries_.size() - 1;
    }

    evict_to_budget(idx);
    if (stats_.total_bytes > max_bytes_ && idx < entries_.size()) {
        entries_.erase(entries_.begin() + ptrdiff_t(idx));
        stats_.evictions++;
        recompute_memory_locked();
        stats_.last_put_ms =
            std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count();
        return false;
    }

    stats_.puts++;
    stats_.last_put_ms =
        std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count();
    return true;
}

PrefixRestoreResult PrefixSnapshotCache::restore_longest_prefix(Session &sess,
                                                                const std::vector<int32_t> &target_ids,
                                                                bool allow_exact_last_state) {
    PrefixRestoreResult res;
    auto t_lu0 = std::chrono::steady_clock::now();
    stats_.lookups++;

    if (entries_.empty() || target_ids.empty()) {
        res.lookup_ms =
            std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t_lu0).count();
        stats_.last_lookup_ms = res.lookup_ms;
        return res;
    }

    const uint64_t mf = sess.model_fingerprint();
    const uint64_t th = sess.template_hash();
    const uint32_t bid = sess.compute_backend_id();
    const uint32_t mver = sess.compute_math_version();
    const KvPrecision kvp = normalize_kv_policy(sess.kv_precision());
    const int kv_thr = sess.kv_q8_threshold();
    const PagePrec swa_p = sess.swa_prec();
    const int max_ctx = sess.max_context();
    const int target_len = int(target_ids.size());

    size_t best_idx = size_t(-1);
    int best_pos = -1;
    uint64_t best_seq = 0;
    bool saw_unusable_exact = false;

    for (size_t i = 0; i < entries_.size(); ++i) {
        const auto &s = entries_[i].snap;
        if (s.pos <= 0 || s.pos > target_len || s.pos > max_ctx) continue;
        if (s.model_fingerprint != mf || s.template_hash != th) continue;
        if (s.swa_prec != swa_p || normalize_kv_policy(s.kv_precision) != kvp) continue;
        if (sess.kv_precision() == KvPrecision::Auto && s.kv_q8_threshold != kv_thr) continue;
        if (bid != 0 && s.compute_backend_id != 0 && s.compute_backend_id != bid) continue;
        if (s.compute_math_version != mver) continue;
        if (int(s.tokens.size()) < s.pos) continue;

        bool match = true;
        for (int p = 0; p < s.pos; ++p) {
            if (s.tokens[size_t(p)] != target_ids[size_t(p)]) {
                match = false;
                break;
            }
        }
        if (!match) continue;

        const bool is_exact = (s.pos == target_len);
        const bool usable_exact = (is_exact && allow_exact_last_state && s.has_last_state && s.last_greedy_id >= 0);
        if (is_exact && !usable_exact) {
            saw_unusable_exact = true;
            continue;
        }

        if (s.pos > best_pos || (s.pos == best_pos && entries_[i].last_used_seq > best_seq)) {
            best_pos = s.pos;
            best_seq = entries_[i].last_used_seq;
            best_idx = i;
        }
    }

    res.lookup_ms =
        std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t_lu0).count();
    stats_.last_lookup_ms = res.lookup_ms;

    if (best_idx == size_t(-1)) {
        res.exact_hit = saw_unusable_exact;
        return res;
    }

    auto t_res0 = std::chrono::steady_clock::now();
    entries_[best_idx].last_used_seq = ++use_clock_;
    sess.restore_snapshot(entries_[best_idx].snap);
    res.restore_ms =
        std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t_res0).count();
    stats_.last_restore_ms = res.restore_ms;

    res.hit = true;
    res.restored_tokens = sess.pos();
    res.exact_hit = (res.restored_tokens == target_len);
    res.usable_exact_last_state =
        (res.exact_hit && allow_exact_last_state && sess.has_last_state() && sess.last_greedy_id() >= 0);
    res.last_greedy_id = res.usable_exact_last_state ? sess.last_greedy_id() : -1;
    res.label = entries_[best_idx].label;

    stats_.hits++;
    if (res.exact_hit) stats_.exact_hits++;
    return res;
}

PrefixCacheStats PrefixSnapshotCache::stats() const {
    recompute_memory_locked();
    return stats_;
}

}  // namespace lfm3
