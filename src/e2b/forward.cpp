#include "e2b/forward.hpp"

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
#include <numeric>
#include <stdexcept>

#include "kernels/scalar/dequant.hpp"

namespace e2b {

using Clock = std::chrono::steady_clock;

namespace {

inline double ms_since(Clock::time_point t0) {
    return std::chrono::duration<double, std::milli>(Clock::now() - t0).count();
}

inline void rms_norm_scalar(const float *x, const float *w, float *y, int n, float eps) {
    float ss = 0.0f;
    for (int i = 0; i < n; ++i) ss += x[i] * x[i];
    float inv = 1.0f / std::sqrt(ss / float(n) + eps);
    if (w) {
        for (int i = 0; i < n; ++i) y[i] = x[i] * inv * w[i];
    } else {
        for (int i = 0; i < n; ++i) y[i] = x[i] * inv;
    }
}

inline float gelu_tanh_scalar(float x) {
    constexpr float kSqrt2OverPi = 0.7978845608028654f;
    return 0.5f * x * (1.0f + std::tanh(kSqrt2OverPi * (x + 0.044715f * x * x * x)));
}

inline void apply_rope_scalar(float *vec, int head_dim, int rot_pairs,
                              const float *cos_t, const float *sin_t) {
    const int half = head_dim / 2;
    for (int j = 0; j < rot_pairs; ++j) {
        float x1 = vec[j];
        float x2 = vec[j + half];
        float c = cos_t[j];
        float s = sin_t[j];
        vec[j] = x1 * c - x2 * s;
        vec[j + half] = x2 * c + x1 * s;
    }
}

inline void attention_scalar(const Session &sess, int kv_source, bool is_global,
                             int head_dim, int abs_pos,
                             const float *q, float *attn_out, float *scores_buf) {
    const int start = is_global ? 0 : std::max(0, abs_pos - 511);
    const int len = abs_pos - start + 1;
    float tmp_k[512];
    float tmp_v[512];

    for (int h = 0; h < 8; ++h) {
        const float *qh = q + size_t(h) * size_t(head_dim);
        float max_s = -std::numeric_limits<float>::infinity();
        for (int i = 0; i < len; ++i) {
            const float *kp = sess.read_k_f32(kv_source, start + i, tmp_k);
            float dot = 0.0f;
            for (int d = 0; d < head_dim; ++d) dot += qh[d] * kp[d];
            scores_buf[i] = dot;
            if (dot > max_s) max_s = dot;
        }
        float sum_exp = 0.0f;
        for (int i = 0; i < len; ++i) {
            float e = std::exp(scores_buf[i] - max_s);
            scores_buf[i] = e;
            sum_exp += e;
        }
        const float inv_sum = 1.0f / sum_exp;
        float *oh = attn_out + size_t(h) * size_t(head_dim);
        std::memset(oh, 0, size_t(head_dim) * sizeof(float));
        for (int i = 0; i < len; ++i) {
            const float prob = scores_buf[i] * inv_sum;
            const float *vp = sess.read_v_f32(kv_source, start + i, tmp_v);
            for (int d = 0; d < head_dim; ++d) oh[d] += prob * vp[d];
        }
    }
}

static void advise_dontneed_range(const uint8_t *base, uint64_t file_size,
                                  uint64_t off, uint64_t len) {
    const size_t ps = size_t(sysconf(_SC_PAGESIZE));
    uint64_t a = ((off + ps - 1) / ps) * ps;
    uint64_t b = ((off + len) / ps) * ps;
    if (b > file_size) b = (file_size / ps) * ps;
    if (b > a) {
        madvise(const_cast<uint8_t *>(base + a), size_t(b - a), MADV_DONTNEED);
    }
}

}  // namespace

int LookupDraft::propose(const std::vector<int32_t> &history, int32_t last_tok,
                         int32_t out_draft[2]) const {
    const int eff_max = std::min(max_draft, 2);
    if (eff_max <= 0) return 0;
    const int n = int(history.size());
    if (n + 1 < min_ngram) return 0;

    // Virtual sequence is history[0..n-1] followed by last_tok at index n.
    auto at = [&](int idx) -> int32_t {
        return (idx == n) ? last_tok : history[size_t(idx)];
    };

    const int max_k = std::min(max_ngram, n);
    // Search longest suffix match first, preferring most recent occurrence.
    for (int ng = max_k; ng >= min_ngram; --ng) {
        // Match suffix at [n - ng + 1 .. n] against earlier [i - ng + 1 .. i] for i < n
        const int limit_lo = ng - 1;
        for (int i = n - 1; i >= limit_lo; --i) {
            bool match = true;
            for (int j = 0; j < ng; ++j) {
                if (at(i - j) != at(n - j)) {
                    match = false;
                    break;
                }
            }
            if (match && i + 1 <= n) {
                int count = std::min(eff_max, n - i);
                // Avoid proposing stop tokens
                int valid = 0;
                for (int d = 0; d < count; ++d) {
                    int32_t cand = at(i + 1 + d);
                    if (cand == 1 || cand == 106 || cand == 50) break;
                    out_draft[valid++] = cand;
                }
                if (valid > 0) return valid;
            }
        }
    }
    return 0;
}

void CheckpointDumper::save_f32(const std::string &name, const float *data, size_t n) const {
    if (!enabled) return;
    std::string path = dir + "/" + name + ".f32";
    std::ofstream out(path, std::ios::binary);
    if (!out) throw std::runtime_error("failed to write checkpoint: " + path);
    out.write(reinterpret_cast<const char *>(data), std::streamsize(n * sizeof(float)));
}

Engine::~Engine() {
    release_head_mmap();
    delete pool_;
    pool_ = nullptr;
}

void Engine::release_head_mmap() {
    if (head_mmap_fd_ >= 0) {
        if (head_q6_8_ptr_ && head_q6_8_ptr_ != MAP_FAILED) {
            munmap(const_cast<neon::PackedQ6_8 *>(head_q6_8_ptr_), head_mmap_bytes_);
        }
        ::close(head_mmap_fd_);
        head_mmap_fd_ = -1;
        head_mmap_bytes_ = 0;
    }
    head_q6_8_ptr_ = nullptr;
    head_q6_8_ram_.clear();

    if (q4_mmap_fd_ >= 0) {
        if (q4_arena_ptr_) {
            const uint8_t *base = reinterpret_cast<const uint8_t *>(q4_arena_ptr_) - 64;
            munmap(const_cast<uint8_t *>(base), q4_mmap_bytes_);
        }
        ::close(q4_mmap_fd_);
        q4_mmap_fd_ = -1;
        q4_mmap_bytes_ = 0;
    }
    q4_arena_ptr_ = nullptr;
    q4_arena_ram_.clear();
}

void Engine::init(const ModelView &model, const EngineOptions &opts) {
    release_head_mmap();
    model_ = &model;
    opts_ = opts;
    delete pool_;
    pool_ = new ThreadPool(opts.threads, opts.pin_threads);

    for (int m = 0; m < 3; ++m) {
        a8_h_[m].resize(1536 / 32);
        a8_attn_[m].resize(4096 / 32);
        a8_ffn_[m].resize(12288 / 32);
        a8_ple_[m].resize(256 / 32);
    }
    for (auto &pl : packed_q4_) pl = PackedLayerQ4{};

    auto t0 = Clock::now();
    prepare_packed_weights();
    init_pack_ms_ = ms_since(t0);

    assistant_.close();
    if (!opts.assistant_path.empty()) {
        assistant_.load(opts.assistant_path, opts.assistant_cache_path, *pool_);
    }
    vision_.close();
    if (!opts.mmproj_path.empty()) {
        vision_.init(opts.mmproj_path);
    }
}

uint64_t Engine::warm_weights() const {
    auto touch_range = [](const uint8_t *p, size_t bytes) -> uint64_t {
        if (!p || bytes == 0) return 0;
        madvise(const_cast<uint8_t *>(p), bytes, MADV_WILLNEED);
        uint64_t acc = 0;
        for (size_t off = 0; off < bytes; off += 4096) acc += p[off];
        return acc;
    };
    uint64_t acc = 0;
    if (q4_arena_ptr_) {
        size_t bytes = q4_mmap_fd_ >= 0 ? q4_mmap_bytes_
                                        : q4_arena_ram_.size() * sizeof(neon::PackedQ4Super8);
        const uint8_t *base = q4_mmap_fd_ >= 0
                                  ? reinterpret_cast<const uint8_t *>(q4_arena_ptr_) - 64
                                  : reinterpret_cast<const uint8_t *>(q4_arena_ptr_);
        acc += touch_range(base, bytes);
    } else if (model_) {
        acc += model_->warm_hot_weights();
    }
    if (head_q6_8_ptr_) {
        size_t bytes = head_mmap_fd_ >= 0 ? head_mmap_bytes_
                                          : head_q6_8_ram_.size() * sizeof(neon::PackedQ6_8);
        acc += touch_range(reinterpret_cast<const uint8_t *>(head_q6_8_ptr_), bytes);
    }
    // Always keep small F16 per_layer_model_proj (26 MiB) and norm tensors warm
    if (model_ && model_->per_layer_model_proj) {
        acc += touch_range(model_->per_layer_model_proj->data,
                           size_t(model_->per_layer_model_proj->payload_bytes));
    }
    if (assistant_.is_loaded()) {
        acc += assistant_.warm_weights();
    }
    return acc;
}

int Engine::draft_assistant(const Session &sess, int32_t last_tok, int hidden_slot,
                            int k, int32_t *out_draft, float min_gap,
                            const std::vector<int32_t> *history) const {
    if (!assistant_.is_loaded()) return 0;
    return assistant_.draft_tokens(*model_, sess, last_tok,
                                   sess.last_x_norm[size_t(hidden_slot)].data(),
                                   sess.pos(), std::min(k, 2), out_draft, *pool_,
                                   min_gap, history);
}

void Engine::prepare_packed_weights() {
    if (opts_.backend != Backend::NeonA8) return;

    // 1. Packed Q6<8> LM head (+96 MiB layout winner from UNO Q board probe)
    if (opts_.unpack_head_8bit) {
        const size_t expected_panels = (size_t(model_->token_embd->ne[1]) / 4) *
                                       (size_t(model_->token_embd->ne[0]) / 256);
        const size_t expected_bytes = expected_panels * sizeof(neon::PackedQ6_8);
        bool loaded_cache = false;

        if (!opts_.head_cache_path.empty()) {
            struct stat st{};
            if (stat(opts_.head_cache_path.c_str(), &st) == 0 &&
                size_t(st.st_size) == expected_bytes) {
                int fd = ::open(opts_.head_cache_path.c_str(), O_RDONLY);
                if (fd >= 0) {
                    void *p = mmap(nullptr, expected_bytes, PROT_READ, MAP_PRIVATE, fd, 0);
                    if (p != MAP_FAILED) {
                        head_mmap_fd_ = fd;
                        head_mmap_bytes_ = expected_bytes;
                        head_q6_8_ptr_ = static_cast<const neon::PackedQ6_8 *>(p);
                        madvise(p, expected_bytes, MADV_SEQUENTIAL);
                        loaded_cache = true;
                    } else {
                        ::close(fd);
                    }
                }
            }
        }
        if (!loaded_cache) {
            neon::pack_q6_8(*model_->token_embd, head_q6_8_ram_, *pool_);
            head_q6_8_ptr_ = head_q6_8_ram_.data();
            // Optionally write sidecar cache file for instant future startups
            if (!opts_.head_cache_path.empty()) {
                std::string tmp = opts_.head_cache_path + ".tmp";
                std::ofstream out(tmp, std::ios::binary);
                if (out) {
                    out.write(reinterpret_cast<const char *>(head_q6_8_ram_.data()),
                              std::streamsize(expected_bytes));
                    out.close();
                    if (out) ::rename(tmp.c_str(), opts_.head_cache_path.c_str());
                }
            }
            // Drop raw 315 MiB token_embd pages from page cache so we only pay +96 MiB net!
            advise_dontneed_range(model_->file_base(), model_->file_size(),
                                  model_->token_embd->file_offset,
                                  model_->token_embd->payload_bytes);
        }
    }

    // 2. Packed Q4Super8 (v3) 64B-aligned 4-row x 256-input super-panels for all 35 layers
    // File format v3: 64-byte header ("E2BQ4V03" + 56B pad) followed by PackedQ4Super8 panels:
    // - gate+up interleaved per 4-row group
    // - ffn_down K-tiled (kDownRowStrip=64, kDownKTile=1024) for A53 L1D locality
    if (opts_.pack_q4_panels) {
        constexpr char kQ4Magic[8] = {'E', '2', 'B', 'Q', '4', 'V', '0', '3'};
        constexpr size_t kHdrBytes = 64;
        auto panel_count = [](const TensorView *W) -> size_t {
            return W ? (size_t(W->ne[1]) / 4) * (size_t(W->ne[0]) / 256) : 0;
        };
        size_t total_panels = 0;
        for (int i = 0; i < 35; ++i) {
            const LayerWeights &L = model_->layers[size_t(i)];
            total_panels += panel_count(L.attn_q) + panel_count(L.attn_k) + panel_count(L.attn_v) +
                            panel_count(L.attn_output) + panel_count(L.ffn_gate) + panel_count(L.ffn_up) +
                            panel_count(L.ffn_down) + panel_count(L.inp_gate) + panel_count(L.proj);
        }
        const size_t data_bytes = total_panels * sizeof(neon::PackedQ4Super8);
        const size_t file_bytes = kHdrBytes + data_bytes;
        bool loaded_q4_cache = false;
        if (!opts_.q4_cache_path.empty()) {
            struct stat st{};
            if (stat(opts_.q4_cache_path.c_str(), &st) == 0 && size_t(st.st_size) == file_bytes) {
                int fd = ::open(opts_.q4_cache_path.c_str(), O_RDONLY);
                if (fd >= 0) {
                    void *p = mmap(nullptr, file_bytes, PROT_READ, MAP_PRIVATE, fd, 0);
                    if (p != MAP_FAILED) {
                        if (std::memcmp(p, kQ4Magic, 8) == 0) {
                            q4_mmap_fd_ = fd;
                            q4_mmap_bytes_ = file_bytes;
                            q4_arena_ptr_ = reinterpret_cast<const neon::PackedQ4Super8 *>(
                                static_cast<const uint8_t *>(p) + kHdrBytes);
                            madvise(p, file_bytes, MADV_SEQUENTIAL);
                            loaded_q4_cache = true;
                        } else {
                            munmap(p, file_bytes);
                            ::close(fd);
                        }
                    } else {
                        ::close(fd);
                    }
                }
            }
        }
        if (!loaded_q4_cache) {
            q4_arena_ram_.resize(total_panels);
            size_t cursor = 0;
            auto pack_into = [&](const TensorView *W) {
                if (!W) return;
                std::vector<neon::PackedQ4Super8> tmp;
                neon::pack_q4_super8(*W, tmp, *pool_);
                std::memcpy(q4_arena_ram_.data() + cursor, tmp.data(),
                            tmp.size() * sizeof(neon::PackedQ4Super8));
                cursor += tmp.size();
            };
            auto pack_gu_into = [&](const TensorView *Wg, const TensorView *Wu) {
                std::vector<neon::PackedQ4Super8> tmp;
                neon::pack_q4_super8_gate_up(*Wg, *Wu, tmp, *pool_);
                std::memcpy(q4_arena_ram_.data() + cursor, tmp.data(),
                            tmp.size() * sizeof(neon::PackedQ4Super8));
                cursor += tmp.size();
            };
            auto pack_down_into = [&](const TensorView *Wd) {
                std::vector<neon::PackedQ4Super8> tmp;
                neon::pack_q4_super8_down_ktiled(*Wd, tmp, *pool_);
                std::memcpy(q4_arena_ram_.data() + cursor, tmp.data(),
                            tmp.size() * sizeof(neon::PackedQ4Super8));
                cursor += tmp.size();
            };
            for (int i = 0; i < 35; ++i) {
                const LayerWeights &L = model_->layers[size_t(i)];
                pack_into(L.attn_q);
                pack_into(L.attn_k);
                pack_into(L.attn_v);
                pack_into(L.attn_output);
                pack_gu_into(L.ffn_gate, L.ffn_up);
                pack_down_into(L.ffn_down);
                pack_into(L.inp_gate);
                pack_into(L.proj);
            }
            q4_arena_ptr_ = q4_arena_ram_.data();
            if (!opts_.q4_cache_path.empty()) {
                std::string tmp = opts_.q4_cache_path + ".tmp";
                std::ofstream out(tmp, std::ios::binary);
                if (out) {
                    char hdr[kHdrBytes]{};
                    std::memcpy(hdr, kQ4Magic, 8);
                    out.write(hdr, kHdrBytes);
                    out.write(reinterpret_cast<const char *>(q4_arena_ram_.data()),
                              std::streamsize(data_bytes));
                    out.close();
                    if (out) ::rename(tmp.c_str(), opts_.q4_cache_path.c_str());
                }
            }
        }
        size_t cursor = 0;
        auto take = [&](size_t count) -> const neon::PackedQ4Super8 * {
            if (count == 0) return nullptr;
            const neon::PackedQ4Super8 *p = q4_arena_ptr_ + cursor;
            cursor += count;
            return p;
        };
        for (int i = 0; i < 35; ++i) {
            const LayerWeights &L = model_->layers[size_t(i)];
            PackedLayerQ4 &P = packed_q4_[size_t(i)];
            P.q = take(panel_count(L.attn_q));
            P.k = take(panel_count(L.attn_k));
            P.v = take(panel_count(L.attn_v));
            P.o = take(panel_count(L.attn_output));
            P.gate_up = take(panel_count(L.ffn_gate) + panel_count(L.ffn_up));
            P.down = take(panel_count(L.ffn_down));
            P.inp_gate = take(panel_count(L.inp_gate));
            P.proj = take(panel_count(L.proj));
        }
        uint64_t q4_start = model_->layers[0].attn_k->file_offset;
        advise_dontneed_range(model_->file_base(), model_->file_size(),
                              q4_start, model_->file_size() - q4_start);
    }
}

void Engine::matvec_q4_generic(const TensorView &W, const neon::PackedQ4Super8 *packed,
                               const float *x_f32, const neon::BlockA8 *x_a8, float *y) {
    if (opts_.backend == Backend::NeonA8) {
        if (packed) {
            neon::matvec_q4_super8_m1(packed, int(W.ne[1]), int(W.ne[0]), x_a8, y, *pool_);
        } else {
            neon::matvec_q4_0_a8_m1(W, x_a8, y, *pool_);
        }
    } else if (opts_.backend == Backend::NeonFP32) {
        neon::matvec_q4_0_f32_m1(W, x_f32, y, *pool_);
    } else {
        const int rows = int(W.ne[1]);
        const size_t k = size_t(W.ne[0]);
        const size_t rb = size_t(W.row_bytes);
        const uint8_t *base = W.data;
        pool_->parallel_for([&](int tid, int nt) {
            int r0 = rows * tid / nt;
            int r1 = rows * (tid + 1) / nt;
            for (int r = r0; r < r1; ++r) {
                y[r] = scalar::dot_q4_0_f32(base + size_t(r) * rb, x_f32, k);
            }
        });
    }
}

void Engine::matvec_q4_m2(const TensorView &W, const neon::PackedQ4Super8 *packed,
                          const neon::BlockA8 *x0, const neon::BlockA8 *x1, float *y0, float *y1) {
    if (packed) {
        neon::matvec_q4_super8_m2(packed, int(W.ne[1]), int(W.ne[0]), x0, x1, y0, y1, *pool_);
    } else {
        neon::matvec_q4_0_a8_m2(W, x0, x1, y0, y1, *pool_);
    }
}

void Engine::matvec_q4_m3(const TensorView &W, const neon::PackedQ4Super8 *packed,
                          const neon::BlockA8 *x0, const neon::BlockA8 *x1, const neon::BlockA8 *x2,
                          float *y0, float *y1, float *y2) {
    if (packed) {
        neon::matvec_q4_super8_m3(packed, int(W.ne[1]), int(W.ne[0]), x0, x1, x2, y0, y1, y2, *pool_);
    } else {
        neon::matvec_q4_0_a8_m3(W, x0, x1, x2, y0, y1, y2, *pool_);
    }
}

void Engine::matvec_f16_rows(const TensorView &W, int row_begin, int row_end,
                             const float *x, float *y) {
    if (opts_.backend != Backend::ScalarFP32) {
        neon::matvec_f16_rows(W, row_begin, row_end, x, y, *pool_);
        return;
    }
    const int n_rows = row_end - row_begin;
    const size_t k = size_t(W.ne[0]);
    const size_t rb = size_t(W.row_bytes);
    const uint8_t *base = W.data;
    pool_->parallel_for([&](int tid, int nt) {
        int r0 = row_begin + n_rows * tid / nt;
        int r1 = row_begin + n_rows * (tid + 1) / nt;
        for (int r = r0; r < r1; ++r) {
            y[r] = scalar::dot_f16_f32(base + size_t(r) * rb, x, k);
        }
    });
}

void Engine::compute_ple_range(int32_t token_id, int layer_begin, int layer_end,
                               float *x_out, float *ple_out, bool compute_x,
                               const float *embed_override) {
    constexpr float kSqrt1536 = 39.191835884530846f;
    constexpr float kInvSqrt1536 = 1.0f / kSqrt1536;
    constexpr float kInvSqrt2 = 0.7071067811865475f;
    const float eps = model_->meta().rms_norm_eps;
    const bool use_neon = (opts_.backend != Backend::ScalarFP32);

    if (compute_x) {
        if (embed_override) {
            std::memcpy(x_out, embed_override, 1536 * sizeof(float));
        } else {
            scalar::dequant_q6_k_row(model_->token_embd->row_ptr(size_t(token_id)), x_out, 1536);
            for (int i = 0; i < 1536; ++i) x_out[i] *= kSqrt1536;
        }
    }

    // For multimodal soft tokens, Gemma 4 uses pad_token_id (0) for the per-layer token-identity lookup
    // while still projecting the actual multimodal `x_out` embedding through `per_layer_model_proj`.
    const int32_t ple_id = embed_override ? model_->meta().pad_id : token_id;
    const uint8_t *ple_row = model_->per_layer_token_embd->row_ptr(size_t(ple_id));
    __builtin_prefetch(ple_row + size_t(layer_begin) * 210, 0, 0);

    const int row_begin = layer_begin * 256;
    const int row_end = layer_end * 256;
    matvec_f16_rows(*model_->per_layer_model_proj, row_begin, row_end, x_out, ple_out);

    const float *proj_norm_w = model_->per_layer_proj_norm->f32();
    float ple_tok_blk[256];
    for (int l = layer_begin; l < layer_end; ++l) {
        float *dst = ple_out + size_t(l) * 256;
        for (int j = 0; j < 256; ++j) dst[j] *= kInvSqrt1536;
        if (use_neon) neon::rms_norm_f32(dst, proj_norm_w, dst, 256, eps);
        else rms_norm_scalar(dst, proj_norm_w, dst, 256, eps);
        scalar::dequant_q6_k_block(ple_row + size_t(l) * 210, ple_tok_blk);
        for (int j = 0; j < 256; ++j) {
            dst[j] = (dst[j] + 16.0f * ple_tok_blk[j]) * kInvSqrt2;
        }
    }
}

void Engine::compute_ple_range_m2(int32_t tok0, int32_t tok1, int layer_begin, int layer_end,
                                  float *x0, float *x1, float *ple0, float *ple1,
                                  const float *emb0, const float *emb1) {
    constexpr float kSqrt1536 = 39.191835884530846f;
    constexpr float kInvSqrt1536 = 1.0f / kSqrt1536;
    constexpr float kInvSqrt2 = 0.7071067811865475f;
    const float eps = model_->meta().rms_norm_eps;

    if (emb0) {
        std::memcpy(x0, emb0, 1536 * sizeof(float));
    } else {
        scalar::dequant_q6_k_row(model_->token_embd->row_ptr(size_t(tok0)), x0, 1536);
        for (int i = 0; i < 1536; ++i) x0[i] *= kSqrt1536;
    }
    if (emb1) {
        std::memcpy(x1, emb1, 1536 * sizeof(float));
    } else {
        scalar::dequant_q6_k_row(model_->token_embd->row_ptr(size_t(tok1)), x1, 1536);
        for (int i = 0; i < 1536; ++i) x1[i] *= kSqrt1536;
    }

    const int32_t pid0 = emb0 ? model_->meta().pad_id : tok0;
    const int32_t pid1 = emb1 ? model_->meta().pad_id : tok1;
    const uint8_t *pr0 = model_->per_layer_token_embd->row_ptr(size_t(pid0));
    const uint8_t *pr1 = model_->per_layer_token_embd->row_ptr(size_t(pid1));
    __builtin_prefetch(pr0 + size_t(layer_begin) * 210, 0, 0);
    __builtin_prefetch(pr1 + size_t(layer_begin) * 210, 0, 0);

    neon::matvec_f16_rows_m2(*model_->per_layer_model_proj, layer_begin * 256, layer_end * 256,
                             x0, x1, ple0, ple1, *pool_);

    const float *proj_norm_w = model_->per_layer_proj_norm->f32();
    float blk0[256], blk1[256];
    for (int l = layer_begin; l < layer_end; ++l) {
        float *d0 = ple0 + size_t(l) * 256;
        float *d1 = ple1 + size_t(l) * 256;
        for (int j = 0; j < 256; ++j) { d0[j] *= kInvSqrt1536; d1[j] *= kInvSqrt1536; }
        neon::rms_norm_f32(d0, proj_norm_w, d0, 256, eps);
        neon::rms_norm_f32(d1, proj_norm_w, d1, 256, eps);
        scalar::dequant_q6_k_block(pr0 + size_t(l) * 210, blk0);
        scalar::dequant_q6_k_block(pr1 + size_t(l) * 210, blk1);
        for (int j = 0; j < 256; ++j) {
            d0[j] = (d0[j] + 16.0f * blk0[j]) * kInvSqrt2;
            d1[j] = (d1[j] + 16.0f * blk1[j]) * kInvSqrt2;
        }
    }
}

void Engine::compute_ple_range_m3(int32_t tok0, int32_t tok1, int32_t tok2,
                                  int layer_begin, int layer_end,
                                  float *x0, float *x1, float *x2,
                                  float *ple0, float *ple1, float *ple2) {
    constexpr float kSqrt1536 = 39.191835884530846f;
    constexpr float kInvSqrt1536 = 1.0f / kSqrt1536;
    constexpr float kInvSqrt2 = 0.7071067811865475f;
    const float eps = model_->meta().rms_norm_eps;

    scalar::dequant_q6_k_row(model_->token_embd->row_ptr(size_t(tok0)), x0, 1536);
    scalar::dequant_q6_k_row(model_->token_embd->row_ptr(size_t(tok1)), x1, 1536);
    scalar::dequant_q6_k_row(model_->token_embd->row_ptr(size_t(tok2)), x2, 1536);
    for (int i = 0; i < 1536; ++i) { x0[i] *= kSqrt1536; x1[i] *= kSqrt1536; x2[i] *= kSqrt1536; }

    const uint8_t *pr[3] = {
        model_->per_layer_token_embd->row_ptr(size_t(tok0)),
        model_->per_layer_token_embd->row_ptr(size_t(tok1)),
        model_->per_layer_token_embd->row_ptr(size_t(tok2)),
    };
    for (int m = 0; m < 3; ++m) __builtin_prefetch(pr[m] + size_t(layer_begin) * 210, 0, 0);

    neon::matvec_f16_rows_m3(*model_->per_layer_model_proj, layer_begin * 256, layer_end * 256,
                             x0, x1, x2, ple0, ple1, ple2, *pool_);

    const float *proj_norm_w = model_->per_layer_proj_norm->f32();
    float *ples[3] = {ple0, ple1, ple2};
    float blk[256];
    for (int l = layer_begin; l < layer_end; ++l) {
        for (int m = 0; m < 3; ++m) {
            float *dst = ples[m] + size_t(l) * 256;
            for (int j = 0; j < 256; ++j) dst[j] *= kInvSqrt1536;
            neon::rms_norm_f32(dst, proj_norm_w, dst, 256, eps);
            scalar::dequant_q6_k_block(pr[m] + size_t(l) * 210, blk);
            for (int j = 0; j < 256; ++j) {
                dst[j] = (dst[j] + 16.0f * blk[j]) * kInvSqrt2;
            }
        }
    }
}

void Engine::run_layer14_kv_only(Session &sess, int abs_pos, const float *x) {
    const LayerWeights &L = model_->layers[14];
    const PackedLayerQ4 &P = packed_q4_[14];
    const float eps = model_->meta().rms_norm_eps;
    const bool use_neon = (opts_.backend != Backend::ScalarFP32);

    if (use_neon) neon::rms_norm_f32(x, L.attn_norm->f32(), sess.h.data(), 1536, eps);
    else rms_norm_scalar(x, L.attn_norm->f32(), sess.h.data(), 1536, eps);

    if (opts_.backend == Backend::NeonA8) {
        neon::quantize_a8(sess.h.data(), a8_h_[0].data(), 1536);
    }
    matvec_q4_generic(*L.attn_k, P.k, sess.h.data(), a8_h_[0].data(), sess.k.data());
    matvec_q4_generic(*L.attn_v, P.v, sess.h.data(), a8_h_[0].data(), sess.v.data());

    if (use_neon) {
        neon::rms_norm_f32(sess.k.data(), L.attn_k_norm->f32(), sess.k.data(), 512, eps);
        neon::apply_rope_head(sess.k.data(), 512, 64, sess.rope_global_cos(abs_pos), sess.rope_global_sin(abs_pos));
        neon::rms_norm_f32(sess.v.data(), nullptr, sess.v.data(), 512, eps);
    } else {
        rms_norm_scalar(sess.k.data(), L.attn_k_norm->f32(), sess.k.data(), 512, eps);
        apply_rope_scalar(sess.k.data(), 512, 64, sess.rope_global_cos(abs_pos), sess.rope_global_sin(abs_pos));
        rms_norm_scalar(sess.v.data(), nullptr, sess.v.data(), 512, eps);
    }
    sess.write_kv(14, abs_pos, sess.k.data(), sess.v.data());
}

void Engine::run_layer14_kv_pair(Session &sess, int abs_pos0, const float *x0, const float *x1) {
    const LayerWeights &L = model_->layers[14];
    const PackedLayerQ4 &P = packed_q4_[14];
    const float eps = model_->meta().rms_norm_eps;
    float h0[1536], h1[1536], k0[512], k1[512], v0[512], v1[512];
    neon::rms_norm_f32(x0, L.attn_norm->f32(), h0, 1536, eps);
    neon::rms_norm_f32(x1, L.attn_norm->f32(), h1, 1536, eps);
    neon::quantize_a8(h0, a8_h_[0].data(), 1536);
    neon::quantize_a8(h1, a8_h_[1].data(), 1536);
    matvec_q4_m2(*L.attn_k, P.k, a8_h_[0].data(), a8_h_[1].data(), k0, k1);
    matvec_q4_m2(*L.attn_v, P.v, a8_h_[0].data(), a8_h_[1].data(), v0, v1);

    neon::rms_norm_f32(k0, L.attn_k_norm->f32(), k0, 512, eps);
    neon::apply_rope_head(k0, 512, 64, sess.rope_global_cos(abs_pos0), sess.rope_global_sin(abs_pos0));
    neon::rms_norm_f32(v0, nullptr, v0, 512, eps);
    sess.write_kv(14, abs_pos0, k0, v0);

    neon::rms_norm_f32(k1, L.attn_k_norm->f32(), k1, 512, eps);
    neon::apply_rope_head(k1, 512, 64, sess.rope_global_cos(abs_pos0 + 1), sess.rope_global_sin(abs_pos0 + 1));
    neon::rms_norm_f32(v1, nullptr, v1, 512, eps);
    sess.write_kv(14, abs_pos0 + 1, k1, v1);
}

void Engine::run_layer14_rest(Session &sess, int abs_pos, float *x, const float *ple_layer,
                              StepTiming *timing) {
    const LayerWeights &L = model_->layers[14];
    const PackedLayerQ4 &P = packed_q4_[14];
    const float eps = model_->meta().rms_norm_eps;
    const bool use_neon = (opts_.backend != Backend::ScalarFP32);

    auto t0 = Clock::now();
    if (use_neon) neon::rms_norm_f32(x, L.attn_norm->f32(), sess.h.data(), 1536, eps);
    else rms_norm_scalar(x, L.attn_norm->f32(), sess.h.data(), 1536, eps);

    if (opts_.backend == Backend::NeonA8) neon::quantize_a8(sess.h.data(), a8_h_[0].data(), 1536);
    matvec_q4_generic(*L.attn_q, P.q, sess.h.data(), a8_h_[0].data(), sess.q.data());

    const float *rc = sess.rope_global_cos(abs_pos);
    const float *rs = sess.rope_global_sin(abs_pos);
    for (int h = 0; h < 8; ++h) {
        float *qh = sess.q.data() + size_t(h) * 512;
        if (use_neon) {
            neon::rms_norm_f32(qh, L.attn_q_norm->f32(), qh, 512, eps);
            neon::apply_rope_head(qh, 512, 64, rc, rs);
        } else {
            rms_norm_scalar(qh, L.attn_q_norm->f32(), qh, 512, eps);
            apply_rope_scalar(qh, 512, 64, rc, rs);
        }
    }
    if (timing) timing->attn_proj_ms += ms_since(t0);

    t0 = Clock::now();
    if (use_neon) {
        neon::attention_single_pos(sess, 14, true, 512, abs_pos,
                                   sess.q.data(), sess.attn_out.data(), *pool_);
    } else {
        attention_scalar(sess, 14, true, 512, abs_pos,
                         sess.q.data(), sess.attn_out.data(), sess.attn_scores.data());
    }
    if (timing) timing->attn_core_ms += ms_since(t0);

    t0 = Clock::now();
    if (opts_.backend == Backend::NeonA8) neon::quantize_a8(sess.attn_out.data(), a8_attn_[0].data(), 8 * 512);
    matvec_q4_generic(*L.attn_output, P.o, sess.attn_out.data(), a8_attn_[0].data(), sess.h.data());
    if (use_neon) {
        neon::rms_norm_f32(sess.h.data(), L.post_attention_norm->f32(), sess.h.data(), 1536, eps);
        neon::residual_add_f32(x, sess.h.data(), 1536);
    } else {
        rms_norm_scalar(sess.h.data(), L.post_attention_norm->f32(), sess.h.data(), 1536, eps);
        for (int i = 0; i < 1536; ++i) x[i] += sess.h[i];
    }
    if (timing) timing->attn_proj_ms += ms_since(t0);

    // FFN
    t0 = Clock::now();
    auto tf0 = t0;
    if (use_neon) neon::rms_norm_f32(x, L.ffn_norm->f32(), sess.h.data(), 1536, eps);
    else rms_norm_scalar(x, L.ffn_norm->f32(), sess.h.data(), 1536, eps);

    if (opts_.backend == Backend::NeonA8) {
        neon::quantize_a8(sess.h.data(), a8_h_[0].data(), 1536);
        if (timing) timing->ffn_other_ms += ms_since(tf0);
        auto tgu = Clock::now();
        if (P.gate_up) {
            neon::ffn_gate_up_gelu_super8_m1(P.gate_up, L.ffn_dim,
                                             a8_h_[0].data(), a8_ffn_[0].data(), *pool_);
        } else {
            neon::ffn_gate_up_gelu_a8_m1(*L.ffn_gate, *L.ffn_up,
                                         a8_h_[0].data(), a8_ffn_[0].data(), *pool_);
        }
        if (timing) {
            double dt = ms_since(tgu);
            if (L.index < 15) timing->ffn_gu_l0_14_ms += dt;
            else timing->ffn_gu_l15_34_ms += dt;
        }
        auto tdn = Clock::now();
        if (P.down) {
            neon::ffn_down_ktiled_super8_m1(P.down, int(L.ffn_down->ne[1]), int(L.ffn_down->ne[0]),
                                            a8_ffn_[0].data(), sess.ffn_out.data(), *pool_);
        } else {
            matvec_q4_generic(*L.ffn_down, nullptr, nullptr, a8_ffn_[0].data(), sess.ffn_out.data());
        }
        if (timing) {
            double dt = ms_since(tdn);
            if (L.index < 15) timing->ffn_down_l0_14_ms += dt;
            else timing->ffn_down_l15_34_ms += dt;
        }
        tf0 = Clock::now();
    } else {
        matvec_q4_generic(*L.ffn_gate, nullptr, sess.h.data(), nullptr, sess.ffn_gate.data());
        matvec_q4_generic(*L.ffn_up, nullptr, sess.h.data(), nullptr, sess.ffn_up.data());
        for (int i = 0; i < L.ffn_dim; ++i) {
            sess.ffn_gate[i] = gelu_tanh_scalar(sess.ffn_gate[i]) * sess.ffn_up[i];
        }
        matvec_q4_generic(*L.ffn_down, P.down, sess.ffn_gate.data(), nullptr, sess.ffn_out.data());
    }
    if (use_neon) {
        neon::rms_norm_f32(sess.ffn_out.data(), L.post_ffw_norm->f32(), sess.ffn_out.data(), 1536, eps);
        neon::residual_add_f32(x, sess.ffn_out.data(), 1536);
        if (timing && opts_.backend == Backend::NeonA8) timing->ffn_other_ms += ms_since(tf0);
    } else {
        rms_norm_scalar(sess.ffn_out.data(), L.post_ffw_norm->f32(), sess.ffn_out.data(), 1536, eps);
        for (int i = 0; i < 1536; ++i) x[i] += sess.ffn_out[i];
    }
    if (timing) timing->ffn_ms += ms_since(t0);

    // PLE injection
    t0 = Clock::now();
    if (opts_.backend == Backend::NeonA8) neon::quantize_a8(x, a8_h_[0].data(), 1536);
    matvec_q4_generic(*L.inp_gate, P.inp_gate, x, a8_h_[0].data(), sess.ple_gate.data());
    for (int i = 0; i < 256; ++i) {
        sess.ple_gate[i] = gelu_tanh_scalar(sess.ple_gate[i]) * ple_layer[i];
    }
    if (opts_.backend == Backend::NeonA8) neon::quantize_a8(sess.ple_gate.data(), a8_ple_[0].data(), 256);
    matvec_q4_generic(*L.proj, P.proj, sess.ple_gate.data(), a8_ple_[0].data(), sess.ple_proj.data());
    const float lscale = L.layer_output_scale->f32()[0];
    if (use_neon) {
        neon::rms_norm_f32(sess.ple_proj.data(), L.post_norm->f32(), sess.ple_proj.data(), 1536, eps);
        neon::residual_add_scale_f32(x, sess.ple_proj.data(), lscale, 1536);
    } else {
        rms_norm_scalar(sess.ple_proj.data(), L.post_norm->f32(), sess.ple_proj.data(), 1536, eps);
        for (int i = 0; i < 1536; ++i) x[i] = (x[i] + sess.ple_proj[i]) * lscale;
    }
    if (timing) timing->ple_inject_ms += ms_since(t0);
}

void Engine::run_layer_single(Session &sess, int layer_idx, int abs_pos,
                              float *x, const float *ple_layer,
                              StepTiming *timing, const CheckpointDumper *dumper,
                              int dump_seq_idx, int dump_seq_len) {
    const LayerWeights &L = model_->layers[size_t(layer_idx)];
    const PackedLayerQ4 &P = packed_q4_[size_t(layer_idx)];
    const float eps = model_->meta().rms_norm_eps;
    const int D = L.head_dim;
    const int rot_pairs = L.is_global ? 64 : 128;
    const float *rc = L.is_global ? sess.rope_global_cos(abs_pos) : sess.rope_local_cos(abs_pos);
    const float *rs = L.is_global ? sess.rope_global_sin(abs_pos) : sess.rope_local_sin(abs_pos);
    const bool use_neon = (opts_.backend != Backend::ScalarFP32);

    auto t0 = Clock::now();
    if (use_neon) neon::rms_norm_f32(x, L.attn_norm->f32(), sess.h.data(), 1536, eps);
    else rms_norm_scalar(x, L.attn_norm->f32(), sess.h.data(), 1536, eps);

    if (opts_.backend == Backend::NeonA8) neon::quantize_a8(sess.h.data(), a8_h_[0].data(), 1536);
    matvec_q4_generic(*L.attn_q, P.q, sess.h.data(), a8_h_[0].data(), sess.q.data());
    for (int h = 0; h < 8; ++h) {
        float *qh = sess.q.data() + size_t(h) * size_t(D);
        if (use_neon) {
            neon::rms_norm_f32(qh, L.attn_q_norm->f32(), qh, D, eps);
            neon::apply_rope_head(qh, D, rot_pairs, rc, rs);
        } else {
            rms_norm_scalar(qh, L.attn_q_norm->f32(), qh, D, eps);
            apply_rope_scalar(qh, D, rot_pairs, rc, rs);
        }
    }
    if (L.has_kv) {
        matvec_q4_generic(*L.attn_k, P.k, sess.h.data(), a8_h_[0].data(), sess.k.data());
        matvec_q4_generic(*L.attn_v, P.v, sess.h.data(), a8_h_[0].data(), sess.v.data());
        if (use_neon) {
            neon::rms_norm_f32(sess.k.data(), L.attn_k_norm->f32(), sess.k.data(), D, eps);
            neon::apply_rope_head(sess.k.data(), D, rot_pairs, rc, rs);
            neon::rms_norm_f32(sess.v.data(), nullptr, sess.v.data(), D, eps);
        } else {
            rms_norm_scalar(sess.k.data(), L.attn_k_norm->f32(), sess.k.data(), D, eps);
            apply_rope_scalar(sess.k.data(), D, rot_pairs, rc, rs);
            rms_norm_scalar(sess.v.data(), nullptr, sess.v.data(), D, eps);
        }
        sess.write_kv(layer_idx, abs_pos, sess.k.data(), sess.v.data());
    }
    if (dumper && dumper->enabled && dump_seq_idx == dump_seq_len - 1 &&
        (layer_idx == 0 || layer_idx == 4 || layer_idx == 13 || layer_idx == 14)) {
        dumper->save_f32("layer_" + std::to_string(layer_idx) + "_q_last", sess.q.data(), size_t(8 * D));
        dumper->save_f32("layer_" + std::to_string(layer_idx) + "_k_last", sess.k.data(), size_t(D));
        dumper->save_f32("layer_" + std::to_string(layer_idx) + "_v_last", sess.v.data(), size_t(D));
    }
    if (timing) timing->attn_proj_ms += ms_since(t0);

    t0 = Clock::now();
    if (use_neon) {
        neon::attention_single_pos(sess, L.kv_source, L.is_global, D, abs_pos,
                                   sess.q.data(), sess.attn_out.data(), *pool_);
    } else {
        attention_scalar(sess, L.kv_source, L.is_global, D, abs_pos,
                         sess.q.data(), sess.attn_out.data(), sess.attn_scores.data());
    }
    if (timing) timing->attn_core_ms += ms_since(t0);

    t0 = Clock::now();
    if (opts_.backend == Backend::NeonA8) neon::quantize_a8(sess.attn_out.data(), a8_attn_[0].data(), size_t(8 * D));
    matvec_q4_generic(*L.attn_output, P.o, sess.attn_out.data(), a8_attn_[0].data(), sess.h.data());
    if (use_neon) {
        neon::rms_norm_f32(sess.h.data(), L.post_attention_norm->f32(), sess.h.data(), 1536, eps);
        neon::residual_add_f32(x, sess.h.data(), 1536);
    } else {
        rms_norm_scalar(sess.h.data(), L.post_attention_norm->f32(), sess.h.data(), 1536, eps);
        for (int i = 0; i < 1536; ++i) x[i] += sess.h[i];
    }
    if (timing) timing->attn_proj_ms += ms_since(t0);

    // FFN
    t0 = Clock::now();
    auto tf0 = t0;
    if (use_neon) neon::rms_norm_f32(x, L.ffn_norm->f32(), sess.h.data(), 1536, eps);
    else rms_norm_scalar(x, L.ffn_norm->f32(), sess.h.data(), 1536, eps);

    if (opts_.backend == Backend::NeonA8) {
        neon::quantize_a8(sess.h.data(), a8_h_[0].data(), 1536);
        if (timing) timing->ffn_other_ms += ms_since(tf0);
        auto tgu = Clock::now();
        if (P.gate_up) {
            neon::ffn_gate_up_gelu_super8_m1(P.gate_up, L.ffn_dim,
                                             a8_h_[0].data(), a8_ffn_[0].data(), *pool_);
        } else {
            neon::ffn_gate_up_gelu_a8_m1(*L.ffn_gate, *L.ffn_up,
                                         a8_h_[0].data(), a8_ffn_[0].data(), *pool_);
        }
        if (timing) {
            double dt = ms_since(tgu);
            if (L.index < 15) timing->ffn_gu_l0_14_ms += dt;
            else timing->ffn_gu_l15_34_ms += dt;
        }
        auto tdn = Clock::now();
        if (P.down) {
            neon::ffn_down_ktiled_super8_m1(P.down, int(L.ffn_down->ne[1]), int(L.ffn_down->ne[0]),
                                            a8_ffn_[0].data(), sess.ffn_out.data(), *pool_);
        } else {
            matvec_q4_generic(*L.ffn_down, nullptr, nullptr, a8_ffn_[0].data(), sess.ffn_out.data());
        }
        if (timing) {
            double dt = ms_since(tdn);
            if (L.index < 15) timing->ffn_down_l0_14_ms += dt;
            else timing->ffn_down_l15_34_ms += dt;
        }
        tf0 = Clock::now();
    } else {
        matvec_q4_generic(*L.ffn_gate, nullptr, sess.h.data(), nullptr, sess.ffn_gate.data());
        matvec_q4_generic(*L.ffn_up, nullptr, sess.h.data(), nullptr, sess.ffn_up.data());
        for (int i = 0; i < L.ffn_dim; ++i) {
            sess.ffn_gate[i] = gelu_tanh_scalar(sess.ffn_gate[i]) * sess.ffn_up[i];
        }
        matvec_q4_generic(*L.ffn_down, P.down, sess.ffn_gate.data(), nullptr, sess.ffn_out.data());
    }
    if (use_neon) {
        neon::rms_norm_f32(sess.ffn_out.data(), L.post_ffw_norm->f32(), sess.ffn_out.data(), 1536, eps);
        neon::residual_add_f32(x, sess.ffn_out.data(), 1536);
        if (timing && opts_.backend == Backend::NeonA8) timing->ffn_other_ms += ms_since(tf0);
    } else {
        rms_norm_scalar(sess.ffn_out.data(), L.post_ffw_norm->f32(), sess.ffn_out.data(), 1536, eps);
        for (int i = 0; i < 1536; ++i) x[i] += sess.ffn_out[i];
    }
    if (timing) timing->ffn_ms += ms_since(t0);

    // PLE injection
    t0 = Clock::now();
    if (opts_.backend == Backend::NeonA8) neon::quantize_a8(x, a8_h_[0].data(), 1536);
    matvec_q4_generic(*L.inp_gate, P.inp_gate, x, a8_h_[0].data(), sess.ple_gate.data());
    for (int i = 0; i < 256; ++i) {
        sess.ple_gate[i] = gelu_tanh_scalar(sess.ple_gate[i]) * ple_layer[i];
    }
    if (opts_.backend == Backend::NeonA8) neon::quantize_a8(sess.ple_gate.data(), a8_ple_[0].data(), 256);
    matvec_q4_generic(*L.proj, P.proj, sess.ple_gate.data(), a8_ple_[0].data(), sess.ple_proj.data());
    const float lscale = L.layer_output_scale->f32()[0];
    if (use_neon) {
        neon::rms_norm_f32(sess.ple_proj.data(), L.post_norm->f32(), sess.ple_proj.data(), 1536, eps);
        neon::residual_add_scale_f32(x, sess.ple_proj.data(), lscale, 1536);
    } else {
        rms_norm_scalar(sess.ple_proj.data(), L.post_norm->f32(), sess.ple_proj.data(), 1536, eps);
        for (int i = 0; i < 1536; ++i) x[i] = (x[i] + sess.ple_proj[i]) * lscale;
    }
    if (timing) timing->ple_inject_ms += ms_since(t0);

    if (dumper && dumper->enabled && dump_seq_idx == dump_seq_len - 1 &&
        (layer_idx == 0 || layer_idx == 4 || layer_idx == 13 || layer_idx == 14 ||
         layer_idx == 15 || layer_idx == 34)) {
        dumper->save_f32("layer_" + std::to_string(layer_idx) + "_out_last", x, 1536);
    }
}

void Engine::run_layer_pair(Session &sess, int layer_idx, int abs_pos0,
                            float *x0, float *x1,
                            const float *ple0, const float *ple1,
                            StepTiming *timing) {
    const LayerWeights &L = model_->layers[size_t(layer_idx)];
    const PackedLayerQ4 &P = packed_q4_[size_t(layer_idx)];
    const float eps = model_->meta().rms_norm_eps;
    const int D = L.head_dim;
    const int rot_pairs = L.is_global ? 64 : 128;

    float h0[1536], h1[1536];
    float q0[8 * 512], q1[8 * 512];
    float ao0[8 * 512], ao1[8 * 512];

    auto t0 = Clock::now();
    neon::rms_norm_f32(x0, L.attn_norm->f32(), h0, 1536, eps);
    neon::rms_norm_f32(x1, L.attn_norm->f32(), h1, 1536, eps);
    neon::quantize_a8(h0, a8_h_[0].data(), 1536);
    neon::quantize_a8(h1, a8_h_[1].data(), 1536);

    matvec_q4_m2(*L.attn_q, P.q, a8_h_[0].data(), a8_h_[1].data(), q0, q1);
    const float *rc0 = L.is_global ? sess.rope_global_cos(abs_pos0) : sess.rope_local_cos(abs_pos0);
    const float *rs0 = L.is_global ? sess.rope_global_sin(abs_pos0) : sess.rope_local_sin(abs_pos0);
    const float *rc1 = L.is_global ? sess.rope_global_cos(abs_pos0 + 1) : sess.rope_local_cos(abs_pos0 + 1);
    const float *rs1 = L.is_global ? sess.rope_global_sin(abs_pos0 + 1) : sess.rope_local_sin(abs_pos0 + 1);
    for (int h = 0; h < 8; ++h) {
        float *p0 = q0 + size_t(h) * size_t(D);
        float *p1 = q1 + size_t(h) * size_t(D);
        neon::rms_norm_f32(p0, L.attn_q_norm->f32(), p0, D, eps);
        neon::apply_rope_head(p0, D, rot_pairs, rc0, rs0);
        neon::rms_norm_f32(p1, L.attn_q_norm->f32(), p1, D, eps);
        neon::apply_rope_head(p1, D, rot_pairs, rc1, rs1);
    }
    if (L.has_kv) {
        float k0[512], k1[512], v0[512], v1[512];
        matvec_q4_m2(*L.attn_k, P.k, a8_h_[0].data(), a8_h_[1].data(), k0, k1);
        matvec_q4_m2(*L.attn_v, P.v, a8_h_[0].data(), a8_h_[1].data(), v0, v1);
        neon::rms_norm_f32(k0, L.attn_k_norm->f32(), k0, D, eps);
        neon::apply_rope_head(k0, D, rot_pairs, rc0, rs0);
        neon::rms_norm_f32(v0, nullptr, v0, D, eps);
        sess.write_kv(layer_idx, abs_pos0, k0, v0);

        neon::rms_norm_f32(k1, L.attn_k_norm->f32(), k1, D, eps);
        neon::apply_rope_head(k1, D, rot_pairs, rc1, rs1);
        neon::rms_norm_f32(v1, nullptr, v1, D, eps);
        sess.write_kv(layer_idx, abs_pos0 + 1, k1, v1);
    }
    if (timing) timing->attn_proj_ms += ms_since(t0);

    t0 = Clock::now();
    neon::attention_pair_pos(sess, L.kv_source, L.is_global, D, abs_pos0, q0, q1, ao0, ao1, *pool_);
    if (timing) timing->attn_core_ms += ms_since(t0);

    t0 = Clock::now();
    neon::quantize_a8(ao0, a8_attn_[0].data(), size_t(8 * D));
    neon::quantize_a8(ao1, a8_attn_[1].data(), size_t(8 * D));
    matvec_q4_m2(*L.attn_output, P.o, a8_attn_[0].data(), a8_attn_[1].data(), h0, h1);
    neon::rms_norm_f32(h0, L.post_attention_norm->f32(), h0, 1536, eps);
    neon::rms_norm_f32(h1, L.post_attention_norm->f32(), h1, 1536, eps);
    neon::residual_add_f32(x0, h0, 1536);
    neon::residual_add_f32(x1, h1, 1536);
    if (timing) timing->attn_proj_ms += ms_since(t0);

    // FFN (fused gate+up+gelu+a8 for M=2 -> down for M=2)
    t0 = Clock::now();
    auto tf0 = t0;
    neon::rms_norm_f32(x0, L.ffn_norm->f32(), h0, 1536, eps);
    neon::rms_norm_f32(x1, L.ffn_norm->f32(), h1, 1536, eps);
    neon::quantize_a8(h0, a8_h_[0].data(), 1536);
    neon::quantize_a8(h1, a8_h_[1].data(), 1536);
    if (timing) timing->ffn_other_ms += ms_since(tf0);
    auto tgu = Clock::now();
    if (P.gate_up) {
        neon::ffn_gate_up_gelu_super8_m2(P.gate_up, L.ffn_dim,
                                         a8_h_[0].data(), a8_h_[1].data(),
                                         a8_ffn_[0].data(), a8_ffn_[1].data(), *pool_);
    } else {
        neon::ffn_gate_up_gelu_a8_m2(*L.ffn_gate, *L.ffn_up,
                                     a8_h_[0].data(), a8_h_[1].data(),
                                     a8_ffn_[0].data(), a8_ffn_[1].data(), *pool_);
    }
    if (timing) {
        double dt = ms_since(tgu);
        if (layer_idx < 15) timing->ffn_gu_l0_14_ms += dt;
        else timing->ffn_gu_l15_34_ms += dt;
    }
    auto tdn = Clock::now();
    if (P.down) {
        neon::ffn_down_ktiled_super8_m2(P.down, int(L.ffn_down->ne[1]), int(L.ffn_down->ne[0]),
                                        a8_ffn_[0].data(), a8_ffn_[1].data(), h0, h1, *pool_);
    } else {
        matvec_q4_m2(*L.ffn_down, nullptr, a8_ffn_[0].data(), a8_ffn_[1].data(), h0, h1);
    }
    if (timing) {
        double dt = ms_since(tdn);
        if (layer_idx < 15) timing->ffn_down_l0_14_ms += dt;
        else timing->ffn_down_l15_34_ms += dt;
    }
    tf0 = Clock::now();
    neon::rms_norm_f32(h0, L.post_ffw_norm->f32(), h0, 1536, eps);
    neon::rms_norm_f32(h1, L.post_ffw_norm->f32(), h1, 1536, eps);
    neon::residual_add_f32(x0, h0, 1536);
    neon::residual_add_f32(x1, h1, 1536);
    if (timing) {
        timing->ffn_other_ms += ms_since(tf0);
        timing->ffn_ms += ms_since(t0);
    }

    // PLE injection
    t0 = Clock::now();
    neon::quantize_a8(x0, a8_h_[0].data(), 1536);
    neon::quantize_a8(x1, a8_h_[1].data(), 1536);
    float pg0[256], pg1[256];
    matvec_q4_m2(*L.inp_gate, P.inp_gate, a8_h_[0].data(), a8_h_[1].data(), pg0, pg1);
    for (int i = 0; i < 256; ++i) {
        pg0[i] = gelu_tanh_scalar(pg0[i]) * ple0[i];
        pg1[i] = gelu_tanh_scalar(pg1[i]) * ple1[i];
    }
    neon::quantize_a8(pg0, a8_ple_[0].data(), 256);
    neon::quantize_a8(pg1, a8_ple_[1].data(), 256);
    matvec_q4_m2(*L.proj, P.proj, a8_ple_[0].data(), a8_ple_[1].data(), h0, h1);
    const float lscale = L.layer_output_scale->f32()[0];
    neon::rms_norm_f32(h0, L.post_norm->f32(), h0, 1536, eps);
    neon::rms_norm_f32(h1, L.post_norm->f32(), h1, 1536, eps);
    neon::residual_add_scale_f32(x0, h0, lscale, 1536);
    neon::residual_add_scale_f32(x1, h1, lscale, 1536);
    if (timing) timing->ple_inject_ms += ms_since(t0);
}

void Engine::run_layer_triple(Session &sess, int layer_idx, int abs_pos0,
                              float *x0, float *x1, float *x2,
                              const float *ple0, const float *ple1, const float *ple2,
                              StepTiming *timing) {
    const LayerWeights &L = model_->layers[size_t(layer_idx)];
    const PackedLayerQ4 &P = packed_q4_[size_t(layer_idx)];
    const float eps = model_->meta().rms_norm_eps;
    const int D = L.head_dim;
    const int rot_pairs = L.is_global ? 64 : 128;

    float h[3][1536];
    float q[3][8 * 512];
    float ao[3][8 * 512];
    float *xs[3] = {x0, x1, x2};
    const float *ples[3] = {ple0, ple1, ple2};

    auto t0 = Clock::now();
    for (int m = 0; m < 3; ++m) {
        neon::rms_norm_f32(xs[m], L.attn_norm->f32(), h[m], 1536, eps);
        neon::quantize_a8(h[m], a8_h_[m].data(), 1536);
    }
    matvec_q4_m3(*L.attn_q, P.q, a8_h_[0].data(), a8_h_[1].data(), a8_h_[2].data(), q[0], q[1], q[2]);
    for (int m = 0; m < 3; ++m) {
        int ap = abs_pos0 + m;
        const float *rc = L.is_global ? sess.rope_global_cos(ap) : sess.rope_local_cos(ap);
        const float *rs = L.is_global ? sess.rope_global_sin(ap) : sess.rope_local_sin(ap);
        for (int hh = 0; hh < 8; ++hh) {
            float *qp = q[m] + size_t(hh) * size_t(D);
            neon::rms_norm_f32(qp, L.attn_q_norm->f32(), qp, D, eps);
            neon::apply_rope_head(qp, D, rot_pairs, rc, rs);
        }
    }
    if (L.has_kv) {
        float k[3][512], v[3][512];
        matvec_q4_m3(*L.attn_k, P.k, a8_h_[0].data(), a8_h_[1].data(), a8_h_[2].data(), k[0], k[1], k[2]);
        matvec_q4_m3(*L.attn_v, P.v, a8_h_[0].data(), a8_h_[1].data(), a8_h_[2].data(), v[0], v[1], v[2]);
        for (int m = 0; m < 3; ++m) {
            int ap = abs_pos0 + m;
            const float *rc = L.is_global ? sess.rope_global_cos(ap) : sess.rope_local_cos(ap);
            const float *rs = L.is_global ? sess.rope_global_sin(ap) : sess.rope_local_sin(ap);
            neon::rms_norm_f32(k[m], L.attn_k_norm->f32(), k[m], D, eps);
            neon::apply_rope_head(k[m], D, rot_pairs, rc, rs);
            neon::rms_norm_f32(v[m], nullptr, v[m], D, eps);
            sess.write_kv(layer_idx, ap, k[m], v[m]);
        }
    }
    if (timing) timing->attn_proj_ms += ms_since(t0);

    t0 = Clock::now();
    neon::attention_pair_pos(sess, L.kv_source, L.is_global, D, abs_pos0, q[0], q[1], ao[0], ao[1], *pool_);
    neon::attention_single_pos(sess, L.kv_source, L.is_global, D, abs_pos0 + 2, q[2], ao[2], *pool_);
    if (timing) timing->attn_core_ms += ms_since(t0);

    t0 = Clock::now();
    for (int m = 0; m < 3; ++m) neon::quantize_a8(ao[m], a8_attn_[m].data(), size_t(8 * D));
    matvec_q4_m3(*L.attn_output, P.o, a8_attn_[0].data(), a8_attn_[1].data(), a8_attn_[2].data(), h[0], h[1], h[2]);
    for (int m = 0; m < 3; ++m) {
        neon::rms_norm_f32(h[m], L.post_attention_norm->f32(), h[m], 1536, eps);
        neon::residual_add_f32(xs[m], h[m], 1536);
    }
    if (timing) timing->attn_proj_ms += ms_since(t0);

    t0 = Clock::now();
    auto tf0 = t0;
    for (int m = 0; m < 3; ++m) {
        neon::rms_norm_f32(xs[m], L.ffn_norm->f32(), h[m], 1536, eps);
        neon::quantize_a8(h[m], a8_h_[m].data(), 1536);
    }
    if (timing) timing->ffn_other_ms += ms_since(tf0);
    auto tgu = Clock::now();
    if (P.gate_up) {
        neon::ffn_gate_up_gelu_super8_m3(P.gate_up, L.ffn_dim,
                                         a8_h_[0].data(), a8_h_[1].data(), a8_h_[2].data(),
                                         a8_ffn_[0].data(), a8_ffn_[1].data(), a8_ffn_[2].data(), *pool_);
    } else {
        neon::ffn_gate_up_gelu_a8_m3(*L.ffn_gate, *L.ffn_up,
                                     a8_h_[0].data(), a8_h_[1].data(), a8_h_[2].data(),
                                     a8_ffn_[0].data(), a8_ffn_[1].data(), a8_ffn_[2].data(), *pool_);
    }
    if (timing) {
        double dt = ms_since(tgu);
        if (layer_idx < 15) timing->ffn_gu_l0_14_ms += dt;
        else timing->ffn_gu_l15_34_ms += dt;
    }
    auto tdn = Clock::now();
    if (P.down) {
        neon::ffn_down_ktiled_super8_m3(P.down, int(L.ffn_down->ne[1]), int(L.ffn_down->ne[0]),
                                        a8_ffn_[0].data(), a8_ffn_[1].data(), a8_ffn_[2].data(),
                                        h[0], h[1], h[2], *pool_);
    } else {
        matvec_q4_m3(*L.ffn_down, nullptr, a8_ffn_[0].data(), a8_ffn_[1].data(), a8_ffn_[2].data(),
                     h[0], h[1], h[2]);
    }
    if (timing) {
        double dt = ms_since(tdn);
        if (layer_idx < 15) timing->ffn_down_l0_14_ms += dt;
        else timing->ffn_down_l15_34_ms += dt;
    }
    tf0 = Clock::now();
    for (int m = 0; m < 3; ++m) {
        neon::rms_norm_f32(h[m], L.post_ffw_norm->f32(), h[m], 1536, eps);
        neon::residual_add_f32(xs[m], h[m], 1536);
    }
    if (timing) {
        timing->ffn_other_ms += ms_since(tf0);
        timing->ffn_ms += ms_since(t0);
    }

    t0 = Clock::now();
    for (int m = 0; m < 3; ++m) neon::quantize_a8(xs[m], a8_h_[m].data(), 1536);
    float pg[3][256];
    matvec_q4_m3(*L.inp_gate, P.inp_gate, a8_h_[0].data(), a8_h_[1].data(), a8_h_[2].data(), pg[0], pg[1], pg[2]);
    for (int m = 0; m < 3; ++m) {
        for (int i = 0; i < 256; ++i) pg[m][i] = gelu_tanh_scalar(pg[m][i]) * ples[m][i];
        neon::quantize_a8(pg[m], a8_ple_[m].data(), 256);
    }
    matvec_q4_m3(*L.proj, P.proj, a8_ple_[0].data(), a8_ple_[1].data(), a8_ple_[2].data(), h[0], h[1], h[2]);
    const float lscale = L.layer_output_scale->f32()[0];
    for (int m = 0; m < 3; ++m) {
        neon::rms_norm_f32(h[m], L.post_norm->f32(), h[m], 1536, eps);
        neon::residual_add_scale_f32(xs[m], h[m], lscale, 1536);
    }
    if (timing) timing->ple_inject_ms += ms_since(t0);
}

int32_t Engine::sample_from_topk(const std::vector<neon::TopCandidate> &top,
                                 const SamplingParams &samp, std::mt19937_64 &rng) {
    if (top.empty()) return 0;
    if (samp.greedy || samp.temperature <= 0.0f) return top[0].id;
    const float inv_t = 1.0f / samp.temperature;
    const float max_v = top[0].val;
    std::vector<float> probs(top.size());
    float sum = 0.0f;
    for (size_t i = 0; i < top.size(); ++i) {
        probs[i] = std::exp((top[i].val - max_v) * inv_t);
        sum += probs[i];
    }
    for (float &p : probs) p /= sum;
    size_t keep = probs.size();
    if (samp.top_p > 0.0f && samp.top_p < 1.0f) {
        float cum = 0.0f;
        for (size_t i = 0; i < probs.size(); ++i) {
            cum += probs[i];
            if (cum >= samp.top_p) {
                keep = i + 1;
                break;
            }
        }
    }
    float kept_sum = 0.0f;
    for (size_t i = 0; i < keep; ++i) kept_sum += probs[i];
    std::uniform_real_distribution<float> dist(0.0f, kept_sum);
    float r = dist(rng);
    float acc = 0.0f;
    for (size_t i = 0; i < keep; ++i) {
        acc += probs[i];
        if (r <= acc) return top[i].id;
    }
    return top[keep - 1].id;
}

int32_t Engine::run_lm_head(Session &sess, const float *x, const SamplingParams &samp,
                            StepTiming *timing, const CheckpointDumper *dumper) {
    auto t0 = Clock::now();
    const float eps = model_->meta().rms_norm_eps;
    const float softcap = model_->meta().final_logit_softcapping;  // 30.0f
    const bool use_neon = (opts_.backend != Backend::ScalarFP32);
    const bool need_full = opts_.keep_full_logits || (dumper && dumper->enabled);
    float *full_ptr = need_full ? sess.logits.data() : nullptr;

    if (use_neon) neon::rms_norm_f32(x, model_->output_norm->f32(), sess.h.data(), 1536, eps);
    else rms_norm_scalar(x, model_->output_norm->f32(), sess.h.data(), 1536, eps);
    std::memcpy(sess.last_x_norm[0].data(), sess.h.data(), 1536 * sizeof(float));

    if (dumper && dumper->enabled) dumper->save_f32("last_x_norm", sess.h.data(), 1536);

    const bool greedy = samp.greedy || samp.temperature <= 0.0f;
    const int vocab = int(model_->token_embd->ne[1]);
    std::vector<neon::TopCandidate> top;
    int32_t next_id = 0;

    if (opts_.backend == Backend::NeonA8) {
        neon::quantize_a8(sess.h.data(), a8_h_[0].data(), 1536);
        if (head_q6_8_ptr_) {
            next_id = neon::lm_head_q6_8_m1(head_q6_8_ptr_, vocab, a8_h_[0].data(),
                                            greedy, samp.top_k, softcap, &top, full_ptr, *pool_);
        } else {
            next_id = neon::lm_head_q6_k_direct_m1(*model_->token_embd, a8_h_[0].data(),
                                                   greedy, samp.top_k, softcap, &top, full_ptr, *pool_);
        }
        if (!greedy) next_id = sample_from_topk(top, samp, sess.rng());
    } else if (opts_.backend == Backend::NeonFP32) {
        next_id = neon::lm_head_q6_k_f32_m1(*model_->token_embd, sess.h.data(),
                                            greedy, samp.top_k, softcap, &top, full_ptr, *pool_);
        if (!greedy) next_id = sample_from_topk(top, samp, sess.rng());
    } else {
        const float inv_cap = 1.0f / softcap;
        const size_t rb = size_t(model_->token_embd->row_bytes);
        const uint8_t *base = model_->token_embd->data;
        const float *hx = sess.h.data();
        float *logits = sess.logits.data();
        pool_->parallel_for([&](int tid, int nt) {
            int r0 = vocab * tid / nt;
            int r1 = vocab * (tid + 1) / nt;
            for (int r = r0; r < r1; ++r) {
                float v = scalar::dot_q6_k_f32(base + size_t(r) * rb, hx, 1536);
                logits[r] = softcap * std::tanh(v * inv_cap);
            }
        });
        next_id = sample_from_logits(logits, size_t(vocab), samp, sess.rng());
    }

    if (dumper && dumper->enabled) dumper->save_f32("last_logits", sess.logits.data(), size_t(vocab));
    if (timing) timing->lm_head_ms += ms_since(t0);
    return next_id;
}

int32_t Engine::sample_from_logits(const float *logits, size_t vocab,
                                   const SamplingParams &samp, std::mt19937_64 &rng) {
    if (samp.greedy || samp.temperature <= 0.0f) {
        int32_t best_id = 0;
        float best_val = logits[0];
        for (size_t i = 1; i < vocab; ++i) {
            if (logits[i] > best_val) {
                best_val = logits[i];
                best_id = int32_t(i);
            }
        }
        return best_id;
    }
    const size_t k = std::min(vocab, size_t(samp.top_k > 0 ? samp.top_k : 64));
    std::vector<neon::TopCandidate> top;
    top.reserve(k + 1);
    for (size_t i = 0; i < vocab; ++i) {
        float v = logits[i];
        if (top.size() < k) {
            top.push_back({v, int32_t(i)});
            if (top.size() == k) {
                std::sort(top.begin(), top.end(), [](const auto &a, const auto &b) {
                    return a.val != b.val ? a.val > b.val : a.id < b.id;
                });
            }
        } else if (v > top.back().val) {
            top.back() = {v, int32_t(i)};
            size_t j = k - 1;
            while (j > 0 && (top[j].val > top[j - 1].val ||
                             (top[j].val == top[j - 1].val && top[j].id < top[j - 1].id))) {
                std::swap(top[j], top[j - 1]);
                --j;
            }
        }
    }
    std::sort(top.begin(), top.end(), [](const auto &a, const auto &b) {
        return a.val != b.val ? a.val > b.val : a.id < b.id;
    });
    return sample_from_topk(top, samp, rng);
}

int32_t Engine::prefill(Session &sess,
                        const std::vector<int32_t> &ids,
                        const SamplingParams &samp,
                        bool compute_logits,
                        StepTiming *timing,
                        const CheckpointDumper *dumper,
                        const MultimodalPrefill *mm) {
    if (ids.empty()) throw std::runtime_error("prefill called with empty token list");
    if (sess.pos() + int(ids.size()) > sess.max_context()) {
        throw std::runtime_error("context length exceeded in prefill");
    }
    sess.ensure_kv_capacity(sess.pos() + int(ids.size()), sess.pos());

    auto t_total = Clock::now();
    const int n = int(ids.size());
    const int start_pos = sess.pos();
    auto emb_at = [&](int idx) -> const float * {
        if (!mm || idx >= int(mm->token_embeds.size())) return nullptr;
        return mm->token_embeds[size_t(idx)];
    };
    for (int i = 0; i < n; ++i) {
        int32_t rec_id = (mm && i < int(mm->record_ids.size())) ? mm->record_ids[size_t(i)] : ids[size_t(i)];
        sess.record_token(start_pos + i, rec_id);
    }
    const bool prune = opts_.prune_prefill_l14 && !(dumper && dumper->enabled);

    if (!prune) {
        for (int idx = 0; idx < n; ++idx) {
            int abs_pos = start_pos + idx;
            auto t0 = Clock::now();
            compute_ple_range(ids[size_t(idx)], 0, 35, sess.x.data(), sess.ple.data(), true, emb_at(idx));
            if (timing) timing->ple_ms += ms_since(t0);
            if (dumper && dumper->enabled && idx == n - 1) {
                dumper->save_f32("x_init_last", sess.x.data(), 1536);
                dumper->save_f32("ple_last", sess.ple.data(), 35 * 256);
            }
            for (int l = 0; l < 35; ++l) {
                run_layer_single(sess, l, abs_pos, sess.x.data(), sess.ple.data() + size_t(l) * 256,
                                 timing, dumper, idx, n);
            }
            sess.set_pos(abs_pos + 1);
        }
    } else {
        const int B_max = std::min(opts_.chunk_size, sess.max_chunk());
        std::vector<float> chunk_x(size_t(B_max) * 1536);
        std::vector<float> chunk_x0_last(1536);
        std::vector<float> chunk_ple(size_t(B_max) * 14 * 256);

        int offset = 0;
        while (offset < n) {
            const int B = std::min(B_max, n - offset);
            const bool is_final_chunk = (offset + B == n);

            auto t0 = Clock::now();
            int bp = 0;
            if (opts_.backend != Backend::ScalarFP32) {
                for (; bp + 2 <= B; bp += 2) {
                    compute_ple_range_m2(ids[size_t(offset + bp)], ids[size_t(offset + bp + 1)],
                                         0, 14,
                                         chunk_x.data() + size_t(bp) * 1536,
                                         chunk_x.data() + size_t(bp + 1) * 1536,
                                         chunk_ple.data() + size_t(bp) * 14 * 256,
                                         chunk_ple.data() + size_t(bp + 1) * 14 * 256,
                                         emb_at(offset + bp), emb_at(offset + bp + 1));
                }
            }
            for (; bp < B; ++bp) {
                compute_ple_range(ids[size_t(offset + bp)], 0, 14,
                                  chunk_x.data() + size_t(bp) * 1536,
                                  chunk_ple.data() + size_t(bp) * 14 * 256, true, emb_at(offset + bp));
            }
            if (is_final_chunk) {
                std::memcpy(chunk_x0_last.data(), chunk_x.data() + size_t(B - 1) * 1536, 1536 * sizeof(float));
            }
            if (timing) timing->ple_ms += ms_since(t0);

            // Layers 0..13 across chunk: use M=2 paired NEON kernel when NeonA8 is active!
            for (int l = 0; l < 14; ++l) {
                int b = 0;
                if (opts_.backend == Backend::NeonA8) {
                    for (; b + 2 <= B; b += 2) {
                        int abs_pos0 = start_pos + offset + b;
                        run_layer_pair(sess, l, abs_pos0,
                                       chunk_x.data() + size_t(b) * 1536,
                                       chunk_x.data() + size_t(b + 1) * 1536,
                                       chunk_ple.data() + (size_t(b) * 14 + size_t(l)) * 256,
                                       chunk_ple.data() + (size_t(b + 1) * 14 + size_t(l)) * 256,
                                       timing);
                    }
                }
                for (; b < B; ++b) {
                    int abs_pos = start_pos + offset + b;
                    run_layer_single(sess, l, abs_pos,
                                     chunk_x.data() + size_t(b) * 1536,
                                     chunk_ple.data() + (size_t(b) * 14 + size_t(l)) * 256,
                                     timing, nullptr, 0, 0);
                }
            }

            // Layer 14 K/V write for all B tokens
            auto t14 = Clock::now();
            int b = 0;
            if (opts_.backend == Backend::NeonA8) {
                for (; b + 2 <= B; b += 2) {
                    run_layer14_kv_pair(sess, start_pos + offset + b,
                                        chunk_x.data() + size_t(b) * 1536,
                                        chunk_x.data() + size_t(b + 1) * 1536);
                }
            }
            for (; b < B; ++b) {
                run_layer14_kv_only(sess, start_pos + offset + b, chunk_x.data() + size_t(b) * 1536);
            }
            if (timing) timing->attn_proj_ms += ms_since(t14);

            sess.set_pos(start_pos + offset + B);

            if (is_final_chunk && compute_logits) {
                const int last_abs = start_pos + n - 1;
                std::memcpy(sess.x.data(), chunk_x.data() + size_t(B - 1) * 1536, 1536 * sizeof(float));
                auto tple = Clock::now();
                compute_ple_range(ids[size_t(n - 1)], 14, 35, chunk_x0_last.data(), sess.ple.data(), false,
                                  emb_at(n - 1));
                if (timing) timing->ple_ms += ms_since(tple);

                run_layer14_rest(sess, last_abs, sess.x.data(), sess.ple.data() + 14 * 256, timing);
                for (int l = 15; l < 35; ++l) {
                    run_layer_single(sess, l, last_abs, sess.x.data(),
                                     sess.ple.data() + size_t(l) * 256, timing, nullptr, 0, 0);
                }
            }
            offset += B;
        }
    }

    int32_t next_id = -1;
    if (compute_logits) {
        next_id = run_lm_head(sess, sess.x.data(), samp, timing, dumper);
        if (samp.greedy) sess.set_last_greedy_state(next_id);
        else sess.clear_last_greedy_state();
    } else {
        sess.clear_last_greedy_state();
    }
    if (timing) timing->total_ms += ms_since(t_total);
    return next_id;
}

int32_t Engine::decode_step(Session &sess, int32_t token_id,
                            const SamplingParams &samp, StepTiming *timing) {
    if (sess.pos() >= sess.max_context()) {
        throw std::runtime_error("context length exceeded in decode_step");
    }
    sess.ensure_kv_capacity(sess.pos() + 1, sess.pos());
    auto t_total = Clock::now();
    const int abs_pos = sess.pos();
    sess.record_token(abs_pos, token_id);

    auto t0 = Clock::now();
    compute_ple_range(token_id, 0, 35, sess.x.data(), sess.ple.data(), true);
    if (timing) timing->ple_ms += ms_since(t0);

    for (int l = 0; l < 35; ++l) {
        run_layer_single(sess, l, abs_pos, sess.x.data(), sess.ple.data() + size_t(l) * 256,
                         timing, nullptr, 0, 0);
    }
    sess.set_pos(abs_pos + 1);
    int32_t next_id = run_lm_head(sess, sess.x.data(), samp, timing, nullptr);
    if (samp.greedy) sess.set_last_greedy_state(next_id);
    else sess.clear_last_greedy_state();
    if (timing) timing->total_ms += ms_since(t_total);
    return next_id;
}

void Engine::verify_step(Session &sess, const int32_t *tokens, int M,
                         const SamplingParams &samp, int32_t *next_out,
                         StepTiming *timing) {
    if (M < 1 || M > 3) throw std::runtime_error("verify_step supports M=1,2,3");
    if (sess.pos() + M > sess.max_context()) {
        throw std::runtime_error("context length exceeded in verify_step");
    }
    const bool straddles_kv_promote = sess.will_promote_for(sess.pos() + M);
    if (M == 1 || opts_.backend != Backend::NeonA8 || !head_q6_8_ptr_ || straddles_kv_promote) {
        std::array<std::array<float, 1536>, 3> saved_h{};
        int ran = 0;
        for (int m = 0; m < M; ++m) {
            next_out[m] = decode_step(sess, tokens[m], samp, timing);
            std::memcpy(saved_h[size_t(m)].data(), sess.last_x_norm[0].data(), 1536 * sizeof(float));
            ran = m + 1;
            // When straddling the auto FP16->Q8_0 promotion boundary, stop right after the first
            // greedy draft mismatch so a rejected draft token never prematurely promotes KV on rollback.
            if (straddles_kv_promote && samp.greedy && m + 1 < M && next_out[m] != tokens[m + 1]) {
                break;
            }
        }
        for (int m = 0; m < ran; ++m) {
            std::memcpy(sess.last_x_norm[size_t(m)].data(), saved_h[size_t(m)].data(), 1536 * sizeof(float));
        }
        return;
    }

    auto t_total = Clock::now();
    const int abs_pos0 = sess.pos();
    for (int m = 0; m < M; ++m) sess.record_token(abs_pos0 + m, tokens[m]);

    std::array<float, 1536> xs[3];
    std::vector<float> ples[3];
    auto t0 = Clock::now();
    for (int m = 0; m < M; ++m) ples[m].resize(35 * 256);
    if (M == 2) {
        compute_ple_range_m2(tokens[0], tokens[1], 0, 35,
                             xs[0].data(), xs[1].data(), ples[0].data(), ples[1].data());
    } else {
        compute_ple_range_m3(tokens[0], tokens[1], tokens[2], 0, 35,
                             xs[0].data(), xs[1].data(), xs[2].data(),
                             ples[0].data(), ples[1].data(), ples[2].data());
    }
    if (timing) timing->ple_ms += ms_since(t0);

    for (int l = 0; l < 35; ++l) {
        if (M == 2) {
            run_layer_pair(sess, l, abs_pos0, xs[0].data(), xs[1].data(),
                           ples[0].data() + size_t(l) * 256,
                           ples[1].data() + size_t(l) * 256, timing);
        } else {
            run_layer_triple(sess, l, abs_pos0, xs[0].data(), xs[1].data(), xs[2].data(),
                             ples[0].data() + size_t(l) * 256,
                             ples[1].data() + size_t(l) * 256,
                             ples[2].data() + size_t(l) * 256, timing);
        }
    }
    sess.set_pos(abs_pos0 + M);

    // Multi-position LM head
    auto t_lm = Clock::now();
    const float eps = model_->meta().rms_norm_eps;
    const float softcap = model_->meta().final_logit_softcapping;
    const bool greedy = samp.greedy || samp.temperature <= 0.0f;
    const int vocab = int(model_->token_embd->ne[1]);

    float hn[3][1536];
    for (int m = 0; m < M; ++m) {
        neon::rms_norm_f32(xs[m].data(), model_->output_norm->f32(), hn[m], 1536, eps);
        std::memcpy(sess.last_x_norm[size_t(m)].data(), hn[m], 1536 * sizeof(float));
        neon::quantize_a8(hn[m], a8_h_[m].data(), 1536);
    }

    std::vector<neon::TopCandidate> top[3];
    int32_t argmax[3]{};
    if (M == 2) {
        neon::lm_head_q6_8_m2(head_q6_8_ptr_, vocab, a8_h_[0].data(), a8_h_[1].data(),
                              greedy, samp.top_k, softcap, argmax, top, *pool_);
    } else {
        neon::lm_head_q6_8_m3(head_q6_8_ptr_, vocab, a8_h_[0].data(), a8_h_[1].data(), a8_h_[2].data(),
                              greedy, samp.top_k, softcap, argmax, top, *pool_);
    }
    for (int m = 0; m < M; ++m) {
        next_out[m] = greedy ? argmax[m] : sample_from_topk(top[m], samp, sess.rng());
    }
    if (timing) {
        timing->lm_head_ms += ms_since(t_lm);
        timing->total_ms += ms_since(t_total);
    }
}

}  // namespace e2b
