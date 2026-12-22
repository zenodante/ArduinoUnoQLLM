#include "minicpm5/forward.hpp"

#include <fcntl.h>
#include <sys/mman.h>
#include <sys/stat.h>
#include <unistd.h>

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstring>
#include <limits>
#include <numeric>
#include <stdexcept>

#if defined(__aarch64__)
#include <arm_neon.h>
#endif

#include "kernels/scalar/minicpm5_quant.hpp"

namespace minicpm5 {

namespace {

static constexpr int kHidden = 2048;
static constexpr int kFfn = 6144;
static constexpr int kNumQHeads = 16;
static constexpr int kNumKvHeads = 2;
static constexpr int kHeadDim = 128;
static constexpr int kNumLayers = 42;

static inline uint32_t backend_tag(Backend b) {
    switch (b) {
        case Backend::ScalarFP32: return 1;
        case Backend::NeonFP32: return 2;
        case Backend::NeonA8: return 3;
    }
    return 0;
}

static inline bool session_signature_compatible(const Session &sess, Backend b) {
    if (sess.compute_math_version() != kComputeMathVersion) return false;
    const uint32_t tag = backend_tag(b);
    return (sess.compute_backend_id() == 0 || sess.compute_backend_id() == tag);
}

static inline double now_ms() {
    using clk = std::chrono::steady_clock;
    return std::chrono::duration<double, std::milli>(clk::now().time_since_epoch()).count();
}

struct SidecarHeader {
    char magic[8];
    uint64_t model_fingerprint;
    uint64_t elem_size;
    uint64_t elem_count;
};

static bool write_all_fd(int fd, const void *buf, size_t n) {
    const uint8_t *p = reinterpret_cast<const uint8_t *>(buf);
    while (n > 0) {
        ssize_t w = ::write(fd, p, n);
        if (w <= 0) return false;
        p += size_t(w);
        n -= size_t(w);
    }
    return true;
}

template <typename T>
static bool try_mmap_sidecar(const std::string &path, const char magic[8],
                             uint64_t fingerprint, size_t expected_count,
                             int &out_fd, const T *&out_ptr, size_t &out_bytes) {
    int fd = ::open(path.c_str(), O_RDONLY);
    if (fd < 0) return false;
    struct stat st{};
    if (::fstat(fd, &st) != 0) {
        ::close(fd);
        return false;
    }
    const size_t need_bytes = sizeof(SidecarHeader) + expected_count * sizeof(T);
    if (size_t(st.st_size) != need_bytes) {
        ::close(fd);
        return false;
    }
    void *m = ::mmap(nullptr, need_bytes, PROT_READ, MAP_PRIVATE, fd, 0);
    if (m == MAP_FAILED) {
        ::close(fd);
        return false;
    }
    const auto *hdr = reinterpret_cast<const SidecarHeader *>(m);
    if (std::memcmp(hdr->magic, magic, 8) != 0 ||
        hdr->model_fingerprint != fingerprint ||
        hdr->elem_size != sizeof(T) ||
        hdr->elem_count != expected_count) {
        ::munmap(m, need_bytes);
        ::close(fd);
        return false;
    }
#if defined(MADV_SEQUENTIAL)
    ::madvise(m, need_bytes, MADV_SEQUENTIAL);
#endif
    out_fd = fd;
    out_ptr = reinterpret_cast<const T *>(reinterpret_cast<const uint8_t *>(m) + sizeof(SidecarHeader));
    out_bytes = need_bytes;
    return true;
}

template <typename T>
static bool save_sidecar_atomic(const std::string &path, const char magic[8],
                                uint64_t fingerprint, const T *data, size_t count) {
    const std::string tmp = path + ".tmp." + std::to_string(getpid());
    int fd = ::open(tmp.c_str(), O_CREAT | O_TRUNC | O_WRONLY, 0644);
    if (fd < 0) return false;
    SidecarHeader hdr{};
    std::memcpy(hdr.magic, magic, 8);
    hdr.model_fingerprint = fingerprint;
    hdr.elem_size = sizeof(T);
    hdr.elem_count = count;
    bool ok = write_all_fd(fd, &hdr, sizeof(hdr)) &&
              write_all_fd(fd, data, count * sizeof(T));
    if (ok) ok = (::fsync(fd) == 0);
    ::close(fd);
    if (!ok) {
        ::unlink(tmp.c_str());
        return false;
    }
    if (::rename(tmp.c_str(), path.c_str()) != 0) {
        ::unlink(tmp.c_str());
        return false;
    }
    return true;
}

static inline void vec_add(float *dst, const float *src, int n) {
    for (int i = 0; i < n; ++i) dst[i] += src[i];
}

static inline void silu_mul_scalar(const float *gate, const float *up, float *out, int n) {
    for (int i = 0; i < n; ++i) {
        float g = gate[i];
        float sig = 1.0f / (1.0f + std::exp(-g));
        out[i] = g * sig * up[i];
    }
}

}  // namespace

void CheckpointDumper::save_f32(const std::string &name, const float *data, size_t n) const {
    if (!enabled || dir.empty()) return;
    std::string path = dir + "/" + name + ".bin";
    FILE *f = std::fopen(path.c_str(), "wb");
    if (!f) throw std::runtime_error("Failed to open dump file: " + path);
    if (std::fwrite(data, sizeof(float), n, f) != n) {
        std::fclose(f);
        throw std::runtime_error("Failed to write dump file: " + path);
    }
    std::fclose(f);
}

int LookupDraft::propose(const std::vector<int32_t> &history, int32_t last_tok, int32_t out_draft[3]) const {
    if (max_draft <= 0 || history.size() < size_t(min_ngram)) return 0;
    const int cap = std::min(max_draft, 3);
    const int n = int(history.size());
    const int max_k = std::min(max_ngram, n);
    for (int k = max_k; k >= min_ngram; --k) {
        // Match suffix [history[n-k+1 .. n-1], last_tok] against earlier history positions
        for (int pos = n - k; pos >= 0; --pos) {
            bool match = true;
            for (int j = 0; j < k - 1; ++j) {
                if (history[size_t(pos + j)] != history[size_t(n - (k - 1) + j)]) {
                    match = false;
                    break;
                }
            }
            if (!match) continue;
            if (history[size_t(pos + k - 1)] != last_tok) continue;
            int cand_start = pos + k;
            int avail = std::min(cap, n - cand_start);
            if (avail > 0) {
                for (int d = 0; d < avail; ++d) out_draft[d] = history[size_t(cand_start + d)];
                return avail;
            }
        }
    }
    return 0;
}

Engine::~Engine() {
    release_mmaps();
    delete pool_;
    pool_ = nullptr;
}

void Engine::release_mmaps() {
    if (q4k_fd_ >= 0) {
        const uint8_t *base = reinterpret_cast<const uint8_t *>(q4k_ptr_) - sizeof(SidecarHeader);
        ::munmap(const_cast<uint8_t *>(base), q4k_mmap_bytes_);
        ::close(q4k_fd_);
        q4k_fd_ = -1;
        q4k_ptr_ = nullptr;
        q4k_mmap_bytes_ = 0;
    }
    if (q6k_fd_ >= 0) {
        const void *p = q6kc_ptr_ ? static_cast<const void *>(q6kc_ptr_) : static_cast<const void *>(q6k_ptr_);
        const uint8_t *base = reinterpret_cast<const uint8_t *>(p) - sizeof(SidecarHeader);
        ::munmap(const_cast<uint8_t *>(base), q6k_mmap_bytes_);
        ::close(q6k_fd_);
        q6k_fd_ = -1;
        q6k_ptr_ = nullptr;
        q6kc_ptr_ = nullptr;
        q6k_mmap_bytes_ = 0;
    }
    if (head_fd_ >= 0) {
        const void *p = headc_ptr_ ? static_cast<const void *>(headc_ptr_) : static_cast<const void *>(head_ptr_);
        const uint8_t *base = reinterpret_cast<const uint8_t *>(p) - sizeof(SidecarHeader);
        ::munmap(const_cast<uint8_t *>(base), head_mmap_bytes_);
        ::close(head_fd_);
        head_fd_ = -1;
        head_ptr_ = nullptr;
        headc_ptr_ = nullptr;
        head_mmap_bytes_ = 0;
    }
}

void Engine::advise_dontneed_tensor(const TensorView *t) const {
#if defined(MADV_DONTNEED)
    if (!t || !t->data || t->payload_bytes == 0) return;
    const uintptr_t ps = uintptr_t(getpagesize());
    uintptr_t start = (reinterpret_cast<uintptr_t>(t->data) + ps - 1) & ~(ps - 1);
    uintptr_t end = (reinterpret_cast<uintptr_t>(t->data) + t->payload_bytes) & ~(ps - 1);
    if (end > start) {
        ::madvise(reinterpret_cast<void *>(start), end - start, MADV_DONTNEED);
    }
#else
    (void)t;
#endif
}

void Engine::init(const ModelView &model, const EngineOptions &opts) {
    release_mmaps();
    delete pool_;
    pool_ = nullptr;

    model_ = &model;
    opts_ = opts;
    if (opts_.threads < 1) opts_.threads = 1;
    if (opts_.threads > 16) opts_.threads = 16;
    pool_ = new ThreadPool(opts_.threads, opts_.pin_threads);

    for (int m = 0; m < kMaxPrefillBatch; ++m) {
        a8_h_[m].resize(kHidden / 32);
        a8_attn_[m].resize(kHidden / 32);
        a8_ffn_[m].resize(kFfn / 32);
        a82_h_[m].resize(kHidden / 64);
        a82_attn_[m].resize(kHidden / 64);
        a82_ffn_[m].resize(kFfn / 64);
        bx_[m].resize(kHidden);
        bh_[m].resize(kHidden);
        bq_[m].resize(kHidden);
        bk_[m].resize(kNumKvHeads * kHeadDim);
        bv_[m].resize(kNumKvHeads * kHeadDim);
        battn_[m].resize(kHidden);
        bo_[m].resize(kHidden);
        bffn_[m].resize(kHidden);
    }

    init_pack_ms_ = 0.0;
    if (opts_.backend == Backend::NeonA8) {
        prepare_packed_weights();
    }
}

void Engine::prepare_packed_weights() {
    const double t0 = now_ms();
    const uint64_t fp = model_->fingerprint();

    auto panels_for = [](const TensorView *t) -> size_t {
        return size_t(t->ne[1] / 4) * size_t(t->ne[0] / 256);
    };

    // 1. Pack Q4_K weights (Q, K, Q4_K-V, O, interleaved Gate+Up, Q4_K-Down)
    if (opts_.pack_q4k_panels) {
        size_t total_q4 = 0;
        for (int l = 0; l < kNumLayers; ++l) {
            const auto &lw = model_->layers[size_t(l)];
            total_q4 += panels_for(lw.attn_q);
            total_q4 += panels_for(lw.attn_k);
            if (lw.attn_v->type == GgufType::Q4_K) total_q4 += panels_for(lw.attn_v);
            total_q4 += panels_for(lw.attn_output);
            total_q4 += panels_for(lw.ffn_gate) + panels_for(lw.ffn_up);
            if (lw.ffn_down->type == GgufType::Q4_K) total_q4 += panels_for(lw.ffn_down);
        }

        const bool mapped = !opts_.q4k_cache_path.empty() &&
                            try_mmap_sidecar(opts_.q4k_cache_path, "CPM5Q4K2", fp, total_q4,
                                             q4k_fd_, q4k_ptr_, q4k_mmap_bytes_);
        if (!mapped) {
            q4k_ram_.resize(total_q4);
            size_t off = 0;
            for (int l = 0; l < kNumLayers; ++l) {
                const auto &lw = model_->layers[size_t(l)];
                neon::pack_q4_k_4rows(*lw.attn_q, q4k_ram_.data() + off, *pool_);
                off += panels_for(lw.attn_q);
                neon::pack_q4_k_4rows(*lw.attn_k, q4k_ram_.data() + off, *pool_);
                off += panels_for(lw.attn_k);
                if (lw.attn_v->type == GgufType::Q4_K) {
                    neon::pack_q4_k_4rows(*lw.attn_v, q4k_ram_.data() + off, *pool_);
                    off += panels_for(lw.attn_v);
                }
                neon::pack_q4_k_4rows(*lw.attn_output, q4k_ram_.data() + off, *pool_);
                off += panels_for(lw.attn_output);
                neon::pack_q4_k_gate_up_interleaved(*lw.ffn_gate, *lw.ffn_up, q4k_ram_.data() + off, *pool_);
                off += panels_for(lw.ffn_gate) + panels_for(lw.ffn_up);
                if (lw.ffn_down->type == GgufType::Q4_K) {
                    neon::pack_q4_k_4rows(*lw.ffn_down, q4k_ram_.data() + off, *pool_);
                    off += panels_for(lw.ffn_down);
                }
            }
            if (!opts_.q4k_cache_path.empty() &&
                save_sidecar_atomic(opts_.q4k_cache_path, "CPM5Q4K2", fp, q4k_ram_.data(), total_q4)) {
                q4k_ram_.clear();
                q4k_ram_.shrink_to_fit();
                if (!try_mmap_sidecar(opts_.q4k_cache_path, "CPM5Q4K2", fp, total_q4,
                                      q4k_fd_, q4k_ptr_, q4k_mmap_bytes_)) {
                    throw std::runtime_error("Failed to mmap newly written q4k cache: " + opts_.q4k_cache_path);
                }
            } else {
                q4k_ptr_ = q4k_ram_.data();
            }
        }

        size_t off = 0;
        for (int l = 0; l < kNumLayers; ++l) {
            const auto &lw = model_->layers[size_t(l)];
            auto &pl = packed_[size_t(l)];
            pl.q = q4k_ptr_ + off;
            off += panels_for(lw.attn_q);
            pl.k = q4k_ptr_ + off;
            off += panels_for(lw.attn_k);
            if (lw.attn_v->type == GgufType::Q4_K) {
                pl.v_q4 = q4k_ptr_ + off;
                off += panels_for(lw.attn_v);
                advise_dontneed_tensor(lw.attn_v);
            }
            pl.o = q4k_ptr_ + off;
            off += panels_for(lw.attn_output);
            pl.gate_up = q4k_ptr_ + off;
            off += panels_for(lw.ffn_gate) + panels_for(lw.ffn_up);
            if (lw.ffn_down->type == GgufType::Q4_K) {
                pl.down_q4 = q4k_ptr_ + off;
                off += panels_for(lw.ffn_down);
                advise_dontneed_tensor(lw.ffn_down);
            }
            advise_dontneed_tensor(lw.attn_q);
            advise_dontneed_tensor(lw.attn_k);
            advise_dontneed_tensor(lw.attn_output);
            advise_dontneed_tensor(lw.ffn_gate);
            advise_dontneed_tensor(lw.ffn_up);
        }
    }

    // 2. Pack Q6_K layer weights (V and Down on the 21 Q6_K layers): PackedQ6K8 or compact PackedQ6K6
    if (opts_.pack_q6k_panels) {
        size_t total_q6 = 0;
        for (int l = 0; l < kNumLayers; ++l) {
            const auto &lw = model_->layers[size_t(l)];
            if (lw.attn_v->type == GgufType::Q6_K) total_q6 += panels_for(lw.attn_v);
            if (lw.ffn_down->type == GgufType::Q6_K) total_q6 += panels_for(lw.ffn_down);
        }

        if (opts_.compact_q6_down) {
            const bool mapped = !opts_.q6k_cache_path.empty() &&
                                try_mmap_sidecar(opts_.q6k_cache_path, "CPM5Q6C1", fp, total_q6,
                                                 q6k_fd_, q6kc_ptr_, q6k_mmap_bytes_);
            if (!mapped) {
                q6kc_ram_.resize(total_q6);
                size_t off = 0;
                for (int l = 0; l < kNumLayers; ++l) {
                    const auto &lw = model_->layers[size_t(l)];
                    if (lw.attn_v->type == GgufType::Q6_K) {
                        neon::pack_q6_k_6bit(*lw.attn_v, q6kc_ram_.data() + off, *pool_);
                        off += panels_for(lw.attn_v);
                    }
                    if (lw.ffn_down->type == GgufType::Q6_K) {
                        neon::pack_q6_k_6bit(*lw.ffn_down, q6kc_ram_.data() + off, *pool_);
                        off += panels_for(lw.ffn_down);
                    }
                }
                if (!opts_.q6k_cache_path.empty() &&
                    save_sidecar_atomic(opts_.q6k_cache_path, "CPM5Q6C1", fp, q6kc_ram_.data(), total_q6)) {
                    q6kc_ram_.clear();
                    q6kc_ram_.shrink_to_fit();
                    if (!try_mmap_sidecar(opts_.q6k_cache_path, "CPM5Q6C1", fp, total_q6,
                                          q6k_fd_, q6kc_ptr_, q6k_mmap_bytes_)) {
                        throw std::runtime_error("Failed to mmap newly written q6k6 cache: " + opts_.q6k_cache_path);
                    }
                } else {
                    q6kc_ptr_ = q6kc_ram_.data();
                }
            }
            size_t off = 0;
            for (int l = 0; l < kNumLayers; ++l) {
                const auto &lw = model_->layers[size_t(l)];
                auto &pl = packed_[size_t(l)];
                if (lw.attn_v->type == GgufType::Q6_K) {
                    pl.v_q6c = q6kc_ptr_ + off;
                    off += panels_for(lw.attn_v);
                    advise_dontneed_tensor(lw.attn_v);
                }
                if (lw.ffn_down->type == GgufType::Q6_K) {
                    pl.down_q6c = q6kc_ptr_ + off;
                    off += panels_for(lw.ffn_down);
                    advise_dontneed_tensor(lw.ffn_down);
                }
            }
        } else {
            const bool mapped = !opts_.q6k_cache_path.empty() &&
                                try_mmap_sidecar(opts_.q6k_cache_path, "CPM5Q6K1", fp, total_q6,
                                                 q6k_fd_, q6k_ptr_, q6k_mmap_bytes_);
            if (!mapped) {
                q6k_ram_.resize(total_q6);
                size_t off = 0;
                for (int l = 0; l < kNumLayers; ++l) {
                    const auto &lw = model_->layers[size_t(l)];
                    if (lw.attn_v->type == GgufType::Q6_K) {
                        neon::pack_q6_k_8bit(*lw.attn_v, q6k_ram_.data() + off, *pool_);
                        off += panels_for(lw.attn_v);
                    }
                    if (lw.ffn_down->type == GgufType::Q6_K) {
                        neon::pack_q6_k_8bit(*lw.ffn_down, q6k_ram_.data() + off, *pool_);
                        off += panels_for(lw.ffn_down);
                    }
                }
                if (!opts_.q6k_cache_path.empty() &&
                    save_sidecar_atomic(opts_.q6k_cache_path, "CPM5Q6K1", fp, q6k_ram_.data(), total_q6)) {
                    q6k_ram_.clear();
                    q6k_ram_.shrink_to_fit();
                    if (!try_mmap_sidecar(opts_.q6k_cache_path, "CPM5Q6K1", fp, total_q6,
                                          q6k_fd_, q6k_ptr_, q6k_mmap_bytes_)) {
                        throw std::runtime_error("Failed to mmap newly written q6k cache: " + opts_.q6k_cache_path);
                    }
                } else {
                    q6k_ptr_ = q6k_ram_.data();
                }
            }
            size_t off = 0;
            for (int l = 0; l < kNumLayers; ++l) {
                const auto &lw = model_->layers[size_t(l)];
                auto &pl = packed_[size_t(l)];
                if (lw.attn_v->type == GgufType::Q6_K) {
                    pl.v_q6 = q6k_ptr_ + off;
                    off += panels_for(lw.attn_v);
                    advise_dontneed_tensor(lw.attn_v);
                }
                if (lw.ffn_down->type == GgufType::Q6_K) {
                    pl.down_q6 = q6k_ptr_ + off;
                    off += panels_for(lw.ffn_down);
                    advise_dontneed_tensor(lw.ffn_down);
                }
            }
        }
    }

    // 3. Pack Q6_K LM head (output.weight [130560 x 2048]): PackedQ6K8 or compact PackedQ6K6
    if (opts_.unpack_head_8bit) {
        const size_t head_panels = panels_for(model_->output);
        if (opts_.compact_q6_head) {
            const bool mapped = !opts_.head_cache_path.empty() &&
                                try_mmap_sidecar(opts_.head_cache_path, "CPM5H6C1", fp, head_panels,
                                                 head_fd_, headc_ptr_, head_mmap_bytes_);
            if (!mapped) {
                headc_ram_.resize(head_panels);
                neon::pack_q6_k_6bit(*model_->output, headc_ram_.data(), *pool_);
                if (!opts_.head_cache_path.empty() &&
                    save_sidecar_atomic(opts_.head_cache_path, "CPM5H6C1", fp, headc_ram_.data(), head_panels)) {
                    headc_ram_.clear();
                    headc_ram_.shrink_to_fit();
                    if (!try_mmap_sidecar(opts_.head_cache_path, "CPM5H6C1", fp, head_panels,
                                          head_fd_, headc_ptr_, head_mmap_bytes_)) {
                        throw std::runtime_error("Failed to mmap newly written head6 cache: " + opts_.head_cache_path);
                    }
                } else {
                    headc_ptr_ = headc_ram_.data();
                }
            }
        } else {
            const bool mapped = !opts_.head_cache_path.empty() &&
                                try_mmap_sidecar(opts_.head_cache_path, "CPM5HD61", fp, head_panels,
                                                 head_fd_, head_ptr_, head_mmap_bytes_);
            if (!mapped) {
                head_ram_.resize(head_panels);
                neon::pack_q6_k_8bit(*model_->output, head_ram_.data(), *pool_);
                if (!opts_.head_cache_path.empty() &&
                    save_sidecar_atomic(opts_.head_cache_path, "CPM5HD61", fp, head_ram_.data(), head_panels)) {
                    head_ram_.clear();
                    head_ram_.shrink_to_fit();
                    if (!try_mmap_sidecar(opts_.head_cache_path, "CPM5HD61", fp, head_panels,
                                          head_fd_, head_ptr_, head_mmap_bytes_)) {
                        throw std::runtime_error("Failed to mmap newly written head cache: " + opts_.head_cache_path);
                    }
                } else {
                    head_ptr_ = head_ram_.data();
                }
            }
        }
        advise_dontneed_tensor(model_->output);
    }

    init_pack_ms_ = now_ms() - t0;
}

uint64_t Engine::warm_weights() const {
    volatile uint64_t sink = 0;
    auto touch = [&](const void *ptr, size_t bytes) {
        if (!ptr || bytes == 0) return;
        const auto *p = reinterpret_cast<const uint8_t *>(ptr);
        uint64_t s = 0;
        for (size_t off = 0; off < bytes; off += 4096) s += p[off];
        sink += s;
    };
    if (q4k_ptr_ && q4k_mmap_bytes_ > sizeof(SidecarHeader)) {
        touch(q4k_ptr_, q4k_mmap_bytes_ - sizeof(SidecarHeader));
    }
    const void *q6p = q6kc_ptr_ ? static_cast<const void *>(q6kc_ptr_) : static_cast<const void *>(q6k_ptr_);
    if (q6p && q6k_mmap_bytes_ > sizeof(SidecarHeader)) {
        touch(q6p, q6k_mmap_bytes_ - sizeof(SidecarHeader));
    }
    const void *hdp = headc_ptr_ ? static_cast<const void *>(headc_ptr_) : static_cast<const void *>(head_ptr_);
    if (hdp && head_mmap_bytes_ > sizeof(SidecarHeader)) {
        touch(hdp, head_mmap_bytes_ - sizeof(SidecarHeader));
    }
    if (!q4k_ptr_ || !q6p || !hdp) {
        sink += model_->warm_hot_weights();
    }
    return sink;
}

void Engine::lookup_embed(int32_t token_id, float *x_out) const {
    if (token_id < 0 || uint32_t(token_id) >= model_->meta().vocab_size) {
        throw std::runtime_error("token_id out of range: " + std::to_string(token_id));
    }
    scalar::dequant_q4_k_row(model_->token_embd->row_ptr(size_t(token_id)), x_out, kHidden);
}

// Standard Llama GGUF adjacent-pair RoPE: pairs (2j, 2j+1) for j = 0..63
void Engine::apply_rope_inplace(float *vec, int n_heads, const float *cos_t, const float *sin_t) const {
    for (int h = 0; h < n_heads; ++h) {
        float *v = vec + h * kHeadDim;
#if defined(__aarch64__)
        for (int j = 0; j < kHeadDim / 2; j += 4) {
            float32x4x2_t p = vld2q_f32(v + 2 * j);
            float32x4_t c = vld1q_f32(cos_t + j);
            float32x4_t s = vld1q_f32(sin_t + j);
            float32x4x2_t out;
            out.val[0] = vsubq_f32(vmulq_f32(p.val[0], c), vmulq_f32(p.val[1], s));
            out.val[1] = vaddq_f32(vmulq_f32(p.val[0], s), vmulq_f32(p.val[1], c));
            vst2q_f32(v + 2 * j, out);
        }
#else
        for (int j = 0; j < kHeadDim / 2; ++j) {
            const float x0 = v[2 * j + 0];
            const float x1 = v[2 * j + 1];
            const float c = cos_t[j];
            const float s = sin_t[j];
            v[2 * j + 0] = x0 * c - x1 * s;
            v[2 * j + 1] = x0 * s + x1 * c;
        }
#endif
    }
}

void Engine::matvec_weight_single(const TensorView &W,
                                  const neon::PackedQ4K4 *pq4, const neon::PackedQ6K8 *pq6, const neon::PackedQ6K6 *pq6c,
                                  const float *x_f32, const neon::BlockA8K *x_a8, const neon::BlockA8K2 *x_a82,
                                  float *y, bool is_down) {
    const int rows = int(W.ne[1]);
    const int cols = int(W.ne[0]);
    if (opts_.backend == Backend::NeonA8) {
        if (W.type == GgufType::Q4_K) {
            if (pq4) {
                if (is_down) neon::matvec_q4k4_down_m1(pq4, rows, cols, x_a82, y, *pool_);
                else neon::matvec_q4k4_m1(pq4, rows, cols, x_a82, y, *pool_);
            } else {
                neon::matvec_q4_k_a8(W, x_a8, y, *pool_);
            }
        } else {
            if (pq6c) neon::matvec_q6k6_m1(pq6c, rows, cols, x_a8, y, *pool_);
            else if (pq6) neon::matvec_q6k8_m1(pq6, rows, cols, x_a8, y, *pool_);
            else neon::matvec_q6_k_a8(W, x_a8, y, *pool_);
        }
        return;
    }
    if (W.type == GgufType::Q4_K) {
        neon::matvec_q4_k_f32(W, x_f32, y, *pool_);
    } else {
        neon::matvec_q6_k_f32(W, x_f32, y, *pool_);
    }
}

void Engine::matvec_weight_batch(const TensorView &W,
                                 const neon::PackedQ4K4 *pq4, const neon::PackedQ6K8 *pq6, const neon::PackedQ6K6 *pq6c,
                                 int M, const neon::BlockA8K *const xs_a8[4], const neon::BlockA8K2 *const xs_a82[4],
                                 float *const ys[4], bool is_down) {
    const int rows = int(W.ne[1]);
    const int cols = int(W.ne[0]);
    if (W.type == GgufType::Q4_K) {
        if (pq4) {
            if (is_down) {
                if (M == 2) neon::matvec_q4k4_down_m2(pq4, rows, cols, xs_a82[0], xs_a82[1], ys[0], ys[1], *pool_);
                else if (M == 3) neon::matvec_q4k4_down_m3(pq4, rows, cols, xs_a82[0], xs_a82[1], xs_a82[2], ys[0], ys[1], ys[2], *pool_);
                else neon::matvec_q4k4_down_m4(pq4, rows, cols, xs_a82[0], xs_a82[1], xs_a82[2], xs_a82[3], ys[0], ys[1], ys[2], ys[3], *pool_);
            } else {
                if (M == 2) neon::matvec_q4k4_m2(pq4, rows, cols, xs_a82[0], xs_a82[1], ys[0], ys[1], *pool_);
                else if (M == 3) neon::matvec_q4k4_m3(pq4, rows, cols, xs_a82[0], xs_a82[1], xs_a82[2], ys[0], ys[1], ys[2], *pool_);
                else neon::matvec_q4k4_m4(pq4, rows, cols, xs_a82[0], xs_a82[1], xs_a82[2], xs_a82[3], ys[0], ys[1], ys[2], ys[3], *pool_);
            }
        } else {
            for (int m = 0; m < M; ++m) neon::matvec_q4_k_a8(W, xs_a8[m], ys[m], *pool_);
        }
    } else {
        if (pq6c) {
            if (M == 2) neon::matvec_q6k6_m2(pq6c, rows, cols, xs_a8[0], xs_a8[1], ys[0], ys[1], *pool_);
            else if (M == 3) neon::matvec_q6k6_m3(pq6c, rows, cols, xs_a8[0], xs_a8[1], xs_a8[2], ys[0], ys[1], ys[2], *pool_);
            else neon::matvec_q6k6_m4(pq6c, rows, cols, xs_a8[0], xs_a8[1], xs_a8[2], xs_a8[3], ys[0], ys[1], ys[2], ys[3], *pool_);
        } else if (pq6) {
            if (M == 2) neon::matvec_q6k8_m2(pq6, rows, cols, xs_a8[0], xs_a8[1], ys[0], ys[1], *pool_);
            else if (M == 3) neon::matvec_q6k8_m3(pq6, rows, cols, xs_a8[0], xs_a8[1], xs_a8[2], ys[0], ys[1], ys[2], *pool_);
            else neon::matvec_q6k8_m4(pq6, rows, cols, xs_a8[0], xs_a8[1], xs_a8[2], xs_a8[3], ys[0], ys[1], ys[2], ys[3], *pool_);
        } else {
            for (int m = 0; m < M; ++m) neon::matvec_q6_k_a8(W, xs_a8[m], ys[m], *pool_);
        }
    }
}

void Engine::run_layer_single(Session &sess, int layer_idx, int abs_pos,
                              float *x, StepTiming *timing,
                              const CheckpointDumper *dumper, int dump_seq_idx, int dump_seq_len) {
    const auto &lw = model_->layers[size_t(layer_idx)];
    const auto &pl = packed_[size_t(layer_idx)];
    const float eps = model_->meta().rms_norm_eps;
    const bool do_dump = dumper && dumper->enabled && (dump_seq_idx == dump_seq_len - 1) &&
                         (layer_idx == 0 || layer_idx == 5 || layer_idx == 20 || layer_idx == 41);

    const double t_ap0 = timing ? now_ms() : 0.0;
    neon::rms_norm_f32(x, lw.attn_norm->f32(), sess.h.data(), kHidden, eps);
    const bool qkv_fused = (opts_.backend == Backend::NeonA8 && pl.q && pl.k && (pl.v_q4 || pl.v_q6 || pl.v_q6c));
    if (opts_.backend == Backend::NeonA8) {
        if (qkv_fused && pl.v_q4) neon::quantize_a8k2(sess.h.data(), a82_h_[0].data(), kHidden);
        else neon::quantize_a8k_both(sess.h.data(), a8_h_[0].data(), a82_h_[0].data(), kHidden);
    }
    if (qkv_fused) {
        neon::matvec_qkv_m1(pl.q, pl.k, pl.v_q4, pl.v_q6, pl.v_q6c, kHidden, kNumKvHeads * kHeadDim, kHidden,
                            a82_h_[0].data(), a8_h_[0].data(), sess.q.data(), sess.k.data(), sess.v.data(), *pool_);
    } else {
        matvec_weight_single(*lw.attn_q, pl.q, nullptr, nullptr, sess.h.data(), a8_h_[0].data(), a82_h_[0].data(), sess.q.data(), false);
        matvec_weight_single(*lw.attn_k, pl.k, nullptr, nullptr, sess.h.data(), a8_h_[0].data(), a82_h_[0].data(), sess.k.data(), false);
        matvec_weight_single(*lw.attn_v, pl.v_q4, pl.v_q6, pl.v_q6c, sess.h.data(), a8_h_[0].data(), a82_h_[0].data(), sess.v.data(), false);
    }

    apply_rope_inplace(sess.q.data(), kNumQHeads, sess.rope_cos(abs_pos), sess.rope_sin(abs_pos));
    apply_rope_inplace(sess.k.data(), kNumKvHeads, sess.rope_cos(abs_pos), sess.rope_sin(abs_pos));
    sess.write_kv(layer_idx, abs_pos, sess.k.data(), sess.v.data());

    if (do_dump) {
        std::string pfx = "layer" + std::to_string(layer_idx) + "_";
        dumper->save_f32(pfx + "q_rope", sess.q.data(), kHidden);
        dumper->save_f32(pfx + "k_rope", sess.k.data(), kNumKvHeads * kHeadDim);
        dumper->save_f32(pfx + "v", sess.v.data(), kNumKvHeads * kHeadDim);
    }

    const double t_ac0 = timing ? now_ms() : 0.0;
    if (timing) {
        const double dqkv = t_ac0 - t_ap0;
        timing->qkv_ms += dqkv;
        timing->attn_proj_ms += dqkv;
    }

    neon::gqa_attention_single(sess, layer_idx, abs_pos, sess.q.data(), sess.attn_out.data(), *pool_);

    const double t_ao0 = timing ? now_ms() : 0.0;
    if (timing) timing->attn_core_ms += (t_ao0 - t_ac0);

    if (opts_.backend == Backend::NeonA8) {
        if (pl.o) neon::quantize_a8k2(sess.attn_out.data(), a82_attn_[0].data(), kHidden);
        else neon::quantize_a8k(sess.attn_out.data(), a8_attn_[0].data(), kHidden);
    }
    matvec_weight_single(*lw.attn_output, pl.o, nullptr, nullptr, sess.attn_out.data(), a8_attn_[0].data(), a82_attn_[0].data(), sess.ffn_out.data(), false);
    vec_add(x, sess.ffn_out.data(), kHidden);

    const double t_f0 = timing ? now_ms() : 0.0;
    if (timing) {
        const double dop = t_f0 - t_ao0;
        timing->o_proj_ms += dop;
        timing->attn_proj_ms += dop;
    }

    neon::rms_norm_f32(x, lw.ffn_norm->f32(), sess.h.data(), kHidden, eps);

    if (opts_.backend == Backend::NeonA8 && pl.gate_up) {
        neon::quantize_a8k2(sess.h.data(), a82_h_[0].data(), kHidden);
        if (pl.down_q4) {
            neon::ffn_gate_up_silu_a8_m1(pl.gate_up, kFfn, kHidden, a82_h_[0].data(), nullptr, a82_ffn_[0].data(), *pool_);
        } else {
            neon::ffn_gate_up_silu_a8_m1(pl.gate_up, kFfn, kHidden, a82_h_[0].data(), a8_ffn_[0].data(), nullptr, *pool_);
        }
        const double t_fd0 = timing ? now_ms() : 0.0;
        if (timing) timing->ffn_gu_ms += (t_fd0 - t_f0);
        matvec_weight_single(*lw.ffn_down, pl.down_q4, pl.down_q6, pl.down_q6c, nullptr, a8_ffn_[0].data(), a82_ffn_[0].data(), sess.ffn_out.data(), true);
        if (timing) {
            double dt = now_ms() - t_fd0;
            if (lw.ffn_down->type == GgufType::Q6_K) timing->ffn_down_q6k_ms += dt;
            else timing->ffn_down_q4k_ms += dt;
        }
    } else {
        if (opts_.backend == Backend::NeonA8) {
            neon::quantize_a8k(sess.h.data(), a8_h_[0].data(), kHidden);
        }
        matvec_weight_single(*lw.ffn_gate, nullptr, nullptr, nullptr, sess.h.data(), a8_h_[0].data(), nullptr, sess.ffn_gate.data(), false);
        matvec_weight_single(*lw.ffn_up, nullptr, nullptr, nullptr, sess.h.data(), a8_h_[0].data(), nullptr, sess.ffn_up.data(), false);
        silu_mul_scalar(sess.ffn_gate.data(), sess.ffn_up.data(), sess.ffn_gate.data(), kFfn);
        if (opts_.backend == Backend::NeonA8) {
            if (pl.down_q4) neon::quantize_a8k2(sess.ffn_gate.data(), a82_ffn_[0].data(), kFfn);
            else neon::quantize_a8k(sess.ffn_gate.data(), a8_ffn_[0].data(), kFfn);
        }
        const double t_fd0 = timing ? now_ms() : 0.0;
        if (timing) timing->ffn_gu_ms += (t_fd0 - t_f0);
        matvec_weight_single(*lw.ffn_down, pl.down_q4, pl.down_q6, pl.down_q6c, sess.ffn_gate.data(), a8_ffn_[0].data(), a82_ffn_[0].data(), sess.ffn_out.data(), true);
        if (timing) {
            double dt = now_ms() - t_fd0;
            if (lw.ffn_down->type == GgufType::Q6_K) timing->ffn_down_q6k_ms += dt;
            else timing->ffn_down_q4k_ms += dt;
        }
    }
    vec_add(x, sess.ffn_out.data(), kHidden);

    if (do_dump) {
        dumper->save_f32("layer" + std::to_string(layer_idx) + "_out", x, kHidden);
    }
}

void Engine::run_layer_batch(Session &sess, int layer_idx, int abs_pos0, int M,
                             float *const xs[4], StepTiming *timing) {
    const auto &lw = model_->layers[size_t(layer_idx)];
    const auto &pl = packed_[size_t(layer_idx)];
    const float eps = model_->meta().rms_norm_eps;

    const neon::BlockA8K *a8_h_ptrs[4] = {a8_h_[0].data(), a8_h_[1].data(), a8_h_[2].data(), a8_h_[3].data()};
    const neon::BlockA8K *a8_o_ptrs[4] = {a8_attn_[0].data(), a8_attn_[1].data(), a8_attn_[2].data(), a8_attn_[3].data()};
    const neon::BlockA8K *a8_f_ptrs[4] = {a8_ffn_[0].data(), a8_ffn_[1].data(), a8_ffn_[2].data(), a8_ffn_[3].data()};
    const neon::BlockA8K2 *a82_h_ptrs[4] = {a82_h_[0].data(), a82_h_[1].data(), a82_h_[2].data(), a82_h_[3].data()};
    const neon::BlockA8K2 *a82_o_ptrs[4] = {a82_attn_[0].data(), a82_attn_[1].data(), a82_attn_[2].data(), a82_attn_[3].data()};
    const neon::BlockA8K2 *a82_f_ptrs[4] = {a82_ffn_[0].data(), a82_ffn_[1].data(), a82_ffn_[2].data(), a82_ffn_[3].data()};
    float *q_ptrs[4] = {bq_[0].data(), bq_[1].data(), bq_[2].data(), bq_[3].data()};
    float *k_ptrs[4] = {bk_[0].data(), bk_[1].data(), bk_[2].data(), bk_[3].data()};
    float *v_ptrs[4] = {bv_[0].data(), bv_[1].data(), bv_[2].data(), bv_[3].data()};
    float *attn_ptrs[4] = {battn_[0].data(), battn_[1].data(), battn_[2].data(), battn_[3].data()};
    float *o_ptrs[4] = {bo_[0].data(), bo_[1].data(), bo_[2].data(), bo_[3].data()};
    float *ffn_ptrs[4] = {bffn_[0].data(), bffn_[1].data(), bffn_[2].data(), bffn_[3].data()};

    const double t_ap0 = timing ? now_ms() : 0.0;
    const bool qkv_fused = (pl.q && pl.k && (pl.v_q4 || pl.v_q6 || pl.v_q6c));
    for (int m = 0; m < M; ++m) {
        neon::rms_norm_f32(xs[m], lw.attn_norm->f32(), bh_[m].data(), kHidden, eps);
        if (qkv_fused && pl.v_q4) neon::quantize_a8k2(bh_[m].data(), a82_h_[m].data(), kHidden);
        else neon::quantize_a8k_both(bh_[m].data(), a8_h_[m].data(), a82_h_[m].data(), kHidden);
    }
    if (qkv_fused) {
        neon::matvec_qkv_batch(pl.q, pl.k, pl.v_q4, pl.v_q6, pl.v_q6c, kHidden, kNumKvHeads * kHeadDim, kHidden,
                               M, a82_h_ptrs, a8_h_ptrs, q_ptrs, k_ptrs, v_ptrs, *pool_);
    } else {
        matvec_weight_batch(*lw.attn_q, pl.q, nullptr, nullptr, M, a8_h_ptrs, a82_h_ptrs, q_ptrs, false);
        matvec_weight_batch(*lw.attn_k, pl.k, nullptr, nullptr, M, a8_h_ptrs, a82_h_ptrs, k_ptrs, false);
        matvec_weight_batch(*lw.attn_v, pl.v_q4, pl.v_q6, pl.v_q6c, M, a8_h_ptrs, a82_h_ptrs, v_ptrs, false);
    }

    for (int m = 0; m < M; ++m) {
        const int pos = abs_pos0 + m;
        apply_rope_inplace(q_ptrs[m], kNumQHeads, sess.rope_cos(pos), sess.rope_sin(pos));
        apply_rope_inplace(k_ptrs[m], kNumKvHeads, sess.rope_cos(pos), sess.rope_sin(pos));
        sess.write_kv(layer_idx, pos, k_ptrs[m], v_ptrs[m]);
    }

    const double t_ac0 = timing ? now_ms() : 0.0;
    if (timing) {
        const double dqkv = t_ac0 - t_ap0;
        timing->qkv_ms += dqkv;
        timing->attn_proj_ms += dqkv;
    }

    const float *const_q_ptrs[4] = {q_ptrs[0], q_ptrs[1], q_ptrs[2], q_ptrs[3]};
    neon::gqa_attention_batch(sess, layer_idx, abs_pos0, M, const_q_ptrs, attn_ptrs, *pool_);

    const double t_ao0 = timing ? now_ms() : 0.0;
    if (timing) timing->attn_core_ms += (t_ao0 - t_ac0);

    for (int m = 0; m < M; ++m) {
        if (pl.o) neon::quantize_a8k2(attn_ptrs[m], a82_attn_[m].data(), kHidden);
        else neon::quantize_a8k(attn_ptrs[m], a8_attn_[m].data(), kHidden);
    }
    matvec_weight_batch(*lw.attn_output, pl.o, nullptr, nullptr, M, a8_o_ptrs, a82_o_ptrs, o_ptrs, false);
    for (int m = 0; m < M; ++m) vec_add(xs[m], o_ptrs[m], kHidden);

    const double t_f0 = timing ? now_ms() : 0.0;
    if (timing) {
        const double dop = t_f0 - t_ao0;
        timing->o_proj_ms += dop;
        timing->attn_proj_ms += dop;
    }

    for (int m = 0; m < M; ++m) {
        neon::rms_norm_f32(xs[m], lw.ffn_norm->f32(), bh_[m].data(), kHidden, eps);
        if (pl.gate_up) neon::quantize_a8k2(bh_[m].data(), a82_h_[m].data(), kHidden);
        else neon::quantize_a8k(bh_[m].data(), a8_h_[m].data(), kHidden);
    }

    if (pl.gate_up) {
        if (pl.down_q4) {
            if (M == 2) neon::ffn_gate_up_silu_a8_m2(pl.gate_up, kFfn, kHidden, a82_h_ptrs[0], a82_h_ptrs[1], nullptr, nullptr, a82_ffn_[0].data(), a82_ffn_[1].data(), *pool_);
            else if (M == 3) neon::ffn_gate_up_silu_a8_m3(pl.gate_up, kFfn, kHidden, a82_h_ptrs[0], a82_h_ptrs[1], a82_h_ptrs[2], nullptr, nullptr, nullptr, a82_ffn_[0].data(), a82_ffn_[1].data(), a82_ffn_[2].data(), *pool_);
            else neon::ffn_gate_up_silu_a8_m4(pl.gate_up, kFfn, kHidden, a82_h_ptrs[0], a82_h_ptrs[1], a82_h_ptrs[2], a82_h_ptrs[3], nullptr, nullptr, nullptr, nullptr, a82_ffn_[0].data(), a82_ffn_[1].data(), a82_ffn_[2].data(), a82_ffn_[3].data(), *pool_);
        } else {
            if (M == 2) neon::ffn_gate_up_silu_a8_m2(pl.gate_up, kFfn, kHidden, a82_h_ptrs[0], a82_h_ptrs[1], a8_ffn_[0].data(), a8_ffn_[1].data(), nullptr, nullptr, *pool_);
            else if (M == 3) neon::ffn_gate_up_silu_a8_m3(pl.gate_up, kFfn, kHidden, a82_h_ptrs[0], a82_h_ptrs[1], a82_h_ptrs[2], a8_ffn_[0].data(), a8_ffn_[1].data(), a8_ffn_[2].data(), nullptr, nullptr, nullptr, *pool_);
            else neon::ffn_gate_up_silu_a8_m4(pl.gate_up, kFfn, kHidden, a82_h_ptrs[0], a82_h_ptrs[1], a82_h_ptrs[2], a82_h_ptrs[3], a8_ffn_[0].data(), a8_ffn_[1].data(), a8_ffn_[2].data(), a8_ffn_[3].data(), nullptr, nullptr, nullptr, nullptr, *pool_);
        }
    } else {
        for (int m = 0; m < M; ++m) {
            neon::matvec_q4_k_a8(*lw.ffn_gate, a8_h_ptrs[m], sess.ffn_gate.data(), *pool_);
            neon::matvec_q4_k_a8(*lw.ffn_up, a8_h_ptrs[m], sess.ffn_up.data(), *pool_);
            silu_mul_scalar(sess.ffn_gate.data(), sess.ffn_up.data(), sess.ffn_gate.data(), kFfn);
            if (pl.down_q4) neon::quantize_a8k2(sess.ffn_gate.data(), a82_ffn_[m].data(), kFfn);
            else neon::quantize_a8k(sess.ffn_gate.data(), a8_ffn_[m].data(), kFfn);
        }
    }

    const double t_fd0 = timing ? now_ms() : 0.0;
    if (timing) timing->ffn_gu_ms += (t_fd0 - t_f0);

    matvec_weight_batch(*lw.ffn_down, pl.down_q4, pl.down_q6, pl.down_q6c, M, a8_f_ptrs, a82_f_ptrs, ffn_ptrs, true);
    if (timing) {
        double dt = now_ms() - t_fd0;
        if (lw.ffn_down->type == GgufType::Q6_K) timing->ffn_down_q6k_ms += dt;
        else timing->ffn_down_q4k_ms += dt;
    }

    for (int m = 0; m < M; ++m) vec_add(xs[m], ffn_ptrs[m], kHidden);
}

// Layer-major batched prefill (even B in 2..16):
// Reads each 4-row weight strip ONCE from DRAM into L1/L2 and executes B/2 pairs via M=2 micro-kernels!
void Engine::run_layer_prefill_batch(Session &sess, int layer_idx, int abs_pos0, int B,
                                     float *const *xs, StepTiming *timing) {
    const auto &lw = model_->layers[size_t(layer_idx)];
    const auto &pl = packed_[size_t(layer_idx)];
    const float eps = model_->meta().rms_norm_eps;

    const neon::BlockA8K *a8_h_ptrs[kMaxPrefillBatch];
    const neon::BlockA8K *a8_f_ptrs[kMaxPrefillBatch];
    neon::BlockA8K *a8_f_mut[kMaxPrefillBatch];
    const neon::BlockA8K2 *a82_h_ptrs[kMaxPrefillBatch];
    const neon::BlockA8K2 *a82_o_ptrs[kMaxPrefillBatch];
    const neon::BlockA8K2 *a82_f_ptrs[kMaxPrefillBatch];
    neon::BlockA8K2 *a82_f_mut[kMaxPrefillBatch];
    float *q_ptrs[kMaxPrefillBatch];
    float *k_ptrs[kMaxPrefillBatch];
    float *v_ptrs[kMaxPrefillBatch];
    float *attn_ptrs[kMaxPrefillBatch];
    float *o_ptrs[kMaxPrefillBatch];
    float *ffn_ptrs[kMaxPrefillBatch];
    for (int b = 0; b < B; ++b) {
        a8_h_ptrs[b] = a8_h_[b].data();
        a8_f_ptrs[b] = a8_ffn_[b].data();
        a8_f_mut[b] = a8_ffn_[b].data();
        a82_h_ptrs[b] = a82_h_[b].data();
        a82_o_ptrs[b] = a82_attn_[b].data();
        a82_f_ptrs[b] = a82_ffn_[b].data();
        a82_f_mut[b] = a82_ffn_[b].data();
        q_ptrs[b] = bq_[b].data();
        k_ptrs[b] = bk_[b].data();
        v_ptrs[b] = bv_[b].data();
        attn_ptrs[b] = battn_[b].data();
        o_ptrs[b] = bo_[b].data();
        ffn_ptrs[b] = bffn_[b].data();
    }

    const double t_ap0 = timing ? now_ms() : 0.0;
    for (int b = 0; b < B; ++b) {
        neon::rms_norm_f32(xs[b], lw.attn_norm->f32(), bh_[b].data(), kHidden, eps);
        if (pl.v_q4) neon::quantize_a8k2(bh_[b].data(), a82_h_[b].data(), kHidden);
        else neon::quantize_a8k_both(bh_[b].data(), a8_h_[b].data(), a82_h_[b].data(), kHidden);
    }
    neon::matvec_qkv_batch(pl.q, pl.k, pl.v_q4, pl.v_q6, pl.v_q6c, kHidden, kNumKvHeads * kHeadDim, kHidden,
                           B, a82_h_ptrs, a8_h_ptrs, q_ptrs, k_ptrs, v_ptrs, *pool_);

    for (int b = 0; b < B; ++b) {
        const int pos = abs_pos0 + b;
        apply_rope_inplace(q_ptrs[b], kNumQHeads, sess.rope_cos(pos), sess.rope_sin(pos));
        apply_rope_inplace(k_ptrs[b], kNumKvHeads, sess.rope_cos(pos), sess.rope_sin(pos));
        sess.write_kv(layer_idx, pos, k_ptrs[b], v_ptrs[b]);
    }

    const double t_ac0 = timing ? now_ms() : 0.0;
    if (timing) {
        const double dqkv = t_ac0 - t_ap0;
        timing->qkv_ms += dqkv;
        timing->attn_proj_ms += dqkv;
    }

    const float *const_q_ptrs[kMaxPrefillBatch];
    for (int b = 0; b < B; ++b) const_q_ptrs[b] = q_ptrs[b];
    neon::gqa_attention_batch(sess, layer_idx, abs_pos0, B, const_q_ptrs, attn_ptrs, *pool_);

    const double t_ao0 = timing ? now_ms() : 0.0;
    if (timing) timing->attn_core_ms += (t_ao0 - t_ac0);

    for (int b = 0; b < B; ++b) neon::quantize_a8k2(attn_ptrs[b], a82_attn_[b].data(), kHidden);
    neon::matvec_q4k4_prefill_batch(pl.o, kHidden, kHidden, B, a82_o_ptrs, o_ptrs, *pool_);
    for (int b = 0; b < B; ++b) vec_add(xs[b], o_ptrs[b], kHidden);

    const double t_f0 = timing ? now_ms() : 0.0;
    if (timing) {
        const double dop = t_f0 - t_ao0;
        timing->o_proj_ms += dop;
        timing->attn_proj_ms += dop;
    }

    for (int b = 0; b < B; ++b) {
        neon::rms_norm_f32(xs[b], lw.ffn_norm->f32(), bh_[b].data(), kHidden, eps);
        neon::quantize_a8k2(bh_[b].data(), a82_h_[b].data(), kHidden);
    }
    if (pl.down_q4) {
        neon::ffn_gate_up_silu_a8_prefill_batch(pl.gate_up, kFfn, kHidden, B, a82_h_ptrs, nullptr, a82_f_mut, *pool_);
    } else {
        neon::ffn_gate_up_silu_a8_prefill_batch(pl.gate_up, kFfn, kHidden, B, a82_h_ptrs, a8_f_mut, nullptr, *pool_);
    }

    const double t_fd0 = timing ? now_ms() : 0.0;
    if (timing) timing->ffn_gu_ms += (t_fd0 - t_f0);

    if (pl.down_q4) {
        neon::matvec_q4k4_prefill_batch(pl.down_q4, kHidden, kFfn, B, a82_f_ptrs, ffn_ptrs, *pool_);
        if (timing) timing->ffn_down_q4k_ms += (now_ms() - t_fd0);
    } else if (pl.down_q6c) {
        neon::matvec_q6k6_prefill_batch(pl.down_q6c, kHidden, kFfn, B, a8_f_ptrs, ffn_ptrs, *pool_);
        if (timing) timing->ffn_down_q6k_ms += (now_ms() - t_fd0);
    } else {
        neon::matvec_q6k8_prefill_batch(pl.down_q6, kHidden, kFfn, B, a8_f_ptrs, ffn_ptrs, *pool_);
        if (timing) timing->ffn_down_q6k_ms += (now_ms() - t_fd0);
    }
    for (int b = 0; b < B; ++b) vec_add(xs[b], ffn_ptrs[b], kHidden);
}

int32_t Engine::run_lm_head_single(Session &sess, const float *x, const SamplingParams &samp,
                                   StepTiming *timing, const CheckpointDumper *dumper) {
    const double t0 = timing ? now_ms() : 0.0;
    const int vocab = int(model_->meta().vocab_size);
    neon::rms_norm_f32(x, model_->output_norm->f32(), sess.h.data(), kHidden, model_->meta().rms_norm_eps);
    if (dumper && dumper->enabled) {
        dumper->save_f32("last_x_norm", sess.h.data(), kHidden);
    }

    const bool has_head = (head_ptr_ != nullptr || headc_ptr_ != nullptr);
    const bool need_full = opts_.keep_full_logits || (dumper && dumper->enabled) ||
                           opts_.backend != Backend::NeonA8 || !has_head;
    int32_t next_id = 0;

    if (opts_.backend == Backend::NeonA8 && has_head) {
        neon::quantize_a8k(sess.h.data(), a8_h_[0].data(), kHidden);
        float *full_ptr = need_full ? sess.logits.data() : nullptr;
        if (samp.greedy) {
            next_id = headc_ptr_
                ? neon::lm_head_q6k6_argmax_m1(headc_ptr_, vocab, kHidden, a8_h_[0].data(), full_ptr, *pool_)
                : neon::lm_head_q6k8_argmax_m1(head_ptr_, vocab, kHidden, a8_h_[0].data(), full_ptr, *pool_);
        } else {
            int k = samp.top_k > 0 ? samp.top_k : 64;
            auto top = headc_ptr_
                ? neon::lm_head_q6k6_topk_m1(headc_ptr_, vocab, kHidden, a8_h_[0].data(), k, full_ptr, *pool_)
                : neon::lm_head_q6k8_topk_m1(head_ptr_, vocab, kHidden, a8_h_[0].data(), k, full_ptr, *pool_);
            next_id = sample_from_topk(top, samp, sess.rng());
        }
    } else if (opts_.backend == Backend::NeonA8) {
        neon::quantize_a8k(sess.h.data(), a8_h_[0].data(), kHidden);
        neon::matvec_q6_k_a8(*model_->output, a8_h_[0].data(), sess.logits.data(), *pool_);
        next_id = sample_from_logits(sess.logits.data(), size_t(vocab), samp, sess.rng());
    } else {
        neon::matvec_q6_k_f32(*model_->output, sess.h.data(), sess.logits.data(), *pool_);
        next_id = sample_from_logits(sess.logits.data(), size_t(vocab), samp, sess.rng());
    }

    if (dumper && dumper->enabled) {
        dumper->save_f32("last_logits", sess.logits.data(), size_t(vocab));
    }
    if (timing) timing->lm_head_ms += (now_ms() - t0);
    return next_id;
}

void Engine::run_lm_head_batch(Session &sess, int M, const float *const xs[4],
                               const SamplingParams &samp, int32_t *next_out, StepTiming *timing) {
    const bool has_head = (head_ptr_ != nullptr || headc_ptr_ != nullptr);
    if (M == 1 || !samp.greedy || opts_.backend != Backend::NeonA8 || !has_head) {
        for (int m = 0; m < M; ++m) {
            next_out[m] = run_lm_head_single(sess, xs[m], samp, timing, nullptr);
        }
        return;
    }
    const double t0 = timing ? now_ms() : 0.0;
    const int vocab = int(model_->meta().vocab_size);
    for (int m = 0; m < M; ++m) {
        neon::rms_norm_f32(xs[m], model_->output_norm->f32(), bh_[m].data(), kHidden, model_->meta().rms_norm_eps);
        neon::quantize_a8k(bh_[m].data(), a8_h_[m].data(), kHidden);
    }
    if (headc_ptr_) {
        if (M == 2) neon::lm_head_q6k6_argmax_m2(headc_ptr_, vocab, kHidden, a8_h_[0].data(), a8_h_[1].data(), next_out, *pool_);
        else if (M == 3) neon::lm_head_q6k6_argmax_m3(headc_ptr_, vocab, kHidden, a8_h_[0].data(), a8_h_[1].data(), a8_h_[2].data(), next_out, *pool_);
        else neon::lm_head_q6k6_argmax_m4(headc_ptr_, vocab, kHidden, a8_h_[0].data(), a8_h_[1].data(), a8_h_[2].data(), a8_h_[3].data(), next_out, *pool_);
    } else {
        if (M == 2) neon::lm_head_q6k8_argmax_m2(head_ptr_, vocab, kHidden, a8_h_[0].data(), a8_h_[1].data(), next_out, *pool_);
        else if (M == 3) neon::lm_head_q6k8_argmax_m3(head_ptr_, vocab, kHidden, a8_h_[0].data(), a8_h_[1].data(), a8_h_[2].data(), next_out, *pool_);
        else neon::lm_head_q6k8_argmax_m4(head_ptr_, vocab, kHidden, a8_h_[0].data(), a8_h_[1].data(), a8_h_[2].data(), a8_h_[3].data(), next_out, *pool_);
    }
    if (timing) timing->lm_head_ms += (now_ms() - t0);
}

int32_t Engine::prefill(Session &sess,
                        const std::vector<int32_t> &ids,
                        const SamplingParams &samp,
                        bool compute_logits,
                        StepTiming *timing,
                        const CheckpointDumper *dumper) {
    if (ids.empty()) return -1;
    const double t_total0 = timing ? now_ms() : 0.0;
    if (sess.pos() > 0 && !session_signature_compatible(sess, opts_.backend)) {
        sess.reset();
    }
    sess.set_compute_signature(backend_tag(opts_.backend), kComputeMathVersion);
    const int start_pos = sess.pos();
    const int n = int(ids.size());
    if (start_pos + n > sess.max_context()) {
        throw std::runtime_error("Prefill exceeds max_context (" + std::to_string(start_pos + n) +
                                 " > " + std::to_string(sess.max_context()) + ")");
    }
    // A KV-only append has no prediction for its new end position.
    sess.clear_last_greedy_state();
    const bool can_batch = (opts_.backend == Backend::NeonA8) && (!dumper || !dumper->enabled) &&
                           packed_[0].q != nullptr && packed_[0].gate_up != nullptr &&
                           (packed_[0].down_q4 != nullptr || packed_[0].down_q6 != nullptr || packed_[0].down_q6c != nullptr);
    int idx = 0;
    int32_t last_next = -1;

    while (idx < n) {
        const int rem = n - idx;
        const int abs_pos0 = start_pos + idx;
        // Choose largest safe even batch B in [2..min(chunk_size, kMaxPrefillBatch)] without crossing Auto threshold.
        int B = 1;
        const int cfg_cap = std::min(opts_.chunk_size, kMaxPrefillBatch);
        if (can_batch && cfg_cap >= 2 && rem >= 2) {
            int max_b = std::min(rem, cfg_cap);
            max_b = std::min(max_b, sess.safe_spec_max_m(max_b));
            B = (max_b / 2) * 2;
        }
        if (B >= 2) {
            sess.ensure_kv_capacity(abs_pos0 + B, abs_pos0);
            const double te0 = timing ? now_ms() : 0.0;
            float *x_ptrs[kMaxPrefillBatch];
            for (int b = 0; b < B; ++b) {
                x_ptrs[b] = bx_[b].data();
                lookup_embed(ids[size_t(idx + b)], x_ptrs[b]);
                sess.record_token(abs_pos0 + b, ids[size_t(idx + b)]);
            }
            if (timing) timing->embed_ms += (now_ms() - te0);
            for (int l = 0; l < kNumLayers; ++l) {
                run_layer_prefill_batch(sess, l, abs_pos0, B, x_ptrs, timing);
            }
            sess.set_pos(abs_pos0 + B);
            idx += B;
            if (idx == n && compute_logits) {
                last_next = run_lm_head_single(sess, x_ptrs[B - 1], samp, timing, nullptr);
                if (samp.greedy) sess.set_last_greedy_state(last_next);
                else sess.clear_last_greedy_state();
            }
        } else {
            const int abs_pos = abs_pos0;
            sess.ensure_kv_capacity(abs_pos + 1, abs_pos);
            const double te0 = timing ? now_ms() : 0.0;
            lookup_embed(ids[size_t(idx)], sess.x.data());
            sess.record_token(abs_pos, ids[size_t(idx)]);
            if (timing) timing->embed_ms += (now_ms() - te0);
            if (dumper && dumper->enabled && idx == 0) {
                dumper->save_f32("embed_tok0", sess.x.data(), kHidden);
            }
            for (int l = 0; l < kNumLayers; ++l) {
                run_layer_single(sess, l, abs_pos, sess.x.data(), timing, dumper, idx, n);
            }
            sess.set_pos(abs_pos + 1);
            ++idx;
            if (idx == n && compute_logits) {
                last_next = run_lm_head_single(sess, sess.x.data(), samp, timing, dumper);
                if (samp.greedy) sess.set_last_greedy_state(last_next);
                else sess.clear_last_greedy_state();
            }
        }
    }

    if (timing) timing->total_ms += (now_ms() - t_total0);
    return last_next;
}

int32_t Engine::decode_step(Session &sess,
                            int32_t token_id,
                            const SamplingParams &samp,
                            StepTiming *timing) {
    const double t_total0 = timing ? now_ms() : 0.0;
    if (sess.pos() > 0 && !session_signature_compatible(sess, opts_.backend)) {
        throw std::runtime_error("decode_step called on session with incompatible backend/math signature");
    }
    sess.set_compute_signature(backend_tag(opts_.backend), kComputeMathVersion);
    const int abs_pos = sess.pos();
    if (abs_pos + 1 > sess.max_context()) {
        throw std::runtime_error("Decode exceeds max_context");
    }
    sess.ensure_kv_capacity(abs_pos + 1, abs_pos);

    const double te0 = timing ? now_ms() : 0.0;
    lookup_embed(token_id, sess.x.data());
    sess.record_token(abs_pos, token_id);
    if (timing) timing->embed_ms += (now_ms() - te0);

    for (int l = 0; l < kNumLayers; ++l) {
        run_layer_single(sess, l, abs_pos, sess.x.data(), timing, nullptr, 0, 1);
    }
    sess.set_pos(abs_pos + 1);

    int32_t next_id = run_lm_head_single(sess, sess.x.data(), samp, timing, nullptr);
    if (samp.greedy) sess.set_last_greedy_state(next_id);
    else sess.clear_last_greedy_state();

    if (timing) timing->total_ms += (now_ms() - t_total0);
    return next_id;
}

void Engine::verify_step(Session &sess,
                         const int32_t *tokens,
                         int M,
                         const SamplingParams &samp,
                         int32_t *next_out,
                         StepTiming *timing) {
    if (M <= 0 || M > 4) throw std::runtime_error("verify_step M must be 1..4");
    if (sess.pos() > 0 && !session_signature_compatible(sess, opts_.backend)) {
        throw std::runtime_error("verify_step called on session with incompatible backend/math signature");
    }
    if (M > 1 && sess.will_promote_for(sess.pos() + M)) {
        throw std::runtime_error(
            "verify_step M>1 cannot cross Auto KV promotion threshold; clamp width via sess.safe_spec_max_m(M)");
    }
    sess.set_compute_signature(backend_tag(opts_.backend), kComputeMathVersion);
    if (M == 1 || opts_.backend != Backend::NeonA8) {
        for (int m = 0; m < M; ++m) next_out[m] = decode_step(sess, tokens[m], samp, timing);
        return;
    }

    const double t_total0 = timing ? now_ms() : 0.0;
    const int abs_pos0 = sess.pos();
    if (abs_pos0 + M > sess.max_context()) {
        throw std::runtime_error("verify_step exceeds max_context");
    }
    sess.ensure_kv_capacity(abs_pos0 + M, abs_pos0);

    const double te0 = timing ? now_ms() : 0.0;
    float *x_ptrs[4] = {bx_[0].data(), bx_[1].data(), bx_[2].data(), bx_[3].data()};
    for (int m = 0; m < M; ++m) {
        lookup_embed(tokens[m], x_ptrs[m]);
        sess.record_token(abs_pos0 + m, tokens[m]);
    }
    if (timing) timing->embed_ms += (now_ms() - te0);

    for (int l = 0; l < kNumLayers; ++l) {
        run_layer_batch(sess, l, abs_pos0, M, x_ptrs, timing);
    }
    sess.set_pos(abs_pos0 + M);

    const float *const_x_ptrs[4] = {x_ptrs[0], x_ptrs[1], x_ptrs[2], x_ptrs[3]};
    run_lm_head_batch(sess, M, const_x_ptrs, samp, next_out, timing);
    if (samp.greedy) sess.set_last_greedy_state(next_out[M - 1]);
    else sess.clear_last_greedy_state();

    if (timing) timing->total_ms += (now_ms() - t_total0);
}

Engine::GenerateResult Engine::generate_from_prompt(
    Session &sess,
    const Tokenizer &tok,
    const std::vector<int32_t> &prompt_ids,
    int max_tokens,
    const SamplingParams &samp,
    int spec_lookup,
    const std::function<bool(const std::string &, int32_t)> &on_piece,
    const std::function<void(int32_t, bool)> &on_prefill_done,
    StepTiming *prefill_timing,
    StepTiming *decode_timing,
    const CheckpointDumper *dumper) {
    GenerateResult res{};
    if (prompt_ids.empty()) return res;

    // Reuse any matching KV prefix already resident in `sess` (unless checkpoint dumping or signature mismatch).
    const bool allow_reuse = (!dumper || !dumper->enabled) && session_signature_compatible(sess, opts_.backend);
    if (!allow_reuse && sess.pos() > 0) {
        sess.reset();
    }
    int common = 0;
    if (allow_reuse && sess.pos() > 0) {
        const auto &cur = sess.tokens();
        const int limit = std::min(std::min(sess.pos(), int(cur.size())), int(prompt_ids.size()));
        while (common < limit && cur[size_t(common)] == prompt_ids[size_t(common)]) {
            ++common;
        }
    }

    const double t_pf0 = now_ms();
    // Rewinding a promoted session cannot recover FP16 rows. Recompute if
    // any row below the threshold will be evaluated on the new branch.
    if (sess.kv_precision() == KvPrecision::Auto && sess.is_q8() &&
        sess.kv_q8_threshold() > 0 &&
        (common < sess.kv_q8_threshold() ||
         int(prompt_ids.size()) <= sess.kv_q8_threshold())) {
        common = 0;
    }
    int32_t next_id = -1;
    if (allow_reuse && common == int(prompt_ids.size()) && sess.pos() == common &&
        samp.greedy && sess.has_last_state()) {
        res.restored_tokens = common;
        res.exact_prefix_hit = true;
        next_id = sess.last_greedy_id();
    } else {
        if (allow_reuse && common > 0) {
            if (common == int(prompt_ids.size())) {
                // Re-evaluate final prompt token to obtain fresh next-token prediction.
                --common;
            }
            sess.set_pos(common);
            res.restored_tokens = common;
        } else {
            sess.reset();
            res.restored_tokens = 0;
        }
        std::vector<int32_t> suffix(prompt_ids.begin() + res.restored_tokens, prompt_ids.end());
        next_id = prefill(sess, suffix, samp, true, prefill_timing, dumper);
    }
    res.prefill_ms = now_ms() - t_pf0;
    res.first_next_id = next_id;
    if (on_prefill_done) on_prefill_done(next_id, res.exact_prefix_hit);

    std::vector<int32_t> history = prompt_ids;
    Utf8StreamDecoder stream(tok, true);
    LookupDraft lookup{std::max(0, std::min(spec_lookup, 3)), 3, 8};

    auto emit_token = [&](int32_t id, bool &hit_stop) -> bool {
        if (tok.is_stop_token(id)) {
            hit_stop = true;
            return false;
        }
        res.generated_ids.push_back(id);
        std::string piece = stream.push(id);
        res.text += piece;
        ++res.generated_tokens;
        if (on_piece && !piece.empty()) {
            if (!on_piece(piece, id)) {
                hit_stop = true;
                return false;
            }
        }
        return res.generated_tokens < max_tokens;
    };

    const double t_dec0 = now_ms();
    bool hit_stop = false;
    if (max_tokens > 0 && next_id >= 0) {
        bool cont = emit_token(next_id, hit_stop);
        while (cont && sess.pos() + 1 < sess.max_context()) {
            const int rem_gen = max_tokens - res.generated_tokens;
            if (samp.greedy && lookup.max_draft > 0 && rem_gen > 1) {
                int32_t draft[3];
                int n_draft = lookup.propose(history, next_id, draft);
                // Clamp draft width to:
                //   1) rem_gen - 1 (last single token always uses M=1)
                //   2) remaining context capacity
                //   3) safe_spec_max_m() so Auto FP16->Q8_0 never promotes prematurely on rejected drafts!
                int max_room = std::min(n_draft, rem_gen - 1);
                // Match the single-step limit. Reserve room for next_id
                // (not yet in KV) and the bonus output after a full match.
                max_room = std::min(max_room, sess.max_context() - sess.pos() - 2);
                max_room = std::min(max_room, sess.safe_spec_max_m(max_room + 1) - 1);
                if (max_room > 0) {
                    const int M = max_room + 1;
                    int32_t vtoks[4] = {next_id, 0, 0, 0};
                    for (int d = 0; d < max_room; ++d) vtoks[d + 1] = draft[d];
                    int32_t vout[4] = {};
                    const int base_pos = sess.pos();
                    verify_step(sess, vtoks, M, samp, vout, decode_timing);
                    res.spec_proposed += max_room;
                    ++res.spec_rounds;

                    int accepted = 0;
                    while (accepted < max_room && vout[accepted] == draft[accepted]) {
                        ++accepted;
                    }

                    // Emit accepted predictions one by one; stop immediately on EOS / callback / max_tokens
                    // and commit ONLY the actually consumed KV positions!
                    int consumed = 0;  // number of draft tokens consumed into KV beyond next_id
                    history.push_back(next_id);
                    for (int a = 0; a < accepted && cont; ++a) {
                        const int32_t tok_a = vout[a];
                        cont = emit_token(tok_a, hit_stop);
                        if (!hit_stop) {
                            history.push_back(tok_a);
                            consumed = a + 1;
                        }
                    }

                    if (hit_stop) {
                        // Rolled back to exact committed position before the stop token.
                        sess.set_pos(base_pos + 1 + consumed);
                        sess.set_last_greedy_state(vout[consumed]);
                        res.spec_accepted += consumed;
                        break;
                    }

                    // Commit KV up to base_pos + 1 + accepted and restore exact last_greedy_state = vout[accepted].
                    sess.set_pos(base_pos + 1 + accepted);
                    sess.set_last_greedy_state(vout[accepted]);
                    res.spec_accepted += accepted;

                    if (cont) {
                        next_id = vout[accepted];
                        cont = emit_token(next_id, hit_stop);
                    }
                    continue;
                }
            }

            history.push_back(next_id);
            next_id = decode_step(sess, next_id, samp, decode_timing);
            cont = emit_token(next_id, hit_stop);
        }
    }
    std::string tail = stream.flush();
    if (!tail.empty()) {
        res.text += tail;
        if (on_piece) on_piece(tail, -1);
    }
    res.decode_ms = now_ms() - t_dec0;
    return res;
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

    int k = samp.top_k > 0 ? std::min(samp.top_k, int(vocab)) : int(vocab);
    std::vector<neon::TopCandidate> cands(vocab);
    for (size_t i = 0; i < vocab; ++i) cands[i] = {int32_t(i), logits[i]};
    auto cmp = [](const neon::TopCandidate &a, const neon::TopCandidate &b) {
        return a.logit > b.logit || (a.logit == b.logit && a.id < b.id);
    };
    if (k < int(vocab)) {
        std::nth_element(cands.begin(), cands.begin() + k, cands.end(), cmp);
        cands.resize(size_t(k));
    }
    std::sort(cands.begin(), cands.end(), cmp);
    return sample_from_topk(cands, samp, rng);
}

int32_t Engine::sample_from_topk(const std::vector<neon::TopCandidate> &top,
                                 const SamplingParams &samp, std::mt19937_64 &rng) {
    if (top.empty()) return 0;
    if (samp.greedy || samp.temperature <= 0.0f) return top[0].id;
    const float max_l = top[0].logit;
    const float inv_t = 1.0f / samp.temperature;
    std::vector<float> probs(top.size());
    float sum = 0.0f;
    for (size_t i = 0; i < top.size(); ++i) {
        probs[i] = std::exp((top[i].logit - max_l) * inv_t);
        sum += probs[i];
    }
    for (float &p : probs) p /= sum;

    size_t cutoff = probs.size();
    if (samp.top_p > 0.0f && samp.top_p < 1.0f) {
        float cum = 0.0f;
        for (size_t i = 0; i < probs.size(); ++i) {
            cum += probs[i];
            if (cum >= samp.top_p) {
                cutoff = i + 1;
                break;
            }
        }
    }
    float renorm = 0.0f;
    for (size_t i = 0; i < cutoff; ++i) renorm += probs[i];
    std::uniform_real_distribution<float> dist(0.0f, renorm);
    float r = dist(rng);
    float acc = 0.0f;
    for (size_t i = 0; i < cutoff; ++i) {
        acc += probs[i];
        if (r <= acc) return top[i].id;
    }
    return top[cutoff - 1].id;
}

}  // namespace minicpm5
