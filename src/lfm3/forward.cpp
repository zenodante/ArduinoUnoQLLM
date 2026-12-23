#include "lfm3/forward.hpp"

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstring>
#include <fcntl.h>
#include <limits>
#include <numeric>
#include <stdexcept>
#include <sys/mman.h>
#include <sys/stat.h>
#include <unistd.h>

#include "kernels/scalar/lfm3_quant.hpp"

namespace lfm3 {

namespace {

inline double ms_since(std::chrono::steady_clock::time_point t0) {
    return std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count();
}

inline void rms_norm_scalar_f32(const float *x, const float *w, float *y, int n, float eps) {
    double ss = 0.0;
    for (int i = 0; i < n; ++i) ss += double(x[i]) * double(x[i]);
    const float inv = float(1.0 / std::sqrt(ss / double(n) + double(eps)));
    if (w) {
        for (int i = 0; i < n; ++i) y[i] = x[i] * inv * w[i];
    } else {
        for (int i = 0; i < n; ++i) y[i] = x[i] * inv;
    }
}

inline void apply_rope_scalar(float *vec, int n_heads, int head_dim, int rot_pairs,
                              const float *cos_t, const float *sin_t) {
    const int half = head_dim / 2;
    for (int h = 0; h < n_heads; ++h) {
        float *vh = vec + size_t(h) * size_t(head_dim);
        for (int j = 0; j < rot_pairs; ++j) {
            float x1 = vh[j];
            float x2 = vh[j + half];
            vh[j] = x1 * cos_t[j] - x2 * sin_t[j];
            vh[j + half] = x2 * cos_t[j] + x1 * sin_t[j];
        }
    }
}

inline float silu_f32(float x) {
    return x / (1.0f + std::exp(-x));
}

inline float sigmoid_f32(float x) {
    return 1.0f / (1.0f + std::exp(-x));
}

inline float apply_rep_penalty_scalar(float v, int32_t id, float rep_penalty, const uint8_t *seen_bits) {
    if (rep_penalty == 1.0f || !seen_bits) return v;
    if ((seen_bits[size_t(id) >> 3] >> (id & 7)) & 1u) {
        return (v > 0.0f) ? (v / rep_penalty) : (v * rep_penalty);
    }
    return v;
}

constexpr char kPackMagic[8] = {'L', 'F', 'M', '3', 'P', 'K', '0', '1'};
constexpr uint32_t kPackLayoutVer = 1;

struct alignas(64) PackCacheHeader {
    char magic[8];
    uint32_t layout_version;
    uint32_t endian_tag;        // 0x01020304
    uint32_t alignment;         // 64
    uint32_t head_layout;
    uint32_t fuse_shortconv;
    uint32_t ktiled_down;
    uint32_t down_row_strip;
    uint32_t down_k_tile;
    uint64_t model_fingerprint;
    uint64_t q4_count;
    uint64_t q4k_count;
    uint64_t q6k_count;
    uint64_t head_bytes;
    uint64_t q4_offset;
    uint64_t q4k_offset;
    uint64_t q6k_offset;
    uint64_t head_offset;
    uint64_t total_bytes;
};

inline uint64_t align64(uint64_t v) { return (v + 63ULL) & ~63ULL; }

}  // namespace

void CheckpointDumper::save_f32(const std::string &name, const float *data, size_t n) const {
    if (!enabled || dir.empty()) return;
    std::string path = dir + "/" + name + ".f32";
    FILE *fp = std::fopen(path.c_str(), "wb");
    if (!fp) throw std::runtime_error("failed to write checkpoint: " + path);
    std::fwrite(data, sizeof(float), n, fp);
    std::fclose(fp);
}

int LookupDraft::propose(const std::vector<int32_t> &history, int32_t last_tok, int32_t out_draft[3]) const {
    if (max_draft <= 0 || int(history.size()) < min_ngram) return 0;
    const int n_hist = int(history.size());
    const int max_n = std::min(max_ngram, n_hist);
    for (int ng = max_n; ng >= min_ngram; --ng) {
        // Match tail [history[n_hist-(ng-1)..n_hist-1], last_tok] against earlier positions in history
        for (int p = n_hist - ng; p >= 0; --p) {
            bool ok = true;
            for (int k = 0; k < ng - 1; ++k) {
                if (history[size_t(p + k)] != history[size_t(n_hist - (ng - 1) + k)]) {
                    ok = false;
                    break;
                }
            }
            if (ok && history[size_t(p + ng - 1)] == last_tok) {
                int avail = std::min(max_draft, n_hist - (p + ng));
                if (avail > 0) {
                    for (int d = 0; d < avail; ++d) out_draft[d] = history[size_t(p + ng + d)];
                    return avail;
                }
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
    if (pack_mmap_ && pack_mmap_ != MAP_FAILED) {
        munmap(const_cast<uint8_t *>(pack_mmap_), pack_mmap_bytes_);
    }
    pack_mmap_ = nullptr;
    pack_mmap_bytes_ = 0;
    if (pack_fd_ >= 0) ::close(pack_fd_);
    pack_fd_ = -1;
}

void Engine::init(const ModelView &model, const EngineOptions &opts) {
    release_mmaps();
    delete pool_;
    pool_ = nullptr;

    model_ = &model;
    opts_ = opts;
    if (opts_.threads < 1) opts_.threads = 1;
    if (opts_.chunk_size < 1) opts_.chunk_size = 1;
    if (opts_.chunk_size > kMaxBatch) opts_.chunk_size = kMaxBatch;
    if (opts_.down_row_strip <= 0 || opts_.down_row_strip > 64 ||
        (opts_.down_row_strip % 4) != 0 || (kHiddenSize % opts_.down_row_strip) != 0) {
        throw std::runtime_error("invalid down_row_strip: must be multiple of 4, <= 64, and divide 2048");
    }
    if (opts_.down_k_tile <= 0 || (opts_.down_k_tile % 256) != 0 || (kFfnSize % opts_.down_k_tile) != 0) {
        throw std::runtime_error("invalid down_k_tile: must be multiple of 256 and divide 7680");
    }

    pool_ = new ThreadPool(opts_.threads, opts_.pin_threads);

    // Pre-transpose ShortConv weights [7, 2048] -> [7][2048] for contiguous NEON channel loops
    for (int l = 0; l < kNumLayers; ++l) {
        const LayerWeights &L = model_->layers[size_t(l)];
        if (L.type == LayerType::Conv) {
            const float *src = L.shortconv_conv->f32();
            auto &dst = conv_w_t_[size_t(L.type_index)];
            dst.resize(size_t(kConvKernelSize) * kHiddenSize);
            for (int c = 0; c < kHiddenSize; ++c) {
                for (int tap = 0; tap < kConvKernelSize; ++tap) {
                    dst[size_t(tap) * kHiddenSize + size_t(c)] = src[size_t(c) * kConvKernelSize + size_t(tap)];
                }
            }
        }
    }

    // Allocate batch scratch buffers once (zero hot-path heap allocs)
    for (int b = 0; b < kMaxBatch; ++b) {
        a8_h_[b].resize(kHiddenSize / 32);
        a8_op_[b].resize(kHiddenSize / 32);
        a8_ffn_[b].resize(kFfnSize / 32);
        a8p_h_[b].resize(kHiddenSize / 64);
        a8p_op_[b].resize(kHiddenSize / 64);
        a8p_ffn_[b].resize(kFfnSize / 64);
        a8k_h_[b].resize(kHiddenSize / 32);
        a8k_op_[b].resize(kHiddenSize / 32);
        a8k_ffn_[b].resize(kFfnSize / 32);
        a82_h_[b].resize(kHiddenSize / 64);
        a82_op_[b].resize(kHiddenSize / 64);
        a82_ffn_[b].resize(kFfnSize / 64);

        bx_[b].resize(kHiddenSize);
        bu_[b].resize(kHiddenSize);
        bbcx_[b].resize(3 * kHiddenSize);
        bcy_[b].resize(kHiddenSize);
        bq_[b].resize(kNumQHeads * kHeadDim);
        bk_[b].resize(kNumKvHeads * kHeadDim);
        bv_[b].resize(kNumKvHeads * kHeadDim);
        bg_[b].resize(kNumQHeads);
        battn_[b].resize(kNumQHeads * kHeadDim);
        bop_[b].resize(kHiddenSize);
        bffn_[b].resize(kHiddenSize);
    }
    for (int g4 = 0; g4 < kMaxBatch / 4; ++g4) {
        a8x4_h_[g4].resize(kHiddenSize / 32);
        a8x4_op_[g4].resize(kHiddenSize / 32);
        a8x4_ffn_[g4].resize(kFfnSize / 32);
    }
    ba_chunk_.resize(size_t(kMaxBatch) * kHiddenSize);
    seen_bitset_.assign((kVocabSize + 7) / 8, 0);

    // Resolve active LM head layout
    active_head_layout_ = opts_.head_layout;
    if (active_head_layout_ == HeadLayout::Auto) {
        active_head_layout_ = model_->is_q4_0_model() ? HeadLayout::PackedQ6_8 : HeadLayout::PackedQ6K8;
    }

    auto t0 = std::chrono::steady_clock::now();
    if (opts_.backend == Backend::NeonA8) {
        prepare_packed_weights();
    } else {
        q4_ram_.clear(); q4k_ram_.clear(); q6k_ram_.clear();
        head_q6_8_.clear(); head_q6k8_.clear(); head_q6k6_.clear();
        packed_bytes_ = 0;
    }
    init_pack_ms_ = ms_since(t0);
}

void Engine::prepare_packed_weights() {
    // Count panels needed for Q4_0, Q4_K, Q6_K body matrices
    auto panels_for = [](const TensorView *t) -> size_t {
        return size_t(t->ne[1] / 4) * size_t(t->ne[0] / 256);
    };

    size_t n_q4 = 0, n_q4k = 0, n_q6k = 0;
    for (int l = 0; l < kNumLayers; ++l) {
        const auto &L = model_->layers[size_t(l)];
        auto add_t = [&](const TensorView *t) {
            if (t->type == GgufType::Q4_0) n_q4 += panels_for(t);
            else if (t->type == GgufType::Q4_K) n_q4k += panels_for(t);
            else if (t->type == GgufType::Q6_K) n_q6k += panels_for(t);
        };
        if (L.type == LayerType::Conv) {
            add_t(L.shortconv_in_proj);
            if (opts_.fuse_shortconv && L.shortconv_in_proj->type == GgufType::Q4_0) {
                // Keep both standard (for prefill batch) or just interleaved for M=1?
                // Actually: standard + interleaved costs 13 * 7.5 MB = 97 MB.
                // To stay tightly within 4 GB UNO Q RAM budget, only allocate interleaved when fuse_shortconv
                // AND use it for M=1, while M>=2/prefill unpacks or we keep standard ONLY if not fused!
                // Better yet: we can use interleaved for BOTH M=1 and prefill, or keep only ONE copy!
                // Wait: let's keep standard for prefill + interleaved only if fuse_shortconv -> actually
                // we can easily run M>=2 on interleaved too, so ZERO extra RAM!
            }
            add_t(L.shortconv_out_proj);
        } else {
            add_t(L.attn_q);
            add_t(L.attn_k);
            add_t(L.attn_v);
            add_t(L.attn_output);
            add_t(L.attn_gate);
        }
        add_t(L.ffn_gate);
        add_t(L.ffn_up);
        add_t(L.ffn_down);
    }

    const size_t head_panels = panels_for(model_->token_embd);
    size_t head_bytes = 0;
    if (active_head_layout_ == HeadLayout::PackedQ6_8) head_bytes = head_panels * sizeof(neon::PackedQ6_8);
    else if (active_head_layout_ == HeadLayout::PackedQ6K8) head_bytes = head_panels * sizeof(neon::PackedQ6K8);
    else if (active_head_layout_ == HeadLayout::PackedQ6K6) head_bytes = head_panels * sizeof(neon::PackedQ6K6);

    const uint64_t q4_off = align64(sizeof(PackCacheHeader));
    const uint64_t q4k_off = align64(q4_off + uint64_t(n_q4) * sizeof(neon::PackedQ4Super8));
    const uint64_t q6k_off = align64(q4k_off + uint64_t(n_q4k) * sizeof(neon::PackedQ4K4));
    const uint64_t head_off = align64(q6k_off + uint64_t(n_q6k) * sizeof(neon::PackedQ6K8));
    const uint64_t total_file_bytes = align64(head_off + uint64_t(head_bytes));

    auto bind_pointers = [&](const neon::PackedQ4Super8 *q4_base,
                             const neon::PackedQ4K4 *q4k_base,
                             const neon::PackedQ6K8 *q6k_base) {
        size_t o4 = 0, o4k = 0, o6k = 0;
        for (int l = 0; l < kNumLayers; ++l) {
            const auto &L = model_->layers[size_t(l)];
            auto &P = packed_[size_t(l)];
            P = PackedLayer{};
            if (L.type == LayerType::Conv) {
                if (L.shortconv_in_proj->type == GgufType::Q4_0) {
                    if (opts_.fuse_shortconv) P.q4_bcx_interleaved = q4_base + o4;
                    else P.q4_in_proj = q4_base + o4;
                    o4 += panels_for(L.shortconv_in_proj);
                } else if (L.shortconv_in_proj->type == GgufType::Q4_K) {
                    P.q4k_in_proj = q4k_base + o4k;
                    o4k += panels_for(L.shortconv_in_proj);
                }
                if (L.shortconv_out_proj->type == GgufType::Q4_0) {
                    P.q4_out_proj = q4_base + o4;
                    o4 += panels_for(L.shortconv_out_proj);
                } else if (L.shortconv_out_proj->type == GgufType::Q4_K) {
                    P.q4k_out_proj = q4k_base + o4k;
                    o4k += panels_for(L.shortconv_out_proj);
                }
            } else {
                auto bind_mat = [&](const TensorView *t, const neon::PackedQ4Super8 *&p4,
                                    const neon::PackedQ4K4 *&p4k, const neon::PackedQ6K8 **p6k) {
                    if (t->type == GgufType::Q4_0) { p4 = q4_base + o4; o4 += panels_for(t); }
                    else if (t->type == GgufType::Q4_K) { p4k = q4k_base + o4k; o4k += panels_for(t); }
                    else if (t->type == GgufType::Q6_K && p6k) { *p6k = q6k_base + o6k; o6k += panels_for(t); }
                };
                bind_mat(L.attn_q, P.q4_q, P.q4k_q, nullptr);
                bind_mat(L.attn_k, P.q4_k, P.q4k_k, nullptr);
                bind_mat(L.attn_v, P.q4_v, P.q4k_v, &P.q6k_v);
                bind_mat(L.attn_output, P.q4_o, P.q4k_o, nullptr);
                bind_mat(L.attn_gate, P.q4_gate, P.q4k_gate, nullptr);
            }
            if (L.ffn_gate->type == GgufType::Q4_0 && L.ffn_up->type == GgufType::Q4_0) {
                P.q4_ffn_gu = q4_base + o4;
                o4 += panels_for(L.ffn_gate) + panels_for(L.ffn_up);
            } else if (L.ffn_gate->type == GgufType::Q4_K && L.ffn_up->type == GgufType::Q4_K) {
                P.q4k_ffn_gu = q4k_base + o4k;
                o4k += panels_for(L.ffn_gate) + panels_for(L.ffn_up);
            }
            if (L.ffn_down->type == GgufType::Q4_0) {
                P.q4_ffn_down = q4_base + o4;
                o4 += panels_for(L.ffn_down);
            } else if (L.ffn_down->type == GgufType::Q4_K) {
                P.q4k_ffn_down = q4k_base + o4k;
                o4k += panels_for(L.ffn_down);
            } else if (L.ffn_down->type == GgufType::Q6_K) {
                P.q6k_ffn_down = q6k_base + o6k;
                o6k += panels_for(L.ffn_down);
            }
        }
    };

    // Try loading pre-packed sidecar cache if configured
    if (!opts_.pack_cache_path.empty()) {
        int fd = ::open(opts_.pack_cache_path.c_str(), O_RDONLY);
        if (fd >= 0) {
            struct stat st{};
            if (fstat(fd, &st) == 0 && uint64_t(st.st_size) == total_file_bytes) {
                PackCacheHeader hdr{};
                if (::pread(fd, &hdr, sizeof(hdr), 0) == ssize_t(sizeof(hdr)) &&
                    std::memcmp(hdr.magic, kPackMagic, 8) == 0 &&
                    hdr.layout_version == kPackLayoutVer &&
                    hdr.endian_tag == 0x01020304u &&
                    hdr.alignment == 64u &&
                    hdr.head_layout == uint32_t(active_head_layout_) &&
                    hdr.fuse_shortconv == (opts_.fuse_shortconv ? 1u : 0u) &&
                    hdr.ktiled_down == (opts_.ktiled_down ? 1u : 0u) &&
                    hdr.down_row_strip == uint32_t(opts_.down_row_strip) &&
                    hdr.down_k_tile == uint32_t(opts_.down_k_tile) &&
                    hdr.model_fingerprint == model_->fingerprint() &&
                    hdr.total_bytes == total_file_bytes) {
                    void *m = mmap(nullptr, size_t(total_file_bytes), PROT_READ, MAP_PRIVATE, fd, 0);
                    if (m != MAP_FAILED) {
                        pack_fd_ = fd;
                        pack_mmap_ = static_cast<const uint8_t *>(m);
                        pack_mmap_bytes_ = size_t(total_file_bytes);
                        packed_bytes_ = size_t(total_file_bytes);
                        bind_pointers(
                            reinterpret_cast<const neon::PackedQ4Super8 *>(pack_mmap_ + q4_off),
                            reinterpret_cast<const neon::PackedQ4K4 *>(pack_mmap_ + q4k_off),
                            reinterpret_cast<const neon::PackedQ6K8 *>(pack_mmap_ + q6k_off));
                        return;
                    }
                }
            }
            ::close(fd);
        }
    }

    // Pack in RAM
    q4_ram_.resize(n_q4);
    q4k_ram_.resize(n_q4k);
    q6k_ram_.resize(n_q6k);

    size_t o4 = 0, o4k = 0, o6k = 0;
    for (int l = 0; l < kNumLayers; ++l) {
        const auto &L = model_->layers[size_t(l)];
        auto pack_std = [&](const TensorView *t) {
            if (t->type == GgufType::Q4_0) {
                neon::pack_q4_super8(*t, q4_ram_.data() + o4, *pool_);
                o4 += panels_for(t);
            } else if (t->type == GgufType::Q4_K) {
                neon::pack_q4k4(*t, q4k_ram_.data() + o4k, *pool_);
                o4k += panels_for(t);
            } else if (t->type == GgufType::Q6_K) {
                neon::pack_q6k8(*t, q6k_ram_.data() + o6k, *pool_);
                o6k += panels_for(t);
            }
        };

        if (L.type == LayerType::Conv) {
            if (L.shortconv_in_proj->type == GgufType::Q4_0 && opts_.fuse_shortconv) {
                neon::pack_q4_super8_bcx_interleaved(*L.shortconv_in_proj, q4_ram_.data() + o4, *pool_);
                o4 += panels_for(L.shortconv_in_proj);
            } else {
                pack_std(L.shortconv_in_proj);
            }
            pack_std(L.shortconv_out_proj);
        } else {
            pack_std(L.attn_q);
            pack_std(L.attn_k);
            pack_std(L.attn_v);
            pack_std(L.attn_output);
            pack_std(L.attn_gate);
        }

        if (L.ffn_gate->type == GgufType::Q4_0 && L.ffn_up->type == GgufType::Q4_0) {
            neon::pack_q4_super8_gate_up(*L.ffn_gate, *L.ffn_up, q4_ram_.data() + o4, *pool_);
            o4 += panels_for(L.ffn_gate) + panels_for(L.ffn_up);
        } else if (L.ffn_gate->type == GgufType::Q4_K && L.ffn_up->type == GgufType::Q4_K) {
            neon::pack_q4k4_gate_up(*L.ffn_gate, *L.ffn_up, q4k_ram_.data() + o4k, *pool_);
            o4k += panels_for(L.ffn_gate) + panels_for(L.ffn_up);
        }

        if (L.ffn_down->type == GgufType::Q4_0 && opts_.ktiled_down) {
            neon::pack_q4_super8_down_ktiled(*L.ffn_down, opts_.down_row_strip, opts_.down_k_tile,
                                             q4_ram_.data() + o4, *pool_);
            o4 += panels_for(L.ffn_down);
        } else {
            pack_std(L.ffn_down);
        }
    }

    head_q6_8_.clear(); head_q6k8_.clear(); head_q6k6_.clear();
    if (active_head_layout_ == HeadLayout::PackedQ6_8) {
        head_q6_8_.resize(head_panels);
        neon::pack_q6_8(*model_->token_embd, head_q6_8_.data(), *pool_);
    } else if (active_head_layout_ == HeadLayout::PackedQ6K8) {
        head_q6k8_.resize(head_panels);
        neon::pack_q6k8(*model_->token_embd, head_q6k8_.data(), *pool_);
    } else if (active_head_layout_ == HeadLayout::PackedQ6K6) {
        head_q6k6_.resize(head_panels);
        neon::pack_q6k6(*model_->token_embd, head_q6k6_.data(), *pool_);
    }

    packed_bytes_ = n_q4 * sizeof(neon::PackedQ4Super8) +
                    n_q4k * sizeof(neon::PackedQ4K4) +
                    n_q6k * sizeof(neon::PackedQ6K8) + head_bytes;

    bind_pointers(q4_ram_.data(), q4k_ram_.data(), q6k_ram_.data());

    // Atomic sidecar write if requested (LFM3_PLAN.md 5.2 D)
    if (!opts_.pack_cache_path.empty()) {
        std::string tmp = opts_.pack_cache_path + ".tmp";
        FILE *fp = std::fopen(tmp.c_str(), "wb");
        if (fp) {
            PackCacheHeader hdr{};
            std::memcpy(hdr.magic, kPackMagic, 8);
            hdr.layout_version = kPackLayoutVer;
            hdr.endian_tag = 0x01020304u;
            hdr.alignment = 64u;
            hdr.head_layout = uint32_t(active_head_layout_);
            hdr.fuse_shortconv = opts_.fuse_shortconv ? 1u : 0u;
            hdr.ktiled_down = opts_.ktiled_down ? 1u : 0u;
            hdr.down_row_strip = uint32_t(opts_.down_row_strip);
            hdr.down_k_tile = uint32_t(opts_.down_k_tile);
            hdr.model_fingerprint = model_->fingerprint();
            hdr.q4_count = n_q4;
            hdr.q4k_count = n_q4k;
            hdr.q6k_count = n_q6k;
            hdr.head_bytes = head_bytes;
            hdr.q4_offset = q4_off;
            hdr.q4k_offset = q4k_off;
            hdr.q6k_offset = q6k_off;
            hdr.head_offset = head_off;
            hdr.total_bytes = total_file_bytes;

            auto pad_to = [&](uint64_t target) {
                long cur = std::ftell(fp);
                if (cur >= 0 && uint64_t(cur) < target) {
                    static const uint8_t z[64]{};
                    uint64_t rem = target - uint64_t(cur);
                    while (rem > 0) {
                        size_t chunk = size_t(std::min<uint64_t>(rem, 64));
                        std::fwrite(z, 1, chunk, fp);
                        rem -= chunk;
                    }
                }
            };

            std::fwrite(&hdr, 1, sizeof(hdr), fp);
            pad_to(q4_off);
            if (!q4_ram_.empty()) std::fwrite(q4_ram_.data(), sizeof(neon::PackedQ4Super8), q4_ram_.size(), fp);
            pad_to(q4k_off);
            if (!q4k_ram_.empty()) std::fwrite(q4k_ram_.data(), sizeof(neon::PackedQ4K4), q4k_ram_.size(), fp);
            pad_to(q6k_off);
            if (!q6k_ram_.empty()) std::fwrite(q6k_ram_.data(), sizeof(neon::PackedQ6K8), q6k_ram_.size(), fp);
            pad_to(head_off);
            if (!head_q6_8_.empty()) std::fwrite(head_q6_8_.data(), sizeof(neon::PackedQ6_8), head_q6_8_.size(), fp);
            else if (!head_q6k8_.empty()) std::fwrite(head_q6k8_.data(), sizeof(neon::PackedQ6K8), head_q6k8_.size(), fp);
            else if (!head_q6k6_.empty()) std::fwrite(head_q6k6_.data(), sizeof(neon::PackedQ6K6), head_q6k6_.size(), fp);
            pad_to(total_file_bytes);
            bool ok = (std::fflush(fp) == 0);
            std::fclose(fp);
            if (ok && std::rename(tmp.c_str(), opts_.pack_cache_path.c_str()) == 0) {
                // Re-open via mmap and release RAM copies to save RSS!
                int fd = ::open(opts_.pack_cache_path.c_str(), O_RDONLY);
                if (fd >= 0) {
                    void *m = mmap(nullptr, size_t(total_file_bytes), PROT_READ, MAP_PRIVATE, fd, 0);
                    if (m != MAP_FAILED) {
                        pack_fd_ = fd;
                        pack_mmap_ = static_cast<const uint8_t *>(m);
                        pack_mmap_bytes_ = size_t(total_file_bytes);
                        q4_ram_.clear(); q4_ram_.shrink_to_fit();
                        q4k_ram_.clear(); q4k_ram_.shrink_to_fit();
                        q6k_ram_.clear(); q6k_ram_.shrink_to_fit();
                        head_q6_8_.clear(); head_q6_8_.shrink_to_fit();
                        head_q6k8_.clear(); head_q6k8_.shrink_to_fit();
                        head_q6k6_.clear(); head_q6k6_.shrink_to_fit();
                        bind_pointers(
                            reinterpret_cast<const neon::PackedQ4Super8 *>(pack_mmap_ + q4_off),
                            reinterpret_cast<const neon::PackedQ4K4 *>(pack_mmap_ + q4k_off),
                            reinterpret_cast<const neon::PackedQ6K8 *>(pack_mmap_ + q6k_off));
                    } else {
                        ::close(fd);
                    }
                }
            } else {
                std::remove(tmp.c_str());
            }
        }
    }
}

uint64_t Engine::warm_weights() const {
    uint64_t acc = 0;
    if (pack_mmap_) {
        madvise(const_cast<uint8_t *>(pack_mmap_), pack_mmap_bytes_, MADV_WILLNEED);
        for (size_t off = 0; off < pack_mmap_bytes_; off += 4096) acc += pack_mmap_[off];
        return acc;
    }
    return model_->warm_hot_weights();
}

void Engine::lookup_embed(int32_t token_id, float *x_out) const {
    if (token_id < 0 || token_id >= kVocabSize) {
        std::memset(x_out, 0, kHiddenSize * sizeof(float));
        return;
    }
    // Extract directly from packed tied LM head when resident (avoids keeping 2 hot copies!)
    if (opts_.backend == Backend::NeonA8) {
        if (pack_mmap_) {
            const auto *hdr = reinterpret_cast<const PackCacheHeader *>(pack_mmap_);
            if (active_head_layout_ == HeadLayout::PackedQ6_8) {
                neon::extract_embed_q6_8(reinterpret_cast<const neon::PackedQ6_8 *>(pack_mmap_ + hdr->head_offset),
                                         kHiddenSize, token_id, x_out);
                return;
            }
            if (active_head_layout_ == HeadLayout::PackedQ6K8) {
                neon::extract_embed_q6k8(reinterpret_cast<const neon::PackedQ6K8 *>(pack_mmap_ + hdr->head_offset),
                                         kHiddenSize, token_id, x_out);
                return;
            }
            if (active_head_layout_ == HeadLayout::PackedQ6K6) {
                neon::extract_embed_q6k6(reinterpret_cast<const neon::PackedQ6K6 *>(pack_mmap_ + hdr->head_offset),
                                         kHiddenSize, token_id, x_out);
                return;
            }
        } else {
            if (!head_q6_8_.empty()) {
                neon::extract_embed_q6_8(head_q6_8_.data(), kHiddenSize, token_id, x_out);
                return;
            }
            if (!head_q6k8_.empty()) {
                neon::extract_embed_q6k8(head_q6k8_.data(), kHiddenSize, token_id, x_out);
                return;
            }
            if (!head_q6k6_.empty()) {
                neon::extract_embed_q6k6(head_q6k6_.data(), kHiddenSize, token_id, x_out);
                return;
            }
        }
    }
    // Fallback: raw GGUF dequantization
    const TensorView &E = *model_->token_embd;
    const uint8_t *rp = E.row_ptr(size_t(token_id));
    if (E.type == GgufType::Q6_K) scalar::dequant_q6_k_row(rp, x_out, kHiddenSize);
    else if (E.type == GgufType::Q4_0) scalar::dequant_q4_0_row(rp, x_out, kHiddenSize);
    else if (E.type == GgufType::Q4_K) scalar::dequant_q4_k_row(rp, x_out, kHiddenSize);
    else if (E.type == GgufType::F16) scalar::dequant_f16_row(rp, x_out, kHiddenSize);
    else std::memcpy(x_out, rp, kHiddenSize * sizeof(float));
}

void Engine::build_seen_bitset(const Session &sess, int extra_count, const int32_t *extra_ids) {
    std::memset(seen_bitset_.data(), 0, seen_bitset_.size());
    for (int32_t id : sess.tokens()) {
        if (id >= 0 && id < kVocabSize) seen_bitset_[size_t(id) >> 3] |= uint8_t(1u << (id & 7));
    }
    for (int i = 0; i < extra_count; ++i) {
        int32_t id = extra_ids[i];
        if (id >= 0 && id < kVocabSize) seen_bitset_[size_t(id) >> 3] |= uint8_t(1u << (id & 7));
    }
}

void Engine::matvec_scalar_f32(const TensorView &W, const float *x, float *y) const {
    const int rows = int(W.ne[1]);
    const size_t k = size_t(W.ne[0]);
    pool_->parallel_for([&](int tid, int nt) {
        const int r0 = rows * tid / nt;
        const int r1 = rows * (tid + 1) / nt;
        for (int r = r0; r < r1; ++r) {
            const uint8_t *rp = W.row_ptr(size_t(r));
            if (W.type == GgufType::Q4_0) y[r] = scalar::dot_q4_0_f32(rp, x, k);
            else if (W.type == GgufType::Q4_K) y[r] = scalar::dot_q4_k_f32(rp, x, k);
            else if (W.type == GgufType::Q6_K) y[r] = scalar::dot_q6_k_f32(rp, x, k);
            else if (W.type == GgufType::F16) y[r] = scalar::dot_f16_f32(rp, x, k);
            else y[r] = scalar::dot_f32_f32(reinterpret_cast<const float *>(rp), x, k);
        }
    });
}

void Engine::run_layer_scalar_single(Session &sess, int l, int abs_pos, bool staged, int stage_m,
                                     float *x, StepTiming *timing,
                                     const CheckpointDumper *dumper, int seq_idx, int seq_len) {
    const LayerWeights &L = model_->layers[size_t(l)];
    const float eps = model_->meta().rms_norm_eps;
    const bool dump_this = dumper && dumper->enabled && (seq_idx == seq_len - 1);

    auto t_step = std::chrono::steady_clock::now();
    rms_norm_scalar_f32(x, L.attn_norm->f32(), sess.u.data(), kHiddenSize, eps);

    if (L.type == LayerType::Conv) {
        auto t0 = std::chrono::steady_clock::now();
        matvec_scalar_f32(*L.shortconv_in_proj, sess.u.data(), sess.bcx.data());
        if (timing) timing->conv_proj_ms += ms_since(t0);

        const float *B = sess.bcx.data();
        const float *C = sess.bcx.data() + kHiddenSize;
        const float *X = sess.bcx.data() + 2 * kHiddenSize;
        const float *w_t = conv_w_t_[size_t(L.type_index)].data();
        const float *h_ptrs[6];
        for (int j = 0; j < 6; ++j) {
            h_ptrs[j] = sess.read_conv_hist(L.type_index, abs_pos - 6 + j, staged);
        }

        std::vector<float> a_cur(kHiddenSize);
        std::vector<float> s_cur(kHiddenSize);
        for (int c = 0; c < kHiddenSize; ++c) {
            float a = B[c] * X[c];
            a_cur[c] = a;
            float s = w_t[6 * kHiddenSize + c] * a;
            for (int j = 0; j < 6; ++j) {
                if (h_ptrs[j]) s += w_t[j * kHiddenSize + c] * h_ptrs[j][c];
            }
            s_cur[c] = s;
            sess.conv_y[size_t(c)] = C[c] * s;
        }
        if (staged) sess.write_conv_staged(L.type_index, stage_m, a_cur.data());
        else sess.write_conv_committed(L.type_index, abs_pos, a_cur.data());

        t0 = std::chrono::steady_clock::now();
        matvec_scalar_f32(*L.shortconv_out_proj, sess.conv_y.data(), sess.op_out.data());
        if (timing) timing->conv_proj_ms += ms_since(t0);

        if (dump_this && (l == 0 || l == 23)) {
            dumper->save_f32("l" + std::to_string(l) + "_bcx_last", sess.bcx.data(), 3 * kHiddenSize);
            dumper->save_f32("l" + std::to_string(l) + "_conv_s_last", s_cur.data(), kHiddenSize);
            dumper->save_f32("l" + std::to_string(l) + "_op_last", sess.op_out.data(), kHiddenSize);
        }
    } else {
        const bool is_swa = (L.type == LayerType::SlidingAttention);
        auto t0 = std::chrono::steady_clock::now();
        matvec_scalar_f32(*L.attn_q, sess.u.data(), sess.q.data());
        matvec_scalar_f32(*L.attn_k, sess.u.data(), sess.k.data());
        matvec_scalar_f32(*L.attn_v, sess.u.data(), sess.v.data());
        matvec_scalar_f32(*L.attn_gate, sess.u.data(), sess.gate.data());
        if (timing) timing->attn_proj_ms += ms_since(t0);

        for (int h = 0; h < kNumQHeads; ++h) {
            rms_norm_scalar_f32(sess.q.data() + h * kHeadDim, L.attn_q_norm->f32(),
                                sess.q.data() + h * kHeadDim, kHeadDim, eps);
        }
        for (int h = 0; h < kNumKvHeads; ++h) {
            rms_norm_scalar_f32(sess.k.data() + h * kHeadDim, L.attn_k_norm->f32(),
                                sess.k.data() + h * kHeadDim, kHeadDim, eps);
        }
        if (dump_this && (l == 2 || l == 4)) {
            dumper->save_f32("l" + std::to_string(l) + "_q_prerope_last", sess.q.data(), kNumQHeads * kHeadDim);
            dumper->save_f32("l" + std::to_string(l) + "_k_prerope_last", sess.k.data(), kNumKvHeads * kHeadDim);
        }

        if (is_swa) {
            const float *c = sess.rope_swa_cos(abs_pos);
            const float *s = sess.rope_swa_sin(abs_pos);
            apply_rope_scalar(sess.q.data(), kNumQHeads, kHeadDim, 64, c, s);
            apply_rope_scalar(sess.k.data(), kNumKvHeads, kHeadDim, 64, c, s);
            if (staged) sess.write_swa_kv_staged(L.type_index, stage_m, sess.k.data(), sess.v.data());
            else sess.write_swa_kv_committed(L.type_index, abs_pos, sess.k.data(), sess.v.data());
        } else {
            const float *c = sess.rope_global_cos(abs_pos);
            const float *s = sess.rope_global_sin(abs_pos);
            apply_rope_scalar(sess.q.data(), kNumQHeads, kHeadDim, 32, c, s);
            apply_rope_scalar(sess.k.data(), kNumKvHeads, kHeadDim, 32, c, s);
            if (staged) sess.write_global_kv_staged(L.type_index, stage_m, sess.k.data(), sess.v.data());
            else sess.write_global_kv_committed(L.type_index, abs_pos, sess.k.data(), sess.v.data());
        }

        if (dump_this && (l == 2 || l == 4)) {
            dumper->save_f32("l" + std::to_string(l) + "_q_postrope_last", sess.q.data(), kNumQHeads * kHeadDim);
            dumper->save_f32("l" + std::to_string(l) + "_k_postrope_last", sess.k.data(), kNumKvHeads * kHeadDim);
        }

        const int lo = is_swa ? std::max(0, abs_pos - (kSlidingWindow - 1)) : 0;
        const int len = abs_pos - lo + 1;
        const float scale = 1.0f / std::sqrt(float(kHeadDim));
        std::vector<float> scores(static_cast<size_t>(len));
        float ktmp[kNumKvHeads * kHeadDim];
        float vtmp[kNumKvHeads * kHeadDim];

        float gsig[16];
        for (int h = 0; h < kNumQHeads; ++h) gsig[h] = sigmoid_f32(sess.gate[size_t(h)]);

        std::chrono::steady_clock::time_point tgqa;
        if (timing) tgqa = std::chrono::steady_clock::now();
        for (int h = 0; h < kNumQHeads; ++h) {
            const int kvh = h / kGqaGroup;
            const float *qh = sess.q.data() + size_t(h) * kHeadDim;
            float mx = -std::numeric_limits<float>::infinity();
            for (int i = 0; i < len; ++i) {
                const float *kr = is_swa ? sess.read_swa_k_f32(L.type_index, lo + i, ktmp, staged)
                                         : sess.read_global_k_f32(L.type_index, lo + i, ktmp, staged);
                float dot = scalar::dot_f32_f32(qh, kr + size_t(kvh) * kHeadDim, kHeadDim) * scale;
                scores[size_t(i)] = dot;
                if (dot > mx) mx = dot;
            }
            float se = 0.0f;
            for (int i = 0; i < len; ++i) {
                scores[size_t(i)] = std::exp(scores[size_t(i)] - mx);
                se += scores[size_t(i)];
            }
            float *oh = sess.attn_out.data() + size_t(h) * kHeadDim;
            std::memset(oh, 0, kHeadDim * sizeof(float));
            const float mult = gsig[h] / se;
            for (int i = 0; i < len; ++i) {
                const float *vr = is_swa ? sess.read_swa_v_f32(L.type_index, lo + i, vtmp, staged)
                                         : sess.read_global_v_f32(L.type_index, lo + i, vtmp, staged);
                const float w = scores[size_t(i)] * mult;
                const float *vh = vr + size_t(kvh) * kHeadDim;
                for (int d = 0; d < kHeadDim; ++d) oh[d] += w * vh[d];
            }
        }
        if (timing) timing->gqa_ms += ms_since(tgqa);

        if (timing) t0 = std::chrono::steady_clock::now();
        matvec_scalar_f32(*L.attn_output, sess.attn_out.data(), sess.op_out.data());
        if (timing) timing->attn_proj_ms += ms_since(t0);

        if (dump_this && (l == 2 || l == 4)) {
            dumper->save_f32("l" + std::to_string(l) + "_gate_last", gsig, kNumQHeads);
            dumper->save_f32("l" + std::to_string(l) + "_op_last", sess.op_out.data(), kHiddenSize);
        }
    }

    // Sandwich norm 1: r = x + RMSNorm(op_out, post_attention_norm)
    rms_norm_scalar_f32(sess.op_out.data(), L.post_attention_norm->f32(), sess.op_out.data(), kHiddenSize, eps);
    for (int i = 0; i < kHiddenSize; ++i) x[i] += sess.op_out[size_t(i)];

    // FFN: v = RMSNorm(r, ffn_norm); z = W_down(SiLU(W_gate v) * W_up v); y = r + RMSNorm(z, post_ffw_norm)
    rms_norm_scalar_f32(x, L.ffn_norm->f32(), sess.u.data(), kHiddenSize, eps);
    std::chrono::steady_clock::time_point tf;
    if (timing) tf = std::chrono::steady_clock::now();
    matvec_scalar_f32(*L.ffn_gate, sess.u.data(), sess.ffn_gate.data());
    matvec_scalar_f32(*L.ffn_up, sess.u.data(), sess.ffn_up.data());
    for (int i = 0; i < kFfnSize; ++i) sess.ffn_gate[size_t(i)] = silu_f32(sess.ffn_gate[size_t(i)]) * sess.ffn_up[size_t(i)];
    double gu_ms = 0.0;
    if (timing) { gu_ms = ms_since(tf); tf = std::chrono::steady_clock::now(); }
    matvec_scalar_f32(*L.ffn_down, sess.ffn_gate.data(), sess.ffn_out.data());
    if (timing) {
        const double dn_ms = ms_since(tf);
        timing->ffn_gu_ms += gu_ms;
        timing->ffn_down_ms += dn_ms;
        timing->ffn_ms += gu_ms + dn_ms;
    }

    rms_norm_scalar_f32(sess.ffn_out.data(), L.post_ffw_norm->f32(), sess.ffn_out.data(), kHiddenSize, eps);
    for (int i = 0; i < kHiddenSize; ++i) x[i] += sess.ffn_out[size_t(i)];

    if (dump_this) {
        dumper->save_f32("l" + std::to_string(l) + "_out_last", x, kHiddenSize);
    }
    (void)t_step;
}

void Engine::run_layer_neon_single(Session &sess, int l, int abs_pos, bool staged, int stage_m,
                                   float *x, StepTiming *timing,
                                   const CheckpointDumper *dumper, int seq_idx, int seq_len) {
    const LayerWeights &L = model_->layers[size_t(l)];
    const PackedLayer &P = packed_[size_t(l)];
    const float eps = model_->meta().rms_norm_eps;
    const bool dump_this = dumper && dumper->enabled && (seq_idx == seq_len - 1);

    neon::rms_norm_f32(x, L.attn_norm->f32(), sess.u.data(), kHiddenSize, eps);

    if (L.type == LayerType::Conv) {
        const float *w_t = conv_w_t_[size_t(L.type_index)].data();
        const float *h_ptrs[6];
        for (int j = 0; j < 6; ++j) h_ptrs[j] = sess.read_conv_hist(L.type_index, abs_pos - 6 + j, staged);

        if (P.q4_bcx_interleaved && P.q4_out_proj && !dump_this) {
            neon::quantize_a8_pair(sess.u.data(), a8p_h_[0].data(), kHiddenSize);
            float a_cur[kHiddenSize];
            std::chrono::steady_clock::time_point t0;
            if (timing) t0 = std::chrono::steady_clock::now();
            neon::shortconv_fused_q4_super8_pair_m1(P.q4_bcx_interleaved, w_t, h_ptrs,
                                                    a8p_h_[0].data(), a_cur, a8p_op_[0].data(), *pool_);
            if (staged) sess.write_conv_staged(L.type_index, stage_m, a_cur);
            else sess.write_conv_committed(L.type_index, abs_pos, a_cur);
            neon::matvec_q4_super8_pair_m1(P.q4_out_proj, kHiddenSize, kHiddenSize,
                                           a8p_op_[0].data(), sess.op_out.data(), *pool_);
            if (timing) timing->conv_proj_ms += ms_since(t0);
        } else {
            std::chrono::steady_clock::time_point t0;
            if (timing) t0 = std::chrono::steady_clock::now();
            if (P.q4_in_proj) {
                neon::quantize_a8_pair(sess.u.data(), a8p_h_[0].data(), kHiddenSize);
                neon::matvec_q4_super8_pair_m1(P.q4_in_proj, 3 * kHiddenSize, kHiddenSize,
                                               a8p_h_[0].data(), sess.bcx.data(), *pool_);
            } else if (P.q4_bcx_interleaved) {
                // Dump mode with interleaved weights: fallback to raw Q4_0 A8 for clean B/C/X export
                neon::quantize_a8(sess.u.data(), a8_h_[0].data(), kHiddenSize);
                neon::matvec_q4_raw_a8_m1(*L.shortconv_in_proj, a8_h_[0].data(), sess.bcx.data(), *pool_);
            } else {
                neon::quantize_a8k2(sess.u.data(), a82_h_[0].data(), kHiddenSize);
                neon::matvec_q4k4_m1(P.q4k_in_proj, 3 * kHiddenSize, kHiddenSize,
                                     a82_h_[0].data(), sess.bcx.data(), *pool_);
            }
            if (timing) timing->conv_proj_ms += ms_since(t0);

            float a_cur[kHiddenSize];
            neon::shortconv_step_neon(sess.bcx.data(), sess.bcx.data() + kHiddenSize,
                                      sess.bcx.data() + 2 * kHiddenSize, w_t, h_ptrs,
                                      a_cur, sess.conv_y.data());
            if (staged) sess.write_conv_staged(L.type_index, stage_m, a_cur);
            else sess.write_conv_committed(L.type_index, abs_pos, a_cur);

            if (timing) t0 = std::chrono::steady_clock::now();
            if (P.q4_out_proj) {
                neon::quantize_a8_pair(sess.conv_y.data(), a8p_op_[0].data(), kHiddenSize);
                neon::matvec_q4_super8_pair_m1(P.q4_out_proj, kHiddenSize, kHiddenSize,
                                               a8p_op_[0].data(), sess.op_out.data(), *pool_);
            } else {
                neon::quantize_a8k2(sess.conv_y.data(), a82_op_[0].data(), kHiddenSize);
                neon::matvec_q4k4_m1(P.q4k_out_proj, kHiddenSize, kHiddenSize,
                                     a82_op_[0].data(), sess.op_out.data(), *pool_);
            }
            if (timing) timing->conv_proj_ms += ms_since(t0);
        }
    } else {
        const bool is_swa = (L.type == LayerType::SlidingAttention);
        std::chrono::steady_clock::time_point t0;
        if (timing) t0 = std::chrono::steady_clock::now();
        if (P.q4_q && P.q4_k && P.q4_v && P.q4_gate) {
            neon::quantize_a8_pair(sess.u.data(), a8p_h_[0].data(), kHiddenSize);
            neon::matvec_qkvg_q4_super8_pair_m1(P.q4_q, P.q4_k, P.q4_v, P.q4_gate, kHiddenSize,
                                                a8p_h_[0].data(), sess.q.data(), sess.k.data(),
                                                sess.v.data(), sess.gate.data(), *pool_);
        } else {
            if (P.q6k_v) neon::quantize_a8k_both(sess.u.data(), a8k_h_[0].data(), a82_h_[0].data(), kHiddenSize);
            else neon::quantize_a8k2(sess.u.data(), a82_h_[0].data(), kHiddenSize);
            neon::matvec_q4k4_m1(P.q4k_q, kNumQHeads * kHeadDim, kHiddenSize, a82_h_[0].data(), sess.q.data(), *pool_);
            neon::matvec_q4k4_m1(P.q4k_k, kNumKvHeads * kHeadDim, kHiddenSize, a82_h_[0].data(), sess.k.data(), *pool_);
            if (P.q6k_v) neon::matvec_q6k8_m1(P.q6k_v, kNumKvHeads * kHeadDim, kHiddenSize, a8k_h_[0].data(), sess.v.data(), *pool_);
            else neon::matvec_q4k4_m1(P.q4k_v, kNumKvHeads * kHeadDim, kHiddenSize, a82_h_[0].data(), sess.v.data(), *pool_);
            neon::matvec_q4k4_m1(P.q4k_gate, kNumQHeads, kHiddenSize, a82_h_[0].data(), sess.gate.data(), *pool_);
        }
        if (timing) timing->attn_proj_ms += ms_since(t0);

        for (int h = 0; h < kNumQHeads; ++h) {
            neon::rms_norm_f32(sess.q.data() + h * kHeadDim, L.attn_q_norm->f32(),
                               sess.q.data() + h * kHeadDim, kHeadDim, eps);
        }
        for (int h = 0; h < kNumKvHeads; ++h) {
            neon::rms_norm_f32(sess.k.data() + h * kHeadDim, L.attn_k_norm->f32(),
                               sess.k.data() + h * kHeadDim, kHeadDim, eps);
        }

        if (is_swa) {
            const float *c = sess.rope_swa_cos(abs_pos);
            const float *s = sess.rope_swa_sin(abs_pos);
            for (int h = 0; h < kNumQHeads; ++h) neon::apply_rope_head(sess.q.data() + h * kHeadDim, kHeadDim, 64, c, s);
            for (int h = 0; h < kNumKvHeads; ++h) neon::apply_rope_head(sess.k.data() + h * kHeadDim, kHeadDim, 64, c, s);
            if (staged) sess.write_swa_kv_staged(L.type_index, stage_m, sess.k.data(), sess.v.data());
            else sess.write_swa_kv_committed(L.type_index, abs_pos, sess.k.data(), sess.v.data());
        } else {
            const float *c = sess.rope_global_cos(abs_pos);
            const float *s = sess.rope_global_sin(abs_pos);
            for (int h = 0; h < kNumQHeads; ++h) neon::apply_rope_head(sess.q.data() + h * kHeadDim, kHeadDim, 32, c, s);
            for (int h = 0; h < kNumKvHeads; ++h) neon::apply_rope_head(sess.k.data() + h * kHeadDim, kHeadDim, 32, c, s);
            if (staged) sess.write_global_kv_staged(L.type_index, stage_m, sess.k.data(), sess.v.data());
            else sess.write_global_kv_committed(L.type_index, abs_pos, sess.k.data(), sess.v.data());
        }

        if (timing) t0 = std::chrono::steady_clock::now();
        neon::gqa4_attention_single(sess, is_swa, L.type_index, abs_pos, staged,
                                    sess.q.data(), sess.gate.data(), sess.attn_out.data(), *pool_);
        if (timing) timing->gqa_ms += ms_since(t0);

        if (timing) t0 = std::chrono::steady_clock::now();
        if (P.q4_o) {
            neon::quantize_a8_pair(sess.attn_out.data(), a8p_op_[0].data(), kHiddenSize);
            neon::matvec_q4_super8_pair_m1(P.q4_o, kHiddenSize, kHiddenSize, a8p_op_[0].data(), sess.op_out.data(), *pool_);
        } else {
            neon::quantize_a8k2(sess.attn_out.data(), a82_op_[0].data(), kHiddenSize);
            neon::matvec_q4k4_m1(P.q4k_o, kHiddenSize, kHiddenSize, a82_op_[0].data(), sess.op_out.data(), *pool_);
        }
        if (timing) timing->attn_proj_ms += ms_since(t0);
    }

    // Sandwich norm 1 + residual add (fused NEON)
    neon::residual_add_rmsnorm_f32(x, sess.op_out.data(), L.post_attention_norm->f32(), kHiddenSize, eps);

    // FFN
    neon::rms_norm_f32(x, L.ffn_norm->f32(), sess.u.data(), kHiddenSize, eps);
    std::chrono::steady_clock::time_point tf;
    if (timing) tf = std::chrono::steady_clock::now();
    double gu_ms = 0.0;
    if (P.q4_ffn_gu && P.q4_ffn_down) {
        neon::quantize_a8_pair(sess.u.data(), a8p_h_[0].data(), kHiddenSize);
        neon::ffn_gate_up_silu_super8_pair_m1(P.q4_ffn_gu, kFfnSize, kHiddenSize,
                                              a8p_h_[0].data(), a8p_ffn_[0].data(), *pool_);
        if (timing) { gu_ms = ms_since(tf); tf = std::chrono::steady_clock::now(); }
        if (opts_.ktiled_down) {
            neon::ffn_down_ktiled_super8_pair_m1(P.q4_ffn_down, kHiddenSize, kFfnSize,
                                                 opts_.down_row_strip, opts_.down_k_tile,
                                                 a8p_ffn_[0].data(), sess.ffn_out.data(), *pool_);
        } else {
            neon::matvec_q4_super8_pair_m1(P.q4_ffn_down, kHiddenSize, kFfnSize,
                                           a8p_ffn_[0].data(), sess.ffn_out.data(), *pool_);
        }
    } else {
        neon::quantize_a8k2(sess.u.data(), a82_h_[0].data(), kHiddenSize);
        neon::ffn_gate_up_silu_q4k4_m1(P.q4k_ffn_gu, kFfnSize, kHiddenSize, a82_h_[0].data(),
                                       P.q6k_ffn_down ? a8k_ffn_[0].data() : nullptr,
                                       P.q4k_ffn_down ? a82_ffn_[0].data() : nullptr, *pool_);
        if (timing) { gu_ms = ms_since(tf); tf = std::chrono::steady_clock::now(); }
        if (P.q6k_ffn_down) {
            neon::matvec_q6k8_m1(P.q6k_ffn_down, kHiddenSize, kFfnSize, a8k_ffn_[0].data(), sess.ffn_out.data(), *pool_);
        } else {
            neon::matvec_q4k4_m1(P.q4k_ffn_down, kHiddenSize, kFfnSize, a82_ffn_[0].data(), sess.ffn_out.data(), *pool_);
        }
    }
    if (timing) {
        const double dn_ms = ms_since(tf);
        timing->ffn_gu_ms += gu_ms;
        timing->ffn_down_ms += dn_ms;
        timing->ffn_ms += gu_ms + dn_ms;
    }

    // Sandwich norm 2 + residual add (fused NEON)
    neon::residual_add_rmsnorm_f32(x, sess.ffn_out.data(), L.post_ffw_norm->f32(), kHiddenSize, eps);

    if (dump_this) {
        dumper->save_f32("l" + std::to_string(l) + "_out_last", x, kHiddenSize);
    }
}

void Engine::run_layer_neon_batch(Session &sess, int l, int abs_pos0, int B, bool staged,
                                  float *const *xs, StepTiming *timing) {
    if (B == 1) {
        run_layer_neon_single(sess, l, abs_pos0, staged, 0, xs[0], timing, nullptr, 0, 1);
        return;
    }
    const LayerWeights &L = model_->layers[size_t(l)];
    const PackedLayer &P = packed_[size_t(l)];
    const float eps = model_->meta().rms_norm_eps;

    const neon::BlockA8 *a8_h_ptrs[kMaxBatch];
    const neon::BlockA8 *a8_op_ptrs[kMaxBatch];
    neon::BlockA8 *a8_ffn_ptrs[kMaxBatch];
    const neon::BlockA8 *a8_ffn_cptrs[kMaxBatch];
    const neon::BlockA8x4 *a8x4_h_ptrs[kMaxBatch / 4];
    const neon::BlockA8x4 *a8x4_op_ptrs[kMaxBatch / 4];
    neon::BlockA8x4 *a8x4_ffn_ptrs[kMaxBatch / 4];
    const neon::BlockA8x4 *a8x4_ffn_cptrs[kMaxBatch / 4];
    for (int g4 = 0; g4 < kMaxBatch / 4; ++g4) {
        a8x4_h_ptrs[g4] = a8x4_h_[g4].data();
        a8x4_op_ptrs[g4] = a8x4_op_[g4].data();
        a8x4_ffn_ptrs[g4] = a8x4_ffn_[g4].data();
        a8x4_ffn_cptrs[g4] = a8x4_ffn_[g4].data();
    }
    auto quantize_batch_q4 = [&](std::vector<float> *src_vecs, std::vector<neon::BlockA8> *dst_a8,
                                 std::vector<neon::BlockA8x4> *dst_a8x4, bool use_a8x4) {
        if (use_a8x4 && B >= 4) {
            const int n_g4 = B / 4;
            if (!staged && pool_->num_threads() > 1 && B >= 4) {
                constexpr int kNb = kHiddenSize / 32;  // 64
                pool_->parallel_for([&](int tid, int nt) {
                    const int b0 = kNb * tid / nt;
                    const int b1 = kNb * (tid + 1) / nt;
                    const size_t blk_elems = size_t(b1 - b0) * 32;
                    const size_t elem_off = size_t(b0) * 32;
                    for (int g4 = 0; g4 < n_g4; ++g4) {
                        const float *p4[4] = {
                            src_vecs[g4 * 4 + 0].data() + elem_off, src_vecs[g4 * 4 + 1].data() + elem_off,
                            src_vecs[g4 * 4 + 2].data() + elem_off, src_vecs[g4 * 4 + 3].data() + elem_off};
                        neon::quantize_a8x4(p4, dst_a8x4[g4].data() + b0, blk_elems);
                    }
                    for (int b = n_g4 * 4; b < B; ++b) {
                        neon::quantize_a8(src_vecs[b].data() + elem_off, dst_a8[b].data() + b0, blk_elems);
                    }
                });
            } else {
                for (int g4 = 0; g4 < n_g4; ++g4) {
                    const float *p4[4] = {src_vecs[g4 * 4 + 0].data(), src_vecs[g4 * 4 + 1].data(),
                                          src_vecs[g4 * 4 + 2].data(), src_vecs[g4 * 4 + 3].data()};
                    neon::quantize_a8x4(p4, dst_a8x4[g4].data(), kHiddenSize);
                }
                for (int b = n_g4 * 4; b < B; ++b) {
                    neon::quantize_a8(src_vecs[b].data(), dst_a8[b].data(), kHiddenSize);
                }
            }
        } else {
            for (int b = 0; b < B; ++b) neon::quantize_a8(src_vecs[b].data(), dst_a8[b].data(), kHiddenSize);
        }
    };

    if (!staged && B >= 4 && pool_->num_threads() > 1) {
        pool_->parallel_for([&](int tid, int nt) {
            const int b0 = B * tid / nt;
            const int b1 = B * (tid + 1) / nt;
            for (int b = b0; b < b1; ++b) {
                neon::rms_norm_f32(xs[b], L.attn_norm->f32(), bu_[b].data(), kHiddenSize, eps);
            }
        });
    } else {
        for (int b = 0; b < B; ++b) {
            neon::rms_norm_f32(xs[b], L.attn_norm->f32(), bu_[b].data(), kHiddenSize, eps);
        }
    }

    const neon::BlockA8K *a8k_h_ptrs[kMaxBatch];
    neon::BlockA8K *a8k_ffn_ptrs[kMaxBatch];
    const neon::BlockA8K *a8k_ffn_cptrs[kMaxBatch];
    const neon::BlockA8K2 *a82_h_ptrs[kMaxBatch];
    const neon::BlockA8K2 *a82_op_ptrs[kMaxBatch];
    neon::BlockA8K2 *a82_ffn_ptrs[kMaxBatch];
    const neon::BlockA8K2 *a82_ffn_cptrs[kMaxBatch];

    float *bcx_ptrs[kMaxBatch], *q_ptrs[kMaxBatch], *k_ptrs[kMaxBatch], *v_ptrs[kMaxBatch];
    float *g_ptrs[kMaxBatch], *attn_ptrs[kMaxBatch], *op_ptrs[kMaxBatch], *ffn_ptrs[kMaxBatch];

    for (int b = 0; b < B; ++b) {
        a8_h_ptrs[b] = a8_h_[b].data();
        a8_op_ptrs[b] = a8_op_[b].data();
        a8_ffn_ptrs[b] = a8_ffn_[b].data();
        a8_ffn_cptrs[b] = a8_ffn_[b].data();
        a8k_h_ptrs[b] = a8k_h_[b].data();
        a8k_ffn_ptrs[b] = a8k_ffn_[b].data();
        a8k_ffn_cptrs[b] = a8k_ffn_[b].data();
        a82_h_ptrs[b] = a82_h_[b].data();
        a82_op_ptrs[b] = a82_op_[b].data();
        a82_ffn_ptrs[b] = a82_ffn_[b].data();
        a82_ffn_cptrs[b] = a82_ffn_[b].data();
        bcx_ptrs[b] = bbcx_[b].data();
        q_ptrs[b] = bq_[b].data();
        k_ptrs[b] = bk_[b].data();
        v_ptrs[b] = bv_[b].data();
        g_ptrs[b] = bg_[b].data();
        attn_ptrs[b] = battn_[b].data();
        op_ptrs[b] = bop_[b].data();
        ffn_ptrs[b] = bffn_[b].data();
    }

    if (L.type == LayerType::Conv) {
        const float *w_t = conv_w_t_[size_t(L.type_index)].data();
        const bool use_conv_opt = (!staged && opts_.prefill_conv_shared && opts_.prefill_tile > 2 && B >= 4);
        const bool conv_a8x4 = (use_conv_opt && opts_.prefill_a8x4);
        std::chrono::steady_clock::time_point t0;
        if (timing) t0 = std::chrono::steady_clock::now();
        if (P.q4_in_proj) {
            quantize_batch_q4(bu_, a8_h_, a8x4_h_, conv_a8x4);
            if (use_conv_opt) {
                neon::matvec_q4_super8_prefill_opt(P.q4_in_proj, 3 * kHiddenSize, kHiddenSize, B,
                                                   opts_.prefill_tile, opts_.prefill_asm, conv_a8x4,
                                                   a8_h_ptrs, conv_a8x4 ? a8x4_h_ptrs : nullptr, bcx_ptrs, *pool_);
            } else {
                neon::matvec_q4_super8_prefill_batch(P.q4_in_proj, 3 * kHiddenSize, kHiddenSize, B,
                                                     a8_h_ptrs, bcx_ptrs, *pool_);
            }
        } else if (P.q4_bcx_interleaved) {
            quantize_batch_q4(bu_, a8_h_, a8x4_h_, conv_a8x4);
            if (use_conv_opt) {
                neon::shortconv_bcx_interleaved_prefill_opt(
                    P.q4_bcx_interleaved, kHiddenSize, B, opts_.prefill_tile, opts_.prefill_asm, conv_a8x4,
                    a8_h_ptrs, conv_a8x4 ? a8x4_h_ptrs : nullptr, bcx_ptrs, *pool_);
            } else {
                const int n_sp = kHiddenSize / 256;
                const int nb_out = kHiddenSize / 32;
                pool_->parallel_for([&](int tid, int nt) {
                    const int ob0 = nb_out * tid / nt;
                    const int ob1 = nb_out * (tid + 1) / nt;
                    for (int ob = ob0; ob < ob1; ++ob) {
                        for (int t = 0; t < 8; ++t) {
                            const int c = ob * 32 + t * 4;
                            const size_t tile_idx = size_t(ob * 8 + t) * 3 * size_t(n_sp);
                            const neon::PackedQ4Super8 *strips[3] = {
                                &P.q4_bcx_interleaved[tile_idx + 0 * n_sp],
                                &P.q4_bcx_interleaved[tile_idx + 1 * n_sp],
                                &P.q4_bcx_interleaved[tile_idx + 2 * n_sp],
                            };
                            for (int s = 0; s < 3; ++s) {
                                const int off_c = s * kHiddenSize + c;
                                int b = 0;
                                for (; b + 2 <= B; b += 2) {
                                    const neon::BlockA8 *xp[2] = {a8_h_ptrs[b], a8_h_ptrs[b + 1]};
                                    float32x4_t v[2] = {vdupq_n_f32(0.0f), vdupq_n_f32(0.0f)};
                                    ::quant::neon::kernel_q4_super8_accum<2>(strips[s], n_sp, xp, v);
                                    vst1q_f32(bbcx_[b].data() + off_c, v[0]);
                                    vst1q_f32(bbcx_[b + 1].data() + off_c, v[1]);
                                }
                                if (b < B) {
                                    const neon::BlockA8 *xp[1] = {a8_h_ptrs[b]};
                                    float32x4_t v[1] = {vdupq_n_f32(0.0f)};
                                    ::quant::neon::kernel_q4_super8_accum<1>(strips[s], n_sp, xp, v);
                                    vst1q_f32(bbcx_[b].data() + off_c, v[0]);
                                }
                            }
                        }
                    }
                });
            }
        } else {
            for (int b = 0; b < B; ++b) neon::quantize_a8k2(bu_[b].data(), a82_h_[b].data(), kHiddenSize);
            neon::matvec_q4k4_batch(P.q4k_in_proj, 3 * kHiddenSize, kHiddenSize, B,
                                    a82_h_ptrs, bcx_ptrs, *pool_);
        }
        if (timing) timing->conv_proj_ms += ms_since(t0);

        // Sequential 7-tap causal depthwise conv across b = 0..B-1 (strict causal order!)
        // Use pre-allocated ba_chunk_ for in-batch lookback (zero heap alloc, identical prefill/staged!).
        for (int b = 0; b < B; ++b) {
            const int abs_pos = abs_pos0 + b;
            const float *h_ptrs[6];
            for (int j = 0; j < 6; ++j) {
                const int hp = abs_pos - 6 + j;
                if (hp < 0) h_ptrs[j] = nullptr;
                else if (hp >= abs_pos0) h_ptrs[j] = ba_chunk_.data() + size_t(hp - abs_pos0) * kHiddenSize;
                else h_ptrs[j] = sess.read_conv_hist(L.type_index, hp, false);
            }
            float *a_cur = ba_chunk_.data() + size_t(b) * kHiddenSize;
            neon::shortconv_step_neon(bbcx_[b].data(), bbcx_[b].data() + kHiddenSize,
                                      bbcx_[b].data() + 2 * kHiddenSize, w_t, h_ptrs,
                                      a_cur, bcy_[b].data());
            if (staged) sess.write_conv_staged(L.type_index, b, a_cur);
            else sess.write_conv_committed(L.type_index, abs_pos, a_cur);
        }

        if (timing) t0 = std::chrono::steady_clock::now();
        if (P.q4_out_proj) {
            quantize_batch_q4(bcy_, a8_op_, a8x4_op_, conv_a8x4);
            if (use_conv_opt) {
                neon::matvec_q4_super8_prefill_opt(P.q4_out_proj, kHiddenSize, kHiddenSize, B,
                                                   opts_.prefill_tile, opts_.prefill_asm, conv_a8x4,
                                                   a8_op_ptrs, conv_a8x4 ? a8x4_op_ptrs : nullptr, op_ptrs, *pool_);
            } else {
                neon::matvec_q4_super8_prefill_batch(P.q4_out_proj, kHiddenSize, kHiddenSize, B,
                                                     a8_op_ptrs, op_ptrs, *pool_);
            }
        } else {
            for (int b = 0; b < B; ++b) neon::quantize_a8k2(bcy_[b].data(), a82_op_[b].data(), kHiddenSize);
            neon::matvec_q4k4_batch(P.q4k_out_proj, kHiddenSize, kHiddenSize, B,
                                    a82_op_ptrs, op_ptrs, *pool_);
        }
        if (timing) timing->conv_proj_ms += ms_since(t0);
    } else {
        const bool is_swa = (L.type == LayerType::SlidingAttention);
        const bool use_attn_opt = (!staged && opts_.prefill_attn_shared && opts_.prefill_tile > 2 && B >= 4);
        const bool attn_a8x4 = (use_attn_opt && opts_.prefill_a8x4);
        std::chrono::steady_clock::time_point t0;
        if (timing) t0 = std::chrono::steady_clock::now();
        if (P.q4_q && P.q4_k && P.q4_v && P.q4_gate) {
            quantize_batch_q4(bu_, a8_h_, a8x4_h_, attn_a8x4);
            if (use_attn_opt) {
                neon::matvec_qkvg_q4_super8_prefill_opt(
                    P.q4_q, P.q4_k, P.q4_v, P.q4_gate, kHiddenSize, B,
                    opts_.prefill_tile, opts_.prefill_asm, attn_a8x4,
                    a8_h_ptrs, attn_a8x4 ? a8x4_h_ptrs : nullptr, q_ptrs, k_ptrs, v_ptrs, g_ptrs, *pool_);
            } else {
                neon::matvec_qkvg_q4_super8_batch(P.q4_q, P.q4_k, P.q4_v, P.q4_gate, kHiddenSize, B,
                                                  a8_h_ptrs, q_ptrs, k_ptrs, v_ptrs, g_ptrs, *pool_);
            }
        } else {
            for (int b = 0; b < B; ++b) {
                if (P.q6k_v) neon::quantize_a8k_both(bu_[b].data(), a8k_h_[b].data(), a82_h_[b].data(), kHiddenSize);
                else neon::quantize_a8k2(bu_[b].data(), a82_h_[b].data(), kHiddenSize);
            }
            neon::matvec_q4k4_batch(P.q4k_q, kNumQHeads * kHeadDim, kHiddenSize, B, a82_h_ptrs, q_ptrs, *pool_);
            neon::matvec_q4k4_batch(P.q4k_k, kNumKvHeads * kHeadDim, kHiddenSize, B, a82_h_ptrs, k_ptrs, *pool_);
            if (P.q6k_v) neon::matvec_q6k8_batch(P.q6k_v, kNumKvHeads * kHeadDim, kHiddenSize, B, a8k_h_ptrs, v_ptrs, *pool_);
            else neon::matvec_q4k4_batch(P.q4k_v, kNumKvHeads * kHeadDim, kHiddenSize, B, a82_h_ptrs, v_ptrs, *pool_);
            neon::matvec_q4k4_batch(P.q4k_gate, kNumQHeads, kHiddenSize, B, a82_h_ptrs, g_ptrs, *pool_);
        }
        if (timing) timing->attn_proj_ms += ms_since(t0);

        // P0.1: If a non-staged sliding-window batch wraps past slot 256, alternate write & query
        // row-by-row so later rows in the batch never overwrite ring slots still needed by earlier rows!
        if (is_swa && !staged && B > 1 && abs_pos0 + B > kSlidingWindow) {
            for (int b = 0; b < B; ++b) {
                const int abs_pos = abs_pos0 + b;
                for (int h = 0; h < kNumQHeads; ++h) {
                    neon::rms_norm_f32(bq_[b].data() + h * kHeadDim, L.attn_q_norm->f32(),
                                       bq_[b].data() + h * kHeadDim, kHeadDim, eps);
                }
                for (int h = 0; h < kNumKvHeads; ++h) {
                    neon::rms_norm_f32(bk_[b].data() + h * kHeadDim, L.attn_k_norm->f32(),
                                       bk_[b].data() + h * kHeadDim, kHeadDim, eps);
                }
                const float *c = sess.rope_swa_cos(abs_pos);
                const float *s = sess.rope_swa_sin(abs_pos);
                for (int h = 0; h < kNumQHeads; ++h) neon::apply_rope_head(bq_[b].data() + h * kHeadDim, kHeadDim, 64, c, s);
                for (int h = 0; h < kNumKvHeads; ++h) neon::apply_rope_head(bk_[b].data() + h * kHeadDim, kHeadDim, 64, c, s);
                sess.write_swa_kv_committed(L.type_index, abs_pos, bk_[b].data(), bv_[b].data());
                if (timing) t0 = std::chrono::steady_clock::now();
                neon::gqa4_attention_single(sess, true, L.type_index, abs_pos, false,
                                            bq_[b].data(), bg_[b].data(), battn_[b].data(), *pool_);
                if (timing) timing->gqa_ms += ms_since(t0);
            }
        } else {
            for (int b = 0; b < B; ++b) {
                const int abs_pos = abs_pos0 + b;
                for (int h = 0; h < kNumQHeads; ++h) {
                    neon::rms_norm_f32(bq_[b].data() + h * kHeadDim, L.attn_q_norm->f32(),
                                       bq_[b].data() + h * kHeadDim, kHeadDim, eps);
                }
                for (int h = 0; h < kNumKvHeads; ++h) {
                    neon::rms_norm_f32(bk_[b].data() + h * kHeadDim, L.attn_k_norm->f32(),
                                       bk_[b].data() + h * kHeadDim, kHeadDim, eps);
                }
                if (is_swa) {
                    const float *c = sess.rope_swa_cos(abs_pos);
                    const float *s = sess.rope_swa_sin(abs_pos);
                    for (int h = 0; h < kNumQHeads; ++h) neon::apply_rope_head(bq_[b].data() + h * kHeadDim, kHeadDim, 64, c, s);
                    for (int h = 0; h < kNumKvHeads; ++h) neon::apply_rope_head(bk_[b].data() + h * kHeadDim, kHeadDim, 64, c, s);
                    if (staged) sess.write_swa_kv_staged(L.type_index, b, bk_[b].data(), bv_[b].data());
                    else sess.write_swa_kv_committed(L.type_index, abs_pos, bk_[b].data(), bv_[b].data());
                } else {
                    const float *c = sess.rope_global_cos(abs_pos);
                    const float *s = sess.rope_global_sin(abs_pos);
                    for (int h = 0; h < kNumQHeads; ++h) neon::apply_rope_head(bq_[b].data() + h * kHeadDim, kHeadDim, 32, c, s);
                    for (int h = 0; h < kNumKvHeads; ++h) neon::apply_rope_head(bk_[b].data() + h * kHeadDim, kHeadDim, 32, c, s);
                    if (staged) sess.write_global_kv_staged(L.type_index, b, bk_[b].data(), bv_[b].data());
                    else sess.write_global_kv_committed(L.type_index, abs_pos, bk_[b].data(), bv_[b].data());
                }
            }

            const float *cq_ptrs[kMaxBatch], *cg_ptrs[kMaxBatch];
            for (int b = 0; b < B; ++b) { cq_ptrs[b] = bq_[b].data(); cg_ptrs[b] = bg_[b].data(); }
            if (timing) t0 = std::chrono::steady_clock::now();
            neon::gqa4_attention_batch(sess, is_swa, L.type_index, abs_pos0, B, staged,
                                       cq_ptrs, cg_ptrs, attn_ptrs, *pool_,
                                       (!staged && !is_swa && opts_.prefill_gqa_dual));
            if (timing) timing->gqa_ms += ms_since(t0);
        }

        if (timing) t0 = std::chrono::steady_clock::now();
        if (P.q4_o) {
            quantize_batch_q4(battn_, a8_op_, a8x4_op_, attn_a8x4);
            if (use_attn_opt) {
                neon::matvec_q4_super8_prefill_opt(P.q4_o, kHiddenSize, kHiddenSize, B,
                                                   opts_.prefill_tile, opts_.prefill_asm, attn_a8x4,
                                                   a8_op_ptrs, attn_a8x4 ? a8x4_op_ptrs : nullptr, op_ptrs, *pool_);
            } else {
                neon::matvec_q4_super8_prefill_batch(P.q4_o, kHiddenSize, kHiddenSize, B, a8_op_ptrs, op_ptrs, *pool_);
            }
        } else {
            for (int b = 0; b < B; ++b) neon::quantize_a8k2(battn_[b].data(), a82_op_[b].data(), kHiddenSize);
            neon::matvec_q4k4_batch(P.q4k_o, kHiddenSize, kHiddenSize, B, a82_op_ptrs, op_ptrs, *pool_);
        }
        if (timing) timing->attn_proj_ms += ms_since(t0);
    }

    // Sandwich norm 1 + residual add, then FFN pre-norm
    if (!staged && B >= 4 && pool_->num_threads() > 1) {
        pool_->parallel_for([&](int tid, int nt) {
            const int b0 = B * tid / nt;
            const int b1 = B * (tid + 1) / nt;
            for (int b = b0; b < b1; ++b) {
                neon::residual_add_rmsnorm_f32(xs[b], bop_[b].data(), L.post_attention_norm->f32(), kHiddenSize, eps);
                neon::rms_norm_f32(xs[b], L.ffn_norm->f32(), bu_[b].data(), kHiddenSize, eps);
            }
        });
    } else {
        for (int b = 0; b < B; ++b) {
            neon::residual_add_rmsnorm_f32(xs[b], bop_[b].data(), L.post_attention_norm->f32(), kHiddenSize, eps);
            neon::rms_norm_f32(xs[b], L.ffn_norm->f32(), bu_[b].data(), kHiddenSize, eps);
        }
    }

    // Batched FFN
    std::chrono::steady_clock::time_point tf;
    if (timing) tf = std::chrono::steady_clock::now();
    double gu_ms = 0.0;
    if (P.q4_ffn_gu && P.q4_ffn_down) {
        const bool use_pf_tile = (!staged && opts_.prefill_tile > 2 && B >= 4);
        const bool use_gu_opt = (use_pf_tile && opts_.prefill_ffn_gu_shared);
        const bool use_dn_opt = (use_pf_tile && opts_.prefill_ffn_down_shared && opts_.ktiled_down);
        const bool gu_a8x4 = (use_gu_opt && opts_.prefill_a8x4);
        const bool dn_a8x4 = (use_dn_opt && opts_.prefill_a8x4);
        quantize_batch_q4(bu_, a8_h_, a8x4_h_, gu_a8x4);
        if (use_gu_opt) {
            if (opts_.prefill_asm || gu_a8x4 || dn_a8x4) {
                neon::ffn_gate_up_silu_super8_prefill_opt(
                    P.q4_ffn_gu, kFfnSize, kHiddenSize, B,
                    opts_.prefill_tile, opts_.prefill_asm, gu_a8x4,
                    a8_h_ptrs, gu_a8x4 ? a8x4_h_ptrs : nullptr,
                    a8_ffn_ptrs, dn_a8x4 ? a8x4_ffn_ptrs : nullptr, *pool_);
            } else {
                neon::ffn_gate_up_silu_super8_prefill_tiled(
                    P.q4_ffn_gu, kFfnSize, kHiddenSize, B, opts_.prefill_tile, a8_h_ptrs, a8_ffn_ptrs, *pool_);
            }
        } else {
            neon::ffn_gate_up_silu_super8_prefill_batch(P.q4_ffn_gu, kFfnSize, kHiddenSize, B,
                                                        a8_h_ptrs, a8_ffn_ptrs, *pool_);
        }
        if (timing) { gu_ms = ms_since(tf); tf = std::chrono::steady_clock::now(); }
        if (opts_.ktiled_down) {
            if (use_dn_opt) {
                if (opts_.prefill_asm || dn_a8x4 || opts_.prefill_down_sub_ktile > 0) {
                    neon::ffn_down_ktiled_super8_prefill_opt(
                        P.q4_ffn_down, kHiddenSize, kFfnSize, opts_.down_row_strip, opts_.down_k_tile,
                        opts_.prefill_down_sub_ktile, B, opts_.prefill_tile, opts_.prefill_asm,
                        (dn_a8x4 && use_gu_opt), a8_ffn_cptrs,
                        (dn_a8x4 && use_gu_opt) ? a8x4_ffn_cptrs : nullptr, ffn_ptrs, *pool_);
                } else {
                    neon::ffn_down_ktiled_super8_prefill_tiled(
                        P.q4_ffn_down, kHiddenSize, kFfnSize, opts_.down_row_strip, opts_.down_k_tile, B,
                        opts_.prefill_tile, a8_ffn_cptrs, ffn_ptrs, *pool_);
                }
            } else {
                neon::ffn_down_ktiled_super8_prefill_batch(P.q4_ffn_down, kHiddenSize, kFfnSize,
                                                           opts_.down_row_strip, opts_.down_k_tile, B,
                                                           a8_ffn_cptrs, ffn_ptrs, *pool_);
            }
        } else {
            neon::matvec_q4_super8_prefill_batch(P.q4_ffn_down, kHiddenSize, kFfnSize, B,
                                                 a8_ffn_cptrs, ffn_ptrs, *pool_);
        }
    } else {
        for (int b = 0; b < B; ++b) neon::quantize_a8k2(bu_[b].data(), a82_h_[b].data(), kHiddenSize);
        neon::ffn_gate_up_silu_q4k4_batch(P.q4k_ffn_gu, kFfnSize, kHiddenSize, B, a82_h_ptrs,
                                          P.q6k_ffn_down ? a8k_ffn_ptrs : nullptr,
                                          P.q4k_ffn_down ? a82_ffn_ptrs : nullptr, *pool_);
        if (timing) { gu_ms = ms_since(tf); tf = std::chrono::steady_clock::now(); }
        if (P.q6k_ffn_down) {
            neon::matvec_q6k8_batch(P.q6k_ffn_down, kHiddenSize, kFfnSize, B, a8k_ffn_cptrs, ffn_ptrs, *pool_);
        } else {
            neon::matvec_q4k4_batch(P.q4k_ffn_down, kHiddenSize, kFfnSize, B, a82_ffn_cptrs, ffn_ptrs, *pool_);
        }
    }
    if (timing) {
        const double dn_ms = ms_since(tf);
        timing->ffn_gu_ms += gu_ms;
        timing->ffn_down_ms += dn_ms;
        timing->ffn_ms += gu_ms + dn_ms;
    }

    if (!staged && B >= 4 && pool_->num_threads() > 1) {
        pool_->parallel_for([&](int tid, int nt) {
            const int b0 = B * tid / nt;
            const int b1 = B * (tid + 1) / nt;
            for (int b = b0; b < b1; ++b) {
                neon::residual_add_rmsnorm_f32(xs[b], bffn_[b].data(), L.post_ffw_norm->f32(), kHiddenSize, eps);
            }
        });
    } else {
        for (int b = 0; b < B; ++b) {
            neon::residual_add_rmsnorm_f32(xs[b], bffn_[b].data(), L.post_ffw_norm->f32(), kHiddenSize, eps);
        }
    }
}

void Engine::run_layer22_kv_only(Session &sess, int abs_pos0, int B, float *const *xs, StepTiming *timing) {
    const LayerWeights &L = model_->layers[22];
    const PackedLayer &P = packed_[22];
    const float eps = model_->meta().rms_norm_eps;

    if (opts_.backend == Backend::ScalarFP32) {
        for (int b = 0; b < B; ++b) {
            const int abs_pos = abs_pos0 + b;
            rms_norm_scalar_f32(xs[b], L.attn_norm->f32(), sess.u.data(), kHiddenSize, eps);
            auto t0 = std::chrono::steady_clock::now();
            matvec_scalar_f32(*L.attn_k, sess.u.data(), sess.k.data());
            matvec_scalar_f32(*L.attn_v, sess.u.data(), sess.v.data());
            if (timing) timing->attn_proj_ms += ms_since(t0);
            for (int h = 0; h < kNumKvHeads; ++h) {
                rms_norm_scalar_f32(sess.k.data() + h * kHeadDim, L.attn_k_norm->f32(),
                                    sess.k.data() + h * kHeadDim, kHeadDim, eps);
            }
            apply_rope_scalar(sess.k.data(), kNumKvHeads, kHeadDim, 32,
                              sess.rope_global_cos(abs_pos), sess.rope_global_sin(abs_pos));
            sess.write_global_kv_committed(L.type_index, abs_pos, sess.k.data(), sess.v.data());
        }
        return;
    }

    const neon::BlockA8 *a8_h_ptrs[kMaxBatch];
    const neon::BlockA8K *a8k_h_ptrs[kMaxBatch];
    const neon::BlockA8K2 *a82_h_ptrs[kMaxBatch];
    float *k_ptrs[kMaxBatch], *v_ptrs[kMaxBatch];
    for (int b = 0; b < B; ++b) {
        neon::rms_norm_f32(xs[b], L.attn_norm->f32(), bu_[b].data(), kHiddenSize, eps);
        k_ptrs[b] = bk_[b].data();
        v_ptrs[b] = bv_[b].data();
        a8_h_ptrs[b] = a8_h_[b].data();
        a8k_h_ptrs[b] = a8k_h_[b].data();
        a82_h_ptrs[b] = a82_h_[b].data();
    }
    auto t0 = std::chrono::steady_clock::now();
    if (P.q4_k && P.q4_v) {
        for (int b = 0; b < B; ++b) neon::quantize_a8(bu_[b].data(), a8_h_[b].data(), kHiddenSize);
        neon::matvec_q4_super8_prefill_batch(P.q4_k, kNumKvHeads * kHeadDim, kHiddenSize, B, a8_h_ptrs, k_ptrs, *pool_);
        neon::matvec_q4_super8_prefill_batch(P.q4_v, kNumKvHeads * kHeadDim, kHiddenSize, B, a8_h_ptrs, v_ptrs, *pool_);
    } else {
        for (int b = 0; b < B; ++b) {
            if (P.q6k_v) neon::quantize_a8k_both(bu_[b].data(), a8k_h_[b].data(), a82_h_[b].data(), kHiddenSize);
            else neon::quantize_a8k2(bu_[b].data(), a82_h_[b].data(), kHiddenSize);
        }
        neon::matvec_q4k4_batch(P.q4k_k, kNumKvHeads * kHeadDim, kHiddenSize, B, a82_h_ptrs, k_ptrs, *pool_);
        if (P.q6k_v) neon::matvec_q6k8_batch(P.q6k_v, kNumKvHeads * kHeadDim, kHiddenSize, B, a8k_h_ptrs, v_ptrs, *pool_);
        else neon::matvec_q4k4_batch(P.q4k_v, kNumKvHeads * kHeadDim, kHiddenSize, B, a82_h_ptrs, v_ptrs, *pool_);
    }
    if (timing) timing->attn_proj_ms += ms_since(t0);

    for (int b = 0; b < B; ++b) {
        const int abs_pos = abs_pos0 + b;
        for (int h = 0; h < kNumKvHeads; ++h) {
            neon::rms_norm_f32(bk_[b].data() + h * kHeadDim, L.attn_k_norm->f32(),
                               bk_[b].data() + h * kHeadDim, kHeadDim, eps);
        }
        const float *c = sess.rope_global_cos(abs_pos);
        const float *s = sess.rope_global_sin(abs_pos);
        for (int h = 0; h < kNumKvHeads; ++h) neon::apply_rope_head(bk_[b].data() + h * kHeadDim, kHeadDim, 32, c, s);
        sess.write_global_kv_committed(L.type_index, abs_pos, bk_[b].data(), bv_[b].data());
    }
}

void Engine::run_layer23_hist_only(Session &sess, int abs_pos0, int B, float *const *xs, StepTiming *timing) {
    const LayerWeights &L = model_->layers[23];
    const PackedLayer &P = packed_[23];
    const float eps = model_->meta().rms_norm_eps;

    if (opts_.backend == Backend::ScalarFP32) {
        float a_cur[kHiddenSize];
        for (int b = 0; b < B; ++b) {
            rms_norm_scalar_f32(xs[b], L.attn_norm->f32(), sess.u.data(), kHiddenSize, eps);
            auto t0 = std::chrono::steady_clock::now();
            // Only need B (rows 0..2047) and X (rows 4096..6143)
            const TensorView &W = *L.shortconv_in_proj;
            const size_t k = size_t(W.ne[0]);
            pool_->parallel_for([&](int tid, int nt) {
                const int r0 = kHiddenSize * tid / nt;
                const int r1 = kHiddenSize * (tid + 1) / nt;
                for (int r = r0; r < r1; ++r) {
                    float bv = 0.0f, xv = 0.0f;
                    const uint8_t *rpb = W.row_ptr(size_t(r));
                    const uint8_t *rpx = W.row_ptr(size_t(r + 2 * kHiddenSize));
                    if (W.type == GgufType::Q4_0) {
                        bv = scalar::dot_q4_0_f32(rpb, sess.u.data(), k);
                        xv = scalar::dot_q4_0_f32(rpx, sess.u.data(), k);
                    } else if (W.type == GgufType::Q4_K) {
                        bv = scalar::dot_q4_k_f32(rpb, sess.u.data(), k);
                        xv = scalar::dot_q4_k_f32(rpx, sess.u.data(), k);
                    } else {
                        bv = scalar::dot_q6_k_f32(rpb, sess.u.data(), k);
                        xv = scalar::dot_q6_k_f32(rpx, sess.u.data(), k);
                    }
                    a_cur[r] = bv * xv;
                }
            });
            if (timing) timing->conv_proj_ms += ms_since(t0);
            sess.write_conv_committed(L.type_index, abs_pos0 + b, a_cur);
        }
        return;
    }

    // NEON A8: compute only B and X rows, store a = B * X directly into conv_hist[12]
    const neon::BlockA8 *a8_h_ptrs[kMaxBatch];
    const neon::BlockA8K2 *a82_h_ptrs[kMaxBatch];
    float *b_ptrs[kMaxBatch], *x_ptrs[kMaxBatch];
    for (int b = 0; b < B; ++b) {
        neon::rms_norm_f32(xs[b], L.attn_norm->f32(), bu_[b].data(), kHiddenSize, eps);
        a8_h_ptrs[b] = a8_h_[b].data();
        a82_h_ptrs[b] = a82_h_[b].data();
        b_ptrs[b] = bbcx_[b].data();
        x_ptrs[b] = bbcx_[b].data() + 2 * kHiddenSize;
    }
    auto t0 = std::chrono::steady_clock::now();
    if (P.q4_bcx_interleaved) {
        for (int b = 0; b < B; ++b) neon::quantize_a8(bu_[b].data(), a8_h_[b].data(), kHiddenSize);
        const int n_sp = kHiddenSize / 256;
        const int nb_out = kHiddenSize / 32;
        pool_->parallel_for([&](int tid, int nt) {
            const int ob0 = nb_out * tid / nt;
            const int ob1 = nb_out * (tid + 1) / nt;
            for (int ob = ob0; ob < ob1; ++ob) {
                for (int t = 0; t < 8; ++t) {
                    const int c = ob * 32 + t * 4;
                    const size_t tile_idx = size_t(ob * 8 + t) * 3 * size_t(n_sp);
                    const neon::PackedQ4Super8 *pb = &P.q4_bcx_interleaved[tile_idx + 0 * n_sp];
                    const neon::PackedQ4Super8 *px = &P.q4_bcx_interleaved[tile_idx + 2 * n_sp];
                    int b = 0;
                    for (; b + 2 <= B; b += 2) {
                        const neon::BlockA8 *xp[2] = {a8_h_ptrs[b], a8_h_ptrs[b + 1]};
                        float32x4_t vb[2] = {vdupq_n_f32(0.0f), vdupq_n_f32(0.0f)};
                        float32x4_t vx[2] = {vdupq_n_f32(0.0f), vdupq_n_f32(0.0f)};
                        ::quant::neon::kernel_q4_super8_accum<2>(pb, n_sp, xp, vb);
                        ::quant::neon::kernel_q4_super8_accum<2>(px, n_sp, xp, vx);
                        vst1q_f32(b_ptrs[b] + c, vmulq_f32(vb[0], vx[0]));
                        vst1q_f32(b_ptrs[b + 1] + c, vmulq_f32(vb[1], vx[1]));
                    }
                    if (b < B) {
                        const neon::BlockA8 *xp[1] = {a8_h_ptrs[b]};
                        float32x4_t vb[1] = {vdupq_n_f32(0.0f)};
                        float32x4_t vx[1] = {vdupq_n_f32(0.0f)};
                        ::quant::neon::kernel_q4_super8_accum<1>(pb, n_sp, xp, vb);
                        ::quant::neon::kernel_q4_super8_accum<1>(px, n_sp, xp, vx);
                        vst1q_f32(b_ptrs[b] + c, vmulq_f32(vb[0], vx[0]));
                    }
                }
            }
        });
        for (int b = 0; b < B; ++b) sess.write_conv_committed(L.type_index, abs_pos0 + b, b_ptrs[b]);
    } else if (P.q4_in_proj) {
        const size_t third = size_t(kHiddenSize / 4) * size_t(kHiddenSize / 256);
        for (int b = 0; b < B; ++b) neon::quantize_a8(bu_[b].data(), a8_h_[b].data(), kHiddenSize);
        neon::matvec_q4_super8_prefill_batch(P.q4_in_proj, kHiddenSize, kHiddenSize, B, a8_h_ptrs, b_ptrs, *pool_);
        neon::matvec_q4_super8_prefill_batch(P.q4_in_proj + 2 * third, kHiddenSize, kHiddenSize, B, a8_h_ptrs, x_ptrs, *pool_);
        for (int b = 0; b < B; ++b) {
            for (int c = 0; c < kHiddenSize; ++c) b_ptrs[b][c] *= x_ptrs[b][c];
            sess.write_conv_committed(L.type_index, abs_pos0 + b, b_ptrs[b]);
        }
    } else {
        const size_t third = size_t(kHiddenSize / 4) * size_t(kHiddenSize / 256);
        for (int b = 0; b < B; ++b) neon::quantize_a8k2(bu_[b].data(), a82_h_[b].data(), kHiddenSize);
        neon::matvec_q4k4_batch(P.q4k_in_proj, kHiddenSize, kHiddenSize, B, a82_h_ptrs, b_ptrs, *pool_);
        neon::matvec_q4k4_batch(P.q4k_in_proj + 2 * third, kHiddenSize, kHiddenSize, B, a82_h_ptrs, x_ptrs, *pool_);
        for (int b = 0; b < B; ++b) {
            for (int c = 0; c < kHiddenSize; ++c) b_ptrs[b][c] *= x_ptrs[b][c];
            sess.write_conv_committed(L.type_index, abs_pos0 + b, b_ptrs[b]);
        }
    }
    if (timing) timing->conv_proj_ms += ms_since(t0);
}

int32_t Engine::sample_from_topk(const std::vector<neon::TopCandidate> &top,
                                 const SamplingParams &samp, std::mt19937_64 &rng) {
    if (top.empty()) return 0;
    if (samp.greedy || samp.temperature <= 0.0f) return top[0].id;

    const float inv_t = 1.0f / samp.temperature;
    const float max_l = top[0].logit;
    std::vector<double> probs(top.size());
    double sum = 0.0;
    for (size_t i = 0; i < top.size(); ++i) {
        double p = std::exp(double(top[i].logit - max_l) * double(inv_t));
        probs[i] = p;
        sum += p;
    }
    std::uniform_real_distribution<double> dist(0.0, sum);
    double r = dist(rng);
    double acc = 0.0;
    for (size_t i = 0; i < top.size(); ++i) {
        acc += probs[i];
        if (r <= acc) return top[i].id;
    }
    return top.back().id;
}

int32_t Engine::sample_from_logits(const float *logits, size_t vocab,
                                   const SamplingParams &samp,
                                   const uint8_t *seen_bitset,
                                   std::mt19937_64 &rng) {
    if (samp.greedy || samp.temperature <= 0.0f) {
        float best_v = -std::numeric_limits<float>::infinity();
        int32_t best_id = 0;
        for (size_t i = 0; i < vocab; ++i) {
            float v = apply_rep_penalty_scalar(logits[i], int32_t(i), samp.repetition_penalty, seen_bitset);
            if (v > best_v) { best_v = v; best_id = int32_t(i); }
        }
        return best_id;
    }
    const size_t k = size_t(std::max(1, std::min<int>(samp.top_k, int(vocab))));
    std::vector<neon::TopCandidate> top;
    top.reserve(k + 1);
    for (size_t i = 0; i < vocab; ++i) {
        float v = apply_rep_penalty_scalar(logits[i], int32_t(i), samp.repetition_penalty, seen_bitset);
        if (top.size() < k) {
            top.push_back({int32_t(i), v});
            if (top.size() == k) {
                std::sort(top.begin(), top.end(), [](const neon::TopCandidate &a, const neon::TopCandidate &b) {
                    return a.logit != b.logit ? a.logit > b.logit : a.id < b.id;
                });
            }
        } else if (v > top.back().logit || (v == top.back().logit && int32_t(i) < top.back().id)) {
            top.back() = {int32_t(i), v};
            size_t j = k - 1;
            while (j > 0 && (top[j].logit > top[j - 1].logit ||
                             (top[j].logit == top[j - 1].logit && top[j].id < top[j - 1].id))) {
                std::swap(top[j], top[j - 1]);
                --j;
            }
        }
    }
    return sample_from_topk(top, samp, rng);
}

int32_t Engine::run_lm_head_single(Session &sess, const float *x, const SamplingParams &samp,
                                   StepTiming *timing, const CheckpointDumper *dumper) {
    const float eps = model_->meta().rms_norm_eps;
    float h_norm[kHiddenSize];
    if (opts_.backend == Backend::ScalarFP32) {
        rms_norm_scalar_f32(x, model_->output_norm->f32(), h_norm, kHiddenSize, eps);
    } else {
        neon::rms_norm_f32(x, model_->output_norm->f32(), h_norm, kHiddenSize, eps);
    }
    if (dumper && dumper->enabled) dumper->save_f32("final_norm_last", h_norm, kHiddenSize);

    const bool use_rep = (!samp.greedy && samp.repetition_penalty != 1.0f);
    if (use_rep) build_seen_bitset(sess, 0, nullptr);
    const uint8_t *seen_ptr = use_rep ? seen_bitset_.data() : nullptr;

    float *full_logits = (opts_.keep_full_logits || (dumper && dumper->enabled)) ? sess.logits.data() : nullptr;
    auto t0 = std::chrono::steady_clock::now();
    int32_t next_id = 0;

    if (opts_.backend == Backend::ScalarFP32) {
        matvec_scalar_f32(*model_->token_embd, h_norm, sess.logits.data());
        if (timing) timing->lm_head_ms += ms_since(t0);
        if (dumper && dumper->enabled) dumper->save_f32("logits_last", sess.logits.data(), kVocabSize);
        return sample_from_logits(sess.logits.data(), kVocabSize, samp, seen_ptr, sess.rng());
    }

    std::vector<neon::TopCandidate> top;
    const bool greedy_fast = samp.greedy || samp.temperature <= 0.0f;

    const neon::PackedQ6_8 *p6_8 = nullptr;
    const neon::PackedQ6K8 *p6k8 = nullptr;
    const neon::PackedQ6K6 *p6k6 = nullptr;
    if (pack_mmap_) {
        const auto *hdr = reinterpret_cast<const PackCacheHeader *>(pack_mmap_);
        if (active_head_layout_ == HeadLayout::PackedQ6_8)
            p6_8 = reinterpret_cast<const neon::PackedQ6_8 *>(pack_mmap_ + hdr->head_offset);
        else if (active_head_layout_ == HeadLayout::PackedQ6K8)
            p6k8 = reinterpret_cast<const neon::PackedQ6K8 *>(pack_mmap_ + hdr->head_offset);
        else if (active_head_layout_ == HeadLayout::PackedQ6K6)
            p6k6 = reinterpret_cast<const neon::PackedQ6K6 *>(pack_mmap_ + hdr->head_offset);
    } else {
        if (!head_q6_8_.empty()) p6_8 = head_q6_8_.data();
        else if (!head_q6k8_.empty()) p6k8 = head_q6k8_.data();
        else if (!head_q6k6_.empty()) p6k6 = head_q6k6_.data();
    }

    if (p6_8) {
        neon::quantize_a8(h_norm, a8_h_[0].data(), kHiddenSize);
        next_id = neon::lm_head_q6_8_m1(p6_8, kVocabSize, kHiddenSize, a8_h_[0].data(),
                                        greedy_fast, samp.top_k, samp.repetition_penalty, seen_ptr,
                                        greedy_fast ? nullptr : &top, full_logits, *pool_);
    } else if (p6k8) {
        neon::quantize_a8k(h_norm, a8k_h_[0].data(), kHiddenSize);
        next_id = neon::lm_head_q6k8_m1(p6k8, kVocabSize, kHiddenSize, a8k_h_[0].data(),
                                        greedy_fast, samp.top_k, samp.repetition_penalty, seen_ptr,
                                        greedy_fast ? nullptr : &top, full_logits, *pool_);
    } else if (p6k6) {
        neon::quantize_a8k(h_norm, a8k_h_[0].data(), kHiddenSize);
        next_id = neon::lm_head_q6k6_m1(p6k6, kVocabSize, kHiddenSize, a8k_h_[0].data(),
                                        greedy_fast, samp.top_k, samp.repetition_penalty, seen_ptr,
                                        greedy_fast ? nullptr : &top, full_logits, *pool_);
    } else {
        neon::quantize_a8(h_norm, a8_h_[0].data(), kHiddenSize);
        next_id = neon::lm_head_q6_raw_a8_m1(*model_->token_embd, a8_h_[0].data(),
                                             greedy_fast, samp.top_k, samp.repetition_penalty, seen_ptr,
                                             greedy_fast ? nullptr : &top, full_logits, *pool_);
    }
    if (timing) timing->lm_head_ms += ms_since(t0);
    if (dumper && dumper->enabled && full_logits) dumper->save_f32("logits_last", full_logits, kVocabSize);

    if (!greedy_fast) {
        next_id = sample_from_topk(top, samp, sess.rng());
    }
    return next_id;
}

void Engine::run_lm_head_batch_argmax(Session &sess, int M, const float *const xs[4],
                                      int32_t out_ids[4], StepTiming *timing) {
    (void)sess;
    const float eps = model_->meta().rms_norm_eps;
    auto t0 = std::chrono::steady_clock::now();

    if (opts_.backend == Backend::ScalarFP32) {
        for (int m = 0; m < M; ++m) {
            float h_norm[kHiddenSize];
            rms_norm_scalar_f32(xs[m], model_->output_norm->f32(), h_norm, kHiddenSize, eps);
            matvec_scalar_f32(*model_->token_embd, h_norm, sess.logits.data());
            float bv = -std::numeric_limits<float>::infinity();
            int32_t bi = 0;
            for (int i = 0; i < kVocabSize; ++i) {
                if (sess.logits[size_t(i)] > bv) { bv = sess.logits[size_t(i)]; bi = i; }
            }
            out_ids[m] = bi;
        }
        if (timing) timing->lm_head_ms += ms_since(t0);
        return;
    }

    const neon::PackedQ6_8 *p6_8 = nullptr;
    const neon::PackedQ6K8 *p6k8 = nullptr;
    const neon::PackedQ6K6 *p6k6 = nullptr;
    if (pack_mmap_) {
        const auto *hdr = reinterpret_cast<const PackCacheHeader *>(pack_mmap_);
        if (active_head_layout_ == HeadLayout::PackedQ6_8)
            p6_8 = reinterpret_cast<const neon::PackedQ6_8 *>(pack_mmap_ + hdr->head_offset);
        else if (active_head_layout_ == HeadLayout::PackedQ6K8)
            p6k8 = reinterpret_cast<const neon::PackedQ6K8 *>(pack_mmap_ + hdr->head_offset);
        else if (active_head_layout_ == HeadLayout::PackedQ6K6)
            p6k6 = reinterpret_cast<const neon::PackedQ6K6 *>(pack_mmap_ + hdr->head_offset);
    } else {
        if (!head_q6_8_.empty()) p6_8 = head_q6_8_.data();
        else if (!head_q6k8_.empty()) p6k8 = head_q6k8_.data();
        else if (!head_q6k6_.empty()) p6k6 = head_q6k6_.data();
    }

    const neon::BlockA8 *a8_ptrs[4];
    const neon::BlockA8K *a8k_ptrs[4];
    for (int m = 0; m < M; ++m) {
        neon::rms_norm_f32(xs[m], model_->output_norm->f32(), bu_[m].data(), kHiddenSize, eps);
        if (p6_8 || (!p6k8 && !p6k6)) {
            neon::quantize_a8(bu_[m].data(), a8_h_[m].data(), kHiddenSize);
            a8_ptrs[m] = a8_h_[m].data();
        } else {
            neon::quantize_a8k(bu_[m].data(), a8k_h_[m].data(), kHiddenSize);
            a8k_ptrs[m] = a8k_h_[m].data();
        }
    }

    if (p6_8) {
        neon::lm_head_q6_8_batch_argmax(p6_8, kVocabSize, kHiddenSize, M, a8_ptrs, out_ids, *pool_);
    } else if (p6k8) {
        neon::lm_head_q6k8_batch_argmax(p6k8, kVocabSize, kHiddenSize, M, a8k_ptrs, out_ids, *pool_);
    } else if (p6k6) {
        neon::lm_head_q6k6_batch_argmax(p6k6, kVocabSize, kHiddenSize, M, a8k_ptrs, out_ids, *pool_);
    } else {
        for (int m = 0; m < M; ++m) {
            out_ids[m] = neon::lm_head_q6_raw_a8_m1(*model_->token_embd, a8_ptrs[m],
                                                    true, 1, 1.0f, nullptr, nullptr, nullptr, *pool_);
        }
    }
    if (timing) timing->lm_head_ms += ms_since(t0);
}

int32_t Engine::prefill(Session &sess,
                        const std::vector<int32_t> &ids,
                        const SamplingParams &samp,
                        bool compute_logits,
                        StepTiming *timing,
                        const CheckpointDumper *dumper) {
    if (ids.empty()) return -1;
    const int N = int(ids.size());
    // P0.3: In Auto KV mode, split any prefill crossing threshold T so positions 0..T-1
    // finish all 24 layers in FP16, promote at exact committed pos == T, and positions >= T run in Q8.
    const int T = sess.kv_q8_threshold();
    if (sess.kv_precision() == KvPrecision::Auto && !sess.global_is_q8() &&
        sess.pos() < T && sess.pos() + N > T) {
        const int first_n = T - sess.pos();
        prefill_span(sess, ids.data(), first_n, samp, false, timing, nullptr);
        return prefill_span(sess, ids.data() + first_n, N - first_n, samp, compute_logits, timing, dumper);
    }
    return prefill_span(sess, ids.data(), N, samp, compute_logits, timing, dumper);
}

int32_t Engine::prefill_span(Session &sess,
                             const int32_t *ids,
                             int N,
                             const SamplingParams &samp,
                             bool compute_logits,
                             StepTiming *timing,
                             const CheckpointDumper *dumper) {
    if (N <= 0) return -1;
    auto t_all = std::chrono::steady_clock::now();
    StepTiming local_t{};
    StepTiming *tp = timing ? &local_t : nullptr;

    sess.set_compute_signature(uint32_t(opts_.backend), kComputeMathVersion);
    const int pos0 = sess.pos();
    sess.ensure_global_capacity(pos0 + N);

    const bool do_dump = (dumper && dumper->enabled);
    const bool use_prune = (opts_.prune_tail_layers && compute_logits && !do_dump && N > 7);
    const int chunk_w = (opts_.backend == Backend::ScalarFP32 || do_dump) ? 1 : opts_.chunk_size;

    // Last token hidden state after layer 23
    std::vector<float> last_h(kHiddenSize);
    // When pruning across chunks, keep the last 7 tokens' layer-21 outputs until the end of the whole prompt!
    const int tail_start = use_prune ? (N - 7) : N;
    std::vector<std::vector<float>> tail7_h;
    if (use_prune) tail7_h.resize(7, std::vector<float>(kHiddenSize));

    // Build chunk width schedule for this span (strictly <= kMaxBatch = 16).
    // P3.3: Adaptive tail scheduling avoids leaving tiny B=1..3 tails that scan full model weights alone.
    std::vector<int> chunk_sizes;
    if (opts_.prefill_adaptive_tail && chunk_w >= 4 && N > chunk_w) {
        int rem = N;
        while (rem > 0) {
            if (rem <= chunk_w) {
                chunk_sizes.push_back(rem);
                rem = 0;
            } else if (rem <= kMaxBatch && (rem - chunk_w) <= 4) {
                // Merge trailing 1..4 remainder into previous chunk (e.g. 8+1->9, 8+4->12) to save 1 full weight pass!
                chunk_sizes.push_back(rem);
                rem = 0;
            } else if (chunk_w > 8 && rem < 2 * chunk_w && (rem - chunk_w) <= 3) {
                // Split e.g. 17 -> 9+8, 18 -> 10+8, 19 -> 11+8 instead of 16+1/2/3!
                int second = 8;
                int first = rem - second;
                chunk_sizes.push_back(first);
                chunk_sizes.push_back(second);
                rem = 0;
            } else {
                chunk_sizes.push_back(chunk_w);
                rem -= chunk_w;
            }
        }
    } else {
        for (int off = 0; off < N; off += chunk_w) {
            chunk_sizes.push_back(std::min(chunk_w, N - off));
        }
    }

    int off = 0;
    for (int B : chunk_sizes) {
        const int chunk_pos0 = pos0 + off;
        float *x_ptrs[kMaxBatch];
        for (int b = 0; b < B; ++b) {
            lookup_embed(ids[size_t(off + b)], bx_[b].data());
            x_ptrs[b] = bx_[b].data();
            if (do_dump && (off + b == N - 1)) {
                dumper->save_f32("embed_last", bx_[b].data(), kHiddenSize);
            }
        }

        if (opts_.backend == Backend::ScalarFP32 || B == 1) {
            for (int b = 0; b < B; ++b) {
                const int idx = off + b;
                const int abs_pos = pos0 + idx;
                const int last_l = use_prune ? 22 : kNumLayers;
                for (int l = 0; l < last_l; ++l) {
                    if (opts_.backend == Backend::ScalarFP32) {
                        run_layer_scalar_single(sess, l, abs_pos, false, 0, bx_[b].data(), tp, dumper, idx, N);
                    } else {
                        run_layer_neon_single(sess, l, abs_pos, false, 0, bx_[b].data(), tp, dumper, idx, N);
                    }
                }
                if (use_prune) {
                    if (idx < tail_start) {
                        float *p1[1] = {bx_[b].data()};
                        run_layer22_kv_only(sess, abs_pos, 1, p1, tp);
                    } else {
                        std::memcpy(tail7_h[size_t(idx - tail_start)].data(), bx_[b].data(), kHiddenSize * sizeof(float));
                    }
                } else if (idx == N - 1) {
                    std::memcpy(last_h.data(), bx_[b].data(), kHiddenSize * sizeof(float));
                }
                sess.commit_token_id(abs_pos, ids[size_t(idx)]);
            }
        } else {
            // Layer-major batched prefill across B tokens!
            const int last_l = use_prune ? 22 : kNumLayers;
            for (int l = 0; l < last_l; ++l) {
                run_layer_neon_batch(sess, l, chunk_pos0, B, false, x_ptrs, tp);
            }
            if (use_prune) {
                // Split chunk into early (< tail_start) and tail (>= tail_start)
                int early_b = std::max(0, std::min(B, tail_start - off));
                if (early_b > 0) {
                    run_layer22_kv_only(sess, chunk_pos0, early_b, x_ptrs, tp);
                }
                for (int b = early_b; b < B; ++b) {
                    std::memcpy(tail7_h[size_t(off + b - tail_start)].data(), bx_[b].data(), kHiddenSize * sizeof(float));
                }
            } else if (off + B == N) {
                std::memcpy(last_h.data(), bx_[B - 1].data(), kHiddenSize * sizeof(float));
            }
            for (int b = 0; b < B; ++b) {
                sess.commit_token_id(chunk_pos0 + b, ids[size_t(off + b)]);
            }
        }
        off += B;
    }

    if (use_prune) {
        // Now run full Layer 22 on the final 7 positions (N-7 .. N-1),
        // then Layer 23 hist-only on the 6 preceding positions (N-7 .. N-2),
        // then full Layer 23 on the final position (N-1)!
        float *t7_ptrs[7];
        for (int i = 0; i < 7; ++i) t7_ptrs[i] = tail7_h[size_t(i)].data();
        const int tail_pos0 = pos0 + tail_start;

        if (opts_.backend == Backend::ScalarFP32) {
            for (int i = 0; i < 7; ++i) {
                run_layer_scalar_single(sess, 22, tail_pos0 + i, false, 0, t7_ptrs[i], tp, nullptr, 0, 1);
            }
            run_layer23_hist_only(sess, tail_pos0, 6, t7_ptrs, tp);
            run_layer_scalar_single(sess, 23, tail_pos0 + 6, false, 0, t7_ptrs[6], tp, nullptr, 0, 1);
        } else {
            run_layer_neon_batch(sess, 22, tail_pos0, 7, false, t7_ptrs, tp);
            run_layer23_hist_only(sess, tail_pos0, 6, t7_ptrs, tp);
            run_layer_neon_single(sess, 23, tail_pos0 + 6, false, 0, t7_ptrs[6], tp, nullptr, 0, 1);
        }
        std::memcpy(last_h.data(), t7_ptrs[6], kHiddenSize * sizeof(float));
    }

    sess.maybe_promote_global_q8(sess.pos());

    int32_t next_id = -1;
    if (compute_logits) {
        next_id = run_lm_head_single(sess, last_h.data(), samp, tp, dumper);
        if (samp.greedy) sess.set_last_greedy_state(next_id);
        else sess.clear_last_greedy_state();
    } else {
        sess.clear_last_greedy_state();
    }

    if (timing) {
        local_t.total_ms = ms_since(t_all);
        local_t.other_ms = std::max(0.0, local_t.total_ms - local_t.ffn_ms - local_t.conv_proj_ms -
                                             local_t.attn_proj_ms - local_t.gqa_ms - local_t.lm_head_ms);
        timing->ffn_ms += local_t.ffn_ms;
        timing->ffn_gu_ms += local_t.ffn_gu_ms;
        timing->ffn_down_ms += local_t.ffn_down_ms;
        timing->conv_proj_ms += local_t.conv_proj_ms;
        timing->attn_proj_ms += local_t.attn_proj_ms;
        timing->gqa_ms += local_t.gqa_ms;
        timing->lm_head_ms += local_t.lm_head_ms;
        timing->other_ms += local_t.other_ms;
        timing->total_ms += local_t.total_ms;
    }
    return next_id;
}

int32_t Engine::decode_step(Session &sess, int32_t token_id, const SamplingParams &samp, StepTiming *timing) {
    auto t_all = std::chrono::steady_clock::now();
    StepTiming local_t{};
    StepTiming *tp = timing ? &local_t : nullptr;

    sess.set_compute_signature(uint32_t(opts_.backend), kComputeMathVersion);
    const int abs_pos = sess.pos();
    sess.ensure_global_capacity(abs_pos + 1);

    lookup_embed(token_id, sess.x.data());
    for (int l = 0; l < kNumLayers; ++l) {
        if (opts_.backend == Backend::ScalarFP32) {
            run_layer_scalar_single(sess, l, abs_pos, false, 0, sess.x.data(), tp, nullptr, 0, 1);
        } else {
            run_layer_neon_single(sess, l, abs_pos, false, 0, sess.x.data(), tp, nullptr, 0, 1);
        }
    }
    sess.commit_token_id(abs_pos, token_id);
    sess.maybe_promote_global_q8(sess.pos());

    int32_t next_id = run_lm_head_single(sess, sess.x.data(), samp, tp, nullptr);
    if (samp.greedy) sess.set_last_greedy_state(next_id);
    else sess.clear_last_greedy_state();

    if (timing) {
        local_t.total_ms = ms_since(t_all);
        local_t.other_ms = std::max(0.0, local_t.total_ms - local_t.ffn_ms - local_t.conv_proj_ms -
                                             local_t.attn_proj_ms - local_t.gqa_ms - local_t.lm_head_ms);
        timing->ffn_ms += local_t.ffn_ms;
        timing->ffn_gu_ms += local_t.ffn_gu_ms;
        timing->ffn_down_ms += local_t.ffn_down_ms;
        timing->conv_proj_ms += local_t.conv_proj_ms;
        timing->attn_proj_ms += local_t.attn_proj_ms;
        timing->gqa_ms += local_t.gqa_ms;
        timing->lm_head_ms += local_t.lm_head_ms;
        timing->other_ms += local_t.other_ms;
        timing->total_ms += local_t.total_ms;
    }
    return next_id;
}

void Engine::verify_staged(Session &sess, const int32_t *tokens, int M,
                           const SamplingParams &samp, int32_t *next_out, StepTiming *timing) {
    if (M < 1 || M > kMaxVerifyM) throw std::runtime_error("verify_staged requires 1 <= M <= 4");
    if (!samp.greedy && samp.temperature > 0.0f) {
        throw std::runtime_error("verify_staged currently supports greedy decoding only");
    }
    if (sess.kv_precision() == KvPrecision::Auto && !sess.global_is_q8() &&
        sess.pos() < sess.kv_q8_threshold() && sess.pos() + M > sess.kv_q8_threshold()) {
        throw std::runtime_error("verify_staged cannot cross Auto KV Q8 threshold; clamp M <= T - pos");
    }
    auto t_all = std::chrono::steady_clock::now();
    StepTiming local_t{};
    StepTiming *tp = timing ? &local_t : nullptr;

    sess.set_compute_signature(uint32_t(opts_.backend), kComputeMathVersion);
    sess.begin_stage(M, tokens);
    const int abs_pos0 = sess.pos();

    float *x_ptrs[4];
    const float *cx_ptrs[4];
    for (int m = 0; m < M; ++m) {
        lookup_embed(tokens[m], bx_[m].data());
        x_ptrs[m] = bx_[m].data();
        cx_ptrs[m] = bx_[m].data();
    }

    if (opts_.backend == Backend::ScalarFP32) {
        for (int m = 0; m < M; ++m) {
            for (int l = 0; l < kNumLayers; ++l) {
                run_layer_scalar_single(sess, l, abs_pos0 + m, true, m, bx_[m].data(), tp, nullptr, 0, 1);
            }
        }
    } else {
        for (int l = 0; l < kNumLayers; ++l) {
            run_layer_neon_batch(sess, l, abs_pos0, M, true, x_ptrs, tp);
        }
    }

    if (samp.greedy || samp.temperature <= 0.0f) {
        run_lm_head_batch_argmax(sess, M, cx_ptrs, next_out, tp);
    } else {
        for (int m = 0; m < M; ++m) {
            next_out[m] = run_lm_head_single(sess, cx_ptrs[m], samp, tp, nullptr);
        }
    }

    if (timing) {
        local_t.total_ms = ms_since(t_all);
        local_t.other_ms = std::max(0.0, local_t.total_ms - local_t.ffn_ms - local_t.conv_proj_ms -
                                             local_t.attn_proj_ms - local_t.gqa_ms - local_t.lm_head_ms);
        timing->ffn_ms += local_t.ffn_ms;
        timing->ffn_gu_ms += local_t.ffn_gu_ms;
        timing->ffn_down_ms += local_t.ffn_down_ms;
        timing->conv_proj_ms += local_t.conv_proj_ms;
        timing->attn_proj_ms += local_t.attn_proj_ms;
        timing->gqa_ms += local_t.gqa_ms;
        timing->lm_head_ms += local_t.lm_head_ms;
        timing->other_ms += local_t.other_ms;
        timing->total_ms += local_t.total_ms;
    }
}

Engine::GenerateResult Engine::generate_from_prompt(
    Session &sess,
    const Tokenizer &tok,
    const std::vector<int32_t> &prompt_ids,
    int max_tokens,
    const SamplingParams &samp,
    int spec_lookup,
    bool prompt_starts_in_thinking,
    const std::function<bool(const std::string &, int32_t)> &on_piece,
    const std::function<void(int32_t, bool)> &on_prefill_done,
    StepTiming *prefill_timing,
    StepTiming *decode_timing,
    const CheckpointDumper *dumper,
    PrefixSnapshotCache *prefix_cache) {

    GenerateResult res;
    auto t_start = std::chrono::steady_clock::now();
    if (prompt_ids.empty()) return res;

    // Prefix reuse check: for hybrid Conv+SWA models, can ONLY reuse if prompt_ids starts
    // with the ENTIRE committed session history (never mid-truncate without a snapshot!).
    sess.set_compute_signature(uint32_t(opts_.backend), kComputeMathVersion);
    const auto &cur_toks = sess.tokens();
    bool can_reuse = (!cur_toks.empty() && int(prompt_ids.size()) >= sess.pos());
    if (can_reuse) {
        for (int i = 0; i < sess.pos(); ++i) {
            if (cur_toks[size_t(i)] != prompt_ids[size_t(i)]) { can_reuse = false; break; }
        }
    }
    if (can_reuse && sess.pos() == int(prompt_ids.size()) && !(sess.has_last_state() && samp.greedy)) {
        can_reuse = false;
    }
    if (!can_reuse) {
        sess.reset();
        if (prefix_cache) {
            (void)prefix_cache->restore_longest_prefix(sess, prompt_ids, samp.greedy);
        }
    }
    res.restored_tokens = sess.pos();

    auto t_pf0 = std::chrono::steady_clock::now();
    int32_t next_id = -1;
    if (res.restored_tokens == int(prompt_ids.size()) && sess.has_last_state() && samp.greedy) {
        res.exact_prefix_hit = true;
        next_id = sess.last_greedy_id();
    } else if (res.restored_tokens < int(prompt_ids.size())) {
        std::vector<int32_t> suffix(prompt_ids.begin() + res.restored_tokens, prompt_ids.end());
        next_id = prefill(sess, suffix, samp, true, prefill_timing, dumper);
    } else {
        // Exact prefix hit but non-greedy or missing last state -> must cold-recompute to get exact logits
        sess.reset();
        res.restored_tokens = 0;
        next_id = prefill(sess, prompt_ids, samp, true, prefill_timing, dumper);
    }
    res.prefill_ms = ms_since(t_pf0);
    res.first_token_ms = ms_since(t_start);
    res.first_next_id = next_id;

    if (on_prefill_done) on_prefill_done(next_id, res.exact_prefix_hit);
    if (max_tokens <= 0 || next_id < 0) {
        res.total_ms = ms_since(t_start);
        return res;
    }

    Utf8StreamDecoder decoder(tok, true);
    bool in_thinking = prompt_starts_in_thinking;
    bool got_visible = false;
    bool stopped = false;

    auto emit_token = [&](int32_t tid) -> bool {
        if (tok.is_stop_token(tid)) { stopped = true; return false; }
        res.generated_ids.push_back(tid);
        res.generated_tokens++;
        std::string piece = decoder.push(tid);
        if (tid == tok.think_start_id()) in_thinking = true;
        else if (tid == tok.think_end_id()) in_thinking = false;
        if (!piece.empty()) {
            res.text += piece;
            if (!in_thinking && tid != tok.think_end_id() && tid != tok.think_start_id()) {
                res.visible_text += piece;
                if (!got_visible) {
                    got_visible = true;
                    res.first_visible_ms = ms_since(t_start);
                }
            }
            if (on_piece && !on_piece(piece, tid)) {
                stopped = true;
                return false;
            }
        }
        if (res.generated_tokens >= max_tokens) { stopped = true; return false; }
        return true;
    };

    // Emit the first token produced by prefill (excluded from decode_ms per LFM3_PLAN 8.2!)
    if (!emit_token(next_id)) {
        std::string tail = decoder.flush();
        if (!tail.empty()) {
            res.text += tail;
            if (!in_thinking) res.visible_text += tail;
            if (on_piece) on_piece(tail, -1);
        }
        res.total_ms = ms_since(t_start);
        return res;
    }

    LookupDraft drafter;
    drafter.max_draft = (samp.greedy && spec_lookup > 0) ? std::min(spec_lookup, 3) : 0;

    auto t_dec0 = std::chrono::steady_clock::now();
    int32_t cur_tok = next_id;

    while (!stopped && sess.pos() < sess.max_context()) {
        int32_t draft[3];
        int k = 0;
        if (drafter.max_draft > 0) {
            int rem_out = max_tokens - res.generated_tokens;
            int rem_ctx = sess.max_context() - sess.pos() - 1;
            int max_k = std::min({drafter.max_draft, rem_out - 1, rem_ctx});
            if (sess.kv_precision() == KvPrecision::Auto && !sess.global_is_q8() &&
                sess.pos() < sess.kv_q8_threshold()) {
                max_k = std::min(max_k, (sess.kv_q8_threshold() - sess.pos()) - 1);
            }
            if (max_k > 0) {
                k = drafter.propose(sess.tokens(), cur_tok, draft);
                if (k > max_k) k = max_k;
            }
        }

        if (k > 0) {
            int32_t batch_in[4] = {cur_tok, 0, 0, 0};
            for (int i = 0; i < k; ++i) batch_in[1 + i] = draft[i];
            int32_t target_out[4] = {-1, -1, -1, -1};
            verify_staged(sess, batch_in, 1 + k, samp, target_out, decode_timing);
            res.spec_rounds++;
            res.spec_proposed += k;

            int accepted = 0;
            while (accepted < k && target_out[accepted] == draft[accepted]) {
                ++accepted;
            }
            res.spec_accepted += accepted;

            // Emit accepted draft tokens + target correction token (stopping early on EOS / cancel / max_tokens)
            int committed = 1;  // always commit cur_tok (batch_in[0])
            int32_t last_emitted = -1;
            for (int i = 0; i < accepted; ++i) {
                if (!emit_token(draft[i])) {
                    // Stop right after the emitted/stopped token!
                    // Note: if draft[i] was EOS or cancelled, do NOT commit draft[i] as input.
                    break;
                }
                committed = 1 + i + 1;  // draft[i] was emitted AND we will consume it via committed stage
                last_emitted = draft[i];
            }
            if (!stopped) {
                int32_t corr = target_out[accepted];
                if (emit_token(corr)) {
                    cur_tok = corr;
                    sess.commit_stage(committed, corr);
                } else {
                    // corr was EOS or reached max_tokens or cancelled: commit only consumed inputs
                    sess.commit_stage(committed, tok.is_stop_token(corr) ? corr : -1);
                }
            } else {
                // Stopped inside accepted loop: commit only already-consumed positions (1 + i)
                sess.commit_stage(std::min(committed, 1 + accepted), -1);
                (void)last_emitted;
            }
        } else {
            int32_t nxt = decode_step(sess, cur_tok, samp, decode_timing);
            if (!emit_token(nxt)) break;
            cur_tok = nxt;
        }
    }

    res.decode_ms = ms_since(t_dec0);
    std::string tail = decoder.flush();
    if (!tail.empty()) {
        res.text += tail;
        if (!in_thinking) {
            res.visible_text += tail;
            if (!got_visible) res.first_visible_ms = ms_since(t_start);
        }
        if (on_piece) on_piece(tail, -1);
    }
    res.total_ms = ms_since(t_start);
    return res;
}

}  // namespace lfm3

