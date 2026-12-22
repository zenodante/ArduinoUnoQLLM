// LFM3-1.7B Adreno 702 Vulkan Compute Validation Probe (G0 / G1 / G2 / G3)
// Implements docs/lfm3-gpu-validation-plan.md §3 & §6:
//   --stage caps  : G0 device/limits/memory/timestamps + 100x RW verify + latency + bandwidth contention
//   --stage check : G1 bit-layout, exact integer dot, FP32 Gate/Up/SiLU/A8/Down & LM Head numerical check
//   --stage ffn   : G2 CPU NEON vs GPU Vulkan ABBA FFN benchmark (1 layer & 24-layer rotated, modular & fused)
//   --stage head  : G3 CPU NEON vs GPU Vulkan ABBA Tied LM Head benchmark (PackedQ6_8 & raw Q6_K)

#include "bench/lfm3_vk/runtime.hpp"
#include "bench/lfm3_vk/shaders_spv.hpp"
#include "cpu/thread_pool.hpp"
#include "kernels/neon/lfm3_kernels.hpp"
#include "kernels/scalar/dequant.hpp"
#include "lfm3/model_view.hpp"

#include <algorithm>
#include <atomic>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <iomanip>
#include <iostream>
#include <numeric>
#include <random>
#include <sstream>
#include <string>
#include <sys/stat.h>
#include <thread>
#include <vector>

using namespace lfm3;
using namespace lfm3::neon;
using namespace lfm3_vk;

namespace {

static double now_ms() {
    using clk = std::chrono::steady_clock;
    return std::chrono::duration<double, std::milli>(clk::now().time_since_epoch()).count();
}

static uint64_t fnv1a_bytes(const void *p, size_t n) {
    const uint8_t *b = static_cast<const uint8_t *>(p);
    uint64_t h = 14695981039346656037ULL;
    for (size_t i = 0; i < n; ++i) {
        h ^= b[i];
        h *= 1099511628211ULL;
    }
    return h;
}

static void mkdir_p(const std::string &path) {
    if (path.empty()) return;
    std::string cur;
    for (size_t i = 0; i < path.size(); ++i) {
        cur.push_back(path[i]);
        if (path[i] == '/' || i + 1 == path.size()) {
            ::mkdir(cur.c_str(), 0755);
        }
    }
}

static std::vector<int> parse_int_list(const std::string &s, int max_val = -1) {
    std::vector<int> out;
    if (s == "all" && max_val > 0) {
        for (int i = 0; i < max_val; ++i) out.push_back(i);
        return out;
    }
    std::stringstream ss(s);
    std::string tok;
    while (std::getline(ss, tok, ',')) {
        if (!tok.empty()) out.push_back(std::atoi(tok.c_str()));
    }
    return out;
}

struct ErrStats {
    double rel_l2 = 0.0;
    double max_abs = 0.0;
    double ref_norm = 0.0;
    bool has_nan_inf = false;
    size_t worst_idx = 0;
};

static ErrStats compare_f32(const float *ref, const float *got, size_t n) {
    ErrStats e{};
    double diff2 = 0.0, ref2 = 0.0;
    for (size_t i = 0; i < n; ++i) {
        if (!std::isfinite(got[i]) || !std::isfinite(ref[i])) {
            e.has_nan_inf = true;
            e.worst_idx = i;
            continue;
        }
        double d = double(got[i]) - double(ref[i]);
        double ad = std::fabs(d);
        if (ad > e.max_abs) {
            e.max_abs = ad;
            e.worst_idx = i;
        }
        diff2 += d * d;
        ref2 += double(ref[i]) * double(ref[i]);
    }
    e.ref_norm = std::sqrt(ref2);
    e.rel_l2 = (e.ref_norm > 0.0) ? (std::sqrt(diff2) / e.ref_norm) : std::sqrt(diff2);
    return e;
}

struct BenchStats {
    double mean = 0.0;
    double p50 = 0.0;
    double p95 = 0.0;
    double max_v = 0.0;
};

static BenchStats summarize(std::vector<double> xs) {
    BenchStats s{};
    if (xs.empty()) return s;
    double sum = 0.0;
    for (double v : xs) sum += v;
    s.mean = sum / double(xs.size());
    std::sort(xs.begin(), xs.end());
    s.p50 = xs[xs.size() / 2];
    size_t p95_i = std::min(xs.size() - 1, size_t(std::lround(0.95 * double(xs.size() - 1))));
    s.p95 = xs[p95_i];
    s.max_v = xs.back();
    return s;
}

static void write_manifest(const std::string &out_dir, const Runtime &rt,
                           const std::string &stage, const std::string &model_path,
                           int threads, bool pin, const ModelView *mv) {
    if (out_dir.empty()) return;
    mkdir_p(out_dir);
    std::ofstream f(out_dir + "/manifest.json");
    if (!f) return;
    f << "{\n";
    f << "  \"stage\": \"" << stage << "\",\n";
    f << "  \"model_path\": \"" << model_path << "\",\n";
    if (mv) {
        char fp[32];
        std::snprintf(fp, sizeof(fp), "0x%016llx", (unsigned long long)mv->fingerprint());
        f << "  \"model_fingerprint\": \"" << fp << "\",\n";
    }
    f << "  \"threads\": " << threads << ",\n";
    f << "  \"pin\": " << (pin ? "true" : "false") << ",\n";
    f << "  \"shaders\": {\n";
    for (size_t i = 0; i < sizeof(spv::kAllShaders) / sizeof(spv::kAllShaders[0]); ++i) {
        const auto &s = spv::kAllShaders[i];
        f << "    \"" << s.name << "\": {\"words\": " << s.word_count
          << ", \"sha256\": \"" << s.sha256 << "\"}"
          << (i + 1 < sizeof(spv::kAllShaders) / sizeof(spv::kAllShaders[0]) ? "," : "") << "\n";
    }
    f << "  },\n";
    f << "  \"device\": " << rt.format_caps_json() << "\n";
    f << "}\n";
}

struct CsvLogger {
    std::ofstream f;
    bool active = false;

    void open(const std::string &path, bool append = false) {
        if (path.empty()) return;
        bool exists = false;
        {
            std::ifstream check(path);
            exists = check.good() && check.peek() != std::ifstream::traits_type::eof();
        }
        f.open(path, append ? (std::ios::out | std::ios::app) : std::ios::out);
        active = f.good();
        if (active && (!append || !exists)) {
            f << "stage,scenario,layer,rows,layout,backend,trial,input_hash,gpu_ms,host_ms,quant_ms,rel_l2,max_abs,status\n";
        }
    }

    void row(const char *stage, const char *scenario, int layer, int rows,
             const char *layout, const char *backend, int trial, uint64_t in_hash,
             double gpu_ms, double host_ms, double quant_ms,
             double rel_l2, double max_abs, const char *status) {
        if (!active) return;
        char hbuf[32];
        std::snprintf(hbuf, sizeof(hbuf), "0x%016llx", (unsigned long long)in_hash);
        f << stage << "," << scenario << "," << layer << "," << rows << ","
          << layout << "," << backend << "," << trial << "," << hbuf << ","
          << std::fixed << std::setprecision(4)
          << gpu_ms << "," << host_ms << "," << quant_ms << ","
          << std::scientific << std::setprecision(4)
          << rel_l2 << "," << max_abs << "," << status << "\n";
    }
};

// CPU scalar integer dot reference for exact G1 bit-layout & integer dot verification
static void cpu_q4_super8_idot_ref(const PackedQ4Super8 *sp, int n_sp, const BlockA8 *a8,
                                   int32_t out_idot[4][64]) {
    for (int s = 0; s < n_sp; ++s) {
        for (int b = 0; b < 8; ++b) {
            const int blk = s * 8 + b;
            const BlockA8 &xb = a8[blk];
            for (int r = 0; r < 4; ++r) {
                int32_t acc = 0;
                const uint8_t *w = sp[s].w[b][r];
                for (int i = 0; i < 16; ++i) {
                    int lo = int(w[i] & 0x0Fu);
                    int hi = int(w[i] >> 4u);
                    acc += lo * int(xb.q[i]) + hi * int(xb.q[i + 16]);
                }
                out_idot[r][blk] = acc - xb.sum8;
            }
        }
    }
}

// CPU reference for modular Gate & Up FP32 outputs (matching exact BlockA8 matvec)
static void cpu_ffn_modular_ref(const PackedQ4Super8 *W_gu, const PackedQ4Super8 *W_dn,
                                int ffn_dim, int dim, int row_strip, int k_tile,
                                int M, const float *in_f32,
                                std::vector<BlockA8> &out_in_a8,
                                std::vector<float> &out_gate,
                                std::vector<float> &out_up,
                                std::vector<float> &out_silu,
                                std::vector<BlockA8> &out_mid_a8,
                                std::vector<float> &out_down,
                                ThreadPool &pool) {
    const int nb_in = dim / 32;
    const int nb_mid = ffn_dim / 32;
    const int n_sp_in = dim / 256;
    out_in_a8.resize(size_t(M) * size_t(nb_in));
    out_gate.resize(size_t(M) * size_t(ffn_dim));
    out_up.resize(size_t(M) * size_t(ffn_dim));
    out_silu.resize(size_t(M) * size_t(ffn_dim));
    out_mid_a8.resize(size_t(M) * size_t(nb_mid));
    out_down.resize(size_t(M) * size_t(dim));

    for (int m = 0; m < M; ++m) {
        quantize_a8(in_f32 + size_t(m) * dim, out_in_a8.data() + size_t(m) * nb_in, size_t(dim));
    }

    // Separate Gate & Up using exact same Q4Super8 math
    const int groups = ffn_dim / 4;
    for (int m = 0; m < M; ++m) {
        const BlockA8 *xm = out_in_a8.data() + size_t(m) * nb_in;
        for (int g = 0; g < groups; ++g) {
            const PackedQ4Super8 *pg = &W_gu[size_t(g * 2 + 0) * n_sp_in];
            const PackedQ4Super8 *pu = &W_gu[size_t(g * 2 + 1) * n_sp_in];
            float ag[4] = {0, 0, 0, 0};
            float au[4] = {0, 0, 0, 0};
            for (int s = 0; s < n_sp_in; ++s) {
                for (int b = 0; b < 8; ++b) {
                    const BlockA8 &xb = xm[s * 8 + b];
                    for (int r = 0; r < 4; ++r) {
                        int32_t sg = 0, su = 0;
                        for (int i = 0; i < 16; ++i) {
                            uint8_t wg = pg[s].w[b][r][i];
                            uint8_t wu = pu[s].w[b][r][i];
                            sg += int(wg & 0xFu) * int(xb.q[i]) + int(wg >> 4u) * int(xb.q[i + 16]);
                            su += int(wu & 0xFu) * int(xb.q[i]) + int(wu >> 4u) * int(xb.q[i + 16]);
                        }
                        sg -= xb.sum8;
                        su -= xb.sum8;
                        ag[r] += float(sg) * (e2b::scalar::fp16_to_f32(pg[s].d[b][r]) * xb.scale);
                        au[r] += float(su) * (e2b::scalar::fp16_to_f32(pu[s].d[b][r]) * xb.scale);
                    }
                }
            }
            for (int r = 0; r < 4; ++r) {
                out_gate[size_t(m) * ffn_dim + g * 4 + r] = ag[r];
                out_up[size_t(m) * ffn_dim + g * 4 + r] = au[r];
                float gv = ag[r];
                float uv = au[r];
                float sig = 1.0f / (1.0f + std::exp(-gv));
                out_silu[size_t(m) * ffn_dim + g * 4 + r] = (gv * sig) * uv;
            }
        }
        quantize_a8(out_silu.data() + size_t(m) * ffn_dim, out_mid_a8.data() + size_t(m) * nb_mid, size_t(ffn_dim));
    }

    // Down via production NEON kernel (exact match to engine)
    std::vector<const BlockA8 *> xptrs(M);
    std::vector<float *> yptrs(M);
    for (int m = 0; m < M; ++m) {
        xptrs[m] = out_mid_a8.data() + size_t(m) * nb_mid;
        yptrs[m] = out_down.data() + size_t(m) * dim;
    }
    if (M == 1) {
        ffn_down_ktiled_super8_m1(W_dn, dim, ffn_dim, row_strip, k_tile, xptrs[0], yptrs[0], pool);
    } else {
        ffn_down_ktiled_super8_prefill_batch(W_dn, dim, ffn_dim, row_strip, k_tile, M, xptrs.data(), yptrs.data(), pool);
    }
}

// Exact FP32 Q4Super8 FFN reference (zero A8 activation quantization) for fast FP32-FMA GPU check
static void cpu_ffn_fp32_ref(const PackedQ4Super8 *W_gu, const PackedQ4Super8 *W_dn,
                             int ffn_dim, int dim, int row_strip, int k_tile,
                             int M, const float *in_f32, std::vector<float> &out_down) {
    const int n_sp_in = dim / 256;
    const int groups_gu = ffn_dim / 4;
    const int groups_dn = dim / 4;
    const int groups_per_strip = row_strip / 4;
    const int n_ktiles = ffn_dim / k_tile;
    const int sp_per_ktile = k_tile / 256;
    std::vector<float> mid(size_t(M) * ffn_dim, 0.0f);
    out_down.assign(size_t(M) * dim, 0.0f);

    for (int m = 0; m < M; ++m) {
        const float *xm = in_f32 + size_t(m) * dim;
        for (int g = 0; g < groups_gu; ++g) {
            const PackedQ4Super8 *pg = &W_gu[size_t(g * 2 + 0) * n_sp_in];
            const PackedQ4Super8 *pu = &W_gu[size_t(g * 2 + 1) * n_sp_in];
            float ag[4] = {0, 0, 0, 0}, au[4] = {0, 0, 0, 0};
            for (int s = 0; s < n_sp_in; ++s) {
                for (int b = 0; b < 8; ++b) {
                    const float *xb = xm + (s * 8 + b) * 32;
                    for (int r = 0; r < 4; ++r) {
                        float dg = e2b::scalar::fp16_to_f32(pg[s].d[b][r]);
                        float du = e2b::scalar::fp16_to_f32(pu[s].d[b][r]);
                        float sg = 0.0f, su = 0.0f;
                        for (int i = 0; i < 16; ++i) {
                            uint8_t wg = pg[s].w[b][r][i];
                            uint8_t wu = pu[s].w[b][r][i];
                            sg += float(int(wg & 0xFu) - 8) * dg * xb[i] + float(int(wg >> 4u) - 8) * dg * xb[i + 16];
                            su += float(int(wu & 0xFu) - 8) * du * xb[i] + float(int(wu >> 4u) - 8) * du * xb[i + 16];
                        }
                        ag[r] += sg;
                        au[r] += su;
                    }
                }
            }
            for (int r = 0; r < 4; ++r) {
                float gv = ag[r];
                float sig = 1.0f / (1.0f + std::exp(-gv));
                mid[size_t(m) * ffn_dim + g * 4 + r] = (gv * sig) * au[r];
            }
        }
        const float *mm = mid.data() + size_t(m) * ffn_dim;
        for (int gg = 0; gg < groups_dn; ++gg) {
            int strip = gg / groups_per_strip;
            int gs = gg % groups_per_strip;
            float ad[4] = {0, 0, 0, 0};
            for (int kt = 0; kt < n_ktiles; ++kt) {
                for (int s = 0; s < sp_per_ktile; ++s) {
                    int pidx = ((strip * n_ktiles + kt) * groups_per_strip + gs) * sp_per_ktile + s;
                    const PackedQ4Super8 &p = W_dn[pidx];
                    for (int b = 0; b < 8; ++b) {
                        const float *xb = mm + ((kt * sp_per_ktile + s) * 8 + b) * 32;
                        for (int r = 0; r < 4; ++r) {
                            float dd = e2b::scalar::fp16_to_f32(p.d[b][r]);
                            float sd = 0.0f;
                            for (int i = 0; i < 16; ++i) {
                                uint8_t wd = p.w[b][r][i];
                                sd += float(int(wd & 0xFu) - 8) * dd * xb[i] + float(int(wd >> 4u) - 8) * dd * xb[i + 16];
                            }
                            ad[r] += sd;
                        }
                    }
                }
            }
            for (int r = 0; r < 4; ++r) out_down[size_t(m) * dim + gg * 4 + r] = ad[r];
        }
    }
}

// Production CPU NEON full FFN (Gate+Up+SiLU+A8 + K-tiled Down) matching Engine::run_layer_neon_*
static void cpu_ffn_prod(const PackedQ4Super8 *W_gu, const PackedQ4Super8 *W_dn,
                         int ffn_dim, int dim, int row_strip, int k_tile,
                         int M, const float *in_f32, float *out_f32,
                         std::vector<BlockA8Pair> &in_a8p, std::vector<BlockA8Pair> &mid_a8p,
                         std::vector<BlockA8> &in_a8, std::vector<BlockA8> &mid_a8,
                         ThreadPool &pool) {
    if (M == 1) {
        quantize_a8_pair(in_f32, in_a8p.data(), size_t(dim));
        ffn_gate_up_silu_super8_pair_m1(W_gu, ffn_dim, dim, in_a8p.data(), mid_a8p.data(), pool);
        ffn_down_ktiled_super8_pair_m1(W_dn, dim, ffn_dim, row_strip, k_tile, mid_a8p.data(), out_f32, pool);
        return;
    }
    const int nb_in = dim / 32;
    const int nb_mid = ffn_dim / 32;
    const BlockA8 *in_ptrs[16];
    BlockA8 *mid_ptrs[16];
    const BlockA8 *mid_cptrs[16];
    float *out_ptrs[16];
    for (int m = 0; m < M; ++m) {
        quantize_a8(in_f32 + size_t(m) * dim, in_a8.data() + size_t(m) * nb_in, size_t(dim));
        in_ptrs[m] = in_a8.data() + size_t(m) * nb_in;
        mid_ptrs[m] = mid_a8.data() + size_t(m) * nb_mid;
        mid_cptrs[m] = mid_ptrs[m];
        out_ptrs[m] = out_f32 + size_t(m) * dim;
    }
    ffn_gate_up_silu_super8_prefill_batch(W_gu, ffn_dim, dim, M, in_ptrs, mid_ptrs, pool);
    ffn_down_ktiled_super8_prefill_batch(W_dn, dim, ffn_dim, row_strip, k_tile, M, mid_cptrs, out_ptrs, pool);
}

// ============================================================================
// STAGE G0: Caps, 100x RW+Sentinels, Submit Roundtrip Latency, Bandwidth Contention
// ============================================================================
static int run_stage_caps(Runtime &rt, const std::string &out_dir, int threads, bool pin, CsvLogger &csv) {
    std::cout << rt.format_caps_text() << std::flush;
    write_manifest(out_dir, rt, "caps", "", threads, pin, nullptr);

    if (!rt.ok()) {
        std::cerr << "[G0] STOP: Vulkan hardware GPU not available: " << rt.caps().fail_reason << "\n";
        return 2;
    }

    struct PushG0 { uint32_t mode, count, offset, iters; };
    ComputePipeline pipe{};
    if (!rt.create_pipeline(spv::k_g0_rw, sizeof(spv::k_g0_rw) / 4, 3, sizeof(PushG0), pipe)) {
        std::cerr << "[G0] FAIL: create_pipeline(g0_rw)\n";
        return 1;
    }
    VkDescriptorSet ds = VK_NULL_HANDLE;
    if (!rt.alloc_descriptor_set(pipe, ds)) return 1;
    VkCommandBuffer cmd = rt.alloc_cmd_buffer();

    // 1. 100x CPU-write -> GPU-transform -> CPU-readback with start/end sentinels
    const uint32_t kSent = 64;
    const uint32_t kCount = 4096; // 16 KiB payload
    const uint32_t kTotal = kCount + 2 * kSent;
    VkBuf in_buf{}, out_buf{};
    if (!rt.create_buffer(kTotal * 4ULL, VK_BUFFER_USAGE_STORAGE_BUFFER_BIT, false, in_buf) ||
        !rt.create_buffer(kTotal * 4ULL, VK_BUFFER_USAGE_STORAGE_BUFFER_BIT, true, out_buf)) {
        std::cerr << "[G0] FAIL: buffer alloc for RW verify\n";
        return 1;
    }
    if (!rt.update_descriptor_set(ds, {{in_buf.buffer, 0, in_buf.size}, {out_buf.buffer, 0, out_buf.size}, {in_buf.buffer, 0, in_buf.size}})) {
        return 1;
    }

    uint32_t *in_p = static_cast<uint32_t *>(in_buf.mapped);
    uint32_t *out_p = static_cast<uint32_t *>(out_buf.mapped);
    const uint32_t kGuardMagic = 0xDEADBEEFu;
    int rw_fail = 0;
    std::vector<double> rw_host_ms, rw_gpu_ms;

    for (int rep = 0; rep < 100; ++rep) {
        for (uint32_t i = 0; i < kTotal; ++i) {
            in_p[i] = (i < kSent || i >= kSent + kCount) ? kGuardMagic : (uint32_t(rep) * 1315423911u + i * 17u);
            out_p[i] = kGuardMagic;
        }
        rt.flush(in_buf);
        rt.flush(out_buf);

        PushG0 pc{0u, kCount, kSent, 1u};
        rt.begin_cmd(cmd, true);
        rt.cmd_write_timestamp(cmd, VK_PIPELINE_STAGE_TOP_OF_PIPE_BIT, 0);
        rt.cmd_bind_and_dispatch(cmd, pipe, ds, &pc, sizeof(pc), (kCount + 63u) / 64u, 1, 1);
        rt.cmd_write_timestamp(cmd, VK_PIPELINE_STAGE_BOTTOM_OF_PIPE_BIT, 1);
        rt.end_cmd(cmd);

        auto st = rt.submit_and_wait(cmd, true, 0, 1);
        rt.invalidate(out_buf);
        if (!st.ok) { rw_fail++; break; }
        rw_host_ms.push_back(st.host_total_ms);
        rw_gpu_ms.push_back(st.gpu_ms);

        for (uint32_t i = 0; i < kSent; ++i) {
            if (out_p[i] != kGuardMagic || out_p[kSent + kCount + i] != kGuardMagic) {
                rw_fail++;
                break;
            }
        }
        for (uint32_t i = 0; i < kCount; ++i) {
            uint32_t exp = (in_p[kSent + i] ^ 0xA5A55A5Au) + i * 2654435761u;
            if (out_p[kSent + i] != exp) {
                rw_fail++;
                break;
            }
        }
    }
    auto rw_h = summarize(rw_host_ms);
    auto rw_g = summarize(rw_gpu_ms);
    std::printf("[G0] 100x RW+Sentinel verify: %s (fails=%d) host_p50=%.3f ms gpu_p50=%.3f ms (in_coherent=%d out_cached=%d)\n",
                rw_fail == 0 ? "PASS" : "FAIL", rw_fail, rw_h.p50, rw_g.p50,
                in_buf.host_coherent ? 1 : 0, out_buf.host_cached ? 1 : 0);
    if (rw_fail != 0) return 1;

    // 2. Empty submit, minimal noop submit, and FFN I/O size (M=1..8 -> 8..64 KiB) roundtrip latencies
    auto bench_submit = [&](const char *name, uint32_t mode, uint32_t cnt) {
        std::vector<double> hm, gm;
        for (int it = -5; it < 30; ++it) {
            double t0 = now_ms();
            rt.flush(in_buf, 0, std::max<VkDeviceSize>(64, cnt * 4ULL));
            rt.begin_cmd(cmd, true);
            rt.cmd_write_timestamp(cmd, VK_PIPELINE_STAGE_TOP_OF_PIPE_BIT, 0);
            if (mode != 99u) {
                PushG0 pc{mode, cnt, kSent, 1u};
                uint32_t gx = (mode == 2u) ? 1u : ((cnt + 63u) / 64u);
                rt.cmd_bind_and_dispatch(cmd, pipe, ds, &pc, sizeof(pc), gx, 1, 1);
            }
            rt.cmd_write_timestamp(cmd, VK_PIPELINE_STAGE_BOTTOM_OF_PIPE_BIT, 1);
            rt.end_cmd(cmd);
            auto st = rt.submit_and_wait(cmd, true, 0, 1);
            rt.invalidate(out_buf, 0, std::max<VkDeviceSize>(64, cnt * 4ULL));
            double t1 = now_ms();
            if (it >= 0) {
                hm.push_back(t1 - t0);
                gm.push_back(st.gpu_ms);
                csv.row("G0", name, -1, int(cnt), "u32", "gpu", it, 0, st.gpu_ms, t1 - t0, 0.0, 0.0, 0.0, st.ok ? "OK" : "ERR");
            }
        }
        auto hs = summarize(hm);
        auto gs = summarize(gm);
        std::printf("[G0] %-18s: host mean=%.3f p50=%.3f p95=%.3f ms | gpu p50=%.3f ms\n",
                    name, hs.mean, hs.p50, hs.p95, gs.p50);
    };
    bench_submit("empty_submit", 99u, 0u);
    bench_submit("min_noop_dispatch", 2u, 1u);
    bench_submit("io_8KiB_M1", 0u, 2048u);
    bench_submit("io_32KiB_M4", 0u, 8192u);
    rt.destroy_buffer(in_buf);
    rt.destroy_buffer(out_buf);

    // 3. DRAM Bandwidth & Contention (GPU solo vs CPU 4T solo vs CPU+GPU simultaneous on distinct 64 MiB arrays)
    const size_t kBwBytes = 64ULL * 1024ULL * 1024ULL; // 64 MiB (< 128 MiB maxStorageBufferRange!)
    const uint32_t kBwU32 = uint32_t(kBwBytes / 4);
    const uint32_t kBwWgs = 1024;
    VkBuf gpu_bw_in{}, gpu_bw_out{};
    if (!rt.create_buffer(kBwBytes, VK_BUFFER_USAGE_STORAGE_BUFFER_BIT, false, gpu_bw_in) ||
        !rt.create_buffer(kBwWgs * 4ULL, VK_BUFFER_USAGE_STORAGE_BUFFER_BIT, true, gpu_bw_out)) {
        std::cerr << "[G0] FAIL: 64 MiB BW buffer alloc\n";
        return 1;
    }
    uint32_t *gp = static_cast<uint32_t *>(gpu_bw_in.mapped);
    for (uint32_t i = 0; i < kBwU32; ++i) gp[i] = i * 2654435761u + 12345u;
    rt.flush(gpu_bw_in);
    rt.update_descriptor_set(ds, {{gpu_bw_in.buffer, 0, gpu_bw_in.size}, {gpu_bw_out.buffer, 0, gpu_bw_out.size}, {gpu_bw_in.buffer, 0, gpu_bw_in.size}});

    // Distinct 64 MiB CPU array
    std::vector<uint64_t> cpu_arr(kBwBytes / 8, 0x0123456789abcdefULL);
    for (size_t i = 0; i < cpu_arr.size(); ++i) cpu_arr[i] ^= uint64_t(i);
    ThreadPool pool(threads, pin);

    auto run_cpu_read = [&](int iters) -> double {
        double t0 = now_ms();
        std::atomic<uint64_t> sink{0};
        for (int r = 0; r < iters; ++r) {
            pool.parallel_for([&](int tid, int nt) {
                size_t i0 = cpu_arr.size() * size_t(tid) / size_t(nt);
                size_t i1 = cpu_arr.size() * size_t(tid + 1) / size_t(nt);
                uint64_t s0 = 0, s1 = 0, s2 = 0, s3 = 0;
                for (size_t i = i0; i + 3 < i1; i += 4) {
                    s0 += cpu_arr[i + 0];
                    s1 += cpu_arr[i + 1];
                    s2 += cpu_arr[i + 2];
                    s3 += cpu_arr[i + 3];
                }
                sink.fetch_xor(s0 ^ s1 ^ s2 ^ s3, std::memory_order_relaxed);
            });
        }
        double ms = now_ms() - t0;
        if (sink.load() == 0x12345678ULL) std::printf(" "); // prevent elision
        return (double(kBwBytes) * double(iters)) / (ms * 1e6); // GB/s (decimal)
    };

    auto run_gpu_read = [&](uint32_t iters, double *out_gpu_gbps, uint32_t *out_cksum) -> double {
        PushG0 pc{3u, kBwU32 / 4u, 0u, iters}; // mode 3: coalesced uvec4 streaming read!
        rt.begin_cmd(cmd, true);
        rt.cmd_write_timestamp(cmd, VK_PIPELINE_STAGE_TOP_OF_PIPE_BIT, 0);
        rt.cmd_bind_and_dispatch(cmd, pipe, ds, &pc, sizeof(pc), kBwWgs, 1, 1);
        rt.cmd_write_timestamp(cmd, VK_PIPELINE_STAGE_BOTTOM_OF_PIPE_BIT, 1);
        rt.end_cmd(cmd);
        auto st = rt.submit_and_wait(cmd, true, 0, 1);
        rt.invalidate(gpu_bw_out);
        uint32_t ck = 0;
        const uint32_t *op = static_cast<const uint32_t *>(gpu_bw_out.mapped);
        for (uint32_t i = 0; i < kBwWgs; ++i) ck ^= op[i];
        if (out_cksum) *out_cksum = ck;
        double bytes = double(kBwBytes) * double(iters);
        if (out_gpu_gbps) *out_gpu_gbps = (st.gpu_ms > 0.0) ? (bytes / (st.gpu_ms * 1e6)) : 0.0;
        return bytes / (st.host_total_ms * 1e6);
    };

    // Warmup with same iters=4 (and use odd iters=3 so XOR checksum is non-zero!)
    double dummy_g = 0; uint32_t ck0 = 0, ck1 = 0;
    run_cpu_read(2);
    run_gpu_read(3, &dummy_g, &ck0);

    std::vector<double> cpu_solo, gpu_solo_h, gpu_solo_d;
    for (int t = 0; t < 10; ++t) {
        double cb = run_cpu_read(3);
        double dg = 0;
        double hb = run_gpu_read(3, &dg, &ck1);
        if (ck1 != ck0 || ck0 == 0u) {
            std::fprintf(stderr, "[G0] FAIL: GPU BW checksum mismatch (ck0=0x%08x ck1=0x%08x)\n", ck0, ck1);
            return 1;
        }
        cpu_solo.push_back(cb);
        gpu_solo_h.push_back(hb);
        gpu_solo_d.push_back(dg);
        csv.row("G0", "bw_cpu_solo", -1, threads, "64MiB", "cpu", t, 0, -1.0, (3.0 * kBwBytes) / (cb * 1e6), 0, 0, 0, "OK");
        csv.row("G0", "bw_gpu_solo", -1, 1, "64MiB", "gpu", t, ck1, (3.0 * kBwBytes) / (dg * 1e6), (3.0 * kBwBytes) / (hb * 1e6), 0, 0, 0, "OK");
    }

    // Simultaneous CPU + GPU read on distinct 64 MiB arrays
    std::atomic<bool> stop_cpu{false};
    std::atomic<uint64_t> cpu_passes{0};
    double cpu_sim_gbps = 0.0;
    std::thread cpu_thr([&]() {
        double t0 = now_ms();
        int p = 0;
        while (!stop_cpu.load(std::memory_order_relaxed)) {
            run_cpu_read(1);
            p++;
        }
        double dt = now_ms() - t0;
        cpu_sim_gbps = (double(p) * double(kBwBytes)) / (dt * 1e6);
        cpu_passes.store(uint64_t(p));
    });
    double gpu_sim_d = 0.0;
    double gpu_sim_h = run_gpu_read(9, &gpu_sim_d, &ck1);
    stop_cpu.store(true);
    cpu_thr.join();

    auto cs = summarize(cpu_solo);
    auto gh = summarize(gpu_solo_h);
    auto gd = summarize(gpu_solo_d);
    std::printf("[G0] BW 64MiB CPU(%dT) solo : p50=%.2f GB/s (mean=%.2f)\n", threads, cs.p50, cs.mean);
    std::printf("[G0] BW 64MiB GPU solo     : host_p50=%.2f GB/s | gpu_ts_p50=%.2f GB/s (cksum=0x%08x)\n", gh.p50, gd.p50, ck0);
    std::printf("[G0] BW 64MiB SIMULTANEOUS : CPU=%.2f GB/s + GPU=%.2f GB/s (total=%.2f GB/s)\n",
                cpu_sim_gbps, gpu_sim_h, cpu_sim_gbps + gpu_sim_h);

    // 4. Pure FP32 FMA GFLOPS ceiling test (zero DRAM traffic)
    {
        const uint32_t kFmaWgs = 1024;
        const uint32_t kFmaIters = 1024; // 1024*64 threads * 1024 iters * 8 vec4 FMAs * 8 FLOPs = 4.295 GFLOPs
        double total_flops = double(kFmaWgs) * 64.0 * double(kFmaIters) * 8.0 * 8.0;
        PushG0 pc{4u, 0u, 0u, kFmaIters};
        std::vector<double> fma_ms;
        for (int r = -2; r < 6; ++r) {
            rt.begin_cmd(cmd, true);
            rt.cmd_write_timestamp(cmd, VK_PIPELINE_STAGE_TOP_OF_PIPE_BIT, 0);
            rt.cmd_bind_and_dispatch(cmd, pipe, ds, &pc, sizeof(pc), kFmaWgs, 1, 1);
            rt.cmd_write_timestamp(cmd, VK_PIPELINE_STAGE_BOTTOM_OF_PIPE_BIT, 1);
            rt.end_cmd(cmd);
            auto st = rt.submit_and_wait(cmd, true, 0, 1);
            if (r >= 0 && st.ok && st.gpu_ms > 0.0) fma_ms.push_back(st.gpu_ms);
        }
        auto fs = summarize(fma_ms);
        std::printf("[G0] Pure FP32 MAD ceiling (4x ILP): p50=%.2f ms -> %.2f GFLOPS (4.295 GFLOPs)\n",
                    fs.p50, fs.p50 > 0 ? (total_flops / (fs.p50 * 1e6)) : 0.0);

        // 4b. Pure FP16 MAD ceiling (VK_KHR_shader_float16_int8, local_size_x=128)
        if (rt.caps().has_fp16_int8) {
            struct PushF16 { uint32_t mode, iters; };
            ComputePipeline p_f16{};
            if (rt.create_pipeline(spv::k_g0_fp16, sizeof(spv::k_g0_fp16) / 4, 2, sizeof(PushF16), p_f16)) {
                VkDescriptorSet ds16 = VK_NULL_HANDLE;
                rt.alloc_descriptor_set(p_f16, ds16);
                rt.update_descriptor_set(ds16, {{gpu_bw_in.buffer, 0, gpu_bw_in.size}, {gpu_bw_out.buffer, 0, gpu_bw_out.size}});
                const uint32_t kWgs16 = 512; // 512 * 128 = 65536 threads
                PushF16 pc16{0u, kFmaIters};
                std::vector<double> f16_ms;
                for (int r = -2; r < 6; ++r) {
                    rt.begin_cmd(cmd, true);
                    rt.cmd_write_timestamp(cmd, VK_PIPELINE_STAGE_TOP_OF_PIPE_BIT, 0);
                    rt.cmd_bind_and_dispatch(cmd, p_f16, ds16, &pc16, sizeof(pc16), kWgs16, 1, 1);
                    rt.cmd_write_timestamp(cmd, VK_PIPELINE_STAGE_BOTTOM_OF_PIPE_BIT, 1);
                    rt.end_cmd(cmd);
                    auto st = rt.submit_and_wait(cmd, true, 0, 1);
                    if (r >= 0 && st.ok && st.gpu_ms > 0.0) f16_ms.push_back(st.gpu_ms);
                }
                auto fs16 = summarize(f16_ms);
                std::printf("[G0] Pure FP16 MAD ceiling (4x ILP): p50=%.2f ms -> %.2f GFLOPS (4.295 GFLOPs)\n",
                            fs16.p50, fs16.p50 > 0 ? (total_flops / (fs16.p50 * 1e6)) : 0.0);
                rt.destroy_pipeline(p_f16);
            }
        }
    }

    // 5. GPU BW: 4x unrolled uvec4 on memType[0] (coherent) AND memType[1] (cached)
    {
        auto run_gpu_u4 = [&](uint32_t iters, double *out_gpu_gbps) -> double {
            PushG0 pc{5u, kBwU32 / 4u, 0u, iters};
            rt.begin_cmd(cmd, true);
            rt.cmd_write_timestamp(cmd, VK_PIPELINE_STAGE_TOP_OF_PIPE_BIT, 0);
            rt.cmd_bind_and_dispatch(cmd, pipe, ds, &pc, sizeof(pc), kBwWgs, 1, 1);
            rt.cmd_write_timestamp(cmd, VK_PIPELINE_STAGE_BOTTOM_OF_PIPE_BIT, 1);
            rt.end_cmd(cmd);
            auto st = rt.submit_and_wait(cmd, true, 0, 1);
            double bytes = double(kBwBytes) * double(iters);
            if (out_gpu_gbps) *out_gpu_gbps = (st.gpu_ms > 0.0) ? (bytes / (st.gpu_ms * 1e6)) : 0.0;
            return bytes / (st.host_total_ms * 1e6);
        };
        double dg0 = 0;
        run_gpu_u4(1, &dg0);
        double hb0 = run_gpu_u4(3, &dg0);
        std::printf("[G0] BW 64MiB GPU 4x-unroll (mt0): host=%.2f GB/s | gpu_ts=%.2f GB/s\n", hb0, dg0);

        VkBuf cached_bw{};
        if (rt.create_buffer(kBwBytes, VK_BUFFER_USAGE_STORAGE_BUFFER_BIT, true, cached_bw)) {
            std::memset(cached_bw.mapped, 0x5A, kBwBytes);
            rt.flush(cached_bw);
            rt.update_descriptor_set(ds, {{cached_bw.buffer, 0, cached_bw.size}, {gpu_bw_out.buffer, 0, gpu_bw_out.size}, {cached_bw.buffer, 0, cached_bw.size}});
            double dg1 = 0;
            run_gpu_u4(1, &dg1);
            double hb1 = run_gpu_u4(3, &dg1);
            std::printf("[G0] BW 64MiB GPU 4x-unroll (mt1): host=%.2f GB/s | gpu_ts=%.2f GB/s\n", hb1, dg1);
            rt.destroy_buffer(cached_bw);
        }
    }

    rt.destroy_buffer(gpu_bw_in);
    rt.destroy_buffer(gpu_bw_out);
    rt.free_cmd_buffer(cmd);
    rt.destroy_pipeline(pipe);
    std::printf("[G0] PASS\n");
    return 0;
}

// ============================================================================
// STAGE G1: Bit-Layout, Exact Integer Dot, Modular & Fused FFN + LM Head Check
// ============================================================================
static int run_stage_check(Runtime &rt, const ModelView &mv,
                           const std::vector<int> &layers, const std::vector<int> &row_list,
                           const std::string &out_dir, int threads, bool pin, CsvLogger &csv) {
    write_manifest(out_dir, rt, "check", "", threads, pin, &mv);
    if (!rt.ok()) {
        std::cerr << "[G1] STOP: " << rt.caps().fail_reason << "\n";
        return 2;
    }

    const int dim = int(mv.meta().embedding_length);    // 2048
    const int ffn = int(mv.meta().feed_forward_length); // 7680
    const int vocab = int(mv.meta().vocab_size);        // 128000
    const int row_strip = 64, k_tile = 1536;
    const int nb_in = dim / 32;
    const int nb_mid = ffn / 32;
    const int max_M = 16;

    ThreadPool pool(threads, pin);

    // Create pipelines
    struct PushQuant { uint32_t K, M; };
    struct PushGU { uint32_t rows, K, M, debug_idot; };
    struct PushSilu { uint32_t K, M, write_f32; };
    struct PushDown { uint32_t rows, K, M, row_strip, k_tile; };
    struct PushFused { uint32_t rows, K, M; };
    struct PushHead { uint32_t slice_n, row_off, K, M, per_wg, wg_off, total_wgs, write_logits; };

    ComputePipeline p_quant{}, p_gu{}, p_silu{}, p_down{}, p_fused{}, p_fast_gu{}, p_fast_dn{}, p_head_q68{}, p_head_raw{};
    auto mk_pipe = [&](const char *nm, const uint32_t *w, size_t n, uint32_t nb, uint32_t ps, ComputePipeline &p) -> bool {
        std::fprintf(stderr, "[G1] creating pipeline %s...\n", nm);
        std::fflush(stderr);
        bool ok = rt.create_pipeline(w, n, nb, ps, p);
        std::fprintf(stderr, "[G1] pipeline %s: %s\n", nm, ok ? "OK" : "FAIL");
        std::fflush(stderr);
        return ok;
    };
    if (!mk_pipe("q4_quant_a8", spv::k_q4_quant_a8, sizeof(spv::k_q4_quant_a8) / 4, 2, sizeof(PushQuant), p_quant) ||
        !mk_pipe("q4_super8_gate_up", spv::k_q4_super8_gate_up, sizeof(spv::k_q4_super8_gate_up) / 4, 5, sizeof(PushGU), p_gu) ||
        !mk_pipe("silu_quant_a8", spv::k_silu_quant_a8, sizeof(spv::k_silu_quant_a8) / 4, 4, sizeof(PushSilu), p_silu) ||
        !mk_pipe("q4_down_ktiled", spv::k_q4_down_ktiled, sizeof(spv::k_q4_down_ktiled) / 4, 3, sizeof(PushDown), p_down) ||
        !mk_pipe("q4_gate_up_silu_fused", spv::k_q4_gate_up_silu_fused, sizeof(spv::k_q4_gate_up_silu_fused) / 4, 3, sizeof(PushFused), p_fused) ||
        !mk_pipe("q4_fast_gu_silu", spv::k_q4_fast_gu_silu, sizeof(spv::k_q4_fast_gu_silu) / 4, 3, sizeof(PushFused), p_fast_gu) ||
        !mk_pipe("q4_fast_down", spv::k_q4_fast_down, sizeof(spv::k_q4_fast_down) / 4, 3, sizeof(PushDown), p_fast_dn) ||
        !mk_pipe("q6_8_head_top1", spv::k_q6_8_head_top1, sizeof(spv::k_q6_8_head_top1) / 4, 5, sizeof(PushHead), p_head_q68) ||
        !mk_pipe("q6k_raw_head_top1", spv::k_q6k_raw_head_top1, sizeof(spv::k_q6k_raw_head_top1) / 4, 5, sizeof(PushHead), p_head_raw)) {
        std::cerr << "[G1] FAIL: pipeline creation\n";
        return 1;
    }

    VkDescriptorSet ds_quant, ds_gu, ds_silu, ds_down, ds_fused, ds_fast_gu, ds_fast_dn;
    rt.alloc_descriptor_set(p_quant, ds_quant);
    rt.alloc_descriptor_set(p_gu, ds_gu);
    rt.alloc_descriptor_set(p_silu, ds_silu);
    rt.alloc_descriptor_set(p_down, ds_down);
    rt.alloc_descriptor_set(p_fused, ds_fused);
    rt.alloc_descriptor_set(p_fast_gu, ds_fast_gu);
    rt.alloc_descriptor_set(p_fast_dn, ds_fast_dn);
    VkCommandBuffer cmd = rt.alloc_cmd_buffer();

    // Shared activation & debug buffers
    const size_t gu_bytes = size_t(ffn / 4) * 2 * size_t(dim / 256) * sizeof(PackedQ4Super8);
    const size_t dn_bytes = size_t(dim / 4) * size_t(ffn / 256) * sizeof(PackedQ4Super8);
    VkBuf b_w_gu{}, b_w_dn{}, b_in_f32{}, b_in_a8{}, b_gate{}, b_up{}, b_silu_f32{}, b_mid_a8{}, b_out_f32{}, b_dbg_idot{};
    if (!rt.create_buffer(gu_bytes, VK_BUFFER_USAGE_STORAGE_BUFFER_BIT, true, b_w_gu) ||
        !rt.create_buffer(dn_bytes, VK_BUFFER_USAGE_STORAGE_BUFFER_BIT, true, b_w_dn) ||
        !rt.create_buffer(size_t(max_M) * dim * 4, VK_BUFFER_USAGE_STORAGE_BUFFER_BIT, true, b_in_f32) ||
        !rt.create_buffer(size_t(max_M) * nb_in * sizeof(BlockA8), VK_BUFFER_USAGE_STORAGE_BUFFER_BIT, true, b_in_a8) ||
        !rt.create_buffer(size_t(max_M) * ffn * 4, VK_BUFFER_USAGE_STORAGE_BUFFER_BIT, true, b_gate) ||
        !rt.create_buffer(size_t(max_M) * ffn * 4, VK_BUFFER_USAGE_STORAGE_BUFFER_BIT, true, b_up) ||
        !rt.create_buffer(size_t(max_M) * ffn * 4, VK_BUFFER_USAGE_STORAGE_BUFFER_BIT, true, b_silu_f32) ||
        !rt.create_buffer(size_t(max_M) * nb_mid * sizeof(BlockA8), VK_BUFFER_USAGE_STORAGE_BUFFER_BIT, true, b_mid_a8) ||
        !rt.create_buffer(size_t(max_M) * dim * 4, VK_BUFFER_USAGE_STORAGE_BUFFER_BIT, true, b_out_f32) ||
        !rt.create_buffer(4 * nb_in * sizeof(int32_t), VK_BUFFER_USAGE_STORAGE_BUFFER_BIT, true, b_dbg_idot)) {
        std::cerr << "[G1] FAIL: buffer creation\n";
        return 1;
    }

    rt.update_descriptor_set(ds_quant, {{b_in_f32.buffer, 0, b_in_f32.size}, {b_in_a8.buffer, 0, b_in_a8.size}});
    rt.update_descriptor_set(ds_gu, {{b_w_gu.buffer, 0, b_w_gu.size}, {b_in_a8.buffer, 0, b_in_a8.size},
                                     {b_gate.buffer, 0, b_gate.size}, {b_up.buffer, 0, b_up.size},
                                     {b_dbg_idot.buffer, 0, b_dbg_idot.size}});
    rt.update_descriptor_set(ds_silu, {{b_gate.buffer, 0, b_gate.size}, {b_up.buffer, 0, b_up.size},
                                       {b_silu_f32.buffer, 0, b_silu_f32.size}, {b_mid_a8.buffer, 0, b_mid_a8.size}});
    rt.update_descriptor_set(ds_down, {{b_w_dn.buffer, 0, b_w_dn.size}, {b_mid_a8.buffer, 0, b_mid_a8.size},
                                       {b_out_f32.buffer, 0, b_out_f32.size}});
    rt.update_descriptor_set(ds_fused, {{b_w_gu.buffer, 0, b_w_gu.size}, {b_in_a8.buffer, 0, b_in_a8.size},
                                        {b_mid_a8.buffer, 0, b_mid_a8.size}});
    rt.update_descriptor_set(ds_fast_gu, {{b_w_gu.buffer, 0, b_w_gu.size}, {b_in_f32.buffer, 0, b_in_f32.size},
                                          {b_silu_f32.buffer, 0, b_silu_f32.size}});
    rt.update_descriptor_set(ds_fast_dn, {{b_w_dn.buffer, 0, b_w_dn.size}, {b_silu_f32.buffer, 0, b_silu_f32.size},
                                          {b_out_f32.buffer, 0, b_out_f32.size}});

    // Build deterministic edge-case + random test inputs (up to 16 rows):
    // row 0: realistic normalized embedding * ffn_norm (real LFM3 activation scale)
    // row 1: all zeros
    // row 2: +- extremes (127.0 / -127.0)
    // row 3: rounding midpoints (+-0.5 / 127 * amax)
    // row 4: single-channel impulse
    // row 5..15: fixed-seed Gaussian random
    std::vector<float> test_in(size_t(max_M) * dim, 0.0f);
    {
        std::vector<float> emb(dim);
        // Dequantize token 11253 ("你好") directly from raw Q6_K embedding for realistic activations
        const auto &tok_w = *mv.token_embd;
        const uint8_t *row_p = tok_w.data + size_t(11253) * tok_w.row_bytes;
        e2b::scalar::dequant_q6_k_row(row_p, emb.data(), size_t(dim));
        rms_norm_f32(emb.data(), reinterpret_cast<const float *>(mv.layers[0].ffn_norm->data),
                     test_in.data(), dim, mv.meta().rms_norm_eps);
        // row 1: all zeros (already 0)
        // row 2: +- extremes
        for (int i = 0; i < dim; ++i) test_in[2 * dim + i] = (i & 1) ? -3.175f : 3.175f;
        // row 3: rounding midpoints (exact multiples of 0.5 in quantized space)
        for (int i = 0; i < dim; ++i) {
            int k = (i % 32);
            test_in[3 * dim + i] = (k == 0) ? 12.7f : ((k & 1) ? 0.15f : -0.25f);
        }
        // row 4: single-channel impulse
        test_in[4 * dim + 37] = 1.75f;
        // row 5..15: fixed-seed normal
        std::mt19937 rng(20261222u);
        std::normal_distribution<float> nd(0.0f, 0.6f);
        for (int m = 5; m < max_M; ++m) {
            for (int i = 0; i < dim; ++i) test_in[size_t(m) * dim + i] = nd(rng);
        }
    }

    int total_fails = 0;
    for (int layer_idx : layers) {
        const auto &lw = mv.layers[size_t(layer_idx)];
        pack_q4_super8_gate_up(*lw.ffn_gate, *lw.ffn_up, static_cast<PackedQ4Super8 *>(b_w_gu.mapped), pool);
        pack_q4_super8_down_ktiled(*lw.ffn_down, row_strip, k_tile, static_cast<PackedQ4Super8 *>(b_w_dn.mapped), pool);
        rt.flush(b_w_gu);
        rt.flush(b_w_dn);

        // 1. Exact integer dot check on layer with identical CPU BlockA8 (0 diff required!)
        {
            std::vector<BlockA8> a8_cpu(nb_in);
            quantize_a8(test_in.data(), a8_cpu.data(), size_t(dim));
            std::memcpy(b_in_a8.mapped, a8_cpu.data(), a8_cpu.size() * sizeof(BlockA8));
            rt.flush(b_in_a8, 0, a8_cpu.size() * sizeof(BlockA8));

            PushGU pc_gu{uint32_t(ffn), uint32_t(dim), 1u, 1u};
            rt.begin_cmd(cmd, true);
            rt.cmd_bind_and_dispatch(cmd, p_gu, ds_gu, &pc_gu, sizeof(pc_gu), uint32_t(ffn / 4), 2u, 1u);
            rt.end_cmd(cmd);
            auto st = rt.submit_and_wait(cmd, false);
            rt.invalidate(b_dbg_idot);

            int32_t ref_idot[4][64];
            cpu_q4_super8_idot_ref(static_cast<const PackedQ4Super8 *>(b_w_gu.mapped), dim / 256, a8_cpu.data(), ref_idot);
            const int32_t *got_idot = static_cast<const int32_t *>(b_dbg_idot.mapped);
            int idot_diff = 0;
            for (int r = 0; r < 4; ++r) {
                for (int b = 0; b < 64; ++b) {
                    if (got_idot[r * 64 + b] != ref_idot[r][b]) idot_diff++;
                }
            }
            std::printf("[G1] L%02d exact integer dot (4 rows x 64 blks, same A8): %s (vk=%d, diffs=%d)\n",
                        layer_idx, (st.ok && idot_diff == 0) ? "PASS" : "FAIL", int(st.result), idot_diff);
            if (!st.ok) { std::cerr << "[G1] ABORT: GPU submit failed on idot check\n"; return 1; }
            if (idot_diff != 0) total_fails++;
        }

        // 2. Full stage-by-stage check across all requested row counts (modular + fused)
        for (int M : row_list) {
            if (M < 1 || M > max_M) continue;
            uint64_t in_hash = fnv1a_bytes(test_in.data(), size_t(M) * dim * sizeof(float));

            PushQuant pc_q{uint32_t(dim), uint32_t(M)};
            PushGU pc_gu{uint32_t(ffn), uint32_t(dim), uint32_t(M), 0u};
            PushSilu pc_si{uint32_t(ffn), uint32_t(M), 1u};
            PushDown pc_dn{uint32_t(dim), uint32_t(ffn), uint32_t(M), uint32_t(row_strip), uint32_t(k_tile)};
            PushFused pc_fu{uint32_t(ffn), uint32_t(dim), uint32_t(M)};
            uint32_t m_tiles = uint32_t((M + 3) / 4);

            // Run A8-int32 modular & fused reference checks for M <= 4 (uncoalesced A8 shaders exceed 1s DRM hangcheck at M>=8)
            ErrStats eg{}, eu{}, es{}, ed{}, ef{};
            int q_byte_diffs = 0;
            bool pass_mod = true, pass_fus = true;
            SubmitTiming st_mod{}, st_fus{};
            if (M <= 4) {
                std::vector<BlockA8> ref_in_a8, ref_mid_a8;
                std::vector<float> ref_gate, ref_up, ref_silu, ref_down;
                cpu_ffn_modular_ref(static_cast<const PackedQ4Super8 *>(b_w_gu.mapped),
                                    static_cast<const PackedQ4Super8 *>(b_w_dn.mapped),
                                    ffn, dim, row_strip, k_tile, M, test_in.data(),
                                    ref_in_a8, ref_gate, ref_up, ref_silu, ref_mid_a8, ref_down, pool);

                std::memcpy(b_in_f32.mapped, test_in.data(), size_t(M) * dim * sizeof(float));
                rt.flush(b_in_f32, 0, size_t(M) * dim * sizeof(float));

                rt.begin_cmd(cmd, true);
                rt.cmd_write_timestamp(cmd, VK_PIPELINE_STAGE_TOP_OF_PIPE_BIT, 0);
                rt.cmd_bind_and_dispatch(cmd, p_quant, ds_quant, &pc_q, sizeof(pc_q), uint32_t(nb_in), uint32_t(M), 1u);
                rt.cmd_compute_barrier(cmd);
                rt.cmd_bind_and_dispatch(cmd, p_gu, ds_gu, &pc_gu, sizeof(pc_gu), uint32_t(ffn / 4), 2u, m_tiles);
                rt.cmd_compute_barrier(cmd);
                rt.cmd_bind_and_dispatch(cmd, p_silu, ds_silu, &pc_si, sizeof(pc_si), uint32_t(nb_mid), uint32_t(M), 1u);
                rt.cmd_compute_barrier(cmd);
                rt.cmd_bind_and_dispatch(cmd, p_down, ds_down, &pc_dn, sizeof(pc_dn), uint32_t(dim / 4), 1u, m_tiles);
                rt.cmd_write_timestamp(cmd, VK_PIPELINE_STAGE_BOTTOM_OF_PIPE_BIT, 1);
                rt.end_cmd(cmd);

                st_mod = rt.submit_and_wait(cmd, true, 0, 1);
                if (!st_mod.ok) {
                    std::fprintf(stderr, "[G1] FAIL: L%02d M=%d modular submit vk=%d host=%.1f ms\n",
                                 layer_idx, M, int(st_mod.result), st_mod.host_total_ms);
                    return 1;
                }
                rt.invalidate(b_in_a8); rt.invalidate(b_gate); rt.invalidate(b_up);
                rt.invalidate(b_silu_f32); rt.invalidate(b_mid_a8); rt.invalidate(b_out_f32);

                const BlockA8 *got_in_a8 = static_cast<const BlockA8 *>(b_in_a8.mapped);
                for (size_t b = 0; b < ref_in_a8.size(); ++b) {
                    for (int i = 0; i < 32; ++i) if (got_in_a8[b].q[i] != ref_in_a8[b].q[i]) q_byte_diffs++;
                }
                eg = compare_f32(ref_gate.data(), static_cast<const float *>(b_gate.mapped), ref_gate.size());
                eu = compare_f32(ref_up.data(), static_cast<const float *>(b_up.mapped), ref_up.size());
                es = compare_f32(ref_silu.data(), static_cast<const float *>(b_silu_f32.mapped), ref_silu.size());
                ed = compare_f32(ref_down.data(), static_cast<const float *>(b_out_f32.mapped), ref_down.size());

                rt.begin_cmd(cmd, true);
                rt.cmd_write_timestamp(cmd, VK_PIPELINE_STAGE_TOP_OF_PIPE_BIT, 0);
                rt.cmd_bind_and_dispatch(cmd, p_quant, ds_quant, &pc_q, sizeof(pc_q), uint32_t(nb_in), uint32_t(M), 1u);
                rt.cmd_compute_barrier(cmd);
                rt.cmd_bind_and_dispatch(cmd, p_fused, ds_fused, &pc_fu, sizeof(pc_fu), uint32_t(nb_mid), uint32_t(M), 1u);
                rt.cmd_compute_barrier(cmd);
                rt.cmd_bind_and_dispatch(cmd, p_down, ds_down, &pc_dn, sizeof(pc_dn), uint32_t(dim / 4), 1u, m_tiles);
                rt.cmd_write_timestamp(cmd, VK_PIPELINE_STAGE_BOTTOM_OF_PIPE_BIT, 1);
                rt.end_cmd(cmd);
                st_fus = rt.submit_and_wait(cmd, true, 0, 1);
                if (!st_fus.ok) {
                    std::fprintf(stderr, "[G1] FAIL: L%02d M=%d fused submit vk=%d host=%.1f ms\n",
                                 layer_idx, M, int(st_fus.result), st_fus.host_total_ms);
                    return 1;
                }
                rt.invalidate(b_out_f32);
                ef = compare_f32(ref_down.data(), static_cast<const float *>(b_out_f32.mapped), ref_down.size());
                pass_mod = st_mod.ok && !eg.has_nan_inf && !eu.has_nan_inf && !es.has_nan_inf && !ed.has_nan_inf &&
                           eg.rel_l2 <= 1e-5 && eu.rel_l2 <= 1e-5 && es.rel_l2 <= 1e-5 && ed.rel_l2 <= 5e-4;
                pass_fus = st_fus.ok && !ef.has_nan_inf && ef.rel_l2 <= 5e-4;
                csv.row("G1", "ffn_modular", layer_idx, M, "super8_a8", "gpu", 0, in_hash, st_mod.gpu_ms, st_mod.host_total_ms, 0, ed.rel_l2, ed.max_abs, pass_mod ? "PASS" : "CHECK");
                csv.row("G1", "ffn_fused", layer_idx, M, "super8_a8_fus", "gpu", 0, in_hash, st_fus.gpu_ms, st_fus.host_total_ms, 0, ef.rel_l2, ef.max_abs, pass_fus ? "PASS" : "CHECK");
            } else {
                std::memcpy(b_in_f32.mapped, test_in.data(), size_t(M) * dim * sizeof(float));
                rt.flush(b_in_f32, 0, size_t(M) * dim * sizeof(float));
            }

            // 100%-coalesced FAST FP32-FMA Gate+Up+SiLU -> Down vs exact FP32 Q4Super8 ref (all M=1..16)!
            std::vector<float> ref_fp32_down;
            cpu_ffn_fp32_ref(static_cast<const PackedQ4Super8 *>(b_w_gu.mapped),
                             static_cast<const PackedQ4Super8 *>(b_w_dn.mapped),
                             ffn, dim, row_strip, k_tile, M, test_in.data(), ref_fp32_down);
            rt.begin_cmd(cmd, true);
            rt.cmd_write_timestamp(cmd, VK_PIPELINE_STAGE_TOP_OF_PIPE_BIT, 0);
            rt.cmd_bind_and_dispatch(cmd, p_fast_gu, ds_fast_gu, &pc_fu, sizeof(pc_fu), uint32_t(ffn / 4), m_tiles, 1u);
            rt.cmd_write_timestamp(cmd, VK_PIPELINE_STAGE_BOTTOM_OF_PIPE_BIT, 1);
            rt.cmd_compute_barrier(cmd);
            rt.cmd_bind_and_dispatch(cmd, p_fast_dn, ds_fast_dn, &pc_dn, sizeof(pc_dn), uint32_t(dim / 4), m_tiles, 1u);
            rt.cmd_write_timestamp(cmd, VK_PIPELINE_STAGE_BOTTOM_OF_PIPE_BIT, 2);
            rt.end_cmd(cmd);
            auto st_fast = rt.submit_and_wait(cmd, true, 0, 2);
            double gu_only_ms = -1.0, dn_only_ms = -1.0;
            if (st_fast.ok && rt.caps().timestamp_supported) {
                // Separate single-stage timestamps via quick direct query? st_fast already has 0->2 total;
                // run separate gu & dn submit once on M==1 for exact split!
                if (M == 1 && layer_idx == layers[0]) {
                    rt.begin_cmd(cmd, true);
                    rt.cmd_write_timestamp(cmd, VK_PIPELINE_STAGE_TOP_OF_PIPE_BIT, 0);
                    rt.cmd_bind_and_dispatch(cmd, p_fast_gu, ds_fast_gu, &pc_fu, sizeof(pc_fu), uint32_t(ffn / 4), m_tiles, 1u);
                    rt.cmd_write_timestamp(cmd, VK_PIPELINE_STAGE_BOTTOM_OF_PIPE_BIT, 1);
                    rt.end_cmd(cmd);
                    gu_only_ms = rt.submit_and_wait(cmd, true, 0, 1).gpu_ms;
                    rt.begin_cmd(cmd, true);
                    rt.cmd_write_timestamp(cmd, VK_PIPELINE_STAGE_TOP_OF_PIPE_BIT, 0);
                    rt.cmd_bind_and_dispatch(cmd, p_fast_dn, ds_fast_dn, &pc_dn, sizeof(pc_dn), uint32_t(dim / 4), m_tiles, 1u);
                    rt.cmd_write_timestamp(cmd, VK_PIPELINE_STAGE_BOTTOM_OF_PIPE_BIT, 1);
                    rt.end_cmd(cmd);
                    dn_only_ms = rt.submit_and_wait(cmd, true, 0, 1).gpu_ms;
                    std::printf("[G1] L%02d M=1 FastFMA split: GateUpSiLU=%.2f ms, Down=%.2f ms\n",
                                layer_idx, gu_only_ms, dn_only_ms);
                }
            }
            if (!st_fast.ok) {
                std::fprintf(stderr, "[G1] FAIL: L%02d M=%d fast_fma submit vk=%d host=%.1f ms\n",
                             layer_idx, M, int(st_fast.result), st_fast.host_total_ms);
                return 1;
            }
            rt.invalidate(b_out_f32);
            auto efast = compare_f32(ref_fp32_down.data(), static_cast<const float *>(b_out_f32.mapped), ref_fp32_down.size());

            bool pass_fast = st_fast.ok && !efast.has_nan_inf && efast.rel_l2 <= 1e-5 && efast.max_abs <= 1e-4;
            std::printf("[G1] L%02d M=%2d: A8_qdiff=%d | Gate=%.2e SiLU=%.2e | A8_mod=%.2e A8_fus=%.2e | FastFMA(rel=%.2e max=%.2e gpu=%.2fms) | %s\n",
                        layer_idx, M, q_byte_diffs, eg.rel_l2, es.rel_l2, ed.rel_l2, ef.rel_l2,
                        efast.rel_l2, efast.max_abs, st_fast.gpu_ms,
                        (pass_fast && pass_mod && pass_fus) ? "PASS" : "CHECK");
            csv.row("G1", "ffn_fast_fma", layer_idx, M, "super8_fp32fma", "gpu", 0, in_hash, st_fast.gpu_ms, st_fast.host_total_ms, 0, efast.rel_l2, efast.max_abs, pass_fast ? "PASS" : "CHECK");
            if (!pass_fast || !pass_mod || !pass_fus) total_fails++;
        }
    }

    // 3. G1 LM Head check (PackedQ6_8 sliced into 8 x 35.07 MB < 128 MiB to stay well under DRM hangcheck)
    {
        const int kSlices = 8;
        const int slice_rows = vocab / kSlices;       // 16000
        const int slice_groups = slice_rows / 4;      // 4000
        const int groups_per_wg = 16;
        const int wgs_per_slice = slice_groups / groups_per_wg; // 250
        const int total_wgs = wgs_per_slice * kSlices;          // 2000
        const size_t slice_bytes = size_t(slice_groups) * size_t(dim / 256) * sizeof(PackedQ6_8); // 35,072,000 B

        std::vector<PackedQ6_8> host_q68(size_t(vocab / 4) * size_t(dim / 256));
        pack_q6_8(*mv.token_embd, host_q68.data(), pool);

        VkBuf w_slices[8], b_pval{}, b_pid{}, b_logits{};
        VkDescriptorSet ds_h[8];
        rt.create_buffer(4ULL * total_wgs * sizeof(float), VK_BUFFER_USAGE_STORAGE_BUFFER_BIT, true, b_pval);
        rt.create_buffer(4ULL * total_wgs * sizeof(uint32_t), VK_BUFFER_USAGE_STORAGE_BUFFER_BIT, true, b_pid);
        rt.create_buffer(4ULL * slice_rows * sizeof(float), VK_BUFFER_USAGE_STORAGE_BUFFER_BIT, true, b_logits);
        for (int s = 0; s < kSlices; ++s) {
            rt.create_buffer(slice_bytes, VK_BUFFER_USAGE_STORAGE_BUFFER_BIT, false, w_slices[s]);
            std::memcpy(w_slices[s].mapped,
                        reinterpret_cast<const uint8_t *>(host_q68.data()) + size_t(s) * slice_bytes,
                        slice_bytes);
            rt.flush(w_slices[s]);
            rt.alloc_descriptor_set(p_head_q68, ds_h[s]);
            if (!rt.update_descriptor_set(ds_h[s], {
                {w_slices[s].buffer, 0, w_slices[s].size},
                {b_in_a8.buffer, 0, b_in_a8.size},
                {b_pval.buffer, 0, b_pval.size},
                {b_pid.buffer, 0, b_pid.size},
                {b_logits.buffer, 0, b_logits.size}})) {
                std::cerr << "[G1] FAIL: q6_8 head descriptor update (check maxStorageBufferRange)\n";
                return 1;
            }
        }

        // Check M=1..4 against CPU lm_head_q6_8_m1 (full logits + exact Top-1)
        std::vector<BlockA8> a8_4(4 * nb_in);
        for (int m = 0; m < 4; ++m) {
            quantize_a8(test_in.data() + size_t(m) * dim, a8_4.data() + size_t(m) * nb_in, size_t(dim));
        }
        std::memcpy(b_in_a8.mapped, a8_4.data(), a8_4.size() * sizeof(BlockA8));
        rt.flush(b_in_a8, 0, a8_4.size() * sizeof(BlockA8));

        std::vector<float> cpu_logits(4ULL * vocab);
        int32_t cpu_top1[4] = {};
        for (int m = 0; m < 4; ++m) {
            cpu_top1[m] = lm_head_q6_8_m1(host_q68.data(), vocab, dim, a8_4.data() + size_t(m) * nb_in,
                                          true, 1, 1.0f, nullptr, nullptr, cpu_logits.data() + size_t(m) * vocab, pool);
        }

        std::vector<float> gpu_logits(4ULL * vocab);
        for (int s = 0; s < kSlices; ++s) {
            PushHead pc{uint32_t(slice_groups), uint32_t(s * slice_rows), uint32_t(dim), 4u,
                        uint32_t(groups_per_wg), uint32_t(s * wgs_per_slice), uint32_t(total_wgs), 1u};
            rt.begin_cmd(cmd, true);
            rt.cmd_bind_and_dispatch(cmd, p_head_q68, ds_h[s], &pc, sizeof(pc), uint32_t(wgs_per_slice), 1u, 1u);
            rt.end_cmd(cmd);
            auto st = rt.submit_and_wait(cmd, false);
            if (!st.ok) {
                std::fprintf(stderr, "[G1] LM Head q6_8 slice %d submit failed vk=%d host=%.1f ms\n",
                             s, int(st.result), st.host_total_ms);
                total_fails++;
            }
            rt.invalidate(b_logits);
            const float *lp = static_cast<const float *>(b_logits.mapped);
            for (int m = 0; m < 4; ++m) {
                std::memcpy(gpu_logits.data() + size_t(m) * vocab + size_t(s) * slice_rows,
                            lp + size_t(m) * slice_rows, size_t(slice_rows) * sizeof(float));
            }
        }
        rt.invalidate(b_pval);
        rt.invalidate(b_pid);
        const float *pv = static_cast<const float *>(b_pval.mapped);
        const uint32_t *pi = static_cast<const uint32_t *>(b_pid.mapped);
        int top1_diffs = 0;
        for (int m = 0; m < 4; ++m) {
            float bv = -3.4e38f;
            uint32_t bi = 0xFFFFFFFFu;
            for (int w = 0; w < total_wgs; ++w) {
                float v = pv[m * total_wgs + w];
                uint32_t id = pi[m * total_wgs + w];
                if (v > bv || (v == bv && id < bi)) { bv = v; bi = id; }
            }
            if (int32_t(bi) != cpu_top1[m]) top1_diffs++;
            auto el = compare_f32(cpu_logits.data() + size_t(m) * vocab, gpu_logits.data() + size_t(m) * vocab, size_t(vocab));
            std::printf("[G1] LM Head q6_8 row=%d: cpu_id=%d gpu_id=%u (top1=%s) logits rel_l2=%.2e max_abs=%.2e\n",
                        m, cpu_top1[m], bi, int32_t(bi) == cpu_top1[m] ? "EXACT" : "DIFF", el.rel_l2, el.max_abs);
            if (el.has_nan_inf || el.rel_l2 > 1e-5) total_fails++;
        }
        if (top1_diffs != 0) total_fails++;

        for (int s = 0; s < kSlices; ++s) rt.destroy_buffer(w_slices[s]);
        rt.destroy_buffer(b_pval);
        rt.destroy_buffer(b_pid);
        rt.destroy_buffer(b_logits);
    }

    rt.destroy_buffer(b_w_gu); rt.destroy_buffer(b_w_dn);
    rt.destroy_buffer(b_in_f32); rt.destroy_buffer(b_in_a8);
    rt.destroy_buffer(b_gate); rt.destroy_buffer(b_up);
    rt.destroy_buffer(b_silu_f32); rt.destroy_buffer(b_mid_a8);
    rt.destroy_buffer(b_out_f32); rt.destroy_buffer(b_dbg_idot);
    rt.free_cmd_buffer(cmd);
    rt.destroy_pipeline(p_quant); rt.destroy_pipeline(p_gu);
    rt.destroy_pipeline(p_silu); rt.destroy_pipeline(p_down);
    rt.destroy_pipeline(p_fused); rt.destroy_pipeline(p_fast_gu); rt.destroy_pipeline(p_fast_dn);
    rt.destroy_pipeline(p_head_q68); rt.destroy_pipeline(p_head_raw);

    std::printf("[G1] %s (fails=%d)\n", total_fails == 0 ? "PASS" : "FAIL", total_fails);
    return total_fails == 0 ? 0 : 1;
}

// ============================================================================
// STAGE G2: Full FFN Benchmark (CPU NEON vs GPU Vulkan ABBA, 1-layer & 24-layer rotated)
// ============================================================================
static int run_stage_ffn(Runtime &rt, const ModelView &mv,
                         const std::vector<int> &layers, const std::vector<int> &row_list,
                         int repeats, const std::string &out_dir, int threads, bool pin, CsvLogger &csv) {
    write_manifest(out_dir, rt, "ffn", "", threads, pin, &mv);
    if (!rt.ok()) {
        std::cerr << "[G2] STOP: " << rt.caps().fail_reason << "\n";
        return 2;
    }

    const int dim = int(mv.meta().embedding_length);    // 2048
    const int ffn = int(mv.meta().feed_forward_length); // 7680
    const int row_strip = 64, k_tile = 1536;
    const int nb_in = dim / 32;
    const int nb_mid = ffn / 32;
    const int max_M = 16;
    const int n_layers = int(layers.size());
    const size_t gu_bytes = size_t(ffn / 4) * 2 * size_t(dim / 256) * sizeof(PackedQ4Super8); // 17,694,720 B
    const size_t dn_bytes = size_t(dim / 4) * size_t(ffn / 256) * sizeof(PackedQ4Super8);     //  8,847,360 B

    ThreadPool pool(threads, pin);
    std::printf("[G2] Packing & uploading %d FFN layer(s) (%.2f MiB total)...\n",
                n_layers, double(n_layers) * double(gu_bytes + dn_bytes) / (1024.0 * 1024.0));
    double t_up0 = now_ms();

    // Allocate GPU buffers per layer (each <= 17.69 MB << 128 MiB maxStorageBufferRange).
    // Because Adreno 702 has unified DEVICE_LOCAL|HOST_VISIBLE memory, CPU can ALSO read the same
    // buffers directly OR keep separate aligned CPU copy — we allocate a separate CPU buffer ONLY for
    // 1-layer or share mapped coherent pointers cleanly? Wait: coherent WC memory is slow for CPU reads!
    // So allocate cached CPU vectors (or host_cached buffers) for CPU baseline so CPU runs at 100% full speed!
    std::vector<VkBuf> gpu_gu(n_layers), gpu_dn(n_layers);
    std::vector<std::vector<PackedQ4Super8>> cpu_gu(n_layers), cpu_dn(n_layers);

    for (int i = 0; i < n_layers; ++i) {
        const auto &lw = mv.layers[size_t(layers[i])];
        cpu_gu[i].resize(gu_bytes / sizeof(PackedQ4Super8));
        cpu_dn[i].resize(dn_bytes / sizeof(PackedQ4Super8));
        pack_q4_super8_gate_up(*lw.ffn_gate, *lw.ffn_up, cpu_gu[i].data(), pool);
        pack_q4_super8_down_ktiled(*lw.ffn_down, row_strip, k_tile, cpu_dn[i].data(), pool);

        if (!rt.create_buffer(gu_bytes, VK_BUFFER_USAGE_STORAGE_BUFFER_BIT, false, gpu_gu[i]) ||
            !rt.create_buffer(dn_bytes, VK_BUFFER_USAGE_STORAGE_BUFFER_BIT, false, gpu_dn[i])) {
            std::cerr << "[G2] FAIL: GPU alloc at layer " << layers[i] << "\n";
            return 1;
        }
        std::memcpy(gpu_gu[i].mapped, cpu_gu[i].data(), gu_bytes);
        std::memcpy(gpu_dn[i].mapped, cpu_dn[i].data(), dn_bytes);
        rt.flush(gpu_gu[i]);
        rt.flush(gpu_dn[i]);
    }
    std::printf("[G2] Ready in %.1f ms (CPU cached + GPU device-local weights)\n", now_ms() - t_up0);

    // Pipelines
    struct PushQuant { uint32_t K, M; };
    struct PushGU { uint32_t rows, K, M, debug_idot; };
    struct PushSilu { uint32_t K, M, write_f32; };
    struct PushDown { uint32_t rows, K, M, row_strip, k_tile; };
    struct PushFused { uint32_t rows, K, M; };
    struct PushF16Mv { uint32_t rows, K, M, mode, row_strip, k_tile; };
    struct PushSiluF32 { uint32_t total; };

    ComputePipeline p_quant{}, p_gu{}, p_silu{}, p_down{}, p_fast_gu{}, p_fast_dn{}, p_f16_mv{}, p_silu_f32{};
    rt.create_pipeline(spv::k_q4_quant_a8, sizeof(spv::k_q4_quant_a8) / 4, 2, sizeof(PushQuant), p_quant);
    rt.create_pipeline(spv::k_q4_super8_gate_up, sizeof(spv::k_q4_super8_gate_up) / 4, 5, sizeof(PushGU), p_gu);
    rt.create_pipeline(spv::k_silu_quant_a8, sizeof(spv::k_silu_quant_a8) / 4, 4, sizeof(PushSilu), p_silu);
    rt.create_pipeline(spv::k_q4_down_ktiled, sizeof(spv::k_q4_down_ktiled) / 4, 3, sizeof(PushDown), p_down);
    rt.create_pipeline(spv::k_q4_fast_gu_silu, sizeof(spv::k_q4_fast_gu_silu) / 4, 3, sizeof(PushFused), p_fast_gu);
    rt.create_pipeline(spv::k_q4_fast_down, sizeof(spv::k_q4_fast_down) / 4, 3, sizeof(PushDown), p_fast_dn);
    bool has_f16_pipe = rt.caps().has_fp16_int8 &&
        rt.create_pipeline(spv::k_q4_fp16_matvec, sizeof(spv::k_q4_fp16_matvec) / 4, 4, sizeof(PushF16Mv), p_f16_mv) &&
        rt.create_pipeline(spv::k_silu_f32, sizeof(spv::k_silu_f32) / 4, 3, sizeof(PushSiluF32), p_silu_f32);

    VkBuf b_in_f32{}, b_in_a8{}, b_gate{}, b_up{}, b_mid_f32{}, b_mid_a8{}, b_out_f32{}, b_dbg_dummy{};
    rt.create_buffer(size_t(max_M) * dim * 4, VK_BUFFER_USAGE_STORAGE_BUFFER_BIT, false, b_in_f32);
    rt.create_buffer(size_t(max_M) * nb_in * sizeof(BlockA8), VK_BUFFER_USAGE_STORAGE_BUFFER_BIT, false, b_in_a8);
    rt.create_buffer(size_t(max_M) * ffn * 4, VK_BUFFER_USAGE_STORAGE_BUFFER_BIT, false, b_gate);
    rt.create_buffer(size_t(max_M) * ffn * 4, VK_BUFFER_USAGE_STORAGE_BUFFER_BIT, false, b_up);
    rt.create_buffer(size_t(max_M) * ffn * 4, VK_BUFFER_USAGE_STORAGE_BUFFER_BIT, false, b_mid_f32);
    rt.create_buffer(size_t(max_M) * nb_mid * sizeof(BlockA8), VK_BUFFER_USAGE_STORAGE_BUFFER_BIT, false, b_mid_a8);
    rt.create_buffer(size_t(max_M) * dim * 4, VK_BUFFER_USAGE_STORAGE_BUFFER_BIT, true, b_out_f32); // cached for fast CPU readback!
    rt.create_buffer(256, VK_BUFFER_USAGE_STORAGE_BUFFER_BIT, false, b_dbg_dummy);

    VkDescriptorSet ds_quant, ds_silu, ds_silu_f32 = VK_NULL_HANDLE;
    rt.alloc_descriptor_set(p_quant, ds_quant);
    rt.alloc_descriptor_set(p_silu, ds_silu);
    rt.update_descriptor_set(ds_quant, {{b_in_f32.buffer, 0, b_in_f32.size}, {b_in_a8.buffer, 0, b_in_a8.size}});
    rt.update_descriptor_set(ds_silu, {{b_gate.buffer, 0, b_gate.size}, {b_up.buffer, 0, b_up.size},
                                       {b_mid_f32.buffer, 0, b_mid_f32.size}, {b_mid_a8.buffer, 0, b_mid_a8.size}});
    if (has_f16_pipe) {
        rt.alloc_descriptor_set(p_silu_f32, ds_silu_f32);
        rt.update_descriptor_set(ds_silu_f32, {{b_gate.buffer, 0, b_gate.size}, {b_up.buffer, 0, b_up.size},
                                               {b_mid_f32.buffer, 0, b_mid_f32.size}});
    }

    std::vector<VkDescriptorSet> ds_gu(n_layers), ds_dn(n_layers), ds_fgu(n_layers), ds_fdn(n_layers);
    std::vector<VkDescriptorSet> ds_f16_gu(n_layers), ds_f16_dn(n_layers);
    for (int i = 0; i < n_layers; ++i) {
        rt.alloc_descriptor_set(p_gu, ds_gu[i]);
        rt.alloc_descriptor_set(p_down, ds_dn[i]);
        rt.alloc_descriptor_set(p_fast_gu, ds_fgu[i]);
        rt.alloc_descriptor_set(p_fast_dn, ds_fdn[i]);
        rt.update_descriptor_set(ds_gu[i], {{gpu_gu[i].buffer, 0, gpu_gu[i].size}, {b_in_a8.buffer, 0, b_in_a8.size},
                                            {b_gate.buffer, 0, b_gate.size}, {b_up.buffer, 0, b_up.size},
                                            {b_dbg_dummy.buffer, 0, b_dbg_dummy.size}});
        rt.update_descriptor_set(ds_dn[i], {{gpu_dn[i].buffer, 0, gpu_dn[i].size}, {b_mid_a8.buffer, 0, b_mid_a8.size},
                                            {b_out_f32.buffer, 0, b_out_f32.size}});
        rt.update_descriptor_set(ds_fgu[i], {{gpu_gu[i].buffer, 0, gpu_gu[i].size}, {b_in_f32.buffer, 0, b_in_f32.size},
                                             {b_mid_f32.buffer, 0, b_mid_f32.size}});
        rt.update_descriptor_set(ds_fdn[i], {{gpu_dn[i].buffer, 0, gpu_dn[i].size}, {b_mid_f32.buffer, 0, b_mid_f32.size},
                                             {b_out_f32.buffer, 0, b_out_f32.size}});
        if (has_f16_pipe) {
            rt.alloc_descriptor_set(p_f16_mv, ds_f16_gu[i]);
            rt.alloc_descriptor_set(p_f16_mv, ds_f16_dn[i]);
            rt.update_descriptor_set(ds_f16_gu[i], {{gpu_gu[i].buffer, 0, gpu_gu[i].size}, {b_in_f32.buffer, 0, b_in_f32.size},
                                                    {b_gate.buffer, 0, b_gate.size}, {b_up.buffer, 0, b_up.size}});
            rt.update_descriptor_set(ds_f16_dn[i], {{gpu_dn[i].buffer, 0, gpu_dn[i].size}, {b_mid_f32.buffer, 0, b_mid_f32.size},
                                                    {b_out_f32.buffer, 0, b_out_f32.size}, {b_out_f32.buffer, 0, b_out_f32.size}});
        }
    }

    VkCommandBuffer cmd = rt.alloc_cmd_buffer();

    // Deterministic input
    std::vector<float> in_f32(size_t(max_M) * dim);
    std::mt19937 rng(42u);
    std::normal_distribution<float> nd(0.0f, 0.5f);
    for (float &v : in_f32) v = nd(rng);

    std::vector<float> cpu_out(size_t(max_M) * dim);
    std::vector<float> gpu_out(size_t(max_M) * dim);
    std::vector<BlockA8Pair> cpu_in_a8p(dim / 64), cpu_mid_a8p(ffn / 64);
    std::vector<BlockA8> cpu_in_a8(size_t(max_M) * nb_in), cpu_mid_a8(size_t(max_M) * nb_mid);

    for (int M : row_list) {
        if (M < 1 || M > max_M) continue;
        uint64_t in_hash = fnv1a_bytes(in_f32.data(), size_t(M) * dim * sizeof(float));
        uint32_t m_tiles = uint32_t((M + 3) / 4);
        PushQuant pc_q{uint32_t(dim), uint32_t(M)};
        PushGU pc_gu{uint32_t(ffn), uint32_t(dim), uint32_t(M), 0u};
        PushSilu pc_si{uint32_t(ffn), uint32_t(M), 0u};
        PushDown pc_dn{uint32_t(dim), uint32_t(ffn), uint32_t(M), uint32_t(row_strip), uint32_t(k_tile)};
        PushFused pc_fu{uint32_t(ffn), uint32_t(dim), uint32_t(M)};

        // mode: 0 = A8-int32, 1 = FastFP32, 2 = FP16-split
        auto run_gpu_one_layer = [&](int li, int variant, double *out_gpu_ms, bool *out_ok) -> double {
            double t0 = now_ms();
            std::memcpy(b_in_f32.mapped, in_f32.data(), size_t(M) * dim * sizeof(float));
            rt.flush(b_in_f32, 0, size_t(M) * dim * sizeof(float));

            rt.begin_cmd(cmd, true);
            rt.cmd_write_timestamp(cmd, VK_PIPELINE_STAGE_TOP_OF_PIPE_BIT, 0);
            if (variant == 2) {
                PushF16Mv pc_fgu{uint32_t(ffn), uint32_t(dim), uint32_t(M), 0u, uint32_t(row_strip), uint32_t(k_tile)};
                PushSiluF32 pc_sf{uint32_t(M * ffn)};
                PushF16Mv pc_fdn{uint32_t(dim), uint32_t(ffn), uint32_t(M), 1u, uint32_t(row_strip), uint32_t(k_tile)};
                rt.cmd_bind_and_dispatch(cmd, p_f16_mv, ds_f16_gu[li], &pc_fgu, sizeof(pc_fgu), uint32_t(ffn / 4), m_tiles, 2u);
                rt.cmd_compute_barrier(cmd);
                rt.cmd_bind_and_dispatch(cmd, p_silu_f32, ds_silu_f32, &pc_sf, sizeof(pc_sf), uint32_t((M * ffn + 63) / 64), 1u, 1u);
                rt.cmd_compute_barrier(cmd);
                rt.cmd_bind_and_dispatch(cmd, p_f16_mv, ds_f16_dn[li], &pc_fdn, sizeof(pc_fdn), uint32_t(dim / 4), m_tiles, 1u);
            } else if (variant == 1) {
                rt.cmd_bind_and_dispatch(cmd, p_fast_gu, ds_fgu[li], &pc_fu, sizeof(pc_fu), uint32_t(ffn / 4), m_tiles, 1u);
                rt.cmd_compute_barrier(cmd);
                rt.cmd_bind_and_dispatch(cmd, p_fast_dn, ds_fdn[li], &pc_dn, sizeof(pc_dn), uint32_t(dim / 4), m_tiles, 1u);
            } else {
                rt.cmd_bind_and_dispatch(cmd, p_quant, ds_quant, &pc_q, sizeof(pc_q), uint32_t(nb_in), uint32_t(M), 1u);
                rt.cmd_compute_barrier(cmd);
                rt.cmd_bind_and_dispatch(cmd, p_gu, ds_gu[li], &pc_gu, sizeof(pc_gu), uint32_t(ffn / 4), 2u, m_tiles);
                rt.cmd_compute_barrier(cmd);
                rt.cmd_bind_and_dispatch(cmd, p_silu, ds_silu, &pc_si, sizeof(pc_si), uint32_t(nb_mid), uint32_t(M), 1u);
                rt.cmd_compute_barrier(cmd);
                rt.cmd_bind_and_dispatch(cmd, p_down, ds_dn[li], &pc_dn, sizeof(pc_dn), uint32_t(dim / 4), 1u, m_tiles);
            }
            rt.cmd_write_timestamp(cmd, VK_PIPELINE_STAGE_BOTTOM_OF_PIPE_BIT, 1);
            rt.end_cmd(cmd);

            auto st = rt.submit_and_wait(cmd, true, 0, 1);
            if (out_ok) *out_ok = st.ok;
            if (st.ok) {
                rt.invalidate(b_out_f32, 0, size_t(M) * dim * sizeof(float));
                std::memcpy(gpu_out.data(), b_out_f32.mapped, size_t(M) * dim * sizeof(float));
            }
            double t1 = now_ms();
            if (out_gpu_ms) *out_gpu_ms = st.gpu_ms;
            return t1 - t0;
        };

        auto run_cpu_one_layer = [&](int li) -> double {
            double t0 = now_ms();
            cpu_ffn_prod(cpu_gu[li].data(), cpu_dn[li].data(), ffn, dim, row_strip, k_tile,
                         M, in_f32.data(), cpu_out.data(),
                         cpu_in_a8p, cpu_mid_a8p, cpu_in_a8, cpu_mid_a8, pool);
            return now_ms() - t0;
        };

        const int primary_var = has_f16_pipe ? 2 : 0;
        const char *primary_name = has_f16_pipe ? "GPU FP16-Split" : "GPU A8-Int32";
        const char *primary_tag  = has_f16_pipe ? "super8_fp16" : "super8_a8";

        // Warmup >= 5 iterations
        bool gpu_alive = true;
        for (int w = 0; w < 5; ++w) {
            int li = w % n_layers;
            run_cpu_one_layer(li);
            double gm = 0; bool ok = false;
            run_gpu_one_layer(li, primary_var, &gm, &ok);
            if (!ok) { gpu_alive = false; break; }
        }

        // Verify numerical agreement on layer 0 before timing
        run_cpu_one_layer(0);
        std::vector<float> ref_fp32_out;
        cpu_ffn_fp32_ref(cpu_gu[0].data(), cpu_dn[0].data(), ffn, dim, row_strip, k_tile, M, in_f32.data(), ref_fp32_out);
        ErrStats err_primary{};
        if (gpu_alive) {
            double gm_chk = 0; bool ok = false;
            run_gpu_one_layer(0, primary_var, &gm_chk, &ok);
            if (!ok) gpu_alive = false;
            else err_primary = compare_f32(ref_fp32_out.data(), gpu_out.data(), size_t(M) * dim);
        }

        std::vector<double> t_cpu, t_gp_h, t_gp_d;
        for (int rep = 0; rep < repeats; ++rep) {
            int li = rep % n_layers;
            bool cpu_first = ((rep & 1) == 0);
            double c_ms = 0, gh = 0, gd = -1.0;
            bool gok = false;
            if (cpu_first) {
                c_ms = run_cpu_one_layer(li);
                if (gpu_alive) gh = run_gpu_one_layer(li, primary_var, &gd, &gok);
            } else {
                if (gpu_alive) gh = run_gpu_one_layer(li, primary_var, &gd, &gok);
                c_ms = run_cpu_one_layer(li);
            }
            t_cpu.push_back(c_ms);
            csv.row("G2", "ffn_per_layer", layers[li], M, "super8", "cpu_neon", rep, in_hash, -1.0, c_ms, 0, 0, 0, "OK");
            if (gpu_alive && gok) {
                t_gp_h.push_back(gh); t_gp_d.push_back(gd);
                csv.row("G2", "ffn_per_layer", layers[li], M, primary_tag, "gpu_vk", rep, in_hash, gd, gh, 0, err_primary.rel_l2, err_primary.max_abs, "OK");
            } else if (gpu_alive && !gok) {
                gpu_alive = false;
                csv.row("G2", "ffn_per_layer", layers[li], M, primary_tag, "gpu_vk", rep, in_hash, -1.0, gh, 0, -1.0, -1.0, "DEVICE_LOST");
            }
        }

        auto sc = summarize(t_cpu);
        std::printf("\n[G2] === M=%2d (%d layers rotated, n=%d) ===\n", M, n_layers, repeats);
        std::printf("  CPU NEON (%dT)  : mean=%6.3f ms  p50=%6.3f  p95=%6.3f  (24L=%6.2f ms)\n",
                    threads, sc.mean, sc.p50, sc.p95, sc.mean * 24.0);
        if (!t_gp_h.empty()) {
            auto sg_h = summarize(t_gp_h), sg_d = summarize(t_gp_d);
            double speedup = sc.mean / sg_h.mean;
            std::printf("  %-14s : mean=%6.3f ms  p50=%6.3f  p95=%6.3f  gpu_ts=%6.3f  (24L=%6.2f ms, vs_fp32_rel=%.2e)\n",
                        primary_name, sg_h.mean, sg_h.p50, sg_h.p95, sg_d.mean, sg_h.mean * 24.0, err_primary.rel_l2);
            std::printf("  Speedup (GPU vs CPU): %.2fx", speedup);
            if (M == 4) std::printf("  [Gate <=7.0 ms: %s]", sg_h.mean <= 7.0 ? "PASS" : "FAIL");
            if (M == 2) std::printf("  [Gate <=3.3 ms: %s]", sg_h.mean <= 3.3 ? "PASS" : "FAIL");
            if (M == 1) std::printf("  [Gate <=2.6 ms: %s]", sg_h.mean <= 2.6 ? "PASS" : "FAIL");
            if (M == 8) std::printf("  [Gate >=1.30x: %s]", speedup >= 1.30 ? "PASS" : "FAIL");
            std::printf("\n");
        } else {
            std::printf("  %-14s : FAILED (VK_ERROR_DEVICE_LOST / DRM hangcheck timeout)\n", primary_name);
            break;
        }
    }

    for (int i = 0; i < n_layers; ++i) {
        rt.destroy_buffer(gpu_gu[i]);
        rt.destroy_buffer(gpu_dn[i]);
    }
    rt.destroy_buffer(b_in_f32); rt.destroy_buffer(b_in_a8);
    rt.destroy_buffer(b_gate); rt.destroy_buffer(b_up);
    rt.destroy_buffer(b_mid_f32); rt.destroy_buffer(b_mid_a8);
    rt.destroy_buffer(b_out_f32); rt.destroy_buffer(b_dbg_dummy);
    rt.free_cmd_buffer(cmd);
    rt.destroy_pipeline(p_quant); rt.destroy_pipeline(p_gu);
    rt.destroy_pipeline(p_silu); rt.destroy_pipeline(p_down);
    rt.destroy_pipeline(p_fast_gu); rt.destroy_pipeline(p_fast_dn);
    if (has_f16_pipe) { rt.destroy_pipeline(p_f16_mv); rt.destroy_pipeline(p_silu_f32); }
    return 0;
}

// ============================================================================
// STAGE G3: Independent Tied LM Head Benchmark (PackedQ6_8 & Raw Q6_K)
// ============================================================================
static int run_stage_head(Runtime &rt, const ModelView &mv, const std::string &head_mode,
                          const std::vector<int> &row_list, int repeats,
                          const std::string &out_dir, int threads, bool pin, CsvLogger &csv) {
    write_manifest(out_dir, rt, "head", "", threads, pin, &mv);
    if (!rt.ok()) {
        std::cerr << "[G3] STOP: " << rt.caps().fail_reason << "\n";
        return 2;
    }

    const int dim = int(mv.meta().embedding_length); // 2048
    const int vocab = int(mv.meta().vocab_size);        // 128000
    const int nb_in = dim / 32;
    ThreadPool pool(threads, pin);

    struct PushQuant { uint32_t K, M; };
    struct PushHead { uint32_t slice_n, row_off, K, M, per_wg, wg_off, total_wgs, write_logits; };

    ComputePipeline p_quant{}, p_q68{}, p_raw{};
    rt.create_pipeline(spv::k_q4_quant_a8, sizeof(spv::k_q4_quant_a8) / 4, 2, sizeof(PushQuant), p_quant);
    rt.create_pipeline(spv::k_q6_8_head_top1, sizeof(spv::k_q6_8_head_top1) / 4, 5, sizeof(PushHead), p_q68);
    rt.create_pipeline(spv::k_q6k_raw_head_top1, sizeof(spv::k_q6k_raw_head_top1) / 4, 5, sizeof(PushHead), p_raw);

    std::vector<float> in_f32(4ULL * dim);
    std::mt19937 rng(777u);
    std::normal_distribution<float> nd(0.0f, 0.5f);
    for (float &v : in_f32) v = nd(rng);
    uint64_t in_hash = fnv1a_bytes(in_f32.data(), in_f32.size() * sizeof(float));

    VkBuf b_in_f32{}, b_in_a8{}, b_pval{}, b_pid{}, b_dummy_logits{};
    rt.create_buffer(4ULL * dim * sizeof(float), VK_BUFFER_USAGE_STORAGE_BUFFER_BIT, false, b_in_f32);
    rt.create_buffer(4ULL * nb_in * sizeof(BlockA8), VK_BUFFER_USAGE_STORAGE_BUFFER_BIT, false, b_in_a8);
    rt.create_buffer(4ULL * 4096 * sizeof(float), VK_BUFFER_USAGE_STORAGE_BUFFER_BIT, true, b_pval);
    rt.create_buffer(4ULL * 4096 * sizeof(uint32_t), VK_BUFFER_USAGE_STORAGE_BUFFER_BIT, true, b_pid);
    rt.create_buffer(256, VK_BUFFER_USAGE_STORAGE_BUFFER_BIT, false, b_dummy_logits);

    VkDescriptorSet ds_quant;
    rt.alloc_descriptor_set(p_quant, ds_quant);
    rt.update_descriptor_set(ds_quant, {{b_in_f32.buffer, 0, b_in_f32.size}, {b_in_a8.buffer, 0, b_in_a8.size}});
    VkCommandBuffer cmd = rt.alloc_cmd_buffer();

    // CPU PackedQ6_8 baseline (always needed for CPU reference)
    std::vector<PackedQ6_8> cpu_q68(size_t(vocab / 4) * size_t(dim / 256));
    pack_q6_8(*mv.token_embd, cpu_q68.data(), pool);
    std::vector<BlockA8> cpu_a8(4 * nb_in);

    auto run_cpu_head = [&](int M, int32_t out_ids[4]) -> double {
        double t0 = now_ms();
        for (int m = 0; m < M; ++m) {
            quantize_a8(in_f32.data() + size_t(m) * dim, cpu_a8.data() + size_t(m) * nb_in, size_t(dim));
        }
        if (M == 1) {
            out_ids[0] = lm_head_q6_8_m1(cpu_q68.data(), vocab, dim, cpu_a8.data(), true, 1, 1.0f, nullptr, nullptr, nullptr, pool);
        } else {
            const BlockA8 *ptrs[4] = {cpu_a8.data(), cpu_a8.data() + nb_in, cpu_a8.data() + 2 * nb_in, cpu_a8.data() + 3 * nb_in};
            lm_head_q6_8_batch_argmax(cpu_q68.data(), vocab, dim, M, ptrs, out_ids, pool);
        }
        return now_ms() - t0;
    };

    // Part A: GPU PackedQ6_8 (8 slices x 35.07 MB = 280.58 MB, submitted per-slice to avoid 900ms DRM hangcheck)
    if (head_mode == "q6_8" || head_mode == "both") {
        const int kSlices = 8;
        const int slice_rows = vocab / kSlices;
        const int slice_groups = slice_rows / 4;
        const int groups_per_wg = 16;
        const int wgs_per_slice = slice_groups / groups_per_wg;
        const int total_wgs = wgs_per_slice * kSlices;
        const size_t slice_bytes = size_t(slice_groups) * size_t(dim / 256) * sizeof(PackedQ6_8);

        VkBuf ws[8];
        VkDescriptorSet ds_h[8];
        for (int s = 0; s < kSlices; ++s) {
            rt.create_buffer(slice_bytes, VK_BUFFER_USAGE_STORAGE_BUFFER_BIT, false, ws[s]);
            std::memcpy(ws[s].mapped, reinterpret_cast<const uint8_t *>(cpu_q68.data()) + size_t(s) * slice_bytes, slice_bytes);
            rt.flush(ws[s]);
            rt.alloc_descriptor_set(p_q68, ds_h[s]);
            rt.update_descriptor_set(ds_h[s], {
                {ws[s].buffer, 0, ws[s].size}, {b_in_a8.buffer, 0, b_in_a8.size},
                {b_pval.buffer, 0, b_pval.size}, {b_pid.buffer, 0, b_pid.size},
                {b_dummy_logits.buffer, 0, b_dummy_logits.size}});
        }

        for (int M : row_list) {
            if (M < 1 || M > 4) continue;
            auto run_gpu_q68 = [&](int32_t out_ids[4], double *out_gpu_ms, bool *out_ok) -> double {
                double t0 = now_ms();
                std::memcpy(b_in_f32.mapped, in_f32.data(), size_t(M) * dim * sizeof(float));
                rt.flush(b_in_f32, 0, size_t(M) * dim * sizeof(float));
                double sum_gpu = 0.0;
                bool all_ok = true;
                // Quantize once
                rt.begin_cmd(cmd, true);
                rt.cmd_write_timestamp(cmd, VK_PIPELINE_STAGE_TOP_OF_PIPE_BIT, 0);
                PushQuant pcq{uint32_t(dim), uint32_t(M)};
                rt.cmd_bind_and_dispatch(cmd, p_quant, ds_quant, &pcq, sizeof(pcq), uint32_t(nb_in), uint32_t(M), 1u);
                rt.cmd_write_timestamp(cmd, VK_PIPELINE_STAGE_BOTTOM_OF_PIPE_BIT, 1);
                rt.end_cmd(cmd);
                auto stq = rt.submit_and_wait(cmd, true, 0, 1);
                if (!stq.ok) all_ok = false;
                if (stq.gpu_ms > 0) sum_gpu += stq.gpu_ms;

                // Dispatch 2 slices per submit (4 submits total) so each stays << 900ms DRM hangcheck
                for (int s0 = 0; s0 < kSlices && all_ok; s0 += 2) {
                    rt.begin_cmd(cmd, true);
                    rt.cmd_write_timestamp(cmd, VK_PIPELINE_STAGE_TOP_OF_PIPE_BIT, 0);
                    for (int s = s0; s < s0 + 2; ++s) {
                        PushHead pch{uint32_t(slice_groups), uint32_t(s * slice_rows), uint32_t(dim), uint32_t(M),
                                     uint32_t(groups_per_wg), uint32_t(s * wgs_per_slice), uint32_t(total_wgs), 0u};
                        rt.cmd_bind_and_dispatch(cmd, p_q68, ds_h[s], &pch, sizeof(pch), uint32_t(wgs_per_slice), 1u, 1u);
                    }
                    rt.cmd_write_timestamp(cmd, VK_PIPELINE_STAGE_BOTTOM_OF_PIPE_BIT, 1);
                    rt.end_cmd(cmd);
                    auto st = rt.submit_and_wait(cmd, true, 0, 1);
                    if (!st.ok) all_ok = false;
                    if (st.gpu_ms > 0) sum_gpu += st.gpu_ms;
                }
                if (out_ok) *out_ok = all_ok;
                if (all_ok) {
                    rt.invalidate(b_pval, 0, size_t(M) * total_wgs * sizeof(float));
                    rt.invalidate(b_pid, 0, size_t(M) * total_wgs * sizeof(uint32_t));
                    const float *pv = static_cast<const float *>(b_pval.mapped);
                    const uint32_t *pi = static_cast<const uint32_t *>(b_pid.mapped);
                    for (int m = 0; m < M; ++m) {
                        float bv = -3.4e38f; uint32_t bi = 0xFFFFFFFFu;
                        for (int w = 0; w < total_wgs; ++w) {
                            float v = pv[m * total_wgs + w];
                            uint32_t id = pi[m * total_wgs + w];
                            if (v > bv || (v == bv && id < bi)) { bv = v; bi = id; }
                        }
                        out_ids[m] = int32_t(bi);
                    }
                }
                double t1 = now_ms();
                if (out_gpu_ms) *out_gpu_ms = all_ok ? sum_gpu : -1.0;
                return t1 - t0;
            };

            int32_t cid[4] = {}, gid[4] = {};
            bool alive = true;
            for (int w = 0; w < 2 && alive; ++w) {
                double gm = 0; bool ok = false;
                run_cpu_head(M, cid);
                run_gpu_q68(gid, &gm, &ok);
                if (!ok) alive = false;
            }
            int diffs = 0;
            std::vector<double> tc, tgh, tgd;
            for (int rep = 0; rep < repeats; ++rep) {
                double cm = 0, gh = 0, gd = -1.0; bool ok = false;
                if ((rep & 1) == 0) {
                    cm = run_cpu_head(M, cid);
                    if (alive) gh = run_gpu_q68(gid, &gd, &ok);
                } else {
                    if (alive) gh = run_gpu_q68(gid, &gd, &ok);
                    cm = run_cpu_head(M, cid);
                }
                tc.push_back(cm);
                csv.row("G3", "head_q6_8", -1, M, "q6_8", "cpu_neon", rep, in_hash, -1.0, cm, 0, 0, 0, "OK");
                if (alive && ok) {
                    int d = 0;
                    for (int m = 0; m < M; ++m) if (cid[m] != gid[m]) d++;
                    diffs += d;
                    tgh.push_back(gh); tgd.push_back(gd);
                    csv.row("G3", "head_q6_8", -1, M, "q6_8", "gpu_vk", rep, in_hash, gd, gh, 0, 0, double(d), d == 0 ? "EXACT" : "DIFF");
                } else if (alive) {
                    alive = false;
                    csv.row("G3", "head_q6_8", -1, M, "q6_8", "gpu_vk", rep, in_hash, -1.0, gh, 0, -1.0, -1.0, "DEVICE_LOST");
                }
            }
            auto sc = summarize(tc);
            if (!tgh.empty()) {
                auto sg = summarize(tgh), sgd = summarize(tgd);
                double drop = (sc.mean - sg.mean) / sc.mean * 100.0;
                std::printf("[G3] LM Head q6_8 M=%d: CPU mean=%6.2f ms (p50=%6.2f) | GPU mean=%6.2f ms (p50=%6.2f, ts=%6.2f) | drop=%+.1f%% diffs=%d [Gate >=15%%: %s]\n",
                            M, sc.mean, sc.p50, sg.mean, sg.p50, sgd.mean, drop, diffs, (drop >= 15.0 && diffs == 0) ? "PASS" : "FAIL");
            } else {
                std::printf("[G3] LM Head q6_8 M=%d: CPU mean=%6.2f ms | GPU FAILED (DEVICE_LOST)\n", M, sc.mean);
            }
        }
        for (int s = 0; s < kSlices; ++s) rt.destroy_buffer(ws[s]);
    }

    // Part B: GPU Raw GGUF Q6_K (8 slices x 26.88 MB = 215.04 MB, per-slice submit to avoid DRM hangcheck)
    if (head_mode == "raw" || head_mode == "both") {
        const int kSlices = 8;
        const int slice_rows = vocab / kSlices; // 16000
        const int rows_per_wg = 64;
        const int wgs_per_slice = slice_rows / rows_per_wg; // 250
        const int total_wgs = wgs_per_slice * kSlices;      // 2000
        const size_t slice_bytes = size_t(slice_rows) * mv.token_embd->row_bytes; // 26,880,000 B

        VkBuf ws[8];
        VkDescriptorSet ds_h[8];
        for (int s = 0; s < kSlices; ++s) {
            rt.create_buffer(slice_bytes, VK_BUFFER_USAGE_STORAGE_BUFFER_BIT, false, ws[s]);
            std::memcpy(ws[s].mapped, mv.token_embd->data + size_t(s) * slice_bytes, slice_bytes);
            rt.flush(ws[s]);
            rt.alloc_descriptor_set(p_raw, ds_h[s]);
            rt.update_descriptor_set(ds_h[s], {
                {ws[s].buffer, 0, ws[s].size}, {b_in_f32.buffer, 0, b_in_f32.size},
                {b_pval.buffer, 0, b_pval.size}, {b_pid.buffer, 0, b_pid.size},
                {b_dummy_logits.buffer, 0, b_dummy_logits.size}});
        }

        for (int M : row_list) {
            if (M < 1 || M > 4) continue;
            auto run_gpu_raw = [&](int32_t out_ids[4], double *out_gpu_ms, bool *out_ok) -> double {
                double t0 = now_ms();
                std::memcpy(b_in_f32.mapped, in_f32.data(), size_t(M) * dim * sizeof(float));
                rt.flush(b_in_f32, 0, size_t(M) * dim * sizeof(float));
                double sum_gpu = 0.0;
                bool all_ok = true;
                for (int s = 0; s < kSlices && all_ok; ++s) {
                    rt.begin_cmd(cmd, true);
                    rt.cmd_write_timestamp(cmd, VK_PIPELINE_STAGE_TOP_OF_PIPE_BIT, 0);
                    PushHead pch{uint32_t(slice_rows), uint32_t(s * slice_rows), uint32_t(dim), uint32_t(M),
                                 uint32_t(rows_per_wg), uint32_t(s * wgs_per_slice), uint32_t(total_wgs), 0u};
                    rt.cmd_bind_and_dispatch(cmd, p_raw, ds_h[s], &pch, sizeof(pch), uint32_t(wgs_per_slice), 1u, 1u);
                    rt.cmd_write_timestamp(cmd, VK_PIPELINE_STAGE_BOTTOM_OF_PIPE_BIT, 1);
                    rt.end_cmd(cmd);
                    auto st = rt.submit_and_wait(cmd, true, 0, 1);
                    if (!st.ok) all_ok = false;
                    if (st.gpu_ms > 0) sum_gpu += st.gpu_ms;
                }
                if (out_ok) *out_ok = all_ok;
                if (all_ok) {
                    rt.invalidate(b_pval, 0, size_t(M) * total_wgs * sizeof(float));
                    rt.invalidate(b_pid, 0, size_t(M) * total_wgs * sizeof(uint32_t));
                    const float *pv = static_cast<const float *>(b_pval.mapped);
                    const uint32_t *pi = static_cast<const uint32_t *>(b_pid.mapped);
                    for (int m = 0; m < M; ++m) {
                        float bv = -3.4e38f; uint32_t bi = 0xFFFFFFFFu;
                        for (int w = 0; w < total_wgs; ++w) {
                            float v = pv[m * total_wgs + w];
                            uint32_t id = pi[m * total_wgs + w];
                            if (v > bv || (v == bv && id < bi)) { bv = v; bi = id; }
                        }
                        out_ids[m] = int32_t(bi);
                    }
                }
                double t1 = now_ms();
                if (out_gpu_ms) *out_gpu_ms = all_ok ? sum_gpu : -1.0;
                return t1 - t0;
            };

            int32_t cid[4] = {}, gid[4] = {};
            bool alive = true;
            { double gm = 0; bool ok = false; run_cpu_head(M, cid); run_gpu_raw(gid, &gm, &ok); if (!ok) alive = false; }
            std::vector<double> tc, tgh, tgd;
            int diffs = 0;
            for (int rep = 0; rep < std::min(repeats, 5); ++rep) {
                double cm = run_cpu_head(M, cid);
                double gd = -1.0, gh = 0.0; bool ok = false;
                if (alive) gh = run_gpu_raw(gid, &gd, &ok);
                tc.push_back(cm);
                if (alive && ok) {
                    int d = 0;
                    for (int m = 0; m < M; ++m) if (cid[m] != gid[m]) d++;
                    diffs += d;
                    tgh.push_back(gh); tgd.push_back(gd);
                    csv.row("G3", "head_raw_q6k", -1, M, "raw_q6k", "gpu_vk", rep, in_hash, gd, gh, 0, 0, double(d), "OK");
                } else if (alive) {
                    alive = false;
                    csv.row("G3", "head_raw_q6k", -1, M, "raw_q6k", "gpu_vk", rep, in_hash, -1.0, gh, 0, -1.0, -1.0, "DEVICE_LOST");
                }
            }
            auto sc = summarize(tc);
            if (!tgh.empty()) {
                auto sg = summarize(tgh), sgd = summarize(tgd);
                double drop = (sc.mean - sg.mean) / sc.mean * 100.0;
                std::printf("[G3] LM Head raw_q6k M=%d: CPU(q6_8)=%6.2f ms | GPU(raw_f32)=%6.2f ms (p50=%6.2f, ts=%6.2f) | drop=%+.1f%% top1_vs_a8_diff=%d [Gate >=15%%: %s]\n",
                            M, sc.mean, sg.mean, sg.p50, sgd.mean, drop, diffs, (drop >= 15.0) ? "PASS" : "FAIL");
            } else {
                std::printf("[G3] LM Head raw_q6k M=%d: CPU(q6_8)=%6.2f ms | GPU(raw_f32) FAILED (DEVICE_LOST)\n", M, sc.mean);
            }
        }
        for (int s = 0; s < kSlices; ++s) rt.destroy_buffer(ws[s]);
    }

    rt.destroy_buffer(b_in_f32); rt.destroy_buffer(b_in_a8);
    rt.destroy_buffer(b_pval); rt.destroy_buffer(b_pid); rt.destroy_buffer(b_dummy_logits);
    rt.free_cmd_buffer(cmd);
    rt.destroy_pipeline(p_quant); rt.destroy_pipeline(p_q68); rt.destroy_pipeline(p_raw);
    return 0;
}

}  // namespace

int main(int argc, char **argv) {
    std::setvbuf(stdout, nullptr, _IONBF, 0);
    std::setvbuf(stderr, nullptr, _IONBF, 0);
    std::string stage = "caps";
    std::string model_path;
    std::string layers_arg = "0,12,23";
    std::string rows_arg = "1,2,4,8";
    std::string head_arg = "both";
    std::string out_dir;
    int repeats = 15;
    int threads = 4;
    bool pin = true;
    bool allow_sw = false;

    for (int i = 1; i < argc; ++i) {
        std::string a = argv[i];
        auto next = [&]() -> std::string {
            if (i + 1 >= argc) { std::cerr << "Missing value for " << a << "\n"; std::exit(2); }
            return argv[++i];
        };
        if (a == "--stage") stage = next();
        else if (a == "--model") model_path = next();
        else if (a == "--layers") layers_arg = next();
        else if (a == "--rows") rows_arg = next();
        else if (a == "--head") head_arg = next();
        else if (a == "--repeats") repeats = std::atoi(next().c_str());
        else if (a == "--threads") threads = std::atoi(next().c_str());
        else if (a == "--pin") pin = true;
        else if (a == "--no-pin") pin = false;
        else if (a == "--out") out_dir = next();
        else if (a == "--allow-software") allow_sw = true;
        else if (a == "-h" || a == "--help") {
            std::cout << "Usage: lfm3_vk_probe --stage <caps|check|ffn|head> [--model PATH] "
                         "[--layers 0,12,23|all] [--rows 1,2,4,8] [--head q6_8|raw|both] "
                         "[--repeats N] [--threads 4] [--pin|--no-pin] [--out DIR]\n";
            return 0;
        }
    }

    Runtime rt;
    rt.init(allow_sw);

    CsvLogger csv;
    if (!out_dir.empty()) {
        mkdir_p(out_dir);
        csv.open(out_dir + "/ops.csv", true);
    }

    if (stage == "caps") {
        return run_stage_caps(rt, out_dir, threads, pin, csv);
    }

    if (model_path.empty()) {
        std::cerr << "ERROR: --model PATH is required for --stage " << stage << "\n";
        return 2;
    }

    ModelView mv;
    mv.open(model_path);
    auto layers = parse_int_list(layers_arg, int(mv.meta().block_count));
    auto rows = parse_int_list(rows_arg);

    if (stage == "check") {
        return run_stage_check(rt, mv, layers, rows, out_dir, threads, pin, csv);
    }
    if (stage == "ffn") {
        return run_stage_ffn(rt, mv, layers, rows, repeats, out_dir, threads, pin, csv);
    }
    if (stage == "head") {
        return run_stage_head(rt, mv, head_arg, rows, repeats, out_dir, threads, pin, csv);
    }

    std::cerr << "Unknown stage: " << stage << "\n";
    return 2;
}
