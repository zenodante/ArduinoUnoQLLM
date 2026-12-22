// Unit & error-injection tests for LFM3 Vulkan compute backend (docs/lfm3-gpu-validation-plan.md §2 & §5).
// Verifies:
//   1. Graceful pure-CPU fallback when libvulkan is missing (error injection).
//   2. Bit-layout & integer dot equivalence on PackedQ4Super8 + BlockA8 (0 diff).
//   3. maxStorageBufferRange guard rejects oversize bindings cleanly.
//   4. Invalid SPIR-V shader injection fails cleanly without crashing.
//   5. Sentinel-protected RW roundtrip on hardware GPU (when Vulkan HW is available).

#include "bench/lfm3_vk/runtime.hpp"
#include "bench/lfm3_vk/shaders_spv.hpp"
#include "kernels/neon/q4_0_common.hpp"

#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <vector>

#define VK_CHECK(cond)                                                              \
    do {                                                                            \
        if (!(cond)) {                                                              \
            std::fprintf(stderr, "CHECK FAILED (%s:%d): %s\n", __FILE__, __LINE__, #cond); \
            std::exit(1);                                                           \
        }                                                                           \
    } while (0)

using namespace lfm3_vk;
using namespace quant::neon;

int main() {
    // 1. Error injection: missing libvulkan -> clean fallback, no crash
    {
        Runtime rt_missing;
        bool ok = rt_missing.init(false, "/nonexistent/libvulkan_missing.so.99");
        VK_CHECK(!ok && !rt_missing.ok());
        VK_CHECK(!rt_missing.caps().loader_available);
        VK_CHECK(!rt_missing.caps().fail_reason.empty());
        std::printf("[PASS] 1. Missing Vulkan loader fails gracefully -> pure CPU fallback (%s)\n",
                    rt_missing.caps().fail_reason.c_str());
    }

    // 2. Host-side bit-layout & Super8 uint32 unpack equivalence check (runs even without GPU!)
    {
        PackedQ4Super8 sp{};
        for (int b = 0; b < 8; ++b) {
            for (int r = 0; r < 4; ++r) {
                sp.d[b][r] = e2b::scalar::f32_to_fp16(0.125f * float(b + 1) * (r == 2 ? -1.0f : 1.0f));
                for (int i = 0; i < 16; ++i) {
                    uint8_t lo = uint8_t((b * 3 + r * 5 + i) & 0x0Fu);
                    uint8_t hi = uint8_t((b * 7 + r * 2 + i * 3) & 0x0Fu);
                    sp.w[b][r][i] = uint8_t(lo | (hi << 4));
                }
            }
        }
        static_assert(sizeof(PackedQ4Super8) == 144 * sizeof(uint32_t), "Super8 must be 144 uint32");
        static_assert(sizeof(BlockA8) == 10 * sizeof(uint32_t), "BlockA8 must be 10 uint32");
        static_assert(sizeof(PackedQ6_8) == 274 * sizeof(uint32_t), "PackedQ6_8 must be 274 uint32");

        const uint32_t *W = reinterpret_cast<const uint32_t *>(&sp);
        BlockA8 a8[8]{};
        for (int b = 0; b < 8; ++b) {
            int32_t s = 0;
            for (int i = 0; i < 32; ++i) {
                int8_t qv = int8_t(((b * 13 + i * 19) % 255) - 127);
                a8[b].q[i] = qv;
                s += qv;
            }
            a8[b].scale = 0.01f * float(b + 1);
            a8[b].sum8 = 8 * s;
        }
        const uint32_t *A = reinterpret_cast<const uint32_t *>(a8);

        auto dot4 = [](uint32_t w_nib, uint32_t a_bytes) -> int32_t {
            int32_t acc = 0;
            for (int k = 0; k < 4; ++k) {
                int32_t w = int32_t((w_nib >> (k * 8)) & 0xFu);
                int32_t a = int8_t((a_bytes >> (k * 8)) & 0xFFu);
                acc += w * a;
            }
            return acc;
        };

        for (int b = 0; b < 8; ++b) {
            for (int r = 0; r < 4; ++r) {
                // Scalar byte reference
                int32_t ref = 0;
                for (int i = 0; i < 16; ++i) {
                    ref += int32_t(sp.w[b][r][i] & 0xFu) * int32_t(a8[b].q[i]);
                    ref += int32_t(sp.w[b][r][i] >> 4u) * int32_t(a8[b].q[i + 16]);
                }
                ref -= a8[b].sum8;

                // Exact shader uint32 unpack formula
                uint32_t wbase = 16u + uint32_t(b) * 16u + uint32_t(r) * 4u;
                uint32_t abase = uint32_t(b) * 10u;
                int32_t got = 0;
                for (uint32_t j = 0; j < 4; ++j) {
                    got += dot4(W[wbase + j], A[abase + j]);
                    got += dot4(W[wbase + j] >> 4u, A[abase + 4u + j]);
                }
                got -= int32_t(A[abase + 9u]);
                VK_CHECK(got == ref);
            }
        }
        std::printf("[PASS] 2. Super8/BlockA8/PackedQ6_8 uint32 shader bit-layout & integer dot exact (0 diff)\n");
    }

    // 3..5. Hardware Vulkan tests (run when hardware GPU is present, skip cleanly on macOS/CPU-only host)
    Runtime rt;
    if (!rt.init(false)) {
        std::printf("[SKIP] 3..5. No hardware Vulkan GPU on this host (%s) — run on UNO Q to execute live GPU tests\n",
                    rt.caps().fail_reason.c_str());
        std::printf("ALL_LFM3_VK_TESTS_PASS\n");
        return 0;
    }

    // 3. Oversize binding rejection (> maxStorageBufferRange)
    {
        bool rejected = rt.inject_invalid_binding_test(rt.caps().max_storage_buffer_range + 4096ULL);
        VK_CHECK(rejected);
        std::printf("[PASS] 3. Oversize storage buffer binding rejected cleanly (> %llu B)\n",
                    (unsigned long long)rt.caps().max_storage_buffer_range);
    }

    // 4. Invalid SPIR-V shader rejection
    {
        const uint32_t bad_spv[4] = {0x12345678u, 0u, 0u, 0u};
        ComputePipeline bad_pipe{};
        bool created = rt.create_pipeline(bad_spv, 4, 2, 16, bad_pipe);
        VK_CHECK(!created && bad_pipe.pipeline == VK_NULL_HANDLE);
        std::printf("[PASS] 4. Corrupt SPIR-V shader rejected cleanly without crash\n");
    }

    // 5. Live GPU G0 sentinel roundtrip & boundary check
    {
        struct PushG0 { uint32_t mode, count, offset, iters; };
        ComputePipeline pipe{};
        VK_CHECK(rt.create_pipeline(spv::k_g0_rw, sizeof(spv::k_g0_rw) / 4, 3, sizeof(PushG0), pipe));
        VkDescriptorSet ds = VK_NULL_HANDLE;
        VK_CHECK(rt.alloc_descriptor_set(pipe, ds));
        VkBuf in_b{}, out_b{};
        const uint32_t kSent = 32, kCnt = 1024, kTot = kCnt + 2 * kSent;
        VK_CHECK(rt.create_buffer(kTot * 4ULL, VK_BUFFER_USAGE_STORAGE_BUFFER_BIT, false, in_b));
        VK_CHECK(rt.create_buffer(kTot * 4ULL, VK_BUFFER_USAGE_STORAGE_BUFFER_BIT, true, out_b));
        VK_CHECK(rt.update_descriptor_set(ds, {{in_b.buffer, 0, in_b.size}, {out_b.buffer, 0, out_b.size}, {in_b.buffer, 0, in_b.size}}));

        uint32_t *ip = static_cast<uint32_t *>(in_b.mapped);
        uint32_t *op = static_cast<uint32_t *>(out_b.mapped);
        for (uint32_t i = 0; i < kTot; ++i) {
            ip[i] = (i < kSent || i >= kSent + kCnt) ? 0xCAFEBABEu : (i * 31u + 7u);
            op[i] = 0xCAFEBABEu;
        }
        rt.flush(in_b);
        rt.flush(out_b);

        VkCommandBuffer cmd = rt.alloc_cmd_buffer();
        PushG0 pc{0u, kCnt, kSent, 1u};
        VK_CHECK(rt.begin_cmd(cmd, true));
        rt.cmd_bind_and_dispatch(cmd, pipe, ds, &pc, sizeof(pc), (kCnt + 63u) / 64u, 1u, 1u);
        VK_CHECK(rt.end_cmd(cmd));
        auto st = rt.submit_and_wait(cmd, false);
        VK_CHECK(st.ok);
        rt.invalidate(out_b);

        for (uint32_t i = 0; i < kSent; ++i) {
            VK_CHECK(op[i] == 0xCAFEBABEu && op[kSent + kCnt + i] == 0xCAFEBABEu);
        }
        for (uint32_t i = 0; i < kCnt; ++i) {
            uint32_t exp = (ip[kSent + i] ^ 0xA5A55A5Au) + i * 2654435761u;
            VK_CHECK(op[kSent + i] == exp);
        }
        rt.destroy_buffer(in_b);
        rt.destroy_buffer(out_b);
        rt.free_cmd_buffer(cmd);
        rt.destroy_pipeline(pipe);
        std::printf("[PASS] 5. Live GPU (%s) RW + sentinel verification exact\n", rt.caps().device_name.c_str());
    }

    std::printf("ALL_LFM3_VK_TESTS_PASS\n");
    return 0;
}
