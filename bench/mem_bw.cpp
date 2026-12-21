// Sequential memory read bandwidth benchmark for 1..4 threads.
// Allocates 256 MiB total, pre-touches all pages, partitions into non-overlapping
// thread-local regions, scans repeatedly with NEON loads, verifies checksum.
// Usage: mem_bw [total_mib=256] [passes=7]
#include <arm_neon.h>
#include <algorithm>
#include <chrono>
#include <cstdint>
#include <cstdlib>
#include <cstring>
#include <iomanip>
#include <iostream>
#include <thread>
#include <vector>

using Clock = std::chrono::steady_clock;

static uint64_t scan_region(const uint8_t *base, size_t nbytes) {
    uint64x2_t a0 = vdupq_n_u64(0);
    uint64x2_t a1 = vdupq_n_u64(0);
    uint64x2_t a2 = vdupq_n_u64(0);
    uint64x2_t a3 = vdupq_n_u64(0);
    const uint64_t *p = reinterpret_cast<const uint64_t *>(base);
    size_t n = nbytes / 64;
    for (size_t i = 0; i < n; ++i) {
        a0 = veorq_u64(a0, vld1q_u64(p + 0));
        a1 = veorq_u64(a1, vld1q_u64(p + 2));
        a2 = veorq_u64(a2, vld1q_u64(p + 4));
        a3 = veorq_u64(a3, vld1q_u64(p + 6));
        p += 8;
    }
    uint64x2_t x = veorq_u64(veorq_u64(a0, a1), veorq_u64(a2, a3));
    return vgetq_lane_u64(x, 0) ^ vgetq_lane_u64(x, 1);
}

int main(int argc, char **argv) {
    size_t total_mib = argc > 1 ? std::stoull(argv[1]) : 256;
    int passes = argc > 2 ? std::stoi(argv[2]) : 7;
    size_t total_bytes = total_mib * 1024ULL * 1024ULL;
    // Ensure divisible by 4 * 4096
    total_bytes = (total_bytes / 16384ULL) * 16384ULL;

    void *raw = nullptr;
    if (posix_memalign(&raw, 4096, total_bytes) != 0 || !raw) {
        std::cerr << "allocation failed\n";
        return 1;
    }
    uint8_t *buf = static_cast<uint8_t *>(raw);
    // Pre-touch all pages with deterministic non-zero pattern
    uint64_t *u64 = reinterpret_cast<uint64_t *>(buf);
    size_t n64 = total_bytes / 8;
    uint64_t expected_xor = 0;
    for (size_t i = 0; i < n64; ++i) {
        uint64_t v = (i * 0x9E3779B97F4A7C15ULL) ^ 0xA5A5A5A55A5A5A5AULL;
        u64[i] = v;
        expected_xor ^= v;
    }

    std::cout << "threads,total_mib,median_ms,min_ms,max_ms,median_gb_s,peak_gb_s,checksum_ok\n";
    for (int t = 1; t <= 4; ++t) {
        std::vector<double> ms_list;
        bool ok = true;
        // 1 warmup pass + `passes` measured passes
        for (int p = -1; p < passes; ++p) {
            std::vector<uint64_t> partials(t, 0);
            std::vector<std::thread> workers;
            workers.reserve(t);
            size_t chunk = (total_bytes / t) & ~size_t(63);
            auto t0 = Clock::now();
            for (int tid = 0; tid < t; ++tid) {
                size_t off = tid * chunk;
                size_t len = (tid == t - 1) ? (total_bytes - off) : chunk;
                workers.emplace_back([&, tid, off, len] {
                    partials[tid] = scan_region(buf + off, len);
                });
            }
            for (auto &w : workers) w.join();
            double elapsed_ms = std::chrono::duration<double, std::milli>(Clock::now() - t0).count();
            uint64_t got = 0;
            for (uint64_t v : partials) got ^= v;
            if (got != expected_xor) ok = false;
            if (p >= 0) ms_list.push_back(elapsed_ms);
        }
        std::sort(ms_list.begin(), ms_list.end());
        double med = 0.5 * (ms_list[passes / 2] + ms_list[(passes - 1) / 2]);
        double min_ms = ms_list.front();
        double max_ms = ms_list.back();
        // GB/s in decimal (1e9 bytes/s) to match PLAN.md's 1.407 GB/token budget
        double med_gbs = (double(total_bytes) / 1e6) / med;
        double peak_gbs = (double(total_bytes) / 1e6) / min_ms;
        std::cout << t << ',' << total_mib << ','
                  << std::fixed << std::setprecision(3) << med << ','
                  << min_ms << ',' << max_ms << ','
                  << med_gbs << ',' << peak_gbs << ','
                  << (ok ? "1" : "0") << '\n' << std::flush;
    }

    free(raw);
    return 0;
}
