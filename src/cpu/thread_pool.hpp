#pragma once

#include <atomic>
#include <condition_variable>
#include <cstdint>
#include <mutex>
#include <thread>
#include <vector>

#if defined(__linux__)
#include <sched.h>
#endif

namespace e2b {

// Persistent worker pool where the calling (main) thread executes worker id 0
// and background threads execute ids 1..(n-1).
// Uses brief spin-wait before blocking on condvar with seq_cst Dekker ordering
// to guarantee zero lost wakeups.
class ThreadPool {
public:
    explicit ThreadPool(int n_threads = 4, bool pin = false)
        : n_threads_(n_threads < 1 ? 1 : n_threads), pin_(pin) {
        if (pin_) pin_current_thread(0);
        if (n_threads_ > 1) {
            workers_.reserve(size_t(n_threads_ - 1));
            for (int id = 1; id < n_threads_; ++id) {
                workers_.emplace_back([this, id] {
                    if (pin_) pin_current_thread(id);
                    worker_loop(id);
                });
            }
        }
    }

    static void pin_current_thread(int cpu_id) {
#if defined(__linux__)
        cpu_set_t cpuset;
        CPU_ZERO(&cpuset);
        CPU_SET(cpu_id, &cpuset);
        sched_setaffinity(0, sizeof(cpuset), &cpuset);
#else
        (void)cpu_id;
#endif
    }

    ~ThreadPool() {
        {
            std::lock_guard<std::mutex> lk(mu_);
            stop_.store(true, std::memory_order_seq_cst);
            epoch_.fetch_add(1, std::memory_order_seq_cst);
        }
        cv_.notify_all();
        for (auto &t : workers_) {
            if (t.joinable()) t.join();
        }
    }

    ThreadPool(const ThreadPool &) = delete;
    ThreadPool &operator=(const ThreadPool &) = delete;

    int num_threads() const { return n_threads_; }

    // Dispatch fn(tid, n_threads) across all active threads synchronously.
    template <typename Fn>
    void parallel_for(Fn &&fn) {
        if (n_threads_ == 1) {
            fn(0, 1);
            return;
        }
        struct Trampoline {
            const Fn *f;
            static void invoke(void *ctx, int tid, int nt) {
                (*static_cast<const Trampoline *>(ctx)->f)(tid, nt);
            }
        } tramp{&fn};

        fn_ctx_ = &tramp;
        fn_ptr_ = &Trampoline::invoke;
        remaining_.store(n_threads_ - 1, std::memory_order_release);

        // Publish epoch with seq_cst BEFORE reading sleeping_ with seq_cst
        epoch_.fetch_add(1, std::memory_order_seq_cst);
        if (sleeping_.load(std::memory_order_seq_cst) > 0) {
            std::lock_guard<std::mutex> lk(mu_);
            cv_.notify_all();
        }

        // Main thread runs worker 0
        fn(0, n_threads_);

        // Wait for workers 1..(n-1)
        while (remaining_.load(std::memory_order_acquire) != 0) {
#if defined(__aarch64__)
            asm volatile("yield" ::: "memory");
#endif
        }
    }

private:
    void worker_loop(int id) {
        uint64_t seen = 0;
        for (;;) {
            bool woke = false;
            for (int spin = 0; spin < 4000; ++spin) {
                if (epoch_.load(std::memory_order_acquire) != seen) {
                    woke = true;
                    break;
                }
#if defined(__aarch64__)
                asm volatile("yield" ::: "memory");
#endif
            }
            if (!woke) {
                std::unique_lock<std::mutex> lk(mu_);
                // Publish sleeping_ with seq_cst BEFORE checking epoch_ with seq_cst
                sleeping_.fetch_add(1, std::memory_order_seq_cst);
                cv_.wait(lk, [&] {
                    return stop_.load(std::memory_order_seq_cst) ||
                           epoch_.load(std::memory_order_seq_cst) != seen;
                });
                sleeping_.fetch_sub(1, std::memory_order_seq_cst);
            }
            if (stop_.load(std::memory_order_acquire)) return;
            seen = epoch_.load(std::memory_order_acquire);
            fn_ptr_(fn_ctx_, id, n_threads_);
            remaining_.fetch_sub(1, std::memory_order_release);
        }
    }

    int n_threads_;
    bool pin_ = false;
    std::vector<std::thread> workers_;
    std::mutex mu_;
    std::condition_variable cv_;
    alignas(64) std::atomic<uint64_t> epoch_{0};
    alignas(64) std::atomic<int> remaining_{0};
    alignas(64) std::atomic<int> sleeping_{0};
    std::atomic<bool> stop_{false};
    void *fn_ctx_ = nullptr;
    void (*fn_ptr_)(void *, int, int) = nullptr;
};

}  // namespace e2b
