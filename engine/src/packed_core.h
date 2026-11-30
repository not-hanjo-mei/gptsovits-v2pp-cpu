// Packed-resident decoder weights + fused dequant GEMV/GEMM (Stage 3).
//
// The two GPT decoder graphs (first stage + stage) load their packed W4/W8
// weight buffers through a WeightPool; the native engine's PackedMatMul
// computes X @ dequant(W) reading the packed bytes
// directly, so decoder weights are never baked to fp32 at load. Each graph
// gets its own pool of NAME -> tensor descriptors (the same name may map
// to different bytes in another graph's pack: the GPTQ W4-plus packs are
// calibrated per graph and differ), while the payload bytes themselves
// live in a shared content-addressed BlobStore (see below): sharing is by
// memcmp-verified content, never by name, so it cannot serve one graph's
// tensors to the other.
//
// Pack layouts (see wo-packs/dequant_wo.py; tensor viewed as (rows, cols)):
//   w4 group-64 asymmetric: pk uint8 (rows, cols/2), nibble high-first;
//     scale fp32 (rows, cols/64), zero uint8 (rows, cols/64);
//     w = (nib - zero) * scale, groups run along cols.
//   w8 per-row symmetric:   pk int8 bytes (rows, cols), scale fp32 (rows,);
//     w = q * scale[row].
// Op modes (graph attribute `mode`):
//   0: MatMul layout W4: W stored (d_in, d_out), groups along d_out.
//   1: Gemm transB=1 W4: W stored (d_out, d_in), groups along d_in.
//   2: MatMul layout W8.  3: Gemm transB=1 W8.
#pragma once

#include <atomic>
#include <chrono>
#include <cmath>
#include <condition_variable>
#include <cstdlib>
#include <cstring>
#include <functional>
#include <map>
#include <memory>
#include <mutex>
#include <thread>
#include <unordered_map>
#include <vector>

#include "avx2_kernels.h"  // M2: AVX2 tier kernels (own TU, -mavx2)
#include "cpu.h"
#include "json_min.h"
#include "npz.h"

namespace packed {

// ---------------- tiny thread pool for the kernels ----------------
// Spin-then-block barrier, modelled on what ORT's thread pool does:
// workers spin on the generation counter before parking on the
// condvar, and the caller spins on the completion counter before
// waiting. Dependent kernels in a decode step arrive microseconds
// apart, so a worker that is still spinning picks the next job up
// with no futex round-trip; on a contended box that round-trip was
// measured at 10-50 us against ~3-5 us of math for a small GEMV.
// Scheduling only: chunk partitioning is unchanged, so results are
// bit-identical for any spin budget. V2PP_POOL_SPIN, when set, fixes
// the spin iterations exactly as before (0 restores the pure condvar
// pool); when unset, the spin is adaptive (see Pool::spin_phase).
inline int pool_spin_fixed() {
    static const int v = [] {
        const char* e = std::getenv("V2PP_POOL_SPIN");
        if (e && *e) {
            long x = std::atol(e);
            if (x >= 0) return (int)x;
        }
        return -1;
    }();
    return v;
}
inline int64_t pool_now_ns() {
    return std::chrono::duration_cast<std::chrono::nanoseconds>(
               std::chrono::steady_clock::now().time_since_epoch())
        .count();
}
inline void pool_spin_pause() {
#if defined(__x86_64__) || defined(__i386__)
    __asm__ volatile("pause");
#else
    std::atomic_signal_fence(std::memory_order_seq_cst);
#endif
}

struct Pool {
    int n = 1;
    std::vector<std::thread> ts;
    std::mutex m;
    std::condition_variable cv, done_cv;
    std::function<void(int, int)> job;
    std::atomic<int> njobs{0}, finished{0};
    std::atomic<bool> stop{false};
    // Wall time (steady-clock ns) of the most recent dispatch, for
    // the adaptive spin: while dispatches arrive at burst cadence
    // the pool is "hot" and the next job is imminent.
    std::atomic<int64_t> last_dispatch_ns{0};
    bool hot() const {
        int64_t last = last_dispatch_ns.load(std::memory_order_relaxed);
        return last != 0 && pool_now_ns() - last < 5000000;  // 5 ms
    }
    // One spin phase: tick() runs after every pause and returns
    // false to stop early (job arrived / stop requested / all done).
    // Budget: the fixed V2PP_POOL_SPIN value when set; otherwise
    // 5000 iterations when the pool is cold (the historical budget),
    // extended to a 3 ms wall budget while hot. The cold path is
    // what an idle pool (between requests, or a lone long kernel)
    // sees, so a quiet process still parks promptly; the hot path
    // covers the serial stretches inside a decode step (norms,
    // elementwise chains, host feed), during which parked workers
    // would otherwise tax every following dispatch with a futex
    // round-trip larger than the dispatched math. Measured on the
    // EPYC box at decode cadence: attention's parallel wall fell
    // from 830-1060 ms per request (cold spins, contended window)
    // to 170-210 ms, its busy-time floor.
    template <typename Tick>
    void spin_phase(Tick&& tick) {
        if (int fixed = pool_spin_fixed(); fixed >= 0) {
            for (int s = 0; s < fixed; s++) {
                pool_spin_pause();
                if (!tick()) return;
            }
            return;
        }
        if (!hot()) {
            for (int s = 0; s < 5000; s++) {
                pool_spin_pause();
                if (!tick()) return;
            }
            return;
        }
        const auto t0 = std::chrono::steady_clock::now();
        for (long s = 0;; s++) {
            pool_spin_pause();
            if (!tick()) return;
            if ((s & 4095) == 4095 &&
                std::chrono::steady_clock::now() - t0 >= std::chrono::milliseconds(3))
                return;
        }
    }
    // Without this the static pool's implicit destructor destroys the
    // condition_variable while workers are parked in wait() and process
    // exit hangs forever (found via kbench: main sat in pthread_cond_destroy).
    ~Pool() {
        {
            std::lock_guard<std::mutex> lk(m);
            stop.store(true, std::memory_order_release);
        }
        cv.notify_all();
        for (auto& t : ts)
            if (t.joinable()) t.join();
    }
    void init(int n_) {
        if (n_ > 1 && ts.empty()) {
            n = n_;
            for (int i = 1; i < n; i++) ts.emplace_back([this, i] { worker(i); });
        }
    }
    void worker(int idx) {
        int seen = 0;
        while (!stop.load(std::memory_order_acquire)) {
            int cur = njobs.load(std::memory_order_acquire);
            if (cur == seen) {
                spin_phase([&] {
                    if (stop.load(std::memory_order_acquire)) return false;
                    cur = njobs.load(std::memory_order_acquire);
                    return cur == seen;
                });
                if (stop.load(std::memory_order_acquire)) return;
            }
            if (cur == seen) {
                std::unique_lock<std::mutex> lk(m);
                cv.wait(lk, [&] {
                    return stop.load(std::memory_order_acquire) ||
                           njobs.load(std::memory_order_acquire) > seen;
                });
                if (stop.load(std::memory_order_acquire)) return;
                cur = njobs.load(std::memory_order_acquire);
            }
            seen = cur;
            std::function<void(int, int)> j;
            {
                std::lock_guard<std::mutex> lk(m);
                j = job;
            }
            j(idx, n);
            if (finished.fetch_add(1, std::memory_order_acq_rel) == n - 2) {
                std::lock_guard<std::mutex> lk(m);
                done_cv.notify_one();
            }
        }
    }
    // Run fn(idx, nthreads) on the pool plus the calling thread (idx 0).
    void run(const std::function<void(int, int)>& fn) {
        if (n <= 1) { fn(0, 1); return; }
        {
            std::lock_guard<std::mutex> lk(m);
            job = fn;
            finished.store(0, std::memory_order_relaxed);
            // The generation increment must stay inside the mutex:
            // the workers' wait predicate reads njobs under the same
            // lock, and incrementing after the unlock reopens the
            // classic lost-wakeup window (predicate checked, waiter
            // not yet parked, notify fires into the gap). That race
            // wedged a worker at generation ~17k of the fp32 TF gate;
            // the spin path only masked it by usually catching the
            // new generation before parking.
            njobs.fetch_add(1, std::memory_order_release);
            last_dispatch_ns.store(pool_now_ns(), std::memory_order_relaxed);
        }
        cv.notify_all();
        fn(0, n);
        spin_phase([&] { return finished.load(std::memory_order_acquire) != n - 1; });
        if (finished.load(std::memory_order_acquire) == n - 1) return;
        std::unique_lock<std::mutex> lk(m);
        done_cv.wait(lk, [&] {
            return finished.load(std::memory_order_acquire) == n - 1;
        });
    }
};

inline Pool& kernel_pool() { static Pool p; return p; }
inline void set_kernel_threads(int n) { kernel_pool().init(n); }

// Work-size gate for pool dispatch. A pool run is a condvar barrier:
// on a contended box its round-trip costs more wall time than the
// math of a small kernel (a 512x512 decode GEMV is ~3-5 us of math
// per thread). Below the threshold the body runs serially on the
// calling thread; chunk partitioning assigns each output element to
// exactly one chunk with the same inner order, so results are
// bit-identical either way. Threshold in MACs, tunable via
// V2PP_POOL_MIN_MAC. Default 2^19 from an interleaved A/B on the
// EPYC box (2026-11-26): decode medians 1,400 ms at 2^19 vs
// 1,530 at 2^18 and 1,841 at 2^20 (k_matmul's older gate) — the
// smallest GEMVs stop paying the barrier, mid-size ones keep the
// threads.
inline int64_t pool_min_mac() {
    static const int64_t v = [] {
        const char* e = std::getenv("V2PP_POOL_MIN_MAC");
        if (e && *e) {
            long long x = std::atoll(e);
            if (x > 0) return (int64_t)x;
        }
        return (int64_t)1 << 19;
    }();
    return v;
}
template <typename F>
inline void pool_run(int64_t work_mac, F&& fn) {
    if (work_mac < pool_min_mac()) { fn(0, 1); return; }
    kernel_pool().run(std::forward<F>(fn));
}

// Partition [0, total) into n contiguous chunks; call f(begin, end) for ours.
template <typename F>
inline void chunk(int idx, int n, int64_t total, F&& f) {
    int64_t b = total * idx / n, e = total * (idx + 1) / n;
    if (e > b) f(b, e);
}

// ---------------- kernels ----------------
// X: (M, K) row-major fp32. Y: (M, D) row-major fp32, accumulators start at
// bias (or 0). pk/sc/ze describe W in its stored (rows, cols) view.

// mode 0, M == 1: fully fused GEMV. Reads the packed bytes exactly once,
// never materializes fp32 weights. Per (row i, group g) the factor f = x_i *
// s[i,g] is constant over the group's 64 outputs, and the zero-point term
// collapses into a per-group scalar correction:
//   y[j] = sum_i f(i, g(j)) * nib(i, j) - sum_i f(i, g(j)) * z[i, g(j)].
inline void gemv_a_w4_scalar(const float* X, int64_t K, int64_t D,
                             const uint8_t* pk, const float* sc, const uint8_t* ze,
                             const float* bias, float* Y) {
    const int64_t ng = D / 64;
    pool_run(K * D, [&](int idx, int nt) {
        chunk(idx, nt, ng, [&](int64_t g0, int64_t g1) {
            for (int64_t g = g0; g < g1; g++) {
                float corr = 0.0f;
                float* __restrict__ acc = Y + g * 64;
                for (int64_t jb = 0; jb < 64; jb++) acc[jb] = bias ? bias[g * 64 + jb] : 0.0f;
                for (int64_t i = 0; i < K; i++) {
                    float f = X[i] * sc[(size_t)i * ng + g];
                    corr += f * (float)ze[(size_t)i * ng + g];
                    const uint8_t* prow = pk + (size_t)i * (D / 2) + g * 32;
                    for (int64_t b = 0; b < 32; b++) {
                        uint8_t byte = prow[b];
                        acc[2 * b] += f * (float)(byte >> 4);
                        acc[2 * b + 1] += f * (float)(byte & 0xF);
                    }
                }
                for (int64_t jb = 0; jb < 64; jb++) acc[jb] -= corr;
            }
        });
    });
}

// AVX-512 availability for the GEMV inner kernels (same kill
// switch as the conv tile tier).
inline bool gemv_avx512_ok() {
    static const bool on = [] {
        if (std::getenv("V2PP_NO_AVX512")) return false;
        return cpu::features().avx512;
    }();
    return on;
}

// AVX2 tier (x86-64): same group structure as gemv_a_w4_scalar, with
// the 32-byte inner SAXPY replaced by avx2k::w4a_saxpy64. The factor
// and the zero-point correction keep the scalar form, so the only
// numeric difference from the scalar floor is FMA contraction inside
// the group. On AVX-512 machines the inner SAXPY widens to
// w4a_saxpy64_512 (elementwise, bit-identical).
inline void gemv_a_w4_avx2(const float* X, int64_t K, int64_t D,
                           const uint8_t* pk, const float* sc, const uint8_t* ze,
                           const float* bias, float* Y) {
    const int64_t ng = D / 64;
    const bool s512 = gemv_avx512_ok();
    pool_run(K * D, [&](int idx, int nt) {
        chunk(idx, nt, ng, [&](int64_t g0, int64_t g1) {
            for (int64_t g = g0; g < g1; g++) {
                float corr = 0.0f;
                float* __restrict__ acc = Y + g * 64;
                for (int64_t jb = 0; jb < 64; jb++) acc[jb] = bias ? bias[g * 64 + jb] : 0.0f;
                int64_t i = 0;
                if (!s512) {
                    for (; i + 1 < K; i += 2) {
                        float f0 = X[i] * sc[(size_t)i * ng + g];
                        corr += f0 * (float)ze[(size_t)i * ng + g];
                        float f1 = X[i + 1] * sc[(size_t)(i + 1) * ng + g];
                        corr += f1 * (float)ze[(size_t)(i + 1) * ng + g];
                        avx2k::w4a_saxpy64_x2(f0, pk + (size_t)i * (D / 2) + g * 32,
                                              f1, pk + (size_t)(i + 1) * (D / 2) + g * 32, acc);
                    }
                }
                for (; i < K; i++) {
                    float f = X[i] * sc[(size_t)i * ng + g];
                    corr += f * (float)ze[(size_t)i * ng + g];
                    if (s512)
                        avx2k::w4a_saxpy64_512(f, pk + (size_t)i * (D / 2) + g * 32, acc);
                    else
                        avx2k::w4a_saxpy64(f, pk + (size_t)i * (D / 2) + g * 32, acc);
                }
                for (int64_t jb = 0; jb < 64; jb++) acc[jb] -= corr;
            }
        });
    });
}

// AVX2 tier for mode B (M == 1): one output row is a chain of 64-wide
// k-group dots (avx2k::w4b_dot64); no dequantized row is materialized.
// Requires K to be a whole number of groups; other shapes keep the
// block path in gemm_b_w4.
inline void gemv_b_w4_avx2(const float* X, int64_t K, int64_t D,
                           const uint8_t* pk, const float* sc, const uint8_t* ze,
                           const float* bias, float* Y) {
    const int64_t ng = K / 64;
    const bool s512 = gemv_avx512_ok();
    // AVX2 path: fold scale/zero out of the inner dot (see
    // avx2k::w4b_dotraw64). sx[g] is the sum of X over group g,
    // computed once here instead of once per row.
    float sx_stack[64];
    std::vector<float> sx_heap;
    const float* sx = nullptr;
    if (!s512) {
        float* buf = sx_stack;
        if (ng > 64) {
            sx_heap.resize(ng);
            buf = sx_heap.data();
        }
        for (int64_t g = 0; g < ng; g++) {
            const float* xg = X + g * 64;
            float s = 0.0f;
            for (int i = 0; i < 64; i++) s += xg[i];
            buf[g] = s;
        }
        sx = buf;
    }
    pool_run(K * D, [&](int idx, int nt) {
        chunk(idx, nt, D, [&](int64_t j0, int64_t j1) {
            for (int64_t j = j0; j < j1; j++) {
                const uint8_t* prow = pk + (size_t)j * (K / 2);
                const float* srow = sc + (size_t)j * ng;
                const uint8_t* zrow = ze + (size_t)j * ng;
                float a = bias ? bias[j] : 0.0f;
                if (s512) {
                    for (int64_t g = 0; g < ng; g++)
                        a += avx2k::w4b_dot64_512(prow + g * 32, srow[g], (float)zrow[g],
                                                  X + g * 64);
                } else {
                    for (int64_t g = 0; g < ng; g++) {
                        float raw = avx2k::w4b_dotraw64(prow + g * 32, X + g * 64);
                        a += srow[g] * raw - srow[g] * (float)zrow[g] * sx[g];
                    }
                }
                Y[j] = a;
            }
        });
    });
}

// Dispatch: the AVX2 tier where the CPU reports it (and the shape
// is a whole number of 64-wide groups); the scalar floor otherwise.
inline void gemv_a_w4(const float* X, int64_t K, int64_t D,
                      const uint8_t* pk, const float* sc, const uint8_t* ze,
                      const float* bias, float* Y) {
    if (cpu::features().avx2 && cpu::features().fma && D >= 64 && D % 64 == 0) {
        gemv_a_w4_avx2(X, K, D, pk, sc, ze, bias, Y);
        return;
    }
    gemv_a_w4_scalar(X, K, D, pk, sc, ze, bias, Y);
}

// Row-tile apply for the block-dequantized GEMM: acc[m][jb] += X[m][i] *
// Wd[i][jb] over all i. Kept as a small standalone function so the compiler
// vectorizes the innermost loop (it does not inside the nested lambdas).
__attribute__((noinline)) inline void apply_tile(
    const float* __restrict__ X, int64_t K, int64_t m0, int64_t mw,
    const float* __restrict__ Wd, int64_t BD, int64_t bw,
    float* __restrict__ acc) {
    const bool use_avx2 = cpu::features().avx2 && cpu::features().fma;
    for (int64_t i = 0; i < K; i++) {
        const float* __restrict__ wd = Wd + (size_t)i * BD;
        for (int64_t m = 0; m < mw; m++) {
            float xv = X[(size_t)(m0 + m) * K + i];
            float* __restrict__ a = acc + (size_t)m * BD;
            if (use_avx2) avx2k::saxpy(xv, wd, a, bw);
            else for (int64_t jb = 0; jb < bw; jb++) a[jb] += xv * wd[jb];
        }
    }
}

// mode 0: W stored (K, D); groups along D.
inline void gemm_a_w4(const float* X, int64_t M, int64_t K, int64_t D,
                      const uint8_t* pk, const float* sc, const uint8_t* ze,
                      const float* bias, float* Y) {
    if (M == 1) { gemv_a_w4(X, K, D, pk, sc, ze, bias, Y); return; }
    const int64_t ng = D / 64;
    const int64_t BD = 128;  // output block
    const int64_t MT = 32;   // row tile: keeps the dequantized block hot in L2
    int64_t nblocks = (D + BD - 1) / BD;
    pool_run(M * K * D, [&](int idx, int nt) {
        thread_local std::vector<float> Wd, acc;
        if (Wd.size() < (size_t)K * BD) Wd.resize((size_t)K * BD);
        if (acc.size() < (size_t)MT * BD) acc.resize((size_t)MT * BD);
        chunk(idx, nt, nblocks, [&](int64_t b0, int64_t b1) {
            for (int64_t blk = b0; blk < b1; blk++) {
                int64_t j0 = blk * BD;
                int64_t bw = std::min(BD, D - j0);
                for (int64_t i = 0; i < K; i++) {
                    const uint8_t* prow = pk + (size_t)i * (D / 2);
                    const float* srow = sc + (size_t)i * ng;
                    const uint8_t* zrow = ze + (size_t)i * ng;
                    float* wd = &Wd[(size_t)i * BD];
                    for (int64_t jb = 0; jb < bw; jb++) {
                        int64_t j = j0 + jb;
                        uint8_t byte = prow[j / 2];
                        int nib = (j % 2 == 0) ? (byte >> 4) : (byte & 0xF);
                        wd[jb] = ((float)nib - (float)zrow[j / 64]) * srow[j / 64];
                    }
                }
                for (int64_t m0 = 0; m0 < M; m0 += MT) {
                    int64_t mw = std::min(MT, M - m0);
                    for (int64_t m = 0; m < mw; m++)
                        for (int64_t jb = 0; jb < bw; jb++) acc[(size_t)m * BD + jb] = bias ? bias[j0 + jb] : 0.0f;
                    apply_tile(X, K, m0, mw, Wd.data(), BD, bw, acc.data());
                    for (int64_t m = 0; m < mw; m++) {
                        float* y = Y + (size_t)(m0 + m) * D + j0;
                        const float* a = &acc[(size_t)m * BD];
                        for (int64_t jb = 0; jb < bw; jb++) y[jb] = a[jb];
                    }
                }
            }
        });
    });
}

// mode 1: W stored (D, K); groups along K (the contraction dim).
inline void gemm_b_w4(const float* X, int64_t M, int64_t K, int64_t D,
                      const uint8_t* pk, const float* sc, const uint8_t* ze,
                      const float* bias, float* Y) {
    // Decode steps are M == 1: take the fused AVX2 GEMV where the
    // CPU reports it. Prefill (M > 1) keeps the block path below.
    if (M == 1 && K >= 64 && K % 64 == 0 && cpu::features().avx2 && cpu::features().fma) {
        gemv_b_w4_avx2(X, K, D, pk, sc, ze, bias, Y);
        return;
    }
    // Prefill (M > 1) block path, mirroring gemm_a_w4: dequantize a
    // block of output rows with the vector unpack, transpose into
    // [K][BD] so apply_tile runs its SAXPY form, accumulate per row
    // tile. The scalar path below stays for the shapes and machines
    // this does not cover (it dequantized row by row and dotted in
    // scalar code). Accumulation per output now follows apply_tile's
    // i order with FMA, like the mode-A block path.
    if (M > 1 && K >= 64 && K % 64 == 0 && cpu::features().avx2 && cpu::features().fma) {
        const int64_t BD = 128;
        const int64_t MT = 32;
        const int64_t ng = K / 64;
        int64_t nblocks = (D + BD - 1) / BD;
        pool_run(M * K * D, [&](int idx, int nt) {
            thread_local std::vector<float> Wd, WdT, acc;
            if (Wd.size() < (size_t)BD * K) Wd.resize((size_t)BD * K);
            if (WdT.size() < (size_t)K * BD) WdT.resize((size_t)K * BD);
            if (acc.size() < (size_t)MT * BD) acc.resize((size_t)MT * BD);
            chunk(idx, nt, nblocks, [&](int64_t b0, int64_t b1) {
                for (int64_t blk = b0; blk < b1; blk++) {
                    int64_t j0 = blk * BD;
                    int64_t bw = std::min(BD, D - j0);
                    for (int64_t jb = 0; jb < bw; jb++) {
                        int64_t j = j0 + jb;
                        const uint8_t* prow = pk + (size_t)j * (K / 2);
                        const float* srow = sc + (size_t)j * ng;
                        const uint8_t* zrow = ze + (size_t)j * ng;
                        float* wd = &Wd[(size_t)jb * K];
                        for (int64_t g = 0; g < ng; g++)
                            avx2k::w4_dequant64(prow + g * 32, srow[g], (float)zrow[g], wd + g * 64);
                    }
                    for (int64_t i = 0; i < K; i++) {
                        float* wdt = &WdT[(size_t)i * BD];
                        for (int64_t jb = 0; jb < bw; jb++) wdt[jb] = Wd[(size_t)jb * K + i];
                    }
                    for (int64_t m0 = 0; m0 < M; m0 += MT) {
                        int64_t mw = std::min(MT, M - m0);
                        for (int64_t m = 0; m < mw; m++)
                            for (int64_t jb = 0; jb < bw; jb++) acc[(size_t)m * BD + jb] = bias ? bias[j0 + jb] : 0.0f;
                        apply_tile(X, K, m0, mw, WdT.data(), BD, bw, acc.data());
                        for (int64_t m = 0; m < mw; m++) {
                            float* y = Y + (size_t)(m0 + m) * D + j0;
                            const float* a = &acc[(size_t)m * BD];
                            for (int64_t jb = 0; jb < bw; jb++) y[jb] = a[jb];
                        }
                    }
                }
            });
        });
        return;
    }
    const int64_t ng = K / 64;
    pool_run(M * K * D, [&](int idx, int nt) {
        std::vector<float> wd(K);
        chunk(idx, nt, D, [&](int64_t j0, int64_t j1) {
            for (int64_t j = j0; j < j1; j++) {
                const uint8_t* prow = pk + (size_t)j * (K / 2);
                const float* srow = sc + (size_t)j * ng;
                const uint8_t* zrow = ze + (size_t)j * ng;
                for (int64_t i = 0; i < K; i++) {
                    uint8_t byte = prow[i / 2];
                    int nib = (i % 2 == 0) ? (byte >> 4) : (byte & 0xF);
                    wd[i] = ((float)nib - (float)zrow[i / 64]) * srow[i / 64];
                }
                for (int64_t m = 0; m < M; m++) {
                    const float* __restrict__ x = X + (size_t)m * K;
                    const float* __restrict__ wdp = wd.data();
                    float a = bias ? bias[j] : 0.0f;
                    for (int64_t i = 0; i < K; i++) a += x[i] * wdp[i];
                    Y[(size_t)m * D + j] = a;
                }
            }
        });
    });
}

// mode 2: W stored (K, D) int8; scale per stored row (= per input dim).
inline void gemm_a_w8(const float* X, int64_t M, int64_t K, int64_t D,
                      const uint8_t* pk, const float* sc, const float* bias, float* Y) {
    const int64_t BD = 256;
    int64_t nblocks = (D + BD - 1) / BD;
    pool_run(M * K * D, [&](int idx, int nt) {
        thread_local std::vector<float> acc, f;
        if (acc.size() < (size_t)std::max<int64_t>(M, 1) * BD) acc.resize((size_t)std::max<int64_t>(M, 1) * BD);
        if ((int64_t)f.size() < M) f.resize((size_t)M);
        chunk(idx, nt, nblocks, [&](int64_t b0, int64_t b1) {
            for (int64_t blk = b0; blk < b1; blk++) {
                int64_t j0 = blk * BD;
                int64_t bw = std::min(BD, D - j0);
                for (int64_t m = 0; m < M; m++)
                    for (int64_t jb = 0; jb < bw; jb++) acc[(size_t)m * BD + jb] = bias ? bias[j0 + jb] : 0.0f;
                for (int64_t i = 0; i < K; i++) {
                    for (int64_t m = 0; m < M; m++) f[m] = X[(size_t)m * K + i] * sc[i];
                    const int8_t* qrow = (const int8_t*)(pk + (size_t)i * D) + j0;
                    for (int64_t m = 0; m < M; m++) {
                        float fv = f[m];
                        float* a = &acc[(size_t)m * BD];
                        for (int64_t jb = 0; jb < bw; jb++) a[jb] += fv * (float)qrow[jb];
                    }
                }
                for (int64_t m = 0; m < M; m++) {
                    float* y = Y + (size_t)m * D + j0;
                    for (int64_t jb = 0; jb < bw; jb++) y[jb] = acc[(size_t)m * BD + jb];
                }
            }
        });
    });
}

// mode 3: W stored (D, K) int8; scale per stored row (= per output dim).
inline void gemm_b_w8(const float* X, int64_t M, int64_t K, int64_t D,
                      const uint8_t* pk, const float* sc, const float* bias, float* Y) {
    pool_run(M * K * D, [&](int idx, int nt) {
        chunk(idx, nt, D, [&](int64_t j0, int64_t j1) {
            for (int64_t j = j0; j < j1; j++) {
                const int8_t* qrow = (const int8_t*)(pk + (size_t)j * K);
                for (int64_t m = 0; m < M; m++) {
                    const float* x = X + (size_t)m * K;
                    float a = 0.0f;
                    for (int64_t i = 0; i < K; i++) a += x[i] * (float)qrow[i];
                    Y[(size_t)m * D + j] = a * sc[j] + (bias ? bias[j] : 0.0f);
                }
            }
        });
    });
}


// ---------------- content-addressed blob store (shared) ----------------
// Physical storage for packed payloads, keyed by CONTENT: an FNV-1a hash
// over the pk|scale|zero bytes, always verified by a full memcmp before a
// hit is accepted (a hash collision can only cost a duplicate copy, never
// a wrong tensor). Descriptors stay per-pool and per-name (see WeightPool
// below); only the bytes live here.
//
// Why sharing is safe, including for packs that are NOT byte-identical:
// the S8 bug was a NAME-keyed descriptor map with first-writer-wins
// semantics, which silently served one graph's tensors to the other when
// per-graph-calibrated packs diverged. Content addressing cannot do
// that: two payloads share storage only after a byte-for-byte memcmp, so
// identical tensors (the two GPT decoder graphs under the gen-1 packs)
// occupy one physical copy whoever loaded them first, and differing
// tensors simply never share. One store can therefore back every pool in
// the process (both GPT graphs and the vits graph).
class BlobStore {
  public:
    struct Canon {
        const uint8_t* pk = nullptr;
        const float* sc = nullptr;
        const uint8_t* ze = nullptr;
    };
    Canon intern(const NpyTensor& pk, const NpyTensor& sc, const NpyTensor* ze) {
        uint64_t h = 1469598103934665603ULL;
        h = fnv(pk.data.data(), pk.data.size(), h);
        h = fnv(sc.data.data(), sc.data.size(), h);
        if (ze) h = fnv(ze->data.data(), ze->data.size(), h);
        auto& bucket = canon_[h];
        for (auto& c : bucket) {
            if ((bool)ze != c.has_ze) continue;
            if (blob_eq(c.pk, pk) && blob_eq_f(c.sc, sc) && (!ze || blob_eq(c.ze_t, *ze))) return c.ref;
        }
        Canon nc;
        blobs_.push_back(pk.data);
        nc.pk = blobs_.back().data();
        blobs_f_.push_back(std::vector<float>(sc.data.size() / 4));
        memcpy(blobs_f_.back().data(), sc.data.data(), sc.data.size());
        nc.sc = blobs_f_.back().data();
        if (ze) {
            blobs_.push_back(ze->data);
            nc.ze = blobs_.back().data();
        }
        unique_bytes_ += pk.data.size() + sc.data.size() + (ze ? ze->data.size() : 0);
        bucket.push_back({nc.pk, nc.sc, ze ? nc.ze : nullptr, (bool)ze, nc});
        return nc;
    }
    size_t unique_bytes() const { return unique_bytes_; }

  private:
    static uint64_t fnv(const uint8_t* d, size_t n, uint64_t h) {
        for (size_t i = 0; i < n; i++) { h ^= d[i]; h *= 1099511628211ULL; }
        return h;
    }
    bool blob_eq(const uint8_t* p, const NpyTensor& t) const {
        return p && memcmp(p, t.data.data(), t.data.size()) == 0;
    }
    bool blob_eq_f(const float* p, const NpyTensor& t) const {
        return p && memcmp(p, t.data.data(), t.data.size()) == 0;
    }
    struct BucketEntry { const uint8_t* pk; const float* sc; const uint8_t* ze_t; bool has_ze; Canon ref; };
    std::vector<std::vector<uint8_t>> blobs_;
    std::vector<std::vector<float>> blobs_f_;
    std::unordered_map<uint64_t, std::vector<BucketEntry>> canon_;
    size_t unique_bytes_ = 0;
};


}  // namespace packed
