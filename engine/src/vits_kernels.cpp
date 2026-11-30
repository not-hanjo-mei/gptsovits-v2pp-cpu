// Fast kernels for the vits packed ops (see vits_kernels.h for the
// contract).
//
// Structure shared by all conv paths:
//   * The weight is dequantized ONCE per node into a scratch buffer
//     (rows = output channels); packed bytes are never re-read per tile.
//   * Work is tiled over output positions: a task owns an LT-wide slice
//     of positions for ALL channels, so its X slice is streamed from
//     DRAM once and reused from L2 by every channel block. (The naive
//     per-channel-block streaming re-reads X once per block and is
//     DRAM-bound; it did not scale past ~1.5 threads.)
//   * The accumulation tile is 4 channels x 32 positions.
//
// Dispatch is by RUNTIME CPU feature detection (cpu.h): on x86-64 the
// tile inner loop has an AVX2+FMA intrinsics implementation selected
// when cpu::features().avx2 holds; AVX2 is the baseline tier
// and AVX-512 is never required. On x86 without AVX2 the portable
// C++ tile runs -- it is the scalar floor. The generic
// scalar transpose remains as the fallback for dilation != 1.

#include <algorithm>
#include <atomic>
#include <chrono>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <map>
#include <memory>
#include <mutex>
#include <tuple>
#include <vector>

#include "cpu.h"
#include "vits_kernels.h"

#if defined(__x86_64__)
#include <immintrin.h>
#endif

namespace packed {
namespace {

// Fill xv[0..tn) with X row values at src = tt0*stride + base + tt*stride,
// zero outside [0, L).
inline void gather_xv(const float* xi, int64_t L, int64_t stride, int64_t base, int64_t tt0,
                      int64_t tn, float* xv) {
    if (stride == 1) {
        int64_t src0 = tt0 + base;
        for (int64_t tt = 0; tt < tn; tt++) {
            int64_t s = src0 + tt;
            xv[tt] = (s >= 0 && s < L) ? xi[s] : 0.0f;
        }
    } else {
        for (int64_t tt = 0; tt < tn; tt++) {
            int64_t s = (tt0 + tt) * stride + base;
            xv[tt] = (s >= 0 && s < L) ? xi[s] : 0.0f;
        }
    }
}

// Portable tile: positions [lt0, lt0+lt_len) of batch row Xn, output
// channels [o0, o0+ob) of Yn. Handles any stride/dilation.
void conv_tile_generic(const float* Xn, int64_t L, const float* wbuf, int64_t C, int64_t Ci,
                       int64_t K, int64_t stride, int64_t pad_l, int64_t dil, const float* bias,
                       float* Yn, int64_t Lout, int64_t lt0, int64_t lt_len, int64_t o0, int64_t ob) {
    const int64_t TT = 32;
    float win[32 + 64];
    float xv[32];
    const bool window_ok = stride == 1 && (K - 1) * dil <= 64;
    for (int64_t tt0 = lt0; tt0 < lt0 + lt_len; tt0 += TT) {
        int64_t tn = std::min(TT, lt0 + lt_len - tt0);
        float acc[4][32];
        for (int64_t o = 0; o < ob; o++)
            for (int64_t tt = 0; tt < tn; tt++) acc[o][tt] = bias ? bias[o0 + o] : 0.0f;
        if (window_ok) {
            const int64_t wn = tn + (K - 1) * dil;
            for (int64_t i = 0; i < Ci; i++) {
                const float* xi = Xn + (size_t)i * L;
                int64_t src0 = tt0 - pad_l;
                for (int64_t w = 0; w < wn; w++) {
                    int64_t s = src0 + w;
                    win[w] = (s >= 0 && s < L) ? xi[s] : 0.0f;
                }
                for (int64_t kk = 0; kk < K; kk++) {
                    const float* xvp = win + kk * dil;
                    int64_t c = i * K + kk;
                    for (int64_t o = 0; o < ob; o++) {
                        float wgt = wbuf[(size_t)(o0 + o) * C + c];
                        float* a = acc[o];
                        for (int64_t tt = 0; tt < tn; tt++) a[tt] += wgt * xvp[tt];
                    }
                }
            }
        } else {
            for (int64_t c = 0; c < C; c++) {
                gather_xv(Xn + (size_t)(c / K) * L, L, stride, -pad_l + (c % K) * dil, tt0, tn, xv);
                for (int64_t o = 0; o < ob; o++) {
                    float wgt = wbuf[(size_t)(o0 + o) * C + c];
                    float* a = acc[o];
                    for (int64_t tt = 0; tt < tn; tt++) a[tt] += wgt * xv[tt];
                }
            }
        }
        for (int64_t o = 0; o < ob; o++) {
            float* y = Yn + (size_t)(o0 + o) * Lout + tt0;
            for (int64_t tt = 0; tt < tn; tt++) y[tt] = acc[o][tt];
        }
    }
}



// Generic scalar ConvTranspose (gather form). Fallback for dilation != 1;
// not used on the shipping graph's nodes (all dilations are 1 there).
void conv_transpose1d_scalar_impl(const float* X, int64_t N, int64_t Ci, int64_t L,
                                  const uint8_t* pk, const float* sc, const uint8_t* ze, int mode,
                                  int64_t O, int64_t K, int64_t stride, int64_t pad_l, int64_t dil,
                                  int64_t Tout, const float* bias, float* Y) {
    const int64_t W = O * K;
    std::vector<float> rb((size_t)W);
    for (int64_t n = 0; n < N; n++) {
        for (int64_t o = 0; o < O; o++)
            for (int64_t t = 0; t < Tout; t++)
                Y[((size_t)n * O + o) * Tout + t] = bias ? bias[o] : 0.0f;
        for (int64_t i = 0; i < Ci; i++) {
            dequant_row(pk, sc, ze, mode, i, W, rb.data());
            const float* xi = X + ((size_t)n * Ci + i) * L;
            for (int64_t s = 0; s < L; s++) {
                float xv = xi[s];
                if (xv == 0.0f) continue;
                for (int64_t kk = 0; kk < K; kk++) {
                    int64_t t = s * stride - pad_l + kk * dil;
                    if (t < 0 || t >= Tout) continue;
                    const float* wrow = rb.data() + kk;  // W[i][o][kk] at o*K+kk
                    float* Yn = Y + (size_t)n * O * Tout + t;
                    for (int64_t o = 0; o < O; o++) Yn[(size_t)o * Tout] += xv * wrow[(size_t)o * K];
                }
            }
        }
    }
}

// Tile choice: bench override > env V2PP_VITS_TILE > auto.
// Returns 1 for the fast tile (the AVX2/AVX-512 dispatch), 0 for
// the generic tile. Auto is the fast tile on x86-64.
std::atomic<int>& vits_tile_ovr() {
    static std::atomic<int> v{-1};
    return v;
}
int vits_tile_pick() {
    int ov = vits_tile_ovr().load(std::memory_order_relaxed);
    if (ov >= 0) return ov;
    static const int env = [] {
        const char* e = std::getenv("V2PP_VITS_TILE");
        if (e && !std::strcmp(e, "generic")) return 0;
        if (e && !std::strcmp(e, "avx2")) return 1;
        return -1;
    }();
    if (env >= 0) return env;
#if defined(__x86_64__)
    return 1;
#else
    return 0;
#endif
}

}  // namespace

void vits_tile_override(int v) { vits_tile_ovr().store(v, std::memory_order_relaxed); }

#if defined(__x86_64__)
// ob == 4 specialization of the AVX2 tile: the eight accumulators
// are named variables, so they stay in registers across the whole
// chunk. The array-indexed form (acc[o][v] with a runtime o) makes
// the compiler round-trip the accumulators through stack slots at
// every input-row boundary (~26-30 cycles per row against 4 cycles
// of FMA work per tap), which is most of the runtime at K=3.
// Accumulation order per output element is unchanged (input channel
// outer, tap inner, one FMA per term), so output is bit-identical.
__attribute__((target("avx2,fma"))) static void conv_tile_avx2_ob4(
    const float* Xn, int64_t L, const float* wbuf, int64_t C, int64_t Ci, int64_t K,
    int64_t pad_l, int64_t dil, const float* bias, float* Yn, int64_t Lout, int64_t lt0,
    int64_t lt_len, int64_t o0) {
    alignas(32) float win[16 + 64];
    alignas(32) float spill[4][16];
    const int64_t span = (K - 1) * dil + 16;
    const float* w0 = wbuf + (size_t)o0 * C;
    const float* w1 = w0 + C;
    const float* w2 = w1 + C;
    const float* w3 = w2 + C;
    for (int64_t tt0 = lt0; tt0 < lt0 + lt_len; tt0 += 16) {
        int64_t tn = std::min<int64_t>(16, lt0 + lt_len - tt0);
        __m256 a00 = _mm256_set1_ps(bias ? bias[o0] : 0.0f), a01 = a00;
        __m256 a10 = _mm256_set1_ps(bias ? bias[o0 + 1] : 0.0f), a11 = a10;
        __m256 a20 = _mm256_set1_ps(bias ? bias[o0 + 2] : 0.0f), a21 = a20;
        __m256 a30 = _mm256_set1_ps(bias ? bias[o0 + 3] : 0.0f), a31 = a30;
        const int64_t src0 = tt0 - pad_l;
        const bool interior = tn == 16 && src0 >= 0 && src0 + span <= L;
        const int64_t wn = tn + (K - 1) * dil;
        for (int64_t i = 0; i < Ci; i++) {
            const float* xi = Xn + (size_t)i * L;
            const float* base;
            if (interior) {
                base = xi + src0;
            } else {
                for (int64_t w = 0; w < wn; w++) {
                    int64_t s = src0 + w;
                    win[w] = (s >= 0 && s < L) ? xi[s] : 0.0f;
                }
                base = win;
            }
            const float* wp0 = w0 + (size_t)i * K;
            const float* wp1 = w1 + (size_t)i * K;
            const float* wp2 = w2 + (size_t)i * K;
            const float* wp3 = w3 + (size_t)i * K;
            for (int64_t kk = 0; kk < K; kk++) {
                const float* xvp = base + kk * dil;
                __m256 x0 = _mm256_loadu_ps(xvp);
                __m256 x1 = _mm256_loadu_ps(xvp + 8);
                __m256 wv;
                wv = _mm256_set1_ps(wp0[kk]);
                a00 = _mm256_fmadd_ps(wv, x0, a00);
                a01 = _mm256_fmadd_ps(wv, x1, a01);
                wv = _mm256_set1_ps(wp1[kk]);
                a10 = _mm256_fmadd_ps(wv, x0, a10);
                a11 = _mm256_fmadd_ps(wv, x1, a11);
                wv = _mm256_set1_ps(wp2[kk]);
                a20 = _mm256_fmadd_ps(wv, x0, a20);
                a21 = _mm256_fmadd_ps(wv, x1, a21);
                wv = _mm256_set1_ps(wp3[kk]);
                a30 = _mm256_fmadd_ps(wv, x0, a30);
                a31 = _mm256_fmadd_ps(wv, x1, a31);
            }
        }
        float* y0 = Yn + (size_t)o0 * Lout + tt0;
        if (tn == 16) {
            _mm256_storeu_ps(y0, a00);
            _mm256_storeu_ps(y0 + 8, a01);
            _mm256_storeu_ps(y0 + Lout, a10);
            _mm256_storeu_ps(y0 + Lout + 8, a11);
            _mm256_storeu_ps(y0 + 2 * Lout, a20);
            _mm256_storeu_ps(y0 + 2 * Lout + 8, a21);
            _mm256_storeu_ps(y0 + 3 * Lout, a30);
            _mm256_storeu_ps(y0 + 3 * Lout + 8, a31);
        } else {
            _mm256_store_ps(spill[0], a00);
            _mm256_store_ps(spill[0] + 8, a01);
            _mm256_store_ps(spill[1], a10);
            _mm256_store_ps(spill[1] + 8, a11);
            _mm256_store_ps(spill[2], a20);
            _mm256_store_ps(spill[2] + 8, a21);
            _mm256_store_ps(spill[3], a30);
            _mm256_store_ps(spill[3] + 8, a31);
            for (int64_t o = 0; o < 4; o++) {
                float* y = Yn + (size_t)(o0 + o) * Lout + tt0;
                for (int64_t tt = 0; tt < tn; tt++) y[tt] = spill[o][tt];
            }
        }
    }
}

// AVX2+FMA tile. Precondition (checked by the dispatcher): stride == 1
// and (K-1)*dil <= 64. Tile shape is 4 output channels x 16 positions:
// 8 accumulators + 2 position vectors + 1 broadcast = 11 live ymm,
// inside the 16-register file. The previous 4x32 shape held 16
// accumulators plus 4 position vectors and spilled; micro-bench on
// the EPYC box (2026-11-26) put this shape 29-35% ahead of it on
// every production shape, bit-identical output. Interior chunks load
// directly from the input row (each tap reads 16 consecutive floats
// starting at src0 + kk*dil); only chunks touching an edge use the
// zero-padded window gather.
__attribute__((target("avx2,fma"))) void conv_tile_avx2_intr(
    const float* Xn, int64_t L, const float* wbuf, int64_t C, int64_t Ci, int64_t K, int64_t pad_l,
    int64_t dil, const float* bias, float* Yn, int64_t Lout, int64_t lt0, int64_t lt_len,
    int64_t o0, int64_t ob) {
    if (ob == 4) {
        conv_tile_avx2_ob4(Xn, L, wbuf, C, Ci, K, pad_l, dil, bias, Yn, Lout, lt0, lt_len,
                           o0);
        return;
    }
    alignas(32) float win[16 + 64];
    alignas(32) float spill[4][16];
    const int64_t span = (K - 1) * dil + 16;
    for (int64_t tt0 = lt0; tt0 < lt0 + lt_len; tt0 += 16) {
        int64_t tn = std::min<int64_t>(16, lt0 + lt_len - tt0);
        __m256 acc[4][2];
        for (int64_t o = 0; o < 4; o++) {
            __m256 b = _mm256_set1_ps(o < ob && bias ? bias[o0 + o] : 0.0f);
            acc[o][0] = b;
            acc[o][1] = b;
        }
        const int64_t src0 = tt0 - pad_l;
        const bool interior = tn == 16 && src0 >= 0 && src0 + span <= L;
        const int64_t wn = tn + (K - 1) * dil;
        for (int64_t i = 0; i < Ci; i++) {
            const float* xi = Xn + (size_t)i * L;
            const float* base;
            if (interior) {
                base = xi + src0;
            } else {
                for (int64_t w = 0; w < wn; w++) {
                    int64_t s = src0 + w;
                    win[w] = (s >= 0 && s < L) ? xi[s] : 0.0f;
                }
                base = win;
            }
            for (int64_t kk = 0; kk < K; kk++) {
                const float* xvp = base + kk * dil;
                __m256 x0 = _mm256_loadu_ps(xvp);
                __m256 x1 = _mm256_loadu_ps(xvp + 8);
                int64_t c = i * K + kk;
                for (int64_t o = 0; o < ob; o++) {
                    __m256 w = _mm256_set1_ps(wbuf[(size_t)(o0 + o) * C + c]);
                    acc[o][0] = _mm256_fmadd_ps(w, x0, acc[o][0]);
                    acc[o][1] = _mm256_fmadd_ps(w, x1, acc[o][1]);
                }
            }
        }
        for (int64_t o = 0; o < ob; o++) {
            float* y = Yn + (size_t)(o0 + o) * Lout + tt0;
            if (tn == 16) {
                _mm256_storeu_ps(y, acc[o][0]);
                _mm256_storeu_ps(y + 8, acc[o][1]);
            } else {
                _mm256_store_ps(spill[o], acc[o][0]);
                _mm256_store_ps(spill[o] + 8, acc[o][1]);
                for (int64_t tt = 0; tt < tn; tt++) y[tt] = spill[o][tt];
            }
        }
    }
}

#if defined(V2PP_HAVE_ASM_TILE)
// Hand-written assembly core (conv16_asm.S): one interior
// 16-position chunk, 4 output channels, even Ci. It walks input
// channels in pairs, so each accumulator's two FMA hits per tap
// sit a full row apart -- the dependency distance the intrinsics
// version cannot reach (its per-tap hits are ~14 instructions
// apart against a 4-5 cycle FMA latency, which caps it near 47%
// of the AVX2 FMA peak). The price is summation order: row pairs
// interleave, so results differ from the sequential tile at the
// 1e-5 level (same class as FMA contraction). Micro-bench on the
// EPYC box (192->192 K=11, 1 thread): 50.4 vs 39.3 GMAC/s.
// V2PP_NO_ASM=1 disables it without a rebuild.
extern "C" void conv16_asm(const float* X, int64_t L, const float* W, int64_t C,
                           int64_t Ci, int64_t K, int64_t dil, float* acc);
static bool conv_asm_ok() {
    static const bool ok = !std::getenv("V2PP_NO_ASM");
    return ok;
}
#endif

// Public AVX2 tile: interior full chunks with 4 output channels
// and even Ci go to the assembly core when built in; everything
// else (edge chunks, short tails, odd Ci, other block sizes) uses
// the intrinsics tile above, unchanged.
__attribute__((target("avx2,fma"))) void conv_tile_avx2(
    const float* Xn, int64_t L, const float* wbuf, int64_t C, int64_t Ci, int64_t K, int64_t pad_l,
    int64_t dil, const float* bias, float* Yn, int64_t Lout, int64_t lt0, int64_t lt_len,
    int64_t o0, int64_t ob) {
#if defined(V2PP_HAVE_ASM_TILE)
    if (ob == 4 && (Ci % 2) == 0 && conv_asm_ok()) {
        const int64_t span = (K - 1) * dil + 16;
        const int64_t lt_end = lt0 + lt_len;
        int64_t tt0 = lt0;
        auto interior = [&](int64_t t) {
            const int64_t s = t - pad_l;
            return t + 16 <= lt_end && s >= 0 && s + span <= L;
        };
        // At most one non-interior chunk at the left edge.
        if (tt0 < lt_end && !interior(tt0)) {
            conv_tile_avx2_intr(Xn, L, wbuf, C, Ci, K, pad_l, dil, bias, Yn, Lout, tt0,
                                std::min<int64_t>(16, lt_end - tt0), o0, ob);
            tt0 += 16;
        }
        for (; interior(tt0); tt0 += 16) {
            const int64_t src0 = tt0 - pad_l;
            alignas(32) float acc[64];
            for (int64_t o = 0; o < 4; o++)
                for (int64_t p = 0; p < 16; p++) acc[o * 16 + p] = bias ? bias[o0 + o] : 0.0f;
            conv16_asm(Xn + src0, L, wbuf + (size_t)o0 * C, C, Ci, K, dil, acc);
            for (int64_t o = 0; o < 4; o++) {
                _mm256_storeu_ps(Yn + (size_t)(o0 + o) * Lout + tt0, _mm256_load_ps(acc + o * 16));
                _mm256_storeu_ps(Yn + (size_t)(o0 + o) * Lout + tt0 + 8,
                                 _mm256_load_ps(acc + o * 16 + 8));
            }
        }
        // Right edge / short tail, if any remains.
        if (tt0 < lt_end)
            conv_tile_avx2_intr(Xn, L, wbuf, C, Ci, K, pad_l, dil, bias, Yn, Lout, tt0,
                                lt_end - tt0, o0, ob);
        return;
    }
#endif
    conv_tile_avx2_intr(Xn, L, wbuf, C, Ci, K, pad_l, dil, bias, Yn, Lout, lt0, lt_len, o0, ob);
}

// ob == 4 specialization of the AVX-512 tile, same reasoning as
// conv_tile_avx2_ob4: named accumulators stay in registers across
// the input-channel loop instead of round-tripping through stack
// slots at every row boundary. Accumulation order per output
// element is unchanged, so output is bit-identical.
__attribute__((target("avx512f"))) static void conv_tile_avx512_ob4(
    const float* Xn, int64_t L, const float* wbuf, int64_t C, int64_t Ci, int64_t K,
    int64_t pad_l, int64_t dil, const float* bias, float* Yn, int64_t Lout, int64_t lt0,
    int64_t lt_len, int64_t o0) {
    alignas(64) float win[32 + 64];
    alignas(64) float spill[4][32];
    const int64_t span = (K - 1) * dil + 32;
    const float* w0 = wbuf + (size_t)o0 * C;
    const float* w1 = w0 + C;
    const float* w2 = w1 + C;
    const float* w3 = w2 + C;
    for (int64_t tt0 = lt0; tt0 < lt0 + lt_len; tt0 += 32) {
        int64_t tn = std::min<int64_t>(32, lt0 + lt_len - tt0);
        __m512 a00 = _mm512_set1_ps(bias ? bias[o0] : 0.0f), a01 = a00;
        __m512 a10 = _mm512_set1_ps(bias ? bias[o0 + 1] : 0.0f), a11 = a10;
        __m512 a20 = _mm512_set1_ps(bias ? bias[o0 + 2] : 0.0f), a21 = a20;
        __m512 a30 = _mm512_set1_ps(bias ? bias[o0 + 3] : 0.0f), a31 = a30;
        const int64_t src0 = tt0 - pad_l;
        const bool interior = tn == 32 && src0 >= 0 && src0 + span <= L;
        const int64_t wn = tn + (K - 1) * dil;
        for (int64_t i = 0; i < Ci; i++) {
            const float* xi = Xn + (size_t)i * L;
            const float* base;
            if (interior) {
                base = xi + src0;
            } else {
                for (int64_t w = 0; w < wn; w++) {
                    int64_t s = src0 + w;
                    win[w] = (s >= 0 && s < L) ? xi[s] : 0.0f;
                }
                base = win;
            }
            const float* wp0 = w0 + (size_t)i * K;
            const float* wp1 = w1 + (size_t)i * K;
            const float* wp2 = w2 + (size_t)i * K;
            const float* wp3 = w3 + (size_t)i * K;
            for (int64_t kk = 0; kk < K; kk++) {
                const float* xvp = base + kk * dil;
                __m512 x0 = _mm512_loadu_ps(xvp);
                __m512 x1 = _mm512_loadu_ps(xvp + 16);
                __m512 wv;
                wv = _mm512_set1_ps(wp0[kk]);
                a00 = _mm512_fmadd_ps(wv, x0, a00);
                a01 = _mm512_fmadd_ps(wv, x1, a01);
                wv = _mm512_set1_ps(wp1[kk]);
                a10 = _mm512_fmadd_ps(wv, x0, a10);
                a11 = _mm512_fmadd_ps(wv, x1, a11);
                wv = _mm512_set1_ps(wp2[kk]);
                a20 = _mm512_fmadd_ps(wv, x0, a20);
                a21 = _mm512_fmadd_ps(wv, x1, a21);
                wv = _mm512_set1_ps(wp3[kk]);
                a30 = _mm512_fmadd_ps(wv, x0, a30);
                a31 = _mm512_fmadd_ps(wv, x1, a31);
            }
        }
        float* y0 = Yn + (size_t)o0 * Lout + tt0;
        if (tn == 32) {
            _mm512_storeu_ps(y0, a00);
            _mm512_storeu_ps(y0 + 16, a01);
            _mm512_storeu_ps(y0 + Lout, a10);
            _mm512_storeu_ps(y0 + Lout + 16, a11);
            _mm512_storeu_ps(y0 + 2 * Lout, a20);
            _mm512_storeu_ps(y0 + 2 * Lout + 16, a21);
            _mm512_storeu_ps(y0 + 3 * Lout, a30);
            _mm512_storeu_ps(y0 + 3 * Lout + 16, a31);
        } else {
            _mm512_store_ps(spill[0], a00);
            _mm512_store_ps(spill[0] + 16, a01);
            _mm512_store_ps(spill[1], a10);
            _mm512_store_ps(spill[1] + 16, a11);
            _mm512_store_ps(spill[2], a20);
            _mm512_store_ps(spill[2] + 16, a21);
            _mm512_store_ps(spill[3], a30);
            _mm512_store_ps(spill[3] + 16, a31);
            for (int64_t o = 0; o < 4; o++) {
                float* y = Yn + (size_t)(o0 + o) * Lout + tt0;
                for (int64_t tt = 0; tt < tn; tt++) y[tt] = spill[o][tt];
            }
        }
    }
}

// AVX-512F tile: 4 output channels x 32 positions on zmm pairs.
// The chunk is 32 wide, not 16, on purpose: a 16-wide port
// measured no faster than the AVX2 tile (41.9 vs 40.7 GMAC/s per
// thread on the EPYC box) because four accumulator chains cannot
// hide the FMA latency; 32 wide gives eight chains and one weight
// broadcast per two FMAs, and measured 101.4 GMAC/s per thread,
// 2.4x the AVX2 tile, bit-identical output (same accumulation
// order per output element: Ci outer, tap inner).
__attribute__((target("avx512f"))) void conv_tile_avx512(
    const float* Xn, int64_t L, const float* wbuf, int64_t C, int64_t Ci, int64_t K, int64_t pad_l,
    int64_t dil, const float* bias, float* Yn, int64_t Lout, int64_t lt0, int64_t lt_len,
    int64_t o0, int64_t ob) {
    if (ob == 4) {
        conv_tile_avx512_ob4(Xn, L, wbuf, C, Ci, K, pad_l, dil, bias, Yn, Lout, lt0,
                             lt_len, o0);
        return;
    }
    alignas(64) float win[32 + 64];
    alignas(64) float spill[4][32];
    const int64_t span = (K - 1) * dil + 32;
    for (int64_t tt0 = lt0; tt0 < lt0 + lt_len; tt0 += 32) {
        int64_t tn = std::min<int64_t>(32, lt0 + lt_len - tt0);
        __m512 acc[4][2];
        for (int64_t o = 0; o < 4; o++) {
            __m512 b = _mm512_set1_ps(o < ob && bias ? bias[o0 + o] : 0.0f);
            acc[o][0] = b;
            acc[o][1] = b;
        }
        const int64_t src0 = tt0 - pad_l;
        const bool interior = tn == 32 && src0 >= 0 && src0 + span <= L;
        const int64_t wn = tn + (K - 1) * dil;
        for (int64_t i = 0; i < Ci; i++) {
            const float* xi = Xn + (size_t)i * L;
            const float* base;
            if (interior) {
                base = xi + src0;
            } else {
                for (int64_t w = 0; w < wn; w++) {
                    int64_t s = src0 + w;
                    win[w] = (s >= 0 && s < L) ? xi[s] : 0.0f;
                }
                base = win;
            }
            for (int64_t kk = 0; kk < K; kk++) {
                const float* xvp = base + kk * dil;
                __m512 x0 = _mm512_loadu_ps(xvp);
                __m512 x1 = _mm512_loadu_ps(xvp + 16);
                int64_t c = i * K + kk;
                for (int64_t o = 0; o < ob; o++) {
                    __m512 w = _mm512_set1_ps(wbuf[(size_t)(o0 + o) * C + c]);
                    acc[o][0] = _mm512_fmadd_ps(w, x0, acc[o][0]);
                    acc[o][1] = _mm512_fmadd_ps(w, x1, acc[o][1]);
                }
            }
        }
        for (int64_t o = 0; o < ob; o++) {
            float* y = Yn + (size_t)(o0 + o) * Lout + tt0;
            if (tn == 32) {
                _mm512_storeu_ps(y, acc[o][0]);
                _mm512_storeu_ps(y + 16, acc[o][1]);
            } else {
                _mm512_store_ps(spill[o], acc[o][0]);
                _mm512_store_ps(spill[o] + 16, acc[o][1]);
                for (int64_t tt = 0; tt < tn; tt++) y[tt] = spill[o][tt];
            }
        }
    }
}

bool conv_tile_has_avx512() {
    static const bool on = [] {
        if (std::getenv("V2PP_NO_AVX512")) return false;
        return cpu::features().avx512;
    }();
    return on;
}
#endif

void conv1d_fast_impl(const float* X, int64_t N, int64_t Ci, int64_t L,
                      const uint8_t* pk, const float* sc, const uint8_t* ze, int mode,
                      int64_t O, int64_t K, int64_t stride, int64_t pad_l, int64_t dil,
                      int64_t Lout, const float* bias, float* Y,
                      const float* w_override, int64_t w_cols_override) {
    const int64_t OB4 = 4;
    // Position-tile width per pool task. 1024 is the long-standing
    // default; V2PP_PCONV_LT overrides it for tuning (the tile
    // streams its X slice from L2, so the best width is an L2-size
    // question, answered empirically per machine class).
    static const int64_t LT = [] {
        const char* e = std::getenv("V2PP_PCONV_LT");
        int64_t v = e ? std::atoll(e) : 1024;
        return v >= 64 ? v : 1024;
    }();
    const int64_t C = w_override ? w_cols_override : Ci * K;
    // Dequantize the whole weight ONCE per node into wbuf (rows = output
    // channels); the compute tiles over output positions (see header).
    const float* wbuf = w_override;
    std::vector<float> wbuf_owned;
    long long dq_us = 0;
    if (!w_override) {
        auto dq0 = std::chrono::steady_clock::now();
        wbuf_owned.resize((size_t)O * C);
        pool_run(O * C, [&](int idx, int nt) {
            chunk(idx, nt, O, [&](int64_t r0, int64_t r1) {
                for (int64_t r = r0; r < r1; r++)
                    dequant_row(pk, sc, ze, mode, r, C, wbuf_owned.data() + (size_t)r * C);
            });
        });
        wbuf = wbuf_owned.data();
        dq_us = std::chrono::duration_cast<std::chrono::microseconds>(
                    std::chrono::steady_clock::now() - dq0).count();
        vc_stats().dequant_us += dq_us;
    }
    vc_stats().calls++;
    auto cp0 = std::chrono::steady_clock::now();
    const bool window_ok = stride == 1 && (K - 1) * dil <= 64;
    const int64_t ntiles = (Lout + LT - 1) / LT;
    const int64_t nblocks = (O + OB4 - 1) / OB4;
    // Dynamic task fetch (atomic counter) over (batch, position tile,
    // 4-channel block): on a shared VM the pool workers wake and run at
    // uneven speeds, and a static contiguous partition makes every node
    // as slow as its most stolen worker (measured: ~3 GMAC/s in-graph
    // vs ~15 cold in isolation). With fetch-and-add, fast workers simply
    // take more units; a unit is ~0.1-1 ms of work.
    // Block grouping: one task applies GRP consecutive 4-channel
    // blocks to the same position tile, so the X slice (Ci x tile
    // floats) is streamed once per group instead of once per block.
    // V2PP_PCONV_G tunes the group size (1 = the historical
    // one-block task); the dynamic fetch is unchanged.
    static const int64_t GRP = [] {
        const char* e = std::getenv("V2PP_PCONV_G");
        int64_t v = e ? std::atoll(e) : 1;
        return v >= 1 ? v : 1;
    }();
    const int64_t ngroups = (nblocks + GRP - 1) / GRP;
    std::atomic<int64_t> next_task{0};
    const int64_t total_tasks = N * ntiles * ngroups;
    pool_run((int64_t)N * O * Lout * C, [&](int, int) {
        while (true) {
            int64_t task = next_task.fetch_add(1, std::memory_order_relaxed);
            if (task >= total_tasks) break;
            int64_t grp = task % ngroups;
            int64_t tile = (task / ngroups) % ntiles;
            int64_t n = task / (ngroups * ntiles);
            int64_t lt0 = tile * LT, lt_len = std::min(LT, Lout - lt0);
            const float* Xn = X + (size_t)n * Ci * L;
            float* Yn = Y + (size_t)n * O * Lout;
            for (int64_t gb = 0; gb < GRP; gb++) {
                int64_t blk = grp * GRP + gb;
                if (blk >= nblocks) break;
                int64_t o0 = blk * OB4, ob = std::min(OB4, O - o0);
#if defined(__x86_64__)
                if (window_ok && vits_tile_pick() == 1 && conv_tile_has_avx512()) {
                    conv_tile_avx512(Xn, L, wbuf, C, Ci, K, pad_l, dil, bias, Yn, Lout, lt0,
                                     lt_len, o0, ob);
                    continue;
                }
                if (window_ok && vits_tile_pick() == 1 && cpu::features().avx2) {
                    conv_tile_avx2(Xn, L, wbuf, C, Ci, K, pad_l, dil, bias, Yn, Lout, lt0, lt_len,
                                   o0, ob);
                    continue;
                }
#endif
                conv_tile_generic(Xn, L, wbuf, C, Ci, K, stride, pad_l, dil, bias, Yn, Lout, lt0,
                                  lt_len, o0, ob);
            }
        }
    });
    long long cus = std::chrono::duration_cast<std::chrono::microseconds>(
                        std::chrono::steady_clock::now() - cp0).count();
    vc_stats().compute_us += cus;
    vc_stats().total_mac += O * Lout * C;
    long long ms = cus / 1000;
    int b = ms < 1 ? 0 : ms < 5 ? 1 : ms < 20 ? 2 : ms < 50 ? 3 : ms < 200 ? 4 : 5;
    vc_stats().hist[b]++;
    long long cur = vc_stats().max_call_us.load();
    while (cus > cur && !vc_stats().max_call_us.compare_exchange_weak(cur, cus)) {
    }
}

// ConvTranspose with dilation 1 via phase decomposition: output position
// t = p + stride*m (phase p) receives taps kk == p + pad_l (mod stride),
// which is a stride-1 conv over X with Kp = #{such kk} taps. Each phase
// runs through conv1d_fast_impl with pre-dequantized phase rows, into a
// scratch row, then scatters into Y at the phase offset.
// Pool gate for the ConvTranspose prep loops below. pool_run's gate is
// a MAC count tuned for GEMV arithmetic (2^19); the prep loops are pure
// data movement where a few hundred K elements still cost several
// serial milliseconds (the scatter is strided), so they pool on
// element count instead. Below the threshold the work runs on the
// calling thread, exactly like pool_run's serial path.
template <typename F>
inline void ct_prep_run(int64_t elems, F&& fn) {
    if (elems < (int64_t)1 << 16) { fn(0, 1); return; }
    kernel_pool().run(std::forward<F>(fn));
}

void conv_transpose1d_fast_impl(const float* X, int64_t N, int64_t Ci, int64_t L,
                                const uint8_t* pk, const float* sc, const uint8_t* ze, int mode,
                                int64_t O, int64_t K, int64_t stride, int64_t pad_l, int64_t dil,
                                int64_t Tout, const float* bias, float* Y) {
    if (dil != 1) {
        conv_transpose1d_scalar_impl(X, N, Ci, L, pk, sc, ze, mode, O, K, stride, pad_l, dil, Tout,
                                     bias, Y);
        return;
    }
    const int64_t W = O * K;
    // Dequantize the whole weight once: wfull[i*W + o*K + kk]. Rows are
    // independent. The buffer is fully overwritten before any read, so
    // it is allocated uninitialized.
    std::unique_ptr<float[]> wfull(new float[(size_t)Ci * W]);
    ct_prep_run(Ci * W, [&](int widx, int nt) {
        chunk(widx, nt, Ci, [&](int64_t i0, int64_t i1) {
            for (int64_t i = i0; i < i1; i++)
                dequant_row(pk, sc, ze, mode, i, W, wfull.get() + (size_t)i * W);
        });
    });
    for (int64_t p = 0; p < stride; p++) {
        if (p >= Tout) break;
        // Taps for this phase, kk DESCENDING so the conv's implied input
        // shift increases by exactly 1 per tap.
        int64_t kks[64];
        int64_t Kp = 0;
        bool overflow = false;
        for (int64_t kk = K - 1; kk >= 0; kk--) {
            int64_t rem = (p + pad_l - kk) % stride;
            if (rem < 0) rem += stride;
            if (rem == 0) {
                if (Kp >= 64) { overflow = true; break; }
                kks[Kp++] = kk;
            }
        }
        if (overflow) {
            conv_transpose1d_scalar_impl(X, N, Ci, L, pk, sc, ze, mode, O, K, stride, pad_l, dil,
                                         Tout, bias, Y);
            return;
        }
        if (Kp == 0) continue;
        int64_t shift0 = (p + pad_l - kks[0]) / stride;  // exact: rem == 0
        int64_t Lm = (Tout - 1 - p) / stride + 1;
        // Phase weight rows: prow[o * (Ci*Kp) + i*Kp + j] = W[i][o][kks[j]].
        // Pure gather: each output row is written by exactly one chunk.
        // prow and tmp are fully overwritten before any read, so both
        // are allocated uninitialized.
        std::unique_ptr<float[]> prow(new float[(size_t)O * Ci * Kp]);
        ct_prep_run(O * Ci * Kp, [&](int widx, int nt) {
            chunk(widx, nt, O, [&](int64_t o0, int64_t o1) {
                for (int64_t o = o0; o < o1; o++)
                    for (int64_t i = 0; i < Ci; i++) {
                        const float* wrow = wfull.get() + (size_t)i * W + (size_t)o * K;
                        float* dst = prow.get() + ((size_t)o * Ci + i) * Kp;
                        for (int64_t j = 0; j < Kp; j++) dst[j] = wrow[kks[j]];
                    }
            });
        });
        std::unique_ptr<float[]> tmp(new float[(size_t)N * O * Lm]);
        conv1d_fast_impl(X, N, Ci, L, nullptr, nullptr, nullptr, 1, O, Kp, 1, -shift0, 1, Lm, bias,
                         tmp.get(), prow.get(), Ci * Kp);
        // Strided scatter into Y; (n, o) rows are disjoint.
        ct_prep_run(N * O * Lm, [&](int widx, int nt) {
            chunk(widx, nt, N * O, [&](int64_t r0, int64_t r1) {
                for (int64_t r = r0; r < r1; r++) {
                    const float* src = tmp.get() + (size_t)r * Lm;
                    float* dst = Y + (size_t)r * Tout + p;
                    for (int64_t m = 0; m < Lm; m++) dst[(size_t)m * stride] = src[m];
                }
            });
        });
    }
}

void conv1d_fast(const float* X, int64_t N, int64_t Ci, int64_t L,
                 const uint8_t* pk, const float* sc, const uint8_t* ze, int mode,
                 int64_t O, int64_t K, int64_t stride, int64_t pad_l, int64_t dil,
                 int64_t Lout, const float* bias, float* Y) {
    conv1d_fast_impl(X, N, Ci, L, pk, sc, ze, mode, O, K, stride, pad_l, dil, Lout, bias, Y,
                     nullptr, 0);
}

void conv_transpose1d_fast(const float* X, int64_t N, int64_t Ci, int64_t L,
                           const uint8_t* pk, const float* sc, const uint8_t* ze, int mode,
                           int64_t O, int64_t K, int64_t stride, int64_t pad_l, int64_t dil,
                           int64_t Tout, const float* bias, float* Y) {
    conv_transpose1d_fast_impl(X, N, Ci, L, pk, sc, ze, mode, O, K, stride, pad_l, dil, Tout, bias,
                               Y);
}

// Gather over a packed table (axis 0): out[..., :] = dequant(table[idx]).
// Body moved verbatim from vits_packed.h (native phase 2) so the
// native engine links the same definition as the ORT custom op.
void gather_packed(const uint8_t* pk, const float* sc, const uint8_t* ze, int mode,
                   int64_t rows, int64_t cols, const int64_t* idx, int64_t nidx, float* Y) {
    (void)rows;
    pool_run(nidx * cols, [&](int widx, int nt) {
        chunk(widx, nt, nidx, [&](int64_t i0, int64_t i1) {
            for (int64_t i = i0; i < i1; i++)
                dequant_row(pk, sc, ze, (int)mode, idx[i], cols, Y + (size_t)i * cols);
        });
    });
}

}  // namespace packed
