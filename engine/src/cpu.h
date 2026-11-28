// Runtime CPU feature detection + kernel tier dispatch (Stage 3 S10).
//
// Portability contract for the packed kernels:
//   - Implementations are selected at RUNTIME from detected features,
//     never from compile-time target assumptions. The scalar
//     implementation is the floor and is always present; a missing
//     feature falls back to it automatically.
//   - x86-64 desktop tier: AVX2 is the baseline; AVX-512 is a bonus
//     tier. Detection probes the instructions themselves (ruapu,
//     vendored in ruapu.h): a tier counts as usable only if a probe
//     instruction executes without faulting, which covers both OS
//     register-state support and hypervisor CPUID masking.
//   - aarch64 tiers: NEON is the armv8-a baseline; SDOT (ASIMDDP), fp16
//     arithmetic (ASIMDHP) and i8mm (HWCAP2) are detected for future
//     tiers -- on SDOT parts int8 compute stops being a slowdown and
//     becomes an optional speed path (see STAGE3.md S10 device table).
//   - Nothing in the weight-pack format, the manifests, or the graph
//     layout depends on any of this; features only choose among
//     interchangeable kernel implementations.
#pragma once

#include <cstdint>
#include <cstdio>

#if defined(__x86_64__)
#include "ruapu.h"
#endif

#if defined(__aarch64__)
#include <sys/auxv.h>
#ifndef HWCAP_ASIMD
#define HWCAP_ASIMD (1 << 1)
#endif
#ifndef HWCAP_ASIMDHP
#define HWCAP_ASIMDHP (1 << 10)
#endif
#ifndef HWCAP_ASIMDDP
#define HWCAP_ASIMDDP (1 << 20)
#endif
#ifndef HWCAP2_I8MM
#define HWCAP2_I8MM (1 << 13)
#endif
#endif

namespace cpu {

struct Features {
    bool sdot = false;    // aarch64: SDOT/UDOT (dot product)
    bool fp16 = false;    // aarch64: fp16 arithmetic
    bool i8mm = false;    // aarch64: int8 matrix multiply
    bool neon = false;    // aarch64: ASIMD baseline
    bool avx2 = false;    // x86-64: AVX2 usable (CPU + OS state)
    bool fma = false;     // x86-64: FMA3
    bool f16c = false;    // x86-64: F16C (half<->float conversion)
    bool avx512 = false;  // x86-64: AVX-512F usable (log only, never required)
    const char* arch = "unknown";
};

inline const Features& features() {
    static const Features f = [] {
        Features r;
#if defined(__aarch64__)
        r.arch = "aarch64";
        unsigned long hw = getauxval(AT_HWCAP);
        unsigned long hw2 = getauxval(AT_HWCAP2);
        r.neon = (hw & HWCAP_ASIMD) != 0;
        r.fp16 = (hw & HWCAP_ASIMDHP) != 0;
        r.sdot = (hw & HWCAP_ASIMDDP) != 0;
        r.i8mm = (hw2 & HWCAP2_I8MM) != 0;
#elif defined(__x86_64__)
        r.arch = "x86-64";
        ruapu_init();
        r.avx2 = ruapu_supports("avx2") != 0;
        r.fma = ruapu_supports("fma") != 0;
        r.f16c = ruapu_supports("f16c") != 0;
        r.avx512 = ruapu_supports("avx512f") != 0;
#endif
        return r;
    }();
    return f;
}

inline void log_features(const char* tag) {
    const Features& f = features();
    std::fprintf(stderr,
                 "[cpu] %s arch=%s neon=%d sdot=%d fp16=%d i8mm=%d avx2=%d fma=%d avx512=%d "
                 "(kernel floor: scalar; tiers are runtime-selected)\n",
                 tag, f.arch, (int)f.neon, (int)f.sdot, (int)f.fp16, (int)f.i8mm, (int)f.avx2,
                 (int)f.fma, (int)f.avx512);
}

}  // namespace cpu
