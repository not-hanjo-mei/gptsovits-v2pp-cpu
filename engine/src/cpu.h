// Runtime CPU feature detection + kernel tier dispatch.
//
// Portability contract for the packed kernels:
//   - Implementations are selected at RUNTIME from detected features,
//     never from compile-time target assumptions. The scalar
//     implementation is the floor and is always present; a missing
//     feature falls back to it automatically.
//   - x86-64 is the only target: AVX2 is the baseline; AVX-512 is a
//     bonus tier. Detection probes the instructions themselves
//     (ruapu, vendored in ruapu.h): a tier counts as usable only if
//     a probe instruction executes without faulting, which covers
//     both OS register-state support and hypervisor CPUID masking.
//   - Nothing in the weight-pack format, the manifests, or the graph
//     layout depends on any of this; features only choose among
//     interchangeable kernel implementations.
#pragma once

#include <cstdint>
#include <cstdio>

#if defined(__x86_64__)
#include "ruapu.h"
#endif

namespace cpu {

struct Features {
    bool avx2 = false;    // x86-64: AVX2 usable (CPU + OS state)
    bool fma = false;     // x86-64: FMA3
    bool f16c = false;    // x86-64: F16C (half<->float conversion)
    bool avx512 = false;  // x86-64: AVX-512F usable (bonus tier, never required)
    const char* arch = "unknown";
};

inline const Features& features() {
    static const Features f = [] {
        Features r;
#if defined(__x86_64__)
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
                 "[cpu] %s arch=%s avx2=%d fma=%d avx512=%d "
                 "(kernel floor: scalar; tiers are runtime-selected)\n",
                 tag, f.arch, (int)f.avx2, (int)f.fma, (int)f.avx512);
}

}  // namespace cpu
