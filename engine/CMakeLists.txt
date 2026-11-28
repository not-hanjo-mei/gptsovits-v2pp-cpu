cmake_minimum_required(VERSION 3.20)
project(gptsovits_v2pp_cpu C CXX)
if(NOT CMAKE_BUILD_TYPE)
    set(CMAKE_BUILD_TYPE Release)  # stage 3: kernels need -O3; -O0 cost 5-10x
endif()

set(CMAKE_CXX_STANDARD 17)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
if(NOT CMAKE_BUILD_TYPE)
  set(CMAKE_BUILD_TYPE Release)
endif()

# The host and the native check tools never depend on
# onnxruntime: the native engine is the only engine. The ORT
# comparison check tools below (tf_check, vits_check, kbench) link
# the vendored onnxruntime under engine/ort and build only when
# asked for; they exist as numeric references for the native gates.
option(V2PP_BUILD_ORT_CHECKS "build ORT comparison check tools (requires engine/ort)" OFF)
if(V2PP_BUILD_ORT_CHECKS)
  set(ORT_DIR ${CMAKE_CURRENT_SOURCE_DIR}/ort)
  add_library(onnxruntime SHARED IMPORTED)
  set_target_properties(onnxruntime PROPERTIES
    IMPORTED_LOCATION ${ORT_DIR}/lib/libonnxruntime.so
    INTERFACE_INCLUDE_DIRECTORIES ${ORT_DIR}/include)
endif()

# Hand-written AVX2 conv tile core (x86_64 only): vits_kernels.cpp
# routes eligible chunks to it when V2PP_HAVE_ASM_TILE is set.
# V2PP_NO_ASM=1 at runtime disables it without a rebuild. This
# block must precede the add_executable calls that use the var.
if(CMAKE_SYSTEM_PROCESSOR MATCHES "x86_64|AMD64")
    enable_language(ASM)
    set(V2PP_ASM_SRC src/conv16_asm.S)
    add_compile_definitions(V2PP_HAVE_ASM_TILE=1)
else()
    set(V2PP_ASM_SRC "")
endif()

add_executable(tts_host src/main.cpp src/g2p.cpp src/vits_kernels.cpp src/native_engine.cpp src/avx2_kernels.cpp ${V2PP_ASM_SRC} src/ruapu_impl.c)
if(NOT ANDROID)
  # bionic has pthread inside libc; there is no separate -lpthread.
  target_link_libraries(tts_host PRIVATE pthread)
endif()

if(V2PP_BUILD_ORT_CHECKS)
  add_executable(tf_check src/tf_check.cpp src/avx2_kernels.cpp src/ruapu_impl.c)
  target_link_libraries(tf_check PRIVATE onnxruntime)

  add_executable(vits_check src/vits_check.cpp src/vits_kernels.cpp src/avx2_kernels.cpp ${V2PP_ASM_SRC} src/ruapu_impl.c)
  target_link_libraries(vits_check PRIVATE onnxruntime)

  add_executable(kbench src/kbench.cpp src/avx2_kernels.cpp src/ruapu_impl.c)
  target_link_libraries(kbench PRIVATE onnxruntime pthread)
endif()

# GEMV tier micro-bench (packed_core.h only, no ORT): builds for the
# NDK target too, unlike kbench whose ORT import is x86-only.
add_executable(gemv_bench src/gemv_bench.cpp src/avx2_kernels.cpp src/ruapu_impl.c)
if(NOT ANDROID)
  target_link_libraries(gemv_bench PRIVATE pthread)
endif()
target_include_directories(gemv_bench PRIVATE src)

# Packed-conv tile micro-bench (vits_kernels only, no ORT).
add_executable(vits_bench src/vits_bench.cpp src/vits_kernels.cpp src/avx2_kernels.cpp ${V2PP_ASM_SRC} src/ruapu_impl.c)
if(NOT ANDROID)
  target_link_libraries(vits_bench PRIVATE pthread)
endif()
target_include_directories(vits_bench PRIVATE src)

# Native engine: GPT-side replacement, phase 1.
# Deliberately NOT linked against onnxruntime -- the point of the
# exercise. Parallel existence only; shipping defaults unchanged.
# Phase 2: vits_kernels.cpp joins for the packed conv kernels; its
# declarations moved to the native vits_kernels.h, so still no ORT
# headers or library in these binaries (verify with ldd).
add_executable(tf_check_free src/tf_check_free.cpp src/native_engine.cpp src/vits_kernels.cpp src/avx2_kernels.cpp ${V2PP_ASM_SRC} src/ruapu_impl.c)
target_link_libraries(tf_check_free PRIVATE pthread)
target_include_directories(tf_check_free PRIVATE src)

# Native vits validation (phase 2): vits_check's protocol on the
# native engine. Also deliberately native; cross-checks against the ORT path
# through vits_check --dump files.
add_executable(vits_check_free src/vits_check_free.cpp src/native_engine.cpp src/vits_kernels.cpp src/avx2_kernels.cpp ${V2PP_ASM_SRC} src/ruapu_impl.c)
target_link_libraries(vits_check_free PRIVATE pthread)
target_include_directories(vits_check_free PRIVATE src)

# HuBERT gate for runtime reference extraction: engine output vs
# the ORT run and the shipped refpack tensor (see
# src/hubert_check.cpp).
add_executable(hubert_check src/hubert_check.cpp src/native_engine.cpp src/vits_kernels.cpp src/avx2_kernels.cpp ${V2PP_ASM_SRC} src/ruapu_impl.c)
target_link_libraries(hubert_check PRIVATE pthread)
target_include_directories(hubert_check PRIVATE src)

add_executable(roberta_check src/roberta_check.cpp src/native_engine.cpp src/vits_kernels.cpp src/avx2_kernels.cpp ${V2PP_ASM_SRC} src/ruapu_impl.c)
target_link_libraries(roberta_check PRIVATE pthread)
target_include_directories(roberta_check PRIVATE src)

add_executable(graph_check src/graph_check.cpp src/native_engine.cpp src/vits_kernels.cpp src/avx2_kernels.cpp ${V2PP_ASM_SRC} src/ruapu_impl.c)
target_link_libraries(graph_check PRIVATE pthread)
target_include_directories(graph_check PRIVATE src)

# Reference-audio preparation check (WAV decode + resample vs
# Genie's ReferenceAudio arrays); header-only, no engine link.
add_executable(resample_check src/resample_check.cpp)
target_include_directories(resample_check PRIVATE src)

# WordPiece tokenizer check vs the tokenizers library.
add_executable(tokenizer_check src/tokenizer_check.cpp)
target_include_directories(tokenizer_check PRIVATE src)

# g2pM port check vs the original g2pM oracle.
add_executable(g2pm_check src/g2pm_check.cpp)
target_include_directories(g2pm_check PRIVATE src)

# jieba port check vs jieba_fast oracles.
add_executable(jieba_check src/jieba_check.cpp)
target_include_directories(jieba_check PRIVATE src)

# pypinyin subset check vs pypinyin oracles.
add_executable(pypinyin_check src/pypinyin_check.cpp)
target_include_directories(pypinyin_check PRIVATE src)

# Assembled Chinese G2P check vs the Genie g2p oracle.
add_executable(chn_g2p_check src/chn_g2p_check.cpp)
target_include_directories(chn_g2p_check PRIVATE src)
add_executable(eng_g2p_check src/eng_g2p_check.cpp)
target_include_directories(eng_g2p_check PRIVATE src)

# Runtime reference extraction check vs an offline pack.
add_executable(refextract_check src/refextract_check.cpp src/native_engine.cpp src/vits_kernels.cpp src/avx2_kernels.cpp ${V2PP_ASM_SRC} src/ruapu_impl.c)
target_link_libraries(refextract_check PRIVATE pthread)
target_include_directories(refextract_check PRIVATE src)

# Compile-only probe for surveying new graphs (reference
# extraction models) against the engine's op coverage.
add_executable(plan_probe src/plan_probe.cpp src/native_engine.cpp src/vits_kernels.cpp src/avx2_kernels.cpp ${V2PP_ASM_SRC} src/ruapu_impl.c)
target_link_libraries(plan_probe PRIVATE pthread)
target_include_directories(plan_probe PRIVATE src)

# Streaming validation: chunked VITS slicing vs one-shot on the
# noiseless fp32 graph (see src/vits_slice_check.cpp).
add_executable(vits_slice_check src/vits_slice_check.cpp src/native_engine.cpp src/vits_kernels.cpp src/avx2_kernels.cpp ${V2PP_ASM_SRC} src/ruapu_impl.c)
target_link_libraries(vits_slice_check PRIVATE pthread)
target_include_directories(vits_slice_check PRIVATE src)

add_executable(test_softclip src/test_softclip.cpp)
if(V2PP_BUILD_ORT_CHECKS)
  set_target_properties(tf_check PROPERTIES
    BUILD_RPATH ${ORT_DIR}/lib
    INSTALL_RPATH ${ORT_DIR}/lib)
endif()

# M2: the AVX2 kernel TU is the only file compiled for the AVX2+FMA
# baseline; everything else stays generic so the scalar fallback paths
# keep their exact numerics (the packed gates depend on them).
if(CMAKE_SYSTEM_PROCESSOR MATCHES "x86_64|AMD64")
    set_source_files_properties(src/avx2_kernels.cpp PROPERTIES COMPILE_OPTIONS "-mavx2;-mfma;-mf16c")
endif()


