cmake_minimum_required(VERSION 3.20)
project(gptsovits_v2pp_cpu C CXX)

# The engine uses GCC/Clang flags (-mavx2) and GNU-style
# __attribute__((target)) code. Refuse MSVC up front instead of
# failing later with obscure errors. On Windows, build with
# MinGW-w64 GCC.
if(MSVC)
    message(FATAL_ERROR "MSVC is not supported. On Windows, build with MinGW-w64 GCC.")
endif()

if(NOT CMAKE_BUILD_TYPE)
    set(CMAKE_BUILD_TYPE Release)  # kernels need -O3; -O0 costs 5-10x
endif()

set(CMAKE_CXX_STANDARD 17)
set(CMAKE_CXX_STANDARD_REQUIRED ON)

# Hand-written AVX2 conv tile core (x86_64 only): vits_kernels.cpp
# routes eligible chunks to it when V2PP_HAVE_ASM_TILE is set.
# V2PP_NO_ASM=1 at runtime disables it without a rebuild. This
# block must precede the add_executable calls that use the var.
# The asm core uses the System V AMD64 calling convention. The
# Windows x64 convention differs (argument registers, stack
# layout, callee-saved XMM registers), so Windows builds skip
# the asm core and use the intrinsics tile, which vits_kernels.cpp
# selects at compile time when V2PP_HAVE_ASM_TILE is unset.
if(CMAKE_SYSTEM_PROCESSOR MATCHES "x86_64|AMD64" AND NOT WIN32)
    enable_language(ASM)
    set(V2PP_ASM_SRC src/conv16_asm.S)
    add_compile_definitions(V2PP_HAVE_ASM_TILE=1)
else()
    set(V2PP_ASM_SRC "")
endif()

# std::thread needs libpthread on POSIX systems only. On Windows
# the C runtime provides it, and serve links Winsock instead.
if(WIN32)
    set(V2PP_THREAD_LIB "")
else()
    set(V2PP_THREAD_LIB pthread)
endif()

# The v2pp binary and the two gate tools are the default build.
# Everything else (micro-benchmarks, one-off probes, the per-stage
# port checks) is development tooling behind one option.
option(V2PP_BUILD_DEV_TOOLS "build benchmarks, probes and per-stage check tools" OFF)

add_executable(v2pp src/main.cpp src/g2p.cpp src/vits_kernels.cpp src/native_engine.cpp src/avx2_kernels.cpp ${V2PP_ASM_SRC} src/ruapu_impl.c)
target_link_libraries(v2pp PRIVATE ${V2PP_THREAD_LIB})
if(WIN32)
    target_link_libraries(v2pp PRIVATE ws2_32)
endif()

# The two standing correctness gates (see DESIGN.md): GPT
# teacher-forced token agreement and VITS waveform correlation,
# both on the native engine. Deliberately NOT linked against
# onnxruntime; the native engine is the only engine.
add_executable(tf_check src/tf_check.cpp src/native_engine.cpp src/vits_kernels.cpp src/avx2_kernels.cpp ${V2PP_ASM_SRC} src/ruapu_impl.c)
target_link_libraries(tf_check PRIVATE ${V2PP_THREAD_LIB})
target_include_directories(tf_check PRIVATE src)

add_executable(vits_check src/vits_check.cpp src/native_engine.cpp src/vits_kernels.cpp src/avx2_kernels.cpp ${V2PP_ASM_SRC} src/ruapu_impl.c)
target_link_libraries(vits_check PRIVATE ${V2PP_THREAD_LIB})
target_include_directories(vits_check PRIVATE src)

if(V2PP_BUILD_DEV_TOOLS)
  # GEMV tier micro-bench (packed_core.h only).
  add_executable(gemv_bench src/gemv_bench.cpp src/avx2_kernels.cpp src/ruapu_impl.c)
  target_link_libraries(gemv_bench PRIVATE ${V2PP_THREAD_LIB})
  target_include_directories(gemv_bench PRIVATE src)

  # Packed-conv tile micro-bench (vits_kernels only).
  add_executable(vits_bench src/vits_bench.cpp src/vits_kernels.cpp src/avx2_kernels.cpp ${V2PP_ASM_SRC} src/ruapu_impl.c)
  target_link_libraries(vits_bench PRIVATE ${V2PP_THREAD_LIB})
  target_include_directories(vits_bench PRIVATE src)

  # HuBERT gate for runtime reference extraction: engine output vs
  # the ORT run and the shipped refpack tensor (see
  # src/hubert_check.cpp).
  add_executable(hubert_check src/hubert_check.cpp src/native_engine.cpp src/vits_kernels.cpp src/avx2_kernels.cpp ${V2PP_ASM_SRC} src/ruapu_impl.c)
  target_link_libraries(hubert_check PRIVATE ${V2PP_THREAD_LIB})
  target_include_directories(hubert_check PRIVATE src)

  add_executable(roberta_check src/roberta_check.cpp src/native_engine.cpp src/vits_kernels.cpp src/avx2_kernels.cpp ${V2PP_ASM_SRC} src/ruapu_impl.c)
  target_link_libraries(roberta_check PRIVATE ${V2PP_THREAD_LIB})
  target_include_directories(roberta_check PRIVATE src)

  add_executable(graph_check src/graph_check.cpp src/native_engine.cpp src/vits_kernels.cpp src/avx2_kernels.cpp ${V2PP_ASM_SRC} src/ruapu_impl.c)
  target_link_libraries(graph_check PRIVATE ${V2PP_THREAD_LIB})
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
  target_link_libraries(refextract_check PRIVATE ${V2PP_THREAD_LIB})
  target_include_directories(refextract_check PRIVATE src)

  # Compile-only probe for surveying new graphs (reference
  # extraction models) against the engine's op coverage.
  add_executable(plan_probe src/plan_probe.cpp src/native_engine.cpp src/vits_kernels.cpp src/avx2_kernels.cpp ${V2PP_ASM_SRC} src/ruapu_impl.c)
  target_link_libraries(plan_probe PRIVATE ${V2PP_THREAD_LIB})
  target_include_directories(plan_probe PRIVATE src)

  # Streaming validation: chunked VITS slicing vs one-shot on the
  # noiseless fp32 graph (see src/vits_slice_check.cpp).
  add_executable(vits_slice_check src/vits_slice_check.cpp src/native_engine.cpp src/vits_kernels.cpp src/avx2_kernels.cpp ${V2PP_ASM_SRC} src/ruapu_impl.c)
  target_link_libraries(vits_slice_check PRIVATE ${V2PP_THREAD_LIB})
  target_include_directories(vits_slice_check PRIVATE src)

  add_executable(test_softclip src/test_softclip.cpp)
endif()

# The AVX2 kernel TU is the only file compiled for the AVX2+FMA
# baseline; everything else stays generic so the scalar fallback paths
# keep their exact numerics (the packed gates depend on them).
if(CMAKE_SYSTEM_PROCESSOR MATCHES "x86_64|AMD64")
    set_source_files_properties(src/avx2_kernels.cpp PROPERTIES COMPILE_OPTIONS "-mavx2;-mfma;-mf16c")
endif()
