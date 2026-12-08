cmake_minimum_required(VERSION 3.18)
project(diffusion.gguf VERSION 0.1.0 LANGUAGES C CXX)

set(CMAKE_CXX_STANDARD 17)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
set(CMAKE_EXPORT_COMPILE_COMMANDS ON)

list(APPEND CMAKE_MODULE_PATH "${CMAKE_CURRENT_SOURCE_DIR}/cmake/")

set(CMAKE_RUNTIME_OUTPUT_DIRECTORY ${CMAKE_BINARY_DIR}/bin)
set(CMAKE_LIBRARY_OUTPUT_DIRECTORY ${CMAKE_BINARY_DIR}/bin)

if (WIN32)
    add_compile_definitions(_CRT_SECURE_NO_WARNINGS)
endif()

if (MSVC)
    add_compile_options("$<$<COMPILE_LANGUAGE:C,CXX>:/utf-8>" "$<$<COMPILE_LANGUAGE:C,CXX>:/bigobj>")
endif()

if (MINGW)
    set(BUILD_SHARED_LIBS_DEFAULT OFF)
else()
    set(BUILD_SHARED_LIBS_DEFAULT ON)
endif()
option(BUILD_SHARED_LIBS "build shared libraries" ${BUILD_SHARED_LIBS_DEFAULT})

# llama.cpp options
option(LLAMA_ALL_WARNINGS           "llama: enable all compiler warnings"                   ON)
option(LLAMA_ALL_WARNINGS_3RD_PARTY "llama: enable all compiler warnings in 3rd party libs" OFF)
option(LLAMA_FATAL_WARNINGS         "llama: enable -Werror flag"                            OFF)
option(LLAMA_SANITIZE_THREAD        "llama: enable thread sanitizer"                        OFF)
option(LLAMA_SANITIZE_ADDRESS       "llama: enable address sanitizer"                       OFF)
option(LLAMA_SANITIZE_UNDEFINED     "llama: enable undefined sanitizer"                     OFF)
option(LLAMA_OPENSSL                "llama: use openssl to support HTTPS"                   ON)
option(LLAMA_LLGUIDANCE             "llama-common: include LLGuidance library"              OFF)
set(LLAMA_BUILD_COMMON ON CACHE BOOL "Build common utils" FORCE)

option(DIFFUSION_PARITY_BUILD "Disable sgemm / BLAS optimizations for exact bit parity testing" OFF)
if (DIFFUSION_PARITY_BUILD)
    set(GGML_LLAMAFILE OFF CACHE BOOL "Disable llamafile sgemm" FORCE)
    set(GGML_BLAS OFF CACHE BOOL "Disable BLAS" FORCE)
endif()

include(${CMAKE_CURRENT_SOURCE_DIR}/cmake/build-info.cmake)
include(${CMAKE_CURRENT_SOURCE_DIR}/cmake/common.cmake)
include(${CMAKE_CURRENT_SOURCE_DIR}/cmake/license.cmake)

set(LLAMA_BUILD_NUMBER ${BUILD_NUMBER})
set(LLAMA_BUILD_COMMIT ${BUILD_COMMIT})
set(LLAMA_INSTALL_VERSION 0.0.${LLAMA_BUILD_NUMBER})
set(GGML_ALL_WARNINGS   ${LLAMA_ALL_WARNINGS})
set(GGML_FATAL_WARNINGS ${LLAMA_FATAL_WARNINGS})
if (NOT DEFINED GGML_LLAMAFILE)
    set(GGML_LLAMAFILE_DEFAULT ON)
endif()
if (NOT DEFINED GGML_CUDA_GRAPHS)
    set(GGML_CUDA_GRAPHS_DEFAULT ON)
endif()
if (NOT DEFINED GGML_CUDA_COMPRESSION_MODE)
    set(GGML_CUDA_COMPRESSION_MODE "balance" CACHE STRING "ggml: cuda link binary compression mode (CUDA 13 zstd)")
endif()

set(GGML_BUILD_NUMBER ${LLAMA_BUILD_NUMBER})
set(GGML_BUILD_COMMIT ${LLAMA_BUILD_COMMIT})
add_subdirectory(ggml)
add_subdirectory(src)
add_subdirectory(common)
add_subdirectory(vendor/cpp-httplib)

# Core library
add_library(diffusion_core STATIC
    src/utf8.cpp
    src/init_guess.cpp
    src/context_trie.cpp
    src/engine.cpp
    src/scheduler_diffusion.cpp
    src/common/diffusion_flags.cpp
    src/mtmd/clip_vision.cpp
    src/mtmd/mtmd_adapter.cpp
    src/spec/diffusion_speculator.cpp
    src/spec/suffix_automaton.cpp
    src/llama/backend_llama.cpp
    src/llama/tokenizer_llama.cpp
    src/llama/sampler_llama.cpp
    src/llama/chat_llama.cpp
    src/llama/dist_positional.cpp
    src/os/os_tuning.cpp
    src/os/system_tuner.cpp
    src/kernels/reduce_logits_cpu.cpp
    src/kernels/spec_verify_cpu.cpp
    src/kernels/diff_device_cpu.cpp
)

if (GGML_CUDA)
    enable_language(CUDA)
    target_sources(diffusion_core PRIVATE 
        src/kernels/reduce_logits_cuda.cu
        src/kernels/spec_verify_cuda.cu
        src/kernels/spec_feature_gather_cuda.cu
        src/kernels/diff_device.cu
        src/kernels/diff_graph_loop.cu
        src/os/system_tuner_cuda.cu
    )
    target_compile_definitions(diffusion_core PUBLIC DIFFUSION_USE_CUDA DIFFUSION_CUDA13_ONLY)
endif()

target_include_directories(diffusion_core PUBLIC
    ${CMAKE_CURRENT_SOURCE_DIR}/include
    ${CMAKE_CURRENT_SOURCE_DIR}/src
    ${CMAKE_CURRENT_SOURCE_DIR}/ggml/include
    ${CMAKE_CURRENT_SOURCE_DIR}/common
    ${CMAKE_CURRENT_SOURCE_DIR}/vendor
)

target_link_libraries(diffusion_core PUBLIC
    llama
    llama-common
    ggml
)
if (WIN32)
    target_link_libraries(diffusion_core PUBLIC winmm)
endif()

# CLI executable
add_executable(diffusion-cli
    tools/cli/main.cpp
    tools/cli/args.cpp
    tools/cli/render_final.cpp
    tools/cli/render_live.cpp
    tools/cli/render_progress.cpp
    tools/cli/repl.cpp
)
target_link_libraries(diffusion-cli PRIVATE diffusion_core)


# Server executable
add_executable(diffusion-server
    tools/server/main.cpp
)
target_link_libraries(diffusion-server PRIVATE diffusion_core cpp-httplib)
if (WIN32)
    target_link_libraries(diffusion-server PRIVATE ws2_32)
endif()


enable_testing()
add_subdirectory(tests)
