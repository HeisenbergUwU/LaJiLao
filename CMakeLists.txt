cmake_minimum_required(VERSION 3.24)

# Prefer the CUDA toolkit under /usr/local/cuda when present (matches this
# machine's driver/toolkit pairing); otherwise fall back to CMAKE_CUDA_COMPILER
# or PATH discovery.
if(NOT DEFINED CMAKE_CUDA_COMPILER AND EXISTS "/usr/local/cuda/bin/nvcc")
  set(CMAKE_CUDA_COMPILER "/usr/local/cuda/bin/nvcc")
endif()

project(lajilao
  VERSION 0.1.0
  DESCRIPTION "Local LLM inference engine for dual RTX 2080 Ti (sm_75)"
  LANGUAGES CXX CUDA
)

# ---------------------------------------------------------------------------
# Global build settings
# ---------------------------------------------------------------------------
set(CMAKE_CXX_STANDARD 17)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
set(CMAKE_CXX_EXTENSIONS OFF)
set(CMAKE_CUDA_STANDARD 17)
set(CMAKE_CUDA_STANDARD_REQUIRED ON)
set(CMAKE_CUDA_EXTENSIONS OFF)

# Turing sm_75 is a hard target constraint (see AGENTS.md).
set(CMAKE_CUDA_ARCHITECTURES 75)
set(CMAKE_RUNTIME_OUTPUT_DIRECTORY "${CMAKE_BINARY_DIR}/bin")
set(CMAKE_EXPORT_COMPILE_COMMANDS ON)

include(CTest)

find_package(CUDAToolkit REQUIRED)
find_package(Threads REQUIRED)

# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------
function(lajilao_enable_warnings target)
  target_compile_options(${target} PRIVATE
    $<$<COMPILE_LANGUAGE:CXX>:-Wall -Wextra -Wpedantic>
    $<$<COMPILE_LANGUAGE:CUDA>:--expt-relaxed-constexpr>
  )
endfunction()

function(lajilao_add_library target)
  add_library(${target} STATIC ${ARGN})
  lajilao_enable_warnings(${target})
endfunction()

function(lajilao_add_program target)
  add_executable(${target} ${ARGN})
  lajilao_enable_warnings(${target})
endfunction()

# lajilao_add_unit_test(<ctest name> <target> <source> [link libraries...])
function(lajilao_add_unit_test test_name target source)
  add_executable(${target} "${source}")
  target_link_libraries(${target} PRIVATE ${ARGN})
  lajilao_enable_warnings(${target})
  add_test(NAME "${test_name}" COMMAND "${target}")
endfunction()

# ---------------------------------------------------------------------------
# Vendored header-only third-party libraries
# ---------------------------------------------------------------------------
add_library(nlohmann_json INTERFACE)
target_include_directories(nlohmann_json INTERFACE "${CMAKE_CURRENT_SOURCE_DIR}/third_party")
target_compile_features(nlohmann_json INTERFACE cxx_std_17)
add_library(nlohmann_json::nlohmann_json ALIAS nlohmann_json)

# ---------------------------------------------------------------------------
# Core libraries
# ---------------------------------------------------------------------------
lajilao_add_library(lajilao_model
  src/core/gguf.cpp
)
target_include_directories(lajilao_model PUBLIC "${CMAKE_CURRENT_SOURCE_DIR}/include")

lajilao_add_library(lajilao_core
  src/core/device.cpp
  src/core/mmap_file.cpp
  src/core/tokenizer.cpp
)
target_include_directories(lajilao_core PUBLIC "${CMAKE_CURRENT_SOURCE_DIR}/include")
target_link_libraries(lajilao_core PUBLIC lajilao_model CUDA::cudart)

# Main model library: optimized Glimmer 1.5 (sm_75). The baseline lives in
# playground/glimmer_1_5_baseline and is not part of the root build.
lajilao_add_library(lajilao_glimmer
  src/models/glimmer_1_5/glimmer_model.cpp
  src/models/glimmer_1_5/glimmer_forward_ops.cpp
  src/models/glimmer_1_5/glimmer_dflash.cpp
  src/models/glimmer_1_5/glimmer_dflash_io.cpp
  src/kernels/glimmer_1_5/glimmer_ops.cu
  src/kernels/glimmer_1_5/glimmer_gemm.cu
  src/kernels/glimmer_1_5/glimmer_attention.cu
  src/kernels/glimmer_1_5/glimmer_dflash.cu
  src/kernels/glimmer_1_5/glimmer_kquant.cu
)
target_include_directories(lajilao_glimmer PUBLIC "${CMAKE_CURRENT_SOURCE_DIR}/include")
target_link_libraries(lajilao_glimmer PUBLIC
  lajilao_core
  lajilao_model
  CUDA::cublas
  CUDA::cudart
)

# Qwen4-35B-A3B (qwen4exp GGUF) backend for sm_75.
lajilao_add_library(lajilao_qwen4
  src/models/qwen4/qwen4_model.cpp
  src/models/qwen4/qwen4_forward_ops.cpp
  src/models/qwen4/qwen4_mtp.cpp
  src/kernels/qwen4/qwen4_hc.cu
  src/kernels/qwen4/qwen4_norm.cu
  src/kernels/qwen4/qwen4_quant.cu
  src/kernels/qwen4/qwen4_gemv.cu
  src/kernels/qwen4/qwen4_gemm.cu
  src/kernels/qwen4/qwen4_router.cu
  src/kernels/qwen4/qwen4_moe.cu
  src/kernels/qwen4/qwen4_moe_batch.cu
  src/kernels/qwen4/qwen4_gdn.cu
  src/kernels/qwen4/qwen4_ple.cu
  src/kernels/qwen4/qwen4_attention.cu
  src/kernels/qwen4/qwen4_qsa_indexer.cu
  src/kernels/qwen4/qwen4_misc.cu
  src/kernels/qwen4/qwen4_mtp.cu
  src/kernels/qwen4/qwen4_kquant.cu
)
target_include_directories(lajilao_qwen4 PUBLIC "${CMAKE_CURRENT_SOURCE_DIR}/include")
target_link_libraries(lajilao_qwen4 PUBLIC
  lajilao_core
  lajilao_model
  CUDA::cudart
  Threads::Threads
)

# MiniCPM-o 5.5 Thinker (qwen35moe GGUF) backend for sm_75.
lajilao_add_library(lajilao_minicpm_o
  src/models/minicpm_o/minicpm_o_model.cpp
  src/models/minicpm_o/minicpm_o_tp.cpp
  src/models/minicpm_o/minicpm_o_duplex.cpp
  src/models/minicpm_o/minicpm_o_talker.cpp
  src/models/minicpm_o/minicpm_o_audio.cpp
  src/models/minicpm_o/minicpm_o_token2wav.cpp
  src/kernels/minicpm_o/minicpm_o_misc.cu
  src/kernels/minicpm_o/minicpm_o_gdn.cu
  src/kernels/minicpm_o/minicpm_o_attention.cu
  src/kernels/minicpm_o/minicpm_o_gemv.cu
  src/kernels/minicpm_o/minicpm_o_moe.cu
  src/kernels/minicpm_o/minicpm_o_talker.cu
  src/kernels/minicpm_o/minicpm_o_audio.cu
  src/kernels/minicpm_o/minicpm_o_t2w.cu
  src/kernels/minicpm_o/minicpm_o_kquant.cu
  src/kernels/minicpm_o/minicpm_o_quant.cu
  src/kernels/minicpm_o/minicpm_o_argmax.cu
  src/kernels/minicpm_o/minicpm_o_gdn_ops.cu
  src/kernels/minicpm_o/minicpm_o_moe_ops.cu
  src/kernels/minicpm_o/minicpm_o_router.cu
)
target_include_directories(lajilao_minicpm_o PUBLIC "${CMAKE_CURRENT_SOURCE_DIR}/include")
target_link_libraries(lajilao_minicpm_o PUBLIC
  lajilao_core
  lajilao_model
  CUDA::cudart
  CUDA::cublas
  Threads::Threads
)

# NVIDIA Nemotron-Labs Cascade-3-30B-A3B (nemotron_h_moe GGUF) backend.
lajilao_add_library(lajilao_cascade3
  src/models/cascade3/cascade3_model.cpp
  src/kernels/cascade3/cascade3_gemv.cu
  src/kernels/cascade3/cascade3_misc.cu
  src/kernels/cascade3/cascade3_mamba.cu
  src/kernels/cascade3/cascade3_attention.cu
  src/kernels/cascade3/cascade3_moe.cu
  src/kernels/cascade3/cascade3_prefill.cu
  src/kernels/cascade3/cascade3_packed.cu
  src/kernels/cascade3/cascade3_tp.cu
  src/kernels/cascade3/cascade3_kquant.cu
  src/kernels/cascade3/cascade3_ops.cu
  src/kernels/cascade3/cascade3_gqa_attention.cu
)
target_include_directories(lajilao_cascade3 PUBLIC "${CMAKE_CURRENT_SOURCE_DIR}/include")
target_link_libraries(lajilao_cascade3 PUBLIC
  lajilao_core
  lajilao_model
  CUDA::cudart
  CUDA::cublas
)

# ---------------------------------------------------------------------------
# Server libraries
# ---------------------------------------------------------------------------
lajilao_add_library(lajilao_http
  src/server/http.cpp
)
target_include_directories(lajilao_http PUBLIC "${CMAKE_CURRENT_SOURCE_DIR}/include")
target_link_libraries(lajilao_http PUBLIC Threads::Threads nlohmann_json::nlohmann_json)

lajilao_add_library(lajilao_openai
  src/server/openai.cpp
)
target_include_directories(lajilao_openai PUBLIC "${CMAKE_CURRENT_SOURCE_DIR}/include")
target_link_libraries(lajilao_openai PUBLIC nlohmann_json::nlohmann_json)

lajilao_add_library(lajilao_model_config
  src/server/model_config.cpp
)
target_include_directories(lajilao_model_config PUBLIC "${CMAKE_CURRENT_SOURCE_DIR}/include")
target_link_libraries(lajilao_model_config PUBLIC nlohmann_json::nlohmann_json)

lajilao_add_library(lajilao_chat_template
  src/server/chat_template.cpp
)
target_include_directories(lajilao_chat_template PUBLIC "${CMAKE_CURRENT_SOURCE_DIR}/include")
target_link_libraries(lajilao_chat_template PUBLIC lajilao_model nlohmann_json::nlohmann_json)

# ---------------------------------------------------------------------------
# Programs
# ---------------------------------------------------------------------------
lajilao_add_program(lajilao-gguf
  tools/gguf_inspect.cpp
)
target_link_libraries(lajilao-gguf PRIVATE lajilao_model)

lajilao_add_program(lajilao
  src/app/main_cli.cpp
  src/app/glimmer_cli.cpp
  src/app/qwen4_cli.cpp
  src/app/minicpm_o_cli.cpp
  src/app/cascade3_cli.cpp
)
target_link_libraries(lajilao PRIVATE lajilao_qwen4 lajilao_glimmer lajilao_minicpm_o lajilao_cascade3)

lajilao_add_program(lajilao-cascade3
  src/app/cascade3_main.cpp
  src/app/cascade3_cli.cpp
)
target_link_libraries(lajilao-cascade3 PRIVATE lajilao_cascade3)

lajilao_add_program(lajilao-minicpm-o
  src/app/minicpm_o_main.cpp
  src/app/minicpm_o_cli.cpp
)
target_link_libraries(lajilao-minicpm-o PRIVATE lajilao_minicpm_o)

lajilao_add_program(lajilao-minicpm-o-duplex
  src/app/minicpm_o_duplex_main.cpp
  src/app/minicpm_o_duplex_cli.cpp
)
target_link_libraries(lajilao-minicpm-o-duplex PRIVATE lajilao_minicpm_o)

lajilao_add_unit_test(minicpm_o_kernels lajilao_minicpm_o_kernels_test
  tests/minicpm_o_kernels_test.cpp lajilao_minicpm_o)
lajilao_add_unit_test(minicpm_o_model lajilao_minicpm_o_test
  tests/minicpm_o_test.cpp lajilao_minicpm_o lajilao_core)
lajilao_add_unit_test(minicpm_o_talker lajilao_minicpm_o_talker_test
  tests/minicpm_o_talker_test.cpp lajilao_minicpm_o lajilao_core)

lajilao_add_unit_test(cascade3_kernels lajilao_cascade3_kernels_test
  tests/cascade3_kernels_test.cpp lajilao_cascade3)
lajilao_add_unit_test(cascade3_model lajilao_cascade3_test
  tests/cascade3_test.cpp lajilao_cascade3 lajilao_core)

lajilao_add_program(lajilao-qwen4
  src/app/qwen4_main.cpp
  src/app/qwen4_cli.cpp
)
target_link_libraries(lajilao-qwen4 PRIVATE lajilao_qwen4)

lajilao_add_program(lajilao-tokenizer-bench
  tests/tokenizer_bench.cpp
)
target_link_libraries(lajilao-tokenizer-bench PRIVATE lajilao_core)

# Embed web/index.html into a generated header for lajilao-server.
set(LAJILAO_WEB_INDEX "${CMAKE_CURRENT_SOURCE_DIR}/web/index.html")
set(LAJILAO_WEB_HEADER "${CMAKE_CURRENT_BINARY_DIR}/generated/web_index_html.hpp")
add_custom_command(
  OUTPUT "${LAJILAO_WEB_HEADER}"
  COMMAND "${CMAKE_COMMAND}"
          "-DINPUT=${LAJILAO_WEB_INDEX}"
          "-DOUTPUT=${LAJILAO_WEB_HEADER}"
          -P "${CMAKE_CURRENT_SOURCE_DIR}/cmake/embed_web_assets.cmake"
  DEPENDS
    "${LAJILAO_WEB_INDEX}"
    "${CMAKE_CURRENT_SOURCE_DIR}/cmake/embed_web_assets.cmake"
  COMMENT "Embedding web/index.html"
  VERBATIM
)
set(LAJILAO_LOGO_PNG "${CMAKE_CURRENT_SOURCE_DIR}/web/logo.png")
set(LAJILAO_FAVICON_PNG "${CMAKE_CURRENT_SOURCE_DIR}/web/favicon.png")
set(LAJILAO_LOGO_HEADER "${CMAKE_CURRENT_BINARY_DIR}/generated/logo_png.hpp")
add_custom_command(
  OUTPUT "${LAJILAO_LOGO_HEADER}"
  COMMAND "${CMAKE_COMMAND}"
          "-DLOGO_INPUT=${LAJILAO_LOGO_PNG}"
          "-DFAVICON_INPUT=${LAJILAO_FAVICON_PNG}"
          "-DOUTPUT=${LAJILAO_LOGO_HEADER}"
          -P "${CMAKE_CURRENT_SOURCE_DIR}/cmake/embed_logo_assets.cmake"
  DEPENDS
    "${LAJILAO_LOGO_PNG}"
    "${LAJILAO_FAVICON_PNG}"
    "${CMAKE_CURRENT_SOURCE_DIR}/cmake/embed_logo_assets.cmake"
  COMMENT "Embedding logo assets"
  VERBATIM
)
add_custom_target(lajilao_web_assets DEPENDS "${LAJILAO_WEB_HEADER}" "${LAJILAO_LOGO_HEADER}")

lajilao_add_program(lajilao-server
  src/server/main.cpp
  src/server/inference_service.cpp
  src/server/monitor.cpp
  src/server/system_monitor.cpp
  src/server/gpu_control.cpp
  src/server/web_assets.cpp
  src/server/logo_assets.cpp
)
add_dependencies(lajilao-server lajilao_web_assets)
target_include_directories(lajilao-server PRIVATE
  "${CMAKE_CURRENT_BINARY_DIR}/generated"
)
target_link_libraries(lajilao-server PRIVATE
  lajilao_qwen4
  lajilao_glimmer
  lajilao_minicpm_o
  lajilao_cascade3
  lajilao_http
  lajilao_model_config
  lajilao_openai
  lajilao_chat_template
  Threads::Threads
  ${CMAKE_DL_LIBS}
)

# ---------------------------------------------------------------------------
# Tests (disable with -DBUILD_TESTING=OFF)
# ---------------------------------------------------------------------------
if(BUILD_TESTING)
  lajilao_add_unit_test(gguf_test lajilao_gguf_test tests/gguf_test.cpp
    lajilao_model
  )

  lajilao_add_unit_test(glimmer_test lajilao_glimmer_test tests/glimmer_test.cpp
    lajilao_glimmer
  )

  lajilao_add_unit_test(kv_int8_test lajilao_kv_int8_test tests/kv_int8_test.cpp
    lajilao_glimmer
  )

  lajilao_add_unit_test(glimmer_int8_test lajilao_glimmer_int8_test
    tests/glimmer_int8_test.cpp
    lajilao_glimmer
  )

  lajilao_add_unit_test(tokenizer_test lajilao_tokenizer_test tests/tokenizer_test.cpp
    lajilao_core
    Threads::Threads
  )

  lajilao_add_unit_test(http_test lajilao_http_test tests/http_test.cpp
    lajilao_http
  )

  lajilao_add_unit_test(qwen4_test lajilao_qwen4_test tests/qwen4_test.cpp
    lajilao_qwen4
  )

  lajilao_add_unit_test(qwen4_host_dequant_test lajilao_qwen4_host_dequant_test
    tests/qwen4_host_dequant_test.cpp
  )
  target_include_directories(lajilao_qwen4_host_dequant_test PRIVATE
    "${CMAKE_CURRENT_SOURCE_DIR}/include"
  )

  lajilao_add_unit_test(chat_template_test lajilao_chat_template_test
    tests/chat_template_test.cpp
    lajilao_chat_template
  )

  lajilao_add_unit_test(server_test lajilao_server_test tests/server_test.cpp
    lajilao_model_config
    lajilao_openai
    Threads::Threads
  )
  target_sources(lajilao_server_test PRIVATE src/server/monitor.cpp src/server/gpu_control.cpp)
endif()
