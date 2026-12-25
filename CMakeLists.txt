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
  src/models/glimmer_1_5/glimmer_dflash.cpp
  src/models/glimmer_1_5/glimmer_dflash_io.cpp
  src/kernels/glimmer_1_5/glimmer_ops.cu
  src/kernels/glimmer_1_5/glimmer_gemm.cu
  src/kernels/glimmer_1_5/glimmer_attention.cu
  src/kernels/glimmer_1_5/glimmer_dflash.cu
)
target_include_directories(lajilao_glimmer PUBLIC "${CMAKE_CURRENT_SOURCE_DIR}/include")
target_include_directories(lajilao_glimmer PRIVATE
  "${CMAKE_CURRENT_SOURCE_DIR}/src/models/glimmer_1_5"
  "${CMAKE_CURRENT_SOURCE_DIR}/src/kernels/glimmer_1_5"
)
target_link_libraries(lajilao_glimmer PUBLIC
  lajilao_core
  lajilao_model
  CUDA::cublas
  CUDA::cudart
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

# ---------------------------------------------------------------------------
# Programs
# ---------------------------------------------------------------------------
lajilao_add_program(lajilao-gguf
  tools/gguf_inspect.cpp
)
target_link_libraries(lajilao-gguf PRIVATE lajilao_model)

lajilao_add_program(lajilao
  src/app/glimmer_cli.cpp
)
target_link_libraries(lajilao PRIVATE lajilao_glimmer)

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
add_custom_target(lajilao_web_assets DEPENDS "${LAJILAO_WEB_HEADER}")

lajilao_add_program(lajilao-server
  src/server/main.cpp
  src/server/inference_service.cpp
  src/server/monitor.cpp
  src/server/system_monitor.cpp
  src/server/web_assets.cpp
  src/server/logo_assets.cpp
)
add_dependencies(lajilao-server lajilao_web_assets)
target_include_directories(lajilao-server PRIVATE
  "${CMAKE_CURRENT_SOURCE_DIR}/src/server"
  "${CMAKE_CURRENT_BINARY_DIR}/generated"
)
target_link_libraries(lajilao-server PRIVATE
  lajilao_glimmer
  lajilao_http
  lajilao_model_config
  lajilao_openai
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
  target_include_directories(lajilao_kv_int8_test PRIVATE
    "${CMAKE_CURRENT_SOURCE_DIR}/src/models/glimmer_1_5"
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

  lajilao_add_unit_test(server_test lajilao_server_test tests/server_test.cpp
    lajilao_model_config
    lajilao_openai
    Threads::Threads
  )
  target_include_directories(lajilao_server_test PRIVATE
    "${CMAKE_CURRENT_SOURCE_DIR}/src/server"
  )
endif()
