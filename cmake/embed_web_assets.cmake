# Embed a text asset (web/index.html) into a generated C++ header as a raw string literal.
# Usage: cmake -DINPUT=<file> -DOUTPUT=<header> -P embed_web_assets.cmake

if(NOT DEFINED INPUT OR NOT DEFINED OUTPUT)
  message(FATAL_ERROR "embed_web_assets.cmake requires -DINPUT=<file> and -DOUTPUT=<file>")
endif()

file(READ "${INPUT}" CONTENT)

set(DELIM "LAJILAO_WEB_HTML")
if(CONTENT MATCHES "\\)${DELIM}\"")
  message(FATAL_ERROR "Input ${INPUT} contains the raw string terminator ${DELIM}; choose another delimiter")
endif()

get_filename_component(OUTPUT_DIR "${OUTPUT}" DIRECTORY)
file(MAKE_DIRECTORY "${OUTPUT_DIR}")

file(WRITE "${OUTPUT}"
  "// Generated from web/index.html by cmake/embed_web_assets.cmake. Do not edit.\n"
  "#pragma once\n"
  "\n"
  "namespace lajilao::server::web\n"
  "{\n"
  "    inline constexpr char kIndexHtml[] = R\"${DELIM}(")
file(APPEND "${OUTPUT}" "${CONTENT}")
file(APPEND "${OUTPUT}" ")${DELIM}\";\n"
  "}\n")
