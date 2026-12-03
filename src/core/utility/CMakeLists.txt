include(${PROJECT_ROOT_DIR}/cmake/bazel.cmake)
include(${PROJECT_ROOT_DIR}/cmake/option.cmake)
include(${PROJECT_ROOT_DIR}/cmake/graph_beam.cmake)

zvec_configure_graph_beams()

if(NOT APPLE)
  set(CORE_UTILITY_LDFLAGS
      "-Wl,--exclude-libs,libparquet.a:libarrow.a:libarrow_bundled_dependencies.a")
endif()

# block_heap.cc uses AVX2 intrinsics (guarded by __AVX2__) for its
# push_block fast path. When the host toolchain supports it, compile this
# source with an AVX2-capable -march so the AVX2 codegen is enabled. On
# other hosts the scalar fallback inside __AVX2__ guards is compiled
# instead, and callers runtime-gate invocation on CpuFeatures::AVX2.
if(NOT ANDROID AND AUTO_DETECT_ARCH)
  if(HOST_ARCH MATCHES "^(x86|x64)$")
    setup_compiler_march_for_x86(
      _BLOCK_HEAP_MARCH_SSE _BLOCK_HEAP_MARCH_AVX2
      _BLOCK_HEAP_MARCH_AVX512 _BLOCK_HEAP_MARCH_AVX512FP16)
    if(_BLOCK_HEAP_MARCH_AVX2)
      set_source_files_properties(
        ${CMAKE_CURRENT_SOURCE_DIR}/block_heap.cc
        PROPERTIES
        COMPILE_FLAGS "${_BLOCK_HEAP_MARCH_AVX2}"
      )
    endif()
  endif()
endif()

set(ZVEC_GRAPH_BEAM_BACKEND "AUTO" CACHE STRING
    "Graph search beam backend (AUTO, AVX2, NEON, LEGACY, PORTABLE or RADIX)")
set_property(CACHE ZVEC_GRAPH_BEAM_BACKEND PROPERTY STRINGS
    AUTO AVX2 NEON LEGACY PORTABLE RADIX)
if(NOT ZVEC_GRAPH_BEAM_BACKEND MATCHES "^(AUTO|AVX2|NEON|LEGACY|PORTABLE|RADIX)$")
  message(FATAL_ERROR "Unknown ZVEC_GRAPH_BEAM_BACKEND: ${ZVEC_GRAPH_BEAM_BACKEND}")
elseif(NOT ZVEC_GRAPH_BEAM_BACKEND STREQUAL "AUTO")
  set(_graph_beam_definitions "ZVEC_GRAPH_BEAM_MODE=${ZVEC_GRAPH_BEAM_BACKEND}")
  if(ZVEC_GRAPH_BEAM_BACKEND STREQUAL "NEON")
    set(ZVEC_GRAPH_BEAM_NEON_FLAT_LIMIT "64" CACHE STRING
        "Largest ef using FlatBeam in the NEON benchmark configuration (0..128)")
    if(NOT ZVEC_GRAPH_BEAM_NEON_FLAT_LIMIT MATCHES "^(0|[1-9][0-9]?[0-9]?)$"
       OR ZVEC_GRAPH_BEAM_NEON_FLAT_LIMIT GREATER 128)
      message(FATAL_ERROR "ZVEC_GRAPH_BEAM_NEON_FLAT_LIMIT must be an integer from 0 through 128")
    endif()
    list(APPEND _graph_beam_definitions "ZVEC_GRAPH_BEAM_NEON_FLAT_LIMIT=${ZVEC_GRAPH_BEAM_NEON_FLAT_LIMIT}")
  endif()
  # This file is also compiled directly into the aggregate zvec_core library.
  set_source_files_properties("${CMAKE_CURRENT_SOURCE_DIR}/graph_beam_policy.cc"
    DIRECTORY "${CMAKE_CURRENT_SOURCE_DIR}" "${PROJECT_ROOT_DIR}/src/core"
    PROPERTIES COMPILE_DEFINITIONS "${_graph_beam_definitions}")
endif()

cc_library(
    NAME core_utility 
    STATIC SHARED STRICT ALWAYS_LINK
    SRCS *.cc
    LIBS zvec_ailego core_framework
    INCS . ${PROJECT_ROOT_DIR}/src/core
    LDFLAGS "${CORE_UTILITY_LDFLAGS}"
    VERSION "${PROXIMA_ZVEC_VERSION}"
  )
