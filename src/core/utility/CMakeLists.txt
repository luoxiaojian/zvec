include(${PROJECT_ROOT_DIR}/cmake/bazel.cmake)
include(${PROJECT_ROOT_DIR}/cmake/option.cmake)
include(${PROJECT_ROOT_DIR}/cmake/graph_beam.cmake)

zvec_configure_graph_beams()

if(NOT APPLE)
  set(CORE_UTILITY_LDFLAGS
      "-Wl,--exclude-libs,libparquet.a:libarrow.a:libarrow_bundled_dependencies.a")
endif()

set(ZVEC_GRAPH_BEAM_BACKEND "AUTO" CACHE STRING
    "Graph search beam backend (AUTO, AVX2, NEON or LEGACY)")
set_property(CACHE ZVEC_GRAPH_BEAM_BACKEND PROPERTY STRINGS
    AUTO AVX2 NEON LEGACY)
if(NOT ZVEC_GRAPH_BEAM_BACKEND MATCHES "^(AUTO|AVX2|NEON|LEGACY)$")
  message(FATAL_ERROR "Unknown ZVEC_GRAPH_BEAM_BACKEND: ${ZVEC_GRAPH_BEAM_BACKEND}")
elseif(NOT ZVEC_GRAPH_BEAM_BACKEND STREQUAL "AUTO")
  # This file is also compiled directly into the aggregate zvec_core library.
  set_source_files_properties("${CMAKE_CURRENT_SOURCE_DIR}/graph_beam_policy.cc"
    DIRECTORY "${CMAKE_CURRENT_SOURCE_DIR}" "${PROJECT_ROOT_DIR}/src/core"
    PROPERTIES COMPILE_DEFINITIONS "ZVEC_GRAPH_BEAM_MODE=${ZVEC_GRAPH_BEAM_BACKEND}")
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
