include(${PROJECT_ROOT_DIR}/cmake/bazel.cmake)
include(${PROJECT_ROOT_DIR}/cmake/option.cmake)

if(NOT APPLE)
  set(CORE_UTILITY_LDFLAGS
      "-Wl,--exclude-libs,libparquet.a:libarrow.a:libarrow_bundled_dependencies.a")
endif()

# BlockHeap is the graph-search fallback on AVX2. Share BatchTopK's probed
# flags so the compiler cannot emit extra Haswell instructions such as BMI1.
if(AUTO_DETECT_ARCH AND NOT ANDROID AND ZVEC_TOPK_TARGET_X86 AND ZVEC_BATCH_TOPK_HAVE_AVX2)
  get_source_file_property(_block_heap_flags "${PROJECT_ROOT_DIR}/src/turbo/topk/batch_topk_avx2.cc"
    DIRECTORY "${PROJECT_ROOT_DIR}/src/turbo" COMPILE_FLAGS)
  set_source_files_properties("${CMAKE_CURRENT_SOURCE_DIR}/block_heap.cc"
    DIRECTORY "${CMAKE_CURRENT_SOURCE_DIR}" "${PROJECT_ROOT_DIR}/src/core"
    PROPERTIES COMPILE_FLAGS "${_block_heap_flags}")
endif()

cc_library(
    NAME core_utility 
    STATIC SHARED STRICT ALWAYS_LINK
    SRCS *.cc
    LIBS zvec_ailego core_framework zvec_turbo
    INCS . ${PROJECT_ROOT_DIR}/src/core
    LDFLAGS "${CORE_UTILITY_LDFLAGS}"
    VERSION "${PROXIMA_ZVEC_VERSION}"
  )
