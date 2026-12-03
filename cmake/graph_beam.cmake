# Both core_utility and zvec_core compile these sources in their own directory.
function(zvec_configure_graph_beams)
  set(_dirs "${CMAKE_CURRENT_SOURCE_DIR}" "${PROJECT_ROOT_DIR}/src/core")
  set(CMAKE_TRY_COMPILE_TARGET_TYPE STATIC_LIBRARY)
  if(MSVC)
    if(CMAKE_SIZEOF_VOID_P EQUAL 8)
      set(_baseline /arch:SSE2)
    else()
      set(_baseline /arch:IA32)
    endif()
    set(_avx2 /arch:AVX2)
    set(_avx512 /arch:AVX512)
  else()
    if(CMAKE_SIZEOF_VOID_P EQUAL 8)
      set(_baseline -march=x86-64)
    else()
      set(_baseline -march=i686)
    endif()
    set(_avx2 ${_baseline} -mavx2 -mpopcnt)
    set(_avx512 ${_baseline} -mavx512f -mpopcnt)
  endif()

  set(_other_slice 0)
  if(APPLE AND "x86_64" IN_LIST CMAKE_OSX_ARCHITECTURES AND
     NOT CMAKE_OSX_ARCHITECTURES STREQUAL "x86_64")
    # Keep the other slices of a universal binary on their own ISA.
    set(_other_slice "!defined(__x86_64__)")
    foreach(_variant baseline avx2 avx512)
      list(TRANSFORM _${_variant} PREPEND "-Xarch_x86_64;")
    endforeach()
  endif()

  set(_avx2_feature __AVX2__)
  set(_avx512_feature __AVX512F__)
  set(_avx2_probe "__m256i probe(__m256i v) { return _mm256_permutevar8x32_epi32(v, v); }")
  set(_avx512_probe "__m512i probe(__m512i v) { return _mm512_mask_expand_epi32(v, 7, v); }")
  foreach(_isa AVX2 AVX512)
    string(TOLOWER "${_isa}" _lower)
    check_simd_kernel("${_${_lower}}" "
      #if ${_other_slice}
      int main() { return 0; }
      #else
      #include <immintrin.h>
      #ifndef ${_${_lower}_feature}
      #error Graph beam ISA unavailable
      #endif
      ${_${_lower}_probe}
      #endif" ZVEC_GRAPH_BEAM_HAVE_${_isa})
    if(ZVEC_GRAPH_BEAM_HAVE_${_isa})
      set_source_files_properties("${CMAKE_CURRENT_SOURCE_DIR}/graph_beam_${_lower}.cc"
        DIRECTORY ${_dirs} PROPERTIES COMPILE_OPTIONS "${_${_lower}}")
    endif()
  endforeach()
  # Wide graph searches dispatch to BlockHeap under the same AVX2 feature check.
  if(ZVEC_GRAPH_BEAM_HAVE_AVX2 AND AUTO_DETECT_ARCH AND NOT ANDROID)
    set_source_files_properties("${CMAKE_CURRENT_SOURCE_DIR}/block_heap.cc"
      DIRECTORY ${_dirs} PROPERTIES COMPILE_OPTIONS "${_avx2}")
  endif()
  if(ZVEC_GRAPH_BEAM_HAVE_AVX2 OR ZVEC_GRAPH_BEAM_HAVE_AVX512)
    set_source_files_properties(
      "${CMAKE_CURRENT_SOURCE_DIR}/graph_beam.cc"
      "${CMAKE_CURRENT_SOURCE_DIR}/graph_beam_policy.cc"
      DIRECTORY ${_dirs} PROPERTIES COMPILE_OPTIONS "${_baseline}")
  endif()

  # SearchHeap is an internal header used by algorithms and tests. Every caller
  # must see the same class layout regardless of its translation unit's flags.
  file(CONFIGURE OUTPUT "${PROJECT_BINARY_DIR}/src/generated/graph_beam_config.h"
    CONTENT [=[#pragma once
#if defined(__x86_64__) || defined(__i386__) || defined(_M_X64) || defined(_M_IX86)
#cmakedefine ZVEC_GRAPH_BEAM_HAVE_AVX2 1
#cmakedefine ZVEC_GRAPH_BEAM_HAVE_AVX512 1
#endif
]=])
endfunction()
