# Both the standalone index and the all-in-one core use this target. Keep the
# dispatcher at the project baseline and enable each ISA only in its own files.
add_library(symphony_qg_kernels OBJECT symphony_qg_dispatch.cc)
target_compile_features(symphony_qg_kernels PRIVATE cxx_std_17)
target_include_directories(symphony_qg_kernels PRIVATE
    "${CMAKE_CURRENT_SOURCE_DIR}/.." "${PROJECT_ROOT_DIR}/src")
target_link_libraries(symphony_qg_kernels PUBLIC rabitqlib PRIVATE zvec_ailego)
set_target_properties(symphony_qg_kernels PROPERTIES POSITION_INDEPENDENT_CODE ON)

if(RABITQ_AVX512_FLAGS AND RABITQ_TARGET_PROCESSOR MATCHES "^(x86_64|amd64)$")
  set(vnni_flags ${RABITQ_AVX512_FLAGS})
  if(NOT MSVC)
    list(APPEND vnni_flags -mavx512vnni -mavx512vbmi)
  endif()
  include(CheckCXXSourceCompiles)
  include(CMakePushCheckState)
  cmake_push_check_state()
  string(JOIN " " CMAKE_REQUIRED_FLAGS ${vnni_flags})
  check_cxx_source_compiles("#include <immintrin.h>
    int main(int argc, char**) {
      __m512i v = _mm512_set1_epi32(argc);
      return _mm512_cvtsi512_si32(_mm512_dpbusd_epi32(v, _mm512_permutexvar_epi8(v, v), v));
    }" ZVEC_CAN_COMPILE_QG_VNNI)
  cmake_pop_check_state()
  if(ZVEC_CAN_COMPILE_QG_VNNI)
    target_sources(symphony_qg_kernels PRIVATE symphony_qg_fused_vnni.cc)
    set_source_files_properties(symphony_qg_fused_vnni.cc PROPERTIES COMPILE_OPTIONS "${vnni_flags}")
    target_compile_definitions(symphony_qg_kernels PRIVATE ZVEC_SYMPHONY_QG_VNNI=1)
  endif()
endif()
