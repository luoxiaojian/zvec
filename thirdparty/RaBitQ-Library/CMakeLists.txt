set(RABITQ_SOURCE_DIR ${CMAKE_CURRENT_SOURCE_DIR}/RaBitQ-Library-0.7.0)

add_library(rabitqlib INTERFACE)
target_include_directories(rabitqlib SYSTEM INTERFACE "${RABITQ_SOURCE_DIR}/include")

if(RABITQ_SUPPORTED)
  set(RABITQ_BUILD_INDEX OFF)
  set(RABITQ_BUILD_FASTSCAN ON)
  set(RABITQ_BUILD_SAMPLES OFF)
  set(RABITQ_BUILD_TESTS OFF)
  set(RABITQ_BUILD_PYTHON_BINDINGS OFF)
  set(RABITQ_USE_OPENMP OFF)
  set(RABITQ_ENABLE_NATIVE_OPTIMIZATION OFF)
  add_subdirectory("${RABITQ_SOURCE_DIR}" rabitq SYSTEM)
  target_link_libraries(rabitqlib INTERFACE rabitqlib::fastscan)

  # Patch only build-tree copies. Keep the pinned checkout reusable across
  # worktrees and avoid rebuilding unchanged translation units on reconfigure.
  function(zvec_patch_rabitq_sources overlay patch)
    set(patch_path "${CMAKE_CURRENT_SOURCE_DIR}/${patch}")
    set_property(DIRECTORY APPEND PROPERTY CMAKE_CONFIGURE_DEPENDS "${patch_path}")
    foreach(file IN LISTS ARGN)
      configure_file("${RABITQ_SOURCE_DIR}/${file}" "${overlay}/patch/${file}" COPYONLY)
    endforeach()
    execute_process(
        COMMAND "${CMAKE_COMMAND}" -E env
                "GIT_CEILING_DIRECTORIES=${CMAKE_CURRENT_BINARY_DIR}" git apply
                --ignore-space-change --ignore-whitespace "${patch_path}"
        WORKING_DIRECTORY "${overlay}/patch"
        COMMAND_ERROR_IS_FATAL ANY)
    foreach(file IN LISTS ARGN)
      get_filename_component(parent "${overlay}/${file}" DIRECTORY)
      file(MAKE_DIRECTORY "${parent}")
      file(COPY_FILE "${overlay}/patch/${file}" "${overlay}/${file}" ONLY_IF_DIFFERENT)
    endforeach()
  endfunction()

  # Share Turbo's optimized rotation while retaining RaBitQ's runtime dispatch,
  # fallback and source-specific ISA flags. The fallback skips memcpy for
  # in-place calls. Patch only the build-tree copies used by the AVX-512 TU.
  set(rotator_source src/simd/rotator_avx512.cpp)
  set(rotator_kernels src/simd/rotator_kernels.hpp)
  get_target_property(core_sources rabitq_core SOURCES)
  if(rotator_source IN_LIST core_sources)
    set(fht_overlay "${CMAKE_CURRENT_BINARY_DIR}/fht")
    zvec_patch_rabitq_sources("${fht_overlay}" fht_rotate_512.patch
        "${rotator_source}" "${rotator_kernels}")
    set(patched_rotator "${fht_overlay}/${rotator_source}")
    get_source_file_property(rotator_flags "${RABITQ_SOURCE_DIR}/${rotator_source}"
        TARGET_DIRECTORY rabitq_core COMPILE_OPTIONS)
    list(REMOVE_ITEM core_sources "${rotator_source}")
    set_property(TARGET rabitq_core PROPERTY SOURCES "${core_sources}" "${patched_rotator}")
    # The build-tree copy needs Turbo's rotation headers and RaBitQ's private
    # SIMD headers, which the original source found next to itself.
    set_source_files_properties("${patched_rotator}" TARGET_DIRECTORY rabitq_core PROPERTIES
        COMPILE_OPTIONS "${rotator_flags}"
        INCLUDE_DIRECTORIES "${PROJECT_ROOT_DIR}/src;${RABITQ_SOURCE_DIR}/src/simd")
  endif()

  # Compile only the SymphonyQG builder and its PiPNN initializer.
  set(qg_overlay "${CMAKE_CURRENT_BINARY_DIR}/symphony_qg")
  zvec_patch_rabitq_sources("${qg_overlay}" symphony_qg.patch
      include/rabitqlib/index/symqg/qg.hpp
      include/rabitqlib/index/symqg/qg_builder.hpp
      include/rabitqlib/index/symqg/detail/pipnn.hpp
      src/index/qg_builder.cpp src/index/pipnn.cpp)
  add_library(rabitq_symphony_qg STATIC
      zvec_rabitq_qg_build.cc
      "${RABITQ_SOURCE_DIR}/src/index/qg.cpp"
      "${qg_overlay}/src/index/qg_builder.cpp"
      "${qg_overlay}/src/index/pipnn.cpp")
  target_include_directories(rabitq_symphony_qg SYSTEM BEFORE PRIVATE "${qg_overlay}/include")
  target_include_directories(rabitq_symphony_qg PUBLIC "${CMAKE_CURRENT_SOURCE_DIR}")
  target_include_directories(rabitq_symphony_qg PRIVATE "${RABITQ_SOURCE_DIR}/src/index")
  target_link_libraries(rabitq_symphony_qg PUBLIC rabitqlib)
  target_compile_options(rabitq_symphony_qg PRIVATE
      $<$<AND:$<CONFIG:Release>,$<COMPILE_LANG_AND_ID:CXX,GNU,Clang,AppleClang>>:-O3>)
  set_target_properties(rabitq_symphony_qg PROPERTIES POSITION_INDEPENDENT_CODE ON)
endif()
