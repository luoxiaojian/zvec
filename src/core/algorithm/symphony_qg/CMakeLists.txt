include(${PROJECT_ROOT_DIR}/cmake/bazel.cmake)

add_subdirectory(kernels)

cc_library(
    NAME core_knn_symphony_qg
    STATIC SHARED STRICT ALWAYS_LINK
    SRCS *.cc
    LIBS core_framework core_utility rabitq_symphony_qg symphony_qg_kernels zvec_turbo
    INCS . ${PROJECT_ROOT_DIR}/src/core
    VERSION "${PROXIMA_ZVEC_VERSION}"
)
