include(${PROJECT_ROOT_DIR}/cmake/bazel.cmake)

cc_gtest(
    NAME symphony_qg_reader_test
    STRICT
    SRCS symphony_qg_reader_test.cc
    LIBS core_knn_symphony_qg core_framework core_utility zvec_ailego
)

cc_gtest(
    NAME symphony_qg_kernel_test
    STRICT
    SRCS symphony_qg_kernel_test.cc
    LIBS core_knn_symphony_qg zvec_turbo
)
