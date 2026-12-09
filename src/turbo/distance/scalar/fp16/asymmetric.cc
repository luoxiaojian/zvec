// Copyright 2026-present the zvec project
// SPDX-License-Identifier: Apache-2.0
#include <algorithm>
#include <array>
#include <cmath>
#include <zvec/ailego/internal/platform.h>
#include "common/asymmetric_fp16.h"
#include "common/fp16.h"

namespace zvec::turbo::scalar {
namespace {
template <bool SquaredL2>
float score(const float *query, const void *object, size_t dim) {
  const auto *packed = static_cast<const char *>(object);
  alignas(64) std::array<float, 64> values;
  float sum = 0;
  for (size_t i = 0; i < dim;) {
    const size_t n = std::min(values.size(), dim - i);
    fp16::unpack(packed + sizeof(uint16_t) * i, values.data(), n);
    for (size_t j = 0; j < n; ++j) {
      const float a = SquaredL2 ? query[i + j] - values[j] : query[i + j];
      const float b = SquaredL2 ? a : values[j];
#if defined(AILEGO_ARM64_GNU_LIKE)
      // The original non-x86 graph score fuses each coordinate in order.
      sum = std::fma(a, b, sum);
#else
      sum += a * b;
#endif
    }
    i += n;
  }
  return SquaredL2 ? sum : -sum;
}
}  // namespace

float squared_euclidean_fp32_fp16(const float *query, const void *object,
                                  size_t dim) {
  return score<true>(query, object, dim);
}
float inner_product_fp32_fp16(const float *query, const void *object,
                              size_t dim) {
  return score<false>(query, object, dim);
}
float cosine_fp32_fp16(const float *query, const void *object, size_t dim) {
  return 1.0F + inner_product_fp32_fp16(query, object, dim);
}
}  // namespace zvec::turbo::scalar
