// Copyright 2026-present the zvec project
// SPDX-License-Identifier: Apache-2.0
#include "common/asymmetric_fp16.h"
#include "common/fp16.h"
#include "common/fp16_common.h"
#if ZVEC_TURBO_FP16_AVX2 && (defined(__FMA__) || defined(_MSC_VER))
#define ZVEC_MIXED_FP16_AVX2 1
#include <immintrin.h>
#else
#define ZVEC_MIXED_FP16_AVX2 0
#endif

namespace zvec::turbo::avx2 {
bool fp32_fp16_kernels_available() {
  return ZVEC_MIXED_FP16_AVX2;
}

#if ZVEC_MIXED_FP16_AVX2
namespace {
inline __m256 load_half(const char *object) {
  return _mm256_cvtph_ps(
      _mm_loadu_si128(reinterpret_cast<const __m128i *>(object)));
}
}  // namespace
#endif

float squared_euclidean_fp32_fp16(const float *query, const void *object,
                                  size_t dim) {
#if ZVEC_MIXED_FP16_AVX2
  const char *packed = static_cast<const char *>(object);
  float sum = 0;
  size_t i = 0;
  for (; dim - i >= 8; i += 8) {
    const __m256 d = _mm256_sub_ps(_mm256_loadu_ps(query + i),
                                   load_half(packed + i * sizeof(uint16_t)));
    // Widen and square in SIMD; add the rounded products in the historical
    // coordinate order on machines without the wide AVX-512 graph scorer.
    alignas(32) float terms[8];
    _mm256_store_ps(terms, _mm256_mul_ps(d, d));
    for (float term : terms) sum += term;
  }
  for (; i < dim; ++i) {
    const float d = query[i] - fp16::decode(packed + i * sizeof(uint16_t));
    sum += d * d;
  }
  return sum;
#else
  return scalar::squared_euclidean_fp32_fp16(query, object, dim);
#endif
}

float inner_product_fp32_fp16(const float *query, const void *object,
                              size_t dim) {
#if ZVEC_MIXED_FP16_AVX2
  const char *packed = static_cast<const char *>(object);
  __m256 sum = _mm256_setzero_ps();
  size_t i = 0;
  for (; dim - i >= 8; i += 8) {
    sum = _mm256_fmadd_ps(_mm256_loadu_ps(query + i),
                          load_half(packed + i * sizeof(uint16_t)), sum);
  }
  __m128 lo =
      _mm_add_ps(_mm256_castps256_ps128(sum), _mm256_extractf128_ps(sum, 1));
  lo = _mm_hadd_ps(lo, lo);
  lo = _mm_hadd_ps(lo, lo);
  float dot = _mm_cvtss_f32(lo);
  for (; i < dim; ++i) {
    dot += query[i] * fp16::decode(packed + i * sizeof(uint16_t));
  }
  return -dot;
#else
  return scalar::inner_product_fp32_fp16(query, object, dim);
#endif
}
float cosine_fp32_fp16(const float *query, const void *object, size_t dim) {
  return 1.0F + inner_product_fp32_fp16(query, object, dim);
}
}  // namespace zvec::turbo::avx2
