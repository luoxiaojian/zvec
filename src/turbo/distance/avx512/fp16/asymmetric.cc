// Copyright 2026-present the zvec project
// SPDX-License-Identifier: Apache-2.0
#include "common/asymmetric_fp16.h"
#include "common/fp16.h"
#include "common/fp16_common.h"
#if ZVEC_TURBO_FP16_AVX512
#include <immintrin.h>
#endif

namespace zvec::turbo::avx512 {
#if ZVEC_TURBO_FP16_AVX512
namespace {
inline __m512 load_fp16_as_fp32(const void *data) {
  return _mm512_cvtph_ps(
      _mm256_loadu_si256(static_cast<const __m256i *>(data)));
}

// The tail uses sequential addition. Keeping it separate lets the compiler
// schedule the four wide accumulators without the tail's register pressure.
#if defined(_MSC_VER)
__declspec(noinline)
#else
__attribute__((noinline))
#endif
float squared_tail(const float *query, const char *packed, size_t dim) {
  // For the final partial block the reference adds rounded squared terms in
  // coordinate order. SIMD widens the half values and computes the terms
  // without reassociating this sum or fusing its products.
  size_t i = 0;
  float tail = 0;
  for (; dim - i >= 16; i += 16) {
    const auto diff = _mm512_sub_ps(_mm512_loadu_ps(query + i),
                                    load_fp16_as_fp32(packed + i * 2));
    alignas(64) float terms[16];
    _mm512_store_ps(terms,
                    _mm512_mul_round_ps(diff, diff, _MM_FROUND_CUR_DIRECTION));
    for (float term : terms) tail += term;
  }
  for (; i < dim; ++i) {
    uint16_t bits;
    std::memcpy(&bits, packed + i * 2, sizeof(bits));
    const __m128 diff = _mm_sub_ss(_mm_load_ss(query + i),
                                   _mm_cvtph_ps(_mm_cvtsi32_si128(bits)));
    tail +=
        _mm_cvtss_f32(_mm_mul_round_ss(diff, diff, _MM_FROUND_CUR_DIRECTION));
  }
  return tail;
}
}  // namespace
#endif

bool fp32_fp16_kernels_available() {
  return ZVEC_TURBO_FP16_AVX512;
}

float squared_euclidean_fp32_fp16(const float *query, const void *object,
                                  size_t dim) {
#if ZVEC_TURBO_FP16_AVX512
  const auto *packed = static_cast<const char *>(object);
  __m512 a = _mm512_setzero_ps(), b = a, c = a, d = a;
  auto accumulate = [&](size_t i, __m512 previous) {
    const auto row = load_fp16_as_fp32(packed + i * sizeof(uint16_t));
    const auto diff = _mm512_sub_ps(_mm512_loadu_ps(query + i), row);
    return _mm512_fmadd_ps(diff, diff, previous);
  };
  size_t i = 0;
  for (; dim - i >= 64; i += 64) {
    a = accumulate(i, a);
    b = accumulate(i + 16, b);
    c = accumulate(i + 32, c);
    d = accumulate(i + 48, d);
  }
  const float sum = _mm512_reduce_add_ps(
      _mm512_add_ps(_mm512_add_ps(a, b), _mm512_add_ps(c, d)));
  return i == dim ? sum
                  : sum + squared_tail(query + i, packed + i * 2, dim - i);
#else
  return scalar::squared_euclidean_fp32_fp16(query, object, dim);
#endif
}
float inner_product_fp32_fp16(const float *query, const void *object,
                              size_t dim) {
#if ZVEC_TURBO_FP16_AVX512
  const auto *packed = static_cast<const char *>(object);
  __m512 sum = _mm512_setzero_ps();
  size_t i = 0;
  for (; dim - i >= 16; i += 16) {
    sum =
        _mm512_fmadd_ps(_mm512_loadu_ps(query + i),
                        load_fp16_as_fp32(packed + sizeof(uint16_t) * i), sum);
  }
  float dot = _mm512_reduce_add_ps(sum);
  for (; i < dim; ++i) {
    dot += query[i] * fp16::decode(packed + sizeof(uint16_t) * i);
  }
  return -dot;
#else
  return scalar::inner_product_fp32_fp16(query, object, dim);
#endif
}
float cosine_fp32_fp16(const float *query, const void *object, size_t dim) {
  return 1.0F + inner_product_fp32_fp16(query, object, dim);
}
}  // namespace zvec::turbo::avx512
