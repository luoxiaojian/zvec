// Copyright 2026-present the zvec project
// SPDX-License-Identifier: Apache-2.0
#include <cmath>
#include <cstring>
#include <zvec/ailego/internal/platform.h>
#include "common/asymmetric_fp16.h"
#include "common/fp16.h"
#if defined(AILEGO_ARM64_GNU_LIKE)
#include <arm_neon.h>
#endif

namespace zvec::turbo::neon {
bool fp32_fp16_kernels_available() {
#if defined(AILEGO_ARM64_GNU_LIKE)
  return true;
#else
  return false;
#endif
}

#if defined(AILEGO_ARM64_GNU_LIKE)
namespace {
// Keep all loads valid even when the packed row starts at an odd address.
inline float32x4_t load_half(const char *packed) {
  uint16x4_t bits;
  std::memcpy(&bits, packed, sizeof(bits));
  return vcvt_f32_f16(vreinterpret_f16_u16(bits));
}
}  // namespace
#endif

float squared_euclidean_fp32_fp16(const float *query, const void *object,
                                  size_t dim) {
#if defined(AILEGO_ARM64_GNU_LIKE)
  if (fp16::hardware_conversion()) {
    const auto *packed = static_cast<const char *>(object);
    float sum = 0;
    size_t i = 0;
    for (; dim - i >= 4; i += 4) {
      const auto d = vsubq_f32(vld1q_f32(query + i),
                               load_half(packed + sizeof(uint16_t) * i));
      // Preserve the native graph's sequential binary32 FMADD reduction.
      alignas(16) float differences[4];
      vst1q_f32(differences, d);
      for (float v : differences) sum = std::fma(v, v, sum);
    }
    for (; i < dim; ++i) {
      const float d = query[i] - fp16::decode(packed + sizeof(uint16_t) * i);
      sum = std::fma(d, d, sum);
    }
    return sum;
  }
#endif
  return scalar::squared_euclidean_fp32_fp16(query, object, dim);
}

float inner_product_fp32_fp16(const float *query, const void *object,
                              size_t dim) {
#if defined(AILEGO_ARM64_GNU_LIKE)
  if (fp16::hardware_conversion()) {
    const auto *packed = static_cast<const char *>(object);
    auto sum = vdupq_n_f32(0);
    size_t i = 0;
    for (; dim - i >= 4; i += 4) {
      sum = vfmaq_f32(sum, vld1q_f32(query + i),
                      load_half(packed + sizeof(uint16_t) * i));
    }
    float dot = vaddvq_f32(sum);
    for (; i < dim; ++i) {
      dot =
          std::fma(query[i], fp16::decode(packed + sizeof(uint16_t) * i), dot);
    }
    return -dot;
  }
#endif
  return scalar::inner_product_fp32_fp16(query, object, dim);
}
float cosine_fp32_fp16(const float *query, const void *object, size_t dim) {
  return 1.0F + inner_product_fp32_fp16(query, object, dim);
}
}  // namespace zvec::turbo::neon
