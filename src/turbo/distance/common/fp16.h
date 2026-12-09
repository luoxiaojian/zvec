// Copyright 2026-present the zvec project
// SPDX-License-Identifier: Apache-2.0
#pragma once

#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstring>

namespace zvec::turbo::fp16 {

inline constexpr float max_finite = 65504.0F;
inline bool in_range(float value) {
  return std::abs(value) <= max_finite;
}

// The caller checks in_range before encoding. Round to nearest, ties to even.
inline uint16_t encode(float value) {
  uint32_t word;
  std::memcpy(&word, &value, sizeof(word));
  const auto sign = static_cast<uint16_t>((word >> 16) & 0x8000);
  const uint32_t magnitude = word & 0x7fffffff;
  if (magnitude >= 0x38800000) {  // Smallest normal binary16 value, 2^-14.
    return sign | static_cast<uint16_t>((magnitude - 0x38000000 + 0xfff +
                                         ((magnitude >> 13) & 1)) >>
                                        13);
  }
  if (magnitude < 0x33000000) {  // Less than half the smallest subnormal.
    return sign;
  }
  const unsigned shift = 126 - (magnitude >> 23);
  const uint32_t significand = 0x800000 | (magnitude & 0x7fffff);
  const uint32_t halfway = uint32_t{1} << (shift - 1);
  return sign | static_cast<uint16_t>((significand + halfway - 1 +
                                       ((significand >> shift) & 1)) >>
                                      shift);
}

// Packed rows may begin at any byte address. Conversion uses round-to-nearest,
// ties-to-even on every backend, including the final partial SIMD block.
void pack(const float *source, char *packed, size_t dim);
float decode(const char *packed);

// Bulk widening supports exact IEEE half values at arbitrary byte alignment.
void unpack(const char *packed, float *values, size_t dim);
bool hardware_conversion();

}  // namespace zvec::turbo::fp16
