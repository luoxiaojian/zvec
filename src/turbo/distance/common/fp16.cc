// Copyright 2026-present the zvec project
// SPDX-License-Identifier: Apache-2.0
#include "common/fp16.h"
#include <algorithm>
#include <array>
#include <ailego/internal/cpu_features.h>
#include <zvec/ailego/internal/platform.h>
#include <zvec/ailego/utility/float_helper.h>

namespace zvec::turbo::fp16 {
bool hardware_conversion() {
#if defined(AILEGO_ARM64_GNU_LIKE)
  // Binary16 FCVT follows FPCR. AHP, FZ, FZ16, a directed rounding
  // mode, or FEAT_AFP alternative handling all require the IEEE bit path.
  uint64_t fpcr;
  __asm__ volatile("mrs %0, fpcr" : "=r"(fpcr));
  constexpr uint64_t non_ieee = (uint64_t{1} << 26) | (uint64_t{1} << 24) |
                                (uint64_t{3} << 22) | (uint64_t{1} << 19) | 3;
  return (fpcr & non_ieee) == 0;
#elif defined(__GNUC__) && (defined(__x86_64__) || defined(__i386__))
  const auto &flags = ailego::internal::CpuFeatures::static_flags_;
  return flags.F16C;
#else
  return false;
#endif
}
namespace {
#if defined(AILEGO_ARM64_GNU_LIKE)
float ieee_decode(uint16_t bits) {
  const uint32_t magnitude = bits & 0x7fff;
  if (magnitude < 0x400) {
    const float v = static_cast<float>(magnitude) * 0x1p-24f;
    return bits & 0x8000 ? -v : v;
  }
  const uint32_t word =
      (static_cast<uint32_t>(bits & 0x8000) << 16) |
      ((magnitude << 13) + (magnitude >= 0x7c00 ? 0x70000000 : 0x38000000));
  float v;
  std::memcpy(&v, &word, sizeof(word));
  return v;
}
#endif
}  // namespace

float decode(const char *packed) {
  uint16_t bits;
  std::memcpy(&bits, packed, sizeof(bits));
#if defined(AILEGO_ARM64_GNU_LIKE)
  if (!hardware_conversion()) return ieee_decode(bits);
#endif
  // The single-value FloatHelper overload is software-only on x86.
  return ailego::FloatHelper::ToFP32(bits);
}

void pack(const float *source, char *packed, size_t dim) {
  size_t i = 0;
  // The existing converter uses F16C on x86 for complete 8-lane blocks,
  // and a native half cast on AArch64. Its software x86 encoder rounds
  // halfway values up, whereas packed SymphonyQG rows require ties-to-even.
  if (hardware_conversion() &&
      !(reinterpret_cast<uintptr_t>(packed) % alignof(uint16_t))) {
    i = dim / 8 * 8;
    if (i)
      ailego::FloatHelper::ToFP16(source, i,
                                  reinterpret_cast<uint16_t *>(packed));
  }
  for (; i < dim; ++i) {
    const uint16_t half = encode(source[i]);
    std::memcpy(packed + sizeof(half) * i, &half, sizeof(half));
  }
}

void unpack(const char *packed, float *values, size_t dim) {
  constexpr size_t kBlock = 64;
  if (!hardware_conversion()) {
    for (size_t i = 0; i < dim; ++i) {
      uint16_t bits;
      std::memcpy(&bits, packed + i * sizeof(bits), sizeof(bits));
#if defined(AILEGO_ARM64_GNU_LIKE)
      values[i] = ieee_decode(bits);
#else
      values[i] = ailego::FloatHelper::ToFP32(bits);
#endif
    }
    return;
  }
  // The converter accepts typed uint16_t input. Copy into actual half words
  // so callers can use packed graph rows with no alignment requirement.
  alignas(64) std::array<uint16_t, kBlock> codes;
  for (size_t i = 0; i < dim;) {
    const size_t n = std::min(kBlock, dim - i);
    std::memcpy(codes.data(), packed + i * sizeof(uint16_t),
                n * sizeof(uint16_t));
    ailego::FloatHelper::ToFP32(codes.data(), n, values + i);
    i += n;
  }
}

}  // namespace zvec::turbo::fp16
