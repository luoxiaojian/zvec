// Copyright 2026-present the zvec project
// SPDX-License-Identifier: Apache-2.0
#include <array>
#include <cfenv>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <limits>
#include <random>
#include <utility>
#include <vector>
#include <ailego/internal/cpu_features.h>
#include <gtest/gtest.h>
#include <zvec/ailego/internal/platform.h>
#include <zvec/turbo/turbo.h>
#include "turbo/distance/common/fp16.h"

namespace zvec::turbo::fp16 {
namespace {
float half_value(uint16_t bits) {
  const unsigned exponent = (bits >> 10) & 31, fraction = bits & 1023;
  const float value = exponent
                          ? std::ldexp(1024.0f + fraction, int(exponent) - 25)
                          : std::ldexp(static_cast<float>(fraction), -24);
  return bits & 0x8000 ? -value : value;
}

uint32_t float_bits(float x) {
  uint32_t bits;
  std::memcpy(&bits, &x, sizeof(bits));
  return bits;
}

struct RoundingMode {
  int saved = std::fegetround();
  ~RoundingMode() {
    std::fesetround(saved);
  }
};

TEST(TurboMixedFP16, PackedConversionRoundsBothSignsToNearestEven) {
  RoundingMode guard;
  ASSERT_EQ(std::fesetround(FE_TONEAREST), 0);
  std::vector<float> input{0.0f, -0.0f,
                           std::numeric_limits<float>::denorm_min(),
                           -std::numeric_limits<float>::denorm_min()};
  std::vector<uint16_t> expected{0, 0x8000, 0, 0x8000};
  for (uint16_t low = 0; low < 0x7bff; low++) {
    const float left = half_value(low), right = half_value(low + 1),
                middle = (left + right) * 0.5f;
    for (uint16_t sign : {uint16_t{0}, uint16_t{0x8000}}) {
      for (float point : {std::nextafter(middle, left), middle,
                          std::nextafter(middle, right)}) {
        const uint16_t rounded =
            low + ((point > middle) || ((point == middle) && (low & 1)));
        input.push_back(sign ? -point : point);
        expected.push_back(sign | rounded);
      }
    }
  }
  for (int mode : {FE_TONEAREST, FE_DOWNWARD, FE_UPWARD, FE_TOWARDZERO}) {
    ASSERT_EQ(std::fesetround(mode), 0);
    for (size_t offset : {0, 1}) {
      std::vector<char> buffer(2 * input.size() + offset + 1, 42);
      pack(input.data(), buffer.data() + offset, input.size());
      ASSERT_EQ(std::memcmp(buffer.data() + offset, expected.data(),
                            expected.size() * 2),
                0)
          << "rounding mode " << mode << ", byte offset " << offset;
      ASSERT_EQ(buffer.back(), 42);
      if (offset) {
        ASSERT_EQ(buffer.front(), 42);
      }
    }
  }
}

TEST(TurboMixedFP16, RoundTripPreservesEveryFiniteHalf) {
  EXPECT_TRUE(in_range(65504.0f));
  EXPECT_FALSE(in_range(65505.0f));
  for (uint32_t code = 0; code <= UINT16_MAX; ++code) {
    if ((code & 0x7c00) == 0x7c00) continue;
    const uint16_t bits = static_cast<uint16_t>(code);
    char unaligned[3];
    std::memcpy(unaligned + 1, &bits, sizeof(bits));
    const float unpacked = decode(unaligned + 1);
    ASSERT_EQ(float_bits(unpacked), float_bits(half_value(bits)));
    ASSERT_EQ(bits, encode(unpacked));
  }
}

#if defined(AILEGO_ARM64_GNU_LIKE)
TEST(TurboMixedFP16, ARMNonIEEEControlKeepsStoredSubnormalsAndTies) {
  uint64_t saved;
  __asm__ volatile("mrs %0, fpcr" : "=r"(saved));
  struct Restore {
    uint64_t fpcr;
    ~Restore() {
      __asm__ volatile("msr fpcr, %0\n isb" ::"r"(fpcr) : "memory");
    }
  } restore{saved};
  const auto score = get_asymmetric_distance_func(MetricType::kSquaredEuclidean,
                                                  DataType::kFp16);
  ASSERT_NE(score, nullptr);
  constexpr size_t n = 67;
  std::array<float, n> query{}, input{};
  std::array<uint16_t, n> expected;
  for (size_t i = 0; i < n; ++i) {
    input[i] = i % 2 ? 3 * 0x1p-25f : 1.f + 0x1p-11f;
    expected[i] = i % 2 ? 2 : 0x3c00;
    query[i] = i % 2 ? 0.f : 1.f;
  }
  for (uint64_t flags :
       {uint64_t{1} << 19, uint64_t{1} << 24, uint64_t{1} << 26,
        (uint64_t{1} << 19) | (uint64_t{1} << 22)}) {
    const uint64_t state = saved | flags;
    __asm__ volatile("msr fpcr, %0\n isb" ::"r"(state) : "memory");
    std::array<char, n * 2> packed;
    pack(input.data(), packed.data(), n);
    ASSERT_EQ(std::memcmp(expected.data(), packed.data(), packed.size()), 0);
    ASSERT_EQ(float_bits(decode(packed.data() + 2)), float_bits(0x1p-23f));
    ASSERT_EQ(score(query.data(), packed.data(), n), (n / 2) * 0x1p-46f);
  }
}
#endif

TEST(TurboMixedFP16, AsymmetricDispatchHonorsTypeMetricAndIsa) {
  // Both vectors have unit norm. The non-half-exact query coordinates exercise
  // the first SIMD block and the tail, with a byte-unaligned packed object.
  constexpr size_t dim = 65;
  std::array<float, dim> query{};
  query.front() = 0.6f;
  query.back() = 0.8f;
  std::array<uint16_t, dim> codes;
  codes.fill(0x3000);  // +1/8
  codes[1] = 0;
  codes.back() = 0xb000;  // -1/8
  std::array<char, sizeof(codes) + 1> object;
  std::memcpy(object.data() + 1, codes.data(), sizeof(codes));
  const std::pair<MetricType, float> cases[] = {
      {MetricType::kSquaredEuclidean, 2.05f},
      {MetricType::kInnerProduct, 0.025f},
      {MetricType::kCosine, 1.025f}};
  for (const auto &[metric, expected] : cases) {
    SCOPED_TRACE(static_cast<int>(metric));
    const auto scalar = get_asymmetric_distance_func(metric, DataType::kFp16,
                                                     CpuArchType::kScalar);
    ASSERT_NE(scalar, nullptr);
    auto preferred = scalar;
    for (auto arch : {CpuArchType::kScalar, CpuArchType::kNEON,
                      CpuArchType::kAVX2, CpuArchType::kAVX512}) {
      SCOPED_TRACE(static_cast<int>(arch));
      auto score = get_asymmetric_distance_func(metric, DataType::kFp16, arch);
      const auto &flags = ailego::internal::CpuFeatures::static_flags_;
      if ((arch == CpuArchType::kAVX2 && !flags.AVX2) ||
          (arch == CpuArchType::kAVX512 && !flags.AVX512F)) {
        ASSERT_EQ(score, nullptr);
      }
      if (!score) continue;
      if (arch != CpuArchType::kScalar) {
        EXPECT_NE(score, scalar);
      }
      preferred = score;
      EXPECT_FLOAT_EQ(score(query.data(), object.data() + 1, dim), expected);
    }
    EXPECT_EQ(get_asymmetric_distance_func(metric, DataType::kFp16), preferred);
    for (auto type : {DataType::kFp32, DataType::kInt8, DataType::kUnknown}) {
      EXPECT_EQ(get_asymmetric_distance_func(metric, type), nullptr);
    }
    for (auto arch :
         {CpuArchType::kSSE2, CpuArchType::kAVX512FP16, CpuArchType::kSVE2}) {
      EXPECT_EQ(get_asymmetric_distance_func(metric, DataType::kFp16, arch),
                nullptr);
    }
  }
  for (auto metric :
       {MetricType::kUnknown, MetricType::kMipsSquaredEuclidean}) {
    EXPECT_EQ(get_asymmetric_distance_func(metric, DataType::kFp16), nullptr);
  }
}

TEST(TurboMixedFP16, ExplicitX86DispatchRequiresOSRegisterState) {
  auto &flags = ailego::internal::CpuFeatures::static_flags_;
  const auto saved = flags;
  const auto distance = [](CpuArchType arch) {
    return get_asymmetric_distance_func(MetricType::kSquaredEuclidean,
                                        DataType::kFp16, arch);
  };

  // Disable the effective features reported by Ailego.
  flags.AVX512F = false;
  const auto without_zmm = distance(CpuArchType::kAVX512);
  flags.AVX2 = false;
  const auto without_ymm = distance(CpuArchType::kAVX2);
  flags = saved;

  EXPECT_EQ(without_zmm, nullptr);
  EXPECT_EQ(without_ymm, nullptr);
}

TEST(TurboMixedFP16, MixedSquaredL2PreservesTheReferenceReduction) {
  std::mt19937 rng(613);
  std::normal_distribution<float> random;
  const auto l2 = MetricType::kSquaredEuclidean;
  const auto type = DataType::kFp16;
  const auto scalar_kernel =
      get_asymmetric_distance_func(l2, type, CpuArchType::kScalar);
  const auto avx2_kernel =
      get_asymmetric_distance_func(l2, type, CpuArchType::kAVX2);
  const auto wide_kernel =
      get_asymmetric_distance_func(l2, type, CpuArchType::kAVX512);
  ASSERT_NE(scalar_kernel, nullptr);
  const AsymmetricDistanceFunc kernels[] = {
      scalar_kernel, wide_kernel, avx2_kernel,
      get_asymmetric_distance_func(l2, type, CpuArchType::kNEON),
      get_asymmetric_distance_func(l2, type)};

  for (size_t dim : {0, 1, 7, 16, 31, 63, 64, 65, 127, 128, 129, 960, 1001}) {
    std::vector<float> query(dim), values(dim);
    std::vector<char> packed(2 * dim + 1);
    for (unsigned trial = 0; trial < 16; ++trial) {
      for (size_t i = 0; i < dim; ++i) {
        query[i] = random(rng);
        const uint16_t bits = encode(random(rng));
        std::memcpy(packed.data() + 1 + 2 * i, &bits, 2);
        values[i] = half_value(bits);
      }
      if (trial == 0 && dim != 0) query.back() = 70000.25f;
      // The graph uses four 16-lane FMA chains for complete 64-D blocks on
      // AVX-512 and the scalar reference on other CPUs.
      float lanes[4][16]{}, wide = 0;
      const size_t bulk = dim / 64 * 64;
      for (size_t i = 0; i < bulk; ++i) {
        const float dx = query[i] - values[i];
        float &lane = lanes[(i % 64) / 16][i % 16];
        lane = std::fma(dx, dx, lane);
      }
      for (size_t i = 0; i < 16; ++i)
        lanes[0][i] = (lanes[0][i] + lanes[1][i]) + (lanes[2][i] + lanes[3][i]);
      for (size_t n = 8; n; n /= 2)
        for (size_t i = 0; i < n; ++i) lanes[0][i] += lanes[0][i + n];
      wide = lanes[0][0];
      float scalar = 0, avx2 = 0, tail = 0;
      for (size_t i = 0; i < dim; ++i) {
        const float dx = query[i] - values[i];
#if defined(AILEGO_ARM64_GNU_LIKE)
        scalar = std::fma(dx, dx, scalar);
#else
        scalar += dx * dx;
#endif
        // The AVX2 kernel widens and squares in vectors, then adds rounded
        // products in input order. AVX-512 uses the same scalar tail.
        volatile float product = dx * dx;
        avx2 += product;
        if (i >= bulk) tail += product;
      }
      for (auto score : kernels) {
        if (!score) continue;
        float expected = scalar;
        if (score == avx2_kernel) expected = avx2;
        if (score == wide_kernel) expected = wide + tail;
        ASSERT_EQ(float_bits(score(query.data(), packed.data() + 1, dim)),
                  float_bits(expected))
            << "dimension " << dim;
      }
    }
  }
}
}  // namespace
}  // namespace zvec::turbo::fp16
