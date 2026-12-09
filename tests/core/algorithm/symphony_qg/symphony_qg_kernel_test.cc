// Copyright 2025-present the zvec project
// SPDX-License-Identifier: Apache-2.0
#include <algorithm>
#include <array>
#include <cmath>
#include <cstring>
#include <limits>
#include <random>
#include <utility>
#include <vector>
#include <gtest/gtest.h>
#include "core/algorithm/symphony_qg/symphony_qg_algorithm.h"
#include "core/algorithm/symphony_qg/symphony_qg_fused.h"
#include "rabitqlib/core/encoder.hpp"
#include "rabitqlib/fastscan/data_layout.hpp"
#include "rabitqlib/fastscan/detail/estimator_dispatch.hpp"
#include "rabitqlib/fastscan/query.hpp"
#include "rabitqlib/index/detail/buffer.hpp"
#include "rabitqlib/utils/space.hpp"
#include "turbo/distance/common/fp16.h"

namespace zvec::core {

TEST(SymphonyQGKernel, FusedFP32AndLutMatchTheNativeKernels) {
  auto scan = symphony_qg::select_fused_scan();
  if (!scan) {
    GTEST_SKIP() << "Requires AVX-512 VNNI and VBMI";
  }
  std::mt19937 rng(345);
  std::normal_distribution<float> gaussian;
  for (size_t dim :
       {1, 17, 31, 32, 63, 64, 65, 128, 129, 960, 1297, 4096, 65536}) {
    SCOPED_TRACE(dim);
    const size_t padded = (dim + 31) / 32 * 32;
    std::vector<float> query(dim), point(dim), rotated(padded),
        workspace(padded * 4);
    for (auto *values : {&query, &point, &rotated}) {
      for (float &value : *values) value = gaussian(rng);
    }
    rabitqlib::BatchQuery<float> native;
    native.reset(rotated.data(), padded, workspace.data());
    std::vector<char> packet(
        rabitqlib::QGBatchDataMap<float>::data_bytes(padded));
    rabitqlib::QGBatchDataMap<float> map(packet.data(), padded);
    for (size_t i = 0; i < 4 * padded; ++i)
      map.bin_code()[i] = static_cast<uint8_t>(rng());
    for (size_t i = 0; i < 32; ++i) {
      map.f_add()[i] = gaussian(rng);
      map.f_rescale()[i] = gaussian(rng);
    }
    const float exact =
        rabitqlib::euclidean_sqr(query.data(), point.data(), dim);
    native.set_g_add(exact);
    std::array<float, 32> expected{}, actual{};
    uint32_t mask = rabitqlib::simd::qg_batch_estdist_mask_generic(
        packet.data(), native, padded, expected.data(), exact);
    symphony_qg::LookupTable view{native.lut(), native.delta(),
                                  native.sum_vl_lut(), native.k1xsumq()};
    std::vector<uint8_t> table(4 * padded);
    if (padded % 64 == 0) {
      ASSERT_TRUE(symphony_qg::prepare_direct_lut(padded, rotated.data(),
                                                  table.data(), view));
      EXPECT_TRUE(std::equal(table.begin(), table.end(), native.lut()));
      EXPECT_EQ(view.delta, native.delta());
      EXPECT_EQ(view.offset, native.sum_vl_lut());
      EXPECT_EQ(view.correction, native.k1xsumq());
    }
    float distance = 0;
    ASSERT_EQ(scan(point.data(), packet.data(), query.data(), view, dim, padded,
                   actual.data(), exact, distance),
              mask);
    EXPECT_EQ(distance, exact);
    for (size_t i = 0; i < 32; ++i) {
      EXPECT_NEAR(expected[i], actual[i],
                  1e-5f * std::max(1.f, std::abs(expected[i])));
    }
  }
}

TEST(SymphonyQGKernel, CompressedVertexAndEdgeScoresMatchDecodedObjects) {
  std::mt19937 rng(431);
  std::normal_distribution<float> gaussian;
  for (unsigned bits : {4, 16}) {
    const auto fused = symphony_qg::select_fused_scan(bits);
    const auto edges = symphony_qg::select_edge_scan();
    if (!edges) GTEST_SKIP() << "Requires AVX-512 VNNI and VBMI";
    const auto fp16_distance = turbo::get_asymmetric_distance_func(
        turbo::MetricType::kSquaredEuclidean, turbo::DataType::kFp16);
    ASSERT_NE(nullptr, fp16_distance);
    for (size_t dim :
         {1, 17, 31, 32, 33, 63, 64, 65, 96, 544, 960, 992, 65536}) {
      SCOPED_TRACE(::testing::Message()
                   << "bits " << bits << ", dimension " << dim);
      const size_t padded = (dim + 31) / 32 * 32;
      std::vector<float> query(padded), rotated(padded), point(dim),
          workspace(padded * 4);
      for (auto *row : {&query, &rotated, &point})
        for (float &x : *row) x = gaussian(rng);
      rabitqlib::BatchQuery<float> native;
      native.reset(rotated.data(), padded, workspace.data());
      symphony_qg::LookupTable lut{native.lut(), native.delta(),
                                   native.sum_vl_lut(), native.k1xsumq(), 17.f};
      std::vector<char> object(bits == 4 ? padded / 2 + 8 : dim * 2);
      float expected;
      if (bits == 4) {
        rabitqlib::ExDataMap<float> code(object.data(), padded, 4);
        for (size_t i = 0; i < padded / 2; ++i)
          code.ex_code()[i] = static_cast<uint8_t>(rng());
        code.f_add_ex() = 1.3f;
        code.f_rescale_ex() = -0.875f;
        expected = rabitqlib::quant::full_est_dist(
            code.ex_code(), rotated.data(), rabitqlib::select_excode_ipfunc(4),
            padded, 4, 1.3f, -0.875f, lut.centroid_distance, lut.correction);
      } else {
        turbo::fp16::pack(point.data(), object.data(), dim);
        for (size_t j = 0; j < dim; ++j)
          point[j] = turbo::fp16::decode(object.data() + 2 * j);
        expected = rabitqlib::euclidean_sqr(query.data(), point.data(), dim);
      }
      std::vector<char> packet(
          rabitqlib::QGBatchDataMap<float>::data_bytes(padded));
      rabitqlib::QGBatchDataMap<float> code(packet.data(), padded);
      for (size_t i = 0; i < padded * 4; ++i)
        code.bin_code()[i] = static_cast<uint8_t>(rng());
      for (size_t i = 0; i < 32; ++i) {
        code.f_add()[i] = gaussian(rng);
        code.f_rescale()[i] = gaussian(rng);
      }
      alignas(64) std::array<float, 32> actual{}, reference{};
      float distance;
      uint32_t mask;
      if (bits == 16) {
        distance = fp16_distance(query.data(), object.data(), dim);
        mask = edges(packet.data(), lut, padded, actual.data(), expected,
                     distance);
      } else {
        ASSERT_NE(nullptr, fused);
        mask = fused(object.data(), packet.data(), rotated.data(), lut, padded,
                     padded, actual.data(), expected, distance);
      }
      ASSERT_NEAR(expected, distance,
                  1e-5f * std::max(1.f, std::abs(expected)));
      native.set_g_add(distance);
      const auto expected_mask = rabitqlib::simd::qg_batch_estdist_mask_generic(
          packet.data(), native, padded, reference.data(), expected);
      EXPECT_EQ(mask, expected_mask);
      for (size_t lane = 0; lane < 32; ++lane)
        EXPECT_NEAR(actual[lane], reference[lane],
                    1e-5f * std::max(1.f, std::abs(reference[lane])));
    }
  }
}

TEST(SymphonyQGKernel, Fp16SearchReturnsTheSelectedTurboDistance) {
  constexpr size_t dim = 97;
  const auto distance = turbo::get_asymmetric_distance_func(
      turbo::MetricType::kSquaredEuclidean, turbo::DataType::kFp16);
  ASSERT_NE(nullptr, distance);
  std::mt19937 rng(431);
  std::normal_distribution<float> gaussian;
  std::array<float, dim> query;
  for (float &v : query) v = gaussian(rng);

  // Exercise the small-index scan, graph expansion and selective-filter fill.
  for (uint32_t count : {19u, 97u}) {
    SymphonyQGEntity index;
    index.dimension = dim;
    index.storage_bits = 16;
    index.random_init = true;
    index.vectors.resize(count * dim);
    for (float &v : index.vectors) v = gaussian(rng);
    SymphonyQGAlgorithm::build(index, 32, 1);

    SymphonyQGScratch scratch;
    std::vector<std::pair<uint32_t, float>> results;
    for (uint32_t mod : {1u, 7u}) {
      SymphonyQGAlgorithm::search(
          index, query.data(), 10, 16,
          [mod](uint32_t id) { return id % mod != 0; }, scratch, results);
      ASSERT_EQ(std::min(10u, (count + mod - 1) / mod), results.size());
      for (const auto &[id, score] : results) {
        EXPECT_EQ(id % mod, 0u);
        EXPECT_EQ(distance(query.data(), index.encoded_object(id), dim), score);
      }
    }
  }
}

TEST(SymphonyQGKernel, DistanceRatioChecksTheNextUnexpandedEstimate) {
  constexpr size_t dim = 64;
  SymphonyQGEntity index;
  index.dimension = dim;
  index.random_init = true;
  std::mt19937 rng(419);
  std::normal_distribution<float> gaussian;
  index.vectors.resize(193 * dim);
  for (float &v : index.vectors) v = gaussian(rng);
  SymphonyQGAlgorithm::build(index, 32, 1);

  // Querying the entry has zero exact distance. Give all its neighbors a
  // positive estimate so the next expansion must trip the ratio cutoff.
  const size_t stride = rabitqlib::QGBatchDataMap<float>::data_bytes(dim) +
                        SymphonyQGEntity::kDegree * sizeof(uint32_t);
  rabitqlib::QGBatchDataMap<float> packet(
      index.edges.data() + index.entry_point * stride, dim);
  for (size_t i = 0; i < SymphonyQGEntity::kDegree; ++i) {
    packet.f_add()[i] = 1.0f;
    packet.f_rescale()[i] = 0.0f;
  }

  SymphonyQGScratch scratch;
  for (size_t ef : {16, 160}) {
    for (float ratio : {1.0f, 0.0f}) {
      SCOPED_TRACE(::testing::Message() << "ef " << ef << ", ratio " << ratio);
      size_t expanded = 0;
      std::vector<std::pair<uint32_t, float>> results;
      SymphonyQGAlgorithm::search(
          index, index.vector(index.entry_point), 1, ef,
          [&](uint32_t) {
            ++expanded;
            return false;
          },
          scratch, results, ratio);
      ASSERT_EQ(1u, results.size());
      EXPECT_EQ(index.entry_point, results.front().first);
      EXPECT_EQ(0.0f, results.front().second);
      if (ratio) {
        EXPECT_EQ(1u, expanded);
      } else {
        EXPECT_GT(expanded, 1u);
      }
    }
  }
}

TEST(SymphonyQGKernel, EqualDistanceGraphResultsPreferTheLatestVisit) {
  constexpr size_t count = 193, dim = 65;
  std::array<float, dim> zero{};
  SymphonyQGScratch scratch;
  for (unsigned bits : {0, 4, 16}) {
    SymphonyQGEntity index;
    index.dimension = dim;
    index.storage_bits = bits;
    index.random_init = true;
    index.seed = 179;
    index.vectors.resize(count * dim, 0);
    SymphonyQGAlgorithm::build(index, 1, 1);
    if (bits) index.vectors.clear();
    ASSERT_TRUE(index.prepare());
    for (size_t k : {10, 64, 65, 96, 192}) {
      SCOPED_TRACE(::testing::Message() << "bits " << bits << ", top-k " << k);
      rabitqlib::buffer::SearchBuffer<float> expected(k);
      std::array<bool, count> was_expanded{};
      std::vector<std::pair<uint32_t, float>> results;
      SymphonyQGAlgorithm::search(
          index, zero.data(), k, count,
          [&](uint32_t id) {
            EXPECT_FALSE(was_expanded[id]) << id;
            was_expanded[id] = true;
            expected.insert(id, 0);
            return false;
          },
          scratch, results);
      ASSERT_EQ(k, results.size());
      for (size_t i = 0; i < k; ++i) {
        EXPECT_EQ(expected.data()[i].id, results[i].first);
        EXPECT_EQ(0.0f, results[i].second);
      }
    }
  }
}

}  // namespace zvec::core
