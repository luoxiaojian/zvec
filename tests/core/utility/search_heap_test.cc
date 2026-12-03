// Copyright 2025-present the zvec project
//
// Licensed under the Apache License, Version 2.0 (the "License");
// you may not use this file except in compliance with the License.
// You may obtain a copy of the License at
//
//     http://www.apache.org/licenses/LICENSE-2.0
//
// Unless required by applicable law or agreed to in writing, software
// distributed under the License is distributed on an "AS IS" BASIS,
// WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
// See the License for the specific language governing permissions and
// limitations under the License.
#include "utility/search_heap.h"
#include <cstdlib>
#include <numeric>
#include <string_view>
#include <type_traits>
#include <vector>
#include <ailego/internal/cpu_features.h>
#include <gtest/gtest.h>

namespace zvec::core {
namespace {

using TopkHeap = SearchHeap::TopkHeap;

TEST(SearchHeap, ReusesSelectedTopkAndExportsInDistanceOrder) {
  SearchHeap heap;
  auto &topk = heap.reset<TopkHeap>(3);
  topk.emplace(30, 3.0f);
  topk.emplace(10, 1.0f);
  topk.emplace(20, 2.0f);
  const void *storage = topk.container().data();

  std::vector<uint32_t> ids;
  heap.for_each_sorted(2, [&](uint32_t id, float) {
    ids.push_back(id);
    return true;
  });
  EXPECT_EQ((std::vector<uint32_t>{10, 20}), ids);

  auto &reset = heap.reset<TopkHeap>(2);
  EXPECT_EQ(&topk, &reset);
  EXPECT_EQ(storage, reset.container().data());
  EXPECT_TRUE(reset.empty());
  EXPECT_EQ(2U, reset.limit());
}

TEST(SearchHeap, ExportsLinearPoolWithoutMaterializingTopk) {
  SearchHeap heap;
  auto &pool = heap.reset<LinearPool<float>>(3, 4);
  const uint32_t input_ids[] = {30, 10, 20, 40};
  const float distances[] = {3.0f, 1.0f, 2.0f, 4.0f};
  pool.push_block(distances, input_ids, 4);

  std::vector<uint32_t> ids;
  heap.for_each_sorted(3, [&](uint32_t id, float) {
    ids.push_back(id);
    return true;
  });
  EXPECT_EQ((std::vector<uint32_t>{10, 20, 30}), ids);

  heap.dispatch([&](auto &active) {
    EXPECT_TRUE(
        (std::is_same_v<std::decay_t<decltype(active)>, LinearPool<float>>));
    EXPECT_EQ(static_cast<void *>(&pool), static_cast<void *>(&active));
  });
}

TEST(SearchHeap, SelectsGraphPoolAtWindowBoundaries) {
  SearchHeap heap;
  for (size_t capacity : {4, 64, 65, 128, 129, 98304, 98305}) {
    SCOPED_TRACE(capacity);
    heap.reset_pool(capacity, 8);
    const auto backend = select_graph_beam(capacity);
    heap.dispatch([&](auto &active) {
      using Heap = std::decay_t<decltype(active)>;
      EXPECT_EQ(backend == GraphBeamBackend::LinearPool,
                (std::is_same_v<Heap, LinearPool<float>>));
      EXPECT_EQ(backend == GraphBeamBackend::BlockHeap,
                (std::is_same_v<Heap, BlockHeap>));
#if defined(ZVEC_GRAPH_BEAM_HAVE_AVX512)
      EXPECT_EQ(backend == GraphBeamBackend::Flat,
                (std::is_same_v<Heap, FlatBeam>));
      EXPECT_EQ(backend == GraphBeamBackend::Block,
                (std::is_same_v<Heap, BlockBeam>));
#endif
#if defined(ZVEC_GRAPH_BEAM_HAVE_AVX2)
      EXPECT_EQ(backend == GraphBeamBackend::FlatAvx2,
                (std::is_same_v<Heap, FlatBeamAvx2>));
      EXPECT_EQ(backend == GraphBeamBackend::BlockAvx2,
                (std::is_same_v<Heap, BlockBeamAvx2>));
#endif
#if defined(ZVEC_GRAPH_BEAM_NEON)
      EXPECT_EQ(backend == GraphBeamBackend::FlatNeon,
                (std::is_same_v<Heap, FlatBeamNeon>));
      EXPECT_EQ(backend == GraphBeamBackend::BlockNeon,
                (std::is_same_v<Heap, BlockBeamNeon>));
#endif
      EXPECT_EQ(capacity, SearchHeap::capacity(active));
      EXPECT_EQ(0U, static_cast<size_t>(active.size()));
    });
  }
}

TEST(SearchHeap, SimdPolicyUsesLayoutWithinItsWindow) {
  using Backend = GraphBeamBackend;
  const Backend first = select_graph_beam(1);
  Backend block;
  size_t last_flat;
  switch (first) {
    case Backend::Flat:
      block = Backend::Block;
      last_flat = 128;
      break;
    case Backend::FlatAvx2:
      block = Backend::BlockAvx2;
      last_flat = 64;
      break;
    case Backend::FlatNeon:
      block = Backend::BlockNeon;
      last_flat = 128;
      break;
    default:
      EXPECT_EQ(first, select_graph_beam(98305));
      return;
  }
  EXPECT_EQ(first, select_graph_beam(last_flat));
  EXPECT_EQ(block, select_graph_beam(last_flat + 1));
  EXPECT_EQ(block, select_graph_beam(98304));
  EXPECT_EQ(
      first == Backend::FlatNeon ? Backend::LinearPool : Backend::BlockHeap,
      select_graph_beam(98305));
}

TEST(SearchHeap, ExportsExpandedGraphCandidatesAndStopsAtCallbackLimit) {
  SearchHeap heap;
  for (size_t capacity : {4, 98304, 98305, 98304}) {
    SCOPED_TRACE(capacity);
    heap.reset_pool(capacity, 3);
    ASSERT_EQ(0U, heap.size());
    const uint32_t ids[] = {30, 10, 20};
    const float distances[] = {3.0f, 1.0f, 2.0f};
    heap.dispatch([&](auto &active) {
      using Heap = std::decay_t<decltype(active)>;
      if constexpr (!std::is_same_v<Heap, TopkHeap>) {
        active.push_block(distances, ids, 3);
        ASSERT_TRUE(active.has_next());
        EXPECT_EQ(10U, static_cast<uint32_t>(active.pop()));
        const uint32_t closer = 5;
        const float distance = 0.5f;
        active.push_block(&distance, &closer, 1);
        ASSERT_TRUE(active.has_next());
        uint32_t next = UINT32_MAX;
        EXPECT_EQ(closer, static_cast<uint32_t>(active.pop_with_next(&next)));
        EXPECT_EQ(20U, next);
      }
    });
    std::vector<uint32_t> visited;
    heap.for_each_sorted(3, [&](uint32_t id, float score) {
      visited.push_back(id);
      EXPECT_FLOAT_EQ(static_cast<float>(id) / 10, score);
      return visited.size() < 2;
    });
    EXPECT_EQ((std::vector<uint32_t>{5, 10}), visited);
  }
  heap.clear();
  EXPECT_EQ(0U, heap.size());
}

TEST(SearchHeap, WideFallbackRetainsBestCandidatesAfterExpansion) {
  constexpr uint32_t kEf = 100000;
  std::vector<uint32_t> ids(kEf);
  std::vector<float> scores(kEf);
  std::iota(ids.begin(), ids.end(), 0U);
  std::iota(scores.begin(), scores.end(), 0.0f);

  SearchHeap heap;
  heap.reset_pool(kEf, 8);
  heap.dispatch([&](auto &pool) {
    using Pool = std::decay_t<decltype(pool)>;
    if constexpr (std::is_same_v<Pool, BlockHeap> ||
                  std::is_same_v<Pool, LinearPool<float>>) {
      pool.push_block(scores.data(), ids.data(), kEf);
      ASSERT_EQ(kEf, static_cast<uint32_t>(pool.size()));
      EXPECT_EQ(0U, static_cast<uint32_t>(pool.pop()));

      const float updates[] = {-1, kEf, -2, kEf, -3, kEf, -4, kEf};
      uint32_t new_ids[8];
      std::iota(new_ids, new_ids + 8, kEf);
      pool.push_block(updates, new_ids, 8);
      ASSERT_TRUE(pool.has_next());
      uint32_t next = UINT32_MAX;
      EXPECT_EQ(kEf + 6, static_cast<uint32_t>(pool.pop_with_next(&next)));
      EXPECT_EQ(kEf + 4, next);
    } else {
      FAIL() << "Expected a legacy pool for this window";
    }
  });

  ASSERT_EQ(kEf, heap.size());
  uint32_t rank = 0;
  heap.for_each_sorted(kEf, [&](uint32_t id, float score) {
    const uint32_t expected_id = rank < 4 ? kEf + 2 * (3 - rank) : rank - 4;
    if (id != expected_id || score != static_cast<float>(rank) - 4) {
      ADD_FAILURE() << "Unexpected candidate at rank " << rank << ": " << id
                    << ", " << score;
      return false;
    }
    ++rank;
    return true;
  });
  EXPECT_EQ(kEf, rank);
}

// Run the same release binary under each CPU profile. An explicit expectation
// makes a missing kernel or an unexpected fallback fail the test.
template <typename ExpectedBeam>
void exercise_selected_beam(size_t capacity) {
  SCOPED_TRACE(capacity);
  SearchHeap heap;
  heap.reset_pool(capacity, 16);
  heap.dispatch([&](auto &active) {
    if constexpr (std::is_same_v<std::decay_t<decltype(active)>,
                                 ExpectedBeam>) {
      const float scores[] = {9, 6, 8, 7, 0, 3, 2, 5, 4, 1};
      const uint32_t ids[] = {19, 16, 18, 17, 10, 13, 12, 15, 14, 11};
      active.push_block(scores, ids, 10);
      uint32_t next = 0;
      EXPECT_EQ(10U, active.pop_with_next(&next));
      EXPECT_EQ(11U, next);
    } else {
      FAIL() << "The query selected an unexpected graph beam";
    }
  });
  size_t retained = 0;
  heap.for_each_sorted(10, [&](uint32_t id, float score) {
    EXPECT_EQ(10U + retained, id);
    EXPECT_FLOAT_EQ(static_cast<float>(retained), score);
    ++retained;
    return true;
  });
  EXPECT_EQ(10U, retained);
}

TEST(SearchHeap, ExecutesBeamForExpectedCpu) {
  const char *expected = std::getenv("ZVEC_TEST_EXPECT_BEAM_ISA");
  if (!expected) GTEST_SKIP() << "Requires an explicit target CPU profile";
#if defined(ZVEC_GRAPH_BEAM_NEON)
  ASSERT_STREQ("NEON", expected);
  ASSERT_TRUE(ailego::internal::CpuFeatures::static_flags_.NEON);
  exercise_selected_beam<FlatBeamNeon>(128);
  exercise_selected_beam<BlockBeamNeon>(129);
  exercise_selected_beam<LinearPool<float>>(100000);
#elif defined(ZVEC_GRAPH_BEAM_HAVE_AVX2) && defined(ZVEC_GRAPH_BEAM_HAVE_AVX512)
  const auto &cpu = ailego::internal::CpuFeatures::static_flags_;
  const std::string_view profile(expected);
  ASSERT_TRUE(cpu.AVX2);
  if (profile == "AVX2") {
    ASSERT_FALSE(cpu.AVX512F);
    exercise_selected_beam<FlatBeamAvx2>(64);
    exercise_selected_beam<BlockBeamAvx2>(96);
  } else if (profile == "AVX512") {
    ASSERT_TRUE(cpu.AVX512F);
    exercise_selected_beam<FlatBeam>(96);
    exercise_selected_beam<BlockBeam>(129);
  } else {
    FAIL() << "Unknown target CPU profile: " << expected;
  }
  exercise_selected_beam<BlockHeap>(100000);
#else
  FAIL() << "Missing beam kernels for the requested CPU profile: " << expected;
#endif
  exercise_selected_beam<LinearPool<float>>(size_t{1} << 31);
}

}  // namespace
}  // namespace zvec::core
