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
#include <type_traits>
#include <vector>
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
  for (size_t capacity : {4, 128, 129, 98304, 98305}) {
    SCOPED_TRACE(capacity);
    heap.reset_pool(capacity, 8);
    const auto backend = select_graph_beam(capacity);
    heap.dispatch([&](auto &active) {
      using Heap = std::decay_t<decltype(active)>;
      EXPECT_EQ(backend == GraphBeamBackend::LinearPool,
                (std::is_same_v<Heap, LinearPool<float>>));
      EXPECT_EQ(backend == GraphBeamBackend::BlockHeap,
                (std::is_same_v<Heap, BlockHeap>));
      EXPECT_EQ(backend == GraphBeamBackend::Portable,
                (std::is_same_v<Heap, PortableBeam>));
      EXPECT_EQ(backend == GraphBeamBackend::Radix,
                (std::is_same_v<Heap, RadixBeam>));
#if defined(ZVEC_GRAPH_BEAM_AVX512)
      EXPECT_EQ(backend == GraphBeamBackend::Flat,
                (std::is_same_v<Heap, FlatBeam>));
      EXPECT_EQ(backend == GraphBeamBackend::Block,
                (std::is_same_v<Heap, BlockBeam>));
#endif
      EXPECT_EQ(capacity, SearchHeap::capacity(active));
      EXPECT_EQ(0U, static_cast<size_t>(active.size()));
    });
  }
}

TEST(SearchHeap, ExportsExpandedGraphCandidatesAndStopsAtCallbackLimit) {
  SearchHeap heap;
  for (size_t capacity : {4, 160}) {
    heap.reset_pool(capacity, 3);
    const uint32_t ids[] = {30, 10, 20};
    const float distances[] = {3.0f, 1.0f, 2.0f};
    heap.dispatch([&](auto &active) {
      using Heap = std::decay_t<decltype(active)>;
      if constexpr (!std::is_same_v<Heap, TopkHeap>) {
        active.push_block(distances, ids, 3);
        ASSERT_TRUE(active.has_next());
        EXPECT_EQ(10U, static_cast<uint32_t>(active.pop()));
      }
    });
    std::vector<uint32_t> visited;
    heap.for_each_sorted(3, [&](uint32_t id, float score) {
      visited.push_back(id);
      EXPECT_FLOAT_EQ(static_cast<float>(id) / 10, score);
      return visited.size() < 2;
    });
    EXPECT_EQ((std::vector<uint32_t>{10, 20}), visited);
    heap.clear();
    EXPECT_EQ(0U, heap.size());
  }
}

}  // namespace
}  // namespace zvec::core
