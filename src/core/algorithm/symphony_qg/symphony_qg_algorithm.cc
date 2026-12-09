// Copyright 2025-present the zvec project
// SPDX-License-Identifier: Apache-2.0
#include "symphony_qg_algorithm.h"
#include <algorithm>
#include <array>
#include <cstring>
#include <limits>
#include <numeric>
#include <stdexcept>
#include <type_traits>
#include "rabitqlib/core/encoder.hpp"
#include "rabitqlib/core/rotator.hpp"
#include "rabitqlib/fastscan/data_layout.hpp"
#include "rabitqlib/fastscan/detail/estimator_dispatch.hpp"
#include "rabitqlib/fastscan/query.hpp"
#include "rabitqlib/index/detail/buffer.hpp"
#include "rabitqlib/index/detail/visited_set.hpp"
#include "rabitqlib/utils/bitops.hpp"
#include "rabitqlib/utils/packed.hpp"
#include "rabitqlib/utils/space.hpp"
#include "turbo/distance/common/fp16.h"
#include "utility/search_heap.h"
#include "symphony_qg_fused.h"
#include "zvec_rabitq_qg_build.h"

namespace zvec::core {

struct SymphonyQGScratch::Buffers {
  std::vector<float, rabitqlib::memory::AlignedAllocator<float>> rotated;
  std::vector<float> lut;
  std::vector<uint8_t, rabitqlib::memory::AlignedAllocator<uint8_t>> lut_bytes;
  alignas(64) std::array<float, SymphonyQGEntity::kDegree> estimates;
  rabitqlib::BatchQuery<float> query;
  rabitqlib::buffer::SearchBuffer<float> ranked;
  size_t result_limit{};
  struct Hit {
    uint32_t id;
    float distance;
    uint32_t arrival;
    bool operator<(const Hit &other) const {
      // Native lower_bound insertion puts the latest equal score first.
      return distance != other.distance ? distance < other.distance
                                        : arrival > other.arrival;
    }
  };
  std::vector<Hit> heap;
  SearchHeap candidates;

  struct VisitCache {
    rabitqlib::VisitedSet table;
    size_t count{};
  };
  std::array<VisitCache, 3> visits;
  rabitqlib::VisitedSet &reset_visits(size_t count, size_t ef) {
    // Hash collisions use the native exact overflow set. A narrow query does
    // less clearing with 512 or 1024 direct buckets, even on a million rows.
    // Keep each table across calls when a thread alternates search widths.
    const size_t band = ef <= 32 ? 0 : (ef <= 128 ? 1 : 2);
    auto &cache = visits[band];
    if (cache.count != count) {
      const size_t hint = std::min(count / 10, band == 0   ? size_t{256}
                                               : band == 1 ? size_t{1024}
                                                           : count);
      cache.table.initialize(count, hint);
      cache.count = count;
    } else {
      cache.table.clear();
    }
    return cache.table;
  }
};

SymphonyQGScratch::SymphonyQGScratch()
    : buffers_(std::make_unique<Buffers>()) {}
SymphonyQGScratch::~SymphonyQGScratch() = default;

void SymphonyQGAlgorithm::build(SymphonyQGEntity &entity,
                                uint32_t ef_construction, size_t threads,
                                const RunWorkers &run_workers) {
  if (!entity.valid_vectors() || !ef_construction || !threads) {
    throw std::invalid_argument(
        "Invalid SymphonyQG build parameters or vectors");
  }
  const size_t count = entity.vectors.size() / entity.dimension;
  if (entity.size() != count || !entity.page_rows.empty()) {
    throw std::invalid_argument("Missing SymphonyQG build vectors");
  }
  entity.encoded_count = entity.storage_bits ? count : 0;
  entity.edges.clear();
  entity.rotation.clear();
  entity.centroid.clear();
  const size_t step = entity.storage_bits ? entity.encoded_stride(count) : 0;
  if (step && count > entity.encoded_rows.max_size() / step)
    throw std::length_error("SymphonyQG object storage exceeds size limit");
  entity.encoded_rows.clear();
  // The native builder releases its worker/refinement workspace before
  // allocating the final encoded rows for export.
  auto allocate_rows = [&] {
    entity.encoded_rows.assign(count * step, 0);
    return entity.encoded_rows.data();
  };
  rabitqlib::zvec_qg::build(
      entity.vectors.data(), count, entity.dimension, SymphonyQGEntity::kDegree,
      ef_construction, threads, entity.seed, entity.random_init,
      entity.storage_bits, entity.entry_point, entity.edges, entity.rotation,
      entity.centroid, allocate_rows, step, entity.aligned_object_bytes(),
      turbo::fp16::pack, run_workers);
  if (!entity.prepare()) {
    throw std::runtime_error("Invalid graph produced by SymphonyQG builder");
  }
}

float SymphonyQGAlgorithm::squared_distance(const float *x, const float *y,
                                            size_t dim) {
  return rabitqlib::euclidean_sqr(x, y, dim);
}

void SymphonyQGAlgorithm::search(
    const SymphonyQGEntity &entity, const float *query, size_t k, size_t ef,
    const std::function<bool(uint32_t)> &excluded, SymphonyQGScratch &scratch,
    std::vector<std::pair<uint32_t, float>> &results, float distance_ratio,
    bool use_landmarks) {
  results.clear();
  if ((distance_ratio != 0 &&
       !(std::isfinite(distance_ratio) && distance_ratio >= 1)) ||
      (use_landmarks && entity.storage_bits == 4)) {
    throw std::invalid_argument("Invalid SymphonyQG query options");
  }
  if (!query) throw std::invalid_argument("Missing SymphonyQG query vector");
  // Integer exponent checks can be vectorized without enabling fast math.
  uint32_t invalid = 0;
  for (uint32_t i = 0; i < entity.dimension; ++i) {
    uint32_t bits;
    std::memcpy(&bits, query + i, sizeof(bits));
    invalid |= (bits & 0x7fffffffU) >= 0x7f800000U;
  }
  if (invalid) {
    throw std::invalid_argument("SymphonyQG query coordinates must be finite");
  }
  k = std::min(k, entity.size());
  if (!k) return;

  auto &work = *scratch.buffers_;
  // The small sorted result pool puts the most recently expanded vertex first
  // on equal scores. Larger top-k values use a heap.
  const bool has_graph = entity.size() > SymphonyQGEntity::kDegree;
  bool use_sorted_pool = k <= 64;
  const size_t padded = entity.padded_dimension();
  const size_t batch_bytes =
      rabitqlib::QGBatchDataMap<float>::data_bytes(padded);
  const size_t stride =
      batch_bytes + SymphonyQGEntity::kDegree * sizeof(uint32_t);
  const auto bits = entity.storage_bits;
  const bool page_layout = !entity.page_rows.empty();
  const size_t object_step =
      bits ? entity.encoded_stride(entity.size())
           : (page_layout ? 2 * SymphonyQGEntity::kPageBytes
                          : entity.dimension * sizeof(float));
  const char *objects = bits ? entity.encoded_rows.data()
                             : reinterpret_cast<const char *>(entity.vector(0));
  const size_t byte_step = bits || page_layout ? object_step : stride;
  const auto fused = symphony_qg::select_fused_scan(bits);
  const auto edge_scan = bits == 16 ? symphony_qg::select_edge_scan() : nullptr;
  const auto flat_distance = entity.flat_distance_;
  symphony_qg::LookupTable table;
  const auto ip4 = bits == 4 ? rabitqlib::select_excode_ipfunc(4) : nullptr;
  if (entity.rotator_) {
    ef = std::clamp(ef, k, entity.size());
    work.rotated.resize(padded);
    work.lut.resize(4 * padded);
    entity.rotator_->rotate(query, work.rotated.data());
    if (has_graph) {
      if (fused || edge_scan) work.lut_bytes.resize(padded * 4);
      if (!(fused || edge_scan) ||
          !symphony_qg::prepare_direct_lut(padded, work.rotated.data(),
                                           work.lut_bytes.data(), table)) {
        work.query.reset(work.rotated.data(), padded, work.lut.data());
        table = {work.query.lut(), work.query.delta(), work.query.sum_vl_lut(),
                 work.query.k1xsumq()};
      }
    } else {
      table.correction =
          std::accumulate(work.rotated.begin(), work.rotated.end(), 0.0f) *
          -0.5f;
    }
    if (bits == 4)
      table.centroid_distance =
          squared_distance(work.rotated.data(), entity.centroid.data(), padded);
  }
  auto score = [&](uint32_t id) {
    const char *object = objects + id * object_step;
    if (bits == 16) return flat_distance(query, object, entity.dimension);
    if (bits == 4) {
      rabitqlib::ConstExDataMap<float> data(object, padded, 4);
      return rabitqlib::quant::full_est_dist(
          data.ex_code(), work.rotated.data(), ip4, padded, 4, data.f_add_ex(),
          data.f_rescale_ex(), table.centroid_distance, table.correction);
    }
    return squared_distance(query, reinterpret_cast<const float *>(object),
                            entity.dimension);
  };
  if (!has_graph) {
    for (uint32_t id = 0; id < entity.size(); ++id)
      if (!excluded || !excluded(id)) results.emplace_back(id, score(id));
    std::sort(results.begin(), results.end(), [](const auto &a, const auto &b) {
      if (std::isnan(a.second) != std::isnan(b.second))
        return !std::isnan(a.second);
      if (a.second < b.second) return true;
      if (b.second < a.second) return false;
      return a.first < b.first;
    });
    if (results.size() > k) results.resize(k);
    return;
  }
  auto &visited = work.reset_visits(entity.size(), ef);
  if (use_sorted_pool && k != work.result_limit) {
    work.ranked.resize(k);
    work.result_limit = k;
  } else {
    work.ranked.clear();
  }
  work.heap.clear();
  uint32_t arrival = 0;
  auto consider = [&](uint32_t id, float distance) {
    if (!use_sorted_pool && std::isnan(distance)) {
      // Intermediate math can overflow for finite coordinates. The reference
      // insertion order remains defined there, unlike a heap's strict ordering.
      std::sort(
          work.heap.begin(), work.heap.end(),
          [](const auto &a, const auto &b) { return a.arrival < b.arrival; });
      work.ranked.resize(k);
      work.result_limit = k;
      for (const auto &hit : work.heap)
        work.ranked.insert(hit.id, hit.distance);
      work.heap.clear();
      use_sorted_pool = true;
    }
    if (use_sorted_pool) {
      work.ranked.insert(id, distance);
      return;
    }
    // A max-heap keeps large top-k insertions logarithmic while reproducing
    // the reference pool's ranking of duplicate vectors and equal distances.
    SymphonyQGScratch::Buffers::Hit hit{id, distance, arrival++};
    if (work.heap.size() == k) {
      if (!(hit < work.heap.front())) return;
      std::pop_heap(work.heap.begin(), work.heap.end());
      work.heap.pop_back();
    }
    work.heap.push_back(hit);
    std::push_heap(work.heap.begin(), work.heap.end());
  };
  auto result_size = [&] {
    return use_sorted_pool ? work.ranked.size() : work.heap.size();
  };
  {
    const char *packets = entity.edge_packet(0, stride);
    const char *ids = entity.neighbor_ids(0, stride, batch_bytes);
    const size_t object_lines =
        std::min<size_t>(10, (entity.object_bytes() + 63) / 64);
    auto prefetch_front = [&](uint32_t id) {
      const auto *object =
          reinterpret_cast<const char *>(objects + id * object_step);
      if (page_layout) {
        rabitqlib::memory::mem_prefetch_l2(object, 6);
        rabitqlib::memory::mem_prefetch_l2(
            object + SymphonyQGEntity::kPageBytes, 4);
      } else {
        rabitqlib::memory::mem_prefetch_l2(object, object_lines);
        rabitqlib::memory::prefetch_l2(packets + id * byte_step);
      }
    };
    auto prefetch_predicted = [&](uint32_t id) {
      const auto *object =
          reinterpret_cast<const char *>(objects + id * object_step);
      if (page_layout) {
        rabitqlib::memory::mem_prefetch_l2(object, 10);
      } else {
        rabitqlib::memory::mem_prefetch_l2(object, object_lines);
      }
    };

    const size_t dim = bits == 4 ? padded : entity.dimension;
    const float *object_query = bits == 4 ? work.rotated.data() : query;
    const uint32_t entry =
        use_landmarks && entity.landmarks_
            ? entity.landmarks_->select(work.rotated.data(), entity.entry_point)
            : entity.entry_point;
    const bool prefetch_half = bits == 16 && ef >= 100;
    auto traverse = [&](auto &beam) {
      using Beam = std::decay_t<decltype(beam)>;
      const float initial = std::numeric_limits<float>::max();
      beam.push_block(&initial, &entry, 1);
      while (beam.has_next()) {
        float threshold =
            beam.size() == beam.capacity() ? beam.top_dist() : initial;
        if (distance_ratio && result_size() == k) {
          const float kth = use_sorted_pool ? work.ranked.top_dist()
                                            : work.heap.front().distance;
          if (kth >= 0) {
            const float limit = kth * distance_ratio;
            if (beam.peek().second > limit) break;
            threshold = std::min(threshold, limit);
          }
        }
        const uint32_t id = beam.pop();
        visited.set(id);
        const char *packet = packets + id * byte_step;
        if (prefetch_half && beam.has_next()) {
          rabitqlib::memory::mem_prefetch_l2(
              objects + beam.peek().first * object_step, 2);
        }
        float distance;
        uint32_t lanes;
        if (fused) {
          lanes =
              fused(objects + id * object_step, packet, object_query, table,
                    dim, padded, work.estimates.data(), threshold, distance);
        } else {
          distance = score(id);
          if (edge_scan) {
            lanes = edge_scan(packet, table, padded, work.estimates.data(),
                              threshold, distance);
          } else {
            work.query.set_g_add(distance);
            lanes = rabitqlib::simd::qg_batch_estdist_mask(
                packet, work.query, padded, work.estimates.data(), threshold);
          }
        }
        rabitqlib::detail::ConstPackedArrayView<uint32_t> neighbors(
            ids + id * byte_step);
        uint32_t keys[SymphonyQGEntity::kDegree];
        float estimates[SymphonyQGEntity::kDegree];
        int32_t count = 0;
        // Several edges can queue the same vertex. Advance past expanded
        // heads before choosing the next vertex to prefetch. Every neighbor
        // inserted below is checked against the same visited set.
        while (beam.has_next() && visited.get(beam.peek().first)) beam.pop();
        float next = initial;
        uint32_t predicted = UINT32_MAX;
        if (beam.has_next()) {
          const auto [next_id, next_distance] = beam.peek();
          next = next_distance;
          prefetch_front(next_id);
        }
        while (lanes) {
          const auto lane = rabitqlib::bitops::countr_zero32(lanes);
          lanes &= lanes - 1;
          const uint32_t neighbor = neighbors[lane];
          if (visited.get(neighbor)) continue;
          float estimate = work.estimates[lane];
          if constexpr (std::is_same_v<Beam, BlockHeap> ||
                        std::is_same_v<Beam, LinearPool<float>>) {
            // Overflow in FastScan can yield NaN even for finite input. Give
            // the legacy pools the same ordering as the Turbo beams.
            if (std::isnan(estimate))
              estimate = std::numeric_limits<float>::infinity();
          }
          if (estimate < next) {
            next = estimate;
            predicted = neighbor;
          }
          keys[count] = neighbor;
          estimates[count++] = estimate;
        }
        // The batch may contain several successively closer neighbors.
        // Prefetch its best one after comparing all eligible lanes.
        if (predicted != UINT32_MAX) prefetch_predicted(predicted);
        if (count) beam.push_block(estimates, keys, count);
        if (!excluded || !excluded(id)) consider(id, distance);
      }
    };
    work.candidates.reset_pool(ef, SymphonyQGEntity::kDegree);
    work.candidates.dispatch([&](auto &pool) {
      using Pool = std::decay_t<decltype(pool)>;
      if constexpr (!std::is_same_v<Pool, SearchHeap::TopkHeap>) traverse(pool);
    });
    if (result_size() < k) {
      // Try the retained candidates' neighbors in native score order before
      // retrying the stored entry or filling a highly selective filter.
      std::vector<uint32_t> ids_to_expand;
      if (use_sorted_pool) {
        for (size_t i = 0; i < work.ranked.size(); ++i)
          ids_to_expand.push_back(work.ranked.data()[i].id);
      } else {
        auto snapshot = work.heap;
        std::sort_heap(snapshot.begin(), snapshot.end());
        for (const auto &candidate : snapshot)
          ids_to_expand.push_back(candidate.id);
      }
      for (uint32_t candidate : ids_to_expand) {
        rabitqlib::detail::ConstPackedArrayView<uint32_t> neighbors(
            ids + candidate * byte_step);
        for (size_t lane = 0; lane < SymphonyQGEntity::kDegree; ++lane) {
          const uint32_t id = neighbors[lane];
          if (!visited.get(id)) {
            visited.set(id);
            if (!excluded || !excluded(id)) consider(id, score(id));
          }
        }
        if (result_size() == k) break;
      }
      if (result_size() < k && entry != entity.entry_point) {
        search(entity, query, k, ef, excluded, scratch, results, distance_ratio,
               false);
        return;
      }
    }
  }

  // A selective filter or disconnected component may have fewer than k graph
  // hits.
  if (result_size() < k) {
    for (uint32_t id = 0; id < entity.size(); ++id) {
      if (!visited.get(id) && (!excluded || !excluded(id))) {
        consider(id, score(id));
      }
    }
  }
  if (use_sorted_pool) {
    for (size_t i = 0; i < work.ranked.size(); ++i) {
      const auto &row = work.ranked.data()[i];
      results.emplace_back(row.id, row.distance);
    }
  } else {
    std::sort_heap(work.heap.begin(), work.heap.end());
    for (const auto &hit : work.heap)
      results.emplace_back(hit.id, hit.distance);
  }
}

}  // namespace zvec::core
