// Copyright 2025-present the zvec project
// SPDX-License-Identifier: Apache-2.0
#pragma once

#include <array>
#include <cstddef>
#include <cstdint>
#include <memory>
#include <vector>
#include <rabitqlib/utils/memory.hpp>
#include <zvec/turbo/turbo.h>

namespace rabitqlib {
template <typename T>
class Rotator;
}

namespace zvec::core {

struct SymphonyQGEntity {
  static constexpr size_t kDegree = 32;

  // When a 32-edge packet fills a page, arrange each vertex as two aligned
  // pages: its vector and neighbor IDs on the first, FastScan data on the next.
  static constexpr size_t kPageBytes = 4096;
  static constexpr size_t kRowFloats = 2 * kPageBytes / sizeof(float);
  using PageRows = std::vector<
      float,
      rabitqlib::memory::DefaultInitAlignedAllocator<float, kPageBytes, true>>;
  PageRows page_rows;

  uint32_t dimension{0};
  uint32_t entry_point{0};
  uint32_t storage_bits{0};
  uint32_t seed{42};
  bool random_init{false};
  using EncodedRows = std::vector<
      char, rabitqlib::memory::DefaultInitAlignedAllocator<char, 64, true>>;
  EncodedRows encoded_rows;
  size_t encoded_count{};
  std::vector<float> centroid;
  std::vector<float> vectors;
  // Each row holds the native 32-lane RaBitQ packet followed by 32 local IDs.
  std::vector<char> edges;
  std::vector<char> rotation;

  size_t size() const {
    if (storage_bits && encoded_count) return encoded_count;
    if (!page_rows.empty()) return page_rows.size() / kRowFloats;
    return dimension ? vectors.size() / dimension : 0;
  }

  const float *vector(uint32_t id) const {
    if (!page_rows.empty()) return page_rows.data() + size_t{id} * kRowFloats;
    if (vectors.empty()) return nullptr;
    return vectors.data() + static_cast<size_t>(id) * dimension;
  }

  size_t object_bytes() const {
    return storage_bits == 4
               ? padded_dimension() / 2 + 2 * sizeof(float)
               : dimension *
                     (storage_bits == 16 ? sizeof(uint16_t) : sizeof(float));
  }
  size_t aligned_object_bytes() const {
    return (object_bytes() + 63) & ~size_t{63};
  }
  size_t encoded_stride(size_t count) const;
  const char *encoded_object(uint32_t id) const {
    return encoded_rows.data() + size_t{id} * encoded_stride(encoded_count);
  }
  const char *edge_packet(uint32_t id, size_t stride) const {
    if (!page_rows.empty())
      return reinterpret_cast<const char *>(vector(id)) + kPageBytes;
    if (storage_bits) return encoded_object(id) + aligned_object_bytes();
    return edges.data() + size_t{id} * stride;
  }

  const char *neighbor_ids(uint32_t id, size_t stride,
                           size_t batch_bytes) const {
    if (!page_rows.empty())
      return reinterpret_cast<const char *>(vector(id) + dimension);
    if (storage_bits) return edge_packet(id, stride) + batch_bytes;
    return edges.data() + size_t{id} * stride + batch_bytes;
  }

  bool use_page_rows(size_t count) const;

  size_t padded_dimension() const {
    return ((static_cast<size_t>(dimension) + 31) / 32) * 32;
  }

  // Validate all persisted sections before publishing an immutable searcher.
  bool prepare();

 private:
  friend class SymphonyQGAlgorithm;
  bool valid_vectors() const;
  struct Landmarks {
    static constexpr size_t kCoordinates = 64;
    static constexpr size_t kCount = 32;
    size_t coordinates{};
    std::array<size_t, kCoordinates> positions{};
    std::array<uint32_t, kCount> ids{};
    std::array<std::array<float, kCoordinates>, kCount> projections{};
    uint32_t select(const float *query, uint32_t entry) const;
  };
  turbo::AsymmetricDistanceFunc flat_distance_{};
  std::shared_ptr<const Landmarks> landmarks_;
  std::shared_ptr<const rabitqlib::Rotator<float>> rotator_;
};

}  // namespace zvec::core
