// Copyright 2025-present the zvec project
// SPDX-License-Identifier: Apache-2.0
#include "symphony_qg_entity.h"
#include <algorithm>
#include <cmath>
#include <cstring>
#include <numeric>
#include <random>
#include "rabitqlib/core/data_layout.hpp"
#include "rabitqlib/core/rotator.hpp"
#include "rabitqlib/fastscan/data_layout.hpp"
#include "rabitqlib/index/detail/buffer.hpp"
#include "rabitqlib/utils/packed.hpp"
#include "rabitqlib/utils/space.hpp"
#include "turbo/distance/common/fp16.h"

namespace zvec::core {

bool SymphonyQGEntity::use_page_rows(size_t count) const {
  return !storage_bits && count > kDegree &&
         rabitqlib::QGBatchDataMap<float>::data_bytes(padded_dimension()) ==
             kPageBytes &&
         dimension * sizeof(float) + kDegree * sizeof(uint32_t) <= kPageBytes;
}

size_t SymphonyQGEntity::encoded_stride(size_t count) const {
  return aligned_object_bytes() +
         (count <= kDegree ? 0
                           : rabitqlib::QGBatchDataMap<float>::data_bytes(
                                 padded_dimension()) +
                                 kDegree * sizeof(uint32_t));
}

bool SymphonyQGEntity::valid_vectors() const {
  if (!dimension ||
      dimension > rabitqlib::rotator_impl::FhtKacRotator::kMaxDim ||
      (storage_bits != 0 && storage_bits != 4 && storage_bits != 16) ||
      size() >= rabitqlib::buffer::kSearchBufferMaxPointCount)
    return false;
  if (page_rows.empty()) {
    if (vectors.size() % dimension ||
        (!vectors.empty() && vectors.size() / dimension != size()))
      return false;
  } else if (page_rows.size() % kRowFloats || !use_page_rows(size()) ||
             !vectors.empty() || !edges.empty())
    return false;
  const size_t raw_count =
      page_rows.empty() ? vectors.size() / dimension : size();
  for (size_t i = 0; i < raw_count; ++i) {
    auto row = vector(i);
    if (!std::all_of(row, row + dimension, [this](float v) {
          return storage_bits == 16 ? turbo::fp16::in_range(v)
                                    : std::isfinite(v);
        }))
      return false;
  }
  return true;
}

uint32_t SymphonyQGEntity::Landmarks::select(const float *query,
                                             uint32_t entry) const {
  alignas(64) std::array<float, kCoordinates> projected;
  for (size_t j = 0; j < coordinates; ++j) projected[j] = query[positions[j]];
  float best = std::numeric_limits<float>::infinity(), worst = 0;
  uint32_t nearest = entry;
  for (size_t i = 0; i < ids.size(); ++i) {
    const float d = rabitqlib::euclidean_sqr(
        projected.data(), projections[i].data(), coordinates);
    if (d < best) {
      best = d;
      nearest = ids[i];
    }
    worst = std::max(worst, d);
  }
  return best < worst ? nearest : entry;
}

bool SymphonyQGEntity::prepare() {
  rotator_.reset();
  landmarks_.reset();
  if (!valid_vectors()) return false;
  // SymphonyQGSupports admits squared L2. Only FP16 stores a cast flat row.
  flat_distance_ = nullptr;
  if (storage_bits == 16) {
    flat_distance_ = turbo::get_asymmetric_distance_func(
        turbo::MetricType::kSquaredEuclidean, turbo::DataType::kFp16);
    if (!flat_distance_) return false;
  }
  const size_t count = size(), padded = padded_dimension();
  const bool graph = count > kDegree;
  const size_t batch_bytes =
      rabitqlib::QGBatchDataMap<float>::data_bytes(padded);
  const size_t stride = batch_bytes + kDegree * sizeof(uint32_t);
  const auto finite = [](float x) { return std::isfinite(x); };
  if (centroid.size() != ((storage_bits == 4 && count) ? padded : 0) ||
      !std::all_of(centroid.begin(), centroid.end(), finite))
    return false;
  if (storage_bits) {
    const size_t step = encoded_stride(count);
    if (!edges.empty() || !page_rows.empty() || encoded_count != count ||
        encoded_rows.size() % step || encoded_rows.size() / step != count)
      return false;
    for (size_t i = 0; i < count; ++i) {
      const char *object = encoded_rows.data() + i * step;
      if (storage_bits == 4) {
        rabitqlib::ConstExDataMap<float> code(object, padded, 4);
        if (!finite(code.f_add_ex()) || !finite(code.f_rescale_ex()))
          return false;
      } else {
        for (size_t j = 0; j < dimension; ++j) {
          uint16_t value;
          std::memcpy(&value, object + j * 2, 2);
          if ((value & 0x7c00) == 0x7c00) return false;
        }
      }
    }
  } else if (!encoded_rows.empty() || encoded_count)
    return false;
  if (!graph) {
    if (entry_point || !edges.empty()) return false;
    if (storage_bits != 4 || !count) return rotation.empty();
  } else if (entry_point >= count ||
             (!storage_bits && page_rows.empty() &&
              (edges.size() % stride || edges.size() / stride != count)))
    return false;
  if (graph) {
    for (uint32_t id = 0; id < count; ++id) {
      rabitqlib::detail::ConstPackedArrayView<uint32_t> neighbors(
          neighbor_ids(id, stride, batch_bytes));
      for (size_t lane = 0; lane < kDegree; ++lane) {
        if (neighbors[lane] >= count) return false;
      }
    }
  }
  if (page_rows.empty() && use_page_rows(count)) {
    if (count > page_rows.max_size() / kRowFloats) return false;
    PageRows rows(count * kRowFloats);
    for (uint32_t id = 0; id < count; ++id) {
      char *row =
          reinterpret_cast<char *>(rows.data() + size_t{id} * kRowFloats);
      const size_t vec_bytes = dimension * sizeof(float);
      const size_t ids_bytes = kDegree * sizeof(uint32_t);
      std::memcpy(row, vector(id), vec_bytes);
      std::memcpy(row + vec_bytes, neighbor_ids(id, stride, batch_bytes),
                  ids_bytes);
      std::memset(row + vec_bytes + ids_bytes, 0,
                  kPageBytes - vec_bytes - ids_bytes);
      std::memcpy(row + kPageBytes, edge_packet(id, stride), batch_bytes);
    }
    page_rows.swap(rows);
    decltype(vectors)().swap(vectors);
    decltype(edges)().swap(edges);
  }
  // FHT/Kac requires at least 64 coordinates. The native matrix rotator
  // supports smaller vectors and uses the same FastScan edge representation.
  const auto type = dimension < 64 ? rabitqlib::RotatorType::MatrixRotator
                                   : rabitqlib::RotatorType::FhtKacRotator;
  auto rotator = rabitqlib::rotator_impl::make_rotator_for_loading(
      dimension, type, padded);
  if (rotation.size() != rotator->dump_bytes()) {
    return false;
  }
  if (type == rabitqlib::RotatorType::MatrixRotator) {
    for (size_t i = 0; i < rotation.size(); i += sizeof(float)) {
      float coefficient;
      std::memcpy(&coefficient, rotation.data() + i, sizeof(coefficient));
      if (!std::isfinite(coefficient)) return false;
    }
  }
  rotator->load(rotation.data());
  if (graph && storage_bits != 4) {
    auto anchors = std::make_shared<Landmarks>();
    anchors->coordinates = std::min(Landmarks::kCoordinates, padded);
    size_t step = 439;
    while (std::gcd(step, padded) != 1) ++step;
    for (size_t j = 0; j < anchors->coordinates; ++j)
      anchors->positions[j] = step * j % padded;
    std::mt19937 rng(42);
    std::vector<float> decoded(dimension), rotated(padded);
    for (size_t i = 0; i < anchors->ids.size(); ++i) {
      uint32_t source = (uint64_t{rng()} * count) >> 32;
      rabitqlib::detail::ConstPackedArrayView<uint32_t> neighbors(
          neighbor_ids(source, stride, batch_bytes));
      uint32_t id = neighbors[rng() % kDegree];
      anchors->ids[i] = id;
      const float *object;
      if (storage_bits == 16) {
        const char *row = encoded_object(id);
        for (size_t j = 0; j < dimension; ++j)
          decoded[j] = turbo::fp16::decode(row + j * 2);
        object = decoded.data();
      } else
        object = vector(id);
      rotator->rotate(object, rotated.data());
      for (size_t j = 0; j < anchors->coordinates; ++j)
        anchors->projections[i][j] = rotated[anchors->positions[j]];
    }
    landmarks_ = std::move(anchors);
  }
  rotator_ = std::move(rotator);
  return true;
}

}  // namespace zvec::core
