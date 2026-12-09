// Copyright 2025-present the zvec project
// SPDX-License-Identifier: Apache-2.0
#include "symphony_qg_storage.h"
#include <limits>
#include <optional>
#include <zvec/ailego/hash/crc32c.h>
#include "rabitqlib/core/rotator.hpp"
#include "rabitqlib/fastscan/data_layout.hpp"
#include "turbo/distance/common/fp16.h"
#include "symphony_qg_params.h"

namespace zvec::core {
namespace {

constexpr char kEntry[] = "symphony_qg.entry";
constexpr char kKeys[] = "symphony_qg.keys";
constexpr char kVectors[] = "symphony_qg.vectors";
constexpr char kEncoded[] = "symphony_qg.encoded_rows";
constexpr char kCentroid[] = "symphony_qg.centroid";
constexpr char kRowCrcs[] = "symphony_qg.raw_row_crc";
constexpr char kEdges[] = "symphony_qg.edges";
constexpr char kPageRows[] = "symphony_qg.page_rows";
constexpr char kRotation[] = "symphony_qg.rotation";

int finish_segment(IndexDumper &dumper, const char *name, size_t bytes,
                   uint32_t crc) {
  constexpr char zeros[8] = {};
  const size_t padding = (8 - bytes % 8) % 8;
  if (padding && dumper.write(zeros, padding) != padding)
    return IndexError_WriteData;
  return dumper.append(name, bytes, padding, crc);
}

int write_segment(IndexDumper &dumper, const char *name, const void *data,
                  size_t bytes) {
  if (bytes && dumper.write(data, bytes) != bytes) return IndexError_WriteData;
  return finish_segment(dumper, name, bytes,
                        bytes ? ailego::Crc32c::Hash(data, bytes) : 0);
}

// Use bounded reads for both mapped storage and page-backed storage.
template <typename T, typename Alloc>
int read_segment(IndexStorage &storage, const char *name,
                 std::vector<T, Alloc> &out,
                 ailego::ProcessRssReservation *memory,
                 size_t expected = std::numeric_limits<size_t>::max(),
                 size_t maximum = std::numeric_limits<size_t>::max()) {
  auto segment = storage.get(name);
  if (!segment || segment->data_size() % sizeof(T))
    return IndexError_InvalidFormat;
  const size_t bytes = segment->data_size();
  const size_t count = bytes / sizeof(T);
  if (expected != std::numeric_limits<size_t>::max() && count != expected)
    return IndexError_InvalidFormat;
  if (count > maximum || count > out.max_size())
    return IndexError_InvalidLength;
  if (memory && count) {
    memory->allocate(bytes, [&] {
      out.resize(count);
      return out.capacity() * sizeof(T);
    });
  } else {
    out.resize(count);
  }
  char *dest = reinterpret_cast<char *>(out.data());
  // The graph itself is resident. Do not populate the page cache with a
  // second copy during sequential loading of a sealed BufferReadStorage file.
  std::optional<ailego::VecBufferPoolHandle> bypass;
  if (storage.name() == "BufferReadStorage")
    bypass.emplace(storage.vec_buffer_pool());
  uint32_t crc = 0;
  for (size_t offset = 0; offset < bytes;) {
    const size_t n = std::min<size_t>(bytes - offset, 1 << 20);
    if (bypass) {
      bool allocation_failed = false;
      if (!bypass->read_range_bypass(segment->data_offset() + offset, n,
                                     dest + offset, allocation_failed))
        return allocation_failed ? IndexError_NoMemory : IndexError_ReadData;
    } else if (segment->fetch(offset, dest + offset, n) != n) {
      return segment->read_error();
    }
    crc = ailego::Crc32c::Hash(dest + offset, n, crc);
    offset += n;
  }
  return crc == segment->data_crc() ? 0 : IndexError_InvalidChecksum;
}

class RowIterator final : public IndexHolder::Iterator {
 public:
  explicit RowIterator(std::shared_ptr<const SymphonyQGStorage> rows)
      : rows_(std::move(rows)) {}
  bool is_valid() const override {
    return !status_ && id_ < rows_->count();
  }
  const void *data() const override {
    status_ = rows_->read_vector(id_, block_, false);
    return status_ ? nullptr : block_.data();
  }
  int status() const override {
    return status_;
  }
  uint64_t key() const override {
    return rows_->key_at(id_);
  }
  void next() override {
    ++id_;
  }

 private:
  std::shared_ptr<const SymphonyQGStorage> rows_;
  uint32_t id_{0};
  mutable int status_{0};
  mutable IndexStorage::MemoryBlock block_;
};

}  // namespace

int SymphonyQGStorage::compact_fp16_from(
    std::shared_ptr<const SymphonyQGStorage> source) {
  if (!source || source->entity.storage_bits || entity.storage_bits != 16 ||
      entity.dimension != source->dimension())
    return IndexError_Mismatch;
  const auto &raw = source->entity;
  const size_t count = source->count(), dim = raw.dimension;
  const size_t step = entity.encoded_stride(count);
  if (count > entity.encoded_rows.max_size() / step)
    return IndexError_InvalidLength;
  const size_t packet =
      rabitqlib::QGBatchDataMap<float>::data_bytes(raw.padded_dimension());
  constexpr size_t neighbor_bytes =
      SymphonyQGEntity::kDegree * sizeof(uint32_t);
  const size_t edge_stride = packet + neighbor_bytes;
  entity.encoded_rows.assign(count * step, 0);
  for (uint32_t id = 0; id < count; ++id) {
    const float *row = raw.vector(id);
    if (!std::all_of(row, row + dim, turbo::fp16::in_range))
      return IndexError_InvalidValue;
    char *dest = entity.encoded_rows.data() + size_t{id} * step;
    turbo::fp16::pack(row, dest, dim);
    if (count > SymphonyQGEntity::kDegree) {
      dest += entity.aligned_object_bytes();
      std::memcpy(dest, raw.edge_packet(id, edge_stride), packet);
      std::memcpy(dest + packet, raw.neighbor_ids(id, edge_stride, packet),
                  neighbor_bytes);
    }
  }
  entity.encoded_count = count;
  entity.rotation = raw.rotation;
  entity.entry_point = raw.entry_point;
  keys = source->keys;
  if (!entity.prepare() || !index_keys()) return IndexError_InvalidFormat;
  compact_source_ = std::move(source);
  return 0;
}

int SymphonyQGStorage::dump_original(IndexDumper &dumper) const {
  const auto &original = compact_source_ ? compact_source_->entity : entity;
  const size_t rows = count(), row_bytes = element_size(), dim = dimension();
  if (rows != original.size() ||
      (original.page_rows.empty() && original.vectors.size() != rows * dim))
    return IndexError_InvalidLength;
  std::vector<uint32_t> checksums(rows);
  int ret;
  if (original.page_rows.empty()) {
    ret = write_segment(dumper, kVectors, original.vectors.data(),
                        rows * row_bytes);
    for (size_t i = 0; i < rows; ++i)
      checksums[i] =
          ailego::Crc32c::Hash(original.vectors.data() + i * dim, row_bytes);
  } else {
    // Compacting a 960-D page-layout graph keeps the source alive. Stream its
    // interleaved FP32 fields to disk in batches without a second raw array.
    const size_t batch_rows = std::max<size_t>(1, (1 << 20) / row_bytes);
    std::vector<float> batch(std::min(batch_rows, rows) * dim);
    uint32_t crc = 0;
    for (size_t first = 0; first < rows; first += batch_rows) {
      const size_t n = std::min(rows - first, batch_rows);
      for (size_t i = 0; i < n; ++i) {
        const float *row = original.vector(first + i);
        std::memcpy(batch.data() + i * dim, row, row_bytes);
        checksums[first + i] = ailego::Crc32c::Hash(row, row_bytes);
      }
      const size_t bytes = n * row_bytes;
      if (dumper.write(batch.data(), bytes) != bytes)
        return IndexError_WriteData;
      crc = ailego::Crc32c::Hash(batch.data(), bytes, crc);
    }
    ret = finish_segment(dumper, kVectors, rows * row_bytes, crc);
  }
  if (ret) return ret;
  return write_segment(dumper, kRowCrcs, checksums.data(),
                       rows * sizeof(uint32_t));
}

int SymphonyQGStorage::dump(IndexDumper &dumper) const {
  int ret = write_segment(dumper, kEntry, &entity.entry_point,
                          sizeof(entity.entry_point));
  if (ret) return ret;
  ret =
      write_segment(dumper, kKeys, keys.data(), keys.size() * sizeof(uint64_t));
  if (ret) return ret;
  if (entity.storage_bits) {
    ret = dump_original(dumper);
    if (ret) return ret;
    ret = write_segment(dumper, kCentroid, entity.centroid.data(),
                        entity.centroid.size() * sizeof(float));
    if (ret) return ret;
    ret = write_segment(dumper, kEncoded, entity.encoded_rows.data(),
                        entity.encoded_rows.size());
  } else if (!entity.page_rows.empty()) {
    ret = write_segment(dumper, kPageRows, entity.page_rows.data(),
                        entity.page_rows.size() * sizeof(float));
  } else {
    ret = write_segment(dumper, kVectors, entity.vectors.data(),
                        entity.vectors.size() * sizeof(float));
    if (ret) return ret;
    ret =
        write_segment(dumper, kEdges, entity.edges.data(), entity.edges.size());
  }
  if (ret) return ret;
  return write_segment(dumper, kRotation, entity.rotation.data(),
                       entity.rotation.size());
}

int SymphonyQGStorage::load(IndexStorage &storage, const IndexMeta &meta) {
  const uint32_t dimension = meta.dimension();
  const auto &params = meta.builder_params();
  params.get(PARAM_SYMPHONY_QG_STORAGE_BITS, &entity.storage_bits);
  if (entity.storage_bits != 0 && entity.storage_bits != 4 &&
      entity.storage_bits != 16)
    return IndexError_InvalidFormat;
  params.get(PARAM_SYMPHONY_QG_SEED, &entity.seed);
  std::string initialization = "pipnn";
  params.get(PARAM_SYMPHONY_QG_INITIALIZATION, &initialization);
  if (initialization != "pipnn" && initialization != "random")
    return IndexError_InvalidFormat;
  entity.random_init = initialization == "random";
  std::vector<uint32_t> entry;
  int ret = read_segment(storage, kEntry, entry, nullptr, 1);
  if (ret) return ret;
  entity.dimension = dimension;
  entity.entry_point = entry.front();
  ret = read_segment(storage, kKeys, keys, &keys_memory_,
                     std::numeric_limits<size_t>::max(), INT32_MAX);
  if (ret) return ret;
  if (!dimension || keys.size() > INT32_MAX ||
      keys.size() > entity.vectors.max_size() / dimension)
    return IndexError_InvalidFormat;
  if (entity.storage_bits) {
    entity.encoded_count = keys.size();
    const size_t stride = entity.encoded_stride(count());
    if (!stride || count() > entity.encoded_rows.max_size() / stride)
      return IndexError_InvalidFormat;
    ret = read_segment(storage, kEncoded, entity.encoded_rows, &rows_memory_,
                       count() * stride);
    if (ret) return ret;
    ret = read_segment(
        storage, kCentroid, entity.centroid, &centroid_memory_,
        entity.storage_bits == 4 && count() ? entity.padded_dimension() : 0);
    if (ret) return ret;
    ret = read_segment(storage, kRowCrcs, row_crcs_, &crc_memory_, count());
    if (ret) return ret;
    // Level zero maps FileReadStorage and uses normal read-through access on
    // BufferReadStorage. Each segment owns its handle after storage.close().
    auto raw = storage.get(kVectors, count() ? 0 : -1);
    if (!raw || raw->data_size() != count() * element_size())
      return IndexError_InvalidFormat;
    if (count()) raw_ = std::move(raw);
  } else if (entity.use_page_rows(keys.size())) {
    if (keys.size() >
        entity.page_rows.max_size() / SymphonyQGEntity::kRowFloats)
      return IndexError_InvalidLength;
    ret = read_segment(storage, kPageRows, entity.page_rows, &rows_memory_,
                       keys.size() * SymphonyQGEntity::kRowFloats);
  } else {
    ret = read_segment(storage, kVectors, entity.vectors, &rows_memory_,
                       keys.size() * dimension);
    if (ret) return ret;
    const size_t edge_stride = rabitqlib::QGBatchDataMap<float>::data_bytes(
                                   entity.padded_dimension()) +
                               SymphonyQGEntity::kDegree * sizeof(uint32_t);
    if (count() > entity.edges.max_size() / edge_stride)
      return IndexError_InvalidLength;
    ret = read_segment(
        storage, kEdges, entity.edges, &edges_memory_,
        count() > SymphonyQGEntity::kDegree ? count() * edge_stride : 0);
  }
  if (ret) return ret;
  size_t rotation_bytes = 0;
  if (count() > SymphonyQGEntity::kDegree ||
      (count() && entity.storage_bits == 4)) {
    const auto type = dimension < 64 ? rabitqlib::RotatorType::MatrixRotator
                                     : rabitqlib::RotatorType::FhtKacRotator;
    rotation_bytes = rabitqlib::rotator_impl::make_rotator_for_loading(
                         dimension, type, entity.padded_dimension())
                         ->dump_bytes();
  }
  ret = read_segment(storage, kRotation, entity.rotation, &rotation_memory_,
                     rotation_bytes);
  if (ret) return ret;
  return entity.prepare() && index_keys() ? 0 : IndexError_InvalidFormat;
}

bool SymphonyQGStorage::index_keys() {
  ids_.clear();
  // Collection merges normally rewrite every key to its local row number.
  size_t first = 0;
  while (first < keys.size() && keys[first] == first) ++first;
  if (first == keys.size()) return true;
  ids_.reserve(keys.size());
  for (size_t i = 0; i < keys.size(); ++i) {
    if (!ids_.emplace(keys[i], static_cast<uint32_t>(i)).second) return false;
  }
  return true;
}

bool SymphonyQGStorage::find(uint64_t key, uint32_t &id) const {
  if (ids_.empty()) {
    if (key >= keys.size()) return false;
    id = static_cast<uint32_t>(key);
    return true;
  }
  const auto it = ids_.find(key);
  if (it == ids_.end()) return false;
  id = it->second;
  return true;
}

const std::string &SymphonyQGStorage::owner_class() const {
  static const std::string owner = "SymphonyQG";
  return owner;
}

IndexHolder::Iterator::Pointer SymphonyQGStorage::create_iterator() {
  return std::make_unique<RowIterator>(shared_from_this());
}

const void *SymphonyQGStorage::get_vector(uint64_t key) const {
  uint32_t id;
  if (!find(key, id)) return nullptr;
  if (compact_source_) return compact_source_->entity.vector(id);
  if (!raw_) return entity.vector(id);
  IndexStorage::MemoryBlock block;
  if (read_vector(id, block, false)) return nullptr;
  if (block.type_ == IndexStorage::MemoryBlock::MBT_MMAP) return block.data();
  // Pointer-only callers borrow bytes until their next fetch on this thread.
  // Retaining a pinned BufferPool page here would keep the whole pool alive.
  thread_local std::vector<float> copy;
  copy.resize(dimension());
  std::memcpy(copy.data(), block.data(), element_size());
  return copy.data();
}

int SymphonyQGStorage::get_vector(uint64_t key,
                                  IndexStorage::MemoryBlock &block) const {
  uint32_t id;
  return find(key, id) ? read_vector(id, block) : IndexError_NoExist;
}

int SymphonyQGStorage::read_vector(uint32_t id,
                                   IndexStorage::MemoryBlock &block,
                                   bool retain) const {
  if (id >= count()) return IndexError_NoExist;
  if (compact_source_) return compact_source_->read_vector(id, block, retain);
  if (raw_) {
    const size_t bytes = element_size(), offset = size_t{id} * bytes;
    const auto n = retain ? raw_->read(offset, block, bytes)
                          : raw_->read_borrowed_immutable(offset, block, bytes);
    if (n != bytes || !block.data()) {
      const int error = raw_->read_error();
      block.reset();
      return error;
    }
    if (ailego::Crc32c::Hash(block.data(), bytes) != row_crcs_[id]) {
      block.reset();
      return IndexError_InvalidChecksum;
    }
    if (retain && block.type_ == IndexStorage::MemoryBlock::MBT_MMAP)
      block = IndexStorage::MemoryBlock::MakeSharedView(block.data_, raw_);
    return 0;
  }
  if (!retain) {
    block.reset(const_cast<float *>(entity.vector(id)));
    return 0;
  }
  block = IndexStorage::MemoryBlock::MakeSharedView(
      const_cast<float *>(entity.vector(id)),
      std::const_pointer_cast<SymphonyQGStorage>(shared_from_this()));
  return 0;
}

}  // namespace zvec::core
