// Copyright 2025-present the zvec project
// SPDX-License-Identifier: Apache-2.0
#pragma once

#include <unordered_map>
#include <zvec/ailego/buffer/process_rss_reservation.h>
#include <zvec/core/framework/index_dumper.h>
#include <zvec/core/framework/index_provider.h>
#include "symphony_qg_entity.h"

namespace zvec::core {

// The provider and each iterator share the immutable rows read from storage.
// This also keeps fetched MemoryBlocks valid across a close or reopen.
class SymphonyQGStorage final
    : public IndexProvider,
      public std::enable_shared_from_this<SymphonyQGStorage> {
 private:
  // Fetched vectors share this provider. Keep the RSS reservations until the
  // last iterator or result releases the immutable payload, even after close.
  ailego::ProcessRssReservation keys_memory_, rows_memory_, edges_memory_,
      rotation_memory_, centroid_memory_, crc_memory_;

 public:
  SymphonyQGEntity entity;
  std::vector<uint64_t> keys;

  int compact_fp16_from(std::shared_ptr<const SymphonyQGStorage> source);
  int dump(IndexDumper &dumper) const;
  int load(IndexStorage &storage, const IndexMeta &meta);
  bool index_keys();
  uint64_t key_at(uint32_t id) const {
    return ids_.empty() ? id : keys[id];
  }
  bool find(uint64_t key, uint32_t &id) const;

  size_t count() const override {
    return keys.size();
  }
  size_t dimension() const override {
    return entity.dimension;
  }
  size_t element_size() const override {
    return dimension() * sizeof(float);
  }
  IndexMeta::DataType data_type() const override {
    return IndexMeta::DataType::DT_FP32;
  }
  const std::string &owner_class() const override;
  IndexHolder::Iterator::Pointer create_iterator() override;
  const void *get_vector(uint64_t key) const override;
  int get_vector(uint64_t key, IndexStorage::MemoryBlock &block) const override;
  int read_vector(uint32_t id, IndexStorage::MemoryBlock &block,
                  bool retain = true) const;

 private:
  int dump_original(IndexDumper &dumper) const;
  std::shared_ptr<const SymphonyQGStorage> compact_source_;
  IndexStorage::Segment::Pointer raw_;
  std::vector<uint32_t> row_crcs_;
  std::unordered_map<uint64_t, uint32_t> ids_;
};

}  // namespace zvec::core
