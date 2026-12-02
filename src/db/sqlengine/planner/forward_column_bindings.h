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

#pragma once

#include <map>
#include <memory>
#include <shared_mutex>
#include <string>
#include <utility>
#include "db/index/common/meta.h"
#include "db/sqlengine/stile/table_index.h"

namespace zvec::sqlengine {

// Collection-local bindings for immutable Arrow columns. A prepared predicate
// keeps its own reference when maintenance releases the collection's bindings.
class ForwardColumnBindings {
 public:
  // A null array represents a virtual uint64 row number.
  arrow::Result<stile::ColumnIndex::Ptr> bind(
      SegmentID segment, const std::shared_ptr<arrow::Field> &field,
      const std::shared_ptr<arrow::ChunkedArray> &data, int64_t rows);

  void clear();

 private:
  using Key = std::pair<SegmentID, std::string>;
  std::map<Key, stile::ColumnIndex::Ptr> columns_;
  std::shared_mutex mutex_;
};

}  // namespace zvec::sqlengine
