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

#include "db/sqlengine/planner/forward_column_bindings.h"
#include <mutex>

namespace zvec::sqlengine {

arrow::Result<stile::ColumnIndex::Ptr> ForwardColumnBindings::bind(
    SegmentID segment, const std::shared_ptr<arrow::Field> &field,
    const std::shared_ptr<arrow::ChunkedArray> &data, int64_t rows) {
  if (!field || (data && data->length() != rows)) {
    return arrow::Status::Invalid("Invalid forward column binding");
  }
  Key key{segment, field->name()};
  auto lookup = [&]() -> stile::ColumnIndex::Ptr {
    auto it = columns_.find(key);
    if (it == columns_.end()) return nullptr;
    const auto &index = it->second;
    if (index->data() != data || index->field() != field ||
        index->length() != rows) {
      return nullptr;
    }
    return index;
  };

  {
    std::shared_lock lock(mutex_);
    if (auto index = lookup()) return index;
  }
  std::unique_lock lock(mutex_);
  if (auto index = lookup()) return index;
  ARROW_ASSIGN_OR_RAISE(
      auto index, data ? stile::ColumnIndex::Make(field, data)
                       : stile::ColumnIndex::MakeRowNumberChecked(field, rows));
  columns_.insert_or_assign(std::move(key), index);
  return index;
}

void ForwardColumnBindings::clear() {
  std::unique_lock lock(mutex_);
  columns_.clear();
}

}  // namespace zvec::sqlengine
