// Copyright 2025-present the zvec project
// SPDX-License-Identifier: Apache-2.0
#pragma once

#include <functional>
#include <utility>
#include "symphony_qg_entity.h"
#include "symphony_qg_scratch.h"

namespace zvec::core {

class SymphonyQGAlgorithm {
 public:
  using Worker = std::function<void(size_t)>;
  using RunWorkers = std::function<void(size_t, const Worker &)>;

  static void build(SymphonyQGEntity &entity, uint32_t ef_construction,
                    size_t threads, const RunWorkers &run_workers = {});

  static float squared_distance(const float *x, const float *y, size_t dim);

  // Excluded vertices can still lead to eligible neighbors.
  static void search(const SymphonyQGEntity &entity, const float *query,
                     size_t k, size_t ef,
                     const std::function<bool(uint32_t)> &excluded,
                     SymphonyQGScratch &scratch,
                     std::vector<std::pair<uint32_t, float>> &results,
                     float distance_ratio = 0, bool use_landmarks = false);
};

}  // namespace zvec::core
