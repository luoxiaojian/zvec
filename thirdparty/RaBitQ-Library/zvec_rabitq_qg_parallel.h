// Copyright 2025-present the zvec project
// SPDX-License-Identifier: Apache-2.0
#pragma once

#include <algorithm>
#include <atomic>
#include "zvec_rabitq_qg_build.h"

namespace rabitqlib::zvec_qg {

// A worker exclusively owns its scratch slot for each range. Small batches
// distribute uneven PiPNN buckets and graph walks without a task per vertex.
template <typename Function>
void parallel_ranges(const RunWorkers &run, size_t workers, size_t count,
                     Function &&process) {
  if (count == 0) return;
  workers = std::min(workers, count);
  if (!run || workers <= 1) {
    process(0, 0, count);
    return;
  }
  const size_t chunk = std::max<size_t>(1, count / workers / 8);
  std::atomic<size_t> next{0};
  run(workers, [&](size_t slot) {
    for (;;) {
      const size_t first = next.fetch_add(chunk, std::memory_order_relaxed);
      if (first >= count) break;
      process(slot, first, std::min(first + chunk, count));
    }
  });
}

template <typename Function>
void parallel_rows(const RunWorkers &run, size_t workers, size_t count,
                   Function &&process) {
  parallel_ranges(run, workers, count,
                  [&](size_t slot, size_t first, size_t last) {
                    for (size_t row = first; row < last; ++row)
                      process(slot, row);
                  });
}

}  // namespace rabitqlib::zvec_qg
