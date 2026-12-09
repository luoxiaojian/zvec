// Copyright 2025-present the zvec project
// SPDX-License-Identifier: Apache-2.0
#pragma once

#include <cstddef>
#include <cstdint>
#include <functional>
#include <vector>

namespace rabitqlib::zvec_qg {

// The callback invokes each logical worker once, then joins all workers.
using Worker = std::function<void(size_t)>;
using RunWorkers = std::function<void(size_t, const Worker &)>;

// Export full edge packets and rotation bytes from the pinned native builder.
void build(const float *vectors, size_t rows, size_t dimension, size_t degree,
           uint32_t ef_construction, size_t threads, uint32_t seed,
           bool random_init, unsigned bits, uint32_t &entry_point,
           std::vector<char> &edges, std::vector<char> &rotation,
           std::vector<float> &centroid,
           const std::function<char *()> &allocate_rows, size_t stride,
           size_t edge_offset, void (*pack_fp16)(const float *, char *, size_t),
           const RunWorkers &run_workers = {});

}  // namespace rabitqlib::zvec_qg
