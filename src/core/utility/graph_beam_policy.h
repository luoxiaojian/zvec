// Copyright 2026-present the zvec project
// SPDX-License-Identifier: Apache-2.0
#pragma once

#include <cstddef>

namespace zvec::core {

enum class GraphBeamBackend {
  LinearPool,
  BlockHeap,
  Portable,
  Flat,
  Block,
  Radix,
  FlatAvx2,
  BlockAvx2,
  FlatNeon,
  BlockNeon
};

// Runtime availability of the AVX-512, AVX2 and AArch64 NEON kernels.
bool graph_beam_available();
bool graph_beam_avx2_available();
bool graph_beam_neon_available();

// Select once per query, before expanding any neighbors.
GraphBeamBackend select_graph_beam(size_t capacity);

}  // namespace zvec::core
