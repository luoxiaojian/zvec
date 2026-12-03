// Copyright 2026-present the zvec project
// SPDX-License-Identifier: Apache-2.0
#include "graph_beam_policy.h"
#include <ailego/internal/cpu_features.h>
#include "graph_beam.h"

namespace zvec::core {

GraphBeamBackend select_graph_beam([[maybe_unused]] size_t capacity) {
#if defined(ZVEC_GRAPH_BEAM_PORTABLE)
  return GraphBeamBackend::Portable;
#elif defined(ZVEC_GRAPH_BEAM_RADIX)
  return GraphBeamBackend::Radix;
#else
#if defined(ZVEC_GRAPH_BEAM_AVX512) && !defined(ZVEC_GRAPH_BEAM_LEGACY)
  if (capacity != 0 && graph_beam_available()) {
    if (capacity <= FlatBeam::kMaxCapacity) return GraphBeamBackend::Flat;
    if (capacity <= BlockBeam::kMaxCapacity) return GraphBeamBackend::Block;
    return GraphBeamBackend::Radix;
  }
#endif
  return ailego::internal::CpuFeatures::static_flags_.AVX2
             ? GraphBeamBackend::BlockHeap
             : GraphBeamBackend::LinearPool;
#endif
}

}  // namespace zvec::core
