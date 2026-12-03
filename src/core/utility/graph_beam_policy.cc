// Copyright 2026-present the zvec project
// SPDX-License-Identifier: Apache-2.0
#include "graph_beam_policy.h"
#include <ailego/internal/cpu_features.h>
#include "graph_beam_avx2.h"
#include "graph_beam_avx512.h"
#include "graph_beam_neon.h"

namespace zvec::core {
namespace {

enum class Mode { AUTO, AVX2, NEON, LEGACY, PORTABLE, RADIX };
#if defined(ZVEC_GRAPH_BEAM_MODE)
constexpr auto kMode = Mode::ZVEC_GRAPH_BEAM_MODE;
#else
constexpr auto kMode = Mode::AUTO;
#endif

#if defined(ZVEC_GRAPH_BEAM_HAVE_AVX2) || \
    defined(ZVEC_GRAPH_BEAM_HAVE_AVX512) || defined(ZVEC_GRAPH_BEAM_NEON)
inline GraphBeamBackend choose_layout(size_t capacity, size_t flat_limit,
                                      size_t block_limit, GraphBeamBackend flat,
                                      GraphBeamBackend block) {
  if (capacity <= flat_limit) return flat;
  if (capacity <= block_limit) return block;
  return GraphBeamBackend::Radix;
}
#endif

}  // namespace

bool graph_beam_avx2_available() {
#if defined(ZVEC_GRAPH_BEAM_HAVE_AVX2)
  return ailego::internal::CpuFeatures::x86_kernel_features().avx2;
#else
  return false;
#endif
}

bool graph_beam_available() {
#if defined(ZVEC_GRAPH_BEAM_HAVE_AVX512)
  return ailego::internal::CpuFeatures::x86_kernel_features().avx512f;
#else
  return false;
#endif
}

bool graph_beam_neon_available() {
#if defined(ZVEC_GRAPH_BEAM_NEON)
  return ailego::internal::CpuFeatures::static_flags_.NEON;
#else
  return false;
#endif
}

GraphBeamBackend select_graph_beam([[maybe_unused]] size_t capacity) {
  if constexpr (kMode == Mode::PORTABLE) return GraphBeamBackend::Portable;
  if constexpr (kMode == Mode::RADIX) return GraphBeamBackend::Radix;

#if defined(ZVEC_GRAPH_BEAM_HAVE_AVX512)
  if (kMode == Mode::AUTO && capacity && graph_beam_available()) {
    return choose_layout(capacity, FlatBeam::kMaxCapacity,
                         BlockBeam::kMaxCapacity, GraphBeamBackend::Flat,
                         GraphBeamBackend::Block);
  }
#endif
#if defined(ZVEC_GRAPH_BEAM_HAVE_AVX2)
  if ((kMode == Mode::AUTO || kMode == Mode::AVX2) && capacity &&
      graph_beam_avx2_available()) {
    // Crossover measured on HNSW and Vamana queries.
    return choose_layout(capacity, 64, BlockBeamAvx2::kMaxCapacity,
                         GraphBeamBackend::FlatAvx2,
                         GraphBeamBackend::BlockAvx2);
  }
#endif
#if defined(ZVEC_GRAPH_BEAM_NEON)
  if (kMode == Mode::NEON && capacity && graph_beam_neon_available()) {
#if defined(ZVEC_GRAPH_BEAM_NEON_FLAT_LIMIT)
    constexpr size_t flat_limit = ZVEC_GRAPH_BEAM_NEON_FLAT_LIMIT;
#else
    constexpr size_t flat_limit = 64;
#endif
    static_assert(flat_limit <= FlatBeamNeon::kMaxCapacity);
    return choose_layout(capacity, flat_limit, BlockBeamNeon::kMaxCapacity,
                         GraphBeamBackend::FlatNeon,
                         GraphBeamBackend::BlockNeon);
  }
#endif
  // The legacy BlockHeap remains available independently of the beam kernels.
  return ailego::internal::CpuFeatures::x86_kernel_features().avx2
             ? GraphBeamBackend::BlockHeap
             : GraphBeamBackend::LinearPool;
}

}  // namespace zvec::core
