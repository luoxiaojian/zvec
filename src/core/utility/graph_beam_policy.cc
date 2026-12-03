// Copyright 2026-present the zvec project
// SPDX-License-Identifier: Apache-2.0
#include "graph_beam_policy.h"
#include <cstdint>
#include <ailego/internal/cpu_features.h>
#include "graph_beam_avx2.h"
#include "graph_beam_avx512.h"
#include "graph_beam_neon.h"

namespace zvec::core {
namespace {

enum class Mode { AUTO, AVX2, NEON, LEGACY };
#if defined(ZVEC_GRAPH_BEAM_MODE)
constexpr auto kMode = Mode::ZVEC_GRAPH_BEAM_MODE;
#else
constexpr auto kMode = Mode::AUTO;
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

GraphBeamBackend select_graph_beam(size_t capacity) {
#if defined(ZVEC_GRAPH_BEAM_HAVE_AVX512)
  if (kMode == Mode::AUTO && capacity && capacity <= BlockBeam::kMaxCapacity &&
      graph_beam_available()) {
    return capacity <= FlatBeam::kMaxCapacity ? GraphBeamBackend::Flat
                                              : GraphBeamBackend::Block;
  }
#endif
#if defined(ZVEC_GRAPH_BEAM_HAVE_AVX2)
  if ((kMode == Mode::AUTO || kMode == Mode::AVX2) && capacity &&
      capacity <= BlockBeamAvx2::kMaxCapacity && graph_beam_avx2_available()) {
    // Crossover measured on HNSW and Vamana queries.
    return capacity <= 64 ? GraphBeamBackend::FlatAvx2
                          : GraphBeamBackend::BlockAvx2;
  }
#endif
#if defined(ZVEC_GRAPH_BEAM_NEON)
  if ((kMode == Mode::AUTO || kMode == Mode::NEON) && capacity &&
      capacity <= BlockBeamNeon::kMaxCapacity && graph_beam_neon_available()) {
    return capacity <= FlatBeamNeon::kMaxCapacity ? GraphBeamBackend::FlatNeon
                                                  : GraphBeamBackend::BlockNeon;
  }
#endif
  // The legacy BlockHeap remains available independently of the beam kernels.
  if (capacity <= INT32_MAX &&
      ailego::internal::CpuFeatures::x86_kernel_features().avx2) {
    return GraphBeamBackend::BlockHeap;
  }
  return GraphBeamBackend::LinearPool;
}

}  // namespace zvec::core
