// Copyright 2026-present the zvec project
// SPDX-License-Identifier: Apache-2.0
#include "graph_beam_policy.h"
#include <ailego/internal/cpu_features.h>
#include "graph_beam.h"
#include "graph_beam_avx2.h"
#include "graph_beam_neon.h"

#if defined(AILEGO_MACOS_X86_64) && defined(ZVEC_GRAPH_BEAM_X86)
#include <sys/sysctl.h>
#endif

namespace zvec::core {
namespace {

enum class Mode { AUTO, AVX2, NEON, LEGACY, PORTABLE, RADIX };
#if defined(ZVEC_GRAPH_BEAM_MODE)
constexpr auto kMode = Mode::ZVEC_GRAPH_BEAM_MODE;
#else
constexpr auto kMode = Mode::AUTO;
#endif

#if defined(ZVEC_GRAPH_BEAM_X86) || defined(ZVEC_GRAPH_BEAM_NEON)
inline GraphBeamBackend choose_layout(size_t capacity, size_t flat_limit,
                                      size_t block_limit, GraphBeamBackend flat,
                                      GraphBeamBackend block) {
  if (capacity <= flat_limit) return flat;
  if (capacity <= block_limit) return block;
  return GraphBeamBackend::Radix;
}
#endif

#if defined(AILEGO_MACOS_X86_64) && defined(ZVEC_GRAPH_BEAM_X86)
bool darwin_cpu_feature(const char *name) {
  int enabled = 0;
  size_t size = sizeof(enabled);
  return sysctlbyname(name, &enabled, &size, nullptr, 0) == 0 &&
         size == sizeof(enabled) && enabled != 0;
}
#endif

}  // namespace

bool graph_beam_avx2_available() {
#if defined(ZVEC_GRAPH_BEAM_X86)
  // The beam uses scalar popcount as well as YMM operations.
  const auto &flags = ailego::internal::CpuFeatures::static_flags_;
  if (!flags.AVX2 || !flags.POPCNT) return false;
#if defined(AILEGO_MACOS_X86_64)
  static const bool available = darwin_cpu_feature("hw.optional.avx2_0");
  return available;
#else
  return __builtin_cpu_supports("avx2");
#endif
#else
  return false;
#endif
}

bool graph_beam_available() {
#if defined(ZVEC_GRAPH_BEAM_X86)
  const auto &flags = ailego::internal::CpuFeatures::static_flags_;
  if (!flags.AVX512F || !graph_beam_avx2_available()) return false;
#if defined(AILEGO_MACOS_X86_64)
  // Intel macOS can enable ZMM state lazily. Ask Darwin whether this
  // process may use AVX-512, including before its first ZMM instruction.
  static const bool available = darwin_cpu_feature("hw.optional.avx512f");
  return available;
#else
  return __builtin_cpu_supports("avx512f");
#endif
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

#if defined(ZVEC_GRAPH_BEAM_X86)
  if (kMode == Mode::AUTO && capacity && graph_beam_available()) {
    return choose_layout(capacity, FlatBeam::kMaxCapacity,
                         BlockBeam::kMaxCapacity, GraphBeamBackend::Flat,
                         GraphBeamBackend::Block);
  }
  const bool avx2 = graph_beam_avx2_available();
  if ((kMode == Mode::AUTO || kMode == Mode::AVX2) && capacity && avx2) {
    // Crossover measured on HNSW and Vamana queries.
    return choose_layout(capacity, 64, BlockBeamAvx2::kMaxCapacity,
                         GraphBeamBackend::FlatAvx2,
                         GraphBeamBackend::BlockAvx2);
  }
  return avx2 ? GraphBeamBackend::BlockHeap : GraphBeamBackend::LinearPool;
#elif defined(ZVEC_GRAPH_BEAM_NEON)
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
  return GraphBeamBackend::LinearPool;
#else
  // Other toolchains keep their original BlockHeap / LinearPool selection.
  return ailego::internal::CpuFeatures::static_flags_.AVX2
             ? GraphBeamBackend::BlockHeap
             : GraphBeamBackend::LinearPool;
#endif
}

}  // namespace zvec::core
