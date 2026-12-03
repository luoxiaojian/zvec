// Copyright 2026-present the zvec project
// SPDX-License-Identifier: Apache-2.0

#pragma once

#include "graph_beam.h"

#if defined(ZVEC_GRAPH_BEAM_X86)
#define ZVEC_GRAPH_BEAM_AVX2_TARGET __attribute__((target("avx2")))

namespace zvec::core {

class FlatBeamAvx2 : public GraphBeamOperations<FlatBeamAvx2>,
                     public FlatBeamStorage<8> {
 public:
  ZVEC_GRAPH_BEAM_AVX2_TARGET void push_filtered_block(const float *scores,
                                                       const uint32_t *ids,
                                                       int32_t count);

 private:
  friend class GraphBeamOperations<FlatBeamAvx2>;
  ZVEC_GRAPH_BEAM_AVX2_TARGET void insert_qualified(uint32_t id, float score);
  template <unsigned Groups>
  ZVEC_GRAPH_BEAM_AVX2_TARGET void push_registers(const float *scores,
                                                  const uint32_t *ids,
                                                  int32_t count);
  ZVEC_GRAPH_BEAM_AVX2_TARGET void push_window(const float *scores,
                                               const uint32_t *ids,
                                               int32_t count);
};

class BlockBeamAvx2 : public GraphBeamOperations<BlockBeamAvx2>,
                      public BlockBeamStorage<8> {
 public:
  ZVEC_GRAPH_BEAM_AVX2_TARGET void push_filtered_block(const float *scores,
                                                       const uint32_t *ids,
                                                       int32_t count);

 private:
  friend class GraphBeamOperations<BlockBeamAvx2>;
  ZVEC_GRAPH_BEAM_AVX2_TARGET void insert_qualified(uint32_t id, float score);
  ZVEC_GRAPH_BEAM_AVX2_TARGET unsigned find_block(float score) const;
  ZVEC_GRAPH_BEAM_AVX2_TARGET unsigned insert_slot(float score);
  ZVEC_GRAPH_BEAM_AVX2_TARGET void insert_at(unsigned index, uint32_t id,
                                             float score);
};

}  // namespace zvec::core
#endif  // ZVEC_GRAPH_BEAM_X86
