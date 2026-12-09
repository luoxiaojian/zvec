// SPDX-License-Identifier: Apache-2.0
#pragma once
#include <cstddef>
#include <cstdint>

namespace zvec::core::symphony_qg {

struct LookupTable {
  const uint8_t *bytes{};
  float delta{};
  float offset{};
  float correction{};
  float centroid_distance{};
};

// The object/query have dim coordinates. Codes and LUT use padded coordinates.
using FusedScan = uint32_t (*)(const void *object, const char *packet,
                               const float *query, const LookupTable &lut,
                               size_t dim, size_t padded, float *estimates,
                               float threshold, float &distance);
FusedScan select_fused_scan(unsigned bits = 0);

// Score 32 RaBitQ edges using the vertex distance returned by Turbo.
using EdgeScan = uint32_t (*)(const char *packet, const LookupTable &lut,
                              size_t padded, float *estimates, float threshold,
                              float distance);
EdgeScan select_edge_scan();

// Called only after selecting the fused backend. False asks the caller to use
// the native LUT for exceptional inputs and padded dimensions not divisible
// by 64.
bool prepare_direct_lut(size_t padded, const float *query, uint8_t *bytes,
                        LookupTable &lut);
}  // namespace zvec::core::symphony_qg
