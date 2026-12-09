// SPDX-License-Identifier: Apache-2.0
#include "symphony_qg_fused.h"
#if defined(ZVEC_SYMPHONY_QG_VNNI)
#include <ailego/internal/cpu_features.h>
#include "rabitqlib/utils/cpu_features.hpp"
#endif

namespace zvec::core::symphony_qg {
#if defined(ZVEC_SYMPHONY_QG_VNNI)
bool direct_lut_vnni(size_t, const float *, uint8_t *, LookupTable &);
FusedScan fused_scan_vnni(unsigned bits);
uint32_t scan_edges_vnni(const char *, const LookupTable &, size_t, float *,
                         float, float);

namespace {
bool fused_available() {
  // The fused kernel uses RaBitQ's AVX-512 target plus VBMI and VNNI.
  const auto &flags = ailego::internal::CpuFeatures::static_flags_;
  static const bool enabled = rabitqlib::cpu::has_avx512_core() &&
                              flags.AVX512_VBMI && flags.AVX512_VNNI;
  return enabled;
}
}  // namespace
#endif

bool prepare_direct_lut(size_t padded, const float *query, uint8_t *bytes,
                        LookupTable &lut) {
#if defined(ZVEC_SYMPHONY_QG_VNNI)
  return fused_available() && direct_lut_vnni(padded, query, bytes, lut);
#else
  (void)padded;
  (void)query;
  (void)bytes;
  (void)lut;
  return false;
#endif
}

EdgeScan select_edge_scan() {
#if defined(ZVEC_SYMPHONY_QG_VNNI)
  if (fused_available()) return scan_edges_vnni;
#endif
  return nullptr;
}

FusedScan select_fused_scan(unsigned bits) {
#if defined(ZVEC_SYMPHONY_QG_VNNI)
  if (fused_available()) return fused_scan_vnni(bits);
#endif
  (void)bits;
  return nullptr;
}
}  // namespace zvec::core::symphony_qg
