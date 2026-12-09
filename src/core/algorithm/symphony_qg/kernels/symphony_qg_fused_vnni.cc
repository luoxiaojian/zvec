// SPDX-License-Identifier: Apache-2.0
// FP32 objects may end before the padded edge packet.
#include <immintrin.h>
#include <array>
#include <cmath>
#include <cstring>
#include <numeric>
#include "rabitqlib/core/data_layout.hpp"
#include "rabitqlib/fastscan/data_layout.hpp"
#include "symphony_qg_fused.h"

namespace zvec::core::symphony_qg {
namespace {
constexpr auto lookup_order() {
  std::array<uint8_t, 64> order{};
  for (size_t lane = 0; lane < 16; ++lane) {
    for (size_t group = 0; group < 4; ++group) {
      order[4 * rabitqlib::fastscan::kPerm0[lane] + group] = 16 * group + lane;
    }
  }
  return order;
}
}  // namespace

// Quantize each subset sum directly into the byte lookup table to avoid an
// intermediate pass over 4 * dim floats.
bool direct_lut_vnni(size_t dim, const float *query, uint8_t *table,
                     LookupTable &lut) {
  lut.bytes = table;
  if (dim % 64 != 0) return false;
  const __m512 zero = _mm512_setzero_ps();
  __m512 min_sum = zero, max_sum = zero;
  __mmask16 nonfinite = 0;
  for (size_t i = 0; i < dim; i += 64) {
    const __m512 a = _mm512_loadu_ps(query + i);
    const __m512 b = _mm512_loadu_ps(query + i + 16);
    const __m512 c = _mm512_loadu_ps(query + i + 32);
    const __m512 d = _mm512_loadu_ps(query + i + 48);
    // Transpose sixteen consecutive groups so each lane holds one subset sum.
    const __m512 ab_low = _mm512_unpacklo_ps(a, b),
                 ab_high = _mm512_unpackhi_ps(a, b);
    const __m512 cd_low = _mm512_unpacklo_ps(c, d),
                 cd_high = _mm512_unpackhi_ps(c, d);
    const __m512 x = _mm512_shuffle_ps(ab_low, cd_low, 0x44);
    const __m512 y = _mm512_shuffle_ps(ab_low, cd_low, 0xee);
    const __m512 z = _mm512_shuffle_ps(ab_high, cd_high, 0x44);
    const __m512 w = _mm512_shuffle_ps(ab_high, cd_high, 0xee);
    // Floating addition is monotone. The all-negative and all-positive subsets
    // attain the exact extrema when the four additions retain their LUT order.
    __m512 low = _mm512_add_ps(_mm512_min_ps(x, zero), _mm512_min_ps(y, zero));
    __m512 high = _mm512_add_ps(_mm512_max_ps(x, zero), _mm512_max_ps(y, zero));
    low = _mm512_add_ps(low, _mm512_min_ps(z, zero));
    high = _mm512_add_ps(high, _mm512_max_ps(z, zero));
    min_sum =
        _mm512_min_ps(min_sum, _mm512_add_ps(low, _mm512_min_ps(w, zero)));
    max_sum =
        _mm512_max_ps(max_sum, _mm512_add_ps(high, _mm512_max_ps(w, zero)));
    // VFPCLASSPS bits 0, 3, 4 and 7 select NaNs and either infinity.
    nonfinite |=
        _mm512_fpclass_ps_mask(a, 0x99) | _mm512_fpclass_ps_mask(b, 0x99) |
        _mm512_fpclass_ps_mask(c, 0x99) | _mm512_fpclass_ps_mask(d, 0x99);
  }
  const float lo = _mm512_reduce_min_ps(min_sum);
  lut.delta = (_mm512_reduce_max_ps(max_sum) - lo) / 255;
  if (nonfinite || !std::isfinite(lut.delta)) return false;
  lut.offset = lo * static_cast<float>(dim / 4);
  if (lut.delta == 0) {
    std::memset(table, 0, dim * 4);
    lut.correction = std::accumulate(query, query + dim, 0.0F) * -0.5F;
    return true;
  }
  const float inverse = 1.0F / lut.delta;
  if (!std::isfinite(inverse)) return false;
  const __m512 minimum = _mm512_set1_ps(lo), scale = _mm512_set1_ps(inverse);
  // Preserve the sequential FP32 correction while overlapping its dependency
  // chain with independent SIMD byte generation for the same four coordinates.
  float query_sum = 0.0F;
  for (size_t i = 0; i < dim; i += 4) {
    query_sum += query[i];
    query_sum += query[i + 1];
    query_sum += query[i + 2];
    query_sum += query[i + 3];
    __m512 values = _mm512_maskz_mov_ps(0xff00, _mm512_set1_ps(query[i]));
    values = _mm512_mask_add_ps(values, 0xf0f0, values,
                                _mm512_set1_ps(query[i + 1]));
    values = _mm512_mask_add_ps(values, 0xcccc, values,
                                _mm512_set1_ps(query[i + 2]));
    values = _mm512_mask_add_ps(values, 0xaaaa, values,
                                _mm512_set1_ps(query[i + 3]));
    const __m512 scaled = _mm512_mul_ps(_mm512_sub_ps(values, minimum), scale);
    // For nonnegative x, round-half-up equals ceil(floor(2*x)/2). The doubled
    // code fits in 16 bits, so an unsigned rounded average gives this exactly.
    const __m512i twice = _mm512_cvttps_epi32(_mm512_add_ps(scaled, scaled));
    const __m512i rounded = _mm512_avg_epu16(twice, _mm512_setzero_si512());
    _mm_storeu_si128(reinterpret_cast<__m128i *>(table + i * 4),
                     _mm512_cvtusepi32_epi8(rounded));
  }
  lut.correction = query_sum * -0.5F;
  return true;
}

namespace {
inline float rounded_product(float x, float y) {
  return _mm_cvtss_f32(
      _mm_mul_round_ss(_mm_set_ss(x), _mm_set_ss(y), _MM_FROUND_CUR_DIRECTION));
}

struct EdgeAccumulator {
  const char *packet;
  const LookupTable &lut;
  __m512i lower[2]{}, upper[2]{};

  void accumulate(size_t i, size_t chain) {
    static constexpr auto order = lookup_order();
    const auto permute = _mm512_loadu_si512(order.data());
    const auto nibbles = _mm512_set1_epi8(15);
    const auto ones = _mm512_set1_epi8(1);
    const auto code = _mm512_loadu_si512(packet + i * 4);
    const auto table = _mm512_loadu_si512(lut.bytes + i * 4);
    const auto lo = _mm512_and_si512(code, nibbles);
    const auto hi = _mm512_and_si512(_mm512_srli_epi16(code, 4), nibbles);
    const auto a =
        _mm512_permutexvar_epi8(permute, _mm512_shuffle_epi8(table, lo));
    const auto b =
        _mm512_permutexvar_epi8(permute, _mm512_shuffle_epi8(table, hi));
    lower[chain] = _mm512_dpbusd_epi32(lower[chain], a, ones);
    upper[chain] = _mm512_dpbusd_epi32(upper[chain], b, ones);
  }

  uint32_t finish(size_t padded, float *estimates, float threshold,
                  float distance) const {
    const char *add =
        packet + rabitqlib::detail::BatchCodeOffsets<float>::add(padded);
    const char *rescale =
        packet + rabitqlib::detail::BatchCodeOffsets<float>::rescale(padded);
    const auto delta = _mm512_set1_ps(lut.delta);
    const auto offset = _mm512_set1_ps(lut.offset);
    const auto correction = _mm512_set1_ps(lut.correction);
    const auto vertex = _mm512_set1_ps(distance);
    const auto limit = _mm512_set1_ps(threshold);
    auto score = [&](size_t lane, __m512i ints) -> uint32_t {
      const auto ip = _mm512_fmadd_ps(delta, _mm512_cvtepi32_ps(ints), offset);
      const auto base =
          _mm512_add_ps(_mm512_loadu_ps(add + lane * sizeof(float)), vertex);
      const auto estimate =
          _mm512_fmadd_ps(_mm512_loadu_ps(rescale + lane * sizeof(float)),
                          _mm512_add_ps(ip, correction), base);
      _mm512_storeu_ps(estimates + lane, estimate);
      return _mm512_cmp_ps_mask(estimate, limit, _CMP_NGT_UQ);
    };
    const uint32_t lo = score(0, _mm512_add_epi32(lower[0], lower[1]));
    return lo | (score(16, _mm512_add_epi32(upper[0], upper[1])) << 16);
  }
};

enum class VertexScore { Fp32, RaBitQ4 };

template <VertexScore Mode>
uint32_t scan(const void *raw_object, const char *packet, const float *query,
              const LookupTable &lut, size_t dim, size_t padded,
              float *estimates, float threshold, float &distance) {
  const auto *object = static_cast<const char *>(raw_object);
  EdgeAccumulator edges{packet, lut};
  __m512 sums[4]{};
  constexpr size_t lookahead = 128;
  if constexpr (Mode == VertexScore::RaBitQ4) {
    for (size_t coord = 0; coord < dim && coord < lookahead; coord += 16)
      _mm_prefetch(packet + coord * 4, _MM_HINT_T0);
  }
  auto accumulate = [&](size_t coordinate, size_t chain,
                        __m128i q4 = _mm_setzero_si128()) {
    if constexpr (Mode == VertexScore::RaBitQ4) {
      const auto values = _mm512_cvtepi32_ps(_mm512_cvtepu8_epi32(q4));
      sums[chain] = _mm512_fmadd_ps(values, _mm512_loadu_ps(query + coordinate),
                                    sums[chain]);
    } else {
      const auto value = _mm512_loadu_ps(object + coordinate * sizeof(float));
      const auto diff =
          _mm512_sub_ps(_mm512_loadu_ps(query + coordinate), value);
      sums[chain] = _mm512_fmadd_ps(diff, diff, sums[chain]);
    }

    edges.accumulate(coordinate, chain % 2);
  };

  size_t i = 0;
  for (; dim - i >= 64; i += 64) {
    if constexpr (Mode == VertexScore::RaBitQ4) {
      // Keep prefetch addresses inside the current record.
      if (dim - i >= lookahead + 64) {
        for (size_t lane = 0; lane < 64; lane += 16) {
          const size_t offset = (i + lookahead + lane) * 4;
          _mm_prefetch(packet + offset, _MM_HINT_T0);
          _mm_prefetch(reinterpret_cast<const char *>(lut.bytes + offset),
                       _MM_HINT_T0);
        }
      }
      // Four 8-byte groups hold 64 integer coordinates. Unpack them together,
      // then issue each original float FMA in its original accumulation lane.
      const auto packed =
          rabitqlib::detail::load_packed_value<__m256i>(object + i / 2);
      const auto mask = _mm256_set1_epi8(15);
      const auto lo = _mm256_and_si256(packed, mask);
      const auto hi = _mm256_and_si256(_mm256_srli_epi16(packed, 4), mask);
      const auto even = _mm256_unpacklo_epi64(lo, hi);
      const auto odd = _mm256_unpackhi_epi64(lo, hi);
      accumulate(i, 0, _mm256_castsi256_si128(even));
      accumulate(i + 16, 1, _mm256_castsi256_si128(odd));
      accumulate(i + 32, 2, _mm256_extracti128_si256(even, 1));
      accumulate(i + 48, 3, _mm256_extracti128_si256(odd, 1));
    } else {
      accumulate(i, 0);
      accumulate(i + 16, 1);
      accumulate(i + 32, 2);
      accumulate(i + 48, 3);
    }
  }
  auto combined = [&]() {
    return _mm512_add_ps(_mm512_add_ps(sums[0], sums[1]),
                         _mm512_add_ps(sums[2], sums[3]));
  };
  if constexpr (Mode == VertexScore::RaBitQ4) {
    for (; i < dim; i += 16) {
      const auto packed =
          _mm_loadl_epi64(reinterpret_cast<const __m128i *>(object + i / 2));
      const auto mask = _mm_set1_epi8(15);
      const auto lo = _mm_and_si128(packed, mask);
      const auto hi = _mm_and_si128(_mm_srli_epi16(packed, 4), mask);
      accumulate(i, 0, _mm_unpacklo_epi64(lo, hi));
    }
    const rabitqlib::ConstExDataMap<float> data(object, dim, 4);
    const float ip = _mm512_reduce_add_ps(combined());
    const float centered = ip + rounded_product(lut.correction, 15.0F);
    distance = (data.f_add_ex() + lut.centroid_distance) +
               rounded_product(data.f_rescale_ex(), centered);
  } else {
    sums[0] = combined();
    for (; dim - i >= 16; i += 16) accumulate(i, 0);
    if (i < dim) {
      const auto mask = static_cast<__mmask16>((1u << (dim - i)) - 1);
      const auto x = _mm512_maskz_loadu_ps(mask, object + i * sizeof(float));
      const auto diff =
          _mm512_sub_ps(_mm512_maskz_loadu_ps(mask, query + i), x);
      sums[0] = _mm512_fmadd_ps(diff, diff, sums[0]);
    }
    for (; i < padded; i += 16) edges.accumulate(i, 0);
    distance = _mm512_reduce_add_ps(sums[0]);
  }
  return edges.finish(padded, estimates, threshold, distance);
}
}  // namespace

FusedScan fused_scan_vnni(unsigned bits) {
  if (bits == 4) return scan<VertexScore::RaBitQ4>;
  if (bits == 0) return scan<VertexScore::Fp32>;
  return nullptr;
}

uint32_t scan_edges_vnni(const char *packet, const LookupTable &lut,
                         size_t padded, float *estimates, float threshold,
                         float distance) {
  EdgeAccumulator edges{packet, lut};
  // Keep independent packet and LUT loads in flight across a 128-coordinate
  // block. The remaining packet is padded to a multiple of 32 coordinates.
  size_t i = 0;
  for (; padded - i >= 128; i += 128) {
    for (size_t j = 0; j < 128; j += 32) {
      edges.accumulate(i + j, 0);
      edges.accumulate(i + j + 16, 1);
    }
  }
  for (; i < padded; i += 32) {
    edges.accumulate(i, 0);
    edges.accumulate(i + 16, 1);
  }
  return edges.finish(padded, estimates, threshold, distance);
}
}  // namespace zvec::core::symphony_qg
