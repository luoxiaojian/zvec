// Copyright 2025-present the zvec project
// SPDX-License-Identifier: Apache-2.0
#include "zvec_rabitq_qg_build.h"
#include <cstring>
#include "rabitqlib/core/encoder.hpp"
#include "rabitqlib/core/rotator.hpp"
#include "rabitqlib/index/symqg/qg_builder.hpp"

namespace rabitqlib::zvec_qg {

namespace {
// The pinned library only passes a seed to its FHT rotator. Supply the same
// seeded Gaussian/QR construction for zvec's additional dimensions below 64.
void seed_matrix(Rotator<float> &rotator, size_t dim, size_t padded,
                 uint32_t seed) {
  if (dim >= 64) return;
  auto gaussian = random_gaussian_matrix<float>(padded, padded, seed);
  Eigen::HouseholderQR<RowMajorMatrix<float>> qr(gaussian);
  RowMajorMatrix<float> matrix = qr.householderQ().transpose();
  rotator.load(reinterpret_cast<const char *>(matrix.data()));
}
}  // namespace

void build(const float *vectors, size_t rows, size_t dimension, size_t degree,
           uint32_t ef_construction, size_t threads, uint32_t seed,
           bool random_init, unsigned bits, uint32_t &entry_point,
           std::vector<char> &edges, std::vector<char> &rotation,
           std::vector<float> &centroid,
           const std::function<char *()> &allocate_rows, size_t stride,
           size_t edge_offset, void (*pack_fp16)(const float *, char *, size_t),
           const RunWorkers &run_workers) {
  const auto type =
      dimension < 64 ? RotatorType::MatrixRotator : RotatorType::FhtKacRotator;
  const size_t padded = (dimension + 31) / 32 * 32;
  entry_point = 0;
  if (rows <= degree) {
    if (!rows || !bits) return;
    char *encoded = allocate_rows();
    if (bits == 16) {
      for (size_t i = 0; i < rows; ++i)
        pack_fp16(vectors + i * dimension, encoded + i * stride, dimension);
      return;
    }
    // There are too few neighbors for a FastScan packet. Keep exactly the
    // object representation used by the graph so these rows can still be
    // scored.
    std::unique_ptr<Rotator<float>> rotator(
        choose_rotator<float>(dimension, type, padded, seed));
    seed_matrix(*rotator, dimension, padded, seed);
    rotation.resize(rotator->dump_bytes());
    rotator->save(rotation.data());
    centroid.resize(padded);
    const auto mean = compute_centroid(vectors, rows, dimension, 1);
    rotator->rotate(mean.data(), centroid.data());
    std::vector<float> rotated(padded);
    std::vector<uint8_t> codes(padded);
    for (size_t i = 0; i < rows; ++i) {
      rotator->rotate(vectors + i * dimension, rotated.data());
      ExDataMap<float> object(encoded + i * stride, padded, 4);
      float add, scale, error = 0;
      quant::quantize_full_single(rotated.data(), centroid.data(), padded, 4,
                                  codes.data(), add, scale, error, METRIC_L2);
      object.f_add_ex() = add;
      object.f_rescale_ex() = scale;
      quant::rabitq_impl::ex_bits::packing_rabitqplus_code(
          codes.data(), object.ex_code(), padded, 4);
    }
    return;
  }

  symqg::QuantizedGraph<float> graph(rows, dimension, degree, METRIC_L2, type,
                                     bits == 4 ? 4 : 0, seed);
  seed_matrix(graph.rotator(), dimension, padded, seed);
  if (!run_workers) threads = 1;
  {
    symqg::QGBuilder builder(graph, ef_construction, vectors, threads,
                             random_init ? symqg::QGInitialization::Random
                                         : symqg::QGInitialization::PiPNN,
                             seed, false, run_workers);
    builder.build();
  }
  char *encoded = bits ? allocate_rows() : nullptr;
  const size_t packet_bytes = graph.edge_packet_bytes();
  if (!bits) edges.resize(packet_bytes * rows);
  for (uint32_t id = 0; id < rows; ++id) {
    if (bits) {
      char *row = encoded + id * stride;
      if (bits == 16)
        pack_fp16(vectors + id * dimension, row, dimension);
      else
        std::memcpy(row, graph.object(id), graph.object_bytes());
      std::memcpy(row + edge_offset, graph.edge_packet(id), packet_bytes);
    } else {
      std::memcpy(edges.data() + id * packet_bytes, graph.edge_packet(id),
                  packet_bytes);
    }
  }
  entry_point = graph.entry_point();
  centroid = graph.centroid();
  rotation.resize(graph.rotator().dump_bytes());
  graph.rotator().save(rotation.data());
}

}  // namespace rabitqlib::zvec_qg
