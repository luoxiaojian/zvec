// Copyright 2025-present the zvec project
// SPDX-License-Identifier: Apache-2.0
#pragma once

#include <cmath>
#include <zvec/core/framework/index_meta.h>

namespace zvec::core {

inline constexpr char PARAM_SYMPHONY_QG_EF_CONSTRUCTION[] =
    "symphony_qg.builder.ef_construction";
inline constexpr char PARAM_SYMPHONY_QG_BUILD_THREADS[] =
    "symphony_qg.builder.threads";
inline constexpr char PARAM_SYMPHONY_QG_COMPACT_FP16[] =
    "symphony_qg.builder.compact_fp16";
inline constexpr char PARAM_SYMPHONY_QG_STORAGE_BITS[] =
    "symphony_qg.builder.storage_bits";
inline constexpr char PARAM_SYMPHONY_QG_INITIALIZATION[] =
    "symphony_qg.builder.initialization";
inline constexpr char PARAM_SYMPHONY_QG_SEED[] = "symphony_qg.builder.seed";
inline constexpr char PARAM_SYMPHONY_QG_DISTANCE_RATIO[] =
    "symphony_qg.searcher.distance_ratio";
inline constexpr char PARAM_SYMPHONY_QG_USE_LANDMARKS[] =
    "symphony_qg.searcher.use_landmarks";
inline bool SymphonyQGValidDistanceRatio(float value) {
  return value == 0 || (value >= 1 && std::isfinite(value));
}
inline constexpr char PARAM_SYMPHONY_QG_EF[] = "symphony_qg.searcher.ef";
inline constexpr uint32_t kSymphonyQGRevision = 1;

inline bool SymphonyQGSupports(const IndexMeta &meta) {
  return meta.meta_type() == IndexMeta::MT_DENSE &&
         meta.data_type() == IndexMeta::DataType::DT_FP32 &&
         meta.metric_name() == "SquaredEuclidean" && meta.dimension() > 0 &&
         meta.dimension() <= 65536 &&
         meta.element_size() == sizeof(float) * size_t{meta.dimension()};
}

}  // namespace zvec::core
