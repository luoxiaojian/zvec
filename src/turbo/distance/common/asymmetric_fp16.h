// Copyright 2026-present the zvec project
// SPDX-License-Identifier: Apache-2.0
#pragma once

#include <cstddef>

namespace zvec::turbo {

// A full-precision query and a possibly byte-aligned packed IEEE binary16 row.
// Inner product follows Turbo's distance convention and returns the negative
// dot.
using Fp32Fp16Kernel = float(const float *query, const void *object,
                             size_t dim);

namespace scalar {
Fp32Fp16Kernel squared_euclidean_fp32_fp16;
Fp32Fp16Kernel inner_product_fp32_fp16;
Fp32Fp16Kernel cosine_fp32_fp16;
}  // namespace scalar

namespace avx2 {
bool fp32_fp16_kernels_available();
Fp32Fp16Kernel squared_euclidean_fp32_fp16;
Fp32Fp16Kernel inner_product_fp32_fp16;
Fp32Fp16Kernel cosine_fp32_fp16;
}  // namespace avx2

namespace avx512 {
bool fp32_fp16_kernels_available();
Fp32Fp16Kernel squared_euclidean_fp32_fp16;
Fp32Fp16Kernel inner_product_fp32_fp16;
Fp32Fp16Kernel cosine_fp32_fp16;
}  // namespace avx512

namespace neon {
bool fp32_fp16_kernels_available();
Fp32Fp16Kernel squared_euclidean_fp32_fp16;
Fp32Fp16Kernel inner_product_fp32_fp16;
Fp32Fp16Kernel cosine_fp32_fp16;
}  // namespace neon

}  // namespace zvec::turbo
