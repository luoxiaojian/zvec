// Copyright 2025-present the zvec project
// SPDX-License-Identifier: Apache-2.0
#pragma once

#include <memory>

namespace zvec::core {

class SymphonyQGScratch {
 public:
  SymphonyQGScratch();
  ~SymphonyQGScratch();

 private:
  friend class SymphonyQGAlgorithm;
  struct Buffers;
  std::unique_ptr<Buffers> buffers_;
};

}  // namespace zvec::core
