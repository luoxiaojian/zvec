#pragma once

#include <cstdint>

namespace zvec {

// Raw buffers for a non-empty Arrow chunk. The owning column retains them.
struct ArrowChunkSpan {
  const uint8_t *validity;
  const uint8_t *values;
  const uint8_t *offsets;
  int64_t offset;
  int64_t length;
};

}  // namespace zvec
