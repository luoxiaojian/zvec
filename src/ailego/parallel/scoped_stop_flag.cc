// Copyright 2025-present the zvec project
//
// Licensed under the Apache License, Version 2.0 (the "License");
// you may not use this file except in compliance with the License.
// You may obtain a copy of the License at
//
//     http://www.apache.org/licenses/LICENSE-2.0
//
// Unless required by applicable law or agreed to in writing, software
// distributed under the License is distributed on an "AS IS" BASIS,
// WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
// See the License for the specific language governing permissions and
// limitations under the License.

#include "scoped_stop_flag.h"

namespace zvec::ailego {
namespace {
thread_local std::atomic<bool> *stop_flag = nullptr;
}

ScopedStopFlag::ScopedStopFlag(std::atomic<bool> &flag) noexcept
    : previous_(stop_flag) {
  stop_flag = &flag;
}

ScopedStopFlag::~ScopedStopFlag() {
  stop_flag = previous_;
}

std::atomic<bool> *ScopedStopFlag::current() noexcept {
  return stop_flag;
}

}  // namespace zvec::ailego
