// Copyright 2025-present the zvec project
// SPDX-License-Identifier: Apache-2.0
#include <exception>
#include <thread>
#include <zvec/ailego/utility/time_helper.h>
#include <zvec/core/framework/index_builder.h>
#include <zvec/core/framework/index_factory.h>
#include "symphony_qg_algorithm.h"
#include "symphony_qg_params.h"
#include "symphony_qg_storage.h"

namespace zvec::core {

namespace {

// The graph builder calls one synchronous phase at a time, using stable
// worker slots for its accumulators. Always drain submitted work before
// releasing either the callback or its captured graph state.
void run_phase(IndexThreads *threads, size_t count,
               const SymphonyQGAlgorithm::Worker &work) {
  if (!threads || count < 2) {
    for (size_t slot = 0; slot < count; ++slot) work(slot);
    return;
  }
  auto group = threads->make_group();
  if (!group) throw std::bad_alloc{};
  std::vector<std::exception_ptr> errors(count);
  try {
    for (size_t slot = 0; slot < count; ++slot) {
      group->submit(ailego::Closure::New([&, slot] {
        try {
          work(slot);
        } catch (...) {
          errors[slot] = std::current_exception();
        }
      }));
    }
  } catch (...) {
    group->wait_finish();
    throw;
  }
  group->wait_finish();
  for (const auto &error : errors) {
    if (error) std::rethrow_exception(error);
  }
}

}  // namespace

class SymphonyQGBuilder final : public IndexBuilder {
 public:
  int init(const IndexMeta &meta, const ailego::Params &params) override {
    if (!SymphonyQGSupports(meta)) return IndexError_Unsupported;
    uint32_t ef = 200;
    params.get(PARAM_SYMPHONY_QG_EF_CONSTRUCTION, &ef);
    uint32_t storage_bits = 0, seed = 42;
    std::string initialization = "pipnn";
    params.get(PARAM_SYMPHONY_QG_STORAGE_BITS, &storage_bits);
    params.get(PARAM_SYMPHONY_QG_SEED, &seed);
    params.get(PARAM_SYMPHONY_QG_INITIALIZATION, &initialization);
    if (!ef || (storage_bits != 0 && storage_bits != 16 && storage_bits != 4) ||
        (initialization != "pipnn" && initialization != "random"))
      return IndexError_InvalidArgument;
    cleanup();
    params.get(PARAM_SYMPHONY_QG_BUILD_THREADS, &thread_limit_);
    params.get(PARAM_SYMPHONY_QG_COMPACT_FP16, &compact_fp16_);
    ef_ = ef;
    storage_bits_ = storage_bits;
    seed_ = seed;
    random_init_ = initialization == "random";
    meta_ = meta;
    initialized_ = true;
    auto persisted = params;
    persisted.erase(PARAM_SYMPHONY_QG_COMPACT_FP16);
    persisted.erase(PARAM_SYMPHONY_QG_BUILD_THREADS);
    meta_.set_builder("SymphonyQGBuilder", kSymphonyQGRevision, persisted);
    meta_.set_searcher("SymphonyQGSearcher", kSymphonyQGRevision,
                       ailego::Params{});
    meta_.set_streamer("SymphonyQGStreamer", kSymphonyQGRevision,
                       ailego::Params{});
    return 0;
  }

  int train(IndexThreads::Pointer, IndexHolder::Pointer holder) override {
    if (!initialized_) return IndexError_NoReady;
    if (!holder) return IndexError_InvalidArgument;
    return holder->is_matched(meta_) ? 0 : IndexError_Mismatch;
  }

  int build(IndexThreads::Pointer threads, IndexHolder::Pointer holder) override
      try {
    const int status = train(threads, holder);
    if (status) return status;
    const auto start = ailego::Monotime::MilliSeconds();
    auto next = std::make_shared<SymphonyQGStorage>();
    auto &rows = next->entity;
    rows.dimension = meta_.dimension();
    rows.storage_bits = storage_bits_;
    rows.seed = seed_;
    rows.random_init = random_init_;
    if (compact_fp16_) {
      auto source = std::dynamic_pointer_cast<SymphonyQGStorage>(holder);
      int ret = next->compact_fp16_from(std::move(source));
      if (ret) return ret;
    } else {
      int ret = build_graph(threads, holder, next.get());
      if (ret) return ret;
    }
    storage_ = std::move(next);
    stats_.set_built_count(storage_->count());
    stats_.set_built_costtime(ailego::Monotime::MilliSeconds() - start);
    return 0;
  } catch (const std::bad_alloc &) {
    return IndexError_NoMemory;
  } catch (const std::invalid_argument &e) {
    LOG_ERROR("Invalid SymphonyQG build input: %s", e.what());
    return IndexError_InvalidArgument;
  } catch (const std::exception &e) {
    LOG_ERROR("SymphonyQG build failed: %s", e.what());
    return IndexError_Runtime;
  }

  int dump(const IndexDumper::Pointer &dumper) override {
    if (!storage_) return IndexError_NoReady;
    if (!dumper) return IndexError_InvalidArgument;
    const auto start = ailego::Monotime::MilliSeconds();
    int ret = IndexHelper::SerializeToDumper(meta_, dumper.get());
    if (ret) return ret;
    ret = storage_->dump(*dumper);
    if (ret) return ret;
    stats_.set_dumped_count(storage_->count());
    stats_.set_dumped_costtime(ailego::Monotime::MilliSeconds() - start);
    return 0;
  }

  int cleanup() override {
    initialized_ = false;
    thread_limit_ = 0;
    compact_fp16_ = false;
    storage_.reset();
    meta_.clear();
    stats_.clear();
    return 0;
  }
  const Stats &stats() const override {
    return stats_;
  }

 private:
  int build_graph(IndexThreads::Pointer threads,
                  const IndexHolder::Pointer &holder,
                  SymphonyQGStorage *next) const {
    auto &rows = next->entity;
    const size_t expected = holder->count();
    if (expected != size_t(-1)) {
      if (expected > INT32_MAX ||
          expected > rows.vectors.max_size() / rows.dimension)
        return IndexError_InvalidLength;
      next->keys.reserve(expected);
      rows.vectors.reserve(expected * rows.dimension);
    }
    auto it = holder->create_iterator();
    if (!it) return IndexError_Runtime;
    while (it->is_valid()) {
      const uint64_t key = it->key();
      if (it->status()) return it->status();
      const void *data = it->data();
      if (it->status()) return it->status();
      if (!data) return IndexError_ReadData;
      if (next->keys.size() >= INT32_MAX) return IndexError_InvalidLength;
      const size_t offset = rows.vectors.size();
      rows.vectors.resize(offset + rows.dimension);
      std::memcpy(rows.vectors.data() + offset, data, meta_.element_size());
      next->keys.push_back(key);
      it->next();
    }
    if (it->status()) return it->status();
    if (!next->index_keys()) return IndexError_Duplicate;
    size_t workers;
    if (threads) {
      if (!threads->count()) return IndexError_InvalidArgument;
      // Waiting on the same pool could deadlock other concurrent builds.
      workers = threads->indexof_this() < 0 ? threads->count() : 1;
    } else {
      // Direct builds own their pool. Amortize worker startup over the
      // collected rows and keep small segments on the caller's thread.
      constexpr size_t kRowsPerWorker = 512;
      const size_t by_rows = std::max<size_t>(1, rows.size() / kRowsPerWorker);
      workers = std::min<size_t>(
          std::max(1u, std::thread::hardware_concurrency()), by_rows);
    }
    if (thread_limit_) workers = std::min<size_t>(workers, thread_limit_);
    if (!threads && workers > 1)
      threads = std::make_shared<SingleQueueIndexThreads>(
          static_cast<uint32_t>(workers), false);
    const uint32_t effective_ef =
        std::min<size_t>(ef_, std::max<size_t>(1, rows.size()));
    SymphonyQGAlgorithm::build(rows, effective_ef, workers,
                               [&](size_t slots, const auto &work) {
                                 run_phase(threads.get(), slots, work);
                               });
    return 0;
  }

  bool initialized_{false};
  IndexMeta meta_;
  uint32_t ef_{200}, storage_bits_{0}, seed_{42};
  bool random_init_{false}, compact_fp16_{false};
  uint32_t thread_limit_{0};
  std::shared_ptr<SymphonyQGStorage> storage_;
  Stats stats_;
};

INDEX_FACTORY_REGISTER_BUILDER(SymphonyQGBuilder);

}  // namespace zvec::core
