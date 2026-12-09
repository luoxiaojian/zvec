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

#include <map>
#include <ailego/pattern/defer.h>
#include <zvec/ailego/io/file.h>
#include <zvec/core/interface/index.h>
#include "algorithm/symphony_qg/symphony_qg_params.h"
#include "utility/utility_params.h"
#if RABITQ_SUPPORTED
#include "algorithm/symphony_qg/symphony_qg_context.h"
#endif

namespace zvec::core_interface {

// Keep the source rows fetchable and retryable during construction. The
// builder consumes this holder directly, including noncontiguous document IDs.
class SymphonyQGIndex::PendingRows final : public core::IndexHolder {
 public:
  explicit PendingRows(uint32_t dimension) : dimension_(dimension) {}
  size_t count() const override {
    return rows.size();
  }
  size_t dimension() const override {
    return dimension_;
  }
  size_t element_size() const override {
    return sizeof(float) * dimension_;
  }
  core::IndexMeta::DataType data_type() const override {
    return core::IndexMeta::DT_FP32;
  }
  bool multipass() const override {
    return true;
  }
  Iterator::Pointer create_iterator() override {
    return std::make_unique<RowIterator>(rows);
  }

  using RowMap = std::map<uint32_t, std::string>;
  RowMap rows;

 private:
  class RowIterator final : public Iterator {
   public:
    explicit RowIterator(const RowMap &map)
        : it_(map.begin()), end_(map.end()) {}
    bool is_valid() const override {
      return it_ != end_;
    }
    const void *data() const override {
      return it_->second.data();
    }
    uint64_t key() const override {
      return it_->first;
    }
    void next() override {
      ++it_;
    }

   private:
    RowMap::const_iterator it_, end_;
  };
  uint32_t dimension_;
};

int SymphonyQGIndex::create_and_init_streamer(const BaseIndexParam &param) {
  const auto *settings = dynamic_cast<const SymphonyQGIndexParam *>(&param);
  if (!settings || settings->dimension < 1 ||
      settings->dimension > MAX_DIMENSION || settings->ef_construction <= 0 ||
      (settings->storage_bits != 0 && settings->storage_bits != 4 &&
       settings->storage_bits != 16) ||
      (settings->initialization != SymphonyQGInitialization::kPiPNN &&
       settings->initialization != SymphonyQGInitialization::kRandom)) {
    return core::IndexError_InvalidArgument;
  }
  if (!RABITQ_SUPPORTED || settings->is_sparse ||
      settings->data_type != DataType::DT_FP32 ||
      settings->metric_type != MetricType::kL2sq ||
      settings->use_external_vector ||
      settings->preprocess_param.type != PreprocessorType::kNone ||
      (settings->quantizer_param &&
       (settings->quantizer_param->type != QuantizerType::kNone ||
        settings->quantizer_param->enable_rotate))) {
    return core::IndexError_Unsupported;
  }
  settings_ = *settings;
  proxima_index_params_.set(core::PARAM_SYMPHONY_QG_EF_CONSTRUCTION,
                            static_cast<uint32_t>(settings_.ef_construction));
  proxima_index_params_.set(core::PARAM_SYMPHONY_QG_STORAGE_BITS,
                            settings_.storage_bits);
  proxima_index_params_.set(core::PARAM_SYMPHONY_QG_SEED, settings_.seed);
  proxima_index_params_.set(
      core::PARAM_SYMPHONY_QG_INITIALIZATION,
      std::string(settings_.initialization == SymphonyQGInitialization::kPiPNN
                      ? "pipnn"
                      : "random"));
  streamer_ = core::IndexFactory::CreateStreamer("SymphonyQGStreamer");
  if (!streamer_) return core::IndexError_NoExist;
  return streamer_->init(proxima_index_meta_, proxima_index_params_);
}

BaseIndexParam::Pointer SymphonyQGIndex::get_param() const {
  auto params = std::make_shared<SymphonyQGIndexParam>(settings_);
  if (is_open_ && is_trained_) {
    const auto &stored = streamer_->meta().builder_params();
    uint32_t ef = kDefaultSymphonyQGEfConstruction;
    stored.get(core::PARAM_SYMPHONY_QG_EF_CONSTRUCTION, &ef);
    params->ef_construction = static_cast<int>(ef);
    params->storage_bits = 0;
    stored.get(core::PARAM_SYMPHONY_QG_STORAGE_BITS, &params->storage_bits);
    params->seed = 42;
    stored.get(core::PARAM_SYMPHONY_QG_SEED, &params->seed);
    std::string init = "pipnn";
    stored.get(core::PARAM_SYMPHONY_QG_INITIALIZATION, &init);
    params->initialization = init == "random"
                                 ? SymphonyQGInitialization::kRandom
                                 : SymphonyQGInitialization::kPiPNN;
  }
  return params;
}

int SymphonyQGIndex::open(const std::string &path, StorageOptions options) try {
  if (is_open_) return core::IndexError_NoReady;
  if (options.read_only && options.create_new)
    return core::IndexError_InvalidArgument;

  const char *storage_name;
  ailego::Params storage_params;
  switch (options.type) {
    case StorageOptions::StorageType::kMMAP:
      storage_name = "FileReadStorage";
      break;
    case StorageOptions::StorageType::kBufferPool:
      storage_name = "BufferReadStorage";
      storage_params.set(core::BUFFER_READ_STORAGE_WARMUP_MODE,
                         core::BUFFER_READ_STORAGE_WARMUP_NONE);
      break;
    default:
      return core::IndexError_Unsupported;
  }
  auto storage = core::IndexFactory::CreateStorage(storage_name);
  if (!storage) return core::IndexError_NoExist;
  int ret = storage->init(storage_params);
  if (ret != 0) return ret;
  // close() cleans the streamer; the same Index can open another block.
  ret = streamer_->init(proxima_index_meta_, proxima_index_params_);
  if (ret != 0) return ret;
  auto pending =
      options.create_new
          ? std::make_shared<PendingRows>(proxima_index_meta_.dimension())
          : nullptr;
  if (!options.create_new) {
    ret = storage->open(path, false);
    if (ret != 0) return ret;
    ret = streamer_->open(storage);
    storage->close();  // The reader owns its search layout.
    if (ret != 0) return ret;
  }
  storage_ = std::move(storage);
  path_ = path;
  pending_ = std::move(pending);
  builder_.reset();
  build_stage_ = BuildStage::kCollecting;
  is_open_ = true;
  is_trained_ = !options.create_new;
  is_read_only_ = options.read_only;
  return 0;
} catch (const std::bad_alloc &) {
  return core::IndexError_NoMemory;
}

int SymphonyQGIndex::add(const VectorData &vector, uint32_t key) try {
  const auto *dense = std::get_if<DenseVector>(&vector.vector);
  if (!dense || !dense->data) return core::IndexError_InvalidArgument;
  std::lock_guard<std::mutex> lock(build_mutex_);
  if (!is_open_ || is_read_only_ || is_trained_ ||
      build_stage_ != BuildStage::kCollecting)
    return core::IndexError_NoReady;
  pending_->rows.insert_or_assign(
      key, std::string(static_cast<const char *>(dense->data),
                       input_vector_meta_.element_size()));
  return 0;
} catch (const std::bad_alloc &) {
  return core::IndexError_NoMemory;
}

int SymphonyQGIndex::_dense_fetch(uint32_t key, VectorDataBuffer *vector) try {
  if (is_trained_) return Index::_dense_fetch(key, vector);
  std::lock_guard<std::mutex> lock(build_mutex_);
  if (is_trained_) return Index::_dense_fetch(key, vector);
  if (!pending_) return core::IndexError_NoReady;
  auto it = pending_->rows.find(key);
  if (it == pending_->rows.end()) return core::IndexError_NoExist;
  vector->vector_buffer = DenseVectorBuffer{it->second};
  return 0;
} catch (const std::bad_alloc &) {
  return core::IndexError_NoMemory;
}

int SymphonyQGIndex::reset_builder(uint32_t max_threads, bool compact_fp16) {
  auto builder = core::IndexFactory::CreateBuilder("SymphonyQGBuilder");
  if (!builder) return core::IndexError_NoExist;
  auto params = proxima_index_params_;
  if (compact_fp16) params.set(core::PARAM_SYMPHONY_QG_COMPACT_FP16, true);
  if (max_threads)
    params.set(core::PARAM_SYMPHONY_QG_BUILD_THREADS, max_threads);
  int ret = builder->init(proxima_index_meta_, params);
  if (ret == 0) builder_ = std::move(builder);
  return ret;
}

int SymphonyQGIndex::train() try {
  std::lock_guard<std::mutex> lock(build_mutex_);
  if (!is_open_) return core::IndexError_NoReady;
  if (is_trained_) return 0;
  if (is_read_only_) return core::IndexError_NoReady;
  if (build_stage_ == BuildStage::kCollecting) {
    int ret = reset_builder();
    if (ret != 0) return ret;
    ret = builder_->train(pending_);
    if (ret != 0) return ret;
    ret = builder_->build(pending_);
    if (ret != 0) return ret;
    build_stage_ = BuildStage::kBuilt;
  }
  return publish();
} catch (const std::bad_alloc &) {
  return core::IndexError_NoMemory;
}

core::IndexProvider::Pointer SymphonyQGIndex::fp16_compaction_source(
    const Index::Pointer &source) const {
  if (settings_.storage_bits != 16) return nullptr;
  const auto *qg = dynamic_cast<const SymphonyQGIndex *>(source.get());
  if (!qg || !qg->is_open_ || !qg->is_trained_) return nullptr;
  const auto original =
      std::static_pointer_cast<SymphonyQGIndexParam>(qg->get_param());
  if (original->storage_bits != 0 ||
      original->dimension != settings_.dimension ||
      original->seed != settings_.seed ||
      original->initialization != settings_.initialization ||
      original->ef_construction != settings_.ef_construction)
    return nullptr;
  auto provider = qg->create_index_provider();
  if (!provider) return nullptr;
  // A regular merge renumbers the remaining rows in iteration order. Direct
  // conversion can retain the original key table when the two are identical.
  auto it = provider->create_iterator();
  uint64_t ordinal = 0;
  while (it && it->is_valid()) {
    if (it->key() != ordinal++) return nullptr;
    it->next();
  }
  return it && !it->status() && ordinal == provider->count() ? provider
                                                             : nullptr;
}

int SymphonyQGIndex::merge(const std::vector<Index::Pointer> &indexes,
                           const IndexFilter &filter,
                           const MergeOptions &options) try {
  std::lock_guard<std::mutex> lock(build_mutex_);
  if (indexes.empty()) return 0;
  if (!is_open_ || is_read_only_ || is_trained_ ||
      (pending_ && pending_->count()))
    return core::IndexError_NoReady;
  if (!options.write_concurrency) return core::IndexError_InvalidArgument;
  auto source = indexes.size() == 1 && !filter.is_valid()
                    ? fp16_compaction_source(indexes.front())
                    : nullptr;
  // An explicit merge can change the input or filter after a failed dump.
  // train()/flush() instead resume that dump without building the graph again.
  auto previous = builder_;
  int ret = reset_builder(options.write_concurrency, source != nullptr);
  if (ret != 0) return ret;
  bool built = false;
  AILEGO_DEFER([&] {
    if (!built) builder_ = std::move(previous);
  });
  ret = source ? builder_->build(std::move(source))
               : Index::merge(indexes, filter, options);
  if (ret != 0) return ret;
  built = true;
  previous.reset();
  build_stage_ = BuildStage::kBuilt;
  return publish();
} catch (const std::bad_alloc &) {
  return core::IndexError_NoMemory;
}

int SymphonyQGIndex::publish() {
  if (build_stage_ == BuildStage::kBuilt) {
    auto dumper = core::IndexFactory::CreateDumper("FileDumper");
    if (!dumper) return core::IndexError_NoExist;
    // Complete the package before replacing a previous snapshot at this path.
    ailego::StagedPath staged;
    if (!staged.prepare(path_)) return core::IndexError_CreateFile;
    int ret = dumper->create(staged.path());
    if (ret != 0) return ret;
    ret = builder_->dump(dumper);
    const int close_status = dumper->close();
    if (ret != 0) return ret;
    if (close_status != 0) return close_status;
    if (!ailego::File::Rename(staged.path(), path_))
      return core::IndexError_WriteData;
    build_stage_ = BuildStage::kDumped;
    builder_.reset();
    pending_.reset();
  }
  int ret = storage_->open(path_, false);
  if (ret != 0) return ret;
  ret = streamer_->open(storage_);
  storage_->close();
  if (ret != 0) return ret;
  is_trained_ = true;
  return 0;
}

int SymphonyQGIndex::_prepare_for_search(
    const VectorData &, const BaseIndexQueryParam::Pointer &param,
    core::IndexContext::Pointer &context) {
  const auto *query = dynamic_cast<const SymphonyQGQueryParam *>(param.get());
  if (!query || !query->ef_search ||
      !core::SymphonyQGValidDistanceRatio(query->distance_ratio))
    return core::IndexError_InvalidArgument;
  _set_group_by_on_context(param, context);
  context->set_topk(query->topk);
  context->set_fetch_vector(query->fetch_vector);
  if (query->filter)
    context->set_filter(*query->filter);
  else
    context->reset_filter();
  if (query->radius > 0.0f)
    context->set_threshold(query->radius);
  else
    context->reset_threshold();
#if RABITQ_SUPPORTED
  auto *qg = dynamic_cast<core::SymphonyQGContext *>(context.get());
  if (!qg) return core::IndexError_Cast;
  qg->set_search_options(query->ef_search, query->distance_ratio,
                         query->use_landmarks);
  return 0;
#else
  return core::IndexError_Unsupported;
#endif
}

}  // namespace zvec::core_interface
