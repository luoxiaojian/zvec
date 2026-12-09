// Copyright 2025-present the zvec project
// SPDX-License-Identifier: Apache-2.0
#include <algorithm>
#include <cmath>
#include <map>
#include <unordered_set>
#include <zvec/ailego/container/heap.h>
#include <zvec/ailego/utility/time_helper.h>
#include <zvec/core/framework/index_factory.h>
#include "symphony_qg_algorithm.h"
#include "symphony_qg_context.h"
#include "symphony_qg_storage.h"

namespace zvec::core {
namespace {

using ContextPtr = IndexContext::Pointer;
using Keys = std::vector<std::vector<uint64_t>>;
using Heap = ailego::KeyValueHeap<uint32_t, float>;

int add_document(const SymphonyQGStorage &storage, uint32_t id, float distance,
                 bool fetch, IndexDocumentList &docs) {
  const uint64_t key = storage.key_at(id);
  if (fetch) {
    IndexStorage::MemoryBlock block;
    const int ret = storage.read_vector(id, block);
    if (ret) return ret;
    docs.emplace_back(key, distance, id, std::move(block));
  } else {
    docs.emplace_back(key, distance, id);
  }
  return 0;
}

int scan(const SymphonyQGStorage &storage, const float *query,
         const std::vector<uint64_t> *keys, const SymphonyQGContext &ctx,
         IndexDocumentList &docs, IndexGroupDocumentList &groups) {
  Heap heap;
  heap.limit_on_demand(ctx.topk());
  std::map<std::string, Heap> group_heaps;
  IndexStorage::MemoryBlock block;
  auto collect = [&](uint32_t id) -> int {
    const uint64_t key = storage.key_at(id);
    if (ctx.filter()(key)) return 0;
    int ret = storage.read_vector(id, block, false);
    if (ret) return ret;
    const float distance = SymphonyQGAlgorithm::squared_distance(
        static_cast<const float *>(block.data()), query, storage.dimension());
    if (distance > ctx.threshold()) return 0;
    if (ctx.group_count()) {
      auto [it, inserted] = group_heaps.try_emplace(ctx.group_by()(key));
      if (inserted) it->second.limit_on_demand(ctx.group_topk());
      it->second.emplace(id, distance);
    } else {
      heap.emplace(id, distance);
    }
    return 0;
  };
  if (keys) {
    std::unordered_set<uint32_t> seen;
    for (uint64_t key : *keys) {
      uint32_t id;
      if (storage.find(key, id) && seen.insert(id).second) {
        int ret = collect(id);
        if (ret) return ret;
      }
    }
  } else {
    for (uint32_t id = 0; id < storage.count(); ++id) {
      int ret = collect(id);
      if (ret) return ret;
    }
  }

  auto materialize = [&](const Heap &selected, IndexDocumentList &result) {
    result.reserve(selected.size());
    for (const auto &[id, score] : selected) {
      int ret = add_document(storage, id, score, ctx.fetch_vector(), result);
      if (ret) return ret;
    }
    return 0;
  };
  if (!ctx.group_count()) {
    heap.sort();
    return materialize(heap, docs);
  }
  std::vector<decltype(group_heaps)::iterator> ordered;
  for (auto it = group_heaps.begin(); it != group_heaps.end(); ++it) {
    it->second.sort();
    ordered.push_back(it);
  }
  const size_t n = std::min<size_t>(ctx.group_count(), ordered.size());
  std::partial_sort(ordered.begin(), ordered.begin() + n, ordered.end(),
                    [](const auto &a, const auto &b) {
                      return std::tie(a->second.front().second, a->first) <
                             std::tie(b->second.front().second, b->first);
                    });
  groups.resize(n);
  for (size_t i = 0; i < n; ++i) {
    groups[i].set_group_id(ordered[i]->first);
    int ret = materialize(ordered[i]->second, *groups[i].mutable_docs());
    if (ret) return ret;
  }
  return 0;
}

// Both framework entry points read the same sealed format. The streamer
// supplies the provider used when collection segments are merged.
template <typename Base>
class SymphonyQGReader : public Base {
 public:
  const IndexMeta &meta() const override {
    return meta_;
  }
  const IndexRunner::Stats &stats() const override {
    return stats_;
  }
  IndexProvider::Pointer create_provider() const override {
    return rows_ ? rows_ : empty_;
  }
  ContextPtr create_context() const override try {
    return std::make_unique<SymphonyQGContext>(ef_, distance_ratio_,
                                               use_landmarks_);
  } catch (const std::bad_alloc &) {
    return nullptr;
  }

  int unload() override {
    rows_.reset();
    stats_.clear();
    loaded_ = false;
    return 0;
  }
  int cleanup() override {
    unload();
    meta_.clear();
    params_.clear();
    initialized_ = false;
    return 0;
  }
  const void *get_vector(uint64_t key) const override {
    return rows_ ? rows_->get_vector(key) : nullptr;
  }
  const void *get_vector_by_id(uint32_t row_id) const override {
    return get_vector(row_id);
  }
  int get_vector(uint64_t key,
                 IndexStorage::MemoryBlock &block) const override {
    return rows_ ? rows_->get_vector(key, block) : IndexError_NoReady;
  }
  int get_vector_by_id(uint32_t row_id,
                       IndexStorage::MemoryBlock &block) const override {
    return get_vector(row_id, block);
  }
  int get_vector_by_key(uint64_t key,
                        IndexStorage::MemoryBlock &block) const override {
    return get_vector(key, block);
  }
  int get_vector(uint64_t key, ContextPtr &, std::string &vec) const override {
    IndexStorage::MemoryBlock block;
    int ret = get_vector(key, block);
    if (!ret)
      vec.assign(static_cast<const char *>(block.data()), meta_.element_size());
    return ret;
  }
  int search_impl(const void *query, const IndexQueryMeta &qmeta,
                  ContextPtr &ctx) const override {
    return search_impl(query, qmeta, 1, ctx);
  }
  int search_impl(const void *query, const IndexQueryMeta &qmeta,
                  uint32_t count, ContextPtr &ctx) const override {
    return search(query, qmeta, count, ctx, false, nullptr);
  }
  int search_candidates_impl(const void *query, const IndexQueryMeta &qmeta,
                             std::vector<uint64_t> &keys, ContextPtr &ctx,
                             std::vector<float> *scores) const override {
    return search(query, qmeta, 1, ctx, false, nullptr, &keys, scores);
  }
  int search_bf_impl(const void *query, const IndexQueryMeta &qmeta,
                     ContextPtr &ctx) const override {
    return search_bf_impl(query, qmeta, 1, ctx);
  }
  int search_bf_impl(const void *query, const IndexQueryMeta &qmeta,
                     uint32_t count, ContextPtr &ctx) const override {
    return search(query, qmeta, count, ctx, true, nullptr);
  }
  int search_bf_by_p_keys_impl(const void *query, const Keys &keys,
                               const IndexQueryMeta &qmeta, uint32_t count,
                               ContextPtr &ctx) const override {
    if (keys.size() != count) return IndexError_InvalidArgument;
    return search(query, qmeta, count, ctx, true, &keys);
  }

 protected:
  int initialize(const IndexMeta *meta, const ailego::Params &params) try {
    if (meta && !SymphonyQGSupports(*meta)) return IndexError_Unsupported;
    uint32_t ef = 100;
    params.get(PARAM_SYMPHONY_QG_EF, &ef);
    float distance_ratio = 0;
    bool use_landmarks = false;
    params.get(PARAM_SYMPHONY_QG_DISTANCE_RATIO, &distance_ratio);
    params.get(PARAM_SYMPHONY_QG_USE_LANDMARKS, &use_landmarks);
    if (!ef || !SymphonyQGValidDistanceRatio(distance_ratio))
      return IndexError_InvalidArgument;
    auto empty = std::make_shared<SymphonyQGStorage>();
    if (meta) empty->entity.dimension = meta->dimension();
    cleanup();
    if (meta) meta_ = *meta;
    empty_ = std::move(empty);
    params_ = params;
    ef_ = ef;
    distance_ratio_ = distance_ratio;
    use_landmarks_ = use_landmarks;
    initialized_ = true;
    return 0;
  } catch (const std::bad_alloc &) {
    return IndexError_NoMemory;
  }

  int read(IndexStorage::Pointer storage, bool check_configured_meta) try {
    if (!initialized_ || loaded_) return IndexError_NoReady;
    if (!storage) return IndexError_InvalidArgument;
    const auto start = ailego::Monotime::MilliSeconds();
    IndexMeta next_meta;
    int ret = IndexHelper::DeserializeFromStorage(storage.get(), &next_meta);
    if (ret) return ret;
    if (!SymphonyQGSupports(next_meta) ||
        next_meta.searcher_name() != "SymphonyQGSearcher" ||
        next_meta.searcher_revision() != kSymphonyQGRevision)
      return IndexError_InvalidFormat;
    if (check_configured_meta && next_meta.dimension() != meta_.dimension())
      return IndexError_Mismatch;
    auto next = std::make_shared<SymphonyQGStorage>();
    ret = next->load(*storage, next_meta);
    if (ret) return ret;
    meta_ = std::move(next_meta);
    rows_ = std::move(next);
    loaded_ = true;
    stats_.set_loaded_count(rows_->count());
    stats_.set_loaded_costtime(ailego::Monotime::MilliSeconds() - start);
    return 0;
  } catch (const std::bad_alloc &) {
    return IndexError_NoMemory;
  } catch (const std::exception &e) {
    LOG_ERROR("Failed to load SymphonyQG graph: %s", e.what());
    return IndexError_InvalidFormat;
  }

  ailego::Params params_;

 private:
  int search(const void *queries, const IndexQueryMeta &qmeta, uint32_t count,
             ContextPtr &ctx_ptr, bool linear, const Keys *keys,
             std::vector<uint64_t> *candidate_keys = nullptr,
             std::vector<float> *candidate_scores = nullptr) const try {
    if (!loaded_) return IndexError_NoReady;
    if (!queries && count) return IndexError_InvalidArgument;
    if (qmeta.meta_type() != IndexMeta::MT_DENSE ||
        qmeta.data_type() != meta_.data_type() ||
        qmeta.dimension() != meta_.dimension() ||
        qmeta.element_size() != meta_.element_size())
      return IndexError_Mismatch;
    auto *ctx = dynamic_cast<SymphonyQGContext *>(ctx_ptr.get());
    if (!ctx) return IndexError_Cast;
    if (!ctx->ef() || !SymphonyQGValidDistanceRatio(ctx->distance_ratio()) ||
        (ctx->use_landmarks() && rows_->entity.storage_bits == 4))
      return IndexError_InvalidArgument;
    if (ctx->group_count() &&
        (!ctx->group_topk() || !ctx->group_by().is_valid()))
      return IndexError_InvalidArgument;

    const bool grouped = ctx->group_count() != 0;
    if (grouped && candidate_keys) return IndexError_Unsupported;
    const bool exact = linear || grouped;
    auto *batch = candidate_keys ? nullptr : &ctx->start_batch(count, grouped);
    std::function<bool(uint32_t)> excluded;
    if (ctx->filter().is_valid()) {
      excluded = [&](uint32_t id) { return ctx->filter()(rows_->key_at(id)); };
    }
    const float *query = static_cast<const float *>(queries);
    for (uint32_t i = 0; i < count; ++i, query += qmeta.dimension()) {
      if (exact) {
        if (!std::all_of(query, query + qmeta.dimension(),
                         [](float v) { return std::isfinite(v); }))
          return IndexError_InvalidValue;
        if (grouped || ctx->topk()) {
          IndexGroupDocumentList unused;
          int ret =
              scan(*rows_, query, keys ? &(*keys)[i] : nullptr, *ctx,
                   batch->documents[i], grouped ? batch->groups[i] : unused);
          if (ret) return ret;
        }
        continue;
      }
      // search() validates the dense input before traversing the graph.
      SymphonyQGAlgorithm::search(rows_->entity, query, ctx->topk(), ctx->ef(),
                                  excluded, ctx->scratch, ctx->hits,
                                  ctx->distance_ratio(), ctx->use_landmarks());
      const size_t retained = ctx->hits.size();
      if (candidate_keys) {
        // Filters can run nested searches using the same interface TLS outputs.
        candidate_keys->clear();
        if (candidate_scores) candidate_scores->clear();
        candidate_keys->reserve(retained);
        if (candidate_scores) candidate_scores->reserve(retained);
        for (const auto &[id, distance] : ctx->hits) {
          if (distance > ctx->threshold()) break;
          candidate_keys->push_back(rows_->key_at(id));
          if (candidate_scores) candidate_scores->push_back(distance);
        }
      } else {
        auto &docs = batch->documents[i];
        docs.reserve(retained);
        for (const auto &[id, distance] : ctx->hits) {
          if (distance > ctx->threshold()) break;
          int ret =
              add_document(*rows_, id, distance, ctx->fetch_vector(), docs);
          if (ret) return ret;
        }
      }
    }
    if (batch) ctx->finish_batch();
    return 0;
  } catch (const std::invalid_argument &) {
    return IndexError_InvalidValue;
  } catch (const std::bad_alloc &) {
    return IndexError_NoMemory;
  } catch (const std::exception &e) {
    LOG_ERROR("SymphonyQG search failed: %s", e.what());
    return IndexError_Runtime;
  }

  bool initialized_{false}, loaded_{false};
  uint32_t ef_{100};
  float distance_ratio_{0};
  bool use_landmarks_{false};
  IndexMeta meta_;
  IndexRunner::Stats stats_;
  std::shared_ptr<SymphonyQGStorage> empty_, rows_;
};

}  // namespace

class SymphonyQGSearcher final : public SymphonyQGReader<IndexSearcher> {
 public:
  int init(const ailego::Params &params) override {
    return initialize(nullptr, params);
  }
  const ailego::Params &params() const override {
    return params_;
  }
  int load(IndexStorage::Pointer storage, IndexMetric::Pointer) override {
    return read(std::move(storage), false);
  }
};

class SymphonyQGStreamer final : public SymphonyQGReader<IndexStreamer> {
 public:
  int create_context_with_status(ContextPtr &context) const override {
    context = create_context();
    return context ? 0 : IndexError_NoMemory;
  }
  int init(const IndexMeta &meta, const ailego::Params &params) override {
    return initialize(&meta, params);
  }
  int open(IndexStorage::Pointer storage) override {
    return read(std::move(storage), true);
  }
  int close() override {
    return unload();
  }
  int flush(uint64_t) override {
    return 0;
  }
};

INDEX_FACTORY_REGISTER_SEARCHER(SymphonyQGSearcher);
INDEX_FACTORY_REGISTER_STREAMER(SymphonyQGStreamer);

}  // namespace zvec::core
