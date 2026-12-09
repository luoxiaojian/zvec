// Copyright 2025-present the zvec project
// SPDX-License-Identifier: Apache-2.0
#pragma once

#include <zvec/core/framework/index_context.h>
#include "symphony_qg_params.h"
#include "symphony_qg_scratch.h"

namespace zvec::core {

class SymphonyQGContext final : public IndexContext {
 public:
  SymphonyQGContext(uint32_t ef, float distance_ratio, bool use_landmarks)
      : ef_(ef),
        default_ef_(ef),
        distance_ratio_(distance_ratio),
        default_distance_ratio_(distance_ratio),
        use_landmarks_(use_landmarks),
        default_use_landmarks_(use_landmarks) {}
  void set_topk(uint32_t topk) override {
    topk_ = topk;
  }
  uint32_t topk() const override {
    return topk_;
  }
  void set_group_params(uint32_t count, uint32_t topk) override {
    group_count_ = count;
    group_topk_ = topk;
  }
  uint32_t group_count() const {
    return group_count_;
  }
  uint32_t group_topk() const {
    return group_topk_;
  }
  void set_fetch_vector(bool fetch) override {
    fetch_ = fetch;
  }
  bool fetch_vector() const override {
    return fetch_;
  }

  void set_search_options(uint32_t ef, float distance_ratio,
                          bool use_landmarks) {
    ef_ = ef;
    distance_ratio_ = distance_ratio;
    use_landmarks_ = use_landmarks;
  }
  float distance_ratio() const {
    return distance_ratio_;
  }
  bool use_landmarks() const {
    return use_landmarks_;
  }

  uint32_t ef() const {
    return ef_;
  }
  int update(const ailego::Params &params) override {
    uint32_t ef = ef_;
    params.get(PARAM_SYMPHONY_QG_EF, &ef);
    float distance_ratio = distance_ratio_;
    bool use_landmarks = use_landmarks_;
    params.get(PARAM_SYMPHONY_QG_DISTANCE_RATIO, &distance_ratio);
    params.get(PARAM_SYMPHONY_QG_USE_LANDMARKS, &use_landmarks);
    if (!ef || !SymphonyQGValidDistanceRatio(distance_ratio))
      return IndexError_InvalidArgument;
    set_search_options(ef, distance_ratio, use_landmarks);
    return 0;
  }

  const IndexDocumentList &result() const override {
    return result(0);
  }
  const IndexDocumentList &result(size_t i) const override {
    static const IndexDocumentList empty;
    return i < results_.documents.size() ? results_.documents[i] : empty;
  }
  IndexDocumentList *mutable_result(size_t i) override {
    return i < results_.documents.size() ? &results_.documents[i] : nullptr;
  }
  const IndexGroupDocumentList &group_result() const override {
    return group_result(0);
  }
  const IndexGroupDocumentList &group_result(size_t i) const override {
    static const IndexGroupDocumentList empty;
    return i < results_.groups.size() ? results_.groups[i] : empty;
  }
  IndexGroupDocumentList *mutable_group_result() override {
    return mutable_group_result(0);
  }
  IndexGroupDocumentList *mutable_group_result(size_t i) override {
    return i < results_.groups.size() ? &results_.groups[i] : nullptr;
  }

  struct Results {
    std::vector<IndexDocumentList> documents;
    std::vector<IndexGroupDocumentList> groups;

    void clear() {
      for (auto &list : documents) list.clear();
      for (auto &list : groups) list.clear();
    }
  };

  // Publish the whole batch together. Both buffers keep their allocation
  // across queries, including the buffer returned by Index::search's swap.
  Results &start_batch(uint32_t count, bool grouped) {
    pending_.clear();
    pending_.documents.resize(count);
    pending_.groups.resize(grouped ? count : 0);
    return pending_;
  }
  void finish_batch() {
    std::swap(results_, pending_);
    pending_.clear();
  }
  void reset() override {
    results_.clear();
    pending_.clear();
    reset_filter();
    reset_threshold();
    reset_group_by();
    set_group_params(0, 0);
    set_fetch_vector(false);
    set_search_options(default_ef_, default_distance_ratio_,
                       default_use_landmarks_);
  }

  SymphonyQGScratch scratch;
  std::vector<std::pair<uint32_t, float>> hits;

 private:
  Results results_;
  Results pending_;
  uint32_t ef_, default_ef_;
  float distance_ratio_, default_distance_ratio_;
  bool use_landmarks_, default_use_landmarks_;
  uint32_t topk_{0}, group_count_{0}, group_topk_{0};
  bool fetch_{false};
};

}  // namespace zvec::core
