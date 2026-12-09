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

#include <cstdio>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <future>
#include <random>
#include <gtest/gtest.h>
#include <zvec/core/interface/index_factory.h>
#include <zvec/core/interface/index_param_builders.h>

namespace zvec::core_interface {
namespace {

TEST(SymphonyQGParams, RoundTrip) {
  auto params = SymphonyQGIndexParamBuilder()
                    .with_data_type(DataType::DT_FP32)
                    .with_dimension(45)
                    .with_ef_construction(123)
                    .with_seed(7)
                    .with_storage_bits(16)
                    .with_initialization(SymphonyQGInitialization::kRandom)
                    .build();
  auto loaded = std::dynamic_pointer_cast<SymphonyQGIndexParam>(
      IndexFactory::DeserializeIndexParamFromJson(params->serialize_to_json()));
  ASSERT_NE(nullptr, loaded);
  EXPECT_EQ(123, loaded->ef_construction);
  EXPECT_EQ(45, loaded->dimension);
  EXPECT_EQ(7u, loaded->seed);
  EXPECT_EQ(16u, loaded->storage_bits);
  EXPECT_EQ(SymphonyQGInitialization::kRandom, loaded->initialization);

  auto query = SymphonyQGQueryParamBuilder()
                   .with_ef_search(88)
                   .with_topk(3)
                   .with_distance_ratio(1.2f)
                   .with_use_landmarks(true)
                   .build();
  const auto json = IndexFactory::QueryParamSerializeToJson(*query);
  auto restored = std::dynamic_pointer_cast<SymphonyQGQueryParam>(
      IndexFactory::QueryParamDeserializeFromJson<BaseIndexQueryParam>(json));
  ASSERT_NE(nullptr, restored);
  EXPECT_EQ(88u, restored->ef_search);
  EXPECT_EQ(3u, restored->topk);
  EXPECT_FLOAT_EQ(1.2f, restored->distance_ratio);
  EXPECT_TRUE(restored->use_landmarks);
  auto typed =
      IndexFactory::QueryParamDeserializeFromJson<SymphonyQGQueryParam>(json);
  ASSERT_NE(nullptr, typed);
  EXPECT_FLOAT_EQ(1.2f, typed->distance_ratio);
  EXPECT_TRUE(typed->use_landmarks);
}

#if RABITQ_SUPPORTED
class SymphonyQGIndexTest : public ::testing::Test {
 protected:
  void TearDown() override {
    std::remove(path_);
  }
  static constexpr char path_[] = "symphony_qg_interface_test.index";

  static Index::Pointer make_index(int dimension) {
    return IndexFactory::CreateAndInitIndex(
        *SymphonyQGIndexParamBuilder()
             .with_dimension(dimension)
             .with_data_type(DataType::DT_FP32)
             .build());
  }
};

TEST_F(SymphonyQGIndexTest, GraphFilterFetchAndReopen) {
  constexpr uint32_t dim = 45, count = 192;
  auto index = make_index(dim);
  ASSERT_NE(nullptr, index);
  ASSERT_EQ(0, index->open(path_, {StorageOptions::StorageType::kMMAP, true}));
  std::mt19937 gen(42);
  std::uniform_real_distribution<float> distribution(-1.f, 1.f);
  std::vector<float> data(count * dim);
  for (float &x : data) x = distribution(gen);
  for (uint32_t i = 0; i < count; ++i) {
    ASSERT_EQ(0,
              index->add({DenseVector{data.data() + i * dim}}, 1000 + 2 * i));
  }
  ASSERT_EQ(0, index->train());
  ASSERT_EQ(count, index->get_doc_count());

  constexpr uint32_t target = 31, target_key = 1000 + 2 * target;
  const VectorData query{DenseVector{data.data() + target * dim}};
  auto query_params = SymphonyQGQueryParamBuilder()
                          .with_topk(8)
                          .with_ef_search(160)
                          .with_fetch_vector(true)
                          .build();
  SearchResult result;
  ASSERT_EQ(0, index->search(query, query_params, &result));
  ASSERT_EQ(8u, result.doc_list_.size());
  EXPECT_EQ(target_key, result.doc_list_[0].key());
  EXPECT_FLOAT_EQ(0.f, result.doc_list_[0].score());
  for (auto &doc : result.doc_list_) {
    ASSERT_GE(doc.key(), 1000u);
    ASSERT_LT(doc.key(), 1000u + 2 * count);
    const float *row = data.data() + (doc.key() - 1000) / 2 * dim;
    ASSERT_NE(nullptr, doc.vector());
    EXPECT_EQ(0, std::memcmp(row, doc.vector(), sizeof(float) * dim));
    float dist = 0;
    for (size_t j = 0; j < dim; ++j) {
      const float delta = row[j] - data[target * dim + j];
      dist += delta * delta;
    }
    EXPECT_NEAR(dist, doc.score(), 1e-4f);
  }

  ASSERT_EQ(0, index->close());
  ASSERT_EQ(0, index->open(path_, {StorageOptions::StorageType::kBufferPool,
                                   false, true}));
  VectorDataBuffer fetched;
  ASSERT_EQ(0, index->fetch(target_key, &fetched));
  EXPECT_EQ(0,
            std::memcmp(
                std::get<DenseVectorBuffer>(fetched.vector_buffer).data.data(),
                data.data() + target * dim, dim * sizeof(float)));
  query_params->filter = std::make_shared<IndexFilter>();
  query_params->filter->set([](uint64_t key) { return key != target_key; });
  ASSERT_EQ(0, index->search(query, query_params, &result));
  ASSERT_EQ(1u, result.doc_list_.size());
  EXPECT_EQ(target_key, result.doc_list_.front().key());
  query_params->filter.reset();

  query_params->bf_pks = std::make_shared<std::vector<uint64_t>>(
      std::initializer_list<uint64_t>{target_key, 1000});
  ASSERT_EQ(0, index->search(query, query_params, &result));
  ASSERT_EQ(2u, result.doc_list_.size());
  EXPECT_EQ(target_key, result.doc_list_.front().key());
  ASSERT_EQ(0, index->close());
}

TEST_F(SymphonyQGIndexTest, EmptyAndSmallBlocks) {
  auto index = make_index(3);
  ASSERT_NE(nullptr, index);
  const float row[] = {1.f, 2.f, 3.f};
  auto query = SymphonyQGQueryParamBuilder().with_topk(10).build();
  for (uint32_t count : {0u, 1u, 32u}) {
    ASSERT_EQ(0,
              index->open(path_, {StorageOptions::StorageType::kMMAP, true}));
    for (uint32_t id = 0; id < count; ++id) {
      ASSERT_EQ(0, index->add({DenseVector{row}}, id + 40));
    }
    ASSERT_EQ(0, index->train());
    ASSERT_EQ(0, index->close());
    ASSERT_EQ(0, index->open(
                     path_, {StorageOptions::StorageType::kMMAP, false, true}));
    SearchResult result;
    ASSERT_EQ(0, index->search({DenseVector{row}}, query, &result));
    EXPECT_EQ(std::min(10u, count), result.doc_list_.size());
    ASSERT_EQ(0, index->close());
  }
}

TEST_F(SymphonyQGIndexTest, FlushAndReopenPageLayout) {
  constexpr uint32_t dim = 960;
  auto index = make_index(dim);
  ASSERT_NE(nullptr, index);
  ASSERT_EQ(0, index->open(path_, {StorageOptions::StorageType::kMMAP, true}));
  std::vector<float> row(dim);
  std::mt19937 gen(7);
  std::uniform_real_distribution<float> dist(-1.f, 1.f);
  for (uint32_t i = 0; i < 80; ++i) {
    for (auto &v : row) v = dist(gen);
    ASSERT_EQ(0, index->add({DenseVector{row.data()}}, i));
  }
  ASSERT_EQ(0, index->flush());
  ASSERT_EQ(0, index->close());
  ASSERT_EQ(0, index->open(path_, {StorageOptions::StorageType::kBufferPool,
                                   false, true}));
  auto query =
      SymphonyQGQueryParamBuilder().with_ef_search(3072).with_topk(1).build();
  const VectorData vector{DenseVector{row.data()}};
  auto nested_query = query->clone();
  bool nested = false;
  query->filter = std::make_shared<IndexFilter>();
  query->filter->set([&](uint64_t key) {
    if (!nested) {
      nested = true;
      SearchResult result;
      EXPECT_EQ(0, index->search(vector, nested_query, &result));
      EXPECT_EQ(1u, result.doc_list_.size());
    }
    return key != 79;
  });
  SearchResult result;
  ASSERT_EQ(0, index->search(vector, query, &result));
  EXPECT_TRUE(nested);
  ASSERT_EQ(1u, result.doc_list_.size());
  EXPECT_EQ(79u, result.doc_list_[0].key());
  EXPECT_FLOAT_EQ(0.f, result.doc_list_[0].score());
  ASSERT_EQ(0, index->close());
}

TEST_F(SymphonyQGIndexTest, ConcurrentFirstQueryPublishesOneSnapshot) {
  auto index = make_index(3);
  ASSERT_TRUE(index);
  ASSERT_EQ(0, index->open(path_, {StorageOptions::StorageType::kMMAP, true}));
  const float row[] = {1, 2, 3};
  const float other[] = {2, 3, 4};
  ASSERT_EQ(0, index->add({DenseVector{other}}, 77));
  ASSERT_EQ(0, index->add({DenseVector{row}}, 77));
  ASSERT_EQ(0, index->add({DenseVector{other}}, 19));
  std::promise<void> start;
  auto ready = start.get_future().share();
  std::vector<std::future<int>> searches;
  for (size_t i = 0; i < 8; ++i) {
    searches.push_back(std::async(std::launch::async, [&, ready] {
      auto q = SymphonyQGQueryParamBuilder().with_topk(1).build();
      ready.wait();
      int64_t id;
      float distance;
      int status =
          index->search_internal_ids({DenseVector{row}}, q, &id, &distance);
      if (status != 0) return status;
      return id == 77 && distance == 0.0f ? 0 : -1;
    }));
  }
  start.set_value();
  for (auto &worker : searches) EXPECT_EQ(0, worker.get());
  EXPECT_EQ(2u, index->get_doc_count());
  EXPECT_EQ(0, index->close());
  EXPECT_EQ(0u, index->get_doc_count());
}

TEST_F(SymphonyQGIndexTest, ReentrantCandidateSearchUsesOuterResults) {
  auto index = make_index(3);
  ASSERT_TRUE(index);
  ASSERT_EQ(0, index->open(path_, {StorageOptions::StorageType::kMMAP, true}));
  const float first[] = {0, 0, 0}, second[] = {1, 2, 3};
  ASSERT_EQ(0, index->add({DenseVector{first}}, 0));
  ASSERT_EQ(0, index->add({DenseVector{second}}, 1));
  auto inner = SymphonyQGQueryParamBuilder().with_topk(1).build();
  auto outer = inner->clone();
  outer->filter = std::make_shared<IndexFilter>();
  bool called = false;
  outer->filter->set([&](uint64_t key) {
    if (!called) {
      called = true;
      int64_t id;
      float score;
      EXPECT_EQ(0, index->search_internal_ids({DenseVector{second}}, inner, &id,
                                              &score));
      EXPECT_EQ(1, id);
    }
    return key == 1;
  });
  int64_t best;
  float score;
  EXPECT_EQ(0, index->search_internal_ids({DenseVector{first}}, outer, &best,
                                          &score));
  EXPECT_TRUE(called);
  EXPECT_EQ(0, best);
  EXPECT_FLOAT_EQ(0.0f, score);
  EXPECT_EQ(0, index->close());
}

TEST_F(SymphonyQGIndexTest, MergeIntoFp16AndReadPersistedBuildOptions) {
  constexpr char target_path[] = "symphony_qg_fp16_target.index";
  struct Cleanup {
    ~Cleanup() {
      std::remove("symphony_qg_fp16_target.index");
    }
  } cleanup;
  constexpr uint32_t dimension = 13, count = 120;
  auto make = [](uint32_t bits) {
    return IndexFactory::CreateAndInitIndex(
        *SymphonyQGIndexParamBuilder()
             .with_data_type(DataType::DT_FP32)
             .with_dimension(dimension)
             .with_ef_construction(4)
             .with_seed(0)
             .with_storage_bits(bits)
             .with_initialization(SymphonyQGInitialization::kRandom)
             .build());
  };
  auto source = make(0), target = make(16);
  ASSERT_TRUE(source && target);
  ASSERT_EQ(0, source->open(path_, {StorageOptions::StorageType::kMMAP, true}));
  ASSERT_EQ(
      0, target->open(target_path, {StorageOptions::StorageType::kMMAP, true}));
  std::vector<float> data(count * dimension);
  std::mt19937 gen(127);
  std::uniform_real_distribution<float> distribution(-2, 2);
  for (auto &v : data) v = distribution(gen);
  for (uint32_t i = 0; i < count; ++i)
    ASSERT_EQ(0, source->add({DenseVector{data.data() + i * dimension}}, i));
  ASSERT_EQ(0, source->flush());
  ASSERT_EQ(0, target->merge({source}, {}));
  ASSERT_EQ(0, source->close());
  ASSERT_EQ(0, target->close());

  target = make_index(dimension);
  ASSERT_TRUE(target);
  ASSERT_EQ(
      0, target->open(target_path,
                      {StorageOptions::StorageType::kBufferPool, false, true}));
  const auto config =
      std::dynamic_pointer_cast<SymphonyQGIndexParam>(target->get_param());
  ASSERT_TRUE(config);
  EXPECT_EQ(16u, config->storage_bits);
  EXPECT_EQ(0u, config->seed);
  EXPECT_EQ(4, config->ef_construction);
  EXPECT_EQ(SymphonyQGInitialization::kRandom, config->initialization);
  VectorDataBuffer fetched;
  ASSERT_EQ(0, target->fetch(53, &fetched));
  EXPECT_EQ(0,
            std::memcmp(
                std::get<DenseVectorBuffer>(fetched.vector_buffer).data.data(),
                data.data() + dimension * 53, dimension * sizeof(float)));
  auto q =
      SymphonyQGQueryParamBuilder().with_topk(1).with_ef_search(count).build();
  SearchResult result;
  ASSERT_EQ(0, target->search({DenseVector{data.data() + dimension * 53}}, q,
                              &result));
  ASSERT_EQ(1u, result.doc_list_.size());
  EXPECT_EQ(53u, result.doc_list_[0].key());
  EXPECT_GT(result.doc_list_[0].score(), 0.0f);
  EXPECT_EQ(0, target->close());
}

TEST_F(SymphonyQGIndexTest, FailedSnapshotCanResumeOrMergeNewInputs) {
  auto source = make_index(3);
  ASSERT_TRUE(source);
  ASSERT_EQ(0, source->open(path_, {StorageOptions::StorageType::kMMAP, true}));
  const float vector[] = {0, 1, 2};
  for (uint32_t i = 0; i < 4; ++i) {
    ASSERT_EQ(0, source->add({DenseVector{vector}}, i));
  }
  ASSERT_EQ(0, source->train());
  const std::filesystem::path parent = "symphony_qg_publish_retry";
  for (bool restart : {false, true}) {
    SCOPED_TRACE(restart);
    std::ofstream blocker(parent);
    ASSERT_TRUE(blocker.good());
    blocker.close();
    auto target = make_index(3);
    ASSERT_TRUE(target);
    ASSERT_EQ(0, target->open((parent / "index").string(),
                              {StorageOptions::StorageType::kMMAP, true}));
    EXPECT_NE(0, target->merge({source}, {}));
    EXPECT_FALSE(target->is_trained());
    std::filesystem::remove(parent);
    IndexFilter filter;
    filter.set([](uint64_t key) { return key > 1; });
    ASSERT_EQ(0, restart ? target->merge({source}, filter) : target->flush());
    EXPECT_EQ(restart ? 2u : 4u, target->get_doc_count());
    ASSERT_EQ(0, target->close());
    std::filesystem::remove_all(parent);
  }
  EXPECT_EQ(0, source->close());
}

TEST_F(SymphonyQGIndexTest, RejectsIncompatibleConfiguration) {
  auto param = SymphonyQGIndexParamBuilder()
                   .with_dimension(45)
                   .with_data_type(DataType::DT_FP32)
                   .build();
  param->ef_construction = 0;
  EXPECT_EQ(nullptr, IndexFactory::CreateAndInitIndex(*param));
  param->ef_construction = 200;
  param->metric_type = MetricType::kInnerProduct;
  EXPECT_EQ(nullptr, IndexFactory::CreateAndInitIndex(*param));
  param->metric_type = MetricType::kL2sq;
  param->data_type = DataType::DT_FP16;
  EXPECT_EQ(nullptr, IndexFactory::CreateAndInitIndex(*param));
}
#endif

}  // namespace
}  // namespace zvec::core_interface
