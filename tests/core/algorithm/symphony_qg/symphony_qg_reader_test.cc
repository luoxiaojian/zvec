// Copyright 2025-present the zvec project
// SPDX-License-Identifier: Apache-2.0
#include <cstdio>
#include <fstream>
#include <future>
#include <ailego/pattern/scope_guard.h>
#include <gtest/gtest.h>
#include <zvec/ailego/buffer/block_eviction_queue.h>
#include <zvec/core/framework/index_framework.h>
#include "rabitqlib/utils/tools.hpp"

namespace zvec::core {
namespace {

class SymphonyQGReaderTest : public ::testing::Test {
 protected:
  void build(size_t n, const ailego::Params &params = {},
             const char *storage_name = "FileReadStorage", float offset = 0) {
    auto holder =
        std::make_shared<MultiPassIndexHolder<IndexMeta::DataType::DT_FP32>>(2);
    for (size_t i = 0; i < n; ++i) {
      ailego::NumericalVector<float> v(2);
      v[0] = static_cast<float>(i) + offset;
      v[1] = 1;
      ASSERT_TRUE(holder->emplace(10 + 3 * i, v));
    }
    auto builder = IndexFactory::CreateBuilder("SymphonyQGBuilder");
    ASSERT_NE(builder, nullptr);
    ASSERT_EQ(
        0, builder->init(IndexMeta(IndexMeta::DataType::DT_FP32, 2), params));
    ASSERT_EQ(0, builder->build(holder));
    auto dumper = IndexFactory::CreateDumper("FileDumper");
    ASSERT_NE(dumper, nullptr);
    ASSERT_EQ(0, dumper->create(path));
    ASSERT_EQ(0, builder->dump(dumper));
    ASSERT_EQ(0, dumper->close());
    storage = IndexFactory::CreateStorage(storage_name);
    ASSERT_NE(storage, nullptr);
    ASSERT_EQ(0, storage->open(path, false));
    searcher = IndexFactory::CreateSearcher("SymphonyQGSearcher");
    ASSERT_NE(searcher, nullptr);
    ASSERT_EQ(0, searcher->init({}));
    ASSERT_EQ(0, searcher->load(storage, nullptr));
  }
  void TearDown() override {
    searcher.reset();
    storage.reset();
    std::remove(path);
  }
  static constexpr char path[] = "symphony_qg_reader_test.idx";
  IndexStorage::Pointer storage;
  IndexSearcher::Pointer searcher;
  const IndexQueryMeta qmeta{IndexMeta::DataType::DT_FP32, 2};
};

TEST_F(SymphonyQGReaderTest, BatchGroupsKeysAndProviderLifetime) {
  ASSERT_NO_FATAL_FAILURE(build(9));
  float q[] = {1, 1, 6, 1};
  auto ctx = searcher->create_context();
  ctx->set_topk(3);
  ctx->set_fetch_vector(true);
  ctx->set_filter([](uint64_t key) { return key == 13; });
  ctx->set_group_params(2, 1);
  ctx->set_group_by([](uint64_t key) { return std::to_string(key % 2); });
  ASSERT_EQ(0, searcher->search_impl(q, qmeta, 2, ctx));
  ASSERT_EQ(2u, ctx->group_result(0).size());
  ASSERT_EQ(2u, ctx->group_result(1).size());
  const auto &best = ctx->group_result(1).front().docs();
  ASSERT_EQ(1u, best.size());
  EXPECT_EQ(28u, best[0].key());
  EXPECT_FLOAT_EQ(0, best[0].score());

  ctx->reset();
  ctx->set_topk(3);
  ctx->set_fetch_vector(true);
  ctx->set_threshold(1);
  ASSERT_EQ(0, searcher->search_bf_by_p_keys_impl(
                   q, {{13, 13, 99999, 34}, {28}}, qmeta, 2, ctx));
  ASSERT_EQ(1u, ctx->result(0).size());
  ASSERT_EQ(1u, ctx->result(1).size());
  EXPECT_EQ(13u, ctx->result(0)[0].key());
  EXPECT_EQ(28u, ctx->result(1)[0].key());

  std::vector<uint64_t> candidate_keys;
  std::vector<float> scores;
  ASSERT_EQ(0, searcher->search_candidates_impl(q, qmeta, candidate_keys, ctx,
                                                &scores));
  ASSERT_EQ(3u, candidate_keys.size());
  ASSERT_EQ(candidate_keys.size(), scores.size());
  EXPECT_EQ(13u, candidate_keys[0]);
  EXPECT_FLOAT_EQ(0, scores[0]);

  // A bad query at the end of a batch must not publish a partial result.
  const float bad_batch[] = {2, 1, 2, std::numeric_limits<float>::quiet_NaN()};
  EXPECT_EQ(IndexError_InvalidValue,
            searcher->search_impl(bad_batch, qmeta, 2, ctx));
  EXPECT_EQ(28u, ctx->result(1).at(0).key());

  auto retained = ctx->result(1)[0];
  auto it = searcher->create_provider()->create_iterator();
  searcher->unload();
  searcher.reset();
  storage.reset();
  ASSERT_TRUE(it->is_valid());
  EXPECT_EQ(10u, it->key());
  EXPECT_FLOAT_EQ(0, static_cast<const float *>(it->data())[0]);
  EXPECT_FLOAT_EQ(6, static_cast<const float *>(retained.vector())[0]);
}

// Count the largest batch submitted to the real zvec pool. A worker that
// starts a nested build on its own pool must finish it without queueing work.
class ObservedPool final : public SingleQueueIndexThreads {
 public:
  ObservedPool() : SingleQueueIndexThreads(4, false) {}

  TaskGroup::Pointer make_group() override {
    class Group final : public TaskGroup {
     public:
      Group(TaskGroup::Pointer group, size_t &largest, bool fail_submit)
          : group_(std::move(group)), largest_(largest), fail_(fail_submit) {}
      void submit(ailego::ClosureHandler &&task) override {
        if (fail_ && submitted_ == 1) throw std::runtime_error("submit failed");
        largest_ = std::max(largest_, ++submitted_);
        group_->submit(std::move(task));
      }
      bool is_finished() const override {
        return group_->is_finished();
      }
      void wait_finish() override {
        group_->wait_finish();
      }

     private:
      TaskGroup::Pointer group_;
      size_t &largest_;
      bool fail_;
      size_t submitted_{0};
    };
    return std::make_shared<Group>(SingleQueueIndexThreads::make_group(),
                                   largest, fail_submit);
  }

  size_t largest{0};
  bool fail_submit{false};
};

TEST_F(SymphonyQGReaderTest, BuildUsesWorkerLimitAndHandlesNestedPool) {
  if (rabitqlib::total_threads() < 2) {
    GTEST_SKIP() << "Worker submission requires two available CPUs";
  }
  auto pool = std::make_shared<ObservedPool>();
  if (pool->count() < 2) GTEST_SKIP();
  auto holder =
      std::make_shared<MultiPassIndexHolder<IndexMeta::DataType::DT_FP32>>(2);
  for (size_t i = 0; i < 96; ++i) {
    ailego::NumericalVector<float> vector(2);
    vector[0] = static_cast<float>(i);
    vector[1] = static_cast<float>((i * 13) % 17);
    ASSERT_TRUE(holder->emplace(i, vector));
  }
  auto builder = IndexFactory::CreateBuilder("SymphonyQGBuilder");
  ASSERT_NE(builder, nullptr);
  ailego::Params params;
  params.set("symphony_qg.builder.threads", 2u);
  ASSERT_EQ(0,
            builder->init(IndexMeta(IndexMeta::DataType::DT_FP32, 2), params));
  ASSERT_EQ(0, builder->build(pool, holder));
  EXPECT_EQ(2u, pool->largest);

  pool->fail_submit = true;
  EXPECT_EQ(IndexError_Runtime, builder->build(pool, holder));
  pool->largest = 0;
  auto nested = pool->SingleQueueIndexThreads::make_group();
  int status = IndexError_Runtime;
  nested->submit(
      ailego::Closure::New([&] { status = builder->build(pool, holder); }));
  nested->wait_finish();
  EXPECT_EQ(0, status);
  EXPECT_EQ(0u, pool->largest);
}

TEST_F(SymphonyQGReaderTest,
       CompressedGraphUsesOriginalRowsForFetchAndExactSearch) {
  constexpr float offset = 0.123456f;
  for (unsigned bits : {4u, 16u}) {
    for (const char *backend : {"FileReadStorage", "BufferReadStorage"}) {
      for (size_t n : {0u, 2u, 80u}) {
        SCOPED_TRACE(::testing::Message()
                     << bits << " bits, " << backend << ", " << n << " rows");
        ailego::Params p;
        p.set("symphony_qg.builder.storage_bits", bits);
        p.set("symphony_qg.builder.ef_construction", 1u);
        p.set("symphony_qg.builder.seed", 99u);
        p.set("symphony_qg.builder.initialization", std::string("random"));
        ASSERT_NO_FATAL_FAILURE(build(n, p, backend, offset));
        auto provider = searcher->create_provider();
        auto ctx = searcher->create_context();
        ctx->set_topk(1);
        const float q[] = {1 + offset, 1};
        ASSERT_EQ(0, storage->close());
        ASSERT_EQ(0, searcher->search_impl(q, qmeta, ctx));
        if (!n) {
          EXPECT_TRUE(ctx->result().empty());
          continue;
        }
        ASSERT_EQ(1u, ctx->result().size());
        EXPECT_TRUE(std::isfinite(ctx->result()[0].score()));
        ctx->set_filter([](uint64_t key) { return key != 13; });
        ctx->set_fetch_vector(true);
        ASSERT_EQ(0, searcher->search_bf_impl(q, qmeta, ctx));
        ASSERT_EQ(1u, ctx->result().size());
        EXPECT_EQ(13u, ctx->result()[0].key());
        EXPECT_FLOAT_EQ(0, ctx->result()[0].score());
        auto retained = ctx->result()[0];
        EXPECT_EQ(0, std::memcmp(q, retained.vector(), sizeof(q)));
        ctx->reset();
        ctx->set_topk(1);
        ailego::Params opt;
        opt.set("symphony_qg.searcher.distance_ratio", 2.0f);
        opt.set("symphony_qg.searcher.use_landmarks", true);
        ASSERT_EQ(0, ctx->update(opt));
        EXPECT_EQ(bits == 4 ? IndexError_InvalidArgument : 0,
                  searcher->search_impl(q, qmeta, ctx));
        opt.set("symphony_qg.searcher.distance_ratio", 0.5f);
        EXPECT_EQ(IndexError_InvalidArgument, ctx->update(opt));

        auto it = provider->create_iterator();
        ASSERT_TRUE(it->is_valid());
        const float *row = static_cast<const float *>(it->data());
        ASSERT_NE(nullptr, row);
        EXPECT_FLOAT_EQ(offset, row[0]);
        it->next();
        ASSERT_EQ(13u, it->key());
        EXPECT_EQ(0, std::memcmp(q, it->data(), sizeof(q)));
        ASSERT_EQ(0, searcher->unload());
        provider.reset();
        it.reset();
        EXPECT_EQ(0, std::memcmp(q, retained.vector(), sizeof(q)));
      }
    }
  }
}

TEST_F(SymphonyQGReaderTest, Fp16CompactionCopiesGraphPacketsAndRotation) {
  constexpr size_t count = 80;
  ASSERT_NO_FATAL_FAILURE(build(count));
  auto provider = searcher->create_provider();
  auto builder = IndexFactory::CreateBuilder("SymphonyQGBuilder");
  ailego::Params p;
  p.set("symphony_qg.builder.storage_bits", 16u);
  p.set("symphony_qg.builder.compact_fp16", true);
  ASSERT_EQ(0, builder->init(IndexMeta(IndexMeta::DT_FP32, 2), p));
  auto pool = std::make_shared<ObservedPool>();
  pool->fail_submit = true;  // Compaction must not invoke the graph builder.
  ASSERT_EQ(0, builder->build(pool, provider));
  EXPECT_EQ(0u, pool->largest);
  constexpr char compact_path[] = "symphony_qg_compact_test.idx";
  const auto cleanup =
      ailego::ScopeGuard::Make([&] { std::remove(compact_path); });
  auto dumper = IndexFactory::CreateDumper("FileDumper");
  ASSERT_EQ(0, dumper->create(compact_path));
  ASSERT_EQ(0, builder->dump(dumper));
  ASSERT_EQ(0, dumper->close());
  auto compressed = IndexFactory::CreateStorage("FileReadStorage");
  ASSERT_EQ(0, compressed->open(compact_path, false));
  auto read = [](IndexStorage &from, const char *field) {
    auto segment = from.get(field);
    EXPECT_NE(nullptr, segment);
    std::vector<char> bytes(segment ? segment->data_size() : 0);
    if (segment) {
      EXPECT_EQ(bytes.size(), segment->fetch(0, bytes.data(), bytes.size()));
    }
    return bytes;
  };
  for (auto field : {"symphony_qg.entry", "symphony_qg.rotation",
                     "symphony_qg.keys", "symphony_qg.vectors"})
    EXPECT_EQ(read(*storage, field), read(*compressed, field));
  const auto edges = read(*storage, "symphony_qg.edges");
  const auto encoded = read(*compressed, "symphony_qg.encoded_rows");
  const auto source_width = edges.size() / count,
             encoded_width = encoded.size() / count;
  ASSERT_EQ(64 + source_width, encoded_width);
  for (size_t row = 0; row < count; ++row)
    ASSERT_EQ(0, std::memcmp(encoded.data() + row * encoded_width + 64,
                             edges.data() + row * source_width, source_width));
  IndexMeta meta;
  ASSERT_EQ(0, IndexHelper::DeserializeFromStorage(compressed.get(), &meta));
  bool operation_flag = false;
  EXPECT_FALSE(meta.builder_params().get("symphony_qg.builder.compact_fp16",
                                         &operation_flag));
}

TEST_F(SymphonyQGReaderTest, CorruptRawRowOnlyFailsFetchAndExactSearch) {
  ailego::Params p;
  p.set("symphony_qg.builder.storage_bits", 16u);
  ASSERT_NO_FATAL_FAILURE(build(3, p));
  auto raw = storage->get("symphony_qg.vectors");
  ASSERT_NE(nullptr, raw);
  const auto damaged =
      static_cast<std::streamoff>(raw->data_offset() + sizeof(float) * 2);
  raw.reset();
  ASSERT_EQ(0, searcher->unload());
  ASSERT_EQ(0, storage->close());
  {
    std::fstream file(path, std::ios::in | std::ios::out | std::ios::binary);
    file.seekp(damaged);
    float value = 123;
    file.write(reinterpret_cast<const char *>(&value), sizeof(value));
    ASSERT_TRUE(file.good());
  }
  ASSERT_EQ(0, storage->open(path, false));
  ASSERT_EQ(0, searcher->load(storage, nullptr));
  auto ctx = searcher->create_context();
  ctx->set_topk(1);
  const float q[] = {1, 1};
  ASSERT_EQ(0, searcher->search_impl(q, qmeta, ctx));
  IndexStorage::MemoryBlock original;
  EXPECT_EQ(IndexError_InvalidChecksum,
            searcher->get_vector_by_key(13, original));
  EXPECT_EQ(IndexError_InvalidChecksum,
            searcher->search_bf_impl(q, qmeta, ctx));
  EXPECT_EQ(0, searcher->search_bf_by_p_keys_impl(q, {{10}}, qmeta, 1, ctx));
  EXPECT_EQ(10u, ctx->result()[0].key());
}

TEST_F(SymphonyQGReaderTest, IndependentContextsOnOneGraph) {
  ASSERT_NO_FATAL_FAILURE(build(72));
  auto task = [&](uint32_t i) {
    auto ctx = searcher->create_context();
    ctx->set_topk(1);
    ailego::Params p;
    p.set("symphony_qg.searcher.ef", 64);
    ctx->update(p);
    const float q[] = {static_cast<float>(i), 1};
    return searcher->search_impl(q, qmeta, ctx) == 0 &&
           ctx->result().size() == 1 &&
           ctx->result().front().key() == 10 + 3 * i;
  };
  std::vector<std::future<bool>> jobs;
  for (uint32_t i = 0; i < 16; ++i)
    jobs.push_back(std::async(std::launch::async, task, 3 * i));
  for (auto &job : jobs) EXPECT_TRUE(job.get());

  auto outer = searcher->create_context();
  auto inner = searcher->create_context();
  outer->set_topk(1);
  inner->set_topk(3);
  std::vector<uint64_t> keys;
  std::vector<float> scores;
  bool recursed = false;
  const float query[] = {8, 1};
  outer->set_filter([&](uint64_t) {
    if (!recursed) {
      recursed = true;
      EXPECT_EQ(0, searcher->search_candidates_impl(query, qmeta, keys, inner,
                                                    &scores));
      EXPECT_EQ(3u, keys.size());
    }
    return false;
  });
  ASSERT_EQ(
      0, searcher->search_candidates_impl(query, qmeta, keys, outer, &scores));
  ASSERT_TRUE(recursed);
  EXPECT_EQ((std::vector<uint64_t>{34}), keys);
  EXPECT_EQ((std::vector<float>{0}), scores);
}

TEST_F(SymphonyQGReaderTest, RejectsDamagedKeysAndReloads) {
  ASSERT_NO_FATAL_FAILURE(build(3));
  auto segment = storage->get("symphony_qg.keys");
  ASSERT_NE(segment, nullptr);
  const auto offset = static_cast<std::streamoff>(segment->data_offset());
  segment.reset();
  ASSERT_EQ(0, searcher->unload());
  storage.reset();
  auto replace = [&](uint64_t first_key) {
    std::fstream file(path, std::ios::in | std::ios::out | std::ios::binary);
    file.seekp(offset);
    file.write(reinterpret_cast<const char *>(&first_key), sizeof(first_key));
    ASSERT_TRUE(file.good());
  };
  auto reopen = [&] {
    storage = IndexFactory::CreateStorage("FileReadStorage");
    return storage->open(path, false);
  };
  replace(11);
  ASSERT_EQ(0, reopen());
  EXPECT_EQ(IndexError_InvalidChecksum, searcher->load(storage, nullptr));
  storage.reset();
  replace(10);
  ASSERT_EQ(0, reopen());
  EXPECT_EQ(0, searcher->load(storage, nullptr));
}

TEST_F(SymphonyQGReaderTest, LoadRespectsProcessMemoryLimitAndRetries) {
  ASSERT_NO_FATAL_FAILURE(build(64));
  ASSERT_EQ(0, searcher->unload());
  auto &pool = ailego::MemoryLimitPool::get_instance();
  const auto previous = pool.process_rss_limit();
  {
    const auto restore = ailego::ScopeGuard::Make(
        [&] { EXPECT_TRUE(pool.configure_process_rss_limit(previous)); });
    ASSERT_TRUE(pool.configure_process_rss_limit(1));
    EXPECT_EQ(IndexError_NoMemory, searcher->load(storage, nullptr));
    EXPECT_EQ(0u, searcher->create_provider()->count());
  }
  ASSERT_EQ(0, searcher->load(storage, nullptr));
  EXPECT_EQ(64u, searcher->create_provider()->count());
}

TEST_F(SymphonyQGReaderTest, EmptyGraphMismatchAndRetry) {
  ASSERT_NO_FATAL_FAILURE(build(0));
  auto ctx = searcher->create_context();
  const float q[] = {0, 0};
  ctx->set_topk(10);
  ASSERT_EQ(0, searcher->search_impl(q, qmeta, ctx));
  EXPECT_TRUE(ctx->result().empty());
  auto streamer = IndexFactory::CreateStreamer("SymphonyQGStreamer");
  ASSERT_NE(streamer, nullptr);
  ASSERT_EQ(0, streamer->init(IndexMeta(IndexMeta::DataType::DT_FP32, 4), {}));
  EXPECT_EQ(0u, streamer->create_provider()->count());
  EXPECT_EQ(IndexError_Mismatch, streamer->open(storage));
  ASSERT_EQ(0, streamer->init(IndexMeta(IndexMeta::DataType::DT_FP32, 2), {}));
  ASSERT_EQ(0, streamer->open(storage));
  EXPECT_EQ(0u, streamer->create_provider()->count());
  ASSERT_EQ(0, streamer->cleanup());
  ASSERT_NE(nullptr, streamer->create_provider());
  EXPECT_EQ(0u, streamer->create_provider()->count());
  EXPECT_EQ(2u, streamer->create_provider()->dimension());
}

}  // namespace
}  // namespace zvec::core
