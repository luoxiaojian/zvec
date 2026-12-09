# Copyright 2025-present the zvec project
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.
import pickle
from contextlib import closing

import numpy as np
import pytest

import zvec


@pytest.fixture(scope="module")
def require_symphony_qg(tmp_path_factory):
    schema = zvec.CollectionSchema(
        "qg_probe",
        vectors=[
            zvec.VectorSchema(
                "v", zvec.DataType.VECTOR_FP32, 64, zvec.SymphonyQGIndexParam()
            )
        ],
    )
    try:
        path = str(tmp_path_factory.mktemp("qg") / "collection")
        zvec.create_and_open(path, schema).close()
    except (RuntimeError, ValueError) as exc:
        if any(
            reason in str(exc)
            for reason in (
                "RaBitQ is not supported on this platform",
                "RabitQ requires AVX2/FMA, AVX512F/BW/DQ, or NEON",
            )
        ):
            pytest.skip(str(exc))
        raise


def test_params():
    index = zvec.SymphonyQGIndexParam()
    assert index.type == zvec.IndexType.SYMPHONY_QG
    assert index.metric_type == zvec.MetricType.L2
    assert index.quantize_type == zvec.QuantizeType.UNDEFINED
    assert (index.storage_bits, index.init, index.seed) == (0, "pipnn", 42)
    assert index.ef_construction == 200
    assert pickle.loads(pickle.dumps(index)).to_dict() == index.to_dict()

    assert zvec.SymphonyQGQueryParam().ef == 100
    params = zvec.SymphonyQGQueryParam(
        ef=72, radius=40, is_linear=True, distance_ratio=1.25, use_landmarks=True
    )
    restored = pickle.loads(pickle.dumps(params))
    assert (restored.ef, restored.radius, restored.is_linear) == (72, 40, True)
    assert restored.use_landmarks and restored.distance_ratio == 1.25
    with pytest.raises(ValueError, match="init"):
        zvec.SymphonyQGIndexParam(init="unsupported")


@pytest.mark.parametrize(
    "data_type,metric,ef_construction,storage_bits,error",
    [
        (zvec.DataType.VECTOR_FP16, zvec.MetricType.L2, 64, 0, "VECTOR_FP32"),
        (zvec.DataType.VECTOR_FP32, zvec.MetricType.IP, 64, 0, "requires L2"),
        (zvec.DataType.VECTOR_FP32, zvec.MetricType.L2, 0, 0, "ef_construction"),
        (zvec.DataType.VECTOR_FP32, zvec.MetricType.L2, 64, 8, "storage_bits"),
    ],
)
def test_invalid_schema(
    tmp_path, data_type, metric, ef_construction, storage_bits, error
):
    params = zvec.SymphonyQGIndexParam(
        metric, ef_construction, storage_bits=storage_bits
    )
    schema = zvec.CollectionSchema(
        "symphony", vectors=[zvec.VectorSchema("v", data_type, 37, params)]
    )
    with pytest.raises(ValueError, match=error):
        zvec.create_and_open(str(tmp_path / "collection"), schema)


@pytest.mark.parametrize("dimension", [37, 960])
def test_collection_lifecycle(tmp_path, dimension, require_symphony_qg):
    path = str(tmp_path / "collection")
    params = zvec.SymphonyQGIndexParam(ef_construction=64)
    field = zvec.VectorSchema("v", zvec.DataType.VECTOR_FP32, dimension, params)
    schema = zvec.CollectionSchema(
        "symphony",
        fields=[zvec.FieldSchema("bucket", zvec.DataType.INT64)],
        vectors=[field],
    )
    with closing(zvec.create_and_open(path, schema)) as coll:
        vectors = (
            np.random.default_rng(11).normal(size=(96, dimension)).astype(np.float32)
        )
        docs = [
            zvec.Doc(id=str(i), fields={"bucket": i % 4}, vectors={"v": v.tolist()})
            for i, v in enumerate(vectors)
        ]
        assert all(s.ok() for s in coll.insert(docs))
        query = zvec.Query(
            "v", vector=vectors[53].tolist(), param=zvec.SymphonyQGQueryParam(ef=6144)
        )
        assert coll.query(query, topk=1)[0].id == "53"
        with pytest.raises(ValueError, match="ef"):
            coll.query(
                zvec.Query(
                    "v",
                    vector=vectors[53].tolist(),
                    param=zvec.SymphonyQGQueryParam(ef=0),
                )
            )
        coll.optimize(zvec.OptimizeOption(concurrency=4))
        assert coll.stats.index_completeness["v"] == 1
        hits = coll.query(query, topk=4, filter="bucket = 1", include_vector=True)
        assert len(hits) == 4
        assert hits[0].id == "53"
        for hit in hits:
            assert hit.field("bucket") == 1
            np.testing.assert_array_equal(hit.vector("v"), vectors[int(hit.id)])
        groups = coll.group_by_query(
            query, group_by_field_name="bucket", group_count=4, topk_per_group=2
        )
        assert {int(g.group_by_value) for g in groups} == {0, 1, 2, 3}
        assert all(len(g.docs) == 2 for g in groups)
        assert coll.delete("53").ok()
        assert all(hit.id != "53" for hit in coll.query(query, topk=4))

    with closing(zvec.open(path, option=zvec.CollectionOption(read_only=True))) as coll:
        assert coll.schema.vector("v").index_param.ef_construction == 64
        hits = coll.query(query, topk=4)
        ids, scores = coll.query_internal_ids(query, topk=4, return_scores=True)
        assert coll.resolve_internal_ids(ids) == [hit.id for hit in hits]
        np.testing.assert_allclose(scores, [hit.score for hit in hits], rtol=1e-6)
        np.testing.assert_array_equal(coll.fetch("17")["17"].vector("v"), vectors[17])


def test_create_and_drop_index_on_existing_vectors(tmp_path, require_symphony_qg):
    schema = zvec.CollectionSchema(
        "symphony", vectors=[zvec.VectorSchema("v", zvec.DataType.VECTOR_FP32, 3)]
    )
    with closing(zvec.create_and_open(str(tmp_path / "ddl"), schema)) as coll:
        assert coll.insert(zvec.Doc("a", vectors={"v": [1, 2, 3]})).ok()
        coll.optimize()
        coll.create_index("v", zvec.SymphonyQGIndexParam())
        query = zvec.Query("v", vector=[1, 2, 3])
        assert coll.query(query, topk=3)[0].id == "a"
        assert coll.upsert(zvec.Doc("b", vectors={"v": [4, 5, 6]})).ok()
        coll.optimize()
        assert [h.id for h in coll.query(query, topk=3)] == ["a", "b"]
        coll.drop_index("v")
        assert coll.schema.vector("v").index_param.type == zvec.IndexType.FLAT
        assert coll.fetch("b")["b"].vector("v") == [4, 5, 6]


@pytest.mark.parametrize(
    "bits,init,ef", [(0, "random", 1), (16, "pipnn", 4096), (4, "random", 128)]
)
def test_object_storage_round_trip(tmp_path, require_symphony_qg, bits, init, ef):
    path = str(tmp_path / "objects")
    params = zvec.SymphonyQGIndexParam(
        ef_construction=ef, storage_bits=bits, init=init, seed=0
    )
    assert pickle.loads(pickle.dumps(params)).to_dict() == params.to_dict()
    schema = zvec.CollectionSchema(
        "objects",
        vectors=[zvec.VectorSchema("v", zvec.DataType.VECTOR_FP32, 65, params)],
    )
    rows = np.random.default_rng(42).normal(size=(129, 65)).astype(np.float32)
    query_vector = (rows[37] + np.float32(1e-3)).tolist()
    search_params = zvec.SymphonyQGQueryParam(
        ef=6144, distance_ratio=1.5, use_landmarks=bits != 4
    )
    query = zvec.Query("v", vector=query_vector, param=search_params)
    with closing(zvec.create_and_open(path, schema)) as coll:
        docs = [
            zvec.Doc(str(i), vectors={"v": row.tolist()}) for i, row in enumerate(rows)
        ]
        assert all(status.ok() for status in coll.insert(docs))
        coll.optimize(zvec.OptimizeOption(concurrency=2))
        hits = coll.query(query, topk=5, include_vector=True)
        assert len(hits) == 5
        assert len({hit.id for hit in hits}) == 5
        for hit in hits:
            i = int(hit.id)
            np.testing.assert_array_equal(hit.vector("v"), rows[i])
            if bits != 4:
                stored = (
                    rows[i]
                    if bits == 0
                    else rows[i].astype(np.float16).astype(np.float32)
                )
                d2 = np.sum((np.asarray(query_vector, dtype=np.float32) - stored) ** 2)
                np.testing.assert_allclose(hit.score, d2, rtol=2e-5, atol=1e-7)
        for ratio in (0.5, float("nan"), float("inf")):
            with pytest.raises(ValueError, match="distance_ratio"):
                coll.query(
                    zvec.Query(
                        "v",
                        vector=query_vector,
                        param=zvec.SymphonyQGQueryParam(distance_ratio=ratio),
                    )
                )
        if bits == 4:
            with pytest.raises(ValueError, match="use_landmarks"):
                coll.query(
                    zvec.Query(
                        "v",
                        vector=query_vector,
                        param=zvec.SymphonyQGQueryParam(use_landmarks=True),
                    )
                )
    with closing(zvec.open(path, option=zvec.CollectionOption(read_only=True))) as coll:
        assert coll.schema.vector("v").index_param.to_dict() == params.to_dict()
        ids, scores = coll.query_internal_ids(query, topk=5, return_scores=True)
        assert coll.resolve_internal_ids(ids) == [h.id for h in hits]
        np.testing.assert_allclose(scores, [h.score for h in hits], rtol=1e-6)
        np.testing.assert_array_equal(coll.fetch("37")["37"].vector("v"), rows[37])


def test_convert_fp32_graph_to_fp16(tmp_path, require_symphony_qg):
    path = str(tmp_path / "compact")
    params = zvec.SymphonyQGIndexParam(seed=23)
    schema = zvec.CollectionSchema(
        "compact",
        vectors=[zvec.VectorSchema("v", zvec.DataType.VECTOR_FP32, 67, params)],
    )
    rows = np.random.default_rng(23).normal(size=(97, 67)).astype(np.float32)
    query = zvec.Query(
        "v",
        vector=rows[49],
        param=zvec.SymphonyQGQueryParam(ef=512, use_landmarks=True),
    )
    with closing(zvec.create_and_open(path, schema)) as coll:
        docs = [zvec.Doc(str(i), vectors={"v": v.tolist()}) for i, v in enumerate(rows)]
        assert all(s.ok() for s in coll.insert(docs))
        coll.optimize(zvec.OptimizeOption(concurrency=1))
        exact = coll.query(query, topk=1)[0]
        assert exact.id == "49" and exact.score == 0.0
        coll.create_index("v", zvec.SymphonyQGIndexParam(seed=23, storage_bits=16))
        assert coll.schema.vector("v").index_param.storage_bits == 16
        compact = coll.query(query, topk=1, include_vector=True)[0]
        assert compact.id == "49"
        np.testing.assert_array_equal(compact.vector("v"), rows[49])
        d2 = np.sum((rows[49] - rows[49].astype(np.float16).astype(np.float32)) ** 2)
        np.testing.assert_allclose(compact.score, d2, rtol=3e-5)
    with closing(zvec.open(path, option=zvec.CollectionOption(read_only=True))) as coll:
        assert coll.schema.vector("v").index_param.storage_bits == 16
        np.testing.assert_allclose(coll.query(query, topk=1)[0].score, compact.score)
