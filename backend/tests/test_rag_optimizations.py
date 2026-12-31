"""检索优化：重排量纲、云端重排、向量缓存、多查询、元数据预过滤、痛点隔离。

每一项都对应 rag_eval 实测出来的问题或一次消融实验，见 README「检索评测」。
"""

from __future__ import annotations

import logging
import sys
import types
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from src.agents.query_rewriter import QueryRewriter  # noqa: E402
from src.agents.retrievers import KnowledgeBase  # noqa: E402
from src.core import embeddings as emb_mod  # noqa: E402
from src.core.config import get_settings  # noqa: E402
from src.core.embeddings import Embedder  # noqa: E402
from src.core.kb_manager import KBChunk  # noqa: E402
from src.core.retriever import HybridRetriever, Reranker, _lexical_rerank  # noqa: E402
from src.eval.need_eval import load_gold  # noqa: E402
from src.eval.rag_eval import hit_id, profile_from_gold  # noqa: E402
from src.models.schemas import NeedProfile, RetrievalHit  # noqa: E402

SETTINGS = get_settings()


def _settings(**overrides):
    return SETTINGS.model_copy(update=overrides)


def _chunk(cid: str, text: str, **metadata) -> KBChunk:
    return KBChunk(chunk_id=cid, collection="t", title=cid, content=text,
                   source=f"src {cid}", metadata=metadata)


# ==========================================================================
# 词面兜底重排：融合分先归一再加权
# ==========================================================================


def test_lexical_rerank_does_not_let_tiny_overlap_override_fusion():
    """修复前：RRF 分 0.0328 vs 0.0293（差 0.0035），重合度差 0.1 就把顺序翻了——
    融合分乘 0.6 后只剩 0.002 的差距，排序实际只看词面。"""
    query = "alpha beta gamma delta epsilon zeta eta theta iota kappa"
    a = RetrievalHit(title="A", content="alpha", source="", score=2 / 61)        # 两路都排第一
    b = RetrievalHit(title="B", content="alpha beta", source="", score=0.0293)   # 重合度多 0.1
    _lexical_rerank(query, [a, b])
    assert a.score > b.score


def test_lexical_rerank_keeps_fusion_order_on_equal_overlap():
    hits = [RetrievalHit(title=t, content="alpha", source="", score=s)
            for t, s in (("A", 0.03), ("B", 0.02), ("C", 0.01))]
    _lexical_rerank("alpha beta", hits)
    assert [h.title for h in sorted(hits, key=lambda h: -h.score)] == ["A", "B", "C"]


# ==========================================================================
# 重排 provider：auto 的选择顺序 + 云端调用
# ==========================================================================


def test_rerank_auto_picks_dashscope_only_with_key(monkeypatch):
    monkeypatch.setitem(sys.modules, "FlagEmbedding", None)   # 装了本地模型的机器上 auto 会先选它
    with_key = Reranker(_settings(rerank_provider="auto", llm_provider="dashscope",
                                  llm_api_key="sk-test"))
    assert with_key.provider == "dashscope"
    offline = Reranker(_settings(rerank_provider="auto", llm_provider="offline", llm_api_key=""))
    assert offline.provider == "lexical"
    pinned = Reranker(_settings(rerank_provider="lexical", llm_api_key="sk-test"))
    assert pinned.provider == "lexical"


class _FakeResponse:
    ok = True
    status_code = 200

    def __init__(self, payload: dict) -> None:
        self._payload = payload
        self.text = str(payload)

    def json(self) -> dict:
        return self._payload


def _dashscope_reranker() -> Reranker:
    return Reranker(_settings(rerank_provider="dashscope", llm_provider="dashscope",
                              llm_api_key="sk-test"))


def _patch_http(monkeypatch, post) -> None:
    from src.core import retriever as retriever_mod
    monkeypatch.setattr(retriever_mod, "_http_session",
                        lambda: types.SimpleNamespace(post=post))


def test_dashscope_rerank_orders_by_relevance_and_uses_question(monkeypatch):
    sent: dict = {}

    def fake_post(url, headers=None, json=None, timeout=None):
        sent.update(json)
        # 云端按相关度返回，index 指回原文档位置
        return _FakeResponse({"output": {"results": [
            {"index": 1, "relevance_score": 0.9}, {"index": 0, "relevance_score": 0.2}]}})

    _patch_http(monkeypatch, fake_post)
    hits = [RetrievalHit(title="A", content="a", source=""),
            RetrievalHit(title="B", content="b", source="")]
    out = _dashscope_reranker().rerank("关键词 堆", hits, question="哪款设备最合适？")
    assert [h.title for h in out] == ["B", "A"]
    assert sent["input"]["query"] == "哪款设备最合适？"
    assert sent["model"] == SETTINGS.rerank_model


def test_dashscope_rerank_failure_degrades_to_lexical(monkeypatch, caplog):
    def boom(*_a, **_kw):
        raise ConnectionError("SSL EOF")

    _patch_http(monkeypatch, boom)
    hits = [RetrievalHit(title="A", content="beta", source="", score=0.03),
            RetrievalHit(title="B", content="alpha", source="", score=0.03)]
    with caplog.at_level(logging.WARNING):
        out = _dashscope_reranker().rerank("alpha", hits)
    assert out[0].title == "B"                 # 词面兜底接住了
    assert "退回词面重排" in caplog.text


def test_lexical_rerank_ignores_question():
    """问句里"哪款设备最合适"这类字不该参与词面重合。"""
    hits = [RetrievalHit(title="A", content="alpha", source="", score=0.03),
            RetrievalHit(title="B", content="哪款设备最合适", source="", score=0.03)]
    out = Reranker(_settings(rerank_provider="lexical")).rerank("alpha", hits, question="哪款设备最合适")
    assert out[0].title == "A"


# ==========================================================================
# 向量缓存
# ==========================================================================


class _FakeEmbeddings:
    """模拟 OpenAI 兼容端点：记录每次请求的文本。"""

    def __init__(self, fail: bool = False) -> None:
        self.calls: list[list[str]] = []
        self.fail = fail

    def create(self, model, input):  # noqa: A002 —— 与 openai SDK 同名参数
        if self.fail:
            raise ConnectionError("dashscope down")
        self.calls.append(list(input))
        data = [types.SimpleNamespace(embedding=[float(len(t)), 1.0, 0.0]) for t in input]
        return types.SimpleNamespace(data=data)


def _cloud_embedder(tmp_path, fake: _FakeEmbeddings) -> Embedder:
    e = Embedder(_settings(embedding_provider="hash", index_dir=tmp_path, embedding_dim=3))
    e.provider = "dashscope"                       # 跳过真实客户端初始化
    e._client = types.SimpleNamespace(embeddings=fake)
    return e


@pytest.fixture(autouse=True)
def _fresh_memo():
    emb_mod.clear_memo()
    yield
    emb_mod.clear_memo()


def test_chunk_vectors_persist_across_processes(tmp_path):
    fake = _FakeEmbeddings()
    first, space = _cloud_embedder(tmp_path, fake).encode_tagged(["型号 A", "型号 B"])
    assert space.startswith("dashscope:") and len(fake.calls) == 1

    emb_mod.clear_memo()                           # 模拟进程重启：只剩磁盘缓存
    again = _cloud_embedder(tmp_path, fake).encode(["型号 A", "型号 B", "型号 C"])
    assert fake.calls[-1] == ["型号 C"]            # 只补算新块
    assert again[:2] == first


def test_query_vectors_are_not_written_to_disk(tmp_path):
    fake = _FakeEmbeddings()
    e = _cloud_embedder(tmp_path, fake)
    e.encode_one("客户的查询")
    e.encode_one("客户的查询")
    assert len(fake.calls) == 1                    # 进程内缓存命中
    assert not list((tmp_path / "embedding_cache").rglob("*.json"))


def test_degraded_vectors_are_tagged_and_never_cached(tmp_path):
    down = _FakeEmbeddings(fail=True)
    vecs, space = _cloud_embedder(tmp_path, down).encode_tagged(["块"])
    assert space.startswith("hash:")               # 降级要如实报告所在空间
    assert not list(tmp_path.rglob("*.json"))

    up = _FakeEmbeddings()
    _cloud_embedder(tmp_path, up).encode(["块"])
    assert up.calls == [["块"]]                    # 没有从缓存里拿到降级向量


class _SplitSpaceEmbedder:
    """索引在 dashscope 空间，查询却降级到 hash 空间。"""

    provider = "dashscope"

    def encode_tagged(self, texts, *, persist=True):
        space = "dashscope:x" if persist else "hash:3"
        return [[1.0, 0.0, 0.0] for _ in texts], space


def test_query_in_other_vector_space_skips_vector_recall(caplog):
    r = HybridRetriever(_settings(rerank_provider="lexical"), embedder=_SplitSpaceEmbedder())
    r.index("t", [_chunk("c1", "油污 环境 加固"), _chunk("c2", "药品 追溯码")])
    with caplog.at_level(logging.WARNING):
        hits = r.search("t", "油污 加固", top_k=2)
    assert hits and hits[0].title == "c1"          # BM25 那一路照常工作
    assert "跳过向量召回" in caplog.text


def test_milvus_index_encodes_each_chunk_once(monkeypatch):
    rows: list[dict] = []

    class FakeClient:
        def __init__(self, uri):
            pass

        def has_collection(self, name):
            return False

        def create_schema(self, **_kw):
            return types.SimpleNamespace(add_field=lambda *a, **k: None)

        def create_collection(self, name, schema=None):
            pass

        def insert(self, name, data):
            rows.extend(data)

    fake_pymilvus = types.ModuleType("pymilvus")
    fake_pymilvus.MilvusClient = FakeClient
    fake_pymilvus.DataType = types.SimpleNamespace(INT64=1, FLOAT_VECTOR=2, VARCHAR=3)
    monkeypatch.setitem(sys.modules, "pymilvus", fake_pymilvus)

    class CountingEmbedder:
        provider = "hash"
        calls = 0

        def encode_tagged(self, texts, *, persist=True):
            CountingEmbedder.calls += 1
            return [[0.1, 0.2, 0.3] for _ in texts], "hash:3"

    from src.core.retriever import MilvusRetriever
    r = MilvusRetriever(_settings(vector_provider="milvus"), embedder=CountingEmbedder())
    r.index("t", [_chunk("c1", "甲"), _chunk("c2", "乙")])
    assert CountingEmbedder.calls == 1             # 修复前是两次
    assert [row["vector"] for row in rows] == r._collections["t"].vectors


# ==========================================================================
# 多查询 / 元数据预过滤
# ==========================================================================


def test_rewriter_emits_one_subquery_per_concern():
    profile = NeedProfile(industry="化工", scenario="单标签识别",
                          barcode_types=["DataMatrix"], concerns=["耐腐蚀环境", "远距离识别"])
    q = QueryRewriter(SETTINGS).rewrite(profile, "")
    assert len(q.product_subqueries) == 2
    assert all(s.startswith("化工 单标签识别 DataMatrix") for s in q.product_subqueries)
    assert "耐腐蚀环境" in q.product_subqueries[0] and "远距离识别" in q.product_subqueries[1]
    assert "多查询(2条)" in q.applied_rules
    assert q.rerank_questions["product"].endswith("哪款标签识别设备最合适？")


def test_subquery_votes_raise_the_matching_chunk():
    r = HybridRetriever(_settings(rerank_provider="lexical"))
    r.index("t", [_chunk("c1", "整托 批量 扫描"), _chunk("c2", "暗光 补光 红外"),
                  _chunk("c3", "药品 追溯码")])

    def score_of(hits, title):
        return next(h.score for h in hits if h.title == title)

    plain = r.search("t", "整托 批量", top_k=3, rerank=False)
    multi = r.search("t", "整托 批量", top_k=3, rerank=False, extra_queries=["暗光 补光"])
    assert score_of(multi, "c2") > score_of(plain, "c2")


def test_where_filters_before_truncation():
    """先过滤再截断：符合条件的块排在后面也要能取到（修复前 E12 家电一条不剩）。"""
    r = HybridRetriever(_settings(rerank_provider="lexical"))
    r.index("t", [_chunk(f"c{i}", "条码 痛点 损失", industry="物流") for i in range(8)]
            + [_chunk("家电块", "整机 序列号", industry="家电")])
    hits = r.search("t", "条码 痛点 损失", top_k=1, where=lambda c: c.metadata["industry"] == "家电")
    assert [h.title for h in hits] == ["家电块"]
    assert r.search("t", "条码", where=lambda c: False) == []


def test_switches_gate_multi_query_and_question():
    off = KnowledgeBase(_settings(multi_query_enabled=False, rerank_question_enabled=False))
    assert off.active_subqueries(["a"]) == () and off.active_question("q") is None
    on = KnowledgeBase(_settings(multi_query_enabled=True, rerank_question_enabled=True))
    assert on.active_subqueries(["a"]) == ("a",) and on.active_question("q") == "q"


# ==========================================================================
# 痛点行业隔离（rag_eval 实测出来的三个问题）
# ==========================================================================


@pytest.fixture(scope="module")
def kb() -> KnowledgeBase:
    k = KnowledgeBase(SETTINGS)
    k.ensure_loaded()
    return k


def _pains_for(kb, sample_id: str) -> list[str]:
    gold = {s["sample_id"]: s["gold_need_profile"] for s in load_gold(SETTINGS)}
    profile = profile_from_gold(gold[sample_id])
    q = QueryRewriter(SETTINGS).rewrite(profile, "")
    return [hit_id("pain", h) for h in kb.search_pains(q.pain_query, profile=profile)]


def test_auto_parts_do_not_get_vehicle_assembly_pains(kb):
    """「汽车」是汽车零部件和汽车整车共同的子串——修复前汽配厂拿到整车总装线的数据。"""
    assert _pains_for(kb, "E06") == []
    assert _pains_for(kb, "E20") == []


def test_only_the_mentioned_environment_topic_is_admitted(kb):
    """客户说了油污，就只给油污那条，不能顺带暗光、低温。"""
    assert _pains_for(kb, "E02") == ["痛点E2"]


def test_drug_maker_does_not_cite_distribution_gsp_pains(kb):
    """GSP 管的是药品经营企业，药厂适用 GMP——流通企业的验收数据对不上药厂。"""
    assert _pains_for(kb, "E01") == []


def test_industry_pains_survive_truncation(kb):
    """修复前：家电两条痛点排在候选池之外，先截断再过滤后一条不剩。"""
    assert set(_pains_for(kb, "E12")) == {"痛点22", "痛点23"}
