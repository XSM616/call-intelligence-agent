"""混合检索（F-14 / spec 5.4）。

链路：BM25 关键词 + BGE-M3 向量 → RRF 融合 → BGE-Reranker 精排 → top-K

两个 backend，同一个接口：
  - local  : 内存索引（BM25 用 jieba 分词自实现，向量用 Embedder）
  - milvus : 生产向量库

为什么自己写 BM25 而不是拉一个库：知识库只有几十个 chunk，内存实现足够快，
少一个依赖；且中文必须自己控分词粒度（型号 `SR300-S10`、码制 `DataMatrix`
不能被切碎，否则关键词召回全废）。
"""

from __future__ import annotations

import logging
import math
import re
import threading
from collections import Counter
from dataclasses import dataclass
from typing import Callable, Optional, Sequence

from ..models.schemas import RetrievalHit
from ..observability import degradation
from .config import Settings, get_settings
from .embeddings import Embedder, cosine
from .kb_manager import MODEL_PATTERN, KBChunk

logger = logging.getLogger(__name__)

# 这些 token 必须整体保留，不能被分词器切开
_ATOMIC_RE = re.compile(
    rf"({MODEL_PATTERN}|CASE-\d{{4}}-\d{{3}}|DataMatrix|Code128|PDF417|"
    r"EAN(?:/UPC)?|UPC|UDI|QR|IP\d{2}|GSP|WMS|OCR|DPM|DotCode|Profinet)",
    re.IGNORECASE,
)
_STOPWORDS = {
    "的", "了", "和", "与", "是", "在", "有", "对", "我们", "你们", "这个", "那个",
    "以及", "可以", "需要", "进行", "一个", "方案", "客户",
}


def tokenize(text: str) -> list[str]:
    """中英混合分词。先把型号/码制这类原子 token 摘出来保护，再交给 jieba。"""
    atomics = [m.group(0) for m in _ATOMIC_RE.finditer(text)]
    residual = _ATOMIC_RE.sub(" ", text)

    try:
        import jieba

        words = list(jieba.cut(residual))
    except ImportError:  # pragma: no cover
        words = re.findall(r"[a-zA-Z0-9]+|[一-鿿]", residual)

    tokens = [t.lower() for t in atomics]
    for w in words:
        w = w.strip().lower()
        if not w or w in _STOPWORDS or re.fullmatch(r"[\s\W_]+", w):
            continue
        tokens.append(w)
    return tokens


# --------------------------------------------------------------------------
# BM25
# --------------------------------------------------------------------------


class BM25Index:
    def __init__(self, docs: Sequence[Sequence[str]], k1: float = 1.5, b: float = 0.75) -> None:
        self.k1, self.b = k1, b
        self.docs = [list(d) for d in docs]
        self.doc_len = [len(d) for d in self.docs]
        self.avgdl = (sum(self.doc_len) / len(self.doc_len)) if self.doc_len else 0.0
        self.freqs = [Counter(d) for d in self.docs]
        df: Counter[str] = Counter()
        for f in self.freqs:
            df.update(f.keys())
        n = len(self.docs)
        self.idf = {
            term: math.log(1 + (n - cnt + 0.5) / (cnt + 0.5)) for term, cnt in df.items()
        }

    def scores(self, query_tokens: Sequence[str]) -> list[float]:
        out = [0.0] * len(self.docs)
        if not self.avgdl:
            return out
        for i, freq in enumerate(self.freqs):
            dl = self.doc_len[i]
            total = 0.0
            for term in query_tokens:
                tf = freq.get(term, 0)
                if not tf:
                    continue
                idf = self.idf.get(term, 0.0)
                total += idf * (tf * (self.k1 + 1)) / (
                    tf + self.k1 * (1 - self.b + self.b * dl / self.avgdl)
                )
            out[i] = total
        return out


def rrf_fuse(rankings: Sequence[Sequence[int]], k: int = 60) -> dict[int, float]:
    """Reciprocal Rank Fusion：score = Σ 1/(k + rank)。

    比分数加权稳：BM25 分和余弦相似度量纲完全不同，直接加权要调系数，
    RRF 只看排名，天然免调参。
    """
    fused: dict[int, float] = {}
    for ranking in rankings:
        for rank, idx in enumerate(ranking):
            fused[idx] = fused.get(idx, 0.0) + 1.0 / (k + rank + 1)
    return fused


# --------------------------------------------------------------------------
# 重排
# --------------------------------------------------------------------------


DASHSCOPE_RERANK_URL = (
    "https://dashscope.aliyuncs.com/api/v1/services/rerank/text-rerank/text-rerank"
)

_http = threading.local()


def _http_session():
    """每个线程一个 keep-alive 会话。

    每次 requests.post 都要重新握 TLS——实测单次重排 ~1.6s，复用连接后
    一部分请求降到 ~0.6s。按线程隔离是因为 API 走 FastAPI 线程池并发调用，
    Session 本身不保证线程安全。
    """
    session = getattr(_http, "session", None)
    if session is None:
        import requests

        session = _http.session = requests.Session()
    return session


class Reranker:
    """精排（交叉编码器：把 query 和文档拼在一起打分，比双塔向量看得细）。

    三档后端，接口一致：
      local     : 本地 bge-reranker-v2-m3（FlagEmbedding + GPU，生产私有化）
      dashscope : 云端 gte-rerank-v2（开发期；与 Embedding 同一家、同一批知识库文本）
      lexical   : 词面重合度（零依赖兜底）

    RERANK_PROVIDER=auto 时按上面的顺序挑第一个能用的。云端单次调用失败只把
    这一次降级成词面重排，不改 provider——与 Embedding 的处理一致。
    """

    def __init__(self, settings: Optional[Settings] = None) -> None:
        self.settings = settings or get_settings()
        self._model = None
        self.provider = self._resolve_provider()

    def _resolve_provider(self) -> str:
        want = self.settings.rerank_provider
        if want in ("auto", "local"):
            try:
                from FlagEmbedding import FlagReranker  # type: ignore

                self._model = FlagReranker("BAAI/bge-reranker-v2-m3", use_fp16=True)
                return "local"
            except Exception:  # noqa: BLE001
                if want == "local":
                    logger.warning("RERANK_PROVIDER=local 但 FlagEmbedding 不可用，降级词面重排")
        if want in ("auto", "dashscope"):
            if self.settings.llm_provider == "dashscope" and self.settings.llm_api_key:
                return "dashscope"
            if want == "dashscope":
                logger.warning("RERANK_PROVIDER=dashscope 但没有 DashScope key，降级词面重排")
        return "lexical"

    @property
    def backend(self) -> str:
        return {
            "local": "local:bge-reranker-v2-m3",
            "dashscope": f"dashscope:{self.settings.rerank_model}",
        }.get(self.provider, "lexical")

    def rerank(
        self, query: str, hits: list[RetrievalHit], *, question: Optional[str] = None
    ) -> list[RetrievalHit]:
        """question 是给交叉编码器的自然语言问句（见 query_rewriter._rerank_questions）。

        词面兜底不用它：问句里"哪款设备最合适"这类字会被当成要重合的词。
        """
        if not hits:
            return hits
        if self.provider == "local":
            pairs = [[question or query, h.content[:1200]] for h in hits]
            for h, s in zip(hits, self._model.compute_score(pairs, normalize=True)):
                h.score = float(s)
        elif self.provider == "dashscope":
            try:
                scores = self._dashscope_scores(question or query, hits)
            except Exception as exc:  # noqa: BLE001
                logger.warning("DashScope 重排调用失败，本次退回词面重排：%s", exc)
                degradation.record("rerank", degradation.reason_of(exc), str(exc))
                _lexical_rerank(query, hits)
            else:
                for h, s in zip(hits, scores):
                    h.score = s
        else:
            _lexical_rerank(query, hits)
        return sorted(hits, key=lambda h: h.score, reverse=True)

    def _dashscope_scores(self, query: str, hits: Sequence[RetrievalHit]) -> list[float]:
        resp = _http_session().post(
            DASHSCOPE_RERANK_URL,
            headers={"Authorization": f"Bearer {self.settings.llm_api_key}"},
            json={
                "model": self.settings.rerank_model,
                "input": {
                    "query": query,
                    "documents": [f"{h.title}\n{h.content}"[:1200] for h in hits],
                },
                "parameters": {"return_documents": False, "top_n": len(hits)},
            },
            timeout=self.settings.rerank_timeout,
        )
        if not resp.ok:
            # 带上响应体：光一个"400 Bad Request"看不出是参数问题还是限流
            raise RuntimeError(f"HTTP {resp.status_code}：{resp.text[:300]}")
        scores = [0.0] * len(hits)
        for r in resp.json()["output"]["results"]:
            scores[int(r["index"])] = float(r["relevance_score"])
        return scores


def _lexical_rerank(query: str, hits: Sequence[RetrievalHit]) -> None:
    """词面重合度重排：融合分 60% + 词面重合 40%，就地改写 score。

    融合分必须**先归一再加权**。RRF 分的量级是 1/(k+rank)，k=60 时只在
    0.016~0.033 之间，而重合度在 [0,1]：直接加权的话，实测融合分前后只差
    0.002 左右，重合度一项却差 0.06 以上——排序只剩词面，向量那一路连同
    RRF 本身被整个压没（rrf_fuse 的注释说的就是这件事：量纲不同的分数
    不能直接相加）。按候选集里的最高分归一后，两项才在同一个量级上。
    """
    q = set(tokenize(query))
    top = max((h.score for h in hits), default=0.0) or 1.0
    for h in hits:
        d = set(tokenize(f"{h.title}\n{h.content}"))
        overlap = len(q & d) / (len(q) or 1)
        h.score = round(h.score / top * 0.6 + overlap * 0.4, 6)


# --------------------------------------------------------------------------
# 检索器
# --------------------------------------------------------------------------


@dataclass
class _Indexed:
    chunks: list[KBChunk]
    bm25: BM25Index
    vectors: list[list[float]]
    space: str = ""
    """向量所在空间（见 Embedder.encode_tagged）。查询向量不在同一空间时不做向量召回。"""


class HybridRetriever:
    """本地内存混合检索。生产切 Milvus 见 MilvusRetriever。"""

    def __init__(
        self,
        settings: Optional[Settings] = None,
        embedder: Optional[Embedder] = None,
        reranker: Optional[Reranker] = None,
    ) -> None:
        self.settings = settings or get_settings()
        self.embedder = embedder or Embedder(self.settings)
        self.reranker = reranker or Reranker(self.settings)
        self._collections: dict[str, _Indexed] = {}

    def index(self, collection: str, chunks: list[KBChunk]) -> None:
        if not chunks:
            return
        texts = [c.searchable_text() for c in chunks]
        vectors, space = self.embedder.encode_tagged(texts)
        self._collections[collection] = _Indexed(
            chunks=chunks,
            bm25=BM25Index([tokenize(t) for t in texts]),
            vectors=vectors,
            space=space,
        )
        logger.info("已建索引 %s：%d chunks（向量空间 %s）", collection, len(chunks), space)

    def index_all(self, by_collection: dict[str, list[KBChunk]]) -> None:
        for name, chunks in by_collection.items():
            self.index(name, chunks)

    @property
    def collections(self) -> list[str]:
        return list(self._collections)

    def search(
        self,
        collection: str,
        query: str,
        *,
        top_k: Optional[int] = None,
        rerank: bool = True,
        extra_queries: Sequence[str] = (),
        where: Optional[Callable[[KBChunk], bool]] = None,
        rerank_question: Optional[str] = None,
    ) -> list[RetrievalHit]:
        """混合检索。

        extra_queries 是多查询（Multi-Query）：每条子查询各出一份 BM25 排名和
        一份向量排名，与主查询的两份排名一起做 RRF。精排仍然对着主查询——
        子查询负责"捞得全"，"排得准"要对照完整需求判断。

        where 是元数据预过滤：只在满足条件的块里排序，**先过滤再截断**。
        检索完再过滤的写法有个坑——候选池先按 top-k 截断，符合条件的块
        没排进去就再也回不来（rag_eval 实测：家电客户的两条痛点排在第 10 位
        之后，过滤后一条不剩）。对应 Milvus 的 filter 表达式。
        """
        idx = self._collections.get(collection)
        if idx is None or not query.strip():
            return []

        top_k = top_k or self.settings.retrieval_top_k
        candidate_k = max(self.settings.retrieval_candidate_k, top_k)
        allowed = None if where is None else {
            i for i, c in enumerate(idx.chunks) if where(c)
        }
        if allowed is not None and not allowed:
            return []

        # 1) + 2) 每条查询各出 BM25 / 向量两份排名
        rankings: list[list[int]] = []
        seen: set[str] = set()
        for q in (query, *extra_queries):
            q = q.strip()
            if not q or q in seen:
                continue
            seen.add(q)
            rankings.extend(self._rank(idx, collection, q, candidate_k, allowed))

        # 3) RRF 融合
        fused = rrf_fuse(rankings, k=self.settings.rrf_k)
        if not fused:
            return []
        ordered = sorted(fused.items(), key=lambda kv: kv[1], reverse=True)[:candidate_k]

        hits = [
            RetrievalHit(
                title=idx.chunks[i].title,
                content=idx.chunks[i].content,
                source=idx.chunks[i].source,
                score=round(score, 6),
                collection=collection,
                metadata=dict(idx.chunks[i].metadata),
            )
            for i, score in ordered
        ]

        # 4) 精排
        if rerank and self.settings.rerank_enabled:
            hits = self.reranker.rerank(query, hits, question=rerank_question)
        return hits[:top_k]

    def _rank(
        self,
        idx: _Indexed,
        collection: str,
        query: str,
        candidate_k: int,
        allowed: Optional[set[int]] = None,
    ) -> list[list[int]]:
        """一条查询的两路召回：[BM25 名次, 向量名次]，各取前 candidate_k。"""
        pool = range(len(idx.chunks)) if allowed is None else sorted(allowed)

        bm_scores = idx.bm25.scores(tokenize(query))
        bm_rank = sorted(pool, key=lambda i: bm_scores[i], reverse=True)
        bm_rank = [i for i in bm_rank if bm_scores[i] > 0][:candidate_k]

        qv_list, space = self.embedder.encode_tagged([query], persist=False)
        if space != idx.space:
            # 查询向量降级成了别的空间（多半是云端 Embedding 这一次调用失败）。
            # 跨空间算余弦是噪声，而噪声经过 RRF 一样会进排名——宁可这次只靠 BM25。
            logger.warning(
                "查询向量空间 %s 与索引 %s（%s）不一致，本次跳过向量召回",
                space, idx.space, collection,
            )
            return [bm_rank]
        qv = qv_list[0]
        vec_rank = sorted(pool, key=lambda i: cosine(qv, idx.vectors[i]), reverse=True)
        return [bm_rank, vec_rank[:candidate_k]]


class MilvusRetriever(HybridRetriever):
    """生产向量库后端。

    保持与 HybridRetriever 完全一致的接口：BM25 仍在应用侧算（Milvus 的
    sparse 索引也可，但自算便于统一分词口径），向量召回走 Milvus。
    """

    def __init__(self, settings: Optional[Settings] = None, **kw) -> None:
        super().__init__(settings, **kw)
        try:
            from pymilvus import MilvusClient  # type: ignore

            self.client = MilvusClient(uri=self.settings.milvus_uri)
        except Exception as exc:  # noqa: BLE001
            raise RuntimeError(
                f"VECTOR_PROVIDER=milvus 但无法连接 {self.settings.milvus_uri}：{exc}"
            ) from exc

    def index(self, collection: str, chunks: list[KBChunk]) -> None:
        from pymilvus import DataType  # type: ignore

        # 先建本地索引（BM25 在应用侧维护，保证两路召回的分词口径一致），
        # 向量也只在这里算一次，下面直接写进 Milvus。原来这里和 super().index()
        # 各编码一遍——同一批块调两次 Embedding，付两次钱。
        super().index(collection, chunks)
        indexed = self._collections.get(collection)
        if indexed is None:
            return

        if self.client.has_collection(collection):
            self.client.drop_collection(collection)
        schema = self.client.create_schema(auto_id=False, enable_dynamic_field=True)
        schema.add_field("id", DataType.INT64, is_primary=True)
        schema.add_field("vector", DataType.FLOAT_VECTOR, dim=self.settings.embedding_dim)
        schema.add_field("chunk_id", DataType.VARCHAR, max_length=256)
        schema.add_field("title", DataType.VARCHAR, max_length=512)
        schema.add_field("content", DataType.VARCHAR, max_length=16384)
        schema.add_field("source", DataType.VARCHAR, max_length=512)
        self.client.create_collection(collection, schema=schema)

        self.client.insert(
            collection,
            [
                {
                    "id": i,
                    "vector": v,
                    "chunk_id": c.chunk_id,
                    "title": c.title,
                    "content": c.content,
                    "source": c.source,
                    **{k: str(val) for k, val in c.metadata.items()},
                }
                for i, (c, v) in enumerate(zip(indexed.chunks, indexed.vectors))
            ],
        )


def build_retriever(settings: Optional[Settings] = None) -> HybridRetriever:
    s = settings or get_settings()
    if s.vector_provider == "milvus":
        return MilvusRetriever(s)
    return HybridRetriever(s)
