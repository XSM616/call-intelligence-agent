"""Embedding provider（spec 指定 BGE-M3，中英混合）。

三档实现，接口一致：
  - dashscope : 云端 text-embedding-v3（开发期，中英混合效果够用）
  - local     : 本地 BGE-M3（生产私有化，需 FlagEmbedding + GPU）
  - hash      : 确定性伪向量，无网络/无依赖时的兜底

hash 档不是"假装能用"——它保证 CI 和离线开发时向量检索链路可跑通、
可回归；真实语义质量由 BM25 那一路撑住（混合检索本来就是互补设计）。

两层缓存（hash 档不缓存：本来就是确定性的，算一遍比读文件还快）：
  - 进程内 LRU：所有 Embedder 实例共享，查询向量只在这一层
  - 磁盘：知识库块的向量按「向量空间 + 文本哈希」落盘，与 OCR / 文档解析的
    缓存同一个目录、同一种做法。每次建索引不必再把整个知识库重新向量化，
    改了一份文档也只重算改动的块。
    查询向量**不落盘**：线上每次请求的 query 都不一样，落盘只会无限长文件。
"""

from __future__ import annotations

import hashlib
import json
import logging
import math
import re
import threading
from collections import OrderedDict
from pathlib import Path
from typing import Optional, Sequence

from .config import Settings, get_settings

logger = logging.getLogger(__name__)

_MEMO_MAX = 4096
_memo: "OrderedDict[tuple[str, str], list[float]]" = OrderedDict()
_memo_lock = threading.Lock()


class Embedder:
    def __init__(self, settings: Optional[Settings] = None) -> None:
        self.settings = settings or get_settings()
        self.provider = self.settings.embedding_provider
        self._client = None
        self._local_model = None
        if self.provider == "dashscope":
            self._init_dashscope()
        elif self.provider == "local":
            self._init_local()

    # -- 初始化 -----------------------------------------------------------
    def _init_dashscope(self) -> None:
        try:
            from openai import OpenAI

            self._client = OpenAI(
                base_url=self.settings.llm_base_url,
                api_key=self.settings.llm_api_key,
                timeout=self.settings.llm_timeout,
            )
        except Exception as exc:  # noqa: BLE001
            logger.warning("Embedding(dashscope) 初始化失败，降级 hash：%s", exc)
            self.provider = "hash"

    def _init_local(self) -> None:
        try:
            from FlagEmbedding import BGEM3FlagModel  # type: ignore

            self._local_model = BGEM3FlagModel("BAAI/bge-m3", use_fp16=True)
        except Exception as exc:  # noqa: BLE001
            logger.warning("Embedding(local BGE-M3) 初始化失败，降级 hash：%s", exc)
            self.provider = "hash"

    # -- 向量空间 ---------------------------------------------------------
    @property
    def space(self) -> str:
        """向量空间标识。不同空间的向量之间算余弦没有意义。"""
        if self.provider == "dashscope":
            return f"dashscope:{self.settings.embedding_model}"
        if self.provider == "local":
            return "local:bge-m3"
        return self._hash_space

    @property
    def _hash_space(self) -> str:
        return f"hash:{self.settings.embedding_dim}"

    # -- 编码 -------------------------------------------------------------
    def encode(self, texts: Sequence[str]) -> list[list[float]]:
        return self.encode_tagged(texts)[0]

    def encode_one(self, text: str) -> list[float]:
        return self.encode_tagged([text], persist=False)[0][0]

    def encode_tagged(
        self, texts: Sequence[str], *, persist: bool = True
    ) -> tuple[list[list[float]], str]:
        """编码，并返回向量**实际**所在的空间。

        云端调用失败时这一批会降级成 hash 向量——它们和索引里的 DashScope
        向量不在同一个空间，混着算余弦得到的是噪声。调用方拿返回的 space
        和索引比对，对不上就别拿来算相似度（见 HybridRetriever._rank）。

        persist=False 只走进程内缓存，给查询用。
        """
        texts = list(texts)
        if not texts:
            return [], self.space
        if self.provider == "hash":
            dim = self.settings.embedding_dim
            return [_hash_vector(t, dim) for t in texts], self.space

        space = self.space
        out: list[Optional[list[float]]] = [self._cached(space, t, persist) for t in texts]
        missing = [i for i, v in enumerate(out) if v is None]
        if missing:
            try:
                fresh = self._encode_remote([texts[i] for i in missing])
            except Exception as exc:  # noqa: BLE001
                logger.warning("Embedding 调用失败，本次降级 hash：%s", exc)
                from ..observability import degradation  # 局部导入：embeddings 被很多模块早早导入
                degradation.record("embedding", degradation.reason_of(exc), str(exc))
                dim = self.settings.embedding_dim
                # 降级结果不进缓存：否则 DashScope 的缓存位里会躺着 hash 向量
                return [_hash_vector(t, dim) for t in texts], self._hash_space
            for i, v in zip(missing, fresh):
                out[i] = v
                self._remember(space, texts[i], v, persist)
        return out, space  # type: ignore[return-value]

    def _encode_remote(self, texts: list[str]) -> list[list[float]]:
        if self.provider == "dashscope":
            return self._encode_dashscope(texts)
        out = self._local_model.encode(texts)["dense_vecs"]  # type: ignore[union-attr]
        return [list(map(float, v)) for v in out]

    def _encode_dashscope(self, texts: list[str]) -> list[list[float]]:
        # DashScope 兼容端点单次最多 10 条
        vectors: list[list[float]] = []
        for i in range(0, len(texts), 10):
            batch = [t[:2000] for t in texts[i : i + 10]]
            resp = self._client.embeddings.create(  # type: ignore[union-attr]
                model=self.settings.embedding_model, input=batch
            )
            vectors.extend(list(map(float, d.embedding)) for d in resp.data)
        return vectors

    # -- 缓存 -------------------------------------------------------------
    def _cache_file(self, space: str, text: str) -> Path:
        digest = hashlib.sha256(text.encode("utf-8")).hexdigest()[:32]
        folder = re.sub(r"[^\w.-]+", "_", space)
        return self.settings.index_dir / "embedding_cache" / folder / f"{digest}.json"

    def _cached(self, space: str, text: str, persist: bool) -> Optional[list[float]]:
        key = (space, text)
        with _memo_lock:
            if key in _memo:
                _memo.move_to_end(key)
                return _memo[key]
        if not persist:
            return None
        path = self._cache_file(space, text)
        try:
            vec = json.loads(path.read_text(encoding="utf-8"))["v"]
        except (OSError, ValueError, KeyError, TypeError):
            return None
        self._remember(space, text, vec, persist=False)
        return vec

    def _remember(self, space: str, text: str, vec: list[float], persist: bool) -> None:
        with _memo_lock:
            _memo[(space, text)] = vec
            _memo.move_to_end((space, text))
            while len(_memo) > _MEMO_MAX:
                _memo.popitem(last=False)
        if not persist:
            return
        path = self._cache_file(space, text)
        try:
            path.parent.mkdir(parents=True, exist_ok=True)
            path.write_text(json.dumps({"v": vec}), encoding="utf-8")
        except OSError:  # 缓存写不进去不该让检索失败
            logger.warning("Embedding 缓存写入失败：%s", path, exc_info=True)


def clear_memo() -> None:
    """测试用：清空进程内缓存（磁盘缓存按目录隔离，不在这里动）。"""
    with _memo_lock:
        _memo.clear()


def _hash_vector(text: str, dim: int) -> list[float]:
    """确定性伪向量：字符 n-gram 哈希到固定维度并 L2 归一。

    同样的文本永远得到同样的向量，相似文本因共享 n-gram 而有一定相似度——
    足以让检索链路"跑起来并可回归"，但不要指望它有真实语义。
    """
    vec = [0.0] * dim
    cleaned = "".join(text.split())
    grams = [cleaned[i : i + 2] for i in range(max(len(cleaned) - 1, 1))]
    for gram in grams or [cleaned]:
        h = int(hashlib.md5(gram.encode("utf-8")).hexdigest(), 16)
        vec[h % dim] += 1.0
    norm = math.sqrt(sum(v * v for v in vec)) or 1.0
    return [v / norm for v in vec]


def cosine(a: Sequence[float], b: Sequence[float]) -> float:
    if not a or not b or len(a) != len(b):
        return 0.0
    dot = sum(x * y for x, y in zip(a, b))
    na = math.sqrt(sum(x * x for x in a)) or 1.0
    nb = math.sqrt(sum(y * y for y in b)) or 1.0
    return dot / (na * nb)
