"""全链路追踪（spec 10.1 / F-30）。

Langfuse 可用时上报到 Langfuse；不可用时退回**本地内存 trace**，
仍然记录每个节点的输入输出摘要、耗时、命中数——保证「可回放、可定位」
这个能力在没有外部服务时不会丢失（本地 trace 会随 API 响应一起返回）。
"""

from __future__ import annotations

import logging
import time
import uuid
from contextlib import contextmanager
from dataclasses import dataclass, field
from typing import Any, Iterator, Optional

from ..core.config import Settings, get_settings

logger = logging.getLogger(__name__)


@dataclass
class SpanRecord:
    name: str
    started_at: float
    duration_ms: float = 0.0
    metadata: dict[str, Any] = field(default_factory=dict)
    error: Optional[str] = None

    def to_dict(self) -> dict:
        return {
            "node": self.name,
            "duration_ms": round(self.duration_ms, 1),
            "metadata": self.metadata,
            **({"error": self.error} if self.error else {}),
        }


class Tracer:
    """一次通话处理 = 一条 trace，每个 Node = 一个 span。"""

    def __init__(self, settings: Optional[Settings] = None, *, name: str = "call_analysis") -> None:
        self.settings = settings or get_settings()
        self.trace_id = str(uuid.uuid4())
        self.name = name
        self.spans: list[SpanRecord] = []
        self._client = None
        self._trace = None
        if self.settings.langfuse_enabled:
            self._init_langfuse()

    def _init_langfuse(self) -> None:
        try:
            from langfuse import Langfuse  # type: ignore

            self._client = Langfuse(
                host=self.settings.langfuse_host,
                public_key=self.settings.langfuse_public_key,
                secret_key=self.settings.langfuse_secret_key,
            )
            self._trace = self._client.trace(id=self.trace_id, name=self.name)
        except Exception as exc:  # noqa: BLE001
            logger.warning("Langfuse 初始化失败，使用本地 trace：%s", exc)
            self._client = None

    @contextmanager
    def span(self, name: str, **metadata: Any) -> Iterator[SpanRecord]:
        record = SpanRecord(name=name, started_at=time.time(), metadata=dict(metadata))
        lf_span = None
        if self._trace is not None:
            try:
                lf_span = self._trace.span(name=name, input=metadata)
            except Exception:  # noqa: BLE001
                lf_span = None
        try:
            yield record
        except Exception as exc:
            record.error = f"{type(exc).__name__}: {exc}"
            raise
        finally:
            record.duration_ms = (time.time() - record.started_at) * 1000
            self.spans.append(record)
            if lf_span is not None:
                try:
                    lf_span.end(output=record.metadata, level="ERROR" if record.error else "DEFAULT")
                except Exception:  # noqa: BLE001
                    pass

    def to_list(self) -> list[dict]:
        return [s.to_dict() for s in self.spans]

    def timings(self) -> dict[str, float]:
        return {s.name: round(s.duration_ms, 1) for s in self.spans}

    @property
    def total_ms(self) -> float:
        return sum(s.duration_ms for s in self.spans)

    def flush(self) -> None:
        if self._client is not None:
            try:
                self._client.flush()
            except Exception:  # noqa: BLE001
                pass
