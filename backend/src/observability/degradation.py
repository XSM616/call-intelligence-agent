"""降级留痕：每一次"出错了但链路没断"，都要被看见。

项目的设计是每个外部依赖都有降级：LLM 挂了退回规则组装，云端重排失败退回词面重排，
Embedding 调用失败退回 hash 向量，语义复核挂了只做规则校验。降级保证了方案总能出来，
但也会把问题悄悄盖住——2026-11 评测时 DashScope 账号欠费，链路照样出方案，
只是全退回了规则模式，没有任何报错。

所以每次降级做两件事：
  1. Prometheus 计数 `cia_degradations_total{component, reason}`，配告警规则
     （deploy/prometheus/alerts.yml）：欠费立即告警、降级比例过高告警。
  2. 记进本次请求的降级清单，随方案一起返回、写进审计日志，并在告警文案里提醒销售
     "这份方案有环节降级了，请重点复核"。

本次请求的清单用 ContextVar 收集：`with collect() as items:` 内发生的降级都会进 items；
不在 collect() 里（比如离线评测脚本）就只计数。
"""

from __future__ import annotations

from contextlib import contextmanager
from contextvars import ContextVar
from typing import Iterator, Optional

from . import metrics

_current: ContextVar[Optional[list[dict]]] = ContextVar("cia_degradations", default=None)

# 给销售看的组件名
COMPONENT_LABELS = {
    "need_extraction": "需求提取（已退回规则）",
    "proposal_enrich": "方案润色（已退回规则组装原文）",
    "semantic_guard": "合规语义复核（本轮只做了规则校验）",
    "rewrite": "合规问题重写（已直接替换为兜底话术）",
    "rerank": "检索重排（已退回词面重排）",
    "embedding": "向量检索（本次跳过向量召回）",
}


def reason_of(exc: BaseException) -> str:
    """错误归类：优先用服务商错误码（如 Arrearage 欠费），没有就用异常类型名。"""
    code = getattr(exc, "code", None)
    return str(code) if code else type(exc).__name__


def record(component: str, reason: str, detail: str = "") -> None:
    metrics.inc("cia_degradations_total", "component", component, "reason", reason)
    items = _current.get()
    if items is not None:
        items.append({"component": component, "reason": reason, "detail": detail[:200]})


@contextmanager
def collect() -> Iterator[list[dict]]:
    """收集这段代码里发生的降级。可嵌套：内层收集完会并回外层。"""
    outer = _current.get()
    items: list[dict] = []
    token = _current.set(items)
    try:
        yield items
    finally:
        _current.reset(token)
        if outer is not None:
            outer.extend(items)


def summarize(items: list[dict]) -> str:
    """一句话告诉销售哪些环节降级了。同一组件多次降级只说一次。"""
    seen: dict[str, str] = {}
    for it in items:
        seen.setdefault(it["component"], it["reason"])
    parts = [f"{COMPONENT_LABELS.get(c, c)}，原因 {r}" for c, r in seen.items()]
    return "本方案生成时有环节降级，请重点人工复核：" + "；".join(parts)
