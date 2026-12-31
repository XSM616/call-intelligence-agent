"""Prometheus 可观测性（用户新增需求：Token 消耗量 / 调用频次 / 延迟 / Top 用户与会话）。

零依赖实现：直接输出 Prometheus 文本格式（https://prometheus.io/docs/instrumenting/exposition_formats/），
不引入 prometheus-client 库——与项目"本地零外部服务也能跑"的降级哲学一致。
Grafana 通过 Prometheus 抓取 /metrics 后即可出看板（见 deploy/grafana/ 下的 dashboard.json）。

指标清单：
  cia_http_requests_total{method, endpoint, status}         HTTP 调用频次
  cia_http_request_duration_seconds{method, endpoint}        HTTP 延迟直方图
  cia_llm_calls_total{provider, model, operation}           LLM 调用频次（按模型/用途）
  cia_llm_tokens_total{provider, model, type}               Token 消耗（prompt/completion 分计）
  cia_proposals_total{industry, scenario}                   方案生成数（按行业/场景）
  cia_session_active{user}                                  活跃会话数（按用户，Redis 会话隔离用）
  cia_user_calls_total{user, endpoint}                      按用户调用排行（Top 用户）
  cia_session_calls_total{session}                          按会话调用排行（Top 会话）
  cia_degradations_total{component, reason}                 降级次数（欠费、超时……），告警规则见 deploy/prometheus/alerts.yml
  cia_proposal_reviews_total{decision, edited}              销售审核方案次数（直接采用率 = edited="no" 的占比）
  cia_proposal_field_edits_total{field}                     销售改动最多的字段

内存存储 + 进程级计数（单实例足够；多实例部署时用 Prometheus 自身聚合）。
"""

from __future__ import annotations

import threading
import time
from collections import defaultdict
from typing import Optional

from ..core.config import get_settings

_lock = threading.Lock()

# 计数器：key -> int
_COUNTERS: dict[tuple[str, ...], int] = defaultdict(int)

# 直方图桶（秒）——HTTP 延迟与 LLM 耗时共用
_BUCKETS = (0.01, 0.05, 0.1, 0.5, 1.0, 2.5, 5.0, 10.0, 30.0, 60.0, float("inf"))
# (bucket, count) 累加
_HISTOGRAMS: dict[tuple[str, ...], list[int]] = defaultdict(lambda: [0] * len(_BUCKETS))
# 观测值真实累加和。不用桶中点估算——`rate(x_sum)/rate(x_count)` 求平均耗时
# 是 Grafana 最常用的一条查询，估算会让它系统性偏离真值。
_HIST_SUMS: dict[tuple[str, ...], float] = defaultdict(float)

# 活跃会话（user -> set(session_id)）——跨进程不精确，单实例够用
_ACTIVE_SESSIONS: dict[str, set[str]] = defaultdict(set)

# 指标元数据：{指标名: (类型, HELP 文本)}。
# Prometheus 的 `# HELP <name> <text>` / `# TYPE <name> <type>` 里 name 必须是合法
# 指标名，不能写成占位说明文字，否则整个抓取会解析失败。
_METRIC_META: dict[str, tuple[str, str]] = {
    "cia_http_requests_total": ("counter", "HTTP 调用频次（按方法/端点/状态码）"),
    "cia_http_request_duration_seconds": ("histogram", "HTTP 请求耗时分布（秒）"),
    "cia_llm_calls_total": ("counter", "LLM 调用频次（按 provider/模型/用途）"),
    "cia_llm_tokens_total": ("counter", "LLM token 消耗（prompt/completion 分计）"),
    "cia_llm_duration_seconds": ("histogram", "LLM 单次调用耗时分布（秒）"),
    "cia_proposals_total": ("counter", "方案生成数（按行业/场景）"),
    "cia_user_calls_total": ("counter", "按用户的调用次数（Top 用户排行）"),
    "cia_session_calls_total": ("counter", "按会话的调用次数（Top 会话排行）"),
    "cia_session_active": ("gauge", "当前活跃会话数（按用户）"),
    "cia_degradations_total": ("counter", "降级次数（按组件/原因，如 need_extraction/Arrearage）"),
    "cia_proposal_reviews_total": ("counter", "销售审核方案次数（按决定/是否改动）"),
    "cia_proposal_field_edits_total": ("counter", "销售审核时被改动的字段次数（按字段）"),
}


# --------------------------------------------------------------------------
# 计数
# --------------------------------------------------------------------------

def inc(name: str, *labels: str, value: int = 1) -> None:
    """计数器 +1。labels 是交替的 key,value 对，如 inc('x', 'endpoint', '/api/proposal')。"""
    if not get_settings().metrics_enabled:
        return
    key = (name, *labels)
    with _lock:
        _COUNTERS[key] += value


def observe(name: str, seconds: float, *labels: str) -> None:
    """直方图观测。labels 交替 key,value。"""
    if not get_settings().metrics_enabled:
        return
    key = (name, *labels)
    with _lock:
        hist = _HISTOGRAMS[key]
        _HIST_SUMS[key] += seconds
        for i, b in enumerate(_BUCKETS):
            if seconds <= b:
                hist[i] += 1
                break  # 只加命中的第一个桶，累计值由渲染时累加得出


def record_session(user: str, session_id: str) -> None:
    """记录活跃会话（用户维度）。"""
    if not get_settings().metrics_enabled:
        return
    with _lock:
        _ACTIVE_SESSIONS[user].add(session_id)


def end_session(user: str, session_id: str) -> None:
    if not get_settings().metrics_enabled:
        return
    with _lock:
        _ACTIVE_SESSIONS.get(user, set()).discard(session_id)


# --------------------------------------------------------------------------
# 文本导出
# --------------------------------------------------------------------------

# 标签值转义（exposition format 规定）：反斜杠、双引号、换行必须转义，
# 否则一个带引号的用户名就能把整份指标文本弄成非法格式。
_LABEL_ESCAPE = str.maketrans({"\\": "\\\\", '"': '\\"', "\n": "\\n"})


def _label_str(labels: tuple[str, ...]) -> str:
    """把交替的 key,value 序列渲染成 `k1="v1",k2="v2"`。

    ⚠️ 分隔逗号不能省。少了逗号 Prometheus 抓取时会整段解析失败——
    指标看着"有输出"，实际一个都进不了时序库。
    """
    return ",".join(
        f'{labels[i]}="{str(labels[i + 1]).translate(_LABEL_ESCAPE)}"'
        for i in range(0, len(labels), 2)
    )


def _wrap(label_str: str) -> str:
    return f"{{{label_str}}}" if label_str else ""


def _format_counter(name: str, labels: tuple[str, ...], value: int) -> str:
    return f"{name}{_wrap(_label_str(labels))} {value}"


def _format_histogram(
    name: str, labels: tuple[str, ...], counts: list[int], total: float
) -> list[str]:
    lines: list[str] = []
    base = _label_str(labels)
    prefix = f"{base}," if base else ""     # le 是附加标签，前面要有逗号
    cumulative = 0
    for i, b in enumerate(_BUCKETS):
        cumulative += counts[i]
        le = "+Inf" if b == float("inf") else f"{b:g}"
        lines.append(f'{name}_bucket{{{prefix}le="{le}"}} {cumulative}')
    lines.append(f"{name}_sum{_wrap(base)} {round(total, 6)}")
    lines.append(f"{name}_count{_wrap(base)} {cumulative}")
    return lines


def _infer_type(name: str, is_histogram: bool) -> str:
    if is_histogram:
        return "histogram"
    return "counter" if name.endswith("_total") else "gauge"


def _meta_lines(name: str, is_histogram: bool = False) -> list[str]:
    kind, help_text = _METRIC_META.get(
        name, (_infer_type(name, is_histogram), f"{name}（未注册说明）")
    )
    return [f"# HELP {name} {help_text}", f"# TYPE {name} {kind}"]


def render_metrics() -> str:
    """渲染 Prometheus 文本格式（exposition format v0.0.4）。

    每个指标族先出一次 HELP/TYPE，再出全部样本——同名样本必须连续出现，
    所以按指标名分组渲染，而不是按 (name, labels) 直接排序输出。
    """
    with _lock:
        counters = dict(_COUNTERS)
        histograms = {k: list(v) for k, v in _HISTOGRAMS.items()}
        hist_sums = dict(_HIST_SUMS)
        sessions = {u: len(s) for u, s in _ACTIVE_SESSIONS.items() if s}

    lines: list[str] = []

    grouped_counters: dict[str, list[tuple[tuple[str, ...], int]]] = defaultdict(list)
    for key, value in counters.items():
        grouped_counters[key[0]].append((key[1:], value))
    for name in sorted(grouped_counters):
        lines.extend(_meta_lines(name))
        for labels, value in sorted(grouped_counters[name]):
            lines.append(_format_counter(name, labels, value))

    grouped_hists: dict[str, list[tuple[str, ...]]] = defaultdict(list)
    for key in histograms:
        grouped_hists[key[0]].append(key[1:])
    for name in sorted(grouped_hists):
        lines.extend(_meta_lines(name, is_histogram=True))
        for labels in sorted(grouped_hists[name]):
            lines.extend(
                _format_histogram(
                    name, labels, histograms[(name, *labels)], hist_sums.get((name, *labels), 0.0)
                )
            )

    if sessions:
        lines.extend(_meta_lines("cia_session_active"))
        for user, n in sorted(sessions.items()):
            lines.append(_format_counter("cia_session_active", ("user", user), n))

    lines.append("")
    return "\n".join(lines)


# --------------------------------------------------------------------------
# LLM token 计量（供 core/llm.py 调用）
# --------------------------------------------------------------------------

def llm_call(provider: str, model: str, operation: str, *, prompt_tokens: int = 0,
             completion_tokens: int = 0, duration_seconds: float = 0.0) -> None:
    """记录一次 LLM 调用：频次 + token 消耗 + 耗时。"""
    inc("cia_llm_calls_total", "provider", provider, "model", model, "operation", operation)
    if prompt_tokens:
        inc("cia_llm_tokens_total", "provider", provider, "model", model, "type", "prompt",
            value=prompt_tokens)
    if completion_tokens:
        inc("cia_llm_tokens_total", "provider", provider, "model", model, "type", "completion",
            value=completion_tokens)
    observe("cia_llm_duration_seconds", duration_seconds, "provider", provider, "model", model)


class LLMUsage:
    """从 OpenAI 响应里提取 token 用量（resp.usage 可能为 None，需容错）。"""

    @staticmethod
    def from_response(resp: object) -> tuple[int, int]:
        usage = getattr(resp, "usage", None)
        if usage is None:
            return 0, 0
        return int(getattr(usage, "prompt_tokens", 0) or 0), int(
            getattr(usage, "completion_tokens", 0) or 0
        )
