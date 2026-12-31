"""方案里 LLM 可以改写的"表达层"字段，以及按 location 读写它们。

location 与 HarnessFinding.location 同一套写法：
    cover.title / case_reference.match_reason
    product_config.match_reason[i] / value_summary[i] / next_steps[i]

语义复核、校验后重写都只动这几处——参数、案例效果、痛点数字是规则从知识库
搬来的事实字段，LLM 碰不到，也就不需要它们参与"发现问题 → 让 LLM 改"的回路。
"""

from __future__ import annotations

import re
from typing import Any

_LOC_RE = re.compile(
    r"^(cover\.title|case_reference\.match_reason|product_config\.match_reason"
    r"|value_summary|next_steps)(?:\[(\d+)\])?$"
)

_LISTS = {
    "product_config.match_reason": lambda p: p.product_config.match_reason,
    "value_summary": lambda p: p.value_summary,
    "next_steps": lambda p: p.next_steps,
}


def is_expression_location(location: str) -> bool:
    return _LOC_RE.match(location or "") is not None


def expression_items(p: Any) -> dict[str, str]:
    """{location: 文本}，跳过空串。"""
    items = {"cover.title": p.cover.title,
             "case_reference.match_reason": p.case_reference.match_reason}
    for name, get in _LISTS.items():
        items.update({f"{name}[{i}]": t for i, t in enumerate(get(p))})
    return {k: v for k, v in items.items() if str(v or "").strip()}


def set_expression(p: Any, location: str, text: str) -> bool:
    """按 location 改一处表达层文本。location 不合法或越界时返回 False。"""
    m = _LOC_RE.match(location or "")
    if not m:
        return False
    name, idx = m.group(1), m.group(2)
    if name == "cover.title":
        p.cover.title = text
        return True
    if name == "case_reference.match_reason" and idx is None:
        p.case_reference.match_reason = text
        return True
    if name in _LISTS and idx is not None:
        items = _LISTS[name](p)
        i = int(idx)
        if 0 <= i < len(items):
            items[i] = text
            return True
    return False
