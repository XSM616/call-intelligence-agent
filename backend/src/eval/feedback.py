"""销售审核 → 采纳率统计与数据回流。

上线后没有人工标注，最真实的效果信号是**销售怎么改方案**：
  - 直接采用率：销售确认、且一个字都没改的方案占比
  - 字段改动率：哪些字段最常被改——改得最多的就是最该优化的环节
    （需求画像被改 → 提取的问题；型号被改 → 检索/选型的问题；表达层被改 → 生成的问题）
  - 数据回流：销售修正后的需求画像就是真实标注。导出成评测集
    （scripts/export_feedback_eval.py → data/eval/feedback/feedback.yaml），
    need_eval 用 --dataset feedback 就能跑，评测集从合成数据逐步换成真实数据。
"""

from __future__ import annotations

import json
from collections import Counter
from typing import Any, Iterable, Optional

from ..models.schemas import NEED_FIELDS

# 比对哪些方案字段。参数、案例效果是规则从知识库搬来的事实——销售改了它们，
# 说明知识库本身可能有问题，同样值得统计。
PROPOSAL_FIELDS = (
    "cover.title",
    "product_config.model",
    "product_config.quantity",
    "product_config.params",
    "product_config.match_reason",
    "case_reference.case",
    "case_reference.effect",
    "case_reference.match_reason",
    "pain_quantification",
    "value_summary",
    "next_steps",
)

# 顺序无关的需求字段：销售把两个码制换个顺序不算改动
_UNORDERED_NEED = {"barcode_types", "decision_roles", "concerns", "competitors"}


def _get(d: dict, path: str) -> Any:
    cur: Any = d
    for key in path.split("."):
        if not isinstance(cur, dict):
            return None
        cur = cur.get(key)
    return cur


def _norm(value: Any) -> Any:
    """比较前归一：去首尾空白；列表按元素归一；dict 序列化成稳定字符串。"""
    if value is None:
        return ""
    if isinstance(value, str):
        return value.strip()
    if isinstance(value, list):
        return tuple(_norm(v) for v in value if _norm(v) != "")
    if isinstance(value, dict):
        return json.dumps(value, ensure_ascii=False, sort_keys=True)
    return value


def diff_proposal(generated: dict, edited: dict) -> dict[str, dict]:
    """{字段: {"before", "after"}}，只含被改动的字段。"""
    out = {}
    for path in PROPOSAL_FIELDS:
        before, after = _get(generated, path), _get(edited, path)
        if _norm(before) != _norm(after):
            out[path] = {"before": before, "after": after}
    return out


def diff_need(generated: dict, corrected: dict) -> dict[str, dict]:
    out = {}
    for field in NEED_FIELDS:
        before, after = generated.get(field), corrected.get(field)
        nb, na = _norm(before), _norm(after)
        if field in _UNORDERED_NEED:
            nb, na = tuple(sorted(nb or ())), tuple(sorted(na or ()))
        if nb != na:
            out[field] = {"before": before, "after": after}
    return out


def _latest_review(record: dict) -> Optional[dict]:
    reviews = record.get("reviews") or []
    return reviews[-1] if reviews else None


def adoption_stats(records: Iterable[dict]) -> dict:
    records = list(records)
    reviewed = [(r, _latest_review(r)) for r in records if _latest_review(r)]
    n = len(reviewed)

    def rate(k: int) -> Optional[float]:
        return round(k / n, 4) if n else None

    confirmed = [rv for _, rv in reviewed if rv["decision"] == "confirm"]
    unchanged = [rv for rv in confirmed if not rv["proposal_edits"] and not rv["need_edits"]]
    proposal_edits = Counter(f for _, rv in reviewed for f in rv["proposal_edits"])
    need_edits = Counter(f for _, rv in reviewed for f in rv["need_edits"])
    degraded = sum(1 for r, _ in reviewed if r.get("degraded"))

    return {
        "generated": len(records),
        "reviewed": n,
        "pending_review": len(records) - n,
        "confirmed": len(confirmed),
        "rejected": n - len(confirmed),
        "adopted_unchanged": len(unchanged),
        "adoption_rate": rate(len(unchanged)),
        "confirm_rate": rate(len(confirmed)),
        "proposal_field_edit_rate": {f: rate(c) for f, c in proposal_edits.most_common()},
        "need_field_edit_rate": {f: rate(c) for f, c in need_edits.most_common()},
        "reviewed_with_degradation": degraded,
    }


def feedback_samples(records: Iterable[dict]) -> list[dict]:
    """把销售确认过的方案导出成需求提取评测样本（与 data/eval/v1 同格式）。

    label_quality：
      corrected —— 销售改过需求画像，改后的值是有人看过的真实标注
      accepted  —— 销售确认方案但没改画像。多半是对的，但不保证每个字段都被看过，
                   评测时可以只用 corrected，或两者分开报
    """
    out = []
    for record in records:
        review = _latest_review(record)
        if not review or review["decision"] != "confirm" or not record.get("transcript"):
            continue
        profile = review.get("need_profile") or record["generated"]["need_profile"]
        out.append({
            "sample_id": record["proposal_id"],
            "source": "sales_review",
            "label_quality": "corrected" if review["need_edits"] else "accepted",
            "reviewed_by": review.get("reviewer", ""),
            "reviewed_at": review.get("ts", ""),
            "transcript": record["transcript"],
            "gold_need_profile": {f: profile.get(f) for f in NEED_FIELDS},
            "edited_fields": sorted(review["need_edits"]),
        })
    return out
