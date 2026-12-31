"""多轮通话 / 多通道需求合并（F-09 / spec 5.1.1 合并策略）。

三种合并来源：
  1. 同一客户多次通话（《多轮通话合并样本.md》3 轮）
  2. 通话 + 问卷双通道（F-02）
  3. 实时增量提取 + 通话结束后的离线完整分析（spec 5.1.1）

合并规则（按优先级）：
  a. **置信度优先**：明确 > 推测 > 未提及。低置信度字段被高置信度覆盖。
  b. **同置信度时后说为准**：客户后面改口了，以最新一次为准。
  c. **列表字段取并集**：码制/关注点/决策角色是累积信息，不是覆盖关系。
  d. **冲突留痕**：被覆盖的旧值记进 conflicts，销售可回溯"为什么改了"。
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Iterable, Optional, Sequence

from ..models.schemas import NEED_FIELDS, Confidence, NeedProfile

_CONF_RANK: dict[str, int] = {"未提及": 0, "推测": 1, "明确": 2}

LIST_FIELDS = ("barcode_types", "decision_roles", "concerns", "competitors")
SCALAR_FIELDS = ("industry", "scenario", "daily_volume", "budget_range", "purchase_stage")


@dataclass
class MergeConflict:
    field: str
    kept: str
    dropped: str
    reason: str


@dataclass
class MergeResult:
    profile: NeedProfile
    conflicts: list[MergeConflict] = field(default_factory=list)
    upgraded: list[str] = field(default_factory=list)
    """置信度被提升的字段（推测→明确），供销售确认。"""
    sources: list[str] = field(default_factory=list)

    def to_dict(self) -> dict:
        return {
            "profile": self.profile.model_dump(mode="json"),
            "conflicts": [c.__dict__ for c in self.conflicts],
            "upgraded": self.upgraded,
            "sources": self.sources,
        }


class NeedMerger:
    def merge(
        self,
        profiles: Sequence[NeedProfile],
        *,
        labels: Optional[Sequence[str]] = None,
    ) -> MergeResult:
        """按时间顺序合并多份需求画像。profiles[0] 最早，profiles[-1] 最新。"""
        if not profiles:
            return MergeResult(profile=NeedProfile())
        labels = list(labels or [f"第{i + 1}轮" for i in range(len(profiles))])

        merged = profiles[0].model_copy(deep=True)
        result = MergeResult(profile=merged, sources=[labels[0]])

        for profile, label in zip(profiles[1:], labels[1:]):
            result.sources.append(label)
            self._merge_one(result, profile, label)

        for f in NEED_FIELDS:
            result.profile.confidence.setdefault(f, "未提及")  # type: ignore[arg-type]
        return result

    # ------------------------------------------------------------------
    def _merge_one(self, result: MergeResult, incoming: NeedProfile, label: str) -> None:
        base = result.profile

        for f in SCALAR_FIELDS:
            new_value = getattr(incoming, f)
            if not incoming.is_filled(f):
                continue

            old_conf = _rank(base.confidence.get(f))
            new_conf = _rank(incoming.confidence.get(f))
            old_filled = base.is_filled(f)
            old_value = getattr(base, f)

            # 新值置信度更低，且旧值已经明确 -> 不覆盖
            if old_filled and new_conf < old_conf:
                result.conflicts.append(
                    MergeConflict(
                        field=f, kept=_text(old_value), dropped=_text(new_value),
                        reason=f"{label}的置信度（{incoming.confidence.get(f)}）低于已有值",
                    )
                )
                continue

            if old_filled and _text(old_value) != _text(new_value):
                result.conflicts.append(
                    MergeConflict(
                        field=f, kept=_text(new_value), dropped=_text(old_value),
                        reason=f"{label}更新了该字段（同置信度取最新 / 置信度提升）",
                    )
                )

            if new_conf > old_conf and old_filled:
                result.upgraded.append(f)

            setattr(base, f, new_value)
            base.confidence[f] = incoming.confidence.get(f, "推测")  # type: ignore[index]
            if f in incoming.evidence:
                base.evidence[f] = incoming.evidence[f]

        # 列表字段取并集，保持首次出现顺序
        for f in LIST_FIELDS:
            new_items = list(getattr(incoming, f) or [])
            if not new_items:
                continue
            existing = list(getattr(base, f) or [])
            lowered = {x.lower() for x in existing}
            for item in new_items:
                if item.lower() not in lowered:
                    existing.append(item)
                    lowered.add(item.lower())
            setattr(base, f, existing)

            new_conf = _rank(incoming.confidence.get(f))
            if new_conf > _rank(base.confidence.get(f)):
                if base.is_filled(f):
                    result.upgraded.append(f)
                base.confidence[f] = incoming.confidence.get(f, "推测")  # type: ignore[index]
            if f in incoming.evidence:
                base.evidence.setdefault(f, incoming.evidence[f])


def _rank(conf: Optional[str]) -> int:
    return _CONF_RANK.get(conf or "未提及", 0)


def _text(value: object) -> str:
    if value is None:
        return ""
    if hasattr(value, "value"):
        return str(value.value)  # Enum
    if isinstance(value, (list, tuple)):
        return "、".join(str(v) for v in value)
    return str(value)


def merge_profiles(
    profiles: Iterable[NeedProfile], labels: Optional[Sequence[str]] = None
) -> NeedProfile:
    """便捷入口：只要合并结果，不要冲突明细。"""
    return NeedMerger().merge(list(profiles), labels=labels).profile


def apply_override(
    base: NeedProfile, override: NeedProfile
) -> tuple[NeedProfile, list[str]]:
    """把销售手工修正的画像覆盖到自动提取结果上（F-21），返回 (画像, 被改动的字段)。

    **不能用 merge() 走这条路**：merge 的规则是"同置信度取最新"，而自动提取
    永远排在销售修正之后（销售改的是上一轮的结果），于是销售改的值会被本次
    自动提取又覆盖回去——F-21 就等于没生效。

    所以这里是覆盖语义，不是合并语义：
      - 销售填了的字段 = 最终值，置信度直接记「明确」；
      - 列表字段整体替换而不是取并集，否则销售删掉的错误关注点会被并回来；
      - 销售留空的字段视为"不表态"，保留自动提取的结果（销售想清空某个字段，
        在工作台上看到的仍是自动值——这是有意的，避免一次修正把画像抹空）。
    """
    out = base.model_copy(deep=True)
    changed: list[str] = []
    for f in NEED_FIELDS:
        if not override.is_filled(f):
            continue
        new_value = getattr(override, f)
        if _text(getattr(out, f)) != _text(new_value):
            changed.append(f)
        setattr(out, f, new_value)
        out.confidence[f] = "明确"  # type: ignore[index]
        out.evidence[f] = override.evidence.get(f) or "销售人工修正"
    return out, changed
