"""意图路由 Node（spec 3 / Harness E 维度）。

判断方案复杂度：standard（标准方案）/ custom（定制方案）。

作用有两个：
  1. 上下文按需注入——判定为标准方案时，不注入定制开发相关内容（spec 7.2）
  2. Harness E 维度——定制方案要 flag_human，标记需售前工程师深化
     （对应需求文档 8「复杂非标需求仍需人工」）
"""

from __future__ import annotations

import re
from dataclasses import dataclass, field

from ..models.schemas import NeedProfile, ProposalComplexity

# 触发定制判定的信号。命中即说明超出标准产品选型的范围。
CUSTOM_SIGNALS: list[tuple[str, str]] = [
    (r"产线改造|改造产线|停机改造", "涉及产线改造"),
    (r"定制开发|二次开发|定制软件", "涉及定制开发"),
    (r"对接(?:WMS|ERP|MES|SAP)|系统对接|接口开发", "涉及系统对接"),
    (r"非标|特殊工况|特殊尺寸", "非标需求"),
    (r"多条线|多个厂区|多基地", "多产线部署"),
]


@dataclass
class RouteDecision:
    complexity: ProposalComplexity = "standard"
    reasons: list[str] = field(default_factory=list)
    flag_human: bool = False
    max_agents: int = 4

    def to_dict(self) -> dict:
        return {
            "complexity": self.complexity,
            "reasons": self.reasons,
            "flag_human": self.flag_human,
            "max_agents": self.max_agents,
        }


class IntentRouter:
    def route(self, profile: NeedProfile, raw_text: str = "") -> RouteDecision:
        decision = RouteDecision()
        blob = " ".join(
            [raw_text, " ".join(profile.concerns), profile.daily_volume or "",
             profile.scenario.value]
        )

        for pattern, reason in CUSTOM_SIGNALS:
            if re.search(pattern, blob):
                decision.reasons.append(reason)

        # 超大规模也按定制走：日处理量 5 万以上通常要分拣线级方案
        volume = _peak_number(profile.daily_volume or "")
        if volume >= 50000:
            decision.reasons.append(f"处理规模较大（{profile.daily_volume}）")

        if decision.reasons:
            decision.complexity = "custom"
            decision.flag_human = True
        return decision


def _peak_number(text: str) -> int:
    """取文本里最大的数字，用于规模判定。"""
    nums = [int(n) for n in re.findall(r"\d+", text.replace(",", ""))]
    return max(nums) if nums else 0
