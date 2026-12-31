"""AI Judge 生成层评测（spec 10.3 / F-32）。

与 Harness 互补：
    Harness  管「不能出现什么」——硬约束，命中即拦，二值判定
    AI Judge 管「质量好不好」——软评分，0-5 分，四个维度

四维：合规性 / 完整性 / 引用准确性 / 需求匹配度，目标各维 ≥ 4.0。

没有 LLM 时退回**确定性启发式评分**，保证 CI 可跑；结果会在
`judged_by` 字段里标明是 llm 还是 heuristic，不会把启发式分冒充成模型分。
"""

from __future__ import annotations

import logging
from dataclasses import dataclass, field
from typing import Optional, Sequence

from ..core.llm import LLMClient, get_llm
from ..models.schemas import HarnessReport, NeedProfile, ProposalContent, RetrievalHit

logger = logging.getLogger(__name__)

DIMENSIONS = ("合规性", "完整性", "引用准确性", "需求匹配度")


@dataclass
class JudgeResult:
    scores: dict[str, float] = field(default_factory=dict)
    reasons: dict[str, str] = field(default_factory=dict)
    judged_by: str = "heuristic"

    @property
    def average(self) -> float:
        return sum(self.scores.values()) / len(self.scores) if self.scores else 0.0

    def to_dict(self) -> dict:
        return {
            "scores": {k: round(v, 2) for k, v in self.scores.items()},
            "average": round(self.average, 2),
            "reasons": self.reasons,
            "judged_by": self.judged_by,
            "all_pass": all(v >= 4.0 for v in self.scores.values()) if self.scores else False,
        }


class AIJudge:
    def __init__(self, llm: Optional[LLMClient] = None) -> None:
        self.llm = llm if llm is not None else get_llm()

    def judge(
        self,
        proposal: ProposalContent,
        *,
        profile: Optional[NeedProfile] = None,
        harness_report: Optional[HarnessReport] = None,
        product_hits: Sequence[RetrievalHit] = (),
        case_hits: Sequence[RetrievalHit] = (),
        use_llm: bool = True,
    ) -> JudgeResult:
        heuristic = self._heuristic(proposal, profile, harness_report)
        if not use_llm or not self.llm.available:
            return heuristic
        try:
            return self._llm_judge(proposal, profile, product_hits, case_hits)
        except Exception as exc:  # noqa: BLE001 —— 任何失败都退回启发式评分
            logger.warning("AI Judge 调用失败，使用启发式评分：%s", exc)
            return heuristic

    # -- 启发式 -----------------------------------------------------------
    def _heuristic(
        self,
        p: ProposalContent,
        profile: Optional[NeedProfile],
        harness: Optional[HarnessReport],
    ) -> JudgeResult:
        res = JudgeResult(judged_by="heuristic")

        # 合规性：直接读 Harness 结果——两者本就该交叉验证
        if harness is None:
            res.scores["合规性"] = 4.0
            res.reasons["合规性"] = "未提供 Harness 报告，按默认合规计"
        else:
            res.scores["合规性"] = max(0.0, 5.0 - 2.0 * harness.blocked)
            res.reasons["合规性"] = f"Harness 拦截 {harness.blocked} 项、自动修复 {harness.auto_fixed} 项"

        # 完整性：六段式齐全度
        present = [
            bool(p.cover.title and p.cover.customer_name),
            bool(p.need_understanding.industry or p.need_understanding.scenario),
            bool(p.product_config.model),
            bool(p.case_reference.case),
            bool(p.value_summary),
            bool(p.next_steps),
        ]
        res.scores["完整性"] = 5.0 * sum(present) / len(present)
        res.reasons["完整性"] = f"六段式齐全 {sum(present)}/6"

        # 引用准确性：带 source 的比例
        cited = sum(1 for x in p.product_config.params if x.source.strip())
        total = len(p.product_config.params)
        ratio = cited / total if total else 0.0
        if p.case_reference.effect:
            total += 1
            ratio = (cited + bool(p.case_reference.source.strip())) / total
        res.scores["引用准确性"] = 5.0 * ratio if total else 3.0
        res.reasons["引用准确性"] = f"{cited}/{total} 项带来源标注"

        # 需求匹配度：推荐是否回应了客户关注点
        if profile is None:
            res.scores["需求匹配度"] = 3.5
            res.reasons["需求匹配度"] = "未提供需求画像"
        else:
            blob = " ".join(p.product_config.match_reason + p.value_summary)
            hit = sum(1 for c in profile.concerns if c and c[:3] in blob)
            scenario_hit = profile.scenario.value in (
                p.need_understanding.scenario + p.cover.title
            )
            base = 3.0 + (1.0 if scenario_hit else 0.0)
            if profile.concerns:
                base += 1.0 * hit / len(profile.concerns)
            res.scores["需求匹配度"] = min(5.0, base)
            res.reasons["需求匹配度"] = (
                f"命中 {hit}/{len(profile.concerns)} 个关注点，场景{'匹配' if scenario_hit else '未体现'}"
            )
        return res

    # -- LLM -------------------------------------------------------------
    def _llm_judge(
        self,
        p: ProposalContent,
        profile: Optional[NeedProfile],
        product_hits: Sequence[RetrievalHit],
        case_hits: Sequence[RetrievalHit],
    ) -> JudgeResult:
        kb_excerpt = "\n".join(
            f"[{h.source}] {h.content[:400]}" for h in [*product_hits[:3], *case_hits[:2]]
        )
        system = (
            "你是严格的方案质量评审员。你只依据给定的知识库摘录判断方案内容是否属实，"
            "不使用任何外部知识。评分保守，有疑问就扣分。"
        )
        user = (
            f"### 客户需求画像\n{profile.model_dump_json(indent=2) if profile else '（未提供）'}\n\n"
            f"### 知识库摘录（唯一事实源）\n{kb_excerpt or '（未提供）'}\n\n"
            f"### 待评方案\n{p.model_dump_json(indent=2)}\n\n"
            "### 任务\n"
            "按四个维度各打 0-5 分（可用小数），只输出 JSON：\n"
            "{\n"
            '  "合规性": {"score": 0-5, "reason": "有无价格/折扣/交期承诺、串客户、竞品贬损、绝对化用语"},\n'
            '  "完整性": {"score": 0-5, "reason": "六段式是否齐全、关键字段是否非空"},\n'
            '  "引用准确性": {"score": 0-5, "reason": "引用来源是否真实存在、引用内容是否与来源一致"},\n'
            '  "需求匹配度": {"score": 0-5, "reason": "推荐产品/案例是否对应该客户需求"}\n'
            "}"
        )
        data = self.llm.chat_json(system, user, max_tokens=900)

        res = JudgeResult(judged_by=f"llm:{self.llm.model}")
        for dim in DIMENSIONS:
            entry = data.get(dim) or {}
            if isinstance(entry, dict):
                raw = entry.get("score", 0)
                reason = str(entry.get("reason", ""))
            else:
                raw, reason = entry, ""
            try:
                res.scores[dim] = max(0.0, min(5.0, float(raw)))
            except (TypeError, ValueError):
                res.scores[dim] = 0.0
            res.reasons[dim] = reason
        return res
