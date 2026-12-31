"""PPTEval 三维评测（spec 第 9 章 / F-22）。

Content 40% + Design 30% + Coherence 30%，总分 < 3.5 标记「需人工复核」。

三个维度的判据来源刻意不同，避免"自己判自己"：

  Content   —— 与知识库交叉校验（复用 Harness 的事实源），可选叠加 LLM-as-Judge
  Design    —— **代码层几何检查**，来自渲染时算出的 DesignIssue，不靠视觉模型
  Coherence —— 结构完整性（六段式 + 功能页）为主，术语一致性为辅

Design 走代码层是有意的：布局问题（溢出/越界）在 python-pptx 里是可计算的，
让视觉模型去"看"既慢又不稳定。视觉模型留给抽检，不进主链路。
"""

from __future__ import annotations

import re
from dataclasses import dataclass, field
from typing import Optional, Sequence

from ..agents.ppt_renderer import DesignIssue, RenderResult
from ..models.schemas import EvalReport, ProposalContent, RetrievalHit

# 六段式章节，Coherence 的结构完整性以此为准
SIX_SECTIONS = (
    "cover", "need_understanding", "product_config",
    "case_reference", "value_summary", "next_steps",
)

# 中文缺陷描述 → DesignIssue 类型（供《PPTEval评测用例.md》那种"只声明缺陷"的样本使用）
_DEFECT_MAP: list[tuple[str, str]] = [
    ("溢出", "overflow"),
    ("错位", "overlap"),
    ("重叠", "overlap"),
    ("越界", "out_of_bounds"),
    ("缺失", "empty"),
]

SEVERE_KINDS = {"overflow", "overlap", "out_of_bounds"}

# 严重版式问题每项扣 2.0 分：两处严重缺陷（如溢出 + 错位）就把 Design 打到 1.0，
# 足以把总分拉到复核线以下——版面读不了的方案，内容再好也不能直接发客户。
SEVERE_PENALTY = 2.0
MINOR_PENALTY = 0.5

# Content / Coherence 的「达标上限」。
# 评测用例把一份完全合格的方案标为 4.5 分而非满分——5.0 留给超出要求的情况
# （Content：价值总结用上了痛点库的量化数据；Coherence：多方案对比页等）。
# 这里沿用同一套标尺，避免"人人满分"导致评分失去区分度。
MEETS_REQUIREMENT_CAP = 4.5


@dataclass
class DimensionScore:
    score: float
    sub_scores: dict[str, float] = field(default_factory=dict)
    notes: list[str] = field(default_factory=list)


class PPTEvaluator:
    def __init__(self, review_threshold: float = 3.5) -> None:
        self.review_threshold = review_threshold

    # ==================================================================
    def evaluate(
        self,
        proposal: ProposalContent,
        *,
        render_result: Optional[RenderResult] = None,
        product_hits: Sequence[RetrievalHit] = (),
        case_hits: Sequence[RetrievalHit] = (),
        declared_defects: Sequence[str] = (),
    ) -> EvalReport:
        """三维评分。

        declared_defects 是给「只声明缺陷、没有真实 PPT」的评测样本用的
        （见《PPTEval评测用例.md》EVAL-03）。生产链路走 render_result。
        """
        content = self._score_content(proposal, product_hits, case_hits)
        design = self._score_design(render_result, declared_defects)
        coherence = self._score_coherence(proposal, render_result)

        total = round(content.score * 0.4 + design.score * 0.3 + coherence.score * 0.3, 2)
        action = "review" if total < self.review_threshold else "pass"

        return EvalReport(
            content=round(content.score, 2),
            design=round(design.score, 2),
            coherence=round(coherence.score, 2),
            total=total,
            action=action,
            details={
                "weights": {"content": 0.4, "design": 0.3, "coherence": 0.3},
                "review_threshold": self.review_threshold,
                "content": {"sub_scores": content.sub_scores, "notes": content.notes},
                "design": {"sub_scores": design.sub_scores, "notes": design.notes},
                "coherence": {"sub_scores": coherence.sub_scores, "notes": coherence.notes},
                "conclusion": (
                    "需人工复核（总分低于阈值）" if action == "review" else "正常交付"
                ),
            },
        )

    # ==================================================================
    # Content：与知识库交叉校验
    # ==================================================================
    def _score_content(
        self,
        p: ProposalContent,
        product_hits: Sequence[RetrievalHit],
        case_hits: Sequence[RetrievalHit],
    ) -> DimensionScore:
        notes: list[str] = []
        product_kb = "\n".join(h.content for h in product_hits)
        case_kb = "\n".join(h.content for h in case_hits)

        # -- 子项 1：产品参数与知识库一致 --
        params = p.product_config.params
        if not params:
            param_score = 0.0
            notes.append("产品配置无任何参数")
        else:
            grounded = 0
            for param in params:
                has_source = bool(param.source.strip())
                in_kb = (not product_kb) or _value_grounded(param.v, product_kb)
                # 两项独立判定：缺来源和编造是两种不同的问题，一条参数可能同时占全。
                # 之前用 elif 串起来会让"既没来源又是编的"只报出前者，
                # 评测就看不见"编造"这个更严重的信号。
                if not in_kb:
                    notes.append(f"参数「{param.k}={param.v}」在产品库中找不到依据（疑似编造）")
                if not has_source:
                    notes.append(f"参数「{param.k}」缺来源标注")
                if has_source and in_kb:
                    grounded += 1
            param_score = 5.0 * grounded / len(params)

        # -- 子项 2：案例效果有来源且属实 --
        case = p.case_reference
        if not (case.case or case.effect):
            case_score = 0.0
            notes.append("缺少案例对标")
        elif not case.source.strip():
            case_score = 1.0
            notes.append("案例效果缺来源标注")
        elif case_kb and not _value_grounded(case.effect, case_kb):
            case_score = 0.5
            notes.append(f"案例效果「{case.effect[:30]}」在案例库中无对应数据（疑似编造）")
        else:
            case_score = 5.0

        if case_kb and case.effect and not _value_grounded(case.effect, case_kb) and not case.source.strip():
            # 既缺来源又编造：上面按"缺来源"给了 1.0，这里把编造也记进 notes
            notes.append(f"案例效果「{case.effect[:30]}」在案例库中无对应数据（疑似编造）")
            case_score = 0.0

        # -- 子项 3：需求理解完整且标注置信度 --
        n = p.need_understanding
        filled = sum(
            bool(v) for v in
            [n.industry, n.scenario, n.barcode_types, n.daily_volume,
             n.budget_range, n.decision_roles, n.concerns]
        )
        need_score = 5.0 * filled / 7
        if not n.confidence:
            need_score *= 0.7
            notes.append("需求理解未标注置信度")
        if filled == 0:
            notes.append("缺少客户需求理解章节")

        # -- 子项 4：封面完整 --
        cover_fields = [p.cover.title, p.cover.customer_name, p.cover.sales, p.cover.date]
        cover_score = 5.0 * sum(bool(str(f).strip()) for f in cover_fields) / 4
        if cover_score < 5.0:
            notes.append("封面字段不完整（客户名/标题/销售/日期）")

        sub = {
            "产品参数有据": round(param_score, 2),
            "案例效果有据": round(case_score, 2),
            "需求理解准确": round(need_score, 2),
            "封面完整": round(cover_score, 2),
        }
        mean = sum(sub.values()) / len(sub)
        # 超出「达标」的 0.5 分只给用上了痛点库量化数据的方案——
        # 把价值说成钱和工时，才算真正的优秀方案（F-13 的立意）
        excellent = bool(p.pain_quantification) and all(q.source for q in p.pain_quantification)
        score = mean if excellent else min(mean, MEETS_REQUIREMENT_CAP)
        if not excellent and mean > MEETS_REQUIREMENT_CAP:
            notes.append("方案未引用行业痛点库的量化数据，价值论证可进一步加强")
        return DimensionScore(score=score, sub_scores=sub, notes=notes)

    # ==================================================================
    # Design：代码层几何检查
    # ==================================================================
    def _score_design(
        self,
        render_result: Optional[RenderResult],
        declared_defects: Sequence[str],
    ) -> DimensionScore:
        issues: list[DesignIssue] = list(render_result.design_issues) if render_result else []
        issues.extend(_defects_to_issues(declared_defects))

        severe = [i for i in issues if i.kind in SEVERE_KINDS]
        minor = [i for i in issues if i.kind not in SEVERE_KINDS]

        score = max(0.0, 5.0 - SEVERE_PENALTY * len(severe) - MINOR_PENALTY * len(minor))

        notes = [f"{i.kind}@第{i.slide_index + 1}页 {i.element}：{i.detail}" for i in issues[:8]]
        if not issues:
            notes.append("版式检查通过：无溢出、无越界、无空白页")

        return DimensionScore(
            score=score,
            sub_scores={
                "布局合规": round(max(0.0, 5.0 - SEVERE_PENALTY * len(severe)), 2),
                "无溢出": 5.0 if not any(i.kind == "overflow" for i in issues) else 1.5,
                "无重叠错位": 5.0 if not any(i.kind == "overlap" for i in issues) else 1.5,
            },
            notes=notes,
        )

    # ==================================================================
    # Coherence：结构与术语
    # ==================================================================
    def _score_coherence(
        self, p: ProposalContent, render_result: Optional[RenderResult]
    ) -> DimensionScore:
        notes: list[str] = []

        present = {
            "cover": bool(p.cover.title or p.cover.customer_name),
            "need_understanding": bool(
                p.need_understanding.industry or p.need_understanding.scenario
                or p.need_understanding.concerns
            ),
            "product_config": bool(p.product_config.model or p.product_config.params),
            "case_reference": bool(p.case_reference.case or p.case_reference.effect),
            "value_summary": bool(p.value_summary or p.pain_quantification),
            "next_steps": bool(p.next_steps),
        }
        missing = [k for k, v in present.items() if not v]
        structure = 5.0 * sum(present.values()) / len(SIX_SECTIONS)
        if missing:
            notes.append(f"六段式缺失章节：{'、'.join(missing)}")

        # 功能页（封面/目录/章节过渡/结尾）
        if render_result is not None:
            has_pages = render_result.slide_count >= len(SIX_SECTIONS)
            functional = 5.0 if has_pages else 5.0 * render_result.slide_count / 11
            if not has_pages:
                notes.append(f"页面数偏少（{render_result.slide_count} 页），功能页可能缺失")
        else:
            functional = structure  # 未渲染时以结构分代替，不凭空给分

        # 术语一致性：同一概念不要一会儿「追溯码」一会儿「溯源码」
        term_score, term_note = _term_consistency(p)
        if term_note:
            notes.append(term_note)

        sub = {
            "六段式结构完整": round(structure, 2),
            "功能页齐全": round(functional, 2),
            "术语前后一致": round(term_score, 2),
        }
        mean = structure * 0.5 + functional * 0.3 + term_score * 0.2
        # 同 Content：满分留给"超出达标"，这里的超出条件是既无缺失章节、
        # 又有多方案对比等增强页（F-23），当前实现尚未产出，故一律封顶。
        score = min(mean, MEETS_REQUIREMENT_CAP)
        return DimensionScore(score=score, sub_scores=sub, notes=notes)


# --------------------------------------------------------------------------
# 辅助
# --------------------------------------------------------------------------

def _value_grounded(value: str, kb_text: str) -> bool:
    """文本中的每个数字都能在知识库里找到，才算有据。

    没有数字的描述性文本（"支持"、"USB / 网口"）一律放行——
    Content 维度盯的是"编造数据"，不是措辞。
    """
    if not value or not kb_text:
        return True
    numbers = re.findall(r"\d+(?:\.\d+)?", value)
    if not numbers:
        return True
    return all(re.search(rf"(?<!\d){re.escape(n)}(?!\d)", kb_text) for n in numbers)


def _defects_to_issues(defects: Sequence[str]) -> list[DesignIssue]:
    out: list[DesignIssue] = []
    for d in defects:
        kind = next((k for keyword, k in _DEFECT_MAP if keyword in d), "")
        if kind:
            out.append(DesignIssue(slide_index=0, kind=kind, element="declared", detail=d))
    return out


_TERM_GROUPS: list[tuple[str, ...]] = [
    ("追溯码", "溯源码", "追溯二维码"),
    ("整托批量识别", "整托扫描", "批量面扫"),
    ("多标签复核", "双标签复核", "标签比对"),
]


def _term_consistency(p: ProposalContent) -> tuple[float, str]:
    blob = " ".join(
        [
            p.cover.title, p.need_understanding.scenario,
            p.product_config.model, *p.product_config.match_reason,
            p.case_reference.case, p.case_reference.match_reason,
            *p.value_summary, *p.next_steps,
        ]
    )
    for group in _TERM_GROUPS:
        used = [t for t in group if t in blob]
        if len(used) > 1:
            return 3.0, f"术语不一致：{'、'.join(used)} 混用，建议统一为「{group[0]}」"
    return 5.0, ""
