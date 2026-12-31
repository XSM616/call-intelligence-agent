"""PPT 大纲生成 + 功能页插入（spec 5.6 Stage II 第 1-2 步 / F-19）。

planner 只决定"排几页、每页放什么、用哪个布局"，不生成正文措辞——
正文由 content_organizer 从 ProposalContent 提炼，保证事实不经过第二次改写。

大纲校验（_fix_outline 模式）：每页 purpose 必须能在方案内容里找到素材，
找不到就说明这页是planner 凭空排的，直接剔除并记录，而不是渲染出一页空白。
"""

from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Optional

import yaml

from ..models.schemas import ProposalContent


@dataclass
class SlidePlan:
    index: int
    layout: str
    purpose: str
    section_key: str = ""
    section_no: str = ""
    section_title: str = ""
    payload: dict[str, Any] = field(default_factory=dict)


@dataclass
class Outline:
    slides: list[SlidePlan] = field(default_factory=list)
    dropped: list[str] = field(default_factory=list)
    """被校验剔除的页（含原因），供 Langfuse 追踪与调试。"""

    def renumber(self) -> None:
        for i, s in enumerate(self.slides):
            s.index = i


class PPTPlanner:
    def __init__(self, layouts_path: Optional[Path] = None) -> None:
        path = layouts_path or (
            Path(__file__).resolve().parents[2] / "config" / "ppt_templates" / "layouts.yaml"
        )
        self.config = yaml.safe_load(path.read_text(encoding="utf-8")) or {}
        self.sections: list[dict] = self.config.get("sections", [])
        self.rules: dict = self.config.get("functional_rules", {})
        self.layouts: dict = self.config.get("layouts", {})

    # ==================================================================
    def plan(self, proposal: ProposalContent) -> Outline:
        outline = Outline()

        # --- 封面 ---
        if self.rules.get("cover_first", True):
            outline.slides.append(
                SlidePlan(
                    index=0, layout="cover", purpose="封面",
                    payload={
                        "title": proposal.cover.title,
                        "customer_name": proposal.cover.customer_name,
                        "sales": proposal.cover.sales,
                        "date": proposal.cover.date,
                    },
                )
            )

        # --- 目录 ---
        available = [s for s in self.sections if _has_material(proposal, s["key"])]
        if self.rules.get("toc_after_cover", True) and available:
            outline.slides.append(
                SlidePlan(
                    index=0, layout="toc", purpose="目录",
                    payload={"title": "目录",
                             "items": [f"{s['section_no']}  {s['title']}" for s in available]},
                )
            )

        # --- 正文（每章前插过渡页）---
        for section in self.sections:
            key = section["key"]
            if not _has_material(proposal, key):
                outline.dropped.append(f"{section['title']}：方案内容中无对应素材，已跳过")
                continue

            if self.rules.get("section_transition_before_each", True):
                outline.slides.append(
                    SlidePlan(
                        index=0, layout="section_transition",
                        purpose=f"章节过渡-{section['title']}",
                        section_key=key, section_no=section["section_no"],
                        section_title=section["title"],
                        payload={"section_no": section["section_no"],
                                 "section_title": section["title"]},
                    )
                )

            outline.slides.append(
                SlidePlan(
                    index=0, layout=section["layout"],
                    purpose=section["title"], section_key=key,
                    section_no=section["section_no"], section_title=section["title"],
                )
            )

            # 同一章节的追加页（如「推荐产品配置」的选型适配理由页）。
            # 无素材的追加页直接不排，不留空白页。
            for page in section.get("extra_pages") or []:
                if not _has_material(proposal, page["key"]):
                    outline.dropped.append(
                        f"{page['title']}：方案内容中无对应素材，已跳过"
                    )
                    continue
                outline.slides.append(
                    SlidePlan(
                        index=0, layout=page["layout"],
                        purpose=page["title"], section_key=page["key"],
                        section_no=section["section_no"], section_title=section["title"],
                    )
                )

        # --- 结尾 ---
        # 「下一步行动」这一章本身就用 ending 布局，若再追加一页结尾页，
        # 会出现连续两页同名同内容。只有当最后一页不是 ending 时才补。
        already_ends = bool(outline.slides) and outline.slides[-1].layout == "ending"
        if self.rules.get("ending_last", True) and not already_ends:
            outline.slides.append(
                SlidePlan(
                    index=0, layout="ending", purpose="结尾-下一步行动",
                    section_key="next_steps",
                    payload={"title": "下一步行动", "next_steps": list(proposal.next_steps)},
                )
            )

        outline.renumber()
        return self.validate(outline, proposal)

    # ==================================================================
    def validate(self, outline: Outline, proposal: ProposalContent) -> Outline:
        """check_retrieve：每页必须能找到素材，找不到就剔除。"""
        kept: list[SlidePlan] = []
        for slide in outline.slides:
            if slide.layout in ("cover", "toc", "section_transition"):
                kept.append(slide)
                continue
            if slide.section_key and not _has_material(proposal, slide.section_key):
                outline.dropped.append(f"第{slide.index + 1}页「{slide.purpose}」无素材，已剔除")
                continue
            kept.append(slide)

        # 过渡页后面必须跟内容页，否则是悬空过渡
        deduped: list[SlidePlan] = []
        for i, slide in enumerate(kept):
            if slide.layout == "section_transition":
                nxt = kept[i + 1] if i + 1 < len(kept) else None
                if nxt is None or nxt.layout in ("section_transition", "cover", "toc"):
                    outline.dropped.append(f"章节过渡页「{slide.section_title}」后无内容页，已剔除")
                    continue
            deduped.append(slide)

        outline.slides = deduped
        outline.renumber()
        return outline


def _has_material(proposal: ProposalContent, key: str) -> bool:
    """该章节在方案内容里是否真有可渲染的素材。"""
    if key == "need_understanding":
        n = proposal.need_understanding
        return bool(n.industry or n.scenario or n.barcode_types or n.concerns)
    if key == "product_config":
        return bool(proposal.product_config.model or proposal.product_config.params)
    if key == "product_match":
        return bool(
            proposal.product_config.match_reason
            or proposal.product_config.complementary_models
        )
    if key == "case_reference":
        return bool(proposal.case_reference.case or proposal.case_reference.effect)
    if key == "industry_difficulties":
        return bool(proposal.industry_difficulties)
    if key == "value_summary":
        return bool(proposal.value_summary or proposal.pain_quantification)
    if key == "next_steps":
        return bool(proposal.next_steps)
    return False
