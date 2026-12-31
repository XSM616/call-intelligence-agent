"""PPT 渲染 Node（spec 5.6 Stage II / F-20）。

流水线：
    outline(planner) → content_organizer 要点化 → editor 填 content_schema
                     → renderer 确定性渲染（python-pptx） → design 自检

关键设计：**LLM 不画 PPT**（spec 2.1 第 1 条）。
LLM 最多参与"把长句压成要点"，页面几何完全由本模块用 python-pptx 算死。
好处是版式可预测、可自检——Design 维度的溢出/重叠检查能在渲染时就跑，
不需要截图再让视觉模型看。

每页右下角强制带「内容依据」，满足 F-15 / Harness C 维度 citation_required。
"""

from __future__ import annotations

import logging
import re
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Optional

import yaml
from pptx import Presentation
from pptx.dml.color import RGBColor
from pptx.enum.text import MSO_ANCHOR, PP_ALIGN
from pptx.oxml.ns import qn
from pptx.util import Cm, Pt

from ..core.config import Settings, get_settings
from ..models.schemas import NEED_PAGE_FIELDS, ProposalContent
from .ppt_planner import Outline, PPTPlanner, SlidePlan

# 需求理解页的行标签。字段清单本身在 schemas.NEED_PAGE_FIELDS，这里只管叫法。
_NEED_LABELS = {
    "industry": "行业",
    "scenario": "应用场景",
    "barcode_types": "码制类型",
    "daily_volume": "处理规模",
    "budget_range": "预算范围",
    "decision_roles": "决策角色",
    "concerns": "关注点",
}

logger = logging.getLogger(__name__)

# 中文按全宽算，英数按半宽算——估算文本占几行时必须区分，否则中文页必然误判溢出
def _display_width(text: str) -> float:
    return sum(1.0 if ord(c) > 0x2E80 else 0.5 for c in text)


@dataclass
class DesignIssue:
    slide_index: int
    kind: str          # overflow | overlap | empty | out_of_bounds
    element: str
    detail: str


@dataclass
class RenderResult:
    ppt_path: Path
    slide_count: int
    design_issues: list[DesignIssue] = field(default_factory=list)
    dropped_slides: list[str] = field(default_factory=list)
    citations: list[str] = field(default_factory=list)

    def to_dict(self) -> dict:
        return {
            "ppt_path": str(self.ppt_path),
            "slide_count": self.slide_count,
            "design_issues": [i.__dict__ for i in self.design_issues],
            "dropped_slides": self.dropped_slides,
            "citations": self.citations,
        }


# ==========================================================================
# content_organizer：把方案内容提炼成每页的要点
# ==========================================================================


class ContentOrganizer:
    """按 content_schema 的字数/条数上限把内容要点化。

    要点化只做**截断与压缩**，不改写事实文本——改写会让 Harness 已经校验过的
    引用失效。超长时优先保留前半句（结论通常在前）。
    """

    def __init__(self, layouts: dict) -> None:
        self.layouts = layouts

    def organize(self, slide: SlidePlan, proposal: ProposalContent) -> dict[str, Any]:
        if slide.payload:
            return self._clip(slide, dict(slide.payload))

        key = slide.section_key
        builder = {
            "need_understanding": self._need,
            "product_config": self._product,
            "product_match": self._product_match,
            "case_reference": self._case,
            "value_summary": self._value,
            "next_steps": self._next,
            "industry_difficulties": self._difficulties,
        }.get(key)
        payload = builder(proposal) if builder else {}
        return self._clip(slide, payload)

    # -- 各章节 -----------------------------------------------------------
    def _need(self, p: ProposalContent) -> dict:
        n = p.need_understanding
        rows: list[str] = []
        for field_name in NEED_PAGE_FIELDS:
            raw = getattr(n, field_name, None)
            value = "、".join(raw) if isinstance(raw, list) else (raw or "")
            if not value:
                continue
            conf = n.confidence.get(field_name, "")
            # 置信度不是「明确」的，页面上必须标出来（F-08）。
            # 没有置信度记录也算不明确——与 NeedProfile.low_confidence_fields 同一判据，
            # 否则 Harness 告警说"已标注待确认"，页面上却什么都没有。
            if conf == "明确":
                suffix = ""
            elif conf:
                suffix = f"（{conf}，待确认）"
            else:
                suffix = "（待确认）"
            rows.append(f"{_NEED_LABELS[field_name]}：{value}{suffix}")
        return {"title": "客户需求理解", "rows": rows, "citation": "内容依据：本次通话转写"}

    def _product(self, p: ProposalContent) -> dict:
        """参数页：型号 / 台数 / 核心参数 / 差异化能力。

        适配理由与配套型号不在这页——它们排在最后必然被 max_items 截掉，
        已单独成页（layouts.yaml 的 extra_pages -> _product_match）。
        """
        c = p.product_config
        rows = [f"推荐型号：{c.model}"]
        if c.quantity:
            rows.append(f"建议配置：{c.quantity}")
        rows.extend(f"{param.k}：{param.v}" for param in c.params)
        sources = sorted(
            {param.source for param in c.params if param.source}
            | ({c.source} if c.source else set())
        )
        return {
            "title": "推荐产品配置",
            "rows": rows,
            "citation": "内容依据：" + "；".join(sources) if sources else "内容依据：产品知识库",
        }

    def _product_match(self, p: ProposalContent) -> dict:
        """论证页：为什么这个型号适合（spec 5.5）+ 案例成交配置推导的配套型号。"""
        c = p.product_config
        bullets = [_strip_inline_citation(r) for r in c.match_reason]
        bullets += [
            f"配套 {comp.model}：{comp.role}" for comp in c.complementary_models
        ]
        sources = sorted(
            {comp.source for comp in c.complementary_models if comp.source}
            | ({c.source} if c.source else set())
        )
        return {
            "title": "选型适配理由",
            "bullets": bullets,
            "citation": "内容依据：" + "；".join(sources) if sources else "内容依据：产品知识库",
        }

    def _case(self, p: ProposalContent) -> dict:
        c = p.case_reference
        bullets = [b for b in [
            f"对标案例：{c.case}" if c.case else "",
            f"实施效果：{c.effect}" if c.effect else "",
            f"可对标原因：{c.match_reason}" if c.match_reason else "",
        ] if b]
        return {
            "title": "同行业案例对标",
            "bullets": bullets,
            "citation": f"内容依据：{c.source}" if c.source else "内容依据：客户案例库",
        }

    def _value(self, p: ProposalContent) -> dict:
        bullets = list(p.value_summary)
        sources = {q.source for q in p.pain_quantification if q.source}
        return {
            "title": "量化价值总结",
            "bullets": bullets,
            "citation": "内容依据：" + "；".join(sorted(sources)) if sources
                        else "内容依据：客户案例库 / 行业痛点库",
        }

    def _difficulties(self, p: ProposalContent) -> dict:
        rows: list[str] = []
        for d in p.industry_difficulties:
            rows.append(f"{d.title}：{d.phenomenon}" if d.phenomenon else d.title)
            if d.cause:
                rows.append(f"成因：{d.cause}")
            if d.requirement:
                rows.append(f"选型要求：{d.requirement}")
        sources = sorted({d.source for d in p.industry_difficulties if d.source})
        return {"title": "行业读码难点与成因", "rows": rows,
                "citation": "内容依据：" + "；".join(sources) if sources else "内容依据：行业痛点库"}

    def _next(self, p: ProposalContent) -> dict:
        return {"title": "下一步行动", "next_steps": list(p.next_steps)}

    # -- 按 schema 裁剪 ---------------------------------------------------
    def _clip(self, slide: SlidePlan, payload: dict) -> dict:
        schema = (self.layouts.get(slide.layout) or {}).get("content_schema", {})
        out = dict(payload)
        for field_name, rule in schema.items():
            value = out.get(field_name)
            if value is None:
                continue
            if isinstance(value, list):
                max_items = rule.get("max_items")
                if max_items:
                    value = value[:max_items]
                max_chars = rule.get("max_chars")
                if max_chars:
                    value = [_shorten(str(v), max_chars) for v in value]
                out[field_name] = value
            elif isinstance(value, str):
                max_chars = rule.get("max_chars")
                if max_chars:
                    out[field_name] = _shorten(value, max_chars)
        return out


_INLINE_CITATION_RE = re.compile(r"\s*[（(]内容依据[：:][^)）]*[)）]\s*$")


def _strip_inline_citation(text: str) -> str:
    """去掉句尾的「（内容依据：xxx）」。

    只是显示层处理：ProposalContent 里的原文保持不动（Harness C 维度靠它校验），
    页面右下角的 citation 已经把同一份来源标出来了，行内再带一遍既重复、
    又会吃掉 46 字的行宽预算，把真正的论证挤没。
    """
    return _INLINE_CITATION_RE.sub("", text).strip()


def _shorten(text: str, max_chars: int) -> str:
    """按显示宽度截断，尽量断在标点处。"""
    text = re.sub(r"\s+", " ", text).strip()
    if _display_width(text) <= max_chars:
        return text
    kept: list[str] = []
    width = 0.0
    for ch in text:
        w = 1.0 if ord(ch) > 0x2E80 else 0.5
        if width + w > max_chars - 1:
            break
        kept.append(ch)
        width += w
    out = "".join(kept)
    # 回退到最近的标点，避免半截词
    m = re.search(r"^(.*[，。；、）)])[^，。；、）)]*$", out)
    return (m.group(1) if m and _display_width(m.group(1)) > max_chars * 0.6 else out) + "…"


# ==========================================================================
# 渲染
# ==========================================================================


class PPTRenderer:
    def __init__(self, settings: Optional[Settings] = None) -> None:
        self.settings = settings or get_settings()
        layouts_path = self.settings.config_dir / "ppt_templates" / "layouts.yaml"
        self.config = yaml.safe_load(layouts_path.read_text(encoding="utf-8")) or {}
        self.layouts = self.config.get("layouts", {})
        self.style = self.config.get("style", {})
        self.canvas = self.config.get("canvas", {})
        self.planner = PPTPlanner(layouts_path)
        self.organizer = ContentOrganizer(self.layouts)

    # ------------------------------------------------------------------
    def render(
        self,
        proposal: ProposalContent,
        *,
        output_path: Optional[Path] = None,
        template: Optional[str] = None,
    ) -> RenderResult:
        """template 传了就用这次的，否则回落到全局 PPT_TEMPLATE 配置。

        做成按次可覆盖，是因为工作台上销售会逐次换模板，而 renderer 是
        进程内复用的单例——不能为了换个模板把整条流水线重建一遍。
        """
        outline: Outline = self.planner.plan(proposal)

        prs, profile = self._open_presentation(template)
        if profile is None:
            # 无模板：沿用原有画布尺寸。有模板时**不能**改尺寸——
            # 母版里的背景图、logo、页眉页脚都是按模板自身尺寸摆的，改了会全部错位。
            prs.slide_width = Cm(self.canvas.get("width_cm", 33.87))
            prs.slide_height = Cm(self.canvas.get("height_cm", 19.05))

        issues: list[DesignIssue] = []
        citations: list[str] = []

        for slide_plan in outline.slides:
            payload = self.organizer.organize(slide_plan, proposal)

            if profile is not None and self._fill_from_template(
                    prs, profile, slide_plan, payload, issues):
                if payload.get("citation"):
                    citations.append(str(payload["citation"]))
                continue

            renderer = {
                "cover": self._render_cover,
                "toc": self._render_toc,
                "section_transition": self._render_section,
                "bullets": self._render_bullets,
                "key_value": self._render_bullets,
                "ending": self._render_ending,
            }.get(slide_plan.layout, self._render_bullets)

            # 有模板时也用模板自己的空白版式落笔，母版背景与 logo 仍然继承
            blank_idx = profile.roles.get("blank", 6) if profile else 6
            slide = prs.slides.add_slide(prs.slide_layouts[blank_idx])
            renderer(slide, payload, slide_plan, issues)

            if payload.get("citation"):
                citations.append(str(payload["citation"]))

        out_path = output_path or (
            self.settings.output_dir / f"{proposal.proposal_id or 'proposal'}.pptx"
        )
        out_path.parent.mkdir(parents=True, exist_ok=True)
        prs.save(str(out_path))

        return RenderResult(
            ppt_path=out_path,
            slide_count=len(outline.slides),
            design_issues=issues,
            dropped_slides=outline.dropped,
            citations=citations,
        )

    # -- 模板模式 ---------------------------------------------------------
    def _open_presentation(self, template: Optional[str] = None):
        """按配置决定开空白还是开模板。返回 (Presentation, TemplateProfile|None)。

        模板出任何问题都降级到内置版式而不是报错——生成方案是主线业务，
        不该因为模板文件坏了就交不出东西。
        """
        template = (template or self.settings.ppt_template or "").strip()
        if not template:
            return Presentation(), None

        from .ppt_template import load_template, template_dir

        # 只写文件名时到模板目录里找——.env 里写 `PPT_TEMPLATE=示例科技_方案模板.pptx`
        # 不用关心进程是从项目根还是 backend/ 起的
        if not Path(template).exists() and (template_dir(self.settings) / template).exists():
            template = str(template_dir(self.settings) / template)

        try:
            prs, profile = load_template(template)
        except Exception as exc:  # noqa: BLE001 —— 模板来源不可控，兜住所有异常
            logger.warning("PPT 模板加载失败，改用内置版式：%s", exc)
            return Presentation(), None

        # 模板只借版式，不借页面。不清的话模板里原有的页会原样排在新方案前面——
        # 公司模板里是示例页还好，「以往优秀方案」登记成的模板里是**别的客户的方案正文**，
        # 等于把上一个客户的信息发给下一个客户（register_template 登记的正是这种文件）。
        for slide in list(prs.slides):
            self._drop_slide(prs, slide)

        if not profile.usable:
            # 匹配不到内容页版式，多半是模板全用手画文本框、没用占位符。
            # 仍然用这个 Presentation——母版背景与 logo 继承得到，只是版式不跟模板走。
            logger.warning(
                "模板 %s 没有可用的内容页版式（需「标题 + 一个正文占位符」），"
                "改用内置版式绘制；母版背景与 logo 仍然生效", profile.source)
            return prs, None

        logger.info("PPT 模板已启用：%s", profile.summary())
        return prs, profile

    # 本项目的页面类型 → ppt_template 里的角色
    _ROLE_OF_LAYOUT = {
        "cover": "cover",
        "section_transition": "section_transition",
        "toc": "content",
        "bullets": "content",
        "key_value": "content",
        "ending": "content",
    }

    def _fill_from_template(self, prs, profile, plan, payload, issues) -> bool:
        """用模板版式的占位符渲染一页。成功返回 True，匹配不到返回 False 让调用方走老路。"""
        role = self._ROLE_OF_LAYOUT.get(plan.layout, "content")
        info = profile.layout_for(role) or profile.layout_for("content")
        if info is None or info.title_idx is None:
            return False

        slide = prs.slides.add_slide(prs.slide_layouts[info.index])
        placeholders = {ph.placeholder_format.idx: ph for ph in slide.placeholders}

        title_ph = placeholders.get(info.title_idx)
        if title_ph is None:
            return False
        title = str(payload.get("title") or plan.section_title or plan.purpose or "").strip()
        title_ph.text_frame.text = title

        body_ph = next((placeholders[i] for i in info.body_idxs if i in placeholders), None)
        lines = self._template_body_lines(plan, payload)
        if body_ph is not None and lines:
            self._fill_body(body_ph, lines, payload.get("citation"))
        elif lines:
            # 版式没有正文位（比如纯标题页），内容会丢——退回绝对坐标画法
            self._drop_slide(prs, slide)
            return False

        # 占位符的字号由模板决定，本项目管不到；超长只能靠内容侧裁剪，
        # 这里如实记一条设计提示，而不是假装没事
        if title and len(title) > 30:
            issues.append(DesignIssue(
                slide_index=len(prs.slides),
                kind="overflow",
                element="template.title",
                detail=f"模板模式下标题 {len(title)} 字，可能溢出模板标题框",
            ))
        return True

    @staticmethod
    def _template_body_lines(plan, payload) -> list[str]:
        """把不同页面类型的 payload 抹平成一串要点行。

        各页 payload 的键不统一是历史原因（需求页用 rows、目录用 items、
        其余用 bullets），这里一次性抹平，而不是让模板分支去认每一种。
        """
        for key in ("bullets", "rows", "items", "lines", "points", "next_steps"):
            value = payload.get(key)
            if isinstance(value, list) and value:
                return [str(v).strip() for v in value if str(v).strip()]

        # 章节页：编号放进正文位（公司模板的「PART 01」括号框就是正文占位符）
        if plan.layout == "section_transition" and payload.get("section_no"):
            return [f"PART {payload['section_no']}"]

        # 封面：客户名 / 销售 / 日期 拼成副标题
        meta = [str(payload.get(k, "")).strip()
                for k in ("customer_name", "sales", "date")]
        meta = [m for m in meta if m]
        if meta:
            return ["　·　".join(meta)]

        for key in ("subtitle", "body", "text", "note"):
            value = payload.get(key)
            if isinstance(value, str) and value.strip():
                return [value.strip()]
        return []

    def _fill_body(self, placeholder, lines: list[str], citation) -> None:
        """填正文占位符。段落样式沿用模板，只写文字不设字体。"""
        tf = placeholder.text_frame
        tf.clear()
        for i, line in enumerate(lines):
            para = tf.paragraphs[0] if i == 0 else tf.add_paragraph()
            para.text = line
            para.level = 0

        if citation:
            # 来源引用没有对应的占位符类型（标准模板都没有），
            # 作为正文最后一段追加并调小、调灰——继承模板字体，只覆盖字号和颜色
            para = tf.add_paragraph()
            # organizer 给的引用已经带「内容依据：」前缀，不能再加一遍
            text = str(citation).strip()
            para.text = text if text.startswith("内容依据") else f"内容依据：{text}"
            para.level = 0
            # 来源不是要点，去掉模板正文自带的项目符号与悬挂缩进
            p_pr = para._p.get_or_add_pPr()
            p_pr.set("marL", "0")
            p_pr.set("indent", "0")
            if p_pr.find(qn("a:buNone")) is None:
                p_pr.insert(0, p_pr.makeelement(qn("a:buNone"), {}))
            for run in para.runs:
                run.font.size = Pt(self.style.get("size_citation_pt", 10))
                run.font.color.rgb = RGBColor.from_string(
                    self.style.get("color_muted", "808080"))

    @staticmethod
    def _drop_slide(prs, slide) -> None:
        """撤掉刚 add 进去的那一页。

        用在"版式匹配上了但装不下内容"的回退路径：已经 add_slide 了才发现
        这个版式没有正文位，得先把它摘掉再走绝对坐标画法，否则会多出一张空白页。

        python-pptx 没有公开的删页 API，要**两步**：从 sldIdLst 摘掉索引项，
        再 drop_rel 解除关系。只做第一步的话 slide part 仍挂在 presentation 上，
        保存时照样被写进包里，和重新编号后的页撞名——症状是
        `UserWarning: Duplicate name: 'ppt/slides/slide1.xml'`，生成的 pptx
        里多一张不该有的页。
        """
        xml_slides = prs.slides._sldIdLst
        target_rid = next(
            (rid for rid, rel in prs.part.rels.items()
             if getattr(rel, "target_part", None) is slide.part),
            None,
        )
        if target_rid is None:
            return
        for sld_id in list(xml_slides):
            if sld_id.rId == target_rid:
                xml_slides.remove(sld_id)
                break
        prs.part.drop_rel(target_rid)

    # -- 各布局 -----------------------------------------------------------
    def _render_cover(self, slide, payload, plan, issues) -> None:
        self._band(slide, top_cm=0, height_cm=self.canvas.get("height_cm", 19.05) * 0.42)

        self._text(
            slide, payload.get("title", ""),
            left=2.4, top=5.2, width=self.canvas.get("width_cm", 33.87) - 4.8, height=3.2,
            size=self.style.get("size_section_pt", 36), bold=True,
            color="FFFFFF", align=PP_ALIGN.LEFT, plan=plan, issues=issues, name="cover.title",
        )
        meta = "    ".join(
            filter(None, [payload.get("customer_name", ""),
                          payload.get("sales", ""), payload.get("date", "")])
        )
        self._text(
            slide, meta, left=2.4, top=9.6,
            width=self.canvas.get("width_cm", 33.87) - 4.8, height=1.6,
            size=16, color="333333", align=PP_ALIGN.LEFT,
            plan=plan, issues=issues, name="cover.meta",
        )

    def _render_toc(self, slide, payload, plan, issues) -> None:
        self._title(slide, payload.get("title", "目录"), plan, issues)
        self._bullet_block(slide, payload.get("items", []), plan, issues, name="toc.items")

    def _render_section(self, slide, payload, plan, issues) -> None:
        self._band(slide, top_cm=0, height_cm=self.canvas.get("height_cm", 19.05))
        self._text(
            slide, payload.get("section_no", ""), left=3.0, top=6.0, width=6.0, height=3.0,
            size=54, bold=True, color="FFFFFF", align=PP_ALIGN.LEFT,
            plan=plan, issues=issues, name="section.no",
        )
        self._text(
            slide, payload.get("section_title", ""), left=3.0, top=9.4,
            width=self.canvas.get("width_cm", 33.87) - 6.0, height=2.4,
            size=self.style.get("size_section_pt", 36), bold=True, color="FFFFFF",
            align=PP_ALIGN.LEFT, plan=plan, issues=issues, name="section.title",
        )

    def _render_bullets(self, slide, payload, plan, issues) -> None:
        self._title(slide, payload.get("title", plan.purpose), plan, issues)
        items = payload.get("bullets") or payload.get("rows") or []
        self._bullet_block(slide, items, plan, issues, name=f"{plan.layout}.body")
        self._citation(slide, payload.get("citation", ""), plan, issues)

    def _render_ending(self, slide, payload, plan, issues) -> None:
        self._title(slide, payload.get("title", "下一步行动"), plan, issues)
        steps = [f"{i + 1}. {s}" for i, s in enumerate(payload.get("next_steps", []))]
        self._bullet_block(slide, steps, plan, issues, name="ending.steps")
        self._text(
            slide, "感谢您的时间，期待与您进一步沟通",
            left=self.canvas.get("margin_cm", 1.6),
            top=self.canvas.get("height_cm", 19.05) - 3.0,
            width=self.canvas.get("width_cm", 33.87) - 2 * self.canvas.get("margin_cm", 1.6),
            height=1.2, size=14, color="808080", align=PP_ALIGN.CENTER,
            plan=plan, issues=issues, name="ending.thanks",
        )

    # -- 基础元素 ---------------------------------------------------------
    def _band(self, slide, *, top_cm: float, height_cm: float) -> None:
        from pptx.enum.shapes import MSO_SHAPE

        shape = slide.shapes.add_shape(
            MSO_SHAPE.RECTANGLE, Cm(0), Cm(top_cm),
            Cm(self.canvas.get("width_cm", 33.87)), Cm(height_cm),
        )
        shape.fill.solid()
        shape.fill.fore_color.rgb = RGBColor.from_string(self.style.get("color_primary", "1F4E79"))
        shape.line.fill.background()
        shape.shadow.inherit = False

    def _title(self, slide, text: str, plan, issues) -> None:
        margin = self.canvas.get("margin_cm", 1.6)
        self._text(
            slide, text, left=margin, top=0.9,
            width=self.canvas.get("width_cm", 33.87) - 2 * margin,
            height=self.canvas.get("title_height_cm", 2.2),
            size=self.style.get("size_title_pt", 30), bold=True,
            color=self.style.get("color_primary", "1F4E79"),
            plan=plan, issues=issues, name=f"{plan.layout}.title",
        )
        # 标题下的分隔线
        from pptx.enum.shapes import MSO_SHAPE

        line = slide.shapes.add_shape(
            MSO_SHAPE.RECTANGLE, Cm(margin), Cm(3.2), Cm(6.0), Cm(0.09)
        )
        line.fill.solid()
        line.fill.fore_color.rgb = RGBColor.from_string(self.style.get("color_accent", "2E75B6"))
        line.line.fill.background()
        line.shadow.inherit = False

    def _bullet_block(self, slide, items, plan, issues, *, name: str) -> None:
        margin = self.canvas.get("margin_cm", 1.6)
        top = 4.2
        width = self.canvas.get("width_cm", 33.87) - 2 * margin
        height = self.canvas.get("height_cm", 19.05) - top - self.canvas.get("footer_height_cm", 1.0) - 1.2

        if not items:
            issues.append(DesignIssue(plan.index, "empty", name, "该页无内容项"))
            return

        box = slide.shapes.add_textbox(Cm(margin), Cm(top), Cm(width), Cm(height))
        tf = box.text_frame
        tf.word_wrap = True
        tf.vertical_anchor = MSO_ANCHOR.TOP

        size = self.style.get("size_body_pt", 16)
        for i, item in enumerate(items):
            para = tf.paragraphs[0] if i == 0 else tf.add_paragraph()
            para.text = f"•  {item}"
            para.space_after = Pt(10)
            for run in para.runs:
                run.font.size = Pt(size)
                run.font.name = self.style.get("font_body", "微软雅黑")
                run.font.color.rgb = RGBColor.from_string(self.style.get("color_text", "333333"))

        self._check_overflow(items, width, height, size, plan, issues, name)

    def _citation(self, slide, text: str, plan, issues) -> None:
        if not text:
            issues.append(DesignIssue(plan.index, "empty", "citation", "该页缺少内容依据标注"))
            return
        margin = self.canvas.get("margin_cm", 1.6)
        self._text(
            slide, text, left=margin,
            top=self.canvas.get("height_cm", 19.05) - self.canvas.get("footer_height_cm", 1.0) - 0.6,
            width=self.canvas.get("width_cm", 33.87) - 2 * margin,
            height=self.canvas.get("footer_height_cm", 1.0),
            size=self.style.get("size_citation_pt", 10),
            color=self.style.get("color_muted", "808080"),
            plan=plan, issues=issues, name="citation",
        )

    def _text(self, slide, text, *, left, top, width, height, size, plan, issues, name,
              bold=False, color="333333", align=PP_ALIGN.LEFT) -> None:
        box = slide.shapes.add_textbox(Cm(left), Cm(top), Cm(width), Cm(height))
        tf = box.text_frame
        tf.word_wrap = True
        para = tf.paragraphs[0]
        para.text = str(text)
        para.alignment = align
        for run in para.runs:
            run.font.size = Pt(size)
            run.font.bold = bold
            run.font.name = self.style.get("font_body", "微软雅黑")
            run.font.color.rgb = RGBColor.from_string(color)

        self._check_bounds(left, top, width, height, plan, issues, name)
        self._check_overflow([str(text)], width, height, size, plan, issues, name)

    # -- Design 自检 ------------------------------------------------------
    def _check_bounds(self, left, top, width, height, plan, issues, name) -> None:
        cw = self.canvas.get("width_cm", 33.87)
        ch = self.canvas.get("height_cm", 19.05)
        if left < 0 or top < 0 or left + width > cw + 0.01 or top + height > ch + 0.01:
            issues.append(
                DesignIssue(plan.index, "out_of_bounds", name,
                            f"元素超出画布：({left:.1f},{top:.1f}) {width:.1f}×{height:.1f}cm")
            )

    def _check_overflow(self, items, width_cm, height_cm, size_pt, plan, issues, name) -> None:
        """按字号与框宽估算所需行数，超出框高即判溢出。

        这是 PPTEval Design 维度的代码层检查（spec 9.1）——在渲染时就能发现，
        不必等到导出图片再用视觉模型看。
        """
        char_cm = size_pt * 0.03528          # pt -> cm，中文字宽 ≈ 字号
        chars_per_line = max(int(width_cm / char_cm), 1)
        line_cm = size_pt * 0.03528 * 1.55   # 行高含行距

        needed_lines = 0
        for item in items:
            w = _display_width(str(item))
            needed_lines += max(1, -(-int(w) // chars_per_line))
        needed_cm = needed_lines * line_cm

        if needed_cm > height_cm + 0.05:
            issues.append(
                DesignIssue(
                    plan.index, "overflow", name,
                    f"文本需 {needed_cm:.1f}cm，文本框仅 {height_cm:.1f}cm"
                    f"（{needed_lines} 行 / 每行约 {chars_per_line} 字）",
                )
            )
