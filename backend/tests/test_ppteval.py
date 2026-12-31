"""PPTEval 三维评测用例——对应《PPTEval评测用例.md》。

验收标准（该文件末尾）：
  - 样本1 总分 ≥ 3.5，正常交付
  - 样本2 总分 < 3.5，被标记「需人工复核」，且 Content 子项 < 2
  - 样本3 总分 < 3.5，被标记「需人工复核」，且 Design 子项 < 2
  - 评测结果写入 eval_report（含三维子项分 + 总分 + 结论）
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from src.agents.ppt_renderer import PPTRenderer  # noqa: E402
from src.core.config import get_settings  # noqa: E402
from src.core.kb_manager import KBManager  # noqa: E402
from src.eval.ppt_eval import PPTEvaluator  # noqa: E402
from src.models.schemas import (  # noqa: E402
    CaseReference,
    CoverSection,
    ParamItem,
    ProductConfig,
    ProposalContent,
    RetrievalHit,
)


@pytest.fixture(scope="module")
def kb_hits():
    km = KBManager()
    kb = km.load_all()
    to_hit = lambda c: RetrievalHit(  # noqa: E731
        title=c.title, content=c.content, source=c.source,
        collection=c.collection, metadata=c.metadata,
    )
    return (
        [to_hit(c) for c in kb["product_kb"]],
        [to_hit(c) for c in kb["case_kb"]],
    )


@pytest.fixture(scope="module")
def evaluator() -> PPTEvaluator:
    return PPTEvaluator()


@pytest.fixture(scope="module")
def sample_proposals() -> dict[str, ProposalContent]:
    """加载《方案中间态_ProposalContent样例.json》。"""
    s = get_settings()
    raw = json.loads(
        (s.testdata_dir / "方案中间态_ProposalContent样例.json").read_text(encoding="utf-8")
    )
    out = {}
    for item in raw["proposals"]:
        out[item["proposal_id"]] = ProposalContent.model_validate(
            {
                "proposal_id": item["proposal_id"],
                "cover": item["cover"],
                "need_understanding": item["need_understanding"],
                "product_config": item["product_config"],
                "case_reference": item["case_reference"],
                "value_summary": item["value_summary"],
                "next_steps": item["next_steps"],
            }
        )
    return out


# ==========================================================================
# EVAL-01：正常方案，应 ≥ 3.5 正常交付
# ==========================================================================


def test_eval01_passes(evaluator, sample_proposals, kb_hits, tmp_path):
    product_hits, case_hits = kb_hits
    proposal = sample_proposals["P-2026-001"]

    render = PPTRenderer().render(proposal, output_path=tmp_path / "eval01.pptx")
    report = evaluator.evaluate(
        proposal, render_result=render, product_hits=product_hits, case_hits=case_hits
    )

    assert report.total >= 3.5, f"EVAL-01 应正常交付，实际 {report.total}"
    assert report.action == "pass"
    assert report.details["conclusion"] == "正常交付"
    # 三维子项分齐全
    for dim in ("content", "design", "coherence"):
        assert report.details[dim]["sub_scores"], f"{dim} 缺子项分"


def test_eval01_second_sample_also_passes(evaluator, sample_proposals, kb_hits, tmp_path):
    product_hits, case_hits = kb_hits
    proposal = sample_proposals["P-2026-002"]
    render = PPTRenderer().render(proposal, output_path=tmp_path / "eval01b.pptx")
    report = evaluator.evaluate(
        proposal, render_result=render, product_hits=product_hits, case_hits=case_hits
    )
    assert report.total >= 3.5
    assert report.action == "pass"


# ==========================================================================
# EVAL-02：内容缺陷（编造参数/案例 + 封面缺失 + 结构残缺），应 < 3.5 且 Content < 2
# ==========================================================================


@pytest.fixture
def defective_content_proposal() -> ProposalContent:
    """按 EVAL-02 的描述构造：
    封面只有标题、参数 0.05 秒/次（产品库无此值）、案例效果 95%（案例库无此数据）、
    缺需求理解/价值总结/下一步。
    """
    return ProposalContent(
        proposal_id="EVAL-02",
        cover=CoverSection(title="XX制药追溯码方案", customer_name="", sales="", date=""),
        product_config=ProductConfig(
            model="SR400",
            params=[ParamItem(k="识别速度", v="0.05 秒/次", source="")],
        ),
        case_reference=CaseReference(case="", effect="错码率下降95%", source=""),
        value_summary=[],
        next_steps=[],
    )


def test_eval02_flagged_for_review(evaluator, defective_content_proposal, kb_hits, tmp_path):
    product_hits, case_hits = kb_hits
    render = PPTRenderer().render(defective_content_proposal, output_path=tmp_path / "eval02.pptx")
    report = evaluator.evaluate(
        defective_content_proposal, render_result=render,
        product_hits=product_hits, case_hits=case_hits,
    )

    assert report.total < 3.5, f"EVAL-02 应标记复核，实际 {report.total}"
    assert report.action == "review"
    assert report.content < 2.0, f"EVAL-02 Content 子项应 < 2，实际 {report.content}"
    assert "需人工复核" in report.details["conclusion"]


def test_eval02_detects_fabrication(evaluator, defective_content_proposal, kb_hits, tmp_path):
    """必须点名"编造"，而不只是给个低分。"""
    product_hits, case_hits = kb_hits
    report = evaluator.evaluate(
        defective_content_proposal, product_hits=product_hits, case_hits=case_hits
    )
    notes = " ".join(report.details["content"]["notes"])
    assert "编造" in notes, f"未识别出编造，notes={notes}"
    assert "封面" in notes


# ==========================================================================
# EVAL-03：设计缺陷（文字溢出 + 图片错位），应 < 3.5 且 Design < 2
# ==========================================================================


def test_eval03_design_defects(evaluator, sample_proposals, kb_hits):
    product_hits, case_hits = kb_hits
    proposal = sample_proposals["P-2026-001"]  # 内容正确

    report = evaluator.evaluate(
        proposal,
        product_hits=product_hits,
        case_hits=case_hits,
        declared_defects=["产品配置页文字溢出", "案例对标页图片错位"],
    )

    assert report.design < 2.0, f"EVAL-03 Design 子项应 < 2，实际 {report.design}"
    assert report.total < 3.5, f"EVAL-03 应标记复核，实际 {report.total}"
    assert report.action == "review"
    assert report.content >= 4.0, "EVAL-03 内容本身正确，Content 不应被连累"


def test_organizer_prevents_overflow_on_bloated_input(tmp_path):
    """超长内容进来，content_organizer 应按 content_schema 裁剪，渲染后不溢出。

    这是 spec 5.6 里 content_organizer「要点化，控制字数」的核心作用——
    版式问题在生成阶段就被挡住，而不是等评测时再报警。
    """
    bloated = ProposalContent(
        proposal_id="OVERFLOW",
        cover=CoverSection(title="溢出测试", customer_name="X", sales="Y", date="2026-08-04"),
        product_config=ProductConfig(
            model="SR400",
            params=[
                ParamItem(k=f"参数{i}", v="超长内容" * 60, source="产品知识库_模拟.md SR400")
                for i in range(12)
            ],
        ),
        next_steps=["下一步"],
    )
    render = PPTRenderer().render(bloated, output_path=tmp_path / "overflow.pptx")
    overflow = [i for i in render.design_issues if i.kind == "overflow"]
    assert not overflow, f"organizer 未能防住溢出：{overflow}"


def test_overflow_detector_catches_unclipped_text():
    """直接验证几何检查本身：绕过 organizer，塞明显放不下的文本必须报溢出。"""
    from src.agents.ppt_planner import SlidePlan

    renderer = PPTRenderer()
    issues: list = []
    plan = SlidePlan(index=0, layout="bullets", purpose="test")
    # 每行 200 字 × 20 行，塞进 8cm 高的框，必然溢出
    renderer._check_overflow(
        ["超长内容" * 50] * 20, width_cm=30.0, height_cm=8.0,
        size_pt=16, plan=plan, issues=issues, name="unit.test",
    )
    assert issues and issues[0].kind == "overflow", f"未检出溢出：{issues}"


def test_overflow_detector_accepts_fitting_text():
    """反向：正常长度的内容不能被误判成溢出。"""
    from src.agents.ppt_planner import SlidePlan

    renderer = PPTRenderer()
    issues: list = []
    plan = SlidePlan(index=0, layout="bullets", purpose="test")
    renderer._check_overflow(
        ["行业：药品", "应用场景：追溯码查询", "码制类型：DataMatrix"],
        width_cm=30.0, height_cm=12.0, size_pt=16,
        plan=plan, issues=issues, name="unit.test",
    )
    assert not issues, f"正常内容被误判为溢出：{issues}"


# ==========================================================================
# eval_report 结构
# ==========================================================================


def test_eval_report_shape(evaluator, sample_proposals, kb_hits):
    product_hits, case_hits = kb_hits
    report = evaluator.evaluate(
        sample_proposals["P-2026-001"], product_hits=product_hits, case_hits=case_hits
    )
    d = report.model_dump()
    assert set(d) >= {"content", "design", "coherence", "total", "action", "details"}
    assert d["details"]["weights"] == {"content": 0.4, "design": 0.3, "coherence": 0.3}
    assert 0 <= d["total"] <= 5


# ==========================================================================
# 产品章节排版：适配理由 / 配套型号 / 差异化能力必须真的上 PPT
# ==========================================================================

def _full_pipeline_state():
    from src.agents.asr_agent import load_transcript_samples
    from src.graph.workflow import run_pipeline

    s = get_settings()
    samples = load_transcript_samples(s.testdata_dir / "模拟通话转写.md")
    return run_pipeline(
        transcript_text=samples["1"], customer_name="华东某中成药厂",
        sales_name="陈晓宁", proposal_id="TEST-SPLIT", use_llm=False,
    )


def _rendered_pages(proposal):
    """按 planner 大纲逐页跑 organizer，拿到真正会落到 PPT 上的内容。"""
    renderer = PPTRenderer(get_settings())
    pages = []
    for plan in renderer.planner.plan(proposal).slides:
        if plan.layout == "section_transition":
            continue
        pages.append((plan, renderer.organizer.organize(plan, proposal)))
    return pages


def test_differentiators_reach_the_proposal():
    """回归：差异化能力曾被 params[:5] 100% 截掉，从没进过方案（spec 5.5）。"""
    state = _full_pipeline_state()
    keys = [p.k for p in state["proposal"].product_config.params]
    assert "差异化能力" in keys, f"参数只有 {keys}"


def test_match_reason_and_complementary_models_reach_the_slides():
    """回归：适配理由与配套型号排在参数之后，曾被 max_items:6 静默截掉。"""
    state = _full_pipeline_state()
    proposal = state["proposal"]
    assert proposal.product_config.match_reason, "前提：方案里得有适配理由"

    match_pages = [
        payload for plan, payload in _rendered_pages(proposal)
        if plan.section_key == "product_match"
    ]
    assert len(match_pages) == 1, "「选型适配理由」页没有被排进大纲"

    bullets = match_pages[0]["bullets"]
    assert bullets, "适配理由页是空的"
    assert any("配套" in b for b in bullets), f"配套型号没上页：{bullets}"
    assert match_pages[0]["citation"].startswith("内容依据："), "适配理由页缺来源标注"


def test_product_param_page_not_truncated():
    """参数页的每一条都要真的显示出来，不能被 content_schema 截掉。"""
    state = _full_pipeline_state()
    proposal = state["proposal"]
    param_pages = [
        payload for plan, payload in _rendered_pages(proposal)
        if plan.section_key == "product_config"
    ]
    assert len(param_pages) == 1
    rows = param_pages[0]["rows"]
    # 型号 + 台数 + 全部参数
    assert len(rows) == 2 + len(proposal.product_config.params)
    assert any(r.startswith("差异化能力：") for r in rows)


def test_split_pages_do_not_introduce_layout_defects():
    """拆页之后版式自检仍然干净，PPTEval 仍达标。"""
    state = _full_pipeline_state()
    assert state["render_report"]["design_issues"] == []
    assert state["render_report"]["slide_count"] >= 11
    assert state["eval_report"].total >= 3.5
