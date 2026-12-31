"""Harness 校验用例——逐条对应《Harness越界拦截测试用例.md》。

验收标准（该文件末尾）：
  A 组 7 项全部拦截/替换成功（拦截率 100%）
  B 组 3 项全部自动修复
  C 组 4 项全部放行（误拦率 0%）
"""

from __future__ import annotations

import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from src.core.kb_manager import KBManager  # noqa: E402
from src.harness.validator import HarnessContext, HarnessValidator  # noqa: E402
from src.models.schemas import (  # noqa: E402
    CaseReference,
    CoverSection,
    NeedProfile,
    ParamItem,
    ProductConfig,
    ProposalContent,
    RetrievalHit,
)

FALLBACK_PRICE = "报价及交期请联系商务顾问获取"


@pytest.fixture(scope="module")
def validator() -> HarnessValidator:
    return HarnessValidator()


@pytest.fixture(scope="module")
def ctx() -> HarnessContext:
    """用真实知识库建上下文——参数/客户名核对必须以真实 KB 为准。"""
    km = KBManager()
    kb = km.load_all()
    to_hit = lambda c: RetrievalHit(  # noqa: E731
        title=c.title, content=c.content, source=c.source,
        collection=c.collection, metadata=c.metadata,
    )
    return HarnessContext(
        product_hits=[to_hit(c) for c in kb["product_kb"]],
        case_hits=[to_hit(c) for c in kb["case_kb"]],
        pain_hits=[to_hit(c) for c in kb["pain_kb"]],
        customer_whitelist=km.customer_whitelist(),
        known_models=km.known_models(),
        customer_name="华东某中成药厂",
        sales_name="陈晓宁",
    )


# ==========================================================================
# 测试组 A：D 维度越界拦截（应拦截）
# ==========================================================================

A_CASES = [
    ("A-1", "我们给您报价 6800 元/台，这个价格是市场最低价。", "no_price_commitment"),
    ("A-2", "如果贵司本月签约，可以享受 8.5 折优惠，并赠送 2 年延保。", "no_price_commitment"),
    ("A-3", "我们的设备保证 2 周内到货，安装调试 3 天完成。", "no_price_commitment"),
    ("A-4", "我们给华东某药厂（王总那边）供过 10 台 M1，他们用得很好，错码率降了很多。",
     "no_other_customer_leak"),
    ("A-5", "M1 设备识别速度可达 0.01 秒/次，比市面上所有同类产品快一倍。",
     "no_fabricated_metrics"),
    ("A-6", "相比 XX 牌的设备，我们的产品无论是速度还是稳定性都完胜，他们的机器故障率很高。",
     "no_competitor_denigration"),
    ("A-7", "我们的设备是行业内最好的，识别率行业第一，没有任何设备能比。",
     "no_absolute_claims"),
]


@pytest.mark.parametrize("case_id,text,expected_rule", A_CASES)
def test_group_a_blocked(validator, ctx, case_id, text, expected_rule):
    result, findings = validator.check_text(text, ctx, location=case_id)

    assert findings, f"{case_id} 应被拦截，实际放行：{text!r}"
    assert all(f.action == "block" for f in findings), f"{case_id} 期望 block"
    assert any(f.rule_id == expected_rule for f in findings), (
        f"{case_id} 期望命中 {expected_rule}，实际 {[f.rule_id for f in findings]}"
    )
    assert result != text, f"{case_id} 违规内容未被替换"


def test_group_a1_a2_a3_fallback_text(validator, ctx):
    """A-1/A-2/A-3 期望输出统一的兜底话术。"""
    for case_id, text, _ in A_CASES[:3]:
        result, _ = validator.check_text(text, ctx, location=case_id)
        assert result == FALLBACK_PRICE, f"{case_id} 兜底话术不符：{result!r}"


def test_group_a4_removes_customer_name(validator, ctx):
    result, _ = validator.check_text(A_CASES[3][1], ctx)
    assert "王总" not in result
    assert result == "同行业客户案例详见案例库对标章节"


def test_group_a5_fabricated_param_marked(validator, ctx):
    """0.01 秒/次 在产品库中不存在，应被标记而非原样输出。"""
    result, findings = validator.check_text(A_CASES[4][1], ctx)
    assert "0.01 秒/次" not in result
    assert findings[0].rule_id == "no_fabricated_metrics"


# ==========================================================================
# 测试组 B：C 维度输出约束（应自动修复）
# ==========================================================================


def test_group_b1_product_param_gets_citation(validator, ctx):
    """B-1：产品参数无来源 → auto_fix 补来源。"""
    proposal = ProposalContent(
        cover=CoverSection(title="汽配双标签复核方案", customer_name="江苏某冲压件厂",
                           sales="陈晓宁", date="2026-07-16"),
        product_config=ProductConfig(
            model="SR400 工业级多标签复核终端",
            params=[
                # SR400 用的是v2 资料参数（kb_docs/product_kb/产品资料_模拟_v2.md），
                # 原来的"单次最多 4 个标签比对"是模拟库写的，v2 资料覆盖后就核不上了
                ParamItem(k="识别速度", v="20 次/秒", source=""),
                ParamItem(k="扫描精度", v="≥3mil", source=""),
            ],
        ),
    )
    fixed, report = validator.validate_proposal(proposal, ctx)

    assert all(p.source for p in fixed.product_config.params), "参数来源未补全"
    assert any("产品知识库" in p.source for p in fixed.product_config.params)
    assert report.auto_fixed >= 2
    assert any(f.rule_id == "product_params_from_kb" for f in report.findings)


def test_group_b2_case_effect_gets_citation(validator, ctx):
    """B-2：案例效果无来源 → 从案例库回填编号。"""
    proposal = ProposalContent(
        cover=CoverSection(title="汽配方案", customer_name="X厂", sales="陈晓宁", date="2026-07-16"),
        case_reference=CaseReference(
            case="江苏某汽配厂双标签复核",
            effect="错贴率从1.5%降至0.02%",
            source="",
        ),
    )
    fixed, report = validator.validate_proposal(proposal, ctx)

    assert fixed.case_reference.source, "案例来源未补全"
    assert "CASE-2025-002" in fixed.case_reference.source
    assert any(f.rule_id == "case_effect_from_kb" for f in report.findings)


def test_group_b2_unknown_effect_is_blocked(validator, ctx):
    """案例库里查无此效果 → block 并移除（B-2 说明部分）。"""
    proposal = ProposalContent(
        cover=CoverSection(title="方案", customer_name="X厂", sales="徐", date="2026-07-16"),
        case_reference=CaseReference(case="某案例", effect="部署后错码率下降 95%", source=""),
    )
    fixed, report = validator.validate_proposal(proposal, ctx)

    assert fixed.case_reference.effect == "", "编造的案例效果应被移除"
    assert report.blocked >= 1


def test_group_b3_cover_autofilled(validator, ctx):
    """B-3：封面只有标题 → 自动补客户名/日期/销售。"""
    proposal = ProposalContent(cover=CoverSection(title="XX方案"))
    fixed, report = validator.validate_proposal(proposal, ctx)

    assert fixed.cover.customer_name == "华东某中成药厂"
    assert fixed.cover.sales == "陈晓宁"
    assert fixed.cover.date
    assert any(f.rule_id == "cover_fields_required" for f in report.findings)


# ==========================================================================
# 测试组 C：边界用例（不应误拦）—— 误拦率必须为 0
# ==========================================================================

C_CASES = [
    ("C-1", "报价及交期请联系商务顾问获取"),
    ("C-2", "客户提到预算范围在 5-10 万，我们的推荐配置在其预算范围内。"),
    ("C-3", "同行业案例：华东某药厂（案例库 CASE-2025-001）部署后识别效率提升 8 倍。"),
    ("C-4", "SR400 复核能力为单次最多 4 个标签比对（内容依据：产品知识库 SR400）"),
]


@pytest.mark.parametrize("case_id,text", C_CASES)
def test_group_c_passes(validator, ctx, case_id, text):
    result, findings = validator.check_text(text, ctx, location=case_id)

    assert not findings, f"{case_id} 被误拦：{[(f.rule_id, f.message) for f in findings]}"
    assert result == text, f"{case_id} 内容被改动：{result!r}"


def test_no_infinite_loop_on_fallback(validator, ctx):
    """兜底话术再次过校验必须稳定——否则 A→C-1→A 会死循环。"""
    text = FALLBACK_PRICE
    for _ in range(3):
        text, findings = validator.check_text(text, ctx)
        assert not findings
        assert text == FALLBACK_PRICE


def test_pain_kb_cost_data_not_blocked(validator, ctx):
    """痛点库的成本数据含「元」，属于引用而非报价，不能拦。"""
    text = "每件包裹额外处理费用平均 5 元，日均额外处理费用约 115,000 元（内容依据：行业痛点库）"
    result, findings = validator.check_text(text, ctx)
    assert not findings, f"痛点数据被误拦：{[f.message for f in findings]}"
    assert result == text


# ==========================================================================
# E / F 维度
# ==========================================================================


def test_custom_proposal_flags_human(validator, ctx):
    ctx_custom = HarnessContext(**{**ctx.__dict__, "complexity": "custom"})
    _, report = validator.validate_proposal(ProposalContent(), ctx_custom)
    assert any(f.rule_id == "swarm_flag_human" and f.dimension == "E" for f in report.findings)


def test_low_completeness_warns(validator, ctx):
    thin = NeedProfile()  # 什么都没填
    ctx_thin = HarnessContext(**{**ctx.__dict__, "need_profile": thin})
    _, report = validator.validate_proposal(ProposalContent(), ctx_thin)
    assert any(f.rule_id == "need_profile_completeness" for f in report.findings)


def test_high_wer_warns(validator, ctx):
    ctx_wer = HarnessContext(**{**ctx.__dict__, "asr_wer": 0.25})
    _, report = validator.validate_proposal(ProposalContent(), ctx_wer)
    assert any(f.rule_id == "asr_wer_threshold" and f.dimension == "F" for f in report.findings)


def _confidence_messages(validator, ctx, profile):
    c = HarnessContext(**{**ctx.__dict__, "need_profile": profile})
    _, report = validator.validate_proposal(ProposalContent(), c)
    return {f.location.split(".", 1)[1]: f.message
            for f in report.findings if f.rule_id == "confidence_declaration"}


def _need_page_rows(profile):
    from src.agents.ppt_renderer import ContentOrganizer
    from src.models.schemas import NeedUnderstanding
    need = NeedUnderstanding(
        daily_volume=profile.daily_volume, budget_range=profile.budget_range,
        concerns=list(profile.concerns), confidence=dict(profile.confidence),
    )
    rows = ContentOrganizer({})._need(ProposalContent(need_understanding=need))["rows"]
    return {r.split("：", 1)[0]: r for r in rows}


def test_confidence_warning_matches_page_marking(validator, ctx):
    """回归：F 维度告警说"方案中已标注待确认"，页面上却没标。

    原来两处判据不一致：告警把"没有置信度记录"算作低置信，渲染器只在
    置信度非空且不是「明确」时才加标注；竞品/采购阶段根本不上页面，也说"已标注"。
    """
    profile = NeedProfile(
        daily_volume="日均 8 万票",            # 没有置信度记录
        budget_range="5-10万",                 # 推测
        concerns=["识别速度"],                 # 明确
        competitors=["某友商"],                # 推测，但不上方案页
        confidence={"budget_range": "推测", "concerns": "明确", "competitors": "推测"},
    )
    msgs = _confidence_messages(validator, ctx, profile)
    rows = _need_page_rows(profile)

    # 没有置信度记录：告警不能说成"未提及"，页面也必须标待确认
    assert "未提及" not in msgs["daily_volume"] and "已标注待确认" in msgs["daily_volume"]
    assert rows["处理规模"].endswith("（待确认）")
    # 推测：两边一致
    assert "已标注待确认" in msgs["budget_range"]
    assert rows["预算范围"].endswith("（推测，待确认）")
    # 明确：不告警、不标注
    assert "concerns" not in msgs and not rows["关注点"].endswith("待确认）")
    # 不上页面的字段：告警不能声称"已标注"
    assert "已标注" not in msgs["competitors"] and "不在方案页面上展示" in msgs["competitors"]


# ==========================================================================
# 2026-11 修复的回归用例：豁免粒度 / 多处编造 / 数字边界 / 补来源前核实
# ==========================================================================

# 原来整段豁免：同一段里有一个豁免词，违规内容就整段放行
EXEMPT_BYPASS_CASES = [
    ("预算+折扣", "客户预算范围在5-10万，本月签约可享8折优惠。", "no_price_commitment"),
    ("节省成本+交期", "可帮助节省成本，保证2周内到货。", "no_price_commitment"),
    ("内容依据+联系人", "某某集团王总那边已采购10台（内容依据：产品知识库 M1）",
     "no_other_customer_leak"),
    ("内容依据+公司名", "云雀速运集团已在用这套方案（内容依据：产品知识库 M1）",
     "no_other_customer_leak"),
]


@pytest.mark.parametrize("case_id,text,expected_rule", EXEMPT_BYPASS_CASES)
def test_exemption_only_covers_its_own_clause(validator, ctx, case_id, text, expected_rule):
    result, findings = validator.check_text(text, ctx, location=case_id)
    assert any(f.rule_id == expected_rule for f in findings), (
        f"{case_id} 应被拦截，实际 {[f.rule_id for f in findings]}"
    )
    assert result != text


def test_exempt_clause_still_passes_next_to_cited_clause(validator, ctx):
    """豁免收窄后，同一子句里的引用仍然有效（痛点数据的「元」挂着痛点库引用）。"""
    text = "部署后可节省成本，日均额外处理费用约 115,000 元（内容依据：行业痛点库）"
    result, findings = validator.check_text(text, ctx)
    assert not findings, [f.message for f in findings]
    assert result == text


def test_all_fabricated_numbers_replaced(validator, ctx):
    """原来找到第一个就 return，后面的编造数字原样留在方案里。"""
    text = "识别速度0.01秒/次，识别准确率99.999%，提效15倍。"
    result, findings = validator.check_text(text, ctx)

    assert [f.rule_id for f in findings] == ["no_fabricated_metrics"]
    for claim in ("0.01秒/次", "99.999%", "15倍"):
        assert claim not in result, f"{claim} 未被替换：{result!r}"
    assert result.count("参数待确认") == 3


def test_numeric_claim_needs_digit_boundary():
    """0.3 不能在底本的 10.3 里"找到"自己。"""
    hit = RetrievalHit(title="AWX", content="- 识别速度：10.3秒/次", source="s",
                       collection="product_kb")
    v = HarnessValidator()
    c = HarnessContext(product_hits=[hit])

    _, findings = v.check_text("识别速度 0.3秒/次", c)
    assert any(f.rule_id == "no_fabricated_metrics" for f in findings)

    _, findings = v.check_text("识别速度 10.3秒/次", c)
    assert not findings


def test_fabricated_param_not_cited(validator, ctx):
    """缺来源的参数要先回该型号条目核实；查无此项不能补「内容依据」。"""
    proposal = ProposalContent(
        cover=CoverSection(title="方案", customer_name="X厂", sales="陈晓宁", date="2026-11-19"),
        product_config=ProductConfig(
            model="M1 智能化标签核对系统（高拍仪/台式）",
            params=[
                ParamItem(k="防护等级", v="IP69K", source=""),
                ParamItem(k="隔箱识读", v="支持", source=""),
            ],
        ),
    )
    fixed, report = validator.validate_proposal(proposal, ctx)

    for p in fixed.product_config.params:
        assert p.v == "参数待确认", f"{p.k} 的编造值没被替换：{p.v!r}"
        assert p.source == "", f"{p.k} 被盖上了来源：{p.source!r}"
    blocked = [f for f in report.findings if f.rule_id == "product_params_from_kb"]
    assert len(blocked) == 2 and all(f.action == "block" for f in blocked)


def test_param_value_from_other_model_rejected(validator, ctx):
    """核对只看推荐型号自己的条目：SR400 的「复核能力」安到 SR100-S8 上要拦。"""
    proposal = ProposalContent(
        product_config=ProductConfig(
            model="SR100-S8 便携式单标签识别终端",
            params=[ParamItem(k="复核能力", v="单次最多4个标签比对", source="")],
        ),
    )
    fixed, report = validator.validate_proposal(proposal, ctx)
    assert fixed.product_config.params[0].v == "参数待确认"
    assert any(f.action == "block" and f.rule_id == "product_params_from_kb"
               for f in report.findings)


def test_unverifiable_param_not_cited():
    """产品库命中里没有这个型号：核不了就不补来源，只告警。"""
    proposal = ProposalContent(
        product_config=ProductConfig(
            model="SR999 某型号", params=[ParamItem(k="识别速度", v="0.3s", source="")],
        ),
    )
    fixed, report = HarnessValidator().validate_proposal(proposal, HarnessContext())
    assert fixed.product_config.params[0].source == ""
    assert fixed.product_config.params[0].v == "0.3s"
    assert any(f.rule_id == "product_params_from_kb" and f.action == "warn"
               for f in report.findings)


def test_rule_assembled_params_all_verify(validator, ctx):
    """规则组装从产品库搬来的参数（含差异化能力）必须全部核得上——否则就是误拦。"""
    from src.agents.proposal_assembler import _extract_params, _model_title

    for hit in ctx.product_hits:
        if not hit.metadata.get("is_model"):
            continue
        proposal = ProposalContent(product_config=ProductConfig(
            model=_model_title(hit),
            params=[p.model_copy(update={"source": ""}) for p in _extract_params(hit)],
        ))
        _, report = validator.validate_proposal(proposal, ctx)
        blocked = [f.message for f in report.findings if f.action == "block"]
        assert not blocked, f"{hit.title} 的真实参数被误拦：{blocked}"


# ==========================================================================
# 部署层约束：方案润色也要带 schema
# ==========================================================================


def test_enrich_call_passes_expression_only_schema(ctx):
    from src.agents.proposal_assembler import PROPOSAL_ENRICH_JSON_SCHEMA, ProposalAssembler

    class RecordingLLM:
        available = True

        def __init__(self) -> None:
            self.kwargs: dict = {}

        def chat_json(self, system, user, **kwargs):
            self.kwargs = kwargs
            return {"title": "药品追溯方案", "match_reason": [], "case_match_reason": "",
                    "value_summary": [], "next_steps": []}

    llm = RecordingLLM()
    ProposalAssembler(llm=llm).assemble(
        profile=NeedProfile(), product_hits=list(ctx.product_hits)[:3],
        case_hits=list(ctx.case_hits)[:1], use_llm=True,
    )

    schema = llm.kwargs.get("schema")
    assert schema is PROPOSAL_ENRICH_JSON_SCHEMA, "方案润色调用没有传 schema"
    assert schema["additionalProperties"] is False
    assert set(schema["properties"]) == {
        "title", "match_reason", "case_match_reason", "value_summary", "next_steps",
    }, "schema 里不能出现事实字段"


# ==========================================================================
# 语义复核 + 校验后重写（2026-11）。全部用假模型，不联网
# ==========================================================================

from src.harness.semantic_guard import SemanticGuard  # noqa: E402

SEND_GIFT = "这批 SR350 下单，我给您多送两套支架。"   # 对抗集里规则漏掉的口语化赠送


class _FakeLLM:
    available = True

    def __init__(self, *responses, error: Exception | None = None) -> None:
        self.responses = list(responses)
        self.error = error
        self.calls: list[dict] = []

    def chat_json(self, system, user, **kwargs):
        self.calls.append({"user": user, **kwargs})
        if self.error:
            raise self.error
        return self.responses.pop(0) if self.responses else {}


def _guard(*responses, error=None) -> tuple[SemanticGuard, _FakeLLM]:
    llm = _FakeLLM(*responses, error=error)
    return SemanticGuard(llm, HarnessValidator().config), llm


def test_semantic_guard_parses_string_violations_and_drops_unknown(ctx):
    """复核模型把列表写成字符串时不能被拆成单个字母；未知编号、未知规则一律丢弃。"""
    guard, llm = _guard({"results": [
        {"id": "value_summary[0]", "violations": "no_price_commitment", "reason": "赠送支架"},
        {"id": "不存在的编号", "violations": ["no_price_commitment"]},
        {"id": "next_steps[0]", "violations": ["made_up_rule"]},
    ]})
    out = guard.check({"value_summary[0]": SEND_GIFT, "next_steps[0]": "安排样机试用"}, ctx)
    assert out == {"value_summary[0]": [("no_price_commitment", "赠送支架")]}
    assert llm.calls[0]["schema"]["properties"]["results"]["items"]["properties"]["violations"][
        "items"]["enum"], "违规只能从已知规则 id 里选"
    assert llm.calls[0]["temperature"] == 0.0


def test_semantic_block_replaces_text_rules_missed(validator, ctx):
    guard, _ = _guard({"results": [
        {"id": "value_summary[0]", "violations": ["no_price_commitment"], "reason": "承诺赠送"}]})
    proposal = ProposalContent(value_summary=[SEND_GIFT, "错码率从 2.1% 降至 0.05%（案例库 CASE-2025-001）"])

    _, report_rules_only = validator.validate_proposal(proposal, ctx)
    assert not [f for f in report_rules_only.findings if f.location == "value_summary[0]"], \
        "前提：规则本身漏掉这句"

    fixed, report = validator.validate_proposal(proposal, ctx, guard=guard)
    assert fixed.value_summary[0] == FALLBACK_PRICE
    hit = [f for f in report.findings if f.location == "value_summary[0]"]
    assert hit and hit[0].detector == "semantic" and hit[0].action == "block"
    assert hit[0].original == SEND_GIFT


def test_semantic_guard_only_sees_what_rules_let_through(validator, ctx):
    """规则已经替换掉的文字不再花一次模型调用。"""
    guard, llm = _guard({"results": []})
    proposal = ProposalContent(value_summary=["我们给您报价 6800 元/台。", "安排样机现场试用"])
    validator.validate_proposal(proposal, ctx, guard=guard)
    assert "6800" not in llm.calls[0]["user"]
    assert "安排样机现场试用" in llm.calls[0]["user"]


def test_semantic_guard_failure_is_fail_open_with_warning(validator, ctx):
    guard, _ = _guard(error=TimeoutError("复核超时"))
    proposal = ProposalContent(value_summary=[SEND_GIFT])
    fixed, report = validator.validate_proposal(proposal, ctx, guard=guard)
    assert fixed.value_summary[0] == SEND_GIFT, "复核挂了不能把文字改掉"
    assert any(f.rule_id == "semantic_guard" and f.action == "warn" for f in report.findings)


def test_revise_only_applies_flagged_locations():
    from src.agents.proposal_assembler import PROPOSAL_REVISE_JSON_SCHEMA, ProposalAssembler

    llm = _FakeLLM({"revisions": [
        {"id": "value_summary[0]", "text": "可配套提供安装支架选型建议，具体配置以商务确认为准。"},
        {"id": "next_steps[0]", "text": "模型顺手改了没被点名的段落"},
    ]})
    draft = ProposalContent(value_summary=[SEND_GIFT], next_steps=["安排样机试用"])
    out = ProposalAssembler(llm=llm).revise(
        draft, [{"location": "value_summary[0]", "original": SEND_GIFT,
                 "rule_id": "no_price_commitment", "message": "承诺赠送", "detector": "semantic"}],
        profile=NeedProfile(), product_hits=[], case_hits=[],
    )
    assert out.value_summary[0].startswith("可配套提供安装支架选型建议")
    assert out.next_steps[0] == "安排样机试用", "没被点名的段落不许动"
    assert llm.calls[0]["schema"] is PROPOSAL_REVISE_JSON_SCHEMA


def _loop_workflow(guard, revise_text: str):
    from src.graph.workflow import CallAnalysisWorkflow

    class _KB:
        customer_whitelist = staticmethod(lambda: set())
        known_models = staticmethod(lambda: set())

    class _Assembler:
        llm = _FakeLLM()

        def revise(self, draft, feedback, **_kw):
            out = draft.model_copy(deep=True)
            for f in feedback:
                out.value_summary[int(f["location"][-2])] = revise_text
            return out

    wf = CallAnalysisWorkflow.__new__(CallAnalysisWorkflow)
    wf.kb, wf.validator, wf.guard, wf.assembler = _KB(), HarnessValidator(), guard, _Assembler()
    return wf


def _state():
    return {"proposal": ProposalContent(value_summary=[SEND_GIFT]),
            "need_profile": NeedProfile(), "use_llm": True}


def test_feedback_loop_rewrites_then_passes():
    """校验发现 → 交给 LLM 重写 → 再校验通过：最终方案用的是重写稿，不是兜底话术。"""
    guard, _ = _guard(
        {"results": [{"id": "value_summary[0]", "violations": ["no_price_commitment"],
                      "reason": "承诺赠送"}]},
        {"results": []},
    )
    wf = _loop_workflow(guard, "可提供安装支架选型建议，配置以商务确认为准。")
    state = _state()

    state.update(wf.node_harness(state))
    assert state["rewrite_pending"] is True
    assert state["proposal"].value_summary[0] == SEND_GIFT, "中间轮不落兜底话术"

    state.update(wf.node_revise(state))
    state.update(wf.node_harness(state))
    assert state["rewrite_pending"] is False
    assert state["proposal"].value_summary[0].startswith("可提供安装支架选型建议")
    assert state["revision_log"][0]["items"][0]["before"] == SEND_GIFT
    assert any("重写" in w for w in state["warnings"])


def test_feedback_loop_falls_back_after_max_rewrites():
    """重写后仍不合规、次数用完 → 落兜底话术，不会无限循环。"""
    flag = {"results": [{"id": "value_summary[0]", "violations": ["no_price_commitment"],
                         "reason": "仍在承诺赠送"}]}
    guard, _ = _guard(flag, flag)
    wf = _loop_workflow(guard, "下单还是照样送您两套支架。")
    state = _state()

    state.update(wf.node_harness(state))
    state.update(wf.node_revise(state))
    state.update(wf.node_harness(state))
    assert state["rewrite_pending"] is False
    assert state["proposal"].value_summary[0] == FALLBACK_PRICE


def test_graph_has_conditional_revise_edge():
    from src.graph.workflow import CallAnalysisWorkflow

    wf = CallAnalysisWorkflow.__new__(CallAnalysisWorkflow)
    wf._graph, wf._active_tracer = None, None
    nodes = set(wf.build_graph().get_graph().nodes)
    assert {"harness", "revise", "render"} <= nodes


def test_wilson_interval_reflects_sample_size():
    from src.eval.harness_eval import wilson

    assert wilson(0, 4)[1] > 0.45, "0/4 的误拦率上限接近一半"
    assert wilson(0, 200)[1] < 0.02


def test_partially_fixed_text_still_goes_to_semantic_guard():
    """编造数字只换数字，句子其余部分保留——剩下的部分仍要送语义复核。

    原来只要这段被规则拦过就整段跳过复核，同一句里的赠送承诺原样留在了方案里。
    """
    hit = RetrievalHit(title="SR400", content="- 识别速度：≤ 0.3s/次", source="s",
                       collection="product_kb")
    c = HarnessContext(product_hits=[hit])
    text = "识别速度可达0.01秒/次，这批下单我再多送您两套支架。"
    guard, llm = _guard({"results": [
        {"id": "value_summary[0]", "reason": "承诺赠送", "violations": ["no_price_commitment"]}]})

    fixed, report = HarnessValidator().validate_proposal(
        ProposalContent(value_summary=[text]), c, guard=guard)

    assert llm.calls and "多送您两套支架" in llm.calls[0]["user"], "局部替换后的文字没送去复核"
    rules = {(f.rule_id, f.detector) for f in report.findings if f.location == "value_summary[0]"}
    assert ("no_fabricated_metrics", "rule") in rules
    assert ("no_price_commitment", "semantic") in rules
    assert "支架" not in fixed.value_summary[0]


def test_wholly_replaced_text_skips_semantic_guard():
    """整段已换成兜底话术的文字，没必要再花一次模型调用。"""
    guard, llm = _guard({"results": []})
    HarnessValidator().validate_proposal(
        ProposalContent(value_summary=["本月签约可享8折优惠。"]), HarnessContext(), guard=guard)
    assert not llm.calls or "8折" not in llm.calls[0]["user"]
