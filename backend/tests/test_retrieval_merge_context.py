"""检索、多轮合并、上下文分块——对应验收标准 3/4/5 与说明文档步骤 4/6/7。"""

from __future__ import annotations

import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from src.agents.asr_agent import ASRAgent, load_transcript_samples  # noqa: E402
from src.agents.need_extractor import NeedExtractor  # noqa: E402
from src.agents.need_merger import NeedMerger  # noqa: E402
from src.agents.query_rewriter import QueryRewriter  # noqa: E402
from src.agents.retrievers import KnowledgeBase  # noqa: E402
from src.core.config import get_settings  # noqa: E402
from src.core.context_builder import ContextBuilder, chunk_transcript  # noqa: E402
from src.core.kb_manager import KBManager  # noqa: E402

SETTINGS = get_settings()


@pytest.fixture(scope="module")
def kb() -> KnowledgeBase:
    k = KnowledgeBase(SETTINGS)
    k.ensure_loaded()
    return k


@pytest.fixture(scope="module")
def pipeline():
    return ASRAgent(SETTINGS), NeedExtractor(SETTINGS), QueryRewriter(SETTINGS)


def _profile_for(sample_id: str, pipeline, filename="模拟通话转写.md"):
    asr, extractor, rewriter = pipeline
    samples = load_transcript_samples(SETTINGS.testdata_dir / filename)
    t = asr.transcribe(transcript_text=samples[sample_id])
    profile = extractor.extract(t, use_llm=False)
    return profile, rewriter.rewrite(profile, t.full_text)


# ==========================================================================
# 知识库入库
# ==========================================================================


def test_kb_parsing_counts():
    """断言的是**主文件**的切块数，不是整个 collection。

    往 KB_DOCS_DIR 丢文档是设计好的扩展通道（kb_manager.extra_docs），
    每加一份资料就让这条断言变红的话，这条通道等于不能用。
    这里要守的是"专用解析器没被改坏"，那只跟主文件有关。
    """
    from src.core.document_loader import load_document
    from src.core.kb_manager import parse_kb_document

    km = KBManager(SETTINGS)
    main = {c: parse_kb_document(load_document(km.resolve_path(c)), c)
            for c in ("product_kb", "case_kb", "pain_kb")}
    assert len(main["product_kb"]) == 11, "产品库应解析出 9 型号 + 概览 + 选型速查"
    assert len(main["case_kb"]) == 8, "案例库应有 8 个案例"
    assert len(main["pain_kb"]) >= 9, "痛点库应有 9 条以上痛点"

    # extra_docs 只该是**增量**，不该动到主文件的解析结果
    everything = KBManager(SETTINGS).load_all()
    for coll, chunks in main.items():
        assert len(everything[coll]) >= len(chunks)
        ids = {c.chunk_id for c in everything[coll]}
        assert {c.chunk_id for c in chunks} <= ids, f"{coll} 主文件的块被 extra_docs 挤掉了"


def test_all_nine_models_parsed():
    models = KBManager(SETTINGS).known_models()
    expected = {"SR100-S8", "SR300-S10", "SR300-W40", "SR300DP", "SR300C",
                "SR350", "SR400", "SR550", "M1"}
    assert expected <= models, f"型号解析缺失：{expected - models}"


def test_every_chunk_has_source():
    """F-15：每条命中都要带来源，否则方案没法标「内容依据」。"""
    for chunks in KBManager(SETTINGS).load_all().values():
        for c in chunks:
            assert c.source.strip(), f"chunk {c.chunk_id} 缺 source"


def test_case_numbers_extracted():
    cases = KBManager(SETTINGS).load("case_kb")
    nos = {c.metadata["case_no"] for c in cases}
    assert {"CASE-2025-001", "CASE-2025-002", "CASE-2025-008"} <= nos


# ==========================================================================
# 验收标准 3/4：检索命中
# ==========================================================================


def test_drug_trace_retrieval_hits_expected(kb, pipeline):
    """说明文档步骤 4：药品追溯码需求 → 产品库命中 M1/SR550/SR300-S10，
    案例库命中 CASE-2025-001 / CASE-2025-008。"""
    profile, q = _profile_for("1", pipeline)

    product_models = {h.metadata.get("model") for h in kb.search_products(q.product_query, profile=profile)}
    assert {"M1", "SR550", "SR300-S10"} <= product_models, f"产品命中不符：{product_models}"

    case_nos = {h.metadata.get("case_no") for h in kb.search_cases(q.case_query, profile=profile)}
    assert {"CASE-2025-001", "CASE-2025-008"} <= case_nos, f"案例命中不符：{case_nos}"


def test_auto_multilabel_retrieval(kb, pipeline):
    """汽配双标签复核 → 应命中 SR400 与 CASE-2025-002。"""
    profile, q = _profile_for("2", pipeline)
    models = {h.metadata.get("model") for h in kb.search_products(q.product_query, profile=profile)}
    assert "SR400" in models, f"未命中多标签复核主力机型：{models}"

    cases = kb.search_cases(q.case_query, profile=profile)
    assert cases[0].metadata.get("case_no") == "CASE-2025-002", (
        f"同行业案例未排首位：{[c.metadata.get('case_no') for c in cases]}"
    )


def test_pain_kb_quantified_hit_for_logistics(kb):
    """验收标准 5：条码老坏/扫码慢 → 命中量化痛点数据。"""
    hits = kb.search_pains("电商物流 条码损坏 识别失败 额外处理成本 工时损失")
    assert hits, "痛点库未命中"
    blob = " ".join(" ".join(h.metadata.get("metrics") or []) for h in hits)
    assert "5 元" in blob and "115,000" in blob and "383" in blob, (
        f"未取到量化痛点数据：{blob[:200]}"
    )


def test_pain_kb_industry_isolation(kb, pipeline):
    """药厂方案不能引用快递物流的包裹处理成本——跨行业硬引会被客户一眼看穿。"""
    profile, q = _profile_for("1", pipeline)
    hits = kb.search_pains(q.pain_query, profile=profile)
    for h in hits:
        assert "快递" not in str(h.metadata.get("industry", "")), (
            f"药品需求命中了物流痛点：{h.title}"
        )


def test_retrieval_hits_carry_source(kb, pipeline):
    profile, q = _profile_for("1", pipeline)
    for hits in (
        kb.search_products(q.product_query, profile=profile),
        kb.search_cases(q.case_query, profile=profile),
    ):
        assert hits
        for h in hits:
            assert h.source.strip()


# ==========================================================================
# Query 改写（F-10）
# ==========================================================================


def test_query_rewrite_applies_three_layers(pipeline):
    profile, q = _profile_for("1", pipeline)
    assert "结构化拼接" in q.applied_rules
    assert any("同义映射" in r for r in q.applied_rules)
    assert q.product_query and q.case_query and q.pain_query
    # 改写后的 query 不应是原始通话文本
    assert "您好" not in q.product_query


def test_query_rewrite_maps_colloquial_to_kb_terms():
    rewriter = QueryRewriter(SETTINGS)
    from src.models.schemas import Industry, NeedProfile, Scenario

    profile = NeedProfile(
        industry=Industry.ECOMMERCE_LOGISTICS,
        scenario=Scenario.PALLET_BATCH,
        concerns=["条码老坏扫不上"],
    )
    q = rewriter.rewrite(profile, "我们条码老坏，扫不上，人工扫码太慢了")
    assert "条码损坏" in q.pain_query, f"口语未映射到知识库口径：{q.pain_query}"


def test_query_rewrite_improves_recall(kb, pipeline):
    """改写后的 Query 命中质量应优于直接拿原始通话文本检索。"""
    asr, extractor, rewriter = pipeline
    samples = load_transcript_samples(SETTINGS.testdata_dir / "模拟通话转写.md")
    t = asr.transcribe(transcript_text=samples["1"])
    profile = extractor.extract(t, use_llm=False)
    q = rewriter.rewrite(profile, t.full_text)

    raw_hits = {h.metadata.get("model") for h in kb.search_products(t.full_text, profile=None)}
    rewritten = {h.metadata.get("model") for h in kb.search_products(q.product_query, profile=profile)}

    expected = {"M1", "SR550", "SR300-S10"}
    assert len(rewritten & expected) >= len(raw_hits & expected), (
        f"改写未提升命中：原始={raw_hits} 改写={rewritten}"
    )


# ==========================================================================
# F-09 多轮合并（说明文档步骤 7）
# ==========================================================================


def test_multi_round_merge(pipeline):
    """3 轮通话合并成完整档案：去重、后说为准、置信度升级。"""
    asr, extractor, _ = pipeline
    samples = load_transcript_samples(SETTINGS.testdata_dir / "多轮通话合并样本.md")
    assert len(samples) == 3

    profiles = [
        extractor.extract(asr.transcribe(transcript_text=samples[k]), use_llm=False)
        for k in ("1", "2", "3")
    ]
    merged = NeedMerger().merge(profiles, labels=["通话1", "通话2", "通话3"])
    p = merged.profile

    assert p.industry.value == "药品"
    # 第二轮把场景从"推测的追溯码"确认成整托批量
    assert p.scenario.value in ("整托批量识别", "追溯码查询")
    assert p.confidence.get("scenario") == "明确", "场景置信度未从推测升级到明确"
    assert any("DataMatrix" in c for c in p.barcode_types)
    # 第二轮补上了产量与预算
    assert p.daily_volume, "多轮合并后仍缺产量"
    assert p.budget_range, "多轮合并后仍缺预算"
    # 合并后完整度应高于任何单轮
    assert p.completeness() > max(x.completeness() for x in profiles)


def test_merge_records_conflicts():
    """字段被覆盖要留痕，销售才能回溯"为什么改了"。"""
    from src.models.schemas import Industry, NeedProfile, Scenario

    old = NeedProfile(industry=Industry.DRUG, scenario=Scenario.TRACE_QUERY,
                      confidence={"scenario": "推测"})
    new = NeedProfile(industry=Industry.DRUG, scenario=Scenario.PALLET_BATCH,
                      confidence={"scenario": "明确"})
    merged = NeedMerger().merge([old, new], labels=["通话1", "通话2"])

    assert merged.profile.scenario == Scenario.PALLET_BATCH
    assert "scenario" in merged.upgraded
    assert any(c.field == "scenario" for c in merged.conflicts)


def test_merge_does_not_downgrade_confidence():
    """低置信度的新值不能覆盖已明确的旧值。"""
    from src.models.schemas import Industry, NeedProfile

    old = NeedProfile(industry=Industry.DRUG, daily_volume="日产12000盒",
                      confidence={"daily_volume": "明确"})
    new = NeedProfile(industry=Industry.DRUG, daily_volume="大概几千盒",
                      confidence={"daily_volume": "推测"})
    merged = NeedMerger().merge([old, new])
    assert merged.profile.daily_volume == "日产12000盒"


def test_merge_unions_list_fields():
    from src.models.schemas import NeedProfile

    a = NeedProfile(barcode_types=["DataMatrix"], concerns=["识别速度"])
    b = NeedProfile(barcode_types=["QR"], concerns=["模糊码识别"])
    merged = NeedMerger().merge([a, b])
    assert set(merged.profile.barcode_types) == {"DataMatrix", "QR"}
    assert set(merged.profile.concerns) == {"识别速度", "模糊码识别"}


# ==========================================================================
# 上下文工程（说明文档步骤 6）
# ==========================================================================


def test_long_transcript_chunking_keeps_key_fields():
    """15000+ 字超长通话分块后，06:20-06:52 的 5 个关键需求必须保留。

    注意关键信息在原文里是中文数字（"一万二""八万以内""四十箱""一分钟三十盒"），
    不是阿拉伯数字——断言要按原文写法来。
    """
    samples = load_transcript_samples(SETTINGS.testdata_dir / "超长通话_分块测试.md")
    t = ASRAgent(SETTINGS).transcribe(transcript_text=samples["1"])
    chunked = chunk_transcript(t, max_chars=8000)

    assert len(chunked.chunks) >= 2, "超长转写未被分块"
    kept = chunked.to_text()
    for keyword in ("DataMatrix", "一万二", "八万", "四十箱", "三十盒"):
        assert keyword in kept, f"分块摘要丢失关键需求：{keyword}"


def test_long_transcript_compression():
    """压缩率 ≥ 60%（说明文档步骤 6 的验证点）。"""
    samples = load_transcript_samples(SETTINGS.testdata_dir / "超长通话_分块测试.md")
    t = ASRAgent(SETTINGS).transcribe(transcript_text=samples["1"])
    chunked = chunk_transcript(t, max_chars=8000)
    assert chunked.compression_ratio >= 0.6, (
        f"压缩率仅 {chunked.compression_ratio:.0%}，未达 60%"
    )


def test_chunking_drops_smalltalk():
    samples = load_transcript_samples(SETTINGS.testdata_dir / "超长通话_分块测试.md")
    t = ASRAgent(SETTINGS).transcribe(transcript_text=samples["1"])
    kept = chunk_transcript(t, max_chars=8000).to_text()
    assert "理解理解" not in kept, "寒暄未被丢弃"


def test_short_transcript_not_chunked():
    """正常长度的通话不该被压缩——分块是为超长准备的，不是常态。"""
    samples = load_transcript_samples(SETTINGS.testdata_dir / "模拟通话转写.md")
    t = ASRAgent(SETTINGS).transcribe(transcript_text=samples["1"])
    chunked = chunk_transcript(t, max_chars=8000)
    assert len(chunked.chunks) == 1
    assert chunked.compression_ratio == 0.0


def test_context_budget_layering(kb, pipeline):
    """spec 7.1：25/30/20/25 分层，需求在头、约束在尾。"""
    profile, q = _profile_for("1", pipeline)
    builder = ContextBuilder(total_budget=3200)
    layered = builder.build(
        need_text="行业：药品\n场景：整托批量识别",
        product_hits=kb.search_products(q.product_query, profile=profile),
        case_hits=kb.search_cases(q.case_query, profile=profile),
        constraints_text="禁止价格/折扣/交期承诺" * 20,
    )
    rendered = layered.render()

    assert rendered.index("客户需求画像") < rendered.index("输出约束"), "约束未放在尾部"
    for layer, ratio in ContextBuilder.LAYER_RATIO.items():
        used = layered.budget_used[layer]
        assert used <= 3200 * ratio + 60, f"{layer} 超预算：{used} > {3200 * ratio}"


# ==========================================================================
# F-21：销售手工修正的画像必须压过自动提取（覆盖语义，不是合并语义）
# ==========================================================================

def _override_profile():
    from src.models.schemas import Industry, NeedProfile, Scenario

    return NeedProfile(
        industry=Industry.DRUG,
        scenario=Scenario.TRACE_QUERY,
        barcode_types=["DataMatrix"],
        concerns=["合规追溯"],
        confidence={"industry": "明确", "scenario": "明确"},
    )


_FOOD_CALL = (
    "[00:00] 销售：您好\n"
    "[00:05] 客户：我们是做食品饮料的，瓶盖喷码人工目检。\n"
    "[00:10] 客户：对，单标签识别，主要看重识别速度、防漏喷。\n"
    "[00:15] 客户：日产50000瓶左右。\n"
)


def test_sales_override_wins_over_auto_extraction(pipeline):
    """回归：override 曾被塞进 prior_profiles，被「同置信度取最新」覆盖回自动值。"""
    from src.graph.workflow import CallAnalysisWorkflow

    wf = CallAnalysisWorkflow(get_settings())
    state = {"transcript_text": _FOOD_CALL, "use_llm": False,
             "profile_override": _override_profile(), "warnings": []}
    state.update(wf.node_asr(state))
    out = wf.node_extract(state)
    profile = out["need_profile"]

    assert profile.industry.value == "药品"          # 不是自动提取的「食品饮料」
    assert profile.scenario.value == "追溯码查询"     # 不是自动提取的「单标签识别」
    assert profile.confidence["industry"] == "明确"
    assert set(out["override_fields"]) >= {"industry", "scenario"}


def test_sales_override_replaces_lists_instead_of_unioning(pipeline):
    """销售删掉的关注点不能被自动提取并回来（列表整体替换）。"""
    from src.graph.workflow import CallAnalysisWorkflow

    wf = CallAnalysisWorkflow(get_settings())
    state = {"transcript_text": _FOOD_CALL, "use_llm": False,
             "profile_override": _override_profile(), "warnings": []}
    state.update(wf.node_asr(state))
    profile = wf.node_extract(state)["need_profile"]

    assert profile.concerns == ["合规追溯"]
    assert profile.barcode_types == ["DataMatrix"]


def test_sales_override_keeps_untouched_fields(pipeline):
    """销售没填的字段视为不表态，保留自动提取结果，不能被抹空。"""
    from src.graph.workflow import CallAnalysisWorkflow

    wf = CallAnalysisWorkflow(get_settings())
    state = {"transcript_text": _FOOD_CALL, "use_llm": False,
             "profile_override": _override_profile(), "warnings": []}
    state.update(wf.node_asr(state))
    profile = wf.node_extract(state)["need_profile"]

    assert profile.daily_volume and "50000" in profile.daily_volume


def test_product_candidate_pool_scales_with_non_model_chunks():
    """候选池余量要按非型号块的**实际数量**算，不能写死。

    `search_products` 先取候选、再过滤出型号页。余量原本写死 `top_k + 4`，
    那是按"非型号块只有产品概览 + 选型速查两块"定的。往 product_kb 补了一份
    按能力维度组织的功能说明（10 块非型号）之后，候选池在过滤前就被功能块吃满，
    型号页直接掉出 top-5——表现为验收里「产品库命中」突然不达标，
    而检索本身并没有变差。
    """
    from src.agents.retrievers import KnowledgeBase

    kb = KnowledgeBase(SETTINGS)
    kb.ensure_loaded()
    hits = kb.search_products("药品 追溯码 整托批量识别 DataMatrix", top_k=5)

    assert len(hits) == 5, "过滤掉非型号页后仍应凑够 top_k"
    assert all(h.metadata.get("is_model") for h in hits), "结果里不该混进非型号块"
