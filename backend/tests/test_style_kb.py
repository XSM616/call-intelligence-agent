"""以往优秀方案入库（style_kb）：脱敏、检索、以及**与事实链路的隔离**。

这个特性有一条不能破的红线：话术库是"怎么写"的样本，**不是事实来源**。
所以本文件的重头戏不是"功能能用"，而是三件事：

  1. 入库即脱敏，客户身份/商业条款/联系方式一个不留；
  2. 脱敏保住句子结构——保留占位符而不是删词，学出来的话术才是完整的；
  3. 话术命中**进不了** Harness 的事实核对底本，哪怕有人把它错接到
     case_hits 上（编造检测的松紧全看这个底本，多进一份就松一分）。

第 3 条单独写了一组"防误接"用例：只靠"调用方记得别传"是不够的，
标记必须跟着数据走。
"""

from __future__ import annotations

import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from src.agents.proposal_assembler import _render_style_layer  # noqa: E402
from src.agents.ppt_template import register_template  # noqa: E402
from src.agents.retrievers import KnowledgeBase  # noqa: E402
from src.core.config import Settings, get_settings  # noqa: E402
from src.core.document_loader import LoadedDocument, PageSpan  # noqa: E402
from src.core.kb_manager import (ALL_COLLECTIONS, COLLECTIONS,  # noqa: E402
                                 STYLE_KB, KBManager, merge_redaction,
                                 parse_kb_document, redact_loaded_document)
from src.core.redact import (MASK_CONTACT, MASK_MONEY, MASK_ORG,  # noqa: E402
                             MASK_PERSON, MASK_TERM, redact)
from src.graph.workflow import CallAnalysisWorkflow  # noqa: E402
from src.harness.validator import HarnessContext  # noqa: E402
from src.models.schemas import RetrievalHit  # noqa: E402

PAST_PROPOSAL = """# 云雀速运华东分拨中心 条码识别升级方案

## 一、客户现状

云雀速运股份有限公司华东分拨中心日均处理包裹 8 万票，旺季峰值 12 万件。
对接人王经理，电话 13812345678，邮箱 wang@example.com。

## 二、方案价值

先算一笔账：每天因漏读产生的返工成本约 4200 元，一年就是 150 万以内。

## 三、商务

整体报价 ¥128000。年内签约可享 8.5 折，交期 30 天。
"""


def _style_doc(text: str = PAST_PROPOSAL, name: str = "过往方案.md") -> LoadedDocument:
    return LoadedDocument(text=text, source_name=name, doc_type="markdown")


# ==========================================================================
# 脱敏本身
# ==========================================================================

def test_masks_org_person_money_contact_and_terms():
    out, rep = redact(PAST_PROPOSAL, keep=["示例科技"], extra_orgs=["云雀"])

    for leaked in ("云雀", "王经理", "13812345678", "example.com",
                   "128000", "4200 元", "8.5 折", "交期 30 天"):
        assert leaked not in out, f"{leaked} 没脱干净"

    assert MASK_ORG in out and MASK_PERSON in out
    assert MASK_MONEY in out and MASK_CONTACT in out and MASK_TERM in out
    assert rep.total >= 8


def test_keeps_business_scale_numbers():
    """规模数字必须留下——"日均八万票"是论证的前提，抹了整句就没意义了。"""
    out, _ = redact("日均 8 万票，旺季 12 万件，日产 2 万只电芯，配 40 台终端。")
    for keep in ("8 万票", "12 万件", "2 万只", "40 台"):
        assert keep in out
    assert MASK_MONEY not in out


def test_keeps_our_own_company_name():
    """把卖方自己的名字抹掉，参考文本会变成莫名其妙的「【客户】的 SR550」。"""
    settings = get_settings()
    out, _ = redact(f"{settings.company_name}的 Vision-M1 已在多地落地。",
                    keep=[settings.company_name, settings.product_family])
    assert settings.company_name in out and "Vision-M1" in out


def test_placeholder_keeps_sentence_structure():
    """保留占位而不是删词——句子结构本身就是要学的东西。

    也守住连接词：公司名不会以虚词开头，「A 公司**与** B 厂」整体命中
    会把「与」一起抹进占位符，句子就塌了。
    """
    out, _ = redact("华运物流股份有限公司与永泰食品厂签了 3 年框架。")
    assert "与" in out and "签了 3 年框架" in out
    assert out.count(MASK_ORG) == 2      # 两个实体，不是三个也不是一个


def test_collapses_adjacent_org_masks():
    """一个实体被切成相邻两段时不该连出 `【客户】【客户】`。"""
    out, _ = redact("蓝鲸物流分拨中心日均 8 万票。", extra_orgs=["蓝鲸"])
    assert MASK_ORG + MASK_ORG not in out


def test_compound_org_suffix_leaves_no_tail():
    """`江苏某动力电池厂`：`电池` 先命中会剩一个孤零零的「厂」。"""
    out, _ = redact("已在江苏某动力电池厂落地。")
    assert out == f"已在{MASK_ORG}落地。"


@pytest.mark.parametrize("text", ["设备折旧年限 5 年", "光线折射导致误读", "折叠式支架"])
def test_discount_regex_does_not_eat_common_words(text):
    """`折` 的负向前瞻：折旧/折射/折叠不是折扣。"""
    out, rep = redact(text)
    assert not rep.terms and MASK_TERM not in out


# ==========================================================================
# 入库：切块前脱敏 + 页码 + 标记
# ==========================================================================

def test_ingest_marks_every_chunk_not_fact_usable():
    chunks = parse_kb_document(_style_doc(), STYLE_KB)
    assert chunks
    assert all(c.metadata["fact_usable"] is False for c in chunks)
    assert all(c.collection == STYLE_KB for c in chunks)


def test_ingest_leaves_no_sensitive_string():
    chunks = parse_kb_document(_style_doc(), STYLE_KB, known_customers={"云雀"})
    joined = "\n".join(c.title + c.content for c in chunks)
    for leaked in ("云雀", "王经理", "13812345678", "128000", "8.5 折"):
        assert leaked not in joined


def test_redaction_happens_before_chunking():
    """切完再逐块脱敏，跨块的公司名就脱不掉了。

    构造一份长文档让公司名落在块边界附近——只要是"先脱后切"，
    无论切在哪里都不会漏。
    """
    body = "\n\n".join(f"## 第 {i} 节\n\n" + "内容填充。" * 40 for i in range(6))
    text = "# 华运物流股份有限公司方案\n\n" + body + "\n\n## 末节\n\n华运物流股份有限公司确认。"
    chunks = parse_kb_document(_style_doc(text), STYLE_KB)
    joined = "\n".join(c.title + c.content for c in chunks)
    assert "华运物流" not in joined


def test_page_spans_stay_aligned_after_redaction():
    """脱敏会改变长度，page_spans 是字符偏移——不重算就会**引用标错页**。

    标错页比没有页码更糟：它看起来是可信的。
    """
    page1 = "云雀速运股份有限公司的项目背景。报价 ¥128000。\n"
    page2 = "第二页正文，联系人王经理 13812345678。\n"
    doc = LoadedDocument(
        text=page1 + page2, source_name="两页.pdf", doc_type="pdf",
        page_spans=[
            PageSpan(number=1, label="p.1", start=0, end=len(page1)),
            PageSpan(number=2, label="p.2", start=len(page1),
                     end=len(page1) + len(page2)),
        ],
    )
    clean, _ = redact_loaded_document(doc)

    assert len(clean.page_spans) == 2
    assert clean.page_spans[0].start == 0
    # 偏移必须首尾相接且覆盖整篇——错位就是标错页
    assert clean.page_spans[0].end == clean.page_spans[1].start
    assert clean.page_spans[-1].end == len(clean.text)
    # 每一页的内容仍落在自己的区间里
    p2 = clean.text[clean.page_spans[1].start:clean.page_spans[1].end]
    assert "第二页正文" in p2 and MASK_PERSON in p2


def test_page_gaps_are_not_dropped():
    """page_spans **不一定覆盖全文**——页间分隔符落在两个 span 之间的缝隙里。

    只拼 span 会把缝隙丢掉，下一页的 `## 幻灯片 2：…` 就粘到上一页最后
    一行的尾巴上，标题不在行首 → 切块器再也切不开。实测这条 bug 让
    一份 7 页的方案 PPT 塌成 1 块，检索粒度全废。
    """
    p1, sep, p2 = "## 幻灯片 1：云雀速运\n正文一。", "\n\n", "## 幻灯片 2：商务\n报价 ¥128000。"
    doc = LoadedDocument(
        text=p1 + sep + p2, source_name="两页.pptx", doc_type="pptx",
        page_spans=[
            PageSpan(number=1, label="幻灯片 1", start=0, end=len(p1)),
            PageSpan(number=2, label="幻灯片 2", start=len(p1) + len(sep),
                     end=len(p1) + len(sep) + len(p2)),
        ],
    )
    clean, _ = redact_loaded_document(doc)
    assert "\n\n## 幻灯片 2" in clean.text, "页间分隔符被丢了，标题不再在行首"


def test_pptx_deck_keeps_one_chunk_per_slide():
    """端到端守住上一条：整份方案不能塌成一块。"""
    slides = "\n\n".join(
        f"## 幻灯片 {i}：第 {i} 节\n\n- 云雀速运的要点 {i}，报价 ¥{i}0000。"
        for i in range(1, 8)
    )
    spans, cursor = [], 0
    for i, block in enumerate(slides.split("\n\n## "), 1):
        block = block if i == 1 else "## " + block
        spans.append(PageSpan(number=i, label=f"幻灯片 {i}",
                              start=cursor, end=cursor + len(block)))
        cursor += len(block) + 2      # 跳过 "\n\n" 分隔符 → 故意留出缝隙
    doc = LoadedDocument(text=slides, source_name="方案.pptx", doc_type="pptx",
                         page_spans=spans)
    chunks = parse_kb_document(doc, STYLE_KB)
    assert len(chunks) == 7, f"7 页应切出 7 块，实际 {len(chunks)}"


def test_report_merge_covers_every_field():
    """逐字段手抄的合并写法在加字段时必然漏——加 `terms` 时就漏过一次，
    表现为文本抹干净了但账上是 0：掩码正确、留痕说谎，比报错更难发现。"""
    from src.core.redact import RedactionReport

    a, b = RedactionReport(), RedactionReport()
    for name in RedactionReport.__dataclass_fields__:
        getattr(b, name).append("x")
    a.merge(b)
    for name in RedactionReport.__dataclass_fields__:
        assert getattr(a, name) == ["x"], f"merge 漏了字段 {name}"


def test_terms_survive_the_paged_path():
    """折扣/交期在**逐页**路径上也要被记进留痕（不是只被抹掉）。"""
    page = "年内签约可享 8.5 折，交期 30 天。"
    doc = LoadedDocument(
        text=page, source_name="一页.pptx", doc_type="pptx",
        page_spans=[PageSpan(number=1, label="幻灯片 1", start=0, end=len(page))],
    )
    _, report = redact_loaded_document(doc)
    assert report["terms_count"] == 2


def test_merge_redaction_does_not_multiply_by_chunk_count():
    """逐块挂的是同一份**文档级**留痕，按块累加会把条数乘上块数。"""
    chunks = parse_kb_document(_style_doc(), STYLE_KB)
    assert len(chunks) > 1, "这个用例需要多块才有意义"
    merged = merge_redaction(chunks)
    assert merged["documents"] == 1
    # 原文里的金额是 4200 元 / 150 万以内 / ¥128000 三处
    assert merged["money_count"] == 3
    assert merged["terms_count"] == 2      # 8.5 折、交期 30 天


# ==========================================================================
# 集合注册：话术库没有主文件
# ==========================================================================

def test_style_kb_is_outside_the_three_fact_collections():
    assert STYLE_KB not in COLLECTIONS
    assert STYLE_KB in ALL_COLLECTIONS
    assert set(COLLECTIONS) < set(ALL_COLLECTIONS)


def test_load_style_kb_without_main_file_returns_empty_not_error(tmp_path):
    """三库各有一份 md 打底，话术库完全来自上传——没有上传就是空，不是报错。"""
    settings = Settings(kb_docs_dir=tmp_path)
    assert KBManager(settings).load(STYLE_KB) == []


def test_load_all_includes_style_kb(tmp_path):
    settings = Settings(kb_docs_dir=tmp_path)
    assert STYLE_KB in KBManager(settings).load_all()


# ==========================================================================
# 检索
# ==========================================================================

@pytest.fixture(scope="module")
def kb_with_style(tmp_path_factory) -> KnowledgeBase:
    root = tmp_path_factory.mktemp("kb_docs")
    (root / STYLE_KB).mkdir()
    (root / STYLE_KB / "过往方案.md").write_text(PAST_PROPOSAL, encoding="utf-8")
    kb = KnowledgeBase(Settings(kb_docs_dir=root))
    kb.ensure_loaded()
    return kb


def test_search_styles_returns_marked_hits(kb_with_style):
    hits = kb_with_style.search_styles("分拨中心 条码识别 手持终端")
    assert hits
    assert all(h.metadata["fact_usable"] is False for h in hits)


def test_search_styles_respects_kill_switch(tmp_path):
    kb = KnowledgeBase(Settings(kb_docs_dir=tmp_path, style_enabled=False))
    assert kb.search_styles("任何 query") == []


def test_search_styles_defaults_to_smaller_top_k(kb_with_style):
    """写法样本刻意比事实命中少：给多了会挤占产品/案例的 prompt 预算。"""
    assert kb_with_style.settings.style_top_k < kb_with_style.settings.retrieval_top_k
    assert len(kb_with_style.search_styles("分拨中心")) <= \
        kb_with_style.settings.style_top_k


# ==========================================================================
# 红线：话术进不了事实核对底本
# ==========================================================================

def _style_hit(content: str = "提效 15 倍，成本下降 40%。") -> RetrievalHit:
    return RetrievalHit(title="以往方案", content=content, source="话术库",
                        collection=STYLE_KB, metadata={"fact_usable": False})


def _fact_hit(content: str = "识别成功率从 82% 提升到 99.5%。") -> RetrievalHit:
    return RetrievalHit(title="案例", content=content, source="案例库 CASE-001")


def test_harness_context_has_no_style_field():
    """没有 style_hits 字段是**设计**不是遗漏。

    HarnessContext 的每个字段都会被当成"可信事实"使用，
    加一个话术字段就等于宣布话术是事实。
    """
    assert "style_hits" not in HarnessContext.__dataclass_fields__


def test_style_hits_excluded_from_kb_text_even_if_miswired():
    """纵深防御：标记跟着数据走，不靠调用方自觉。

    编造检测的松紧完全取决于这个底本，多进一份内容就松一分。
    """
    clean = HarnessContext(case_hits=[_fact_hit()])
    miswired = HarnessContext(case_hits=[_fact_hit(), _style_hit()])
    assert clean.kb_text() == miswired.kb_text()
    assert "15 倍" not in miswired.kb_text()


def test_fabricated_number_still_blocked_with_style_hits_present():
    """真正要防的事故：话术进底本会让编造的数字被放行。

    "提效 15 倍" 在三库里不存在。只有它出现在**话术**命中里时，
    D 维度仍然必须拦下来。
    """
    from src.harness.validator import HarnessValidator

    validator = HarnessValidator()
    ctx = HarnessContext(product_hits=[_fact_hit()], case_hits=[_style_hit()])
    text, findings = validator.check_text("本方案可实现提效 15 倍。", ctx)
    assert findings, "话术命中不该给编造的数字背书"
    assert "15 倍" not in text


def test_workflow_harness_node_does_not_pass_style_hits(monkeypatch):
    """端到端：node_harness 组 ctx 时必须把 style_hits 落在外面。"""
    captured: dict = {}
    wf = CallAnalysisWorkflow.__new__(CallAnalysisWorkflow)

    class _KB:
        customer_whitelist = staticmethod(lambda: set())
        known_models = staticmethod(lambda: set())

    class _V:
        @staticmethod
        def validate_proposal(proposal, ctx):
            captured["ctx"] = ctx
            from src.models.schemas import HarnessReport
            return proposal, HarnessReport()

    wf.kb, wf.validator = _KB(), _V()
    wf.node_harness({
        "proposal": object(), "need_profile": None,
        "case_hits": [_fact_hit()], "style_hits": [_style_hit()],
    })
    assert "15 倍" not in captured["ctx"].kb_text()


# ==========================================================================
# 注入 prompt 的方式：写法层，不是事实层
# ==========================================================================

def test_style_layer_carries_explicit_prohibition():
    layer = _render_style_layer([_style_hit()])
    assert "仅供模仿表达" in layer
    assert "禁止" in layer and "数字" in layer


def test_style_layer_is_empty_when_no_hits():
    """没命中就不该占 prompt 位置。"""
    assert _render_style_layer([]) == ""
    assert _render_style_layer([_style_hit("   ")]) == ""


def test_style_layer_truncates_each_sample():
    """整页抄进去，LLM 会连句子细节一起复制——那些属于别的客户。"""
    long_hit = _style_hit("很长的正文。" * 500)
    assert len(_render_style_layer([long_hit])) < 1200


def test_rule_assembly_ignores_style_hits():
    """规则组装只填事实字段，话术在那一层没有任何可用之处。"""
    import inspect

    from src.agents.proposal_assembler import ProposalAssembler

    sig = inspect.signature(ProposalAssembler._assemble_by_rules)
    assert "style_hits" not in sig.parameters


# ==========================================================================
# 同一份 .pptx 兼作模板
# ==========================================================================

def test_register_template_accepts_pptx(tmp_path, monkeypatch):
    from pptx import Presentation

    src = tmp_path / "以往方案.pptx"
    Presentation().save(str(src))

    settings = Settings(config_dir=tmp_path / "cfg")
    result = register_template(src, settings)

    assert result["registered"] and result["usable"]
    assert (tmp_path / "cfg" / "ppt_templates" / "以往方案.pptx").exists()


def test_register_template_rejects_non_pptx(tmp_path):
    src = tmp_path / "以往方案.md"
    src.write_text(PAST_PROPOSAL, encoding="utf-8")
    result = register_template(src, Settings(config_dir=tmp_path / "cfg"))
    assert result["registered"] is False and ".md" in result["reason"]


def test_register_template_survives_broken_file(tmp_path):
    """模板只是附赠——打不开也不能把话术入库这条主流程搞挂。"""
    src = tmp_path / "坏的.pptx"
    src.write_bytes(b"not a real pptx")
    result = register_template(src, Settings(config_dir=tmp_path / "cfg"))
    assert result["registered"] is False
    assert not (tmp_path / "cfg" / "ppt_templates" / "坏的.pptx").exists()
