"""kb v2 带来的行为：v2 条目覆盖内置条目、定性难点与量化痛点分开用、
速查表的行业限定与补召回、模板章节页填编号。"""

from __future__ import annotations

import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from src.agents.ppt_planner import SlidePlan  # noqa: E402
from src.agents.ppt_renderer import PPTRenderer  # noqa: E402
from src.agents.proposal_assembler import _difficulties  # noqa: E402
from src.agents.query_rewriter import QueryRewriter  # noqa: E402
from src.agents.retrievers import KnowledgeBase, _models_from_guide  # noqa: E402
from src.core.config import get_settings  # noqa: E402
from src.core.kb_manager import KBManager  # noqa: E402
from src.models.schemas import NeedProfile  # noqa: E402

SETTINGS = get_settings()


@pytest.fixture(scope="module")
def kb() -> KnowledgeBase:
    k = KnowledgeBase(SETTINGS)
    k.ensure_loaded()
    return k


def _profile(**kw) -> NeedProfile:
    return NeedProfile.model_validate(kw)


def test_v2_entries_override_builtin():
    chunks = {c.metadata.get("model"): c for c in KBManager(SETTINGS).load("product_kb")
              if c.metadata.get("is_model")}
    assert chunks["M1"].metadata["source_tier"] == "simulated"   # 公开版的 v2 资料也是模拟的
    assert "高拍仪" not in chunks["M1"].content          # 模拟库的 M1 是台式高拍仪
    assert {"FX420", "FX80"} <= set(chunks)
    cases = {c.chunk_id: c for c in KBManager(SETTINGS).load("case_kb")}
    assert "高拍仪" not in cases["case_kb:CASE-2025-008"].content   # 修订后的案例不再与产品库冲突


def test_qualitative_difficulties_stay_out_of_value_section(kb):
    prof = _profile(industry="汽车零部件", scenario="单标签识别", barcode_types=["DataMatrix"],
                    concerns=["喷砂后读不出"])
    pains = kb.search_pains("汽车零部件 DPM 喷砂 电镀 反光", profile=prof)
    assert all(h.metadata.get("kind") != "qualitative" for h in pains)
    diffs = kb.search_difficulties("汽车零部件 DPM 喷砂 电镀 反光", profile=prof)
    assert diffs and all(h.metadata["industry"] == "汽车零部件" for h in diffs)
    items = _difficulties(diffs)
    assert items[0].title and items[0].cause and "模拟" in items[0].source


def test_difficulties_need_known_industry(kb):
    assert kb.search_difficulties("喷砂 反光", profile=_profile(industry="unknown")) == []
    drug = _profile(industry="药品", scenario="追溯码查询")
    assert kb.search_difficulties("喷砂 反光 DPM", profile=drug) == []   # 不跨行业硬给


def test_guide_rows_gated_by_industry():
    guide = ("| 需求 | 推荐型号 | 依据 |\n| --- | --- | --- |\n"
             "| 药品追溯码查询/核对 | SR550、SR300-S10 | x |\n"
             "| 医疗器械 UDI | SR550 | x |\n"
             "| 整托批量识别（物流） | M1、SR300C | x |\n")
    udi = _profile(industry="医疗器械", scenario="UDI合规", concerns=["UDI合规"])
    got = _models_from_guide(guide, udi, "医疗器械 UDI合规 标签核对方案 追溯码")
    assert "SR300-S10" not in got and got.get("SR550")      # 药品行不算给器械客户
    pallet = _profile(industry="汽车零部件", scenario="整托批量识别", concerns=["整托"])
    got = _models_from_guide(guide, pallet, "汽车零部件 整托批量识别 整托 批量")
    assert got.get("M1")                                      # 括号里的「物流」不是行业限制


def test_udi_customer_gets_sr550_first(kb):
    prof = _profile(industry="医疗器械", scenario="UDI合规", barcode_types=["DataMatrix"],
                    concerns=["UDI合规", "三类器械"])
    q = QueryRewriter().rewrite(prof)
    hits = kb.search_products(q.product_query, profile=prof, subqueries=q.product_subqueries)
    assert hits[0].metadata["model"] == "SR550"


def test_guide_named_model_is_recalled_even_if_retrieval_missed_it(kb):
    prof = _profile(industry="汽车零部件", scenario="多标签复核", barcode_types=["Code128", "QR"],
                    concerns=["防错贴"])
    q = QueryRewriter().rewrite(prof)
    models = [h.metadata["model"] for h in kb.search_products(q.product_query, profile=prof)]
    assert "SR400" in models and "SR550" in models


def test_section_page_fills_part_number_in_template_mode():
    plan = SlidePlan(index=3, layout="section_transition", purpose="章节过渡-客户需求理解",
                     section_key="need_understanding", section_no="01", section_title="客户需求理解",
                     payload={"section_no": "01", "section_title": "客户需求理解"})
    assert PPTRenderer._template_body_lines(plan, dict(plan.payload)) == ["PART 01"]


@pytest.mark.parametrize("profile_kw, bad", [
    # 免手持：手持终端不能当主推（「免手持」里也有「手持」二字，曾被当成手持需求记覆盖）
    ({"industry": "药品", "scenario": "追溯码查询", "barcode_types": ["DataMatrix"],
      "concerns": ["查库验真", "免手持"]}, "form"),
    # 码制：条目列明了码制却没有汉信码的型号排后面
    ({"industry": "化工", "scenario": "单标签识别", "barcode_types": ["汉信码"],
      "concerns": ["手持识别汉信码"]}, "code"),
    # 规格：点名要红外定位，条目里没写的排后面
    ({"industry": "医疗器械", "scenario": "出入库识别", "barcode_types": ["PDF417"],
      "concerns": ["暗光环境", "红外定位"]}, "form"),
])
def test_hard_constraints_decide_the_top_pick(kb, profile_kw, bad):
    prof = _profile(**profile_kw)
    q = QueryRewriter().rewrite(prof)
    hits = kb.search_products(q.product_query, profile=prof, guide_text=q.guide_text)
    top = hits[0].metadata
    assert not top.get("code_mismatch") and not top.get("form_mismatch"), top.get("model")
    key = "code_mismatch" if bad == "code" else "form_mismatch"
    assert any(h.metadata.get(key) for h in hits)    # 违反的型号留在候选里，只是排后面


def test_guide_text_excludes_recall_only_terms():
    q = QueryRewriter().rewrite(_profile(industry="医疗器械", scenario="单标签识别"))
    assert "高速" in q.product_query and "高速" not in q.guide_text
    assert "标签核对方案" not in q.guide_text
