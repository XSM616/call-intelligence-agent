"""检索层评测（验收 9 / F-31）：指标、标注、评测不变量、忠实度。

评测本身也要被测：指标公式写错一个分母，后面所有"优化有效"的结论都不成立。
"""

from __future__ import annotations

import re
import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from src.agents.asr_agent import ASRAgent  # noqa: E402
from src.agents.retrievers import KnowledgeBase  # noqa: E402
from src.core.config import get_settings  # noqa: E402
from src.core.kb_manager import CASE_KB, PAIN_KB, KBManager  # noqa: E402
from src.eval import need_eval, rag_eval  # noqa: E402
from src.eval.need_eval import load_gold, sample_transcript  # noqa: E402
from src.eval.rag_eval import (  # noqa: E402
    FaithfulnessJudge,
    hit_at_1,
    hit_id,
    load_retrieval_gold,
    precision_at_k,
    profile_from_gold,
    ranked_ids,
    recall_at_k,
    reciprocal_rank,
    score_ranking,
)
from src.models.schemas import (  # noqa: E402
    NEED_FIELDS,
    CaseReference,
    NeedProfile,
    ProductConfig,
    ProposalContent,
    RetrievalHit,
)

SETTINGS = get_settings()


def _hit(**metadata) -> RetrievalHit:
    return RetrievalHit(title=metadata.pop("title", ""), content="", source="s",
                        metadata=metadata)


# ==========================================================================
# 指标公式
# ==========================================================================


def test_basic_metrics():
    ranked = ["A", None, "B", "C"]
    rel = {"B", "D"}
    assert hit_at_1(ranked, rel) == 0.0
    assert reciprocal_rank(ranked, rel) == pytest.approx(1 / 3)
    assert recall_at_k(ranked, rel, 5) == 0.5          # 命中 B，漏了 D
    assert precision_at_k(ranked, rel, 5) == 0.25      # 返回 4 条，1 条相关


def test_recall_denominator_is_capped_at_k():
    """相关项比 k 多时，top-k 全占满就是满分——否则"数据多"会被误报成"检索差"。"""
    rel = {f"痛点{i}" for i in range(1, 7)}
    ranked = [f"痛点{i}" for i in range(1, 6)]
    assert recall_at_k(ranked, rel, 5) == 1.0


def test_precision_counts_returned_items_not_k():
    """痛点检索按设计会少返回，少返回不能算错。"""
    assert precision_at_k(["痛点10"], {"痛点10", "痛点11"}, 5) == 1.0
    assert precision_at_k([], {"痛点10"}, 5) is None


def test_negative_sample_scores_rejection_only():
    rejected = score_ranking([], [], 5)
    assert rejected.is_negative and rejected.rejected is True
    assert rejected.hit1 is None and rejected.recall is None

    leaked = score_ranking(["痛点24"], [], 5)
    assert leaked.rejected is False
    # 认不出编号的命中也是返回了东西，不能算拒绝
    assert score_ranking([None], [], 5).rejected is False


def test_hit_id_normalizes_each_kb():
    assert hit_id("product", _hit(model="SR400", is_model=True)) == "SR400"
    # 选型速查、功能说明不是可引用素材
    assert hit_id("product", _hit(model="选型速查（检索用）", is_model=False)) is None
    assert hit_id("case", _hit(case_no="CASE-2025-002")) == "CASE-2025-002"
    assert hit_id("pain", _hit(pain_id="痛点 E1：暗光车间识别")) == "痛点E1"
    assert hit_id("pain", _hit(pain_id="痛点10")) == "痛点10"


def test_ranked_ids_dedupes_but_keeps_unidentified_positions():
    hits = [_hit(model="M1", is_model=True), _hit(is_model=False),
            _hit(model="M1", is_model=True), _hit(model="SR550", is_model=True)]
    assert ranked_ids("product", hits) == ["M1", None, "SR550"]


# ==========================================================================
# 标注文件
# ==========================================================================


def test_gold_covers_every_labelled_need_sample():
    labels = load_retrieval_gold()
    assert set(labels) == {s["sample_id"] for s in load_gold(SETTINGS)}
    # 负例存在，负向拒绝才测得到
    assert any(not v["pain"] for v in labels.values())


@pytest.mark.parametrize("dataset", ["legacy", "dev", "test"])
def test_gold_ids_exist_in_knowledge_base(dataset):
    """标注里写错一个编号，这个样本就永远不可能命中——而且不会有任何报错。"""
    km = KBManager(SETTINGS)
    models = km.known_models()
    cases = {c.metadata.get("case_no") for c in km.load(CASE_KB)}
    pains = {hit_id("pain", _hit(**c.metadata)) for c in km.load(PAIN_KB)
             if c.metadata.get("has_numbers") and not c.metadata.get("is_placeholder")}
    if dataset == "legacy":
        labels = load_retrieval_gold()
    else:
        labels = {r["sample_id"]: r["gold_retrieval"] for r in load_gold(SETTINGS, dataset=dataset)}
    for sid, label in labels.items():
        assert set(label["product"]) <= models, f"{sid} 型号标注有误"
        assert set(label["case"]) <= cases, f"{sid} 案例标注有误"
        assert set(label["pain"]) <= pains, f"{sid} 痛点标注有误"


def test_expanded_corpus_is_complete_and_separated():
    asr = ASRAgent(SETTINGS)
    seen_ids, seen_dialogues = set(), set()
    families = {}
    for dataset, count in (("legacy", 20), ("dev", 20), ("test", 100)):
        rows = load_gold(SETTINGS, dataset=dataset)
        assert len(rows) == count
        families[dataset] = set()
        for row in rows:
            sid = row["sample_id"]
            dialogue = asr.transcribe(transcript_text=sample_transcript(row, SETTINGS))
            normalized = re.sub(r"[\W_]+", "", dialogue.full_text.casefold())
            assert normalized and normalized not in seen_dialogues, sid
            assert sid not in seen_ids, sid
            seen_ids.add(sid)
            seen_dialogues.add(normalized)
            if dataset == "legacy":
                continue
            families[dataset].add(row["family"])
            assert row["family"] and row["tags"] and row["rationale"], sid
            assert {turn.speaker for turn in dialogue.segments} == {"销售", "客户"}, sid
            profile = row["gold_need_profile"]
            assert set(profile) == set(NEED_FIELDS), sid
            parsed = NeedProfile.model_validate(profile).model_dump(mode="json", include=set(NEED_FIELDS))
            assert parsed == profile, sid
            labels = row["gold_retrieval"]
            assert set(labels) == set(rag_eval.KBS), sid
            assert all(isinstance(ids, list) and len(ids) == len(set(ids)) for ids in labels.values()), sid
        if dataset == "test":
            assert len({r["gold_need_profile"]["scenario"] for r in rows}) == 9  # 8 个场景及 unknown
            assert len({r["gold_need_profile"]["industry"] for r in rows}) == 14
            # product 11 = kb v2 的全部型号（9 个 + v2 资料新增的 FX420 / FX80）
            for kb, size in (("product", 11), ("case", 16), ("pain", 26)):
                assert len({target for r in rows for target in r["gold_retrieval"][kb]}) == size
                assert any(not r["gold_retrieval"][kb] for r in rows)
    assert families["dev"].isdisjoint(families["test"])


def test_expanded_scoring_uses_selected_cases():
    rows = load_gold(SETTINGS, dataset="test")
    sample = rows[0]
    expected = NeedProfile.model_validate(sample["gold_need_profile"])

    def extract(text):
        assert text == sample["transcript"]
        return expected

    needs = need_eval.evaluate(extract, dataset="test", limit=1, strict=True)
    assert needs.samples[0].sample_id == sample["sample_id"] and needs.accuracy == 1.0
    rag = rag_eval.evaluate(settings=SETTINGS, dataset="test", levels=("pipeline",), limit=1)
    scores = rag.levels["pipeline"].per_sample[sample["sample_id"]]
    assert {kb: result.relevant for kb, result in scores.items()} == sample["gold_retrieval"]


def test_profile_from_gold_normalizes_unmentioned():
    gold = {s["sample_id"]: s["gold_need_profile"] for s in load_gold(SETTINGS)}
    p = profile_from_gold(gold["E05"])
    assert p.industry.value == "医疗器械" and p.scenario.value == "UDI合规"
    assert p.budget_range is None          # gold 写的是「未提及」
    assert p.competitors == []


# ==========================================================================
# 端到端评测（hash 向量 + 词面重排，确定性）
# ==========================================================================


@pytest.fixture(scope="module")
def eval_result():
    kb = KnowledgeBase(SETTINGS)
    return rag_eval.evaluate(settings=SETTINGS, kb=kb)


def test_eval_report_has_both_levels(eval_result):
    assert set(eval_result.levels) == {"pipeline", "retriever"}
    report = rag_eval.format_report(eval_result)
    assert "Recall@5" in report and "负向拒绝" in report
    assert eval_result.config["embedding"] == "hash"


def test_pain_isolation_invariants(eval_result):
    """痛点的两条业务红线：不跨行业引数据、没有同行业数据时一条都不给。

    这两项在规则层面应当恒为满分——掉下来就说明行业隔离又漏了
    （修复前实测：负向拒绝 43%，汽配厂拿到整车的痛点数据）。
    """
    pain = eval_result.levels["pipeline"].summary()["pain"]
    assert pain["rejection"] == 1.0
    assert pain["precision@5"] == 1.0


def test_pipeline_retrieval_baseline(eval_result):
    """回归基线（离线配置下的实测值略往下留余量），不是验收目标。"""
    s = eval_result.levels["pipeline"].summary()
    assert s["product"]["recall@5"] >= 0.9
    assert s["product"]["mrr"] >= 0.85
    assert s["case"]["hit@1"] >= 0.95
    assert s["pain"]["recall@5"] >= 0.95


# ==========================================================================
# 忠实度（Ragas Faithfulness 同款，LLM 用假对象）
# ==========================================================================


class FakeLLM:
    def __init__(self, *responses: dict, available: bool = True) -> None:
        self._responses = list(responses)
        self.available = available
        self.model = "fake-judge"
        self.prompts: list[str] = []

    def chat_json(self, system: str, user: str, **_kw) -> dict:
        self.prompts.append(user)
        return self._responses.pop(0)


def _proposal() -> ProposalContent:
    return ProposalContent(
        product_config=ProductConfig(
            model="M1", match_reason=["M1 支持追溯码数据库核验", "M1 识别速度可达 0.01 秒"]),
        case_reference=CaseReference(case="CASE-2025-001", match_reason="同为药厂追溯码项目"),
        value_summary=["人工扫码时间大幅下降"],
    )


def test_faithfulness_scores_supported_ratio():
    llm = FakeLLM(
        {"statements": ["M1 支持追溯码数据库核验", "M1 识别速度可达 0.01 秒"]},
        {"verdicts": [{"index": 1, "verdict": 1, "reason": "产品库有"},
                      {"index": 2, "verdict": 0, "reason": "产品库无此参数"}]},
    )
    hits = [RetrievalHit(title="M1", content="M1 追溯码数据库核验", source="产品库")]
    r = FaithfulnessJudge(llm).judge(_proposal(), product_hits=hits)
    assert r.score == 0.5
    assert [row["verdict"] for row in r.statements] == [1, 0]
    assert r.judged_by == "llm:fake-judge"


def test_faithfulness_missing_verdict_counts_as_unsupported():
    llm = FakeLLM({"statements": ["甲", "乙"]}, {"verdicts": [{"index": 1, "verdict": 1}]})
    r = FaithfulnessJudge(llm).judge(_proposal())
    assert r.score == 0.5
    assert r.statements[1]["reason"] == "裁判未给出判定"


def test_faithfulness_context_excludes_style_hits():
    """话术库是写法样本不是事实——进了底本，别的客户方案里的数字就成了"依据"。"""
    llm = FakeLLM({"statements": ["甲"]}, {"verdicts": [{"index": 1, "verdict": 0}]})
    style = RetrievalHit(title="以往方案", content="提效 15 倍", source="话术库",
                         metadata={"fact_usable": False})
    fact = RetrievalHit(title="M1", content="M1 追溯码数据库核验", source="产品库")
    FaithfulnessJudge(llm).judge(_proposal(), product_hits=[fact], case_hits=[style])
    nli_prompt = llm.prompts[1]
    assert "追溯码数据库核验" in nli_prompt
    assert "提效 15 倍" not in nli_prompt


def test_faithfulness_skips_without_llm():
    r = FaithfulnessJudge(FakeLLM(available=False)).judge(_proposal())
    assert r.score is None and r.judged_by == "skipped"


def test_faithfulness_records_judge_failure_instead_of_crashing():
    """实测 qwen3.8-max 超时后抛 APITimeoutError，把整轮评测连同已跑完的样本一起带崩。"""

    class TimeoutLLM(FakeLLM):
        def chat_json(self, *_a, **_kw):
            raise TimeoutError("Request timed out.")

    r = FaithfulnessJudge(TimeoutLLM()).judge(_proposal())
    assert r.score is None and r.judged_by == "error"
    assert "TimeoutError" in r.note


def test_case_match_reason_does_not_claim_same_industry_for_related_one():
    """忠实度评测抓到的假陈述：药厂方案写着"同为药品流通行业…客户规模相近（120 家门店）"。"""
    from src.agents.proposal_assembler import _case_match_reason
    from src.models.schemas import NeedProfile

    profile = NeedProfile(industry="药品", scenario="追溯码查询")
    pharmacy_case = RetrievalHit(
        title="CASE-2025-008", content="", source="案例库",
        metadata={"industry": "药品流通", "scenario": "追溯码查询（到店药品扫码验真）",
                  "scale": "120 家门店"})
    reason = _case_match_reason(profile, pharmacy_case)
    assert "同为药品流通行业" not in reason and "规模相近" not in reason
    assert "相近行业（药品流通）" in reason and "同为追溯码查询场景" in reason

    same = _case_match_reason(profile, RetrievalHit(
        title="CASE-2025-001", content="", source="案例库", metadata={"industry": "药品"}))
    assert same.startswith("同为药品行业")
