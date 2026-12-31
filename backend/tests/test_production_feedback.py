"""生产化三件套：降级留痕与告警、审计日志、销售审核回流。全部离线，不调真实模型。"""

from __future__ import annotations

import re
import sys
from pathlib import Path

import pytest
import yaml

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from src.core.config import get_settings  # noqa: E402
from src.core.proposal_store import ProposalStore  # noqa: E402
from src.eval.feedback import (adoption_stats, diff_need, diff_proposal,  # noqa: E402
                               feedback_samples)
from src.observability import degradation, metrics  # noqa: E402
from src.observability.audit import AuditLog, harness_summary  # noqa: E402

DEPLOY = Path(__file__).resolve().parents[2] / "deploy"


class _ArrearageError(Exception):
    """模拟 DashScope 欠费：openai 的 APIError 也是把服务商错误码放在 .code 上。"""

    code = "Arrearage"


class _BrokeLLM:
    available = True
    model = "fake"

    def chat_json(self, *_a, **_kw):
        raise _ArrearageError("Arrearage: account is in arrears")


def _sample_transcript() -> str:
    from src.agents.asr_agent import load_transcript_samples

    return load_transcript_samples(get_settings().testdata_dir / "模拟通话转写.md")["1"]


# ==========================================================================
# 降级留痕
# ==========================================================================

def test_degradation_collected_and_counted():
    with degradation.collect() as outer:
        degradation.record("need_extraction", "Arrearage", "欠费")
        with degradation.collect() as inner:
            degradation.record("rerank", "RateLimitError")
        assert [i["component"] for i in inner] == ["rerank"]
    assert [i["component"] for i in outer] == ["need_extraction", "rerank"], "内层要并回外层"
    assert 'cia_degradations_total{component="need_extraction",reason="Arrearage"}' \
        in metrics.render_metrics()


def test_record_outside_collect_only_counts():
    degradation.record("embedding", "TimeoutError")   # 不抛错、不需要上下文


def test_reason_prefers_provider_code():
    assert degradation.reason_of(_ArrearageError()) == "Arrearage"
    assert degradation.reason_of(TimeoutError()) == "TimeoutError"


def test_need_extraction_fallback_is_recorded():
    """LLM 欠费时提取照样出结果（规则），但这次降级必须被记下来。"""
    from src.agents.need_extractor import NeedExtractor

    with degradation.collect() as items:
        profile = NeedExtractor(llm=_BrokeLLM()).extract("客户：我们是药厂，日产两万盒。")
    assert profile is not None
    assert items and items[0] == {"component": "need_extraction", "reason": "Arrearage",
                                  "detail": "Arrearage: account is in arrears"}


@pytest.mark.parametrize("use_graph", [False, True])
def test_workflow_surfaces_degradation(use_graph):
    """整条链路欠费：方案照样出来，但返回里有降级清单，告警文案提醒人工复核。"""
    from src.graph.workflow import CallAnalysisWorkflow

    class _NoLLM:
        available = False

    wf = CallAnalysisWorkflow(get_settings())
    wf.extractor.llm = wf.assembler.llm = _BrokeLLM()
    wf.judge.llm = _NoLLM()      # AI Judge 也走 get_llm()，不换掉就会真的联网
    wf.guard = None
    state = wf.run({"transcript_text": _sample_transcript(), "use_llm": True,
                    "proposal_id": f"TEST-DEGRADE-{int(use_graph)}"}, use_graph=use_graph)

    assert not state.get("final_error")
    assert state["proposal"] is not None, "降级不能断链路"
    components = {d["component"] for d in state["degraded"]}
    assert {"need_extraction", "proposal_enrich"} <= components
    assert any("降级" in w and "Arrearage" in w for w in state["warnings"])


def test_alert_rules_reference_real_metrics():
    rules = yaml.safe_load((DEPLOY / "prometheus" / "alerts.yml").read_text(encoding="utf-8"))
    exprs = [r["expr"] for g in rules["groups"] for r in g["rules"]]
    names = {n for e in exprs for n in re.findall(r"\b(cia_[a-z_]+)", e)}
    assert names <= set(metrics._METRIC_META), f"告警引用了不存在的指标：{names - set(metrics._METRIC_META)}"
    assert any('reason="Arrearage"' in e for e in exprs), "欠费必须有告警"

    prom = yaml.safe_load((DEPLOY / "prometheus" / "prometheus.yml").read_text(encoding="utf-8"))
    assert "/etc/prometheus/alerts.yml" in prom["rule_files"]
    assert "alerts.yml:/etc/prometheus/alerts.yml" in (DEPLOY / "docker-compose.yml").read_text(
        encoding="utf-8"), "compose 要把告警规则挂进容器"


# ==========================================================================
# 审计日志
# ==========================================================================

def test_audit_log_appends_jsonl(tmp_path):
    log = AuditLog(tmp_path)
    log.write("proposal_generated", user="xu", proposal_id="P-1", harness={"blocked": []})
    log.write("proposal_reviewed", user="xu", proposal_id="P-1", decision="confirm")
    log.write("proposal_generated", user="xu", proposal_id="P-2")
    events = [r["event"] for r in log.read("P-1")]
    assert events == ["proposal_generated", "proposal_reviewed"]
    assert len(list(tmp_path.glob("audit-*.jsonl"))) == 1


def test_audit_log_disabled_writes_nothing(tmp_path):
    AuditLog(tmp_path, enabled=False).write("x", user="u", proposal_id="P-1")
    assert not list(tmp_path.glob("*"))


def test_harness_summary_keeps_what_was_blocked():
    report = {"auto_fixed": 1, "findings": [
        {"rule_id": "no_price_commitment", "detector": "semantic", "action": "block",
         "location": "value_summary[0]", "original": "多送两套支架", "replacement": "报价及交期请联系商务顾问获取"},
        {"rule_id": "asr_wer_threshold", "action": "warn", "message": "转写错误率偏高"},
    ]}
    s = harness_summary(report)
    assert s["blocked"][0]["original"] == "多送两套支架"
    assert s["blocked"][0]["detector"] == "semantic"
    assert s["warnings"] == ["转写错误率偏高"]


# ==========================================================================
# 方案留档 + 销售审核
# ==========================================================================

GEN_PROPOSAL = {"cover": {"title": "药品追溯方案"}, "product_config": {"model": "M1"},
                "value_summary": ["错码率从 2.1% 降至 0.05%"], "next_steps": ["安排样机试用"]}
GEN_NEED = {"industry": "药品", "scenario": "整托批量识别", "barcode_types": ["DataMatrix", "QR"],
            "daily_volume": "日均75托", "budget_range": None, "decision_roles": [],
            "concerns": ["整托采集"], "competitors": [], "purchase_stage": "对比"}


def test_store_rejects_path_traversal(tmp_path):
    with pytest.raises(ValueError):
        ProposalStore(tmp_path).load("../../etc/passwd")


def test_diff_ignores_whitespace_and_list_order():
    edited = {**GEN_PROPOSAL, "cover": {"title": " 药品追溯方案 "}}
    assert diff_proposal(GEN_PROPOSAL, edited) == {}
    assert diff_need(GEN_NEED, {**GEN_NEED, "barcode_types": ["QR", "DataMatrix"]}) == {}

    edited = {**GEN_PROPOSAL, "value_summary": ["错码率显著下降（详见案例对标）"]}
    assert set(diff_proposal(GEN_PROPOSAL, edited)) == {"value_summary"}
    assert set(diff_need(GEN_NEED, {**GEN_NEED, "budget_range": "9万"})) == {"budget_range"}


def _review(decision, proposal_edits=None, need_edits=None, need=None):
    return {"decision": decision, "reviewer": "xu", "ts": "2026-11-19",
            "proposal_edits": proposal_edits or {}, "need_edits": need_edits or {},
            "need_profile": need or GEN_NEED}


def test_adoption_stats_and_feedback_export(tmp_path):
    store = ProposalStore(tmp_path)
    for pid in ("P-1", "P-2", "P-3", "P-4"):
        store.save_generated(pid, user="xu", transcript="客户：……", need_profile=GEN_NEED,
                             proposal=GEN_PROPOSAL, harness={}, degraded=[])
    store.add_review("P-1", _review("confirm"))                                   # 原样采用
    store.add_review("P-2", _review("confirm", need_edits={"budget_range": {}},
                                    need={**GEN_NEED, "budget_range": "9万"}))     # 改了画像
    store.add_review("P-3", _review("reject", proposal_edits={"product_config.model": {}}))

    stats = adoption_stats(store.records())
    assert stats["generated"] == 4 and stats["reviewed"] == 3 and stats["pending_review"] == 1
    assert stats["adoption_rate"] == round(1 / 3, 4)
    assert stats["confirm_rate"] == round(2 / 3, 4)
    assert stats["need_field_edit_rate"] == {"budget_range": round(1 / 3, 4)}

    samples = {s["sample_id"]: s for s in feedback_samples(store.records())}
    assert set(samples) == {"P-1", "P-2"}, "退回的方案不回流"
    assert samples["P-2"]["label_quality"] == "corrected"
    assert samples["P-2"]["gold_need_profile"]["budget_range"] == "9万", "以销售修正后的为准"
    assert samples["P-1"]["label_quality"] == "accepted"


def test_api_generate_review_and_stats(tmp_path, monkeypatch):
    """端到端：生成即留档并写审计 → 销售改一段话术、改一个画像字段后确认 → 统计和审计都对得上。"""
    from fastapi.testclient import TestClient

    import src.api.main as main

    store, audit = ProposalStore(tmp_path / "proposals"), AuditLog(tmp_path / "audit")
    monkeypatch.setattr(main, "get_proposal_store", lambda: store)
    monkeypatch.setattr(main, "get_audit_log", lambda: audit)
    client = TestClient(main.app)

    resp = client.post("/api/proposal", json={
        "transcript_text": _sample_transcript(), "customer_name": "华东某中成药厂",
        "sales_name": "陈晓宁", "proposal_id": "P-API-1", "use_llm": False})
    assert resp.status_code == 200, resp.text
    body = resp.json()
    assert "degraded" in body
    assert store.load("P-API-1")["generated"]["proposal"] == body["proposal"]

    edited = body["proposal"]
    edited["value_summary"] = ["部署后错码率显著下降（详见案例对标）"] + edited["value_summary"][1:]
    need = {**body["need_profile"], "budget_range": "10万以内"}
    resp = client.post("/api/proposal/P-API-1/review", json={
        "decision": "confirm", "proposal": edited, "need_profile": need, "comment": "价值总结改口径"})
    assert resp.status_code == 200, resp.text
    review = resp.json()
    assert review["adopted_unchanged"] is False
    assert review["proposal_edits"] == ["value_summary"]
    assert review["need_edits"] == ["budget_range"]

    stats = client.get("/api/feedback/stats").json()
    assert stats["reviewed"] == 1 and stats["confirmed"] == 1
    assert stats["proposal_field_edit_rate"] == {"value_summary": 1.0}

    events = [r["event"] for r in audit.read("P-API-1")]
    assert events == ["proposal_generated", "proposal_reviewed"]

    assert client.post("/api/proposal/NOPE/review", json={"decision": "confirm"}).status_code == 404
    assert client.post("/api/proposal/..%2F..%2Fx/review", json={"decision": "confirm"}).status_code in (400, 404)
