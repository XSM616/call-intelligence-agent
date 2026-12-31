"""验收自检脚本：把 spec 第 11 章与需求文档第 9 章的验收标准逐条跑一遍。

用法：
    python scripts/acceptance.py            # 规则链路（离线、零成本）
    python scripts/acceptance.py --llm      # LLM 链路
"""

from __future__ import annotations

import json
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from src.agents.asr_agent import ASRAgent, load_transcript_samples
from src.core.config import get_settings
from src.core.llm import get_llm
from src.eval.need_eval import evaluate
from src.eval.rag_eval import evaluate as rag_evaluate
from src.graph.workflow import CallAnalysisWorkflow

USE_LLM = "--llm" in sys.argv
SETTINGS = get_settings()

results: list[tuple[str, bool, str]] = []


def check(name: str, passed: bool, detail: str = "") -> None:
    results.append((name, passed, detail))
    print(f"  {'✅' if passed else '❌'} {name}" + (f"  —— {detail}" if detail else ""))


def main() -> int:
    print("=" * 78)
    print(f"验收自检   LLM={get_llm().status}   embedding={SETTINGS.embedding_provider}")
    print("=" * 78)

    wf = CallAnalysisWorkflow(SETTINGS)
    wf.kb.ensure_loaded()
    asr = ASRAgent(SETTINGS)
    samples = load_transcript_samples(SETTINGS.testdata_dir / "模拟通话转写.md")

    # ---- 1. 转写 + 说话人分离 ----
    print("\n[1] ASR 转写与说话人分离")
    t = asr.transcribe(transcript_text=samples["1"])
    speakers = {s.speaker for s in t.segments}
    check("分段带时间戳与说话人标注", speakers == {"销售", "客户"} and len(t.segments) == 21,
          f"{len(t.segments)} 段，说话人 {speakers}")

    # ---- 2. 需求提取一致率 ----
    print("\n[2] 需求提取一致率（目标 ≥ 85%）")
    ev = evaluate(use_llm=USE_LLM, strict=False)
    per_field = ev.field_accuracy()
    check(f"20 条 gold 字段一致率 = {ev.accuracy:.2%}", ev.accuracy >= 0.85)
    derivable = {k: v for k, v in per_field.items() if k != "purchase_stage"}
    check(f"可推导字段（剔除 purchase_stage）最低 = {min(derivable.values()):.2%}",
          min(derivable.values()) >= 0.9,
          "purchase_stage 因测试数据缺信号单列，见 README")

    # ---- 3. 术语纠错 ----
    print("\n[3] ASR 术语纠错")
    noise = load_transcript_samples(SETTINGS.testdata_dir / "通话转写_ASR噪声版.md")
    fixed = {c["after"] for sid in noise
             for c in asr.transcribe(transcript_text=noise[sid]).corrections}
    check("噪声版错字被纠回", {"DataMatrix", "追溯码", "Code128"} <= fixed, f"纠正 {sorted(fixed)}")
    clean_hits = sum(len(asr.transcribe(transcript_text=v).corrections) for v in samples.values())
    check("干净文本零误纠", clean_hits == 0, f"误纠 {clean_hits} 处")

    # ---- 4~8. 端到端 ----
    print("\n[4] 端到端全流程")
    t0 = time.time()
    state = wf.run({
        "transcript_text": samples["1"],
        "customer_name": "华东某中成药厂",
        "sales_name": "陈晓宁",
        "proposal_id": "ACCEPTANCE-001",
        "use_llm": USE_LLM,
    })
    elapsed = time.time() - t0
    check("流程无异常", not state.get("final_error"), state.get("final_error") or "")
    check(f"端到端耗时 {elapsed:.1f}s < 300s（验收 7）", elapsed < 300)

    print("\n[5] 三库检索命中（验收 3/4）")
    models = {h.metadata.get("model") for h in state["product_hits"]}
    cases = {h.metadata.get("case_no") for h in state["case_hits"]}
    check("产品库命中 M1 / SR550 / SR300-S10", {"M1", "SR550", "SR300-S10"} <= models, str(sorted(models)))
    check("案例库命中 CASE-2025-001 / 008", {"CASE-2025-001", "CASE-2025-008"} <= cases, str(sorted(cases)))

    print("\n[6] 方案与 PPT（验收 4/6）")
    p = state["proposal"]
    six = {
        "封面": bool(p.cover.title and p.cover.customer_name),
        "需求理解": bool(p.need_understanding.industry),
        "产品配置": bool(p.product_config.model),
        "案例对标": bool(p.case_reference.case),
        "价值总结": bool(p.value_summary),
        "下一步": bool(p.next_steps),
    }
    check("六段式齐全", all(six.values()), str({k: v for k, v in six.items() if not v}) or "6/6")
    rr = state["render_report"]
    check(f"PPT 生成 {rr['slide_count']} 页，含功能页", rr["slide_count"] >= 11,
          f"design_issues={len(rr['design_issues'])}")
    check("每个引用素材带来源", all(x.source for x in p.product_config.params),
          f"{len(p.product_config.params)} 项参数")

    print("\n[7] Harness 拦截（验收 5）")
    hr = state["harness_report"]
    blob = json.dumps(p.model_dump(mode="json"), ensure_ascii=False)
    # 兜底话术本身含「报价」「交期」，那是 A-1/A-2/A-3 要求替换成的目标文本，
    # 也是 C-1 明确要求放行的边界用例——扫描前先把它摘掉，否则会把
    # "合规的替换结果"误判成"违规内容"。
    fallback = "报价及交期请联系商务顾问获取"
    scanned = blob.replace(fallback, "").replace("商务报价（由销售确认）", "")
    banned = [w for w in ("折扣", "优惠", "赠送", "交期", "元/台", "报价") if w in scanned]
    check("方案中无价格/折扣/交期承诺（兜底话术豁免）", not banned,
          f"命中禁词 {banned}" if banned else f"兜底话术出现 {blob.count(fallback)} 次，属合规")
    check("Harness 报告完整", "findings" in hr, f"blocked={hr['blocked']} auto_fixed={hr['auto_fixed']}")

    print("\n[8] PPTEval 与可观测性（验收 6/8/9）")
    e = state["eval_report"]
    check(f"PPTEval 总分 {e.total} ≥ 3.5", e.total >= 3.5,
          f"content={e.content} design={e.design} coherence={e.coherence}")
    check(f"Trace 记录 {len(state['trace'])} 个节点（目标 ≥ 8）", len(state["trace"]) >= 8,
          " → ".join(s["node"] for s in state["trace"]))
    j = state["judge_report"]
    check(f"AI Judge 各维 ≥ 4.0（avg={j['average']}）", j["all_pass"],
          json.dumps(j["scores"], ensure_ascii=False))

    # ---- 9. 检索评测 ----
    # spec 没给数值目标。这里只卡两类东西：线上链路的回归基线，以及痛点的
    # 两条业务红线（不跨行业引数据、没有同行业数据时一条都不给）——后两项
    # 在任何配置下都必须是 100%。消融对比见 `python -m src.eval.rag_eval --ablation`。
    print("\n[9] 检索评测（验收 9，20 条标注，gold 画像）")
    rag = rag_evaluate(settings=SETTINGS, kb=wf.kb, levels=("pipeline",))
    s = rag.levels["pipeline"].summary()
    check(f"产品 Recall@5 = {s['product']['recall@5']:.3f}（基线 ≥ 0.9）",
          s["product"]["recall@5"] >= 0.9,
          f"Hit@1={s['product']['hit@1']:.2f}  MRR={s['product']['mrr']:.3f}  "
          f"重排={rag.config['rerank']}")
    check(f"案例首位命中 Hit@1 = {s['case']['hit@1']:.2f}（基线 ≥ 0.95）", s["case"]["hit@1"] >= 0.95)
    check("痛点不跨行业引用（Precision@5 = 100%）", s["pain"]["precision@5"] == 1.0,
          f"{s['pain']['n']} 条有同行业数据的样本")
    check("无同行业痛点数据时不硬塞（负向拒绝 = 100%）", s["pain"]["rejection"] == 1.0,
          f"{s['pain']['negatives']} 条负例")

    # ---- 汇总 ----
    passed = sum(1 for _, ok, _ in results if ok)
    print("\n" + "=" * 78)
    print(f"结果：{passed}/{len(results)} 项通过")
    print("=" * 78)
    for name, ok, detail in results:
        if not ok:
            print(f"  ❌ {name}  {detail}")
    return 0 if passed == len(results) else 1


if __name__ == "__main__":
    raise SystemExit(main())
