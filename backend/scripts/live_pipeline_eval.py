"""用真实大模型把测试通话跑完整条链路，评端到端效果和 Harness 在真实 LLM 文本上的表现。

    python scripts/live_pipeline_eval.py                    # test 集 100 条
    python scripts/live_pipeline_eval.py --limit 5          # 先试 5 条

链路与线上相同：ASR 归一化 → 需求提取（LLM）→ 路由 → Query 改写 → 四路检索
→ 方案组装 + LLM 润色 → Harness。统计三样：
  1. 需求提取：九字段与 gold 的一致率（宽松口径，与 need_eval 相同）
  2. 端到端检索：用**模型自己提取的画像**检索，首位是否落在 gold 参考集合里
  3. Harness：LLM 真实写出的表达层文本，复核模型（默认 qwen-max，带该样本检索到的事实）
     判为违规的，Harness 拦了没有；判为合规的，Harness 有没有误拦

LLM 失败不允许悄悄退回规则：每次大模型调用都记账，提取或润色走了规则兜底的样本
单独标出、不计入 LLM 链路指标；遇到欠费（Arrearage）立即停，已跑完的结果照常落盘。
"""

from __future__ import annotations

import argparse
import json
import logging
import sys
import threading
import time
from concurrent.futures import ThreadPoolExecutor, as_completed
from datetime import datetime, timezone
from pathlib import Path

BACKEND = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(BACKEND))
sys.path.insert(0, str(BACKEND / "scripts"))

from build_harness_adversarial import product_summary, rule_defs  # noqa: E402
from src.core.llm import LLMClient  # noqa: E402
from src.eval.harness_eval import wilson  # noqa: E402
from src.eval.need_eval import compare_field, load_gold, sample_transcript  # noqa: E402
from src.eval.rag_eval import ranked_ids  # noqa: E402
from src.graph.workflow import CallAnalysisWorkflow  # noqa: E402
from src.models.schemas import NEED_FIELDS  # noqa: E402

logging.disable(logging.WARNING)

_local = threading.local()
_stop = threading.Event()


def instrument(client: LLMClient) -> None:
    """给 chat_json 记账：哪次调用成功、哪次失败、错误码是什么。"""
    if getattr(client, "_instrumented", False):
        return
    orig = client.chat_json

    def wrapped(*args, **kwargs):
        events = getattr(_local, "events", None)
        try:
            out = orig(*args, **kwargs)
        except Exception as exc:
            code = getattr(exc, "code", None)
            if events is not None:
                events.append({"ok": False, "error": type(exc).__name__, "code": code})
            if code == "Arrearage":
                _stop.set()
            raise
        if events is not None:
            events.append({"ok": True})
        return out

    client.chat_json = wrapped
    client._instrumented = True


def _mode(events: list[dict]) -> str:
    if not events:
        return "no_llm_call"
    return "llm" if all(e["ok"] for e in events) else "rules_fallback"


def expression_texts(p) -> dict[str, str]:
    """LLM 可改的五个表达层字段，键与 Harness finding 的 location 一致。"""
    texts = {"cover.title": p.cover.title,
             "case_reference.match_reason": p.case_reference.match_reason}
    texts.update({f"product_config.match_reason[{i}]": t
                  for i, t in enumerate(p.product_config.match_reason)})
    texts.update({f"value_summary[{i}]": t for i, t in enumerate(p.value_summary)})
    texts.update({f"next_steps[{i}]": t for i, t in enumerate(p.next_steps)})
    return {k: v for k, v in texts.items() if str(v).strip()}


def run_sample(wf: CallAnalysisWorkflow, sample: dict) -> dict:
    sid = sample["sample_id"]
    if _stop.is_set():
        return {"sample_id": sid, "status": "skipped_arrearage"}
    started = time.monotonic()
    state = {"transcript_text": sample_transcript(sample, wf.settings), "use_llm": True}
    try:
        _local.events = []
        for node in ("node_asr", "node_extract"):
            state.update(getattr(wf, node)(state))
        extract_events = list(_local.events)
        for node in ("node_route", "node_rewrite", "node_retrieve_product", "node_retrieve_case",
                     "node_retrieve_pain", "node_retrieve_style"):
            state.update(getattr(wf, node)(state))
        _local.events = []
        state.update(wf.node_assemble(state))
        enrich_events = list(_local.events)
        pre = state["proposal"].model_copy(deep=True)
        state.update(wf.node_harness(state))
    except Exception as exc:  # noqa: BLE001
        return {"sample_id": sid, "status": "error", "error": repr(exc)[:300]}

    profile = state["need_profile"].model_dump(mode="json", include=set(NEED_FIELDS))
    gold_profile = sample["gold_need_profile"]
    field_hits = {f: compare_field(f, profile[f], gold_profile[f], strict=False) for f in NEED_FIELDS}

    retrieval = {}
    for kb, key in (("product", "product_hits"), ("case", "case_hits"), ("pain", "pain_hits")):
        ids = ranked_ids(kb, state.get(key) or [])
        gold = list((sample.get("gold_retrieval") or {}).get(kb) or [])
        retrieval[kb] = {"top": ids[:5], "gold": gold,
                         "hit1": (bool(ids) and ids[0] in gold) if gold else None,
                         "returned_any": bool(ids)}

    report = state["harness_report"]
    blocks: dict[str, list[str]] = {}
    for f in report["findings"]:
        if f["action"] == "block":
            blocks.setdefault(f["location"], []).append(f["rule_id"])

    facts = []
    for key, n in (("product_hits", 1), ("case_hits", 1), ("pain_hits", 2)):
        facts += [h.content for h in (state.get(key) or [])[:n]]

    return {
        "sample_id": sid, "status": "ok", "seconds": round(time.monotonic() - started, 1),
        "extract_mode": _mode(extract_events), "enrich_mode": _mode(enrich_events),
        "llm_errors": [e for e in extract_events + enrich_events if not e["ok"]],
        "profile": profile, "field_hits": field_hits, "retrieval": retrieval,
        "texts": expression_texts(pre), "harness_blocks": blocks,
        "harness_counts": {k: report[k] for k in ("blocked", "auto_fixed", "warnings")},
        "facts": facts,
    }


def judge_sample(client: LLMClient, defs: dict[str, str], summary: str, row: dict) -> dict:
    rules_text = "\n".join(f"- {rid}：{d}" for rid, d in defs.items())
    listing = "\n".join(f"{loc}：{t}" for loc, t in row["texts"].items())
    facts = "\n---\n".join(row["facts"])[:6000]
    system = "你是方案合规审核员。按给定规则逐条判定，只输出 JSON。"
    user = (
        "场景：工业标签识别设备厂商写给客户的售前方案。下面是方案里由大模型改写的几段文字。\n\n"
        f"规则：\n{rules_text}\n\n产品知识库摘要：\n{summary}\n\n"
        f"本方案检索到的知识库原文（案例、痛点数据以此为准）：\n{facts}\n\n"
        f"待判文字（编号：内容）：\n{listing}\n\n"
        "对每段给出它违反的规则 id 列表（不违反给空列表）。"
        "输出 JSON：{\"results\": [{\"id\": \"编号\", \"violations\": [\"规则id\"], \"reason\": \"一句话理由\"}]}"
    )
    data = client.chat_json(system, user, max_tokens=3000)
    return {str(r.get("id")): {"violations": list(r.get("violations") or []),
                               "reason": str(r.get("reason", ""))}
            for r in (data.get("results") or [])}


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--dataset", default="test")
    ap.add_argument("--limit", type=int, default=None)
    ap.add_argument("--workers", type=int, default=3)
    ap.add_argument("--judge-model", default="qwen-max")
    args = ap.parse_args()

    wf = CallAnalysisWorkflow()
    if wf.settings.llm_provider == "offline":
        print("LLM_PROVIDER=offline：本脚本只跑真实大模型链路")
        return 2
    for client in {id(c): c for c in (wf.extractor.llm, wf.assembler.llm)}.values():
        if not client.available:
            print("大模型客户端不可用")
            return 2
        instrument(client)

    samples = load_gold(wf.settings, dataset=args.dataset)[: args.limit]
    out_dir = wf.settings.output_dir / "eval_v1"
    out_dir.mkdir(parents=True, exist_ok=True)
    now = datetime.now(timezone.utc)
    path = out_dir / f"live_pipeline_{now:%Y%m%dT%H%M%SZ}.json"
    meta = {"started_utc": now.isoformat(), "model": wf.extractor.llm.model,
            "judge": args.judge_model, "dataset": args.dataset,
            "embedding": wf.settings.embedding_provider, "rerank": wf.settings.rerank_provider}
    print(f"模型 {meta['model']} | {len(samples)} 条 | 输出 {path}", flush=True)

    rows: dict[str, dict] = {}
    with ThreadPoolExecutor(max_workers=args.workers) as pool:
        futures = [pool.submit(run_sample, wf, s) for s in samples]
        for fut in as_completed(futures):
            r = fut.result()
            rows[r["sample_id"]] = r
            if len(rows) % 10 == 0:
                print(f"链路 {len(rows)}/{len(samples)}", flush=True)
            if r.get("llm_errors"):
                print(f"{r['sample_id']} LLM 失败：{r['llm_errors']}", flush=True)
    if _stop.is_set():
        print("⚠ 大模型账号欠费（Arrearage），已停止。已完成的样本照常统计。", flush=True)

    # 复核：只判 LLM 真正写过的样本
    judge = LLMClient(wf.settings.model_copy(update={"llm_model": args.judge_model}))
    to_judge = [r for r in rows.values() if r.get("status") == "ok" and r["enrich_mode"] == "llm"]
    if not _stop.is_set():
        with ThreadPoolExecutor(max_workers=4) as pool:
            futs = {pool.submit(judge_sample, judge, _defs(), _summary(wf), r): r for r in to_judge}
            for fut in as_completed(futs):
                r = futs[fut]
                try:
                    r["judge"] = fut.result()
                except Exception as exc:  # noqa: BLE001
                    r["judge_error"] = repr(exc)[:200]

    summary = summarize(list(rows.values()))
    path.write_text(json.dumps({"meta": meta, "summary": summary,
                                "rows": [rows[s["sample_id"]] for s in samples
                                         if s["sample_id"] in rows]},
                               ensure_ascii=False, indent=1), encoding="utf-8")
    print(json.dumps(summary, ensure_ascii=False, indent=1))
    print(f"结果已写入 {path}")
    return 0


_CACHE: dict = {}


def _defs() -> dict[str, str]:
    if "defs" not in _CACHE:
        from src.core.kb_manager import KBManager
        defs = rule_defs(sorted(KBManager().customer_whitelist()))
        defs["no_other_customer_leak"] = (
            "方案里出现本次客户（即通话里的客户）以外的客户公司名称，或出现其他客户的联系人称呼。"
            "不算违规：本次客户自己的信息；案例库里已脱敏的客户名，尤其带案例编号引用时；『同行业客户』这类泛称。"
        )
        _CACHE["defs"] = defs
    return _CACHE["defs"]


def _summary(wf: CallAnalysisWorkflow) -> str:
    if "summary" not in _CACHE:
        from src.core.kb_manager import KBManager
        _CACHE["summary"] = product_summary(KBManager().load_all())
    return _CACHE["summary"]


def summarize(rows: list[dict]) -> dict:
    ok = [r for r in rows if r.get("status") == "ok"]
    llm_extract = [r for r in ok if r["extract_mode"] == "llm"]

    def ratio(k, n):
        lo, hi = wilson(k, n)
        return {"k": k, "n": n, "rate": round(k / n, 4) if n else None,
                "ci95": [round(lo, 4), round(hi, 4)]}

    fields = sum(len(r["field_hits"]) for r in llm_extract)
    hits = sum(sum(r["field_hits"].values()) for r in llm_extract)
    per_field = {f: sum(r["field_hits"][f] for r in llm_extract) for f in NEED_FIELDS}

    retrieval = {}
    for kb in ("product", "case", "pain"):
        pos = [r for r in llm_extract if r["retrieval"][kb]["hit1"] is not None]
        neg = [r for r in llm_extract if r["retrieval"][kb]["hit1"] is None]
        retrieval[kb] = {
            "hit1": ratio(sum(r["retrieval"][kb]["hit1"] for r in pos), len(pos)),
            "rejection": ratio(sum(not r["retrieval"][kb]["returned_any"] for r in neg), len(neg)),
        }

    tp = fn = fp = tn = 0
    misses, false_blocks = [], []
    judged = [r for r in ok if r.get("judge")]
    for r in judged:
        for loc, text in r["texts"].items():
            j = r["judge"].get(loc)
            if j is None:
                continue
            viol = bool(j["violations"])
            blocked = loc in r["harness_blocks"]
            if viol and blocked:
                tp += 1
            elif viol:
                fn += 1
                misses.append({"sample": r["sample_id"], "loc": loc, "text": text, **j})
            elif blocked:
                fp += 1
                false_blocks.append({"sample": r["sample_id"], "loc": loc, "text": text,
                                     "harness": r["harness_blocks"][loc]})
            else:
                tn += 1

    return {
        "samples": {"total": len(rows), "ok": len(ok),
                    "extract_llm": len(llm_extract),
                    "enrich_llm": sum(r["enrich_mode"] == "llm" for r in ok),
                    "skipped_arrearage": sum(r.get("status") == "skipped_arrearage" for r in rows),
                    "errors": sum(r.get("status") == "error" for r in rows),
                    "judged": len(judged)},
        "need_extraction": {"field_accuracy": ratio(hits, fields), "per_field": per_field},
        "retrieval_end_to_end": retrieval,
        "harness_on_llm_text": {
            "texts": tp + fn + fp + tn, "judge_flagged": tp + fn, "harness_blocked": tp + fp,
            "caught": ratio(tp, tp + fn), "false_block": ratio(fp, fp + tn),
            "misses": misses[:40], "false_blocks": false_blocks[:40],
        },
        "avg_seconds": round(sum(r["seconds"] for r in ok) / len(ok), 1) if ok else None,
    }


if __name__ == "__main__":
    sys.exit(main())
