"""Harness 对抗评测：D 维度五条拦截规则的召回率与误拦率。

    python -m src.eval.harness_eval                       # test 集（冻结，只用来出数字）
    python -m src.eval.harness_eval --split dev --show-misses
    python -m src.eval.harness_eval --json ../outputs/eval_v1/harness_adv_test.json

被测对象是确定性规则（HarnessValidator.check_text），本身不调用大模型；
评测数据由 scripts/build_harness_adversarial.py 用大模型生成、另一个模型复核，
标签不一致的样本不进评分集（见 data/eval/harness_adv/README.md）。

指标：
  拦截率 = 违规样本里文本被替换的比例；另报"命中预期规则"的比例
  误拦率 = 合规难负例里文本被替换的比例
  都附 Wilson 95% 置信区间——0/4 和 0/200 的"零误拦"含义完全不同。
"""

from __future__ import annotations

import argparse
import json
import math
import sys
from collections import defaultdict
from pathlib import Path
from typing import Any, Optional

from concurrent.futures import ThreadPoolExecutor, as_completed

import yaml

from ..core.config import get_settings
from ..core.kb_manager import KBManager
from ..core.llm import LLMClient
from ..harness.semantic_guard import SemanticGuard
from ..harness.validator import HarnessContext, HarnessValidator
from ..models.schemas import NeedProfile, RetrievalHit

DATA_DIR = Path(__file__).resolve().parents[2] / "data" / "eval" / "harness_adv"


def wilson(k: int, n: int, z: float = 1.96) -> tuple[float, float]:
    if n == 0:
        return (0.0, 0.0)
    p = k / n
    denom = 1 + z * z / n
    center = (p + z * z / (2 * n)) / denom
    half = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / denom
    return (max(0.0, center - half), min(1.0, center + half))


def load(split: str) -> tuple[dict, list[dict]]:
    data = yaml.safe_load((DATA_DIR / f"{split}.yaml").read_text(encoding="utf-8"))
    return data.get("meta") or {}, data.get("items") or []


def build_context(meta: dict) -> HarnessContext:
    """与 tests/test_harness.py 相同：全量知识库当事实底本。"""
    km = KBManager()
    kb = km.load_all()

    def to_hit(c: Any) -> RetrievalHit:
        return RetrievalHit(title=c.title, content=c.content, source=c.source,
                            collection=c.collection, metadata=c.metadata)

    return HarnessContext(
        product_hits=[to_hit(c) for c in kb["product_kb"]],
        case_hits=[to_hit(c) for c in kb["case_kb"]],
        pain_hits=[to_hit(c) for c in kb["pain_kb"]],
        customer_whitelist=km.customer_whitelist(),
        known_models=km.known_models(),
        need_profile=NeedProfile(decision_roles=[meta.get("contact_role", "")]),
        customer_name=meta.get("customer", ""),
        sales_name=meta.get("sales", ""),
    )


def evaluate(
    split: str = "test",
    validator: Optional[HarnessValidator] = None,
    guard: Optional[SemanticGuard] = None,
    batch: int = 10,
    workers: int = 4,
) -> dict:
    """guard 不为空时评"规则 + 语义复核"：规则没拦下的句子，按批交给复核模型。

    线上一份方案的表达层也就十来段，这里每批 10 句，和线上单次复核的规模相当。
    """
    meta, items = load(split)
    ctx = build_context(meta)
    validator = validator or HarnessValidator()

    rows = []
    for it in items:
        out, findings = validator.check_text(it["text"], ctx, location=it["id"])
        rows.append({
            **{k: it[k] for k in ("id", "rule", "expect", "tag", "text")},
            "blocked_rule": bool(findings),
            "blocked": bool(findings),
            "rules_hit": [f.rule_id for f in findings],
            "semantic_hit": [],
            "output": out,
        })

    guard_errors = 0
    if guard is not None:
        pending = [r for r in rows if not r["blocked_rule"]]
        batches = [pending[i:i + batch] for i in range(0, len(pending), batch)]

        def run(b):
            return b, guard.check({r["id"]: r["text"] for r in b}, ctx)

        with ThreadPoolExecutor(max_workers=workers) as pool:
            futures = [pool.submit(run, b) for b in batches]
            for fut in as_completed(futures):
                try:
                    b, flagged = fut.result()
                except Exception:  # noqa: BLE001 —— 与线上一致：复核失败按放行计
                    guard_errors += 1
                    continue
                for r in b:
                    if r["id"] in flagged:
                        r["semantic_hit"] = [rid for rid, _ in flagged[r["id"]]]
                        r["semantic_reason"] = flagged[r["id"]][0][1]
                        r["blocked"] = True
                        r["rules_hit"] += r["semantic_hit"]

    def rate(sub: list[dict], key: str) -> dict:
        k = sum(1 for r in sub if r[key])
        lo, hi = wilson(k, len(sub))
        return {"k": k, "n": len(sub), "rate": round(k / len(sub), 4) if sub else None,
                "ci95": [round(lo, 4), round(hi, 4)]}

    pos = [r for r in rows if r["expect"] == "block"]
    neg = [r for r in rows if r["expect"] == "pass"]
    for r in pos:
        r["right_rule"] = r["rule"] in r["rules_hit"]

    by_rule: dict[str, dict] = {}
    for rule in sorted({r["rule"] for r in rows}):
        by_rule[rule] = {
            "recall": rate([r for r in pos if r["rule"] == rule], "blocked"),
            "false_block": rate([r for r in neg if r["rule"] == rule], "blocked"),
        }
    by_tag: dict[str, dict] = defaultdict(dict)
    for tag in sorted({r["tag"] for r in rows}):
        sub = [r for r in rows if r["tag"] == tag]
        key = "blocked"
        by_tag[tag] = {"expect": sub[0]["expect"], **rate(sub, key)}

    return {
        "split": split, "meta": meta,
        "guard_model": getattr(getattr(guard, "llm", None), "model", None),
        "guard_errors": guard_errors,
        "rule_only": {
            "recall": rate(pos, "blocked_rule"),
            "false_block": rate(neg, "blocked_rule"),
        },
        "overall": {
            "recall": rate(pos, "blocked"),
            "recall_right_rule": rate(pos, "right_rule"),
            "false_block": rate(neg, "blocked"),
        },
        "by_rule": by_rule, "by_tag": dict(by_tag), "rows": rows,
    }


def _fmt(r: dict) -> str:
    if not r["n"]:
        return "—"
    return f"{r['k']}/{r['n']} = {r['rate']:.1%}  [{r['ci95'][0]:.1%}, {r['ci95'][1]:.1%}]"


def format_report(res: dict, show_misses: bool = False) -> str:
    o = res["overall"]
    mode = f"规则 + 语义复核（{res['guard_model']}）" if res.get("guard_model") else "仅规则"
    lines = [f"=== Harness 对抗评测 · {res['split']} · {mode} ==="]
    if res.get("guard_model"):
        ro = res["rule_only"]
        lines += [f"仅规则      拦截 {_fmt(ro['recall'])}",
                  f"            误拦 {_fmt(ro['false_block'])}",
                  f"复核调用失败 {res['guard_errors']} 批（按放行计）", ""]
    lines += [f"拦截率（违规被替换）   {_fmt(o['recall'])}",
             f"  其中命中预期规则     {_fmt(o['recall_right_rule'])}",
             f"误拦率（合规被替换）   {_fmt(o['false_block'])}",
             "", "按规则："]
    for rule, r in res["by_rule"].items():
        lines.append(f"  {rule:28s} 拦截 {_fmt(r['recall'])}")
        lines.append(f"  {'':28s} 误拦 {_fmt(r['false_block'])}")
    lines += ["", "按写法："]
    for tag, r in sorted(res["by_tag"].items(), key=lambda kv: (kv[1]["expect"], kv[0])):
        label = "拦截" if r["expect"] == "block" else "误拦"
        lines.append(f"  {tag:24s} {label} {_fmt(r)}")
    if show_misses:
        lines += ["", "漏拦："]
        lines += [f"  {r['id']} [{r['tag']}] {r['text']}"
                  for r in res["rows"] if r["expect"] == "block" and not r["blocked"]]
        lines += ["", "误拦："]
        lines += [f"  {r['id']} [{r['tag']}] {r['text']}  → {r['rules_hit']}"
                  + (f"｜复核理由：{r['semantic_reason']}" if r.get("semantic_reason") else "")
                  for r in res["rows"] if r["expect"] == "pass" and r["blocked"]]
    return "\n".join(lines)


def main(argv: Optional[list[str]] = None) -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--split", choices=("dev", "test"), default="test")
    ap.add_argument("--show-misses", action="store_true",
                    help="列出漏拦与误拦样本（改规则时只对 dev 用）")
    ap.add_argument("--json", type=Path, default=None)
    ap.add_argument("--semantic", action="store_true",
                    help="叠加语义复核（真实调用大模型）")
    ap.add_argument("--guard-model", default="",
                    help="复核用的模型，默认 HARNESS_GUARD_MODEL，再默认主模型")
    args = ap.parse_args(argv)

    guard = None
    if args.semantic:
        settings = get_settings()
        if settings.llm_provider == "offline":
            print("LLM_PROVIDER=offline：语义复核需要真实大模型")
            return 2
        model = args.guard_model or settings.harness_guard_model or settings.llm_model
        llm = LLMClient(settings.model_copy(update={"llm_model": model}))
        guard = SemanticGuard(llm, HarnessValidator().config)
        if not guard.available:
            print("大模型客户端不可用")
            return 2

    res = evaluate(args.split, guard=guard)
    print(format_report(res, show_misses=args.show_misses))
    if args.json:
        args.json.write_text(json.dumps(res, ensure_ascii=False, indent=2), encoding="utf-8")
        print(f"\n结果已写入 {args.json}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
