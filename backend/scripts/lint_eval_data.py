"""评测集体检：标注能不能自圆其说。

    python scripts/lint_eval_data.py                 # 检查全部扩展集
    python scripts/lint_eval_data.py --dataset test  # 只查一个

ERROR（退出码 1，CI 拦截）：
  - 字段缺失 / 枚举越界 / 类型不对 / 样本编号重复
  - 型号、案例、痛点编号在知识库里不存在，或引用了占位痛点（7/8/9 没有数字）
  - 日处理量、预算里的数字在原文里找不到（中文数字先换算再找）
  - 决策人、竞品的名字在原文里找不到
  - gold 参考集合里的型号违反客户明说的硬约束（码制、形态、续航、可水洗…）
  - 开发集与测试集出现同一个业务情境组（family），或两段对话近乎重复
WARN（只提示）：
  - gold 码制在术语纠错后的原文里找不到字面
  - 知识库速查表点名的首选型号满足硬约束，却不在参考集合里（标注可能不完整）

为什么需要它：v1 是 AI 写的 120 条，复核时发现同一类需求在不同样本里参考集合
标得不一样。人工复核靠不住长期一致，规则能——每次改数据都跑一遍。
"""

from __future__ import annotations

import argparse
import re
import sys
from collections import Counter, defaultdict
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from src.agents.asr_agent import ASRAgent  # noqa: E402
from src.core.config import get_settings  # noqa: E402
from src.core.kb_manager import CASE_KB, PAIN_KB, KBManager  # noqa: E402
from src.eval import capability  # noqa: E402
from src.eval.need_eval import (  # noqa: E402
    EXPANSION_DIR, EXTENDED_DATASETS, _canon_codes, _cn_to_arabic, load_gold,
)
from src.eval.rag_eval import hit_id  # noqa: E402
from src.models.schemas import NEED_FIELDS, Industry, PurchaseStage, Scenario  # noqa: E402
from src.models.schemas import RetrievalHit  # noqa: E402

ENUMS = {"industry": {e.value for e in Industry}, "scenario": {e.value for e in Scenario},
         "purchase_stage": {e.value for e in PurchaseStage}}
LISTS = ("barcode_types", "decision_roles", "concerns", "competitors")


def _kb_ids() -> tuple[set[str], set[str], set[str], set[str]]:
    km = KBManager(get_settings())
    models = km.known_models()
    cases = {c.metadata.get("case_no") for c in km.load(CASE_KB)}
    pains, placeholders = set(), set()
    for c in km.load(PAIN_KB):
        pid = hit_id("pain", RetrievalHit(title="", content="", source="", metadata=c.metadata))
        if not pid:
            continue
        if c.metadata.get("is_placeholder") or not c.metadata.get("has_numbers"):
            placeholders.add(pid)
        else:
            pains.add(pid)
    return models, cases, pains, placeholders


def _grams(text: str, n: int = 4) -> set[str]:
    s = re.sub(r"\s", "", text)
    return {s[i:i + n] for i in range(len(s) - n + 1)}


def lint(datasets: list[str]) -> tuple[list[str], list[str]]:
    errors: list[str] = []
    warns: list[str] = []
    models, cases, pains, placeholders = _kb_ids()
    asr = ASRAgent(get_settings())
    families: dict[str, set[str]] = defaultdict(set)
    seen_ids: Counter = Counter()
    dialogues: list[tuple[str, set[str]]] = []

    for ds in datasets:
        for row in load_gold(dataset=ds):
            sid = row.get("sample_id", "?")
            seen_ids[sid] += 1
            if row.get("seed_id") is None:  # 扰动样本与种子本来就该相似，不参与查重
                families[row.get("family", "")].add(ds)
            text = str(row.get("transcript") or "")
            corrected = asr.transcribe(transcript_text=text).full_text
            numeric_text = _cn_to_arabic(text)
            g = row.get("gold_need_profile") or {}
            r = row.get("gold_retrieval") or {}

            missing = [f for f in NEED_FIELDS if f not in g]
            if missing:
                errors.append(f"{sid}: 画像缺字段 {missing}")
            for f, allowed in ENUMS.items():
                if g.get(f) not in allowed:
                    errors.append(f"{sid}: {f}={g.get(f)!r} 不在枚举内")
            for f in LISTS:
                if not isinstance(g.get(f), list):
                    errors.append(f"{sid}: {f} 应为列表，实际 {g.get(f)!r}")
            for f in ("daily_volume", "budget_range"):
                v = g.get(f)
                for n in re.findall(r"\d+(?:\.\d+)?", str(v or "")):
                    # 0.8万 ← 八千：换算出来的小数允许以「千」的形式出现在原文
                    as_thousand = f"{float(n) * 10:g}千" if "." in n else ""
                    if n not in numeric_text and (not as_thousand or as_thousand not in numeric_text):
                        errors.append(f"{sid}: {f}={v!r} 里的 {n} 在原文找不到")
            for f in ("decision_roles", "competitors"):
                for name in g.get(f) or []:
                    core = re.sub(r"[（(].*?[)）]", "", str(name))
                    if core and core not in text:
                        errors.append(f"{sid}: {f} 的 {name!r} 在原文找不到")
            for code in _canon_codes(g.get("barcode_types")):
                if code not in _canon_codes([corrected]) and code not in corrected.lower():
                    warns.append(f"{sid}: 码制 {code} 在纠错后的原文里找不到字面")

            for kb, valid in (("product", models), ("case", cases)):
                for x in r.get(kb) or []:
                    if x not in valid:
                        errors.append(f"{sid}: {kb} 编号 {x} 不存在")
            for x in r.get("pain") or []:
                if x in placeholders:
                    errors.append(f"{sid}: 引用了占位痛点 {x}（没有量化数据）")
                elif x not in pains:
                    errors.append(f"{sid}: 痛点编号 {x} 不存在")

            c = capability.derive_constraints(row)
            for m in r.get("product") or []:
                bad = capability.violations(m, c)
                if bad:
                    errors.append(f"{sid}: 参考型号 {m} 违反硬约束 {bad}（{c.describe()}）")
            for label, miss in capability.missing_quick_picks(row):
                warns.append(f"{sid}: 速查表「{label}」首选 {miss} 满足硬约束但不在参考集合")
            if row.get("seed_id") is None:
                dialogues.append((sid, _grams(text)))

    for sid, n in seen_ids.items():
        if n > 1:
            errors.append(f"{sid}: 编号重复 {n} 次")
    for fam, where in families.items():
        if fam and len(where & {"dev", "test", "natural"}) > 1 and "dev" in where:
            errors.append(f"情境组「{fam}」同时出现在 {sorted(where)}（开发/测试泄漏）")
    for i in range(len(dialogues)):
        for j in range(i + 1, len(dialogues)):
            a, b = dialogues[i][1], dialogues[j][1]
            if a and b and len(a & b) / len(a | b) > 0.6:
                errors.append(f"{dialogues[i][0]} 与 {dialogues[j][0]} 对话近乎重复")
    return errors, warns


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--dataset", action="append", choices=EXTENDED_DATASETS,
                    help="可重复；缺省检查全部扩展集")
    ap.add_argument("--quiet", action="store_true", help="不打印 WARN")
    args = ap.parse_args()
    datasets = args.dataset or [d for d in EXTENDED_DATASETS
                                if (EXPANSION_DIR / f"{d}.yaml").exists()]
    errors, warns = lint(datasets)
    for e in errors:
        print("ERROR", e)
    if not args.quiet:
        for w in warns:
            print("WARN ", w)
    print(f"\n{', '.join(datasets)}：{len(errors)} 个错误，{len(warns)} 条提示")
    return 1 if errors else 0


if __name__ == "__main__":
    sys.exit(main())
