"""把销售审核过的方案导出成需求提取评测集（数据回流）。

    python scripts/export_feedback_eval.py              # → data/eval/feedback/feedback.yaml
    python scripts/export_feedback_eval.py --corrected  # 只要销售改过画像的样本
    python -m src.eval.need_eval --dataset feedback     # 在真实样本上评需求提取

合成评测集（data/eval/v1）回答"系统在设计好的难例上表现如何"；这里回答
"系统在销售真实遇到的通话上表现如何"。样本越积越多，评测结论就越不依赖合成数据。
通话原文含客户信息，导出文件按内部数据管理，不要外传。
"""

from __future__ import annotations

import argparse
import sys
from collections import Counter
from pathlib import Path

import yaml

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from src.core.proposal_store import get_proposal_store  # noqa: E402
from src.eval.feedback import feedback_samples  # noqa: E402
from src.eval.need_eval import FEEDBACK_PATH  # noqa: E402


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--corrected", action="store_true", help="只导出销售改过需求画像的样本")
    ap.add_argument("--out", type=Path, default=FEEDBACK_PATH)
    args = ap.parse_args()

    samples = feedback_samples(get_proposal_store().records())
    if args.corrected:
        samples = [s for s in samples if s["label_quality"] == "corrected"]

    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(
        "# 销售审核回流的需求提取样本。由 scripts/export_feedback_eval.py 生成，不要手改。\n"
        "# 含客户通话原文，按内部数据管理。\n"
        + yaml.safe_dump(samples, allow_unicode=True, sort_keys=False, width=200),
        encoding="utf-8",
    )
    quality = Counter(s["label_quality"] for s in samples)
    print(f"导出 {len(samples)} 条（改过画像 {quality['corrected']}，原样确认 {quality['accepted']}）→ {args.out}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
