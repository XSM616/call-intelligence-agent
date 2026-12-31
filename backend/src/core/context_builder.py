"""上下文工程（spec 第 7 章 / Harness A 维度）。

两件事：

1. **超长转写分块摘要**（spec 7.2）
   超过 max_transcript_chars 的转写按语义段分块，每块保留需求相关细节
   （预算/码制/数量/节拍/行业），丢弃寒暄。测试基准是《超长通话_分块测试.md》
   的 15066 字通话——块2（06:20-06:52）的 5 个关键字段必须一个不丢。

2. **方案组装 prompt 分层**（spec 7.1）
   需求画像 25% / 产品命中 30% / 案例命中 20% / 约束规则 25%。
   需求画像放头部（首因效应：先知道客户要什么），
   约束规则放尾部（最近效应：生成前最后看到的是禁令）。
"""

from __future__ import annotations

import re
from dataclasses import dataclass, field
from typing import Optional, Sequence

from ..models.schemas import CallTranscript, RetrievalHit, Segment

# 需求相关的信号词——命中即为"必须保留"的句子
SIGNAL_PATTERNS: list[tuple[str, str]] = [
    (r"预算|批了|多少钱|价位|万以内|不超过", "预算"),
    (r"DataMatrix|Code128|PDF417|EAN|UPC|UDI|QR|一维码|二维码|喷码|追溯码|汉信码", "码制"),
    (r"日产|日均|一天|每天|日处理|产量|多少(?:盒|瓶|件|个|箱|托)", "数量"),
    (r"节拍|一分钟|每分钟|速度|多快", "节拍"),
    (r"整托|批量|多标签|复核|单标签|出入库|窜货|合规", "场景"),
    (r"我们是做|我们厂|我们公司|行业", "行业"),
    (r"竞品|对比|别家|其他品牌", "竞品"),
    (r"关注|看重|在意|要求|担心|头疼|问题是", "关注点"),
    (r"决定|决策|领导|采购|技术部|质量部|月底", "决策"),
]

# 寒暄——可安全丢弃
SMALLTALK_RE = re.compile(
    r"^(你好|您好|喂|哦|嗯|对对|是的|好的|行|没问题|谢谢|不客气|再见|拜拜|"
    r"麻烦你了|辛苦了|方便|稍等|不好意思)[，。！？、\s]*$"
)

# 一个汉字约 1 token，英数约 0.3；估算够用，不引 tokenizer 依赖
def estimate_tokens(text: str) -> int:
    cjk = len(re.findall(r"[一-鿿]", text))
    other = len(text) - cjk
    return int(cjk + other * 0.3)


@dataclass
class TranscriptChunk:
    index: int
    start: float
    end: float
    summary: str
    kept_lines: list[str] = field(default_factory=list)
    signals: list[str] = field(default_factory=list)
    original_chars: int = 0

    @property
    def time_range(self) -> str:
        def fmt(v: float) -> str:
            m, s = divmod(int(v), 60)
            return f"{m:02d}:{s:02d}"

        return f"{fmt(self.start)}-{fmt(self.end)}"


@dataclass
class ChunkedTranscript:
    chunks: list[TranscriptChunk]
    original_chars: int
    compressed_chars: int

    @property
    def compression_ratio(self) -> float:
        if not self.original_chars:
            return 0.0
        return 1 - self.compressed_chars / self.original_chars

    def to_text(self) -> str:
        return "\n\n".join(
            f"【{c.time_range}】{c.summary}\n" + "\n".join(c.kept_lines) for c in self.chunks
        )


def chunk_transcript(
    transcript: CallTranscript,
    *,
    max_chars: int = 8000,
    target_chunks: int = 3,
) -> ChunkedTranscript:
    """超长转写 → 分块摘要，保留需求细节、丢弃寒暄。

    短转写原样返回（单块），避免对正常长度的通话做无谓压缩。
    """
    segments = transcript.segments
    # 按**实际注入 prompt 的形态**计长度：带时间戳和说话人标签的整行。
    # 只数 segment.text 会低估约一半（15000 字的样本只数出 7000），
    # 导致该分块的通话被判成"未超阈值"。
    lines = [f"[{s.timestamp}] {s.speaker}：{s.text}" for s in segments]
    total_chars = sum(len(l) for l in lines)

    if total_chars <= max_chars:
        kept = lines
        return ChunkedTranscript(
            chunks=[
                TranscriptChunk(
                    index=0,
                    start=segments[0].start if segments else 0.0,
                    end=segments[-1].end if segments else 0.0,
                    summary="完整转写（未超阈值，无需分块）",
                    kept_lines=kept,
                    signals=sorted({t for s in segments for t in _signals_of(s.text)}),
                    original_chars=total_chars,
                )
            ],
            original_chars=total_chars,
            compressed_chars=total_chars,
        )

    groups = _group_by_density(segments, target_chunks)
    chunks: list[TranscriptChunk] = []
    compressed = 0

    for i, group in enumerate(groups):
        kept_lines: list[str] = []
        signals: set[str] = set()
        for seg in group:
            text = seg.text.strip()
            if not text or SMALLTALK_RE.match(text):
                continue
            hit = _signals_of(text)
            if hit:
                signals.update(hit)
                kept_lines.append(f"[{seg.timestamp}] {seg.speaker}：{text}")

        summary = _summarize(group, signals)
        chunk = TranscriptChunk(
            index=i,
            start=group[0].start,
            end=group[-1].end,
            summary=summary,
            kept_lines=kept_lines,
            signals=sorted(signals),
            original_chars=sum(
                len(f"[{s.timestamp}] {s.speaker}：{s.text}") for s in group
            ),
        )
        chunks.append(chunk)
        compressed += len(summary) + sum(len(l) for l in kept_lines)

    return ChunkedTranscript(
        chunks=chunks, original_chars=total_chars, compressed_chars=compressed
    )


def _group_by_density(segments: Sequence[Segment], target: int) -> list[list[Segment]]:
    """按信号密度切块，而不是按字数均分。

    需求信息在通话里分布极不均匀——15000 字的通话可能只有中间 30 秒有干货。
    均分会把这 30 秒和大量寒暄混在一块里稀释掉；按密度切能把干货段单独隔出来。
    """
    if not segments:
        return []
    if target <= 1 or len(segments) <= target:
        return [list(segments)]

    dense_flags = [bool(_signals_of(s.text)) for s in segments]

    # 找出连续的高密度区间
    boundaries: list[int] = [0]
    for i in range(1, len(segments)):
        if dense_flags[i] != dense_flags[i - 1]:
            boundaries.append(i)
    boundaries.append(len(segments))

    groups = [
        list(segments[boundaries[i] : boundaries[i + 1]]) for i in range(len(boundaries) - 1)
    ]
    groups = [g for g in groups if g]

    # 合并到目标块数：反复把最小的相邻块并掉
    while len(groups) > max(target, 1):
        idx = min(range(len(groups) - 1), key=lambda i: len(groups[i]) + len(groups[i + 1]))
        groups[idx : idx + 2] = [groups[idx] + groups[idx + 1]]
    return groups


def _signals_of(text: str) -> list[str]:
    return [label for pattern, label in SIGNAL_PATTERNS if re.search(pattern, text)]


def _summarize(group: Sequence[Segment], signals: set[str]) -> str:
    if not signals:
        return "寒暄与流程性对话，无需求信息"
    return "包含需求要素：" + "、".join(sorted(signals))


# --------------------------------------------------------------------------
# Prompt 分层
# --------------------------------------------------------------------------


@dataclass
class LayeredPrompt:
    need_layer: str
    product_layer: str
    case_layer: str
    constraint_layer: str
    budget_used: dict[str, int] = field(default_factory=dict)

    def render(self) -> str:
        """需求在头、约束在尾——顺序本身是设计的一部分，不要调。"""
        return "\n\n".join(
            [
                "### 一、客户需求画像\n" + self.need_layer,
                "### 二、产品知识库命中（可引用素材）\n" + self.product_layer,
                "### 三、客户案例库命中（可引用素材）\n" + self.case_layer,
                "### 四、输出约束（务必遵守）\n" + self.constraint_layer,
            ]
        )


class ContextBuilder:
    """按 spec 7.1 的 25/30/20/25 预算分层组装 prompt。"""

    LAYER_RATIO = {
        "need_profile": 0.25,
        "product_hits": 0.30,
        "case_hits": 0.20,
        "constraints": 0.25,
    }

    def __init__(self, total_budget: int = 3200) -> None:
        self.total_budget = total_budget

    def build(
        self,
        *,
        need_text: str,
        product_hits: Sequence[RetrievalHit],
        case_hits: Sequence[RetrievalHit],
        constraints_text: str,
        pain_hits: Optional[Sequence[RetrievalHit]] = None,
    ) -> LayeredPrompt:
        budgets = {k: int(self.total_budget * r) for k, r in self.LAYER_RATIO.items()}

        need_layer = _truncate(need_text, budgets["need_profile"])
        product_layer = _render_hits(product_hits, budgets["product_hits"])
        # 痛点命中并入案例层——两者都是"外部证据"，共享 20% 预算
        case_layer = _render_hits(list(case_hits) + list(pain_hits or []), budgets["case_hits"])
        constraint_layer = _truncate(constraints_text, budgets["constraints"])

        return LayeredPrompt(
            need_layer=need_layer,
            product_layer=product_layer,
            case_layer=case_layer,
            constraint_layer=constraint_layer,
            budget_used={
                "need_profile": estimate_tokens(need_layer),
                "product_hits": estimate_tokens(product_layer),
                "case_hits": estimate_tokens(case_layer),
                "constraints": estimate_tokens(constraint_layer),
            },
        )


def _render_hits(hits: Sequence[RetrievalHit], budget: int) -> str:
    """渲染检索命中。source 必须保留——方案要靠它标「内容依据」。"""
    if not hits:
        return "（无命中）"
    parts: list[str] = []
    used = 0
    per_hit = max(budget // max(len(hits), 1), 80)
    for h in hits:
        body = _truncate(h.content.strip(), per_hit)
        block = f"- 【{h.title}】（来源：{h.source}）\n{body}"
        cost = estimate_tokens(block)
        if used + cost > budget and parts:
            break
        parts.append(block)
        used += cost
    return "\n".join(parts)


def _truncate(text: str, budget_tokens: int) -> str:
    if estimate_tokens(text) <= budget_tokens:
        return text
    # 按行截断，尽量保住完整语义单元
    kept: list[str] = []
    used = 0
    for line in text.splitlines():
        cost = estimate_tokens(line) + 1
        if used + cost > budget_tokens:
            break
        kept.append(line)
        used += cost
    return "\n".join(kept) if kept else text[: budget_tokens * 2]
