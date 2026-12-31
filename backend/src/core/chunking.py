"""通用结构化切块（RAG 入库的第二步，紧接 document_loader）。

kb_manager 里那三个解析器是**按知识单元**切的——一个型号 / 一个案例 / 一个痛点，
因为方案 PPT 要标「内容依据：产品知识库 SR400」，引用单位就是型号本身。
那套解析器的前提是文件遵守约定的 Markdown 结构（`## SR300-W40 …`）。

客户真实给过来的 PDF/Word/PPT/Excel 不会遵守任何约定，所以需要这个通用切块器。
它的三条原则，都是冲着「切完还能被引用」去的：

1. **跟着标题层级切**，不按固定字数硬切。每个 chunk 记住自己的标题路径
   （`产品白皮书.pdf > 三、技术参数 > 3.2 识别性能`），这条路径既是引用出处，
   也拼进 searchable_text 给 embedding 当上下文——否则「识别速度：≤0.15s/次」
   这种 chunk 脱离型号名后，检索和引用都无从谈起。

2. **表格是原子块**，宁可超长也不从中间劈开。产品参数、报价、售后记录全在表格里，
   劈一半的表格既读不懂也不能当证据。表格本身超限时按行切，并且**每块都重复表头**，
   否则第二块往后就只剩一堆没有列名的数字。

3. **过短的相邻块合并**，但只在同一父标题下合并。跨章节合并会把不相干的内容
   粘成一个 chunk，检索命中后引用指向就错了。
"""

from __future__ import annotations

import re
from dataclasses import dataclass, field
from typing import Iterable, Optional

from .document_loader import LoadedDocument, PageSpan

# --------------------------------------------------------------------------
# 配置
# --------------------------------------------------------------------------


@dataclass
class ChunkingConfig:
    """默认值按中文知识库调过：一个 chunk 约 500~700 汉字。

    max_chars 定在 1200 是和检索侧对齐的——BGE-M3 的有效上下文对中文大约
    是这个量级，再长召回精度掉得明显；太短则一条产品参数表会被拆散。
    """

    max_chars: int = 1200
    min_chars: int = 180
    overlap_chars: int = 120
    # 原子块（表格/代码）允许突破 max_chars 的上限，超过才按行切
    hard_max_chars: int = 2400
    # 标题层级深于此值就不再细分，避免 chunk 碎成一地
    max_heading_depth: int = 4


@dataclass
class Chunk:
    """一个待入库的切片。与 kb_manager.KBChunk 解耦，便于单独测试。"""

    title: str                       # 面包屑：文件名 > 一级标题 > 二级标题
    content: str
    heading_path: list[str] = field(default_factory=list)
    index: int = 0
    page_label: str = ""
    char_start: int = 0
    char_end: int = 0
    metadata: dict = field(default_factory=dict)

    def searchable_text(self) -> str:
        return f"{self.title}\n{self.content}"


# --------------------------------------------------------------------------
# 块级解析
# --------------------------------------------------------------------------

_HEADING_RE = re.compile(r"^(#{1,6})\s+(.*\S)\s*$")
_FENCE_RE = re.compile(r"^\s*(```|~~~)")
_TABLE_ROW_RE = re.compile(r"^\s*\|.*\|\s*$")
_TABLE_SEP_RE = re.compile(r"^\s*\|[\s:|-]+\|\s*$")
_LIST_RE = re.compile(r"^\s*(?:[-*+]|\d+[.、)])\s+")

# 中文编号标题：「一、技术参数」「1.2 识别性能」「第三章 …」
# PDF/Word 转出来的文本常常没有 # 号，只有这种编号约定
_IMPLICIT_HEADING_RE = re.compile(
    r"^\s*(?:"
    r"第[一二三四五六七八九十百]+[章节部分条]|"
    r"[一二三四五六七八九十]+[、．.]|"
    r"\d+(?:\.\d+){0,2}[、．.\s]"
    r")\s*\S.{0,38}$"
)


@dataclass
class _Block:
    kind: str            # heading | table | code | list | para
    text: str
    level: int = 0       # 仅 heading
    start: int = 0       # 在原文中的字符偏移


def _parse_blocks(text: str) -> list[_Block]:
    """Markdown → 块序列。表格与代码围栏整块保留。"""
    lines = text.split("\n")
    # 每行的起始字符偏移，用来给 chunk 回填页码
    offsets, pos = [], 0
    for line in lines:
        offsets.append(pos)
        pos += len(line) + 1

    blocks: list[_Block] = []
    buf: list[str] = []
    buf_kind = "para"
    buf_start = 0

    def flush() -> None:
        nonlocal buf, buf_kind
        body = "\n".join(buf).strip()
        if body:
            blocks.append(_Block(kind=buf_kind, text=body, start=buf_start))
        buf = []
        buf_kind = "para"

    i = 0
    while i < len(lines):
        line = lines[i]
        stripped = line.strip()

        # --- 代码围栏：整块吞掉 ---
        if _FENCE_RE.match(line):
            flush()
            fence = _FENCE_RE.match(line).group(1)
            start = offsets[i]
            block = [line]
            i += 1
            while i < len(lines):
                block.append(lines[i])
                if lines[i].strip().startswith(fence):
                    i += 1
                    break
                i += 1
            blocks.append(_Block(kind="code", text="\n".join(block), start=start))
            continue

        # --- 标题 ---
        m = _HEADING_RE.match(line)
        if m:
            flush()
            blocks.append(_Block(kind="heading", text=m.group(2),
                                 level=len(m.group(1)), start=offsets[i]))
            i += 1
            continue

        # --- 表格：连续的 | 行 ---
        if _TABLE_ROW_RE.match(line):
            flush()
            start = offsets[i]
            rows = []
            while i < len(lines) and _TABLE_ROW_RE.match(lines[i]):
                rows.append(lines[i])
                i += 1
            blocks.append(_Block(kind="table", text="\n".join(rows), start=start))
            continue

        # --- 空行：段落分隔 ---
        if not stripped:
            flush()
            i += 1
            continue

        # --- 列表 ---
        kind = "list" if _LIST_RE.match(line) else "para"
        if buf and kind != buf_kind:
            flush()
        if not buf:
            buf_start = offsets[i]
            buf_kind = kind
        buf.append(line)
        i += 1

    flush()
    return blocks


def promote_implicit_headings(blocks: list[_Block]) -> list[_Block]:
    """把「一、xxx」「3.2 xxx」这类没有 # 号的短行提升为标题。

    PDF 和 Word 转出来的文本经常一个 # 都没有——Word 里靠字号加粗表达层级，
    PDF 更是只剩坐标。不做这一步，整份文档就是一个巨大的无标题段落，
    切出来的 chunk 全靠字数硬切，引用出处只能写「p.7」，说明不了是哪一节。
    """
    out: list[_Block] = []
    for b in blocks:
        if b.kind == "para" and "\n" not in b.text and _IMPLICIT_HEADING_RE.match(b.text):
            level = 2 if re.match(r"^\s*(?:第[一二三四五六七八九十百]+[章节部分条]|"
                                  r"[一二三四五六七八九十]+[、．.])", b.text) else 3
            out.append(_Block(kind="heading", text=b.text.strip(), level=level, start=b.start))
        else:
            out.append(b)
    return out


# --------------------------------------------------------------------------
# 表格切分
# --------------------------------------------------------------------------

def _split_table(table: str, max_chars: int) -> list[str]:
    """超长表格按行切，每块重复表头。"""
    lines = [l for l in table.split("\n") if l.strip()]
    if len(lines) < 3:
        return [table]
    header, sep, body = lines[0], lines[1], lines[2:]
    if not _TABLE_SEP_RE.match(sep):     # 没有分隔行就不是标准表，整块返回
        return [table]

    head_len = len(header) + len(sep) + 2
    out: list[str] = []
    cur: list[str] = []
    cur_len = head_len
    for row in body:
        if cur and cur_len + len(row) + 1 > max_chars:
            out.append("\n".join([header, sep] + cur))
            cur, cur_len = [], head_len
        cur.append(row)
        cur_len += len(row) + 1
    if cur:
        out.append("\n".join([header, sep] + cur))

    if len(out) > 1:
        out = [t if i == 0 else f"（续表 {i + 1}/{len(out)}）\n{t}" for i, t in enumerate(out)]
    return out


# --------------------------------------------------------------------------
# 长段落切分
# --------------------------------------------------------------------------

_SENT_END = re.compile(r"(?<=[。！？；!?;])\s*")


def _split_long_text(text: str, max_chars: int, overlap: int) -> list[str]:
    """按句边界切长段落，块间保留 overlap 个字符的重叠。

    重叠是为了避免「答案正好跨在切口上」——被切开的那句话在两块里各有一份，
    哪一块被召回都还完整。
    """
    if len(text) <= max_chars:
        return [text]

    sentences = [s for s in _SENT_END.split(text) if s and s.strip()]
    # 单句就超长（没有标点的长表述）：按字数硬切
    if not sentences or max(len(s) for s in sentences) > max_chars:
        step = max(1, max_chars - overlap)
        return [text[i : i + max_chars] for i in range(0, len(text), step)]

    out: list[str] = []
    cur = ""
    for sent in sentences:
        if cur and len(cur) + len(sent) > max_chars:
            out.append(cur.strip())
            tail = cur[-overlap:] if overlap else ""
            # 重叠部分从句边界起，别从半个词切进去
            cut = tail.find("。")
            cur = (tail[cut + 1 :] if 0 <= cut < len(tail) - 1 else tail)
        cur += sent
    if cur.strip():
        out.append(cur.strip())
    return out


# --------------------------------------------------------------------------
# 主流程
# --------------------------------------------------------------------------

def chunk_markdown(
    text: str,
    *,
    source_name: str,
    config: Optional[ChunkingConfig] = None,
    page_spans: Optional[list[PageSpan]] = None,
    root_title: str = "",
) -> list[Chunk]:
    """归一化 Markdown → 切片列表。"""
    cfg = config or ChunkingConfig()
    if not text.strip():
        return []

    blocks = promote_implicit_headings(_parse_blocks(text))
    root = root_title or source_name

    chunks: list[Chunk] = []
    heading_stack: list[tuple[int, str]] = []      # [(level, title)]
    pending: list[_Block] = []
    pending_path: list[str] = []
    pending_start = 0

    def current_path() -> list[str]:
        return [root] + [t for _, t in heading_stack]

    def emit() -> None:
        """把 pending 里的块按大小约束落成若干 chunk。"""
        nonlocal pending, pending_start
        if not pending:
            return
        path = pending_path or [root]
        title = " > ".join(path)

        # 每个 unit 都要带上自己在原文中的区间，否则同一节切出的多个 chunk
        # 会共用整节的区间，页码全都回填成「p.1-4」这种覆盖全文的假范围。
        units: list[tuple[str, int, int]] = []
        for b in pending:
            end = b.start + len(b.text)
            if b.kind == "table":
                pieces = _split_table(b.text, cfg.hard_max_chars)
            elif b.kind == "code":
                pieces = [b.text]                  # 代码块永不切
            elif len(b.text) > cfg.max_chars:
                pieces = _split_long_text(b.text, cfg.max_chars, cfg.overlap_chars)
            else:
                pieces = [b.text]
            if len(pieces) == 1:
                units.append((pieces[0], b.start, end))
            else:
                # 切开的片段按累计长度线性映射回原区间——用于页码归属足够精确
                pos = b.start
                for piece in pieces:
                    units.append((piece, pos, min(end, pos + len(piece))))
                    pos = min(end, pos + len(piece))

        # 贪心装箱：尽量装满 max_chars，但原子块不拆
        bodies: list[tuple[str, int, int]] = []
        cur, cur_start, cur_end = "", pending_start, pending_start
        for text_unit, u_start, u_end in units:
            if cur and len(cur) + len(text_unit) + 2 > cfg.max_chars:
                bodies.append((cur, cur_start, cur_end))
                cur, cur_start, cur_end = text_unit, u_start, u_end
            else:
                if not cur:
                    cur, cur_start = text_unit, u_start
                else:
                    cur = f"{cur}\n\n{text_unit}"
                cur_end = max(cur_end, u_end)
        if cur:
            bodies.append((cur, cur_start, cur_end))

        for body, b_start, b_end in bodies:
            chunks.append(Chunk(
                title=title,
                content=body.strip(),
                heading_path=list(path),
                char_start=b_start,
                char_end=max(b_end, b_start + 1),
                metadata={"source_name": source_name},
            ))
        pending = []

    for b in blocks:
        if b.kind == "heading":
            emit()
            level = min(b.level, cfg.max_heading_depth)
            while heading_stack and heading_stack[-1][0] >= level:
                heading_stack.pop()
            heading_stack.append((level, b.text))
            pending_path = current_path()
            pending_start = b.start
            continue
        if not pending:
            pending_path = current_path()
            pending_start = b.start
        pending.append(b)
    emit()

    chunks = _merge_small(chunks, cfg)

    # 回填页码与序号
    for i, c in enumerate(chunks):
        c.index = i
        if page_spans:
            _apply_page_label(c, page_spans)
        c.metadata["heading_path"] = list(c.heading_path)
    return chunks


def _apply_page_label(chunk: Chunk, page_spans: list[PageSpan]) -> None:
    """按 chunk 覆盖的字符区间标页码。跨页时标成 `p.2-3`。

    合并过的 chunk 可能横跨两三页，只标起始页会让销售翻到那一页却找不到
    被引用的那句话。
    """
    covered = [s for s in page_spans
               if s.start < max(chunk.char_end, chunk.char_start + 1) and s.end > chunk.char_start]
    if not covered:
        covered = [page_spans[-1] if chunk.char_start >= page_spans[-1].start else page_spans[0]]

    first, last = covered[0], covered[-1]
    chunk.metadata["page"] = first.number
    if first.number == last.number:
        chunk.page_label = first.label
        return
    chunk.metadata["page_end"] = last.number
    # "p.2" + "p.4" -> "p.2-4"；工作表这类非数字标签就并列写
    m1, m2 = re.search(r"(\d+)$", first.label), re.search(r"(\d+)$", last.label)
    if m1 and m2:
        chunk.page_label = f"{first.label}-{m2.group(1)}"
    else:
        chunk.page_label = f"{first.label}、{last.label}"


def _merge_small(chunks: list[Chunk], cfg: ChunkingConfig) -> list[Chunk]:
    """合并过短的相邻 chunk——**只在标题路径完全相同时**合并。

    曾经放宽到「同一父标题下即可合并」，结果 SR300-W40 那一节偏短时会被并进
    SR100-S8，合并块只保留前者的标题：检索「SR100-S8 的防护等级」命中这一块，
    引用出处却标成 SR300-W40 —— 正是本项目最不能出的那类错（Harness C 要求
    每条参数可回溯到具体型号）。

    代价是结构性的小块（PPT 的分隔页、只有标题的小节）会各自成块，索引里多几十
    条短 chunk。这个代价是划算的：短块顶多稀释一点召回，错引用是硬伤。
    """
    if not chunks:
        return []
    out: list[Chunk] = [chunks[0]]
    for c in chunks[1:]:
        prev = out[-1]
        if (prev.heading_path == c.heading_path
                and len(prev.content) < cfg.min_chars
                and len(prev.content) + len(c.content) <= cfg.max_chars):
            prev.content = f"{prev.content}\n\n{c.content}".strip()
            # 保留**前一块**的标题路径：它更具体，且 chunk 确实从那里开始。
            # 退到父标题会让引用出处从「幻灯片 1」退化成文件名，白丢一层定位。
            prev.char_end = max(prev.char_end, c.char_end)
            prev.metadata["merged_count"] = prev.metadata.get("merged_count", 1) + 1
            continue
        out.append(c)
    return out


def chunk_document(
    doc: LoadedDocument, *, config: Optional[ChunkingConfig] = None
) -> list[Chunk]:
    """LoadedDocument → 切片。页码/工作表名会被带进 metadata 供引用。"""
    chunks = chunk_markdown(
        doc.text,
        source_name=doc.source_name,
        config=config,
        page_spans=doc.page_spans,
        root_title=doc.source_name,
    )
    for c in chunks:
        c.metadata["doc_type"] = doc.doc_type
        c.metadata.setdefault("extractor", doc.metadata.get("extractor", ""))
    return chunks


def citation_of(chunk: Chunk) -> str:
    """方案 PPT 上的「内容依据」文案。

    带页码的（PDF/PPT/Excel）优先标页，销售拿着方案能直接翻到原文那一页——
    Harness C 维度要求每条事实可回溯，指到文件名是不够的。
    """
    parts = [chunk.metadata.get("source_name", "")]
    if chunk.page_label:
        parts.append(chunk.page_label)
    # 跳过第一段（文件名本身，已在 parts[0]）
    tail = [h for h in chunk.heading_path[1:] if h]
    # PPT/Excel 的标题本身就是「幻灯片 3」「工作表：销售明细」，与页标签同源，
    # 再拼一次会得到「幻灯片 1-4 幻灯片 1」这种自我重复的出处
    if tail and not _overlaps(tail[-1], chunk.page_label):
        parts.append(tail[-1])
    return " ".join(p for p in parts if p).strip()


def _overlaps(heading: str, page_label: str) -> bool:
    if not page_label:
        return False
    head = re.sub(r"[\s：:，,、]+", "", heading)
    label = re.sub(r"[\s：:，,、]+", "", page_label)
    stem = re.sub(r"[\d.\-]+$", "", label)          # "幻灯片1-4" -> "幻灯片"
    return bool(stem) and stem in head


def iter_chunks(docs: Iterable[LoadedDocument],
                config: Optional[ChunkingConfig] = None) -> list[Chunk]:
    out: list[Chunk] = []
    for doc in docs:
        out.extend(chunk_document(doc, config=config))
    return out
