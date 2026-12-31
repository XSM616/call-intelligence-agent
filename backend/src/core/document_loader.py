"""多格式文档加载：PDF / Word / PPT / Excel / Markdown / 纯文本 / CSV → 归一化 Markdown。

为什么统一转成 Markdown 而不是纯文本：下游（kb_manager 的三个专用解析器、
chunking 的通用切块器）全部依赖**结构**——标题层级决定 chunk 边界，表格决定
产品参数能不能整块引用。纯文本会把这些结构全丢掉，切出来的 chunk 就只能靠
字数硬切，方案里的「内容依据：产品知识库 SR400」也就无从指起。

依赖策略（对齐项目的 provider 降级哲学）：

    格式        实现                                额外依赖
    --------    --------------------------------    ------------------
    .docx       stdlib zipfile + ElementTree         无
    .xlsx       stdlib zipfile + ElementTree         无
    .pptx       python-pptx                          已是项目必需依赖
    .pdf        pdfplumber > pypdf                   需装其一（唯一硬缺口）
    .md/.txt    直接读                               无
    .csv/.tsv   stdlib csv                           无
    图片         OCR（见 core/ocr.py）                paddleocr（可选）
    扫描件 PDF   pypdfium2 光栅化 → OCR               paddleocr + pypdfium2（可选）

docx/xlsx 本质就是 ZIP 里的 XML，用标准库解析完全够用，不引 python-docx /
openpyxl 是为了让「开发机零配置也能跑通全链路」这条继续成立。PDF 是唯一
做不到的——PDF 里没有"文本流"这种东西，字符是带坐标的绘图指令，必须靠
版面重建算法还原阅读顺序，标准库无解，所以这里给明确的安装提示而不是静默降级。

OCR 是**逐页**兜底而不是整篇兜底：混合型 PDF（正文数字原生 + 夹几页扫描的
签字页/回执）很常见，只对抽不到文本的页做 OCR，比整篇重跑快得多。
没装 OCR 时行为与之前一致——报错并给安装命令，绝不静默返回空文本。

旧版二进制格式（.doc/.ppt/.xls）是 OLE 复合文档，与 OOXML 完全无关，
本模块不做支持，识别到会给出转换提示（见 LEGACY_HINT）。
"""

from __future__ import annotations

import csv
import difflib
import io
import logging
import re
import zipfile
from dataclasses import dataclass, field
from pathlib import Path
from typing import Optional
from xml.etree import ElementTree as ET

logger = logging.getLogger(__name__)

# --------------------------------------------------------------------------
# 类型
# --------------------------------------------------------------------------

TEXT_EXTS = {".md", ".markdown", ".txt", ".text"}
TABLE_EXTS = {".csv", ".tsv"}
OOXML_EXTS = {".docx", ".docm", ".pptx", ".pptm", ".xlsx", ".xlsm"}
PDF_EXTS = {".pdf"}
IMAGE_EXTS = {".png", ".jpg", ".jpeg", ".bmp", ".webp", ".tif", ".tiff", ".gif"}
SUPPORTED_EXTS = TEXT_EXTS | TABLE_EXTS | OOXML_EXTS | PDF_EXTS | IMAGE_EXTS

LEGACY_EXTS = {".doc": "docx", ".ppt": "pptx", ".xls": "xlsx"}
LEGACY_HINT = (
    "{ext} 是 Office 2003 的二进制格式（OLE 复合文档），与 .{new} 的 XML 结构完全不同，"
    "本项目不解析。请用 Office/WPS/LibreOffice 另存为 .{new} 后重试：\n"
    "  soffice --headless --convert-to {new} <文件>"
)


@dataclass
class PageSpan:
    """页/幻灯片/工作表在归一化文本中的字符区间——供切块器回填页码。"""

    number: int
    label: str          # "p.3" / "幻灯片 3" / "工作表 销售明细"
    start: int
    end: int


@dataclass
class LoadedDocument:
    """一份被归一化成 Markdown 的文档。"""

    text: str
    source_name: str
    doc_type: str
    path: Optional[Path] = None
    page_spans: list[PageSpan] = field(default_factory=list)
    metadata: dict = field(default_factory=dict)
    warnings: list[str] = field(default_factory=list)

    def page_of(self, offset: int) -> Optional[PageSpan]:
        """给定字符偏移落在哪一页——切块器用它给 chunk 标页码。"""
        for span in self.page_spans:
            if span.start <= offset < span.end:
                return span
        return self.page_spans[-1] if self.page_spans else None

    @property
    def is_empty(self) -> bool:
        return not self.text.strip()


class DocumentLoadError(RuntimeError):
    """加载失败。消息面向使用者，说清「为什么」和「怎么办」。"""


# --------------------------------------------------------------------------
# 编码
# --------------------------------------------------------------------------

_ENCODINGS = ("utf-8-sig", "utf-8", "gb18030", "big5", "latin-1")


def read_text_best_effort(path: Path) -> str:
    """按常见编码依次尝试。国内客户给的 txt/csv 十有八九是 GB18030。"""
    raw = path.read_bytes()
    for enc in _ENCODINGS:
        try:
            return raw.decode(enc)
        except UnicodeDecodeError:
            continue
    return raw.decode("utf-8", errors="replace")


# --------------------------------------------------------------------------
# Markdown 小工具
# --------------------------------------------------------------------------

def _md_escape_cell(value: str) -> str:
    """表格单元格里的竖线和换行会破坏 Markdown 表格结构。"""
    return value.replace("|", "\\|").replace("\n", " ").strip()


def rows_to_markdown_table(rows: list[list[str]]) -> str:
    """二维数组 → Markdown 表格。首行当表头。

    列数不齐是常态（合并单元格、稀疏行），按最宽的一行补齐，否则渲染出来
    的表格会串列。
    """
    rows = [r for r in rows if any(str(c).strip() for c in r)]
    if not rows:
        return ""
    width = max(len(r) for r in rows)
    norm = [[_md_escape_cell(str(c)) for c in r] + [""] * (width - len(r)) for r in rows]

    header, body = norm[0], norm[1:]
    # 表头整行为空时补占位，否则 Markdown 表格不成立
    header = [h or f"列{i + 1}" for i, h in enumerate(header)]
    out = ["| " + " | ".join(header) + " |",
           "| " + " | ".join(["---"] * width) + " |"]
    out += ["| " + " | ".join(r) + " |" for r in body]
    return "\n".join(out)


def _clean(text: str) -> str:
    """收敛空白：去行尾空格、连续空行压到两行、统一换行符。"""
    text = text.replace("\r\n", "\n").replace("\r", "\n")
    text = "\n".join(line.rstrip() for line in text.split("\n"))
    text = re.sub(r"\n{3,}", "\n\n", text)
    return text.strip()


_PAGE_SEP = "\n\n"


def assemble_pages(pages: list[tuple[str, str]]) -> tuple[str, list[PageSpan]]:
    """[(页标签, 页文本)] → (拼好的正文, 精确的页区间)。

    必须在**清洗之后**再算偏移量：之前是先算 span 再对整篇 _clean()，
    压空行会让所有偏移集体前移，结果每个 chunk 的页码都回填成 p.1。
    """
    text_parts: list[str] = []
    spans: list[PageSpan] = []
    offset = 0
    for number, (label, body) in enumerate(pages, start=1):
        body = _clean(body)
        if not body:
            continue
        if text_parts:
            offset += len(_PAGE_SEP)
        text_parts.append(body)
        spans.append(PageSpan(number=number, label=label,
                              start=offset, end=offset + len(body)))
        offset += len(body)
    return _PAGE_SEP.join(text_parts), spans


# --------------------------------------------------------------------------
# 页眉页脚剥离
# --------------------------------------------------------------------------

# 「第 3 页」「- 3 -」「3 / 12」「Page 3 of 12」这类纯页码行
_PAGE_NUMBER_RE = re.compile(
    r"^\s*(?:第\s*\d+\s*[页頁](?:\s*[/／共]\s*\d+\s*[页頁]?)?|"
    r"[-—–]\s*\d+\s*[-—–]|\d+\s*[/／]\s*\d+|"
    r"[Pp]age\s+\d+(?:\s+of\s+\d+)?|\d{1,4})\s*$"
)


def strip_page_furniture(pages: list[tuple[str, str]],
                         min_pages: int = 3,
                         ratio: float = 0.6) -> list[tuple[str, str]]:
    """剥掉在多数页上重复出现的页眉/页脚。

    不做这一步，「模拟数据 · 仅用于…测试」「第 N 页」会混进每一个 chunk：
    既稀释了向量（每块都带一段完全相同的噪声），又让 BM25 把页眉词当成
    高频有效词，检索质量肉眼可见地掉。

    判据保守——只看每页首尾各 2 行，且要求该行在 ≥60% 的页面上出现过，
    正文里偶然重复的句子不会被误删。
    """
    if len(pages) < min_pages:
        return pages

    from collections import Counter

    # 聚类计数，而不是精确计数：OCR 出来的页眉每页未必逐字相同（实测同一句
    # 页眉在某页少认了一个「销」字），精确计数会把它拆成两个各计 1 次的键，
    # 谁都够不到阈值，结果一行也剥不掉。
    clusters: list[str] = []

    def cluster_of(key: str) -> str:
        for c in clusters:
            if (abs(len(key) - len(c)) <= max(2, len(c) // 8)
                    and difflib.SequenceMatcher(None, key, c).ratio() >= 0.85):
                return c
        clusters.append(key)
        return key

    counter: Counter[str] = Counter()
    for _, body in pages:
        lines = [_furniture_key(l) for l in body.split("\n") if l.strip()]
        # 太短的行不可能是页眉页脚，但**可能是说话人标签**：实测「销售」独占一行
        # 出现在两页边缘，正好撞上阈值，差点被当页眉整行删掉。
        lines = [l for l in lines if len(l) >= _MIN_FURNITURE_LEN]
        edge = {*lines[:2], *lines[-2:]}
        counter.update({cluster_of(k) for k in edge})

    threshold = max(min_pages - 1, int(len(pages) * ratio))
    boilerplate = {line for line, n in counter.items() if n >= threshold and len(line) < 80}
    if not boilerplate:
        return pages

    def is_furniture(raw: str) -> bool:
        text = raw.strip()
        if not text or _PAGE_NUMBER_RE.match(text):
            return True
        key = _furniture_key(text)
        if not key or len(key) < _MIN_FURNITURE_LEN:
            return False
        return any(
            key == b or (abs(len(key) - len(b)) <= max(2, len(b) // 8)
                         and difflib.SequenceMatcher(None, key, b).ratio() >= 0.85)
            for b in boilerplate
        )

    out: list[tuple[str, str]] = []
    for label, body in pages:
        lines = body.split("\n")
        # 只从两端剥，中间同样的文字不动
        i, j = 0, len(lines) - 1
        while i <= j and is_furniture(lines[i]):
            i += 1
        while j >= i and is_furniture(lines[j]):
            j -= 1
        stripped = "\n".join(lines[i : j + 1])
        # 护栏：页眉页脚只是页面的一小部分，剥完把整页剥空说明判定错了
        # ——多半是几页正文本身高度相似被聚成了一类。这种情况整页原样保留，
        # 宁可留一行页眉，也不能把正文删掉。
        out.append((label, body if body.strip() and not stripped.strip() else stripped))
    return out


_MIN_FURNITURE_LEN = 6
"""页眉页脚的最小长度（归一化后）。低于此长度的短行不参与判定——
说话人标签「销售」「客户」正好是这种，误删会毁掉整篇的说话人归属。"""


def _furniture_key(line: str) -> str:
    """页眉页脚比对用的归一化键：去掉空白和分隔标点，只留实义字符。"""
    return re.sub(r"[\s·・.。，,、|/\\_—–-]+", "", line.strip())


# --------------------------------------------------------------------------
# DOCX —— stdlib zipfile + ElementTree
# --------------------------------------------------------------------------

_W = "{http://schemas.openxmlformats.org/wordprocessingml/2006/main}"

# 「Heading 1」「heading1」「标题 1」以及 outlineLvl 都可能表达同一件事
_HEADING_STYLE_RE = re.compile(r"^(?:heading|标题)\s*([1-9])$", re.IGNORECASE)


def _docx_para_text(para: ET.Element) -> str:
    """一个 w:p 的可见文本。制表符转空格，w:br 转换行。"""
    parts: list[str] = []
    for node in para.iter():
        tag = node.tag
        if tag == f"{_W}t":
            parts.append(node.text or "")
        elif tag == f"{_W}tab":
            parts.append("\t")
        elif tag in (f"{_W}br", f"{_W}cr"):
            parts.append("\n")
    return "".join(parts).strip()


def _docx_heading_level(para: ET.Element) -> int:
    """0 = 正文，1..9 = 标题层级。"""
    ppr = para.find(f"{_W}pPr")
    if ppr is None:
        return 0
    style = ppr.find(f"{_W}pStyle")
    if style is not None:
        val = (style.get(f"{_W}val") or "").strip()
        m = _HEADING_STYLE_RE.match(val)
        if m:
            return int(m.group(1))
        if val.lower() in ("title", "标题"):
            return 1
    outline = ppr.find(f"{_W}outlineLvl")
    if outline is not None:
        try:  # outlineLvl 从 0 起算
            return min(9, int(outline.get(f"{_W}val", "9")) + 1)
        except ValueError:
            return 0
    return 0


def _docx_is_list_item(para: ET.Element) -> bool:
    ppr = para.find(f"{_W}pPr")
    return ppr is not None and ppr.find(f"{_W}numPr") is not None


def _docx_table_to_rows(tbl: ET.Element) -> list[list[str]]:
    rows: list[list[str]] = []
    for tr in tbl.findall(f"{_W}tr"):
        cells: list[str] = []
        for tc in tr.findall(f"{_W}tc"):
            texts = [_docx_para_text(p) for p in tc.findall(f"{_W}p")]
            cells.append(" ".join(t for t in texts if t))
        rows.append(cells)
    return rows


def load_docx(path: Path) -> LoadedDocument:
    try:
        with zipfile.ZipFile(path) as zf:
            xml = zf.read("word/document.xml")
    except KeyError as exc:
        raise DocumentLoadError(
            f"{path.name} 不是有效的 .docx（缺 word/document.xml）。"
            "如果它其实是改了扩展名的旧版 .doc，请另存为 .docx。"
        ) from exc
    except zipfile.BadZipFile as exc:
        raise DocumentLoadError(
            f"{path.name} 不是 ZIP 容器，无法作为 .docx 解析。"
            "旧版 .doc 二进制格式请先转换为 .docx。"
        ) from exc

    root = ET.fromstring(xml)
    body = root.find(f"{_W}body")
    if body is None:
        return LoadedDocument(text="", source_name=path.name, doc_type="docx", path=path)

    blocks: list[str] = []
    for child in body:
        if child.tag == f"{_W}p":
            text = _docx_para_text(child)
            if not text:
                continue
            level = _docx_heading_level(child)
            if level:
                blocks.append(f"{'#' * min(level, 6)} {text}")
            elif _docx_is_list_item(child):
                blocks.append(f"- {text}")
            else:
                blocks.append(text)
        elif child.tag == f"{_W}tbl":
            table = rows_to_markdown_table(_docx_table_to_rows(child))
            if table:
                blocks.append(table)

    text = _clean("\n\n".join(blocks))
    return LoadedDocument(
        text=text,
        source_name=path.name,
        doc_type="docx",
        path=path,
        metadata={"extractor": "stdlib-xml", "block_count": len(blocks)},
    )


# --------------------------------------------------------------------------
# XLSX —— stdlib zipfile + ElementTree
# --------------------------------------------------------------------------

_S = "{http://schemas.openxmlformats.org/spreadsheetml/2006/main}"
_R = "{http://schemas.openxmlformats.org/officeDocument/2006/relationships}"
_PR = "{http://schemas.openxmlformats.org/package/2006/relationships}"

# 内置日期格式号（ECMA-376 §18.8.30）。自定义格式靠 y/m/d 字面判断。
_BUILTIN_DATE_FMTS = set(range(14, 23)) | {27, 30, 36} | set(range(45, 48)) | set(range(50, 59))
_EXCEL_EPOCH_DAYS = 25569  # 1970-01-01 在 Excel 1900 历中的序列号


def _col_index(ref: str) -> int:
    """单元格引用 A1 / BC12 → 0 起算的列号。稀疏行要靠它对齐。"""
    idx = 0
    for ch in ref:
        if not ch.isalpha():
            break
        idx = idx * 26 + (ord(ch.upper()) - 64)
    return max(0, idx - 1)


def _xlsx_shared_strings(zf: zipfile.ZipFile) -> list[str]:
    try:
        root = ET.fromstring(zf.read("xl/sharedStrings.xml"))
    except KeyError:
        return []
    out: list[str] = []
    for si in root.findall(f"{_S}si"):
        # <si><t>..</t></si> 或富文本 <si><r><t>..</t></r>...
        out.append("".join(t.text or "" for t in si.iter(f"{_S}t")))
    return out


def _xlsx_date_style_ids(zf: zipfile.ZipFile) -> set[int]:
    """哪些 cellXfs 索引是日期格式。

    不做这一步的话，Excel 里的「2026-08-24」在 XML 里就是裸数字 46258，
    入库后既检索不到也没法当证据引用。
    """
    try:
        root = ET.fromstring(zf.read("xl/styles.xml"))
    except KeyError:
        return set()

    custom: dict[int, str] = {}
    fmts = root.find(f"{_S}numFmts")
    if fmts is not None:
        for f in fmts.findall(f"{_S}numFmt"):
            try:
                custom[int(f.get("numFmtId", "-1"))] = f.get("formatCode", "")
            except ValueError:
                continue

    date_ids: set[int] = set()
    xfs = root.find(f"{_S}cellXfs")
    if xfs is None:
        return date_ids
    for i, xf in enumerate(xfs.findall(f"{_S}xf")):
        try:
            fmt_id = int(xf.get("numFmtId", "0"))
        except ValueError:
            continue
        code = custom.get(fmt_id, "")
        if fmt_id in _BUILTIN_DATE_FMTS or re.search(r"[yY]{2,}|[dD]{2}|[mM]{3,}", code):
            date_ids.add(i)
    return date_ids


def _excel_serial_to_date(value: float) -> str:
    """Excel 序列号 → ISO 日期。含 1900 闰年 bug 的补偿（>=60 要减 1 天）。"""
    import datetime as _dt

    days = int(value)
    if days >= 60:
        days -= 1
    try:
        date = _dt.date(1899, 12, 31) + _dt.timedelta(days=days)
    except (OverflowError, ValueError):
        return str(value)
    frac = value - int(value)
    if frac > 1e-9:
        seconds = int(round(frac * 86400))
        h, rem = divmod(seconds, 3600)
        m, s = divmod(rem, 60)
        return f"{date.isoformat()} {h:02d}:{m:02d}:{s:02d}"
    return date.isoformat()


def _fmt_number(text: str) -> str:
    """数字去掉无意义的 .0，保持和人在 Excel 里看到的一致。"""
    try:
        f = float(text)
    except ValueError:
        return text
    return str(int(f)) if f.is_integer() and abs(f) < 1e15 else f"{f:g}"


def _xlsx_sheet_rows(
    zf: zipfile.ZipFile, part: str, shared: list[str], date_styles: set[int]
) -> list[list[str]]:
    root = ET.fromstring(zf.read(part))
    data = root.find(f"{_S}sheetData")
    if data is None:
        return []

    rows: list[list[str]] = []
    for row in data.findall(f"{_S}row"):
        cells: dict[int, str] = {}
        for c in row.findall(f"{_S}c"):
            ctype = c.get("t", "n")
            if ctype == "inlineStr":
                is_node = c.find(f"{_S}is")
                text = "".join(t.text or "" for t in is_node.iter(f"{_S}t")) if is_node is not None else ""
            else:
                v = c.find(f"{_S}v")
                text = v.text or "" if v is not None else ""
                if ctype == "s":                       # 共享字符串表索引
                    try:
                        text = shared[int(text)]
                    except (ValueError, IndexError):
                        text = ""
                elif ctype in ("n", "") and text:      # 数字 —— 可能其实是日期
                    try:
                        style = int(c.get("s", "-1"))
                    except ValueError:
                        style = -1
                    text = (_excel_serial_to_date(float(text))
                            if style in date_styles and _is_float(text)
                            else _fmt_number(text))
                elif ctype == "b":
                    text = "TRUE" if text == "1" else "FALSE"
            if text:
                cells[_col_index(c.get("r", "A1"))] = text
        rows.append([cells.get(i, "") for i in range(max(cells) + 1)] if cells else [])
    return rows


def _is_float(text: str) -> bool:
    try:
        float(text)
        return True
    except ValueError:
        return False


def load_xlsx(path: Path) -> LoadedDocument:
    try:
        zf = zipfile.ZipFile(path)
    except zipfile.BadZipFile as exc:
        raise DocumentLoadError(
            f"{path.name} 不是 ZIP 容器，无法作为 .xlsx 解析。"
            "旧版 .xls 请先另存为 .xlsx。"
        ) from exc

    with zf:
        shared = _xlsx_shared_strings(zf)
        date_styles = _xlsx_date_style_ids(zf)

        # sheet 名 → 实际 XML 分部，要走一层 rels 映射
        rels: dict[str, str] = {}
        try:
            rel_root = ET.fromstring(zf.read("xl/_rels/workbook.xml.rels"))
            for rel in rel_root.findall(f"{_PR}Relationship"):
                target = rel.get("Target", "")
                rels[rel.get("Id", "")] = (
                    target[1:] if target.startswith("/") else f"xl/{target.lstrip('./')}"
                )
        except KeyError:
            pass

        try:
            wb = ET.fromstring(zf.read("xl/workbook.xml"))
        except KeyError as exc:
            raise DocumentLoadError(f"{path.name} 缺 xl/workbook.xml，不是有效的 .xlsx") from exc

        pages: list[tuple[str, str]] = []
        sheet_names: list[str] = []

        sheets_node = wb.find(f"{_S}sheets")
        for i, sheet in enumerate(sheets_node.findall(f"{_S}sheet") if sheets_node is not None else []):
            name = sheet.get("name", f"Sheet{i + 1}")
            part = rels.get(sheet.get(f"{_R}id", ""), f"xl/worksheets/sheet{i + 1}.xml")
            if part not in zf.namelist():
                continue
            rows = _xlsx_sheet_rows(zf, part, shared, date_styles)
            table = rows_to_markdown_table(rows)
            if not table:
                continue
            sheet_names.append(name)
            # 每个工作表一个二级标题——切块器据此天然按表分块
            pages.append((f"工作表 {name}", f"## 工作表：{name}\n\n{table}"))

    text, spans = assemble_pages(pages)
    return LoadedDocument(
        text=text,
        source_name=path.name,
        doc_type="xlsx",
        path=path,
        page_spans=spans,
        metadata={"extractor": "stdlib-xml", "sheet_names": sheet_names,
                  "sheet_count": len(sheet_names)},
    )


# --------------------------------------------------------------------------
# PPTX —— python-pptx（项目必需依赖，PPT 渲染那侧已经在用）
# --------------------------------------------------------------------------

def load_pptx(path: Path) -> LoadedDocument:
    try:
        from pptx import Presentation  # type: ignore
    except ImportError as exc:  # pragma: no cover —— requirements 里是必需依赖
        raise DocumentLoadError(
            "解析 .pptx 需要 python-pptx：pip install python-pptx"
        ) from exc

    try:
        prs = Presentation(str(path))
    except Exception as exc:  # python-pptx 抛的异常类型不稳定
        raise DocumentLoadError(
            f"{path.name} 无法作为 .pptx 打开（{exc}）。旧版 .ppt 请先另存为 .pptx。"
        ) from exc

    pages: list[tuple[str, str]] = []

    for idx, slide in enumerate(prs.slides, start=1):
        title = ""
        try:
            if slide.shapes.title is not None:
                title = (slide.shapes.title.text or "").strip()
        except (AttributeError, ValueError):
            title = ""

        parts: list[str] = [f"## 幻灯片 {idx}" + (f"：{title}" if title else "")]
        for shape in slide.shapes:
            if getattr(shape, "has_table", False):
                rows = [[cell.text for cell in row.cells] for row in shape.table.rows]
                table = rows_to_markdown_table(rows)
                if table:
                    parts.append(table)
                continue
            if not getattr(shape, "has_text_frame", False):
                continue
            text = (shape.text or "").strip()
            if not text or text == title:
                continue
            # 正文占位符里一行一个要点，转成 Markdown 列表保住结构。
            # PPT 里的项目符号是段落属性，但不少模板会把 "•" 直接写进文本，
            # 不剥掉就会变成 "- •  正文" 这种双重符号。
            lines = [_strip_bullet(l) for l in text.splitlines() if l.strip()]
            lines = [l for l in lines if l]
            if not lines:
                continue
            parts.append("\n".join(f"- {l}" for l in lines) if len(lines) > 1 else lines[0])

        # 备注页常常写着讲解口径，对 RAG 很有价值
        try:
            if slide.has_notes_slide:
                notes = (slide.notes_slide.notes_text_frame.text or "").strip()
                if notes:
                    parts.append(f"> 备注：{notes}")
        except (AttributeError, ValueError):
            pass

        pages.append((f"幻灯片 {idx}", "\n\n".join(parts)))

    text, spans = assemble_pages(pages)
    return LoadedDocument(
        text=text,
        source_name=path.name,
        doc_type="pptx",
        path=path,
        page_spans=spans,
        metadata={"extractor": "python-pptx", "slide_count": len(spans)},
    )


_BULLET_CHARS = "•▪●◦‣·∙*・>"


def _strip_bullet(line: str) -> str:
    return line.strip().lstrip(_BULLET_CHARS).strip()


# --------------------------------------------------------------------------
# PDF —— pdfplumber 优先（能抽表格），pypdf 兜底
# --------------------------------------------------------------------------

PDF_INSTALL_HINT = (
    "解析 PDF 需要额外依赖（标准库无法还原 PDF 的阅读顺序）。二选一：\n"
    "  pip install pdfplumber   # 推荐，能把表格抽成 Markdown\n"
    "  pip install pypdf        # 更轻，只抽文本"
)


def _pdf_with_pdfplumber(path: Path) -> Optional[LoadedDocument]:
    try:
        import pdfplumber  # type: ignore
    except ImportError:
        return None

    pages: list[tuple[str, str]] = []
    with pdfplumber.open(str(path)) as pdf:
        for idx, page in enumerate(pdf.pages, start=1):
            parts: list[str] = []
            text = (page.extract_text() or "").strip()
            if text:
                parts.append(text)
            for table in page.extract_tables() or []:
                rows = [[(c or "") for c in row] for row in table]
                md = rows_to_markdown_table(rows)
                if md:
                    parts.append(md)
            pages.append((f"p.{idx}", "\n\n".join(parts)))

    text, spans = assemble_pages(strip_page_furniture(pages))
    return LoadedDocument(
        text=text,
        source_name=path.name,
        doc_type="pdf",
        path=path,
        page_spans=spans,
        metadata={"extractor": "pdfplumber", "page_count": len(pages)},
    )


def _pdf_with_pypdf(path: Path) -> Optional[LoadedDocument]:
    try:
        from pypdf import PdfReader  # type: ignore
    except ImportError:
        try:
            from PyPDF2 import PdfReader  # type: ignore
        except ImportError:
            return None

    reader = PdfReader(str(path))
    pages: list[tuple[str, str]] = []
    for idx, page in enumerate(reader.pages, start=1):
        try:
            text = (page.extract_text() or "").strip()
        except Exception:            # 个别损坏页不该让整份文档失败
            logger.warning("PDF 第 %d 页解析失败，跳过：%s", idx, path.name)
            text = ""
        pages.append((f"p.{idx}", text))

    text, spans = assemble_pages(strip_page_furniture(pages))
    return LoadedDocument(
        text=text,
        source_name=path.name,
        doc_type="pdf",
        path=path,
        page_spans=spans,
        metadata={"extractor": "pypdf", "page_count": len(pages)},
    )


def load_pdf(path: Path) -> LoadedDocument:
    # 先问文档解析 provider：装了 MinerU 就走版面分析那条路（标题层级、
    # 表格结构、页码都是它直接给的，比事后启发式推断准得多）。
    parsed = _with_doc_parser(path)
    if parsed is not None:
        return parsed

    doc = _pdf_with_pdfplumber(path) or _pdf_with_pypdf(path)
    if doc is None:
        raise DocumentLoadError(f"{path.name}：{PDF_INSTALL_HINT}")

    # 逐页判断要不要 OCR。混合型 PDF 很常见——正文是数字原生的，
    # 中间夹几页扫描的签字页/回执，只对空白页做 OCR 比整篇重跑快得多。
    blank = _blank_pages(path, doc)
    if blank:
        doc = _ocr_pdf_pages(path, doc, blank)

    if doc.is_empty:
        doc.warnings.append(_empty_pdf_hint(path))
    return doc


def _with_doc_parser(path: Path, doc_type: str = "pdf") -> Optional[LoadedDocument]:
    """走 doc_parser provider（MinerU）。没启用或失败则返回 None 让调用方走老路。

    失败不抛异常而是降级：知识库入库时一份文档解析不了，不该让整个流程停摆；
    退回 pypdf 至少还有平铺文本可用，比什么都没有强。
    """
    from .doc_parser import DocParserUnavailable, get_doc_parser

    parser = get_doc_parser()
    if parser.uses_builtin:
        return None
    try:
        blocks = parser.parse(path)
    except DocParserUnavailable as exc:
        logger.warning("%s 走 %s 解析失败，降级到内置解析器：%s",
                       path.name, parser.provider, exc)
        return None
    except Exception:
        logger.warning("%s 走 %s 解析异常，降级到内置解析器",
                       path.name, parser.provider, exc_info=True)
        return None

    if not blocks:
        return None

    # 块按页归拢 → 复用 assemble_pages，页码/引用链路和其它格式完全一致
    pages: dict[int, list[str]] = {}
    for block in blocks:
        pages.setdefault(block.page, []).append(block.to_markdown())
    ordered = [(f"p.{n}", "\n\n".join(pages[n])) for n in sorted(pages)]

    # 和 pypdf 那条路保持一致：页眉页脚照样要剥。MinerU 会把「第 1 页」
    # 「模拟数据 · 仅用于…测试」当成正常文本块交回来（它没有"这是页眉"的概念），
    # 不剥的话每个 chunk 都带一段相同噪声，向量被稀释、BM25 把页眉词当高频词。
    text, spans = assemble_pages(strip_page_furniture(ordered))
    return LoadedDocument(
        text=text,
        source_name=path.name,
        doc_type=doc_type,
        path=path,
        page_spans=spans,
        metadata={
            "extractor": f"docparser:{parser.provider}",
            "doc_parser": parser.provider,
            "page_count": len(ordered),
            "block_count": len(blocks),
            "table_blocks": sum(1 for b in blocks if b.kind == "table"),
            "heading_blocks": sum(1 for b in blocks if b.level),
        },
    )


def _empty_pdf_hint(path: Path) -> str:
    from .ocr import INSTALL_HINT, get_ocr

    if get_ocr().available:
        return (f"{path.name} 未提取到任何文本，OCR 也没识别出内容。"
                "请确认文件是否为空白页或严重模糊。")
    return f"{path.name} 未提取到任何文本。若是扫描件/图片型 PDF：\n{INSTALL_HINT}"


def _blank_pages(path: Path, doc: LoadedDocument) -> list[int]:
    """哪些页需要 OCR（1 起算）。

    判据不是"整份文档为空"，而是逐页看：某页抽到的文本少于 _MIN_PAGE_CHARS，
    基本可以断定这页是扫描图（数字原生页哪怕只有一行标题也不止这个量）。
    """
    from .ocr import get_ocr

    if not get_ocr().available:
        return []

    total = doc.metadata.get("page_count", len(doc.page_spans))
    if not total:
        return []
    filled = {s.number for s in doc.page_spans
              if (s.end - s.start) >= _MIN_PAGE_CHARS}
    return [n for n in range(1, total + 1) if n not in filled]


_MIN_PAGE_CHARS = 20


def _ocr_pdf_pages(path: Path, doc: LoadedDocument, targets: list[int]) -> LoadedDocument:
    """把指定页光栅化后交给 OCR，与原有文本页合并成新的 LoadedDocument。"""
    from .ocr import OCRUnavailable, get_ocr

    engine = get_ocr()
    # 用引擎自己的 settings，不要再取一次全局：两者可能不是同一份
    # （测试注入、以及将来按请求覆盖配置时），取全局会让 ocr_max_pages 之类的
    # 参数看起来配了却不生效。
    settings = engine.settings
    warnings = list(doc.warnings)

    capped = targets[: settings.ocr_max_pages]
    if len(targets) > len(capped):
        warnings.append(
            f"{path.name} 需 OCR 的页数 {len(targets)} 超过上限 "
            f"{settings.ocr_max_pages}，仅识别前 {len(capped)} 页"
            "（调大 OCR_MAX_PAGES 可放开）"
        )

    try:
        rendered = _rasterize_pdf(path, capped, settings.ocr_dpi)
    except DocumentLoadError as exc:
        warnings.append(str(exc))
        doc.warnings = warnings
        return doc

    # 把原有页文本按页号取出来，OCR 结果填进空页，再整体重排
    existing = {s.number: doc.text[s.start : s.end] for s in doc.page_spans}
    ocr_pages: set[int] = set()
    confidences: list[float] = []

    for page_no, image_path in rendered.items():
        try:
            result = engine.recognize_image(image_path)
        except OCRUnavailable as exc:      # 理论上 available 已经挡住了，兜个底
            warnings.append(str(exc))
            break
        except Exception as exc:           # 单页识别失败不该毁掉整份文档
            logger.warning("OCR 第 %d 页失败：%s", page_no, exc, exc_info=True)
            warnings.append(f"{path.name} 第 {page_no} 页 OCR 失败：{exc}")
            continue
        if result.text.strip():
            existing[page_no] = result.text
            ocr_pages.add(page_no)
            confidences.append(result.confidence)
        warnings.extend(result.warnings)

    total = doc.metadata.get("page_count", len(doc.page_spans))
    pages = [(f"p.{n}", existing.get(n, "")) for n in range(1, total + 1)]
    text, spans = assemble_pages(strip_page_furniture(pages))

    metadata = dict(doc.metadata)
    metadata.update({
        "ocr_pages": sorted(ocr_pages),
        "ocr_engine": engine.provider if ocr_pages else "",
        "ocr_confidence": (sum(confidences) / len(confidences)) if confidences else None,
    })
    return LoadedDocument(
        text=text,
        source_name=doc.source_name,
        doc_type="pdf",
        path=path,
        page_spans=spans,
        metadata=metadata,
        warnings=warnings,
    )


def _rasterize_pdf(path: Path, pages: list[int], dpi: int) -> dict[int, Path]:
    """PDF 指定页 → PNG 文件。返回 {页号: 图片路径}。

    用 pypdfium2：纯 wheel、无系统依赖。pdf2image 要装 poppler 二进制，
    PyMuPDF 是 AGPL，两者都不适合塞进这个项目。
    """
    try:
        import pypdfium2 as pdfium  # type: ignore
    except ImportError as exc:
        raise DocumentLoadError(
            "扫描件 PDF 需要把页面光栅化后再 OCR：pip install pypdfium2"
        ) from exc

    import tempfile

    out: dict[int, Path] = {}
    tmp_dir = Path(tempfile.mkdtemp(prefix="cia_ocr_"))
    scale = max(0.5, dpi / 72.0)
    pdf = pdfium.PdfDocument(str(path))
    try:
        for page_no in pages:
            if page_no < 1 or page_no > len(pdf):
                continue
            image = pdf[page_no - 1].render(scale=scale).to_pil()
            dest = tmp_dir / f"page_{page_no:04d}.png"
            image.save(dest)
            out[page_no] = dest
    finally:
        pdf.close()
    return out


# --------------------------------------------------------------------------
# 图片输入（OCR）
# --------------------------------------------------------------------------

def load_image(path: Path) -> LoadedDocument:
    """图片 → 文本。整张图就是一"页"。

    销售随手拍的白板、客户发来的产品铭牌照片、微信里转发的截图，
    都是这条路径的真实来源。
    """
    from .ocr import OCRUnavailable, get_ocr

    engine = get_ocr()
    try:
        result = engine.recognize_image(path)
    except OCRUnavailable as exc:
        # 没装 OCR，但配了 MinerU 的话它也认图片——两条可选依赖互为备胎，
        # 装了任意一个，图片输入就能用。
        parsed = _with_doc_parser(path, doc_type="image")
        if parsed is not None:
            return parsed
        raise DocumentLoadError(f"{path.name}：{exc}") from exc
    except Exception as exc:
        raise DocumentLoadError(f"{path.name} OCR 失败：{exc}") from exc

    text = _clean(result.text)
    warnings = list(result.warnings)
    if not text:
        warnings.append(f"{path.name} 未识别出文字，请确认图片是否清晰、是否含文本。")

    return LoadedDocument(
        text=text,
        source_name=path.name,
        doc_type="image",
        path=path,
        page_spans=[PageSpan(number=1, label=path.name, start=0, end=len(text))] if text else [],
        metadata={
            "extractor": f"ocr:{result.engine}",
            "ocr_engine": result.engine,
            "ocr_confidence": result.confidence,
            "line_count": len(result.lines),
        },
        warnings=warnings,
    )


# --------------------------------------------------------------------------
# 文本 / CSV
# --------------------------------------------------------------------------

def load_text(path: Path) -> LoadedDocument:
    return LoadedDocument(
        text=_clean(read_text_best_effort(path)),
        source_name=path.name,
        doc_type=path.suffix.lower().lstrip(".") or "txt",
        path=path,
        metadata={"extractor": "plain"},
    )


def load_csv(path: Path) -> LoadedDocument:
    raw = read_text_best_effort(path)
    delimiter = "\t" if path.suffix.lower() == ".tsv" else _sniff_delimiter(raw)
    rows = [list(r) for r in csv.reader(io.StringIO(raw), delimiter=delimiter)]
    table = rows_to_markdown_table(rows)
    text = f"## {path.stem}\n\n{table}" if table else ""
    return LoadedDocument(
        text=_clean(text),
        source_name=path.name,
        doc_type=path.suffix.lower().lstrip("."),
        path=path,
        metadata={"extractor": "stdlib-csv", "row_count": max(0, len(rows) - 1),
                  "delimiter": delimiter},
    )


def _sniff_delimiter(sample: str) -> str:
    try:
        return csv.Sniffer().sniff(sample[:4096], delimiters=",;\t|").delimiter
    except csv.Error:
        return ","


# --------------------------------------------------------------------------
# 统一入口
# --------------------------------------------------------------------------

_LOADERS = {
    ".docx": load_docx, ".docm": load_docx,
    ".xlsx": load_xlsx, ".xlsm": load_xlsx,
    ".pptx": load_pptx, ".pptm": load_pptx,
    ".pdf": load_pdf,
    ".csv": load_csv, ".tsv": load_csv,
    **{ext: load_image for ext in IMAGE_EXTS},
}


def is_supported(path: Path | str) -> bool:
    return Path(path).suffix.lower() in SUPPORTED_EXTS


def load_document(path: Path | str) -> LoadedDocument:
    """任意受支持格式 → 归一化 Markdown。

    失败一律抛 DocumentLoadError，消息里带「怎么办」——这个函数是所有用户
    上传入口的第一道关，报错信息直接会被 API 透传给前端。
    """
    path = Path(path)
    if not path.exists():
        raise DocumentLoadError(f"文件不存在：{path}")
    if path.is_dir():
        raise DocumentLoadError(f"{path} 是目录，不是文件")

    ext = path.suffix.lower()
    if ext in LEGACY_EXTS:
        # 旧版 OLE 二进制格式本模块解析不了，但 MinerU 认——配了就直接走它，
        # 省掉"请先另存为 .docx"这一步人工操作。
        parsed = _with_doc_parser(path, doc_type=ext.lstrip("."))
        if parsed is not None:
            return parsed
        raise DocumentLoadError(LEGACY_HINT.format(ext=ext, new=LEGACY_EXTS[ext]))

    loader = _LOADERS.get(ext)
    if loader is None:
        if ext in TEXT_EXTS or not ext:
            return load_text(path)
        raise DocumentLoadError(
            f"不支持的文件类型 {ext or '（无扩展名）'}。"
            f"当前支持：{'、'.join(sorted(SUPPORTED_EXTS))}"
        )
    return loader(path)


def load_document_bytes(data: bytes, filename: str, tmp_dir: Path) -> LoadedDocument:
    """上传流 → LoadedDocument。

    PDF/OOXML 的解析库都需要可 seek 的真实文件（zipfile 要读中央目录，
    pdfplumber 要随机访问 xref 表），所以统一先落盘再解析，而不是包 BytesIO。
    """
    tmp_dir.mkdir(parents=True, exist_ok=True)
    dest = tmp_dir / Path(filename).name
    dest.write_bytes(data)
    return load_document(dest)
