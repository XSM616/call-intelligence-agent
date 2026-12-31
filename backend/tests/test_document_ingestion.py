"""多格式输入：加载（document_loader）+ 切块（chunking）+ 入库（kb_manager）。

fixture 全部在测试里现造——docx/xlsx 直接按 OOXML 拼 ZIP，PDF 手写字节流。
不放二进制样本文件进仓库，是为了让「这个格式为什么这样解析」在测试里可读，
而不是变成一个打不开的 .docx。
"""

from __future__ import annotations

import sys
import zipfile
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from src.agents.asr_agent import (normalize_transcript_text,  # noqa: E402
                                  parse_transcript_text)
from src.core.chunking import (ChunkingConfig, Chunk, chunk_document,  # noqa: E402
                               chunk_markdown, citation_of)
from src.core.document_loader import (DocumentLoadError, load_document,  # noqa: E402
                                      rows_to_markdown_table, strip_page_furniture)
from src.core.kb_manager import (KBManager, parse_kb_document,  # noqa: E402
                                 parse_product_kb)

# ==========================================================================
# fixture 构造
# ==========================================================================

_CT_DOCX = """<?xml version="1.0" encoding="UTF-8" standalone="yes"?>
<Types xmlns="http://schemas.openxmlformats.org/package/2006/content-types">
<Default Extension="rels" ContentType="application/vnd.openxmlformats-package.relationships+xml"/>
<Default Extension="xml" ContentType="application/xml"/>
<Override PartName="/word/document.xml" ContentType="application/vnd.openxmlformats-officedocument.wordprocessingml.document.main+xml"/>
</Types>"""

_RELS = """<?xml version="1.0" encoding="UTF-8" standalone="yes"?>
<Relationships xmlns="http://schemas.openxmlformats.org/package/2006/relationships">
<Relationship Id="rId1" Type="http://schemas.openxmlformats.org/officeDocument/2006/relationships/officeDocument" Target="{target}"/>
</Relationships>"""

_W_NS = 'xmlns:w="http://schemas.openxmlformats.org/wordprocessingml/2006/main"'


def _p(text: str, style: str | None = None, numbered: bool = False) -> str:
    ppr = ""
    if style or numbered:
        inner = f'<w:pStyle w:val="{style}"/>' if style else ""
        inner += '<w:numPr><w:ilvl w:val="0"/><w:numId w:val="1"/></w:numPr>' if numbered else ""
        ppr = f"<w:pPr>{inner}</w:pPr>"
    return f"<w:p>{ppr}<w:r><w:t>{text}</w:t></w:r></w:p>"


def _tbl(rows: list[list[str]]) -> str:
    out = ["<w:tbl>"]
    for row in rows:
        out.append("<w:tr>")
        for cell in row:
            out.append(f"<w:tc><w:p><w:r><w:t>{cell}</w:t></w:r></w:p></w:tc>")
        out.append("</w:tr>")
    out.append("</w:tbl>")
    return "".join(out)


def make_docx(path: Path) -> Path:
    body = (
        _p("Vision-M1 产品白皮书", style="Heading1")
        + _p("面向工业标签识别的整机方案。")
        + _p("SR300-W40 专业级扫码终端", style="Heading2")
        + _p("物流快递行业主力机型。", numbered=False)
        + _p("识别速度 ≤0.15s/次", numbered=True)
        + _p("防护等级 IP65", numbered=True)
        + _tbl([["参数", "取值"], ["识别码制", "Code128、QR、PDF417"], ["电池", "5000mAh"]])
        + _p("第三章 售后条款", style="Heading1")
        + _p("华东备件仓 4 小时到现场。")
    )
    doc = f'<?xml version="1.0" encoding="UTF-8" standalone="yes"?><w:document {_W_NS}><w:body>{body}</w:body></w:document>'
    with zipfile.ZipFile(path, "w") as zf:
        zf.writestr("[Content_Types].xml", _CT_DOCX)
        zf.writestr("_rels/.rels", _RELS.format(target="word/document.xml"))
        zf.writestr("word/document.xml", doc)
    return path


_S_NS = 'xmlns="http://schemas.openxmlformats.org/spreadsheetml/2006/main"'
_S_R_NS = 'xmlns:r="http://schemas.openxmlformats.org/officeDocument/2006/relationships"'


def make_xlsx(path: Path) -> Path:
    """两个工作表：一个含共享字符串+日期+数字，一个纯文本。"""
    shared = ["型号", "单价", "交付日期", "SR300-W40", "SR100-S8", "客户", "华运物流"]
    ss = (f'<?xml version="1.0" encoding="UTF-8"?><sst {_S_NS} count="{len(shared)}" '
          f'uniqueCount="{len(shared)}">'
          + "".join(f"<si><t>{s}</t></si>" for s in shared) + "</sst>")

    # cellXfs[1] 用内置日期格式 14 —— 用来验证序列号被还原成 ISO 日期
    styles = (f'<?xml version="1.0" encoding="UTF-8"?><styleSheet {_S_NS}>'
              '<cellXfs count="2"><xf numFmtId="0"/><xf numFmtId="14" applyNumberFormat="1"/>'
              "</cellXfs></styleSheet>")

    sheet1 = (f'<?xml version="1.0" encoding="UTF-8"?><worksheet {_S_NS}><sheetData>'
              '<row r="1"><c r="A1" t="s"><v>0</v></c><c r="B1" t="s"><v>1</v></c>'
              '<c r="C1" t="s"><v>2</v></c></row>'
              '<row r="2"><c r="A2" t="s"><v>3</v></c><c r="B2"><v>12800</v></c>'
              '<c r="C2" s="1"><v>44927</v></c></row>'
              '<row r="3"><c r="A3" t="s"><v>4</v></c><c r="B3"><v>3600.0</v></c>'
              '<c r="C3" s="1"><v>45930</v></c></row>'
              "</sheetData></worksheet>")
    # C 列缺失（稀疏行）+ 内联字符串，验证列对齐
    sheet2 = (f'<?xml version="1.0" encoding="UTF-8"?><worksheet {_S_NS}><sheetData>'
              '<row r="1"><c r="A1" t="s"><v>5</v></c><c r="C1" t="inlineStr">'
              "<is><t>备注</t></is></c></row>"
              '<row r="2"><c r="A2" t="s"><v>6</v></c><c r="C2" t="inlineStr">'
              "<is><t>整托批量识别</t></is></c></row>"
              "</sheetData></worksheet>")

    workbook = (f'<?xml version="1.0" encoding="UTF-8"?><workbook {_S_NS} {_S_R_NS}><sheets>'
                '<sheet name="报价明细" sheetId="1" r:id="rId1"/>'
                '<sheet name="客户信息" sheetId="2" r:id="rId2"/></sheets></workbook>')
    wb_rels = ('<?xml version="1.0" encoding="UTF-8"?>'
               '<Relationships xmlns="http://schemas.openxmlformats.org/package/2006/relationships">'
               '<Relationship Id="rId1" Type="http://schemas.openxmlformats.org/officeDocument/2006/relationships/worksheet" Target="worksheets/sheet1.xml"/>'
               '<Relationship Id="rId2" Type="http://schemas.openxmlformats.org/officeDocument/2006/relationships/worksheet" Target="worksheets/sheet2.xml"/>'
               "</Relationships>")

    with zipfile.ZipFile(path, "w") as zf:
        zf.writestr("[Content_Types].xml", _CT_DOCX.replace("word/document.xml", "xl/workbook.xml"))
        zf.writestr("_rels/.rels", _RELS.format(target="xl/workbook.xml"))
        zf.writestr("xl/workbook.xml", workbook)
        zf.writestr("xl/_rels/workbook.xml.rels", wb_rels)
        zf.writestr("xl/sharedStrings.xml", ss)
        zf.writestr("xl/styles.xml", styles)
        zf.writestr("xl/worksheets/sheet1.xml", sheet1)
        zf.writestr("xl/worksheets/sheet2.xml", sheet2)
    return path


def make_pdf(path: Path, pages: list[list[str]]) -> Path:
    """手写最小 PDF。每页一个内容流，Helvetica，行距 16pt。

    自己拼是为了让 PDF 分支的测试不依赖任何生成库；xref 偏移量按实际字节
    位置计算，pypdf/pdfplumber 都能正常读。
    """
    objects: list[bytes] = []

    def add(body: bytes) -> int:
        objects.append(body)
        return len(objects)              # 对象号从 1 起

    font_id = None
    page_ids: list[int] = []
    content_ids: list[int] = []
    pages_id_placeholder = 2             # 预留：Catalog=1, Pages=2

    # 先占位 Catalog / Pages，稍后回填
    objects.append(b"")                  # 1 Catalog
    objects.append(b"")                  # 2 Pages

    font_id = add(b"<< /Type /Font /Subtype /Type1 /BaseFont /Helvetica >>")

    for idx, lines in enumerate(pages):
        ops = ["BT", "/F1 12 Tf", "72 720 Td", "16 TL"]
        for line in lines:
            escaped = line.replace("\\", r"\\").replace("(", r"\(").replace(")", r"\)")
            ops.append(f"({escaped}) Tj T*")
        ops.append("ET")
        if not lines:
            # 无文字页（模拟扫描件）画一个尺寸随页码变化的矩形。
            # 不画的话每一页渲染出的图片逐字节相同，会命中 OCR 的内容哈希缓存，
            # 三页拿到同一段文字，再被页眉剥离当重复内容删光——真实扫描件不长这样。
            ops.append(f"0 0 0 rg 72 {200 + idx * 40} {300 + idx * 30} 120 re f")
        stream = "\n".join(ops).encode("latin-1")
        cid = add(b"<< /Length %d >>\nstream\n%s\nendstream" % (len(stream), stream))
        content_ids.append(cid)
        pid = add(
            b"<< /Type /Page /Parent %d 0 R /MediaBox [0 0 612 792] "
            b"/Resources << /Font << /F1 %d 0 R >> >> /Contents %d 0 R >>"
            % (pages_id_placeholder, font_id, cid)
        )
        page_ids.append(pid)

    objects[0] = b"<< /Type /Catalog /Pages %d 0 R >>" % pages_id_placeholder
    kids = b" ".join(b"%d 0 R" % p for p in page_ids)
    objects[1] = b"<< /Type /Pages /Kids [%s] /Count %d >>" % (kids, len(page_ids))

    out = bytearray(b"%PDF-1.4\n")
    offsets = [0]
    for i, body in enumerate(objects, start=1):
        offsets.append(len(out))
        out += b"%d 0 obj\n" % i + body + b"\nendobj\n"

    xref_at = len(out)
    out += b"xref\n0 %d\n" % (len(objects) + 1)
    out += b"0000000000 65535 f \n"
    for off in offsets[1:]:
        out += b"%010d 00000 n \n" % off
    out += (b"trailer\n<< /Size %d /Root 1 0 R >>\nstartxref\n%d\n%%%%EOF\n"
            % (len(objects) + 1, xref_at))

    path.write_bytes(bytes(out))
    return path


# ==========================================================================
# document_loader
# ==========================================================================

def test_docx_headings_lists_and_tables(tmp_path):
    doc = load_document(make_docx(tmp_path / "白皮书.docx"))

    assert doc.doc_type == "docx"
    assert "# Vision-M1 产品白皮书" in doc.text
    assert "## SR300-W40 专业级扫码终端" in doc.text
    # numPr 段落转成 Markdown 列表
    assert "- 识别速度 ≤0.15s/次" in doc.text
    # 表格转成 Markdown 表格且表头在第一行
    assert "| 参数 | 取值 |" in doc.text
    assert "| 识别码制 | Code128、QR、PDF417 |" in doc.text


def test_xlsx_sheets_dates_and_sparse_rows(tmp_path):
    doc = load_document(make_xlsx(tmp_path / "报价.xlsx"))

    assert doc.metadata["sheet_names"] == ["报价明细", "客户信息"]
    assert "## 工作表：报价明细" in doc.text
    # 日期样式的数字被还原成 ISO 日期，而不是裸序列号 44927
    assert "2023-01-01" in doc.text and "44927" not in doc.text
    assert "2025-09-30" in doc.text
    # 数字去掉无意义的 .0
    assert "| 3600 |" in doc.text and "3600.0" not in doc.text
    # 稀疏行：A 列有值、B 列空、C 列有值，列必须对齐不能左移
    assert "| 华运物流 |  | 整托批量识别 |" in doc.text
    # 每个工作表一个 page span，供引用标注
    assert [s.label for s in doc.page_spans] == ["工作表 报价明细", "工作表 客户信息"]


def test_xlsx_page_spans_point_at_own_sheet(tmp_path):
    """span 必须建立在清洗后的最终文本上，否则页码全部回填成第一页。"""
    doc = load_document(make_xlsx(tmp_path / "报价.xlsx"))
    for span in doc.page_spans:
        assert doc.text[span.start : span.end].startswith("## 工作表：")
        assert span.label.endswith(doc.text[span.start : span.end].split("：")[1].split("\n")[0])


def test_pdf_extracts_pages_with_labels(tmp_path):
    pdf = make_pdf(tmp_path / "方案.pdf", [
        ["Product SR300-W40", "Scan rate 0.15s"],
        ["Case study CASE-2025-001", "Efficiency up 8x"],
        ["Pricing 128000 CNY", "Warranty 3 years"],
    ])
    doc = load_document(pdf)

    assert doc.doc_type == "pdf"
    assert doc.metadata["page_count"] == 3
    assert "SR300-W40" in doc.text
    assert "CASE-2025-001" in doc.text
    assert [s.label for s in doc.page_spans] == ["p.1", "p.2", "p.3"]
    # 每个 span 必须框住自己那一页的内容
    assert "SR300-W40" in doc.text[doc.page_spans[0].start : doc.page_spans[0].end]
    assert "Pricing" in doc.text[doc.page_spans[2].start : doc.page_spans[2].end]


def test_pdf_strips_repeated_header_and_footer(tmp_path):
    """页眉页脚在每页重复，不剥掉会污染每一个 chunk 的向量与 BM25。"""
    pdf = make_pdf(tmp_path / "带页眉.pdf", [
        ["ACME Confidential", "Body one about scanners", "Page 1"],
        ["ACME Confidential", "Body two about barcodes", "Page 2"],
        ["ACME Confidential", "Body three about pricing", "Page 3"],
    ])
    doc = load_document(pdf)

    assert doc.text.count("ACME Confidential") == 0
    assert "Body one" in doc.text and "Body three" in doc.text


def test_strip_page_furniture_keeps_short_documents_intact():
    """只有两页时样本量不足，不该乱剥——正文可能天然重复。"""
    pages = [("p.1", "抬头\n正文一"), ("p.2", "抬头\n正文二")]
    assert strip_page_furniture(pages) == pages


def test_strip_page_furniture_tolerates_ocr_drift():
    """OCR 出来的页眉每页未必逐字相同，精确匹配会漏剥。"""
    header = "销售通话转写记录 · 华运物流 · 分拨中心扫码设备选型"
    pages = [
        ("p.1", f"{header}\n第一页正文，内容足够长以免被当成页眉。"),
        ("p.2", f"售通话转写记录 · 华运物流 · 分拨中心扫码设备选型\n第二页正文，同样有足够长度。"),
        ("p.3", f"{header}\n第三页正文，长度也够。"),
    ]
    out = strip_page_furniture(pages)
    assert all("转写记录" not in body for _, body in out)
    assert all("页正文" in body for _, body in out)


def test_strip_page_furniture_never_empties_a_page():
    """护栏：几页正文本身高度相似时会被聚成一类，剥空整页就是把正文删了。

    页眉页脚只占页面一小部分；剥完什么都不剩，说明判定错了，整页原样保留。
    """
    pages = [("p.%d" % i, "扫描件正文 第 %d 部分的内容" % i) for i in range(1, 5)]
    out = strip_page_furniture(pages)
    assert [body for _, body in out] == [body for _, body in pages]


def test_strip_page_furniture_keeps_speaker_labels():
    """「销售」独占一行出现在多页边缘时曾正好撞上阈值，差点被当页眉删掉。"""
    pages = [
        ("p.1", "销售\n第一页的对话内容，长度足够不被误判。\n客户"),
        ("p.2", "销售\n第二页的对话内容，长度同样足够。\n客户"),
        ("p.3", "销售\n第三页的对话内容，也有足够长度。\n客户"),
    ]
    out = strip_page_furniture(pages)
    assert all(body.startswith("销售") and body.endswith("客户") for _, body in out)


def test_legacy_binary_formats_give_actionable_error(tmp_path):
    for name, hint in (("旧稿.doc", "docx"), ("旧稿.ppt", "pptx"), ("旧稿.xls", "xlsx")):
        path = tmp_path / name
        path.write_bytes(b"\xd0\xcf\x11\xe0")     # OLE 魔数
        with pytest.raises(DocumentLoadError) as exc:
            load_document(path)
        assert hint in str(exc.value)
        assert "另存为" in str(exc.value)


def test_unsupported_extension_lists_supported_ones(tmp_path):
    path = tmp_path / "音频.wav"
    path.write_bytes(b"RIFF")
    with pytest.raises(DocumentLoadError) as exc:
        load_document(path)
    assert ".pdf" in str(exc.value)


def test_csv_encoding_fallback_and_table(tmp_path):
    path = tmp_path / "售后.csv"
    path.write_bytes("型号,故障,次数\nSR300-W40,识别失败,3\n".encode("gb18030"))
    doc = load_document(path)
    assert "| 型号 | 故障 | 次数 |" in doc.text
    assert "SR300-W40" in doc.text


def test_markdown_table_escapes_pipes():
    md = rows_to_markdown_table([["列", "值"], ["接口", "USB|网口"]])
    assert r"USB\|网口" in md
    assert md.count("\n") == 2


# ==========================================================================
# chunking
# ==========================================================================

def test_chunk_follows_heading_hierarchy_and_records_breadcrumb():
    text = ("# 产品手册\n\n概述文字。\n\n"
            "## SR300-W40\n\n" + "参数说明。" * 30 + "\n\n"
            "## SR100-S8\n\n" + "另一段参数。" * 30)
    chunks = chunk_markdown(text, source_name="手册.pdf")

    titles = [c.title for c in chunks]
    assert any("SR300-W40" in t for t in titles)
    assert any("SR100-S8" in t for t in titles)
    # 面包屑带上文件名与父标题——脱离型号名的参数块检索不到也引用不了
    hit = next(c for c in chunks if "SR300-W40" in c.title)
    assert hit.title.startswith("手册.pdf > 产品手册")
    assert "SR100-S8" not in hit.content


def test_table_is_never_split_mid_way():
    table = "\n".join(["| 参数 | 取值 |", "| --- | --- |"]
                      + [f"| 项{i} | 值{i} |" for i in range(12)])
    text = f"## 参数表\n\n{table}"
    chunks = chunk_markdown(text, source_name="x.docx",
                            config=ChunkingConfig(max_chars=120, hard_max_chars=4000))
    tables = [c for c in chunks if "| 参数 | 取值 |" in c.content]
    assert len(tables) == 1                       # 整张表留在一个 chunk 里
    assert "| 项11 | 值11 |" in tables[0].content


def test_oversized_table_splits_by_rows_repeating_header():
    rows = [f"| 型号{i} | 参数值{i} |" for i in range(60)]
    table = "\n".join(["| 型号 | 参数 |", "| --- | --- |"] + rows)
    chunks = chunk_markdown(f"## 大表\n\n{table}", source_name="big.xlsx",
                            config=ChunkingConfig(max_chars=400, hard_max_chars=400))
    parts = [c for c in chunks if "|" in c.content]
    assert len(parts) > 1
    # 每一块都要带表头，否则第二块往后只剩没有列名的数字
    for c in parts:
        assert "| 型号 | 参数 |" in c.content


def test_long_paragraph_splits_with_overlap():
    text = "## 长节\n\n" + "".join(f"这是第{i}句话的内容描述。" for i in range(120))
    cfg = ChunkingConfig(max_chars=400, overlap_chars=80, min_chars=0)
    chunks = chunk_markdown(text, source_name="long.pdf", config=cfg)

    assert len(chunks) > 2
    assert all(len(c.content) <= cfg.max_chars + 40 for c in chunks)
    # 相邻块存在重叠，避免答案正好落在切口上
    assert any(chunks[i].content[-40:] and chunks[i].content[-40:] in chunks[i + 1].content
               for i in range(len(chunks) - 1))


def test_small_sections_never_merge_across_headings():
    """两个型号各自偏短时若被并成一块，检索 SR100-S8 会引用到 SR300-W40。"""
    text = ("# 产品\n\n## SR300-W40\n\n防护 IP65。\n\n## SR100-S8\n\n防护 IP54。")
    chunks = chunk_markdown(text, source_name="s.md", config=ChunkingConfig(min_chars=500))

    for c in chunks:
        assert not ("IP65" in c.content and "IP54" in c.content)
    by_model = {c.title.split(" > ")[-1]: c for c in chunks}
    assert "IP65" in by_model["SR300-W40"].content
    assert "IP54" in by_model["SR100-S8"].content


def test_implicit_chinese_headings_are_promoted():
    """PDF/Word 常常没有 # 号，只有「一、」「3.2」这种编号约定。"""
    text = ("一、产品概述\n\n" + "概述内容。" * 20 + "\n\n"
            "二、技术参数\n\n" + "参数内容。" * 20)
    chunks = chunk_markdown(text, source_name="扫描件.pdf")
    titles = " ".join(c.title for c in chunks)
    assert "一、产品概述" in titles and "二、技术参数" in titles


def test_page_label_tracks_the_chunk_not_the_document(tmp_path):
    pdf = make_pdf(tmp_path / "多页.pdf", [
        [f"Alpha line {i} about scanning devices" for i in range(12)],
        [f"Beta line {i} about pricing terms" for i in range(12)],
        [f"Gamma line {i} about warranty" for i in range(12)],
    ])
    # max_chars 压到一页以下，强制每页各自成块——否则三页合计仍在一个 chunk 里，
    # 那时 p.1-3 是正确答案，测不出「页码是否跟着 chunk 走」
    chunks = chunk_document(load_document(pdf), config=ChunkingConfig(max_chars=300))

    alpha = next(c for c in chunks if "Alpha" in c.content)
    gamma = next(c for c in chunks if "Gamma" in c.content)
    assert alpha.page_label == "p.1"
    assert gamma.page_label == "p.3"
    assert "Gamma" not in alpha.content
    # 引用出处要能指到页，销售才翻得到原文
    assert citation_of(alpha) == "多页.pdf p.1"


def test_chunk_spanning_pages_is_labelled_as_a_range(tmp_path):
    """一个 chunk 真的横跨多页时，出处要标范围，只标起始页会让人翻不到原文。"""
    pdf = make_pdf(tmp_path / "短页.pdf", [
        ["Alpha short line"], ["Beta short line"], ["Gamma short line"],
    ])
    chunks = chunk_document(load_document(pdf))
    assert len(chunks) == 1
    assert chunks[0].page_label == "p.1-3"


def test_citation_does_not_repeat_slide_label():
    c = Chunk(title="x.pptx > 幻灯片 3", content="正文",
              heading_path=["x.pptx", "幻灯片 3"], page_label="幻灯片 3-4",
              metadata={"source_name": "x.pptx"})
    assert citation_of(c) == "x.pptx 幻灯片 3-4"


def test_empty_document_yields_no_chunks():
    assert chunk_markdown("   \n\n  ", source_name="空.pdf") == []


# ==========================================================================
# kb_manager 集成
# ==========================================================================

def test_specialized_parser_wins_when_structure_matches():
    """遵守约定结构的文档仍按知识单元切——一个型号一块。"""
    from src.core.document_loader import LoadedDocument

    text = ("## SR300-W40 专业级扫码终端\n\n"
            "- **定位**：物流快递行业主力机型。\n"
            "- **适用场景**：快递分拨中心\n"
            "- **差异化能力**：多帧校验\n\n"
            "## SR100-S8 便携式单标签识别终端\n\n"
            "- **定位**：入门级。\n")
    doc = LoadedDocument(text=text, source_name="产品库.docx", doc_type="docx")
    chunks = parse_kb_document(doc, "product_kb")

    assert {c.metadata["model"] for c in chunks} == {"SR300-W40", "SR100-S8"}
    assert all(c.metadata["parser"] == "specialized" for c in chunks)
    assert chunks[0].source == "产品库.docx SR300-W40"


def test_one_heading_swallowing_whole_document_falls_back_to_generic(tmp_path):
    """客户白皮书里碰巧有一行 `## SR300-W40`，后面几十页全被算成它的正文。

    专用解析器的一节是「从这个标题到下一个同级标题」，所以不会丢内容，
    但会切出一个吞掉整篇文档的巨块：既切不开，引用还全标成那个型号。
    这时必须退到通用切块，按标题层级重新切。
    """
    from src.core.document_loader import LoadedDocument

    long_body = "\n\n".join(f"第{i}段：识别设备在产线上的部署要点说明。" * 6 for i in range(30))
    text = f"## SR300-W40 专业级扫码终端\n\n物流主力机型。\n\n{long_body}"
    doc = LoadedDocument(text=text, source_name="白皮书.docx", doc_type="docx")

    specialized = parse_product_kb(doc.text, doc.source_name)
    assert len(specialized) == 1
    assert len(specialized[0].content) > 2000          # 一个块吞掉了全文

    chunks = parse_kb_document(doc, "product_kb")
    assert len(chunks) > 1
    assert all(c.metadata["parser"] == "generic" for c in chunks)
    assert all(len(c.content) <= 1300 for c in chunks)


def test_long_preamble_before_first_heading_triggers_fallback():
    """首个标题之前的内容专用解析器一律不收，前言很长时必须退到通用切块。"""
    from src.core.document_loader import LoadedDocument

    preamble = "本白皮书介绍工业标签识别的整体方案与选型方法。" * 30
    text = f"{preamble}\n\n## SR100-S8 便携式\n\n- **定位**：入门级。\n"
    doc = LoadedDocument(text=text, source_name="前言很长.pdf", doc_type="pdf")

    chunks = parse_kb_document(doc, "product_kb")
    assert all(c.metadata["parser"] == "generic" for c in chunks)
    assert any("选型方法" in c.content for c in chunks)     # 前言没有丢


def test_partial_structure_match_keeps_content(tmp_path):
    """结构只对一半时不该丢内容——专用解析器把后续段落并进了上一节。"""
    doc = load_document(make_docx(tmp_path / "白皮书.docx"))
    chunks = parse_kb_document(doc, "product_kb")

    body = " ".join(c.content for c in chunks)
    assert "售后条款" in body and "华东备件仓" in body
    assert "IP65" in body


def test_specialized_parser_kept_for_real_knowledge_bases():
    """三份现有知识库**主文件**的覆盖率必须稳稳高于回退阈值，否则切法会被悄悄换掉。

    只看主文件：extra_docs 里的补充资料未必遵守约定结构（比如按能力维度组织的
    功能说明就没有型号名），走通用切块是**正确**行为，不该让这条断言变红。
    """
    km = KBManager()
    for collection in ("product_kb", "case_kb", "pain_kb"):
        chunks = parse_kb_document(load_document(km.resolve_path(collection)), collection)
        assert chunks, collection
        assert all(c.metadata.get("parser") != "generic" for c in chunks), collection


def test_generic_chunker_takes_over_for_unstructured_docs(tmp_path):
    """客户给的任意文档不会遵守约定结构，必须能退到通用切块。

    这份白皮书没有 `### 痛点 N` 的结构，痛点库的专用解析器必然空手而归。
    """
    doc = load_document(make_docx(tmp_path / "白皮书.docx"))
    chunks = parse_kb_document(doc, "pain_kb")

    assert chunks
    assert all(c.metadata["parser"] == "generic" for c in chunks)
    assert all(c.collection == "pain_kb" for c in chunks)
    assert len({c.chunk_id for c in chunks}) == len(chunks)     # id 必须唯一
    assert any("IP65" in c.content for c in chunks)
    # 通用切块也必须保住表格，产品参数就在表里
    assert any("| 识别码制 | Code128、QR、PDF417 |" in c.content for c in chunks)


def test_kb_manager_accepts_alternate_format_for_main_file(tmp_path, monkeypatch):
    """把 产品知识库_模拟.md 换成 .docx，不改配置也应被找到。"""
    from src.core.config import Settings

    data_dir = tmp_path / "测试数据"
    data_dir.mkdir()
    make_docx(data_dir / "产品知识库_模拟.docx")

    settings = Settings(testdata_dir=data_dir, kb_docs_dir=tmp_path / "kb_docs")
    km = KBManager(settings)

    assert km.resolve_path("product_kb").suffix == ".docx"
    chunks = km.load("product_kb")
    assert chunks and any("SR300-W40" in c.searchable_text() for c in chunks)


def test_kb_manager_ingests_extra_documents(tmp_path):
    """往 kb_docs/<collection>/ 丢文档即入库，无需改代码。"""
    from src.core.config import Settings

    data_dir = tmp_path / "测试数据"
    data_dir.mkdir()
    (data_dir / "产品知识库_模拟.md").write_text(
        "## SR100-S8 便携式\n\n- **定位**：入门级。\n", encoding="utf-8")

    kb_docs = tmp_path / "kb_docs" / "product_kb"
    kb_docs.mkdir(parents=True)
    make_xlsx(kb_docs / "报价.xlsx")

    km = KBManager(Settings(testdata_dir=data_dir, kb_docs_dir=tmp_path / "kb_docs"))
    chunks = km.load("product_kb")

    sources = " ".join(c.source for c in chunks)
    assert "SR100-S8" in sources                      # 主文件仍在
    assert "报价.xlsx" in sources                      # 额外文档也进来了
    assert any("12800" in c.content for c in chunks)


def test_broken_extra_document_does_not_break_the_whole_kb(tmp_path):
    from src.core.config import Settings

    data_dir = tmp_path / "测试数据"
    data_dir.mkdir()
    (data_dir / "产品知识库_模拟.md").write_text(
        "## SR100-S8 便携式\n\n- **定位**：入门级。\n", encoding="utf-8")

    kb_docs = tmp_path / "kb_docs" / "product_kb"
    kb_docs.mkdir(parents=True)
    (kb_docs / "坏文件.docx").write_bytes(b"not a zip at all")

    km = KBManager(Settings(testdata_dir=data_dir, kb_docs_dir=tmp_path / "kb_docs"))
    chunks = km.load("product_kb")
    assert any("SR100-S8" in c.searchable_text() for c in chunks)


# ==========================================================================
# 转写文档入口（ASRAgent.document_path）
# ==========================================================================

def test_normalize_rejoins_pdf_split_lines():
    """PDF 里时间戳/说话人各占一个表格单元格，抽出来是三行。"""
    raw = ("00:00\n销售\n周经理您好，我是示例科技的小陈，听说你们在做分拨中心的\n"
           "扫码升级？\n00:12\n客户\n对，我们想看看整托扫。\n")
    out = normalize_transcript_text(raw)

    assert out.splitlines() == [
        "[00:00] 销售：周经理您好，我是示例科技的小陈，听说你们在做分拨中心的扫码升级？",
        "[00:12] 客户：对，我们想看看整托扫。",
    ]


def test_normalize_is_idempotent_on_canonical_text():
    canonical = "[00:00] 销售：您好。\n[00:12] 客户：你好。"
    assert normalize_transcript_text(canonical) == canonical
    assert normalize_transcript_text(normalize_transcript_text(canonical)) == canonical


def test_normalize_handles_merged_timestamp_speaker_cell():
    """版面解析器（MinerU）把转写表格还原时，左栏的时间戳和说话人是上下两行，
    转成单元格就粘成一个 token：`| 00:00销售 | 正文 |`。

    只认「整格是时间戳」或「整格是说话人」的话，这种行两边都不匹配，
    整篇转写一段都解析不出来——实测就是 0 段。
    """
    raw = ("| 00:00销售 | 周经理您好，你们一天多少票？ |\n"
           "| 00:08客户 | 八万票，旺季十二万。 |\n")
    segs = parse_transcript_text(normalize_transcript_text(raw))

    assert [(s.timestamp, s.speaker) for s in segs] == [
        ("00:00", "销售"), ("00:08", "客户")]
    assert "八万票" in segs[1].text


def test_normalize_handles_word_table_layout():
    """Word 里把转写做成三列表格是很常见的排版。"""
    raw = ("| 时间 | 说话人 | 内容 |\n| --- | --- | --- |\n"
           "| 00:05 | 销售 | 你们一天多少票？ |\n"
           "| 00:09 | 客户 | 八万票。 |\n")
    segs = parse_transcript_text(normalize_transcript_text(raw))

    assert [(s.timestamp, s.speaker) for s in segs] == [("00:05", "销售"), ("00:09", "客户")]
    assert segs[1].text == "八万票。"


def test_normalize_synthesizes_timestamps_when_absent():
    raw = "销售：您好，方便聊两句吗？\n客户：可以。\n销售：你们用什么码制？"
    segs = parse_transcript_text(normalize_transcript_text(raw))

    assert [s.speaker for s in segs] == ["销售", "客户", "销售"]
    # 没有时间戳时补等距值，下游按时间排序/显示的逻辑才不会全挤在 00:00
    assert len({s.start for s in segs}) == 3


def test_normalize_drops_cover_page_before_first_marker():
    raw = ("销售通话转写记录\n华运物流 · 华东分拨中心\n客户单位 华运物流股份有限公司\n"
           "00:00\n销售\n周经理您好。\n")
    out = normalize_transcript_text(raw)

    assert out == "[00:00] 销售：周经理您好。"
    assert "华运物流股份有限公司" not in out


def test_normalize_stops_at_appendix_heading():
    raw = ("00:00\n销售\n您好。\n00:05\n客户\n你好。\n"
           "二、需求画像提取结果\n"
           "industry 电商物流 明确\nconcerns 遮挡漏读\n")
    out = normalize_transcript_text(raw)

    assert out.splitlines() == ["[00:00] 销售：您好。", "[00:05] 客户：你好。"]


def test_speaker_prefix_is_not_eaten_without_delimiter():
    """`[00:00] 销售通话转写记录` 不该被拆成 speaker=销售 + text=通话转写记录。"""
    segs = parse_transcript_text("[00:00] 销售通话转写记录")
    assert len(segs) == 1
    assert segs[0].speaker == "unknown"
    assert segs[0].text == "销售通话转写记录"


def test_asr_agent_accepts_transcript_document(tmp_path):
    """Word 转写稿走完与文本入口一致的分段 + 说话人 + 术语纠错链路。"""
    from src.agents.asr_agent import ASRAgent

    body = (_p("通话转写记录", style="Heading1")
            + _p("客户单位：华运物流")
            + _p("[00:00] 销售：你们一天多少票？")
            + _p("[00:08] 客户：八万票，旺季十二万。")
            + _p("[00:20] 销售：码制是哪种？")
            + _p("[00:26] 客户：Code128 的一维条码。"))
    doc = f'<?xml version="1.0" encoding="UTF-8" standalone="yes"?><w:document {_W_NS}><w:body>{body}</w:body></w:document>'
    path = tmp_path / "转写稿.docx"
    with zipfile.ZipFile(path, "w") as zf:
        zf.writestr("[Content_Types].xml", _CT_DOCX)
        zf.writestr("_rels/.rels", _RELS.format(target="word/document.xml"))
        zf.writestr("word/document.xml", doc)

    t = ASRAgent().transcribe(document_path=str(path))

    assert t.asr_model == "document:docx"
    assert [s.speaker for s in t.segments] == ["销售", "客户", "销售", "客户"]
    assert "八万票" in t.segments[1].text
    # 封面/元信息不该变成一条 segment
    assert all("华运物流" not in s.text for s in t.segments)


def test_asr_agent_rejects_empty_document_with_ocr_hint(tmp_path):
    from src.agents.asr_agent import ASRAgent

    path = make_pdf(tmp_path / "扫描件.pdf", [[]])
    with pytest.raises(RuntimeError) as exc:
        ASRAgent().transcribe(document_path=str(path))
    assert "OCR" in str(exc.value)


# ==========================================================================
# API 端点
# ==========================================================================

@pytest.fixture(scope="module")
def client():
    from fastapi.testclient import TestClient

    from src.api.main import app

    return TestClient(app)


def test_transcribe_accepts_document_path(client, tmp_path):
    path = make_pdf(tmp_path / "通话.pdf", [[
        "[00:00] Sales: how many parcels per day",
        "[00:08] Customer: eighty thousand",
    ]])
    r = client.post("/api/transcribe", json={"document_path": str(path)})

    assert r.status_code == 200, r.text
    assert r.json()["asr_model"] == "document:pdf"
    assert len(r.json()["segments"]) == 2


def test_transcribe_requires_one_of_three_inputs(client):
    r = client.post("/api/transcribe", json={})
    assert r.status_code == 400
    assert "document_path" in r.json()["detail"]


def test_upload_routes_documents_and_audio_differently(client, tmp_path):
    docx = make_docx(tmp_path / "转写.docx")
    with docx.open("rb") as fh:
        r = client.post("/api/transcribe/upload", files={"file": ("转写.docx", fh)})
    assert r.status_code == 200, r.text

    # 音频扩展名仍然走 ASR：fixture provider 处理不了，应报 400 而不是当文档解析
    r = client.post("/api/transcribe/upload", files={"file": ("录音.wav", b"RIFF0000")})
    assert r.status_code == 400
    assert "funasr" in r.json()["detail"].lower()


def test_upload_rejects_unknown_extension_with_hint(client):
    r = client.post("/api/transcribe/upload", files={"file": ("数据.bin", b"\x00\x01")})
    assert r.status_code == 400
    assert ".pdf" in r.json()["detail"]


def test_upload_legacy_doc_explains_conversion(client):
    r = client.post("/api/transcribe/upload", files={"file": ("旧稿.doc", b"\xd0\xcf\x11\xe0")})
    assert r.status_code == 400
    assert "docx" in r.json()["detail"]


def test_kb_upload_preview_does_not_persist(client, tmp_path):
    xlsx = make_xlsx(tmp_path / "报价.xlsx")
    with xlsx.open("rb") as fh:
        r = client.post("/api/kb/upload",
                        files={"file": ("报价.xlsx", fh)},
                        data={"collection": "product_kb", "persist": "false"})

    body = r.json()
    assert r.status_code == 200, r.text
    assert body["persisted"] is False
    assert body["chunk_count"] >= 1
    assert body["chunks"][0]["parser"] == "generic"
    assert "12800" in " ".join(c["preview"] for c in body["chunks"])


def test_kb_upload_rejects_unknown_collection(client, tmp_path):
    xlsx = make_xlsx(tmp_path / "报价.xlsx")
    with xlsx.open("rb") as fh:
        r = client.post("/api/kb/upload",
                        files={"file": ("报价.xlsx", fh)},
                        data={"collection": "不存在的库", "persist": "false"})
    assert r.status_code == 400
    assert "product_kb" in r.json()["detail"]


def test_kb_upload_persists_and_becomes_retrievable(client, tmp_path, monkeypatch):
    """上传即入库：检索器的进程内缓存必须失效，否则要等重启才搜得到。"""
    from src.api import main as api_main

    monkeypatch.setattr(api_main.settings, "kb_docs_dir", tmp_path / "kb_docs")

    docx = make_docx(tmp_path / "新白皮书.docx")
    with docx.open("rb") as fh:
        r = client.post("/api/kb/upload",
                        files={"file": ("新白皮书.docx", fh)},
                        data={"collection": "product_kb", "persist": "true"})
    assert r.status_code == 200, r.text
    assert r.json()["persisted"] is True

    stats = client.get("/api/kb/stats").json()["collections"]["product_kb"]
    assert "新白皮书.docx" in stats["extra_docs"]

    hits = client.get("/api/kb/search",
                      params={"q": "华东备件仓 售后", "collection": "product_kb",
                              "top_k": 5}).json()["hits"]
    assert any("新白皮书.docx" in h["source"] for h in hits)


def test_kb_upload_does_not_keep_unparsable_file(client, tmp_path, monkeypatch):
    from src.api import main as api_main

    kb_docs = tmp_path / "kb_docs"
    monkeypatch.setattr(api_main.settings, "kb_docs_dir", kb_docs)

    r = client.post("/api/kb/upload",
                    files={"file": ("坏的.docx", b"not a zip")},
                    data={"collection": "case_kb", "persist": "true"})
    assert r.status_code == 400
    assert not list((kb_docs / "case_kb").glob("*")) if (kb_docs / "case_kb").exists() else True


def test_missing_kb_file_error_mentions_supported_formats(tmp_path):
    from src.core.config import Settings

    empty = tmp_path / "空目录"
    empty.mkdir()
    km = KBManager(Settings(testdata_dir=empty, kb_docs_dir=tmp_path / "kb_docs"))
    with pytest.raises(FileNotFoundError) as exc:
        km.load("product_kb")
    assert "TESTDATA_DIR" in str(exc.value)
    assert ".docx" in str(exc.value)
