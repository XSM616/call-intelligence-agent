"""OCR provider 与图片/扫描件输入。

全部用假后端跑——真实 PaddleOCR 要加载模型、单页 1~3 秒，放进单测会让
`pytest -q` 从 10 秒变成几分钟，而且没装 paddleocr 的机器上直接全红。
这里验证的是**接线和降级**：版面重建、置信度标注、缓存、逐页兜底、未安装时的报错。
真实识别效果靠 scripts 里的手动验证，不进单测。
"""

from __future__ import annotations

import importlib.util
import sys
from pathlib import Path

import pytest

# 扫描件 PDF 要先光栅化再 OCR，而 pypdfium2 在 requirements 里是**可选**依赖。
# 没装时这几个用例应当跳过而不是报红——否则最小安装的人会以为项目坏了。
# 纯图片输入不经过光栅化，不受此限制。
requires_pdfium = pytest.mark.skipif(
    importlib.util.find_spec("pypdfium2") is None,
    reason="扫描件 PDF 光栅化需要可选依赖 pypdfium2",
)

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from src.core import ocr as ocr_mod  # noqa: E402
from src.core.config import Settings  # noqa: E402
from src.core.document_loader import DocumentLoadError, load_document  # noqa: E402
from src.core.ocr import (UNSURE_MARK, OCREngine, OCRLine, OCRPage,  # noqa: E402
                          OCRUnavailable, _normalize_paddle_result, _poly_to_box,
                          lines_to_text, resolve_provider)
from tests.test_document_ingestion import make_pdf  # noqa: E402


# ==========================================================================
# 假后端
# ==========================================================================

class FakeBackend:
    """按图片文件名返回预设结果，并记录被调用了几次（用来验缓存）。"""

    name = "fake"

    def __init__(self, pages: dict[str, list[OCRLine]] | None = None,
                 default: list[OCRLine] | None = None) -> None:
        self.pages = pages or {}
        self.default = default
        self.calls: list[str] = []

    def recognize(self, image_path: Path) -> OCRPage:
        self.calls.append(image_path.name)
        lines = self.pages.get(image_path.name)
        if lines is None:
            lines = self.default if self.default is not None else [
                # 默认每页内容**不同**：真实扫描件各页不会逐字相同，而 loader 会把
                # 多数页重复的行当页眉页脚剥掉——用同一句话当所有页的内容，
                # 测出来的会是"页眉剥离生效"，而不是"OCR 接进来了"。
                OCRLine(f"扫描件正文 {image_path.stem}", 0.95, (10, 10, 300, 40))
            ]
        return OCRPage(text=lines_to_text(lines), lines=list(lines), engine=self.name)


def make_engine(tmp_path, backend: FakeBackend, **overrides) -> OCREngine:
    settings = Settings(index_dir=tmp_path / "index", ocr_provider="paddle", **overrides)
    engine = OCREngine(settings)
    engine.provider = backend.name
    engine._backend = backend
    return engine


@pytest.fixture
def install_engine(monkeypatch, tmp_path):
    """把 get_ocr() 换成假引擎。document_loader 是在函数内 import 的，patch 生效。"""

    def _install(backend: FakeBackend, **overrides) -> OCREngine:
        engine = make_engine(tmp_path, backend, **overrides)
        monkeypatch.setattr(ocr_mod, "get_ocr", lambda: engine)
        return engine

    return _install


# ==========================================================================
# 版面重建
# ==========================================================================

def test_lines_group_into_rows_left_to_right():
    """PaddleOCR 返回的框是无序的，按返回顺序拼接会得到乱序文本。"""
    lines = [
        OCRLine("世界", 0.99, (200, 10, 300, 40)),
        OCRLine("你好", 0.99, (10, 12, 180, 42)),      # 同一行，但更靠左
        OCRLine("第二行", 0.99, (10, 60, 200, 90)),
    ]
    assert lines_to_text(lines) == "你好 世界\n第二行"


def test_paragraph_gap_becomes_blank_line():
    """行距明显变大 → 补空行。空行是下游 chunking 切段落的依据。"""
    lines = [
        OCRLine("第一段", 0.99, (10, 10, 200, 40)),
        OCRLine("紧跟的一行", 0.99, (10, 46, 200, 76)),
        OCRLine("隔了很远的新段", 0.99, (10, 200, 200, 230)),
    ]
    assert lines_to_text(lines) == "第一段\n紧跟的一行\n\n隔了很远的新段"


def test_low_confidence_text_is_marked_not_dropped():
    """认不准的要留着并标记——丢掉的话下游连'这里没认出来'都不知道。"""
    lines = [
        OCRLine("识别速度", 0.99, (10, 10, 100, 40)),
        OCRLine("SR3OO", 0.31, (110, 10, 200, 40)),
    ]
    out = lines_to_text(lines, min_confidence=0.6)
    assert out == f"识别速度 SR3OO{UNSURE_MARK}"


def test_confidence_is_length_weighted():
    page = OCRPage(lines=[
        OCRLine("短", 0.20, (0, 0, 10, 10)),
        OCRLine("很长的一段文字内容" * 3, 1.0, (0, 20, 10, 30)),
    ])
    # 长句权重更大，整体不该被一个短句拖到 0.6
    assert page.confidence > 0.9


def test_empty_lines_yield_empty_text():
    assert lines_to_text([]) == ""
    assert lines_to_text([OCRLine("   ", 1.0, (0, 0, 1, 1))]) == ""


# ==========================================================================
# PaddleOCR 返回值归一（2.x / 3.x 结构都要认）
# ==========================================================================

def test_normalize_paddle_v2_result():
    raw = [[
        [[[10, 10], [200, 10], [200, 40], [10, 40]], ("整托批量识别", 0.97)],
        [[[10, 50], [180, 50], [180, 80], [10, 80]], ("SR300-W40", 0.88)],
    ]]
    lines = _normalize_paddle_result(raw)

    assert [l.text for l in lines] == ["整托批量识别", "SR300-W40"]
    assert lines[1].confidence == pytest.approx(0.88)
    assert lines[0].box == (10.0, 10.0, 200.0, 40.0)


def test_normalize_paddle_v3_result():
    raw = [{
        "rec_texts": ["华运物流", "八万票/天"],
        "rec_scores": [0.99, 0.72],
        "rec_polys": [
            [[0, 0], [100, 0], [100, 30], [0, 30]],
            [[0, 40], [120, 40], [120, 70], [0, 70]],
        ],
    }]
    lines = _normalize_paddle_result(raw)

    assert [l.text for l in lines] == ["华运物流", "八万票/天"]
    assert lines[1].confidence == pytest.approx(0.72)


def test_normalize_paddle_v3_nested_under_res():
    raw = [{"res": {"rec_texts": ["嵌套结果"], "rec_scores": [0.9], "rec_polys": [[[0, 0], [1, 0], [1, 1], [0, 1]]]}}]
    assert [l.text for l in _normalize_paddle_result(raw)] == ["嵌套结果"]


def test_normalize_tolerates_garbage():
    for raw in (None, [], [None], [[]], ["不是预期结构"], [{"unknown": 1}]):
        assert _normalize_paddle_result(raw) == []


def test_poly_to_box_handles_shapes():
    assert _poly_to_box([[10, 20], [50, 20], [50, 60], [10, 60]]) == (10.0, 20.0, 50.0, 60.0)
    assert _poly_to_box([1, 2, 3, 4]) == (1.0, 2.0, 3.0, 4.0)
    assert _poly_to_box(None) == (0.0, 0.0, 0.0, 0.0)
    assert _poly_to_box("坏数据") == (0.0, 0.0, 0.0, 0.0)


# ==========================================================================
# 引擎：缓存与告警
# ==========================================================================

def test_result_is_cached_on_disk(tmp_path):
    """KBManager 每次进程启动都重扫 kb_docs，不缓存的话扫描件每次都要重跑 OCR。"""
    img = tmp_path / "scan.png"
    img.write_bytes(b"fake-image-bytes")
    backend = FakeBackend()
    engine = make_engine(tmp_path, backend)

    first = engine.recognize_image(img)
    second = engine.recognize_image(img)

    assert first.text == second.text
    assert len(backend.calls) == 1            # 第二次没有再调后端
    assert second.metadata.get("cached") is True


def test_cache_key_includes_provider(tmp_path):
    """换了后端（PP-OCRv6 → PP-StructureV3）必须重新识别，不能吃旧缓存。"""
    img = tmp_path / "scan.png"
    img.write_bytes(b"same-bytes")

    b1 = FakeBackend(default=[OCRLine("v6 的结果", 0.9, (0, 0, 10, 10))])
    e1 = make_engine(tmp_path, b1)
    assert "v6 的结果" in e1.recognize_image(img).text

    b2 = FakeBackend(default=[OCRLine("structure 的结果", 0.9, (0, 0, 10, 10))])
    e2 = make_engine(tmp_path, b2)
    e2.provider = "ppstructure"
    assert "structure 的结果" in e2.recognize_image(img).text
    assert len(b2.calls) == 1


def test_low_confidence_page_raises_warning(tmp_path):
    img = tmp_path / "blurry.png"
    img.write_bytes(b"blurry")
    backend = FakeBackend(default=[OCRLine("模糊的型号 SR3OO", 0.35, (0, 0, 200, 30))])
    engine = make_engine(tmp_path, backend, ocr_min_confidence=0.6)

    page = engine.recognize_image(img)
    assert page.warnings
    assert "人工核对" in page.warnings[0]
    assert UNSURE_MARK in page.text


def test_engine_without_backend_reports_install_hint(tmp_path):
    engine = OCREngine(Settings(index_dir=tmp_path / "i", ocr_provider="off"))
    assert engine.available is False
    assert "未安装" in engine.status

    img = tmp_path / "x.png"
    img.write_bytes(b"x")
    with pytest.raises(OCRUnavailable) as exc:
        engine.recognize_image(img)
    assert "pip install paddleocr" in str(exc.value)


def test_resolve_provider_respects_explicit_setting():
    assert resolve_provider("off") == "off"
    assert resolve_provider("paddle") == "paddle"
    # auto 的结果取决于本机装没装 paddleocr，只断言它落在合法集合里
    assert resolve_provider("auto") in ("ppstructure", "paddle", "off")


# ==========================================================================
# 图片输入
# ==========================================================================

def test_image_input_goes_through_ocr(tmp_path, install_engine):
    backend = FakeBackend(default=[
        OCRLine("产品铭牌", 0.98, (10, 10, 200, 40)),
        OCRLine("型号 SR300-W40", 0.96, (10, 50, 220, 80)),
    ])
    install_engine(backend)

    img = tmp_path / "铭牌.jpg"
    img.write_bytes(b"jpeg-bytes")
    doc = load_document(img)

    assert doc.doc_type == "image"
    assert "SR300-W40" in doc.text
    assert doc.metadata["ocr_engine"] == "fake"
    assert doc.metadata["ocr_confidence"] > 0.9
    assert [s.label for s in doc.page_spans] == ["铭牌.jpg"]


def test_image_without_ocr_installed_explains_how(tmp_path, monkeypatch):
    monkeypatch.setattr(
        ocr_mod, "get_ocr",
        lambda: OCREngine(Settings(index_dir=tmp_path / "i", ocr_provider="off")),
    )
    img = tmp_path / "照片.png"
    img.write_bytes(b"png")

    with pytest.raises(DocumentLoadError) as exc:
        load_document(img)
    assert "pip install paddleocr" in str(exc.value)


def test_image_with_no_text_warns(tmp_path, install_engine):
    install_engine(FakeBackend(default=[]))
    img = tmp_path / "空白.png"
    img.write_bytes(b"blank")

    doc = load_document(img)
    assert doc.is_empty
    assert any("未识别出文字" in w for w in doc.warnings)


# ==========================================================================
# 扫描件 PDF：逐页兜底
# ==========================================================================

@requires_pdfium
def test_scanned_pdf_pages_are_ocred(tmp_path, install_engine):
    backend = FakeBackend()
    install_engine(backend)

    pdf = make_pdf(tmp_path / "扫描件.pdf", [[], [], []])   # 三页全空 = 纯扫描件
    doc = load_document(pdf)

    assert not doc.is_empty
    assert doc.text.count("扫描件正文") == 3
    assert doc.metadata["ocr_pages"] == [1, 2, 3]
    assert doc.metadata["ocr_engine"] == "fake"
    assert len(backend.calls) == 3
    # OCR 出来的每一页要各自成 span，页码引用才对得上
    assert [s.label for s in doc.page_spans] == ["p.1", "p.2", "p.3"]


@requires_pdfium
def test_mixed_pdf_only_ocrs_blank_pages(tmp_path, install_engine):
    """混合型 PDF：正文数字原生，中间夹一页扫描的签字页。只该 OCR 那一页。"""
    backend = FakeBackend(default=[OCRLine("手写签字页", 0.9, (10, 10, 300, 40))])
    install_engine(backend)

    pdf = make_pdf(tmp_path / "混合.pdf", [
        ["Native page one with plenty of extractable text content here"],
        [],                                                    # 扫描页
        ["Native page three with plenty of extractable text content"],
    ])
    doc = load_document(pdf)

    assert len(backend.calls) == 1                             # 只 OCR 了一页
    assert doc.metadata["ocr_pages"] == [2]
    assert "Native page one" in doc.text
    assert "手写签字页" in doc.text
    assert "Native page three" in doc.text


@requires_pdfium
def test_ocr_page_cap_is_reported(tmp_path, install_engine):
    install_engine(FakeBackend(), ocr_max_pages=2)
    pdf = make_pdf(tmp_path / "长扫描件.pdf", [[] for _ in range(5)])

    doc = load_document(pdf)
    assert doc.metadata["ocr_pages"] == [1, 2]
    assert any("超过上限" in w for w in doc.warnings)


def test_pdf_untouched_when_ocr_unavailable(tmp_path, monkeypatch):
    """没装 OCR 时行为与加 OCR 之前完全一致：不报错，给安装提示。"""
    monkeypatch.setattr(
        ocr_mod, "get_ocr",
        lambda: OCREngine(Settings(index_dir=tmp_path / "i", ocr_provider="off")),
    )
    pdf = make_pdf(tmp_path / "扫描件.pdf", [[]])
    doc = load_document(pdf)

    assert doc.is_empty
    assert any("pip install paddleocr" in w for w in doc.warnings)
    assert "ocr_pages" not in doc.metadata


@requires_pdfium
def test_single_page_ocr_failure_does_not_kill_document(tmp_path, install_engine):
    class FlakyBackend(FakeBackend):
        def recognize(self, image_path: Path) -> OCRPage:
            self.calls.append(image_path.name)
            if len(self.calls) == 1:
                raise ValueError("模拟识别崩溃")
            return OCRPage(text="第二页识别成功", engine=self.name,
                           lines=[OCRLine("第二页识别成功", 0.9, (0, 0, 10, 10))])

    install_engine(FlakyBackend())
    pdf = make_pdf(tmp_path / "半坏.pdf", [[], []])
    doc = load_document(pdf)

    assert "第二页识别成功" in doc.text
    assert any("OCR 失败" in w for w in doc.warnings)


@requires_pdfium
def test_ocr_text_flows_into_chunks_with_page_citation(tmp_path, install_engine):
    """OCR 出来的文本要和数字原生文本一样，能切块、能带页码引用。"""
    from src.core.chunking import chunk_document, citation_of

    install_engine(FakeBackend(default=[
        OCRLine("产品参数说明书", 0.97, (10, 10, 300, 40)),
        OCRLine("识别速度 0.15 秒每次", 0.96, (10, 60, 300, 90)),
    ]))
    pdf = make_pdf(tmp_path / "参数表.pdf", [[]])
    chunks = chunk_document(load_document(pdf))

    assert chunks
    assert "识别速度" in chunks[0].content
    assert citation_of(chunks[0]) == "参数表.pdf p.1"
