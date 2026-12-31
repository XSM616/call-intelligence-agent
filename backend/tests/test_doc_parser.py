"""文档解析 provider（MinerU）。

不装 MinerU 也要全绿——测的是**接线和降级**，不是 MinerU 认得准不准：
字段映射、HTML 表格转换、产物定位、缓存、未安装时的降级。
真实解析质量得装上之后拿真实文档比，不在单测范围内。
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from src.core import doc_parser as dp_mod  # noqa: E402
from src.core.config import Settings  # noqa: E402
from src.core.doc_parser import (DocParser, DocParserUnavailable,  # noqa: E402
                                 ParsedBlock, _MinerUParser,
                                 blocks_from_content_list, html_table_to_markdown,
                                 resolve_doc_parser)
from src.core.document_loader import load_document  # noqa: E402
from tests.test_document_ingestion import make_pdf  # noqa: E402


# ==========================================================================
# content_list.json → ParsedBlock
# ==========================================================================

def test_text_level_becomes_heading_level():
    """text_level 是 MinerU 给的标题层级——chunking 全靠它切块。"""
    blocks = blocks_from_content_list([
        {"type": "text", "text": "产品白皮书", "text_level": 1, "page_idx": 0},
        {"type": "text", "text": "三、技术参数", "text_level": 2, "page_idx": 2},
        {"type": "text", "text": "识别速度 ≤0.15s/次", "page_idx": 2},
    ])

    assert [(b.level, b.page) for b in blocks] == [(1, 1), (2, 3), (0, 3)]
    assert blocks[0].to_markdown() == "# 产品白皮书"
    assert blocks[1].to_markdown() == "## 三、技术参数"
    assert blocks[2].to_markdown() == "识别速度 ≤0.15s/次"


def test_page_idx_is_zero_based():
    """MinerU 的 page_idx 从 0 起算，我们对外一律 1 起算。"""
    blocks = blocks_from_content_list([{"type": "text", "text": "x", "page_idx": 0}])
    assert blocks[0].page == 1


def test_table_html_becomes_markdown_table():
    """产品参数、报价都在表里；转不成 Markdown 表格，chunking 的
    「表格是原子块」就无从谈起。"""
    html = ("<table><tr><th>参数</th><th>取值</th></tr>"
            "<tr><td>识别码制</td><td>Code128、QR</td></tr>"
            "<tr><td>防护等级</td><td>IP65</td></tr></table>")
    blocks = blocks_from_content_list([
        {"type": "table", "table_body": html, "page_idx": 4,
         "table_caption": ["表 2 主要技术参数"]},
    ])

    assert len(blocks) == 1
    assert blocks[0].kind == "table"
    assert blocks[0].page == 5
    assert "表 2 主要技术参数" in blocks[0].text
    assert "| 参数 | 取值 |" in blocks[0].text
    assert "| 防护等级 | IP65 |" in blocks[0].text


def test_image_keeps_only_caption():
    """图片本身不入库，但图注常含关键信息。"""
    blocks = blocks_from_content_list([
        {"type": "image", "img_path": "x.jpg", "img_caption": ["图 3 整托识别工位布局"],
         "page_idx": 1},
        {"type": "image", "img_path": "y.jpg", "page_idx": 1},   # 无图注 → 丢弃
    ])
    assert len(blocks) == 1
    assert blocks[0].text == "图 3 整托识别工位布局"


def test_equation_and_code_are_wrapped():
    blocks = blocks_from_content_list([
        {"type": "equation", "text": "E = mc^2", "page_idx": 0},
        {"type": "code", "text": "print(1)", "page_idx": 0},
    ])
    assert blocks[0].text == "$$\nE = mc^2\n$$"
    assert blocks[1].text == "```\nprint(1)\n```"


def test_tolerates_missing_and_garbage_fields():
    """跨版本多一个少一个字段，不该让整份文档解析失败。"""
    blocks = blocks_from_content_list([
        {"type": "text"},                                   # 无 text → 跳过
        {"type": "text", "text": "  ", "page_idx": 1},      # 空白 → 跳过
        {"type": "text", "text": "有效", "text_level": "坏值"},  # 层级非数字 → 当正文
        "不是字典",                                          # 类型不对 → 跳过
        {"type": "未知类型", "text": "未知块也要保住", "page_idx": 0},
    ])
    texts = [b.text for b in blocks]
    assert "有效" in texts and "未知块也要保住" in texts
    assert next(b for b in blocks if b.text == "有效").level == 0


def test_text_as_list_is_joined():
    blocks = blocks_from_content_list([
        {"type": "text", "text": ["第一行", "第二行"], "page_idx": 0}])
    assert blocks[0].text == "第一行\n第二行"


# ==========================================================================
# HTML 表格转换
# ==========================================================================

def test_html_table_handles_rowspan_free_tables():
    md = html_table_to_markdown("<table><tr><td>a</td><td>b</td></tr>"
                                "<tr><td>1</td><td>2</td></tr></table>")
    assert md.splitlines()[0] == "| a | b |"
    assert md.splitlines()[-1] == "| 1 | 2 |"


def test_html_table_falls_back_to_raw_on_garbage():
    """解析不出行就原样返回，绝不吞内容。"""
    assert html_table_to_markdown("没有标签的纯文本") == "没有标签的纯文本"
    assert html_table_to_markdown("<table></table>") == "<table></table>"


def test_html_table_br_becomes_space():
    md = html_table_to_markdown("<table><tr><td>第一行<br/>第二行</td></tr></table>")
    assert "第一行 第二行" in md


# ==========================================================================
# 产物定位（_collect）
# ==========================================================================

def _write_output(root: Path, name: str, payload) -> Path:
    """模拟 MinerU 写出的产物目录（层级刻意做深，验证 glob 而非拼路径）。"""
    target = root / "扫描件" / "auto"
    target.mkdir(parents=True, exist_ok=True)
    path = target / name
    path.write_text(json.dumps(payload, ensure_ascii=False)
                    if not isinstance(payload, str) else payload, encoding="utf-8")
    return path


def _parser(tmp_path, **overrides) -> _MinerUParser:
    return _MinerUParser(Settings(index_dir=tmp_path / "idx", **overrides))


def test_collect_finds_content_list_anywhere_in_tree(tmp_path):
    out = tmp_path / "out"
    _write_output(out, "扫描件_content_list.json",
                  [{"type": "text", "text": "正文", "text_level": 1, "page_idx": 3}])

    blocks = _parser(tmp_path)._collect(out, Path("扫描件.pdf"))
    assert [(b.text, b.level, b.page) for b in blocks] == [("正文", 1, 4)]


def test_collect_prefers_v2_page_grouped_format(tmp_path):
    """v2 是按页分组的嵌套结构，页码在外层。"""
    out = tmp_path / "out"
    _write_output(out, "扫描件_content_list.json",
                  [{"type": "text", "text": "旧格式", "page_idx": 0}])
    _write_output(out, "扫描件_content_list_v2.json",
                  {"pages": [{"page_idx": 6,
                              "content": [{"type": "text", "text": "新格式"}]}]})

    blocks = _parser(tmp_path)._collect(out, Path("扫描件.pdf"))
    assert [(b.text, b.page) for b in blocks] == [("新格式", 7)]


def test_collect_falls_back_to_markdown(tmp_path):
    """没有 JSON 时退回读 .md——结构还在，页码丢了（如实记为第 1 页）。"""
    out = tmp_path / "out"
    _write_output(out, "扫描件.md", "# 一级标题\n\n正文内容。\n\n## 二级标题\n\n更多内容。")

    blocks = _parser(tmp_path)._collect(out, Path("扫描件.pdf"))
    assert [(b.level, b.text) for b in blocks][:2] == [(1, "一级标题"), (0, "正文内容。")]
    assert all(b.page == 1 for b in blocks)


def test_collect_returns_empty_when_nothing_produced(tmp_path):
    assert _parser(tmp_path)._collect(tmp_path / "empty", Path("x.pdf")) == []


def test_parse_without_mineru_installed_gives_install_hint(tmp_path, monkeypatch):
    monkeypatch.setattr(dp_mod.shutil, "which", lambda name: None)
    with pytest.raises(DocParserUnavailable) as exc:
        _parser(tmp_path).parse(Path("x.pdf"))
    msg = str(exc.value)
    assert "pip install" in msg and "mineru" in msg
    # 国内装不上模型是最常见的坑，提示里必须有
    assert "modelscope" in msg
    # 必须说清本地不需要 key，避免误上在线 API
    assert "不需要任何 API key" in msg


# ==========================================================================
# provider 解析与降级
# ==========================================================================

def test_auto_uses_builtin_when_mineru_absent(monkeypatch):
    monkeypatch.setattr(dp_mod.shutil, "which", lambda name: None)
    assert resolve_doc_parser("auto") == "builtin"


def test_auto_picks_mineru_when_executable_present(monkeypatch):
    monkeypatch.setattr(dp_mod.shutil, "which", lambda name: "C:/fake/mineru.exe")
    assert resolve_doc_parser("auto") == "mineru"


def test_explicit_setting_wins(monkeypatch):
    monkeypatch.setattr(dp_mod.shutil, "which", lambda name: "C:/fake/mineru.exe")
    assert resolve_doc_parser("builtin") == "builtin"


def test_builtin_parser_status(tmp_path):
    p = DocParser(Settings(index_dir=tmp_path / "i", doc_parser="builtin"))
    assert p.uses_builtin
    assert "pypdf" in p.status


# ==========================================================================
# 缓存
# ==========================================================================

class FakeBackend:
    name = "fake"
    available = True

    def __init__(self, blocks: list[ParsedBlock]) -> None:
        self.blocks = blocks
        self.calls = 0

    def parse(self, path: Path) -> list[ParsedBlock]:
        self.calls += 1
        return list(self.blocks)


def _fake_parser(tmp_path, blocks, provider="mineru") -> DocParser:
    p = DocParser(Settings(index_dir=tmp_path / "idx", doc_parser="builtin"))
    p.provider = provider
    p._backend = FakeBackend(blocks)
    return p


def test_result_is_cached_on_disk(tmp_path):
    """MinerU 一份文档可能跑几分钟，而 KBManager 每次启动都重扫 kb_docs。"""
    pdf = make_pdf(tmp_path / "手册.pdf", [["hello"]])
    parser = _fake_parser(tmp_path, [ParsedBlock(text="内容", page=1)])

    first = parser.parse(pdf)
    second = parser.parse(pdf)

    assert [b.text for b in first] == [b.text for b in second] == ["内容"]
    assert parser._backend.calls == 1          # 第二次走缓存


def test_cache_key_includes_backend(tmp_path):
    """换了 MinerU 后端（pipeline → hybrid）必须重新解析，不能吃旧缓存。"""
    pdf = make_pdf(tmp_path / "手册.pdf", [["hello"]])

    p1 = _fake_parser(tmp_path, [ParsedBlock(text="pipeline 的结果")])
    assert p1.parse(pdf)[0].text == "pipeline 的结果"

    p2 = DocParser(Settings(index_dir=tmp_path / "idx", doc_parser="builtin",
                            mineru_backend="hybrid-engine"))
    p2.provider = "mineru"
    p2._backend = FakeBackend([ParsedBlock(text="hybrid 的结果")])
    assert p2.parse(pdf)[0].text == "hybrid 的结果"
    assert p2._backend.calls == 1


# ==========================================================================
# 在线 API（mineru.net v4）—— 全程假 HTTP，不联网、不需要 token
# ==========================================================================

def _zip_with(payload) -> bytes:
    """造一个和真实产物同构的 zip：里面就是 content_list.json。"""
    import io
    import zipfile

    buf = io.BytesIO()
    with zipfile.ZipFile(buf, "w") as zf:
        zf.writestr("扫描件/auto/扫描件_content_list.json",
                    json.dumps(payload, ensure_ascii=False))
    return buf.getvalue()


class _Resp:
    def __init__(self, status=200, payload=None, content=b"", text="") -> None:
        self.status_code = status
        self._payload = payload
        self.content = content
        self.text = text or (json.dumps(payload, ensure_ascii=False) if payload else "")

    def json(self):
        if self._payload is None:
            raise ValueError("not json")
        return self._payload


class FakeRequests:
    """够用的 requests 替身：记录调用，按脚本回放响应。"""

    def __init__(self, *, states: list[str], zip_bytes: bytes,
                 post_resp: _Resp | None = None) -> None:
        self.states = list(states)
        self.zip_bytes = zip_bytes
        self.post_resp = post_resp or _Resp(payload={
            "code": 0, "msg": "ok",
            "data": {"batch_id": "batch-1", "file_urls": ["https://upload.example/x"]},
        })
        self.posts: list[tuple[str, dict]] = []
        self.puts: list[tuple[str, bytes, dict]] = []
        self.polls = 0

    # -- session --
    def Session(self):                      # noqa: N802 —— 对齐 requests 的命名
        outer = self

        class _S:
            headers: dict = {}

            def __enter__(self):
                return self

            def __exit__(self, *a):
                return False

            def post(self, url, json=None, timeout=None):
                outer.posts.append((url, json or {}))
                return outer.post_resp

            def get(self, url, timeout=None):
                outer.polls += 1
                state = (outer.states.pop(0) if outer.states else "done")
                item = {"file_name": "x.pdf", "state": state}
                if state == "done":
                    item["full_zip_url"] = "https://dl.example/result.zip"
                if state == "failed":
                    item["err_msg"] = "页数超出套餐限制"
                return _Resp(payload={"code": 0, "data": {"extract_result": [item]}})

        s = _S()
        s.headers = {}
        return s

    # -- 裸调用 --
    def put(self, url, data=None, timeout=None):
        self.puts.append((url, data, {"timeout": timeout}))
        return _Resp(status=200)

    def get(self, url, timeout=None):
        return _Resp(status=200, content=self.zip_bytes)


def _api_parser(tmp_path, fake, monkeypatch, **overrides) -> DocParser:
    monkeypatch.setitem(sys.modules, "requests", fake)
    settings = Settings(index_dir=tmp_path / "idx", doc_parser="mineru-api",
                        mineru_api_token="tok-abc",
                        mineru_api_poll_interval=0.01, **overrides)
    return DocParser(settings)


def test_api_happy_path(tmp_path, monkeypatch):
    fake = FakeRequests(states=["pending", "running", "done"],
                        zip_bytes=_zip_with([
                            {"type": "text", "text": "三、技术参数",
                             "text_level": 2, "page_idx": 6},
                            {"type": "text", "text": "防护等级 IP65", "page_idx": 6},
                        ]))
    parser = _api_parser(tmp_path, fake, monkeypatch)
    pdf = make_pdf(tmp_path / "手册.pdf", [["x"]])

    blocks = parser.parse(pdf)

    assert [(b.text, b.level, b.page) for b in blocks] == [
        ("三、技术参数", 2, 7), ("防护等级 IP65", 0, 7)]
    # 三步流程都走到了
    assert fake.posts[0][0].endswith("/api/v4/file-urls/batch")
    assert fake.puts and fake.puts[0][1] == pdf.read_bytes()
    assert fake.polls == 3                       # pending → running → done


def test_api_request_carries_documented_params(tmp_path, monkeypatch):
    fake = FakeRequests(states=["done"], zip_bytes=_zip_with([]))
    parser = _api_parser(tmp_path, fake, monkeypatch,
                         mineru_api_model="vlm", mineru_lang="ch")
    parser.parse(make_pdf(tmp_path / "手册.pdf", [["x"]]))

    body = fake.posts[0][1]
    assert body["model_version"] == "vlm"
    assert body["language"] == "ch"
    assert body["enable_table"] is True
    assert body["files"][0]["name"] == "手册.pdf"


def test_api_upload_url_gets_no_auth_header(tmp_path, monkeypatch):
    """预签名 URL 自带鉴权，再带 Authorization 会破坏签名校验（403）。"""
    fake = FakeRequests(states=["done"], zip_bytes=_zip_with([]))
    parser = _api_parser(tmp_path, fake, monkeypatch)
    parser.parse(make_pdf(tmp_path / "手册.pdf", [["x"]]))

    # 上传走的是模块级 put（无 session header），而不是带鉴权的 session
    assert fake.puts[0][0] == "https://upload.example/x"


def test_api_401_points_at_token_page(tmp_path, monkeypatch):
    fake = FakeRequests(states=["done"], zip_bytes=b"",
                        post_resp=_Resp(status=401, text="unauthorized"))
    parser = _api_parser(tmp_path, fake, monkeypatch)

    with pytest.raises(DocParserUnavailable) as exc:
        parser.parse(make_pdf(tmp_path / "手册.pdf", [["x"]]))
    assert "401" in str(exc.value)
    assert "mineru.net/apiManage/token" in str(exc.value)


def test_api_business_error_code_surfaced(tmp_path, monkeypatch):
    fake = FakeRequests(states=["done"], zip_bytes=b"",
                        post_resp=_Resp(payload={"code": 40003, "msg": "文件超出大小限制"}))
    parser = _api_parser(tmp_path, fake, monkeypatch)

    with pytest.raises(DocParserUnavailable) as exc:
        parser.parse(make_pdf(tmp_path / "手册.pdf", [["x"]]))
    assert "40003" in str(exc.value) and "文件超出大小限制" in str(exc.value)


def test_api_failed_state_surfaces_err_msg(tmp_path, monkeypatch):
    fake = FakeRequests(states=["failed"], zip_bytes=b"")
    parser = _api_parser(tmp_path, fake, monkeypatch)

    with pytest.raises(DocParserUnavailable) as exc:
        parser.parse(make_pdf(tmp_path / "手册.pdf", [["x"]]))
    assert "页数超出套餐限制" in str(exc.value)


def test_api_poll_timeout_reports_last_state(tmp_path, monkeypatch):
    fake = FakeRequests(states=["running"] * 50, zip_bytes=b"")
    parser = _api_parser(tmp_path, fake, monkeypatch, mineru_api_max_wait=0.05)

    with pytest.raises(DocParserUnavailable) as exc:
        parser.parse(make_pdf(tmp_path / "手册.pdf", [["x"]]))
    assert "超时" in str(exc.value)


def test_api_without_token_gives_hint(tmp_path, monkeypatch):
    monkeypatch.setitem(sys.modules, "requests",
                        FakeRequests(states=["done"], zip_bytes=b""))
    parser = DocParser(Settings(index_dir=tmp_path / "i", doc_parser="mineru-api",
                                mineru_api_token=""))
    assert parser.available is False
    with pytest.raises(DocParserUnavailable) as exc:
        parser.parse(make_pdf(tmp_path / "手册.pdf", [["x"]]))
    assert "MINERU_API_TOKEN" in str(exc.value)
    # 必须明确告知这条路会把文档传出内网
    assert "上传" in str(exc.value)


def test_api_zip_slip_members_are_skipped(tmp_path, monkeypatch):
    """zip 里的 `../` 路径不能被解到目录外面。"""
    import io
    import zipfile

    buf = io.BytesIO()
    with zipfile.ZipFile(buf, "w") as zf:
        zf.writestr("../evil.json", json.dumps([{"type": "text", "text": "坏文件"}]))
        zf.writestr("ok/扫描件_content_list.json",
                    json.dumps([{"type": "text", "text": "正常内容", "page_idx": 0}]))
    fake = FakeRequests(states=["done"], zip_bytes=buf.getvalue())
    parser = _api_parser(tmp_path, fake, monkeypatch)

    blocks = parser.parse(make_pdf(tmp_path / "手册.pdf", [["x"]]))
    assert [b.text for b in blocks] == ["正常内容"]


def test_api_result_is_cached_so_file_uploads_once(tmp_path, monkeypatch):
    """上传要花钱/占额度，同一份文档不该传两次。"""
    fake = FakeRequests(states=["done", "done"],
                        zip_bytes=_zip_with([{"type": "text", "text": "内容",
                                              "page_idx": 0}]))
    parser = _api_parser(tmp_path, fake, monkeypatch)
    pdf = make_pdf(tmp_path / "手册.pdf", [["x"]])

    parser.parse(pdf)
    parser.parse(pdf)
    assert len(fake.puts) == 1


def test_auto_never_picks_api_even_with_token(monkeypatch):
    """数据出网必须是人显式决定的，不能因为环境里有个 token 就自动发生。"""
    monkeypatch.setattr(dp_mod.shutil, "which", lambda name: None)
    monkeypatch.setenv("MINERU_API_TOKEN", "tok-abc")
    assert resolve_doc_parser("auto") == "builtin"


def test_api_status_flags_data_egress(tmp_path):
    p = DocParser(Settings(index_dir=tmp_path / "i", doc_parser="mineru-api",
                           mineru_api_token="tok"))
    # /api/health 上要一眼看得见文档会出网
    assert "出网" in p.status


# ==========================================================================
# 与 document_loader 的集成
# ==========================================================================

@pytest.fixture
def install_parser(monkeypatch, tmp_path):
    def _install(blocks: list[ParsedBlock]) -> DocParser:
        parser = _fake_parser(tmp_path, blocks)
        monkeypatch.setattr(dp_mod, "get_doc_parser", lambda: parser)
        return parser

    return _install


def test_parsed_blocks_become_pages_and_headings(tmp_path, install_parser):
    install_parser([
        ParsedBlock(text="Vision-M1 产品白皮书", page=1, level=1),
        ParsedBlock(text="面向工业标签识别的整机方案。", page=1),
        ParsedBlock(text="三、技术参数", page=7, level=2),
        ParsedBlock(text="| 参数 | 取值 |\n| --- | --- |\n| 防护等级 | IP65 |",
                    page=7, kind="table"),
    ])
    pdf = make_pdf(tmp_path / "白皮书.pdf", [["native text"]])
    doc = load_document(pdf)

    assert doc.metadata["doc_parser"] == "mineru"
    assert doc.metadata["table_blocks"] == 1
    assert doc.metadata["heading_blocks"] == 2
    assert "# Vision-M1 产品白皮书" in doc.text
    assert "## 三、技术参数" in doc.text
    # 页码要跟着块走，才能标出"手册.pdf p.7"这样的引用
    assert [s.label for s in doc.page_spans] == ["p.1", "p.7"]


def test_citation_carries_page_and_heading(tmp_path, install_parser):
    """整条链路的意义就在这一句：引用能指到"哪一页的哪一节"。"""
    from src.core.chunking import chunk_document, citation_of

    install_parser([
        ParsedBlock(text="三、技术参数", page=7, level=2),
        ParsedBlock(text="识别速度 ≤0.15s/次，防护等级 IP65。" * 6, page=7),
    ])
    doc = load_document(make_pdf(tmp_path / "手册.pdf", [["x"]]))
    chunks = chunk_document(doc)

    hit = next(c for c in chunks if "IP65" in c.content)
    assert citation_of(hit) == "手册.pdf p.7 三、技术参数"


def test_parser_failure_degrades_to_builtin(tmp_path, monkeypatch):
    """一份文档解析不了，不该让整个知识库入库停摆——退回 pypdf 至少还有文本。"""
    class Broken(FakeBackend):
        def parse(self, path: Path):
            raise DocParserUnavailable("模拟 MinerU 崩了")

    parser = _fake_parser(tmp_path, [])
    parser._backend = Broken([])
    monkeypatch.setattr(dp_mod, "get_doc_parser", lambda: parser)

    pdf = make_pdf(tmp_path / "手册.pdf", [["Fallback text from pypdf"]])
    doc = load_document(pdf)

    assert "Fallback text from pypdf" in doc.text
    assert doc.metadata["extractor"] in ("pypdf", "pdfplumber")


def test_empty_parse_result_degrades_to_builtin(tmp_path, install_parser):
    install_parser([])
    pdf = make_pdf(tmp_path / "手册.pdf", [["Native fallback content"]])
    doc = load_document(pdf)
    assert "Native fallback content" in doc.text


def test_legacy_binary_formats_go_through_mineru(tmp_path, install_parser):
    """.doc/.ppt/.xls 本项目自己解析不了，但 MinerU 认——配了就不该再报错。"""
    install_parser([ParsedBlock(text="旧版 Word 里的内容", page=1)])

    for name in ("旧稿.doc", "旧稿.ppt", "旧稿.xls"):
        path = tmp_path / name
        path.write_bytes(b"\xd0\xcf\x11\xe0")        # OLE 魔数
        doc = load_document(path)
        assert doc.doc_type == name.rsplit(".", 1)[1]
        assert "旧版 Word 里的内容" in doc.text


def test_legacy_formats_still_error_without_doc_parser(tmp_path, monkeypatch):
    """没配 MinerU 时行为不变：给出「另存为」的转换提示。"""
    parser = DocParser(Settings(index_dir=tmp_path / "i", doc_parser="builtin"))
    monkeypatch.setattr(dp_mod, "get_doc_parser", lambda: parser)

    path = tmp_path / "旧稿.doc"
    path.write_bytes(b"\xd0\xcf\x11\xe0")
    with pytest.raises(Exception) as exc:
        load_document(path)
    assert "另存为" in str(exc.value)


def test_image_falls_back_to_mineru_when_ocr_missing(tmp_path, install_parser,
                                                     monkeypatch):
    """两个可选依赖互为备胎：装了 OCR 或 MinerU 任意一个，图片输入就能用。"""
    from src.core import ocr as ocr_mod
    from src.core.ocr import OCREngine

    monkeypatch.setattr(
        ocr_mod, "get_ocr",
        lambda: OCREngine(Settings(index_dir=tmp_path / "o", ocr_provider="off")))
    install_parser([ParsedBlock(text="图里的文字", page=1)])

    img = tmp_path / "铭牌.png"
    img.write_bytes(b"png-bytes")
    doc = load_document(img)

    assert doc.doc_type == "image"
    assert "图里的文字" in doc.text


def test_oversized_file_is_rejected_before_upload(tmp_path, monkeypatch):
    """超限先在本地拦下：传上去再被拒，白花时间且报错未必说得清。"""
    fake = FakeRequests(states=["done"], zip_bytes=b"")
    parser = _api_parser(tmp_path, fake, monkeypatch, mineru_api_max_mb=0.0001)

    with pytest.raises(DocParserUnavailable) as exc:
        parser.parse(make_pdf(tmp_path / "大文件.pdf", [["x"] * 50]))
    assert "超过在线 API 上限" in str(exc.value)
    assert not fake.puts                          # 一个字节都没传


def test_builtin_provider_never_calls_mineru(tmp_path, monkeypatch):
    parser = DocParser(Settings(index_dir=tmp_path / "i", doc_parser="builtin"))
    monkeypatch.setattr(dp_mod, "get_doc_parser", lambda: parser)

    doc = load_document(make_pdf(tmp_path / "手册.pdf", [["Builtin path"]]))
    assert "Builtin path" in doc.text
    assert "doc_parser" not in doc.metadata
