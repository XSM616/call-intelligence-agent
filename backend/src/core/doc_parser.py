"""文档解析 provider（PDF → 带结构的块序列）。

和 core/ocr.py 是**两个不同的层**，别混：

    ocr.py       像素 → 文字。解决"这页是图片，读不出字"。
    doc_parser   文档 → 结构。解决"字读出来了，但不知道哪句是标题、哪块是表格"。

    builtin : pypdf/pdfplumber 抽文本 + chunking 里的启发式结构推断。
              零配置、秒级、够用；代价是多栏排版和跨页表格会散架。
    mineru  : MinerU（opendatalab）。版面分析 + 阅读顺序 + 表格结构，
              产出带标题层级和页码的块序列。需要 `pip install mineru`。

为什么值得单独做一层：chunking 的三条核心规则——跟着标题层级切、表格是原子块、
面包屑当引用出处——**全部依赖结构**。喂给它没有结构的平铺文本，这三条就都空转了。
真实的公司产品手册、报价单是多栏排版套跨页表格，恰恰是 builtin 最弱的地方。

MinerU 3.4 的 pipeline 后端内部用的就是 PP-OCRv6，与 core/ocr.py 同一个识别模型——
所以这不是"换掉 PaddleOCR"，是在它之上加一层结构还原。两者叠加，不冲突。

—— 关于本模块的验证状态（如实说明）——
下面的 CLI 参数、`content_list.json` 字段（type / text_level / page_idx / bbox）
来自 MinerU 官方文档；但**没有在真实安装上跑通过**。因此实现上刻意选了最抗版本
漂移的接法：走 CLI 而不是 `mineru.cli.common.do_parse`（Python API 在 2.0 大改过），
产物用 glob 找而不是拼死路径，字段全部 `.get()` 带默认值。
"""

from __future__ import annotations

import hashlib
import json
import logging
import re
import shutil
import subprocess
import tempfile
from dataclasses import dataclass, field
from functools import lru_cache
from html.parser import HTMLParser
from pathlib import Path
from typing import Optional

from .config import Settings, get_settings

logger = logging.getLogger(__name__)

INSTALL_HINT = (
    "DOC_PARSER=mineru 需要先安装 MinerU（本地部署，不需要任何 API key）：\n"
    '  pip install -U "mineru[all]"          # Windows 需 Python 3.10-3.12\n'
    "  set MINERU_MODEL_SOURCE=modelscope    # 国内必设，默认走 HuggingFace 大概率连不上\n"
    "  mineru-models-download                # 交互式下载模型权重（数 GB）\n"
    "CPU 可跑（-b pipeline）；有 8GB+ 显存时 -b hybrid-engine 精度高得多\n"
    "（OmniDocBench 95.4 vs 86.5）。\n"
    "注意：mineru.net 的在线 API 才需要 token，那条路会把文档上传到第三方，\n"
    "与本项目「私有化部署、数据不出内网」的前提冲突，故本模块只接本地 CLI。"
)


@dataclass
class ParsedBlock:
    """一个带结构的内容块。

    刻意不直接返回 Markdown 字符串：页码和标题层级是结构信息，
    拼成字符串就丢了，而 document_loader 要靠它们建 page_spans、
    chunking 要靠标题层级切块、citation_of 要靠页码标出处。
    """

    text: str
    page: int = 1                 # 1 起算（MinerU 的 page_idx 是 0 起算）
    level: int = 0                # 0=正文，1..6=标题层级
    kind: str = "text"            # text | table | equation | code | image

    def to_markdown(self) -> str:
        if self.level:
            return f"{'#' * min(self.level, 6)} {self.text}".strip()
        return self.text.strip()


class DocParserUnavailable(RuntimeError):
    """未安装所选解析器。消息里带安装命令。"""


# --------------------------------------------------------------------------
# HTML 表格 → Markdown 表格
# --------------------------------------------------------------------------

class _TableExtractor(HTMLParser):
    """MinerU 的表格块给的是 HTML，而 chunking 的「表格是原子块」认的是
    Markdown 表格。这里做一次转换，用标准库，不引 bs4/lxml。"""

    def __init__(self) -> None:
        super().__init__(convert_charrefs=True)
        self.rows: list[list[str]] = []
        self._row: list[str] = []
        self._cell: list[str] = []
        self._in_cell = False

    def handle_starttag(self, tag: str, attrs) -> None:
        if tag == "tr":
            self._row = []
        elif tag in ("td", "th"):
            self._in_cell = True
            self._cell = []
        elif tag == "br" and self._in_cell:
            self._cell.append(" ")

    def handle_endtag(self, tag: str) -> None:
        if tag in ("td", "th"):
            self._row.append("".join(self._cell).strip())
            self._in_cell = False
        elif tag == "tr":
            if any(c for c in self._row):
                self.rows.append(self._row)
            self._row = []

    def handle_data(self, data: str) -> None:
        if self._in_cell:
            self._cell.append(data)


def html_table_to_markdown(html: str) -> str:
    """<table> → Markdown 表格。解析不出行就原样返回，绝不吞内容。"""
    if not html or "<" not in html:
        return html.strip()
    parser = _TableExtractor()
    try:
        parser.feed(html)
        parser.close()
    except Exception:                       # HTMLParser 对畸形标签容忍度有限
        logger.debug("表格 HTML 解析失败，按原文保留", exc_info=True)
        return html.strip()

    from .document_loader import rows_to_markdown_table

    return rows_to_markdown_table(parser.rows) or html.strip()


# --------------------------------------------------------------------------
# content_list.json → ParsedBlock
# --------------------------------------------------------------------------

def blocks_from_content_list(items: list[dict]) -> list[ParsedBlock]:
    """把 MinerU 的 content_list 扁平结构翻成块序列。

    字段依据官方文档：type / text / text_level / page_idx。
    全部 .get() 带默认值——跨版本多一个少一个字段都不该让整份文档解析失败。
    """
    blocks: list[ParsedBlock] = []
    for item in items:
        if not isinstance(item, dict):
            continue
        kind = str(item.get("type") or "text")
        page = int(item.get("page_idx") or 0) + 1

        if kind == "table":
            body = (item.get("table_body") or item.get("html")
                    or item.get("text") or "")
            text = html_table_to_markdown(str(body))
            caption = _join(item.get("table_caption"))
            if caption:
                text = f"{caption}\n\n{text}" if text else caption
            blocks.append(ParsedBlock(text=text, page=page, kind="table"))
            continue

        if kind == "equation":
            latex = item.get("text") or item.get("latex") or ""
            if latex:
                blocks.append(ParsedBlock(text=f"$$\n{latex}\n$$", page=page,
                                          kind="equation"))
            continue

        if kind == "image":
            # 图片本身不入库，但图注常含关键信息（"图 3 整托识别工位布局"）
            caption = _join(item.get("img_caption")) or _join(item.get("image_caption"))
            if caption:
                blocks.append(ParsedBlock(text=caption, page=page, kind="image"))
            continue

        if kind == "code":
            code = str(item.get("text") or "")
            if code.strip():
                blocks.append(ParsedBlock(text=f"```\n{code}\n```", page=page,
                                          kind="code"))
            continue

        text = item.get("text")
        if isinstance(text, list):
            text = "\n".join(str(t) for t in text)
        text = str(text or "").strip()
        if not text:
            continue
        try:
            level = int(item.get("text_level") or 0)
        except (TypeError, ValueError):
            level = 0
        blocks.append(ParsedBlock(text=text, page=page, level=max(0, level)))
    return blocks


def _join(value) -> str:
    if isinstance(value, (list, tuple)):
        return " ".join(str(v).strip() for v in value if str(v).strip())
    return str(value).strip() if value else ""


# --------------------------------------------------------------------------
# 后端
# --------------------------------------------------------------------------

class _MinerUParser:
    """通过 CLI 调 MinerU。

    为什么走 CLI 而不是 `mineru.cli.common.do_parse`：
      1. **抗版本漂移**。MinerU 2.0 把 Python API 整体重构过，CLI 的
         `-p/-o/-b/-m/-l` 反而一直稳定。本模块没条件在真实安装上回归，
         接稳定面是唯一负责任的选择。
      2. **进程隔离**。解析一份坏 PDF 把进程搞崩，不该带走整个 API 服务。
      3. 代价是每次调用都要重新加载模型（秒级到分钟级）——所以下面有磁盘缓存，
         并且这条路只用于知识库入库（低频、可离线），不用于在线转写。
    """

    name = "mineru"

    def __init__(self, settings: Settings) -> None:
        self.settings = settings

    @property
    def available(self) -> bool:
        return shutil.which("mineru") is not None

    def parse(self, path: Path) -> list[ParsedBlock]:
        if not self.available:
            raise DocParserUnavailable(INSTALL_HINT)

        out_dir = Path(tempfile.mkdtemp(prefix="cia_mineru_"))
        cmd = [
            "mineru", "-p", str(path), "-o", str(out_dir),
            "-b", self.settings.mineru_backend,
            "-m", self.settings.mineru_method,
            "-l", self.settings.mineru_lang,
        ]
        try:
            proc = subprocess.run(
                cmd, capture_output=True, text=True, encoding="utf-8",
                errors="replace", timeout=self.settings.mineru_timeout,
            )
            if proc.returncode != 0:
                tail = (proc.stderr or proc.stdout or "").strip().splitlines()[-5:]
                raise DocParserUnavailable(
                    f"MinerU 解析 {path.name} 失败（exit {proc.returncode}）：\n"
                    + "\n".join(tail)
                )
            return self._collect(out_dir, path)
        except subprocess.TimeoutExpired as exc:
            raise DocParserUnavailable(
                f"MinerU 解析 {path.name} 超时（>{self.settings.mineru_timeout}s）。"
                "调大 MINERU_TIMEOUT，或换更轻的 -b pipeline 后端。"
            ) from exc
        except FileNotFoundError as exc:
            raise DocParserUnavailable(INSTALL_HINT) from exc
        finally:
            shutil.rmtree(out_dir, ignore_errors=True)

    def _collect(self, out_dir: Path, source: Path) -> list[ParsedBlock]:
        return collect_outputs(out_dir, source)


def collect_outputs(out_dir: Path, source: Path) -> list[ParsedBlock]:
    """从 MinerU 的产物目录里捞结果。本地 CLI 和在线 API 共用。

    在线 API 返回的 zip 解开后，内容与本地 CLI 的输出目录同构——同一份
    `content_list.json`。所以两条路只有传输层不同，解析层完全复用。

    用 glob 而不是拼 `<out>/<stem>/<method>/<stem>.md`：目录布局在
    2.x→3.x 之间变过，写死路径就是给自己埋雷。优先级
    content_list_v2 > content_list > *.md ——前两者带页码和标题层级，
    .md 是丢失结构后的兜底。
    """
    for pattern in ("*content_list_v2.json", "*content_list.json"):
        for candidate in sorted(out_dir.rglob(pattern)):
            items = _load_json_list(candidate)
            if items:
                return blocks_from_content_list(items)

    for candidate in sorted(out_dir.rglob("*.md")):
        text = candidate.read_text(encoding="utf-8", errors="replace").strip()
        if text:
            logger.warning(
                "%s 未产出 content_list.json，退回读 Markdown——"
                "页码信息会丢失，引用只能指到文件名", source.name)
            return _blocks_from_markdown(text)
    return []


def _load_json_list(path: Path) -> list[dict]:
    try:
        data = json.loads(path.read_text(encoding="utf-8", errors="replace"))
    except (OSError, json.JSONDecodeError):
        logger.warning("读不了 %s", path, exc_info=True)
        return []
    # v2 是按页分组的 {"pages": [{"page_idx":.., "content": [...]}, ...]}
    if isinstance(data, dict):
        pages = data.get("pages") or data.get("content_list") or []
        flat: list[dict] = []
        for page in pages if isinstance(pages, list) else []:
            if not isinstance(page, dict):
                continue
            idx = page.get("page_idx", 0)
            for item in page.get("content") or page.get("blocks") or []:
                if isinstance(item, dict):
                    item.setdefault("page_idx", idx)
                    flat.append(item)
        return flat
    return [d for d in data if isinstance(d, dict)] if isinstance(data, list) else []


_MD_HEADING_RE = re.compile(r"^(#{1,6})\s+(.*\S)\s*$")


def _blocks_from_markdown(text: str) -> list[ParsedBlock]:
    """兜底：只有 .md 时按标题切块，页码统一记为第 1 页（确实不知道）。"""
    blocks: list[ParsedBlock] = []
    buf: list[str] = []

    def flush() -> None:
        body = "\n".join(buf).strip()
        if body:
            blocks.append(ParsedBlock(text=body, page=1))
        buf.clear()

    for line in text.splitlines():
        m = _MD_HEADING_RE.match(line)
        if m:
            flush()
            blocks.append(ParsedBlock(text=m.group(2), page=1, level=len(m.group(1))))
        else:
            buf.append(line)
    flush()
    return blocks


API_TOKEN_HINT = (
    "DOC_PARSER=mineru-api 需要设置 MINERU_API_TOKEN。\n"
    "  免费申领：https://mineru.net/apiManage/token\n"
    "  设置：set MINERU_API_TOKEN=<你的token>   （或写进项目根的 .env）\n"
    "注意这条路会把文档**上传到 mineru.net**。本项目其余环节（ASR/LLM/向量库）\n"
    "都可私有化部署，选它等于在文档解析这一环放弃了数据不出内网；\n"
    "处理真实客户资料前请确认合规。想留在内网就装本地版：DOC_PARSER=mineru。"
)

# 官方文档给的任务状态取值
_API_DONE = "done"
_API_FAILED = "failed"
_API_PENDING = {"waiting-file", "pending", "running", "converting"}


class _MinerUAPIParser:
    """MinerU 在线 API（mineru.net v4）。

    流程（三步，官方 v4）：
      1. POST /api/v4/file-urls/batch  → 拿 batch_id 和预签名上传 URL
      2. PUT  <预签名URL>               → 直传文件本体（**不能带额外 header**，
                                          带了签名校验会失败）
      3. GET  /api/v4/extract-results/batch/{batch_id} → 轮询到 done，
                                          拿 full_zip_url 下载产物 zip

    zip 解开后与本地 CLI 的输出目录同构，因此复用 collect_outputs()——
    两条路只有传输层不同。

    只用 requests（已是项目依赖），不引官方 SDK：省一个依赖，且这套 v4 协议
    足够简单，自己接反而更可控（超时、重试、错误信息都能按项目口径来）。

    —— 数据出网提示 ——
    每次上传都会打一条 WARNING 日志（文件名 + 目的地），让"哪份文档出过网"
    在日志里可审计。这不是形式主义：这个项目处理的是销售通话与客户资料。
    """

    name = "mineru-api"

    def __init__(self, settings: Settings) -> None:
        self.settings = settings

    @property
    def available(self) -> bool:
        return bool(self.settings.mineru_api_token.strip())

    # -- HTTP ------------------------------------------------------------
    def _session(self):
        try:
            import requests  # type: ignore
        except ImportError as exc:  # pragma: no cover —— requirements 里是必需依赖
            raise DocParserUnavailable("在线 API 需要 requests：pip install requests") from exc
        s = requests.Session()
        s.headers.update({
            "Authorization": f"Bearer {self.settings.mineru_api_token.strip()}",
            "Accept": "*/*",
        })
        return s

    def _check(self, resp, what: str) -> dict:
        """统一校验 HTTP 状态和业务 code。错误信息要能直接指导使用者。"""
        if resp.status_code == 401:
            raise DocParserUnavailable(
                f"{what} 被拒（401）：MINERU_API_TOKEN 无效或已过期。\n"
                "重新申领：https://mineru.net/apiManage/token")
        if resp.status_code == 429:
            raise DocParserUnavailable(f"{what} 触发限流（429），稍后重试或降低并发。")
        if resp.status_code >= 400:
            raise DocParserUnavailable(
                f"{what} 失败（HTTP {resp.status_code}）：{resp.text[:200]}")
        try:
            body = resp.json()
        except ValueError as exc:
            raise DocParserUnavailable(f"{what} 返回的不是 JSON：{resp.text[:200]}") from exc
        if body.get("code") not in (0, None):
            raise DocParserUnavailable(
                f"{what} 返回错误 code={body.get('code')}：{body.get('msg')}")
        return body.get("data") or {}

    # -- 主流程 ----------------------------------------------------------
    def parse(self, path: Path) -> list[ParsedBlock]:
        if not self.available:
            raise DocParserUnavailable(API_TOKEN_HINT)

        size_mb = path.stat().st_size / 1024 / 1024
        if size_mb > self.settings.mineru_api_max_mb:
            # 官方限制 ≤200MB / ≤200 页。先在本地拦下来，别把大文件传上去再被拒——
            # 传输本身要花时间，失败信息还未必说得清。
            raise DocParserUnavailable(
                f"{path.name} 有 {size_mb:.0f}MB，超过在线 API 上限 "
                f"{self.settings.mineru_api_max_mb:.0f}MB（另有 ≤200 页的限制）。"
                "请拆分文件，或改用本地版 DOC_PARSER=mineru。")

        base = self.settings.mineru_api_base.rstrip("/")
        timeout = self.settings.mineru_api_timeout
        logger.warning(
            "文档出网：正在把 %s（%.1f KB）上传到 %s 解析。"
            "该文件内容将离开内网，请确认合规。",
            path.name, path.stat().st_size / 1024, base)

        with self._session() as session:
            # 1) 申请上传地址
            payload = {
                "files": [{"name": path.name, "data_id": hashlib.sha256(
                    path.name.encode("utf-8")).hexdigest()[:16]}],
                "language": self.settings.mineru_lang,
                "model_version": self.settings.mineru_api_model,
                "enable_formula": self.settings.mineru_api_formula,
                "enable_table": self.settings.mineru_api_table,
            }
            if self.settings.mineru_method == "ocr":
                payload["files"][0]["is_ocr"] = True

            data = self._check(
                session.post(f"{base}/api/v4/file-urls/batch", json=payload,
                             timeout=timeout),
                "申请上传地址")
            batch_id = data.get("batch_id")
            urls = data.get("file_urls") or []
            if not batch_id or not urls:
                raise DocParserUnavailable(f"接口没返回 batch_id/file_urls：{data}")

            # 2) 直传文件。预签名 URL 自带鉴权，**不能**带 Authorization——
            #    带了会破坏签名校验，返回 403。所以这里用裸 put 而不是 session。
            import requests  # type: ignore

            put = requests.put(urls[0], data=path.read_bytes(), timeout=timeout)
            if put.status_code >= 400:
                raise DocParserUnavailable(
                    f"上传 {path.name} 失败（HTTP {put.status_code}）：{put.text[:200]}")

            # 3) 轮询
            zip_url = self._poll(session, base, batch_id, path)

        return self._download_and_collect(zip_url, path)

    def _poll(self, session, base: str, batch_id: str, path: Path) -> str:
        import time

        deadline = time.time() + self.settings.mineru_api_max_wait
        interval = self.settings.mineru_api_poll_interval
        last_state = ""
        while time.time() < deadline:
            data = self._check(
                session.get(f"{base}/api/v4/extract-results/batch/{batch_id}",
                            timeout=self.settings.mineru_api_timeout),
                "查询解析结果")
            for item in data.get("extract_result") or []:
                state = str(item.get("state") or "")
                if state == _API_DONE:
                    url = item.get("full_zip_url")
                    if not url:
                        raise DocParserUnavailable(f"{path.name} 解析完成但没给下载地址")
                    return url
                if state == _API_FAILED:
                    raise DocParserUnavailable(
                        f"{path.name} 解析失败：{item.get('err_msg') or '接口未给原因'}")
                last_state = state or last_state
            time.sleep(interval)

        raise DocParserUnavailable(
            f"{path.name} 解析超时（>{self.settings.mineru_api_max_wait}s，"
            f"最后状态 {last_state or '未知'}）。大文件可调大 MINERU_API_MAX_WAIT。")

    def _download_and_collect(self, zip_url: str, path: Path) -> list[ParsedBlock]:
        """下载产物 zip → 解开 → 复用与本地 CLI 相同的产物解析。"""
        import io
        import zipfile

        import requests  # type: ignore

        resp = requests.get(zip_url, timeout=self.settings.mineru_api_timeout)
        if resp.status_code >= 400:
            raise DocParserUnavailable(
                f"下载 {path.name} 的解析产物失败（HTTP {resp.status_code}）")

        out_dir = Path(tempfile.mkdtemp(prefix="cia_mineru_api_"))
        try:
            with zipfile.ZipFile(io.BytesIO(resp.content)) as zf:
                # 只解压需要的类型，避免 zip 里的意外路径（zip slip）
                for member in zf.namelist():
                    if member.endswith(("/", "\\")) or Path(member).is_absolute():
                        continue
                    if ".." in Path(member).parts:
                        continue
                    if member.lower().endswith((".json", ".md")):
                        zf.extract(member, out_dir)
            return collect_outputs(out_dir, path)
        except zipfile.BadZipFile as exc:
            raise DocParserUnavailable(f"{path.name} 的产物不是有效 zip") from exc
        finally:
            shutil.rmtree(out_dir, ignore_errors=True)


class _BuiltinParser:
    """占位后端：表示"走 document_loader 原有的 pypdf/pdfplumber 路径"。

    不在这里实现，避免和 document_loader 循环依赖——调用方看到 name=="builtin"
    就自己走老路。
    """

    name = "builtin"
    available = True

    def __init__(self, settings: Settings) -> None:
        self.settings = settings

    def parse(self, path: Path) -> list[ParsedBlock]:  # pragma: no cover
        raise NotImplementedError("builtin 由 document_loader 自行处理")


# --------------------------------------------------------------------------
# 门面
# --------------------------------------------------------------------------

def resolve_doc_parser(configured: str) -> str:
    """auto → 装了本地 MinerU 就用它，否则 builtin。

    **auto 永远不会选 `mineru-api`**，哪怕 token 已经配好——那条路会把文档
    上传到 mineru.net，数据出网必须是人显式做的决定，不能因为"环境里正好有个
    token"就自动发生。要用就写明 `DOC_PARSER=mineru-api`。

    本地 MinerU 则可以自动选：它是独立可执行文件，`shutil.which` 判断没有歧义，
    而且是几 GB 的刻意安装，装了却不用才反直觉。

    对比一下 ocr.resolve_provider 的取舍——那边 auto 也绝不自动选 PP-StructureV3，
    但理由不同：基础包里就能 import 到它，"import 成功"不代表"能跑"，误判要等到
    第一次识别才炸。三处默认值背后是三种不同的判断，不是照抄。
    """
    if configured != "auto":
        return configured
    return "mineru" if shutil.which("mineru") else "builtin"


class DocParser:
    """对外统一入口。带磁盘缓存——MinerU 一份文档可能跑几分钟，而
    KBManager 每次进程启动都要重扫 kb_docs/，不缓存就没法用。
    缓存键 = 文件内容哈希 + 后端 + method + lang。"""

    def __init__(self, settings: Optional[Settings] = None) -> None:
        self.settings = settings or get_settings()
        self.provider = resolve_doc_parser(self.settings.doc_parser)
        self._backend = {
            "mineru": _MinerUParser,
            "mineru-api": _MinerUAPIParser,
        }.get(self.provider, _BuiltinParser)(self.settings)

    @property
    def uses_builtin(self) -> bool:
        return self.provider == "builtin"

    @property
    def available(self) -> bool:
        return bool(getattr(self._backend, "available", False))

    @property
    def status(self) -> str:
        if self.uses_builtin:
            return "builtin（pypdf + 启发式结构推断）"
        if self.provider == "mineru-api":
            state = "已配 token" if self.available else "缺 MINERU_API_TOKEN"
            # 状态里显式标出"数据出网"，让它在 /api/health 上一眼可见
            return f"mineru-api（{self.settings.mineru_api_model}，{state}，⚠ 文档出网）"
        state = "就绪" if self.available else "未安装"
        return f"{self.provider}（{self.settings.mineru_backend}，{state}）"

    # -- 缓存 ------------------------------------------------------------
    def _cache_path(self, data: bytes) -> Path:
        digest = hashlib.sha256(data).hexdigest()[:32]
        variant = (self.settings.mineru_api_model if self.provider == "mineru-api"
                   else self.settings.mineru_backend)
        key = (f"{digest}-{self.provider}-{variant}"
               f"-{self.settings.mineru_method}-{self.settings.mineru_lang}")
        root = self.settings.index_dir / "docparse_cache"
        root.mkdir(parents=True, exist_ok=True)
        return root / f"{key}.json"

    def parse(self, path: Path | str) -> list[ParsedBlock]:
        path = Path(path)
        cache = self._cache_path(path.read_bytes())
        if cache.exists():
            try:
                raw = json.loads(cache.read_text(encoding="utf-8"))
                return [ParsedBlock(**b) for b in raw]
            except (OSError, json.JSONDecodeError, TypeError):
                logger.debug("解析缓存损坏，重新解析：%s", cache)

        blocks = self._backend.parse(path)
        try:
            cache.write_text(json.dumps([b.__dict__ for b in blocks],
                                        ensure_ascii=False), encoding="utf-8")
        except OSError:                       # 写不进缓存不该让解析失败
            logger.warning("解析缓存写入失败：%s", cache, exc_info=True)
        return blocks


@lru_cache(maxsize=1)
def get_doc_parser() -> DocParser:
    return DocParser()


def reset_doc_parser_cache() -> None:
    """测试用：改完配置后重新解析 provider。"""
    get_doc_parser.cache_clear()
