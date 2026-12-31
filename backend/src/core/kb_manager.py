"""知识库入库（F-11 / F-12 / F-13 / F-16）。

把三份知识库 markdown 切成带来源的 chunk：
  产品知识库_模拟.md  → product_kb  （按「## 型号」切）
  客户案例库_模拟.md  → case_kb     （按「## 案例 N」切，抽案例编号）
  行业痛点库_模拟.md  → pain_kb     （按「### 痛点 N」切，抽量化数值）

切片粒度按「一个可独立引用的知识单元」定：一个型号 / 一个案例 / 一个痛点。
理由是方案 PPT 要标「内容依据：产品知识库 SR400」，引用单位就是型号本身；
按固定长度切会把参数表劈成两半，引用就没法指向了。
"""

from __future__ import annotations

import logging
import re
from dataclasses import dataclass, field, replace
from pathlib import Path
from typing import Iterable, Optional

from .chunking import ChunkingConfig, chunk_document, citation_of
from .config import Settings, get_settings
from .document_loader import (LEGACY_EXTS, SUPPORTED_EXTS, DocumentLoadError,
                              LoadedDocument, is_supported, load_document)

logger = logging.getLogger(__name__)

PRODUCT_KB = "product_kb"
CASE_KB = "case_kb"
PAIN_KB = "pain_kb"

MODEL_PATTERN = r"SR\d+(?:-[A-Z]?\d+)?(?:DP|C)?|FX\d+|M1"
"""型号名。产品库切块、案例配置抽型号、选型速查读型号、分词保留整词共用这一份——
原来四处各写一遍，加 FX 系列读码器时只改一处就会出现"产品库认、速查表不认"。
SR300C / SR300DP 的字母后缀必须吃进去，否则会退化成 SR300 与别的型号撞车。"""

STYLE_KB = "style_kb"
"""以往优秀方案的**话术库**。与上面三库不是同一类东西。

三库是**事实来源**：型号参数、案例效果、痛点数字，方案里的每个数字都要能
回指到其中某一块。话术库是**写法样本**：价值怎么铺陈、异议怎么接、
下一步怎么提——这些是表达，不是事实。

因此它有三条与三库相反的规矩：
  1. 没有主文件。三库各有一份约定结构的 md 打底，话术库完全来自销售上传。
  2. 入库即脱敏（见 redact.py）。以往方案里带着别的客户的公司名、联系人、
     报价，不脱敏就等于让 A 客户的报价有机会出现在 B 客户的方案里。
  3. 每块标 `fact_usable=False`，**不进事实核对底本**（HarnessContext.kb_text）。
     实测过：只有真实案例库时，"提效 15 倍" 这个知识库里不存在的数字会被
     D 维度拦下；一旦把以往方案也算进底本，同一句就放行了——因为别的客户
     方案里恰好写过类似数字。话术库进底本 = 给编造开后门。
"""


@dataclass
class KBChunk:
    """一个可独立引用的知识单元。"""

    chunk_id: str
    title: str
    content: str
    source: str
    collection: str
    metadata: dict = field(default_factory=dict)

    def searchable_text(self) -> str:
        return f"{self.title}\n{self.content}"


# --------------------------------------------------------------------------
# 解析
# --------------------------------------------------------------------------

def _split_sections(text: str, pattern: str) -> list[tuple[str, str]]:
    """按标题正则切分，返回 [(标题, 正文)]。"""
    matches = list(re.finditer(pattern, text, re.MULTILINE))
    out: list[tuple[str, str]] = []
    for i, m in enumerate(matches):
        start = m.end()
        end = matches[i + 1].start() if i + 1 < len(matches) else len(text)
        out.append((m.group(1).strip(), text[start:end].strip()))
    return out


def parse_product_kb(text: str, source_name: str) -> list[KBChunk]:
    """产品库：一个型号一个 chunk。「产品概览」「选型速查」单独成块。"""
    chunks: list[KBChunk] = []
    for title, body in _split_sections(text, r"^##\s+(.+)$"):
        if not body:
            continue
        # 型号名见 MODEL_PATTERN；「Vision-M1 系列产品概览」不是型号页。
        m = re.match(rf"({MODEL_PATTERN})\b", title)
        model = m.group(1) if m else title.split()[0]
        is_model_page = bool(m)

        chunks.append(
            KBChunk(
                chunk_id=f"{PRODUCT_KB}:{model}",
                title=title,
                content=body,
                source=f"{source_name} {model}",
                collection=PRODUCT_KB,
                metadata={
                    "model": model,
                    "is_model": is_model_page and "选型速查" not in title,
                    "codes": sorted(set(re.findall(
                        r"DataMatrix|Code128|PDF417|EAN/UPC|EAN|UPC|UDI|汉信码|一维码|QR", body))),
                    "scenarios": _extract_field(body, "适用场景"),
                    "differentiators": _extract_field(body, "差异化能力"),
                    "positioning": _extract_field(body, "定位"),
                },
            )
        )
    return chunks


def parse_case_kb(text: str, source_name: str) -> list[KBChunk]:
    """案例库：一个案例一个 chunk，metadata 带案例编号/行业/场景/配置/效果。"""
    chunks: list[KBChunk] = []
    for title, body in _split_sections(text, r"^##\s+(案例\s*\d+[：:].+)$"):
        case_no_m = re.search(r"(CASE-\d{4}-\d{3})", body)
        case_no = case_no_m.group(1) if case_no_m else title
        effects = _extract_bullets(body, "效果数据")
        chunks.append(
            KBChunk(
                chunk_id=f"{CASE_KB}:{case_no}",
                title=f"{case_no} {title}",
                content=body,
                source=f"{source_name} {case_no}",
                collection=CASE_KB,
                metadata={
                    "case_no": case_no,
                    "industry": _extract_field(body, "行业"),
                    "scenario": _extract_field(body, "场景"),
                    "scale": _extract_field(body, "客户规模"),
                    "config": _extract_field(body, "方案配置"),
                    "effects": effects,
                    "customer_alias": _customer_alias(title),
                    "models": sorted(set(re.findall(MODEL_PATTERN, body))),
                },
            )
        )
    return chunks


def parse_pain_kb(text: str, source_name: str) -> list[KBChunk]:
    """痛点库：一个痛点一个 chunk，抽出量化数值供方案「量化价值」引用。"""
    chunks: list[KBChunk] = []

    # 行业归属来自上一级 `## 行业痛点：快递物流`
    industry = ""
    industry_marks = {m.start(): m.group(1).strip()
                      for m in re.finditer(r"^##\s+行业痛点[：:]\s*(.+)$", text, re.MULTILINE)}

    for m in re.finditer(r"^###\s+(.+)$", text, re.MULTILINE):
        title = m.group(1).strip()
        start = m.end()
        nxt = re.search(r"^###\s+", text[start:], re.MULTILINE)
        body = text[start : start + nxt.start()].strip() if nxt else text[start:].strip()
        if not body:
            continue
        # 取位置在「当前痛点之前」的**最后一个**行业标记（最近的归属），
        # 不是第一个——否则所有痛点都会归到文件里最早的行业段。
        candidates = [v for pos, v in sorted(industry_marks.items()) if pos < m.start()]
        if candidates:
            industry = candidates[-1]
        pain_no_m = re.match(r"痛点\s*(\d+)", title)
        diff_no_m = re.match(r"难点\s*([A-Z]?\d+)", title)
        pain_id = (f"痛点{pain_no_m.group(1)}" if pain_no_m
                   else f"难点{diff_no_m.group(1)}" if diff_no_m else title[:12])
        chunks.append(
            KBChunk(
                chunk_id=f"{PAIN_KB}:{industry}:{pain_id}",
                title=f"{industry} {title}",
                content=body,
                source=f"{source_name} {industry} {pain_id}",
                collection=PAIN_KB,
                metadata={
                    "industry": industry,
                    "pain_id": pain_id,
                    "metrics": _extract_bullets(body, "量化数据"),
                    "origin": _extract_field(body, "来源"),
                    # 是否含可引用的量化数字——方案「量化价值」只引用有数字的
                    "has_numbers": bool(re.search(r"\d", body)),
                    "is_placeholder": "占位" in body,
                    # 定性难点（讲成因与选型要求，没有可引用的效益数字）与量化痛点分开用：
                    # 量化痛点进「量化价值」，定性难点单独成页「行业读码难点与成因」。
                    # 不能只看 has_numbers——难点正文里有「60–100cm」「2022」这类数字，
                    # 但它们不是成本/损失数据，进了量化价值就是把调研参数当效益说。
                    "kind": ("qualitative" if "**成因**" in body and "**量化数据**" not in body
                             else "quantified"),
                },
            )
        )
    return chunks


def _extract_field(body: str, label: str) -> str:
    m = re.search(rf"[-*]?\s*\*\*{re.escape(label)}\*\*[：:]\s*(.+)", body)
    return m.group(1).strip() if m else ""


def _extract_bullets(body: str, label: str) -> list[str]:
    """取 `**效果数据**：` 之后的缩进 bullet 列表。"""
    m = re.search(rf"\*\*{re.escape(label)}\*\*[：:]?\s*\n", body)
    if not m:
        return []
    out: list[str] = []
    for line in body[m.end() :].splitlines():
        stripped = line.strip()
        if not stripped:
            continue
        if re.match(r"^[-*]\s*\*\*", stripped):  # 下一个字段开始
            break
        if stripped.startswith(("-", "*")):
            out.append(stripped.lstrip("-* ").strip())
        elif out:
            break
    return out


def _customer_alias(title: str) -> str:
    """案例标题里的脱敏客户名——Harness D 维度的客户白名单靠它建立。"""
    m = re.search(r"案例\s*\d+[：:]\s*(.+)", title)
    if not m:
        return ""
    head = m.group(1).strip()
    m2 = re.match(_CUSTOMER_ALIAS_RE, head)
    return m2.group(1) if m2 else head


# 案例标题里的脱敏客户名。主体词表原本只有「药厂/汽配厂/食品厂/药房/分拨中心/公司/厂」，
# 遇到「华东某医药流通企业 GSP 验收提速」这类标题整条正则不命中，就把**整句标题**
# 当成客户名塞进白名单——白名单是 Harness D 判定"串客户"的依据，塞进去的垃圾条目
# 会让这道拦截形同虚设。这里把真实案例常用的主体词补全。
_CUSTOMER_ALIAS_RE = (
    r"((?:华东|华南|华北|华中|西南|西北|东北|江苏|山东|浙江|广东|河南|河北|安徽|福建|湖北|湖南)?"
    r"某?[^\s，,]{2,10}?"
    r"(?:药厂|汽配厂|食品厂|药房|分拨中心|配送中心|物流中心|研究院|集团|企业|公司|工厂|中心|厂))"
)


# --------------------------------------------------------------------------
# 入口
# --------------------------------------------------------------------------

KB_FILES: dict[str, tuple[str, object]] = {
    PRODUCT_KB: ("产品知识库_模拟.md", parse_product_kb),
    CASE_KB: ("客户案例库_模拟.md", parse_case_kb),
    PAIN_KB: ("行业痛点库_模拟.md", parse_pain_kb),
}

COLLECTIONS = tuple(KB_FILES)
"""三个**事实**知识库。凡是"方案里的数字要有出处"的逻辑都只看这三个。"""

ALL_COLLECTIONS = COLLECTIONS + (STYLE_KB,)
"""三库 + 话术库。建索引、统计、上传校验用这个；事实核对**不要**用。"""

# 专用解析器至少要覆盖这么多正文。三份现有 md 实测 0.81~0.86。
# 覆盖率低意味着**第一个标题之前的大段前言被丢掉了**——专用解析器只从第一个
# 命中的标题开始收，前面的内容一律不要。
_MIN_SPECIALIZED_COVERAGE = 0.5

# 单个 chunk 的体积上限。三份现有 md 的最大 chunk 是 453 字，留 4 倍余量。
# 超了说明「一个标题吞掉了整篇文档」：客户的白皮书里碰巧有一行 `## SR300`，
# 后面三十页全被算成这个型号的正文——切不开，引用还全标成那个型号。
_MAX_SPECIALIZED_CHUNK = 2000


def _coverage(chunks: list["KBChunk"], text: str) -> float:
    """专用解析器切出来的内容占原文的比例。"""
    if not text.strip():
        return 0.0
    return min(1.0, sum(len(c.content) for c in chunks) / len(text))


# 每个专用解析器的「领域信号」：解析结果里必须至少出现一个真正的知识单元标识，
# 才算这份文档确实属于该知识库的约定结构。
#
# 光看标题正则不够松紧得当——产品库匹配的是任意 `## 标题`，于是一份 Excel 报价单
# （每个工作表转成 `## 工作表：报价明细`）会被判定成「守约定」，切出 model
# 名叫「工作表：报价明细」的产品条目。这类 chunk 检索得到但 metadata 是废的，
# 选型加权、型号白名单全都用不上。
_DOMAIN_SIGNALS = {
    PRODUCT_KB: lambda cs: any(c.metadata.get("is_model") for c in cs),
    CASE_KB: lambda cs: any(str(c.metadata.get("case_no", "")).startswith("CASE-") for c in cs),
    PAIN_KB: lambda cs: any(str(c.metadata.get("pain_id", "")).startswith(("痛点", "难点")) for c in cs),
}


def _specialized_is_trustworthy(
    chunks: list["KBChunk"], text: str, collection: str
) -> tuple[bool, str]:
    """专用解析器的结果能不能用。返回 (可用, 不可用的原因)。"""
    signal = _DOMAIN_SIGNALS.get(collection)
    if signal is not None and not signal(chunks):
        return False, "未识别出该知识库的知识单元（型号 / 案例编号 / 痛点编号）"
    coverage = _coverage(chunks, text)
    if coverage < _MIN_SPECIALIZED_COVERAGE:
        return False, f"仅覆盖 {coverage:.0%} 正文，首个标题前的内容会被丢弃"
    oversized = max((len(c.content) for c in chunks), default=0)
    if oversized > _MAX_SPECIALIZED_CHUNK:
        return False, f"单个 chunk 达 {oversized} 字，标题未能真正切分文档"
    return True, ""


def redact_loaded_document(
    doc: LoadedDocument, known_customers: Optional[Iterable[str]] = None
) -> tuple[LoadedDocument, dict]:
    """脱敏一份已加载文档，**并保住页码**。

    直接 `redact(doc.text)` 会让 `page_spans` 全部作废：page_spans 是字符
    偏移，而脱敏会改变长度（`128000 元` 5 字 → `【金额】` 4 字）。偏移错位
    的后果不是报错而是**引用标错页**——比没有页码更糟，因为它看起来可信。
    所以这里逐段脱敏再重算偏移，页边界天然对齐。
    """

    from .redact import RedactionReport, redact_document

    if not doc.page_spans:
        text, report = redact_document(doc.text, known_customers=known_customers)
        return replace(doc, text=text, page_spans=[]), report.to_dict()

    report = RedactionReport()
    pieces: list[str] = []
    spans: list = []
    cursor = 0

    def take(chunk: str) -> str:
        nonlocal cursor
        clean, rep = redact_document(chunk, known_customers=known_customers)
        report.merge(rep)
        pieces.append(clean)
        cursor += len(clean)
        return clean

    # page_spans **不一定覆盖全文**：pptx / pdf 的页间分隔符（`\n\n`）通常
    # 落在两个 span 之间的缝隙里。只拼 span、把缝隙丢掉，会让下一页的
    # `## 幻灯片 2：…` 粘到上一页最后一行的尾巴上——标题不在行首，
    # 切块器就再也切不开了（实测：7 页的方案塌成 1 块，检索粒度全废）。
    # 所以这里逐段走完整篇文本，缝隙照样脱敏、照样保留。
    prev_end = 0
    for span in doc.page_spans:
        if span.start > prev_end:
            take(doc.text[prev_end:span.start])
        start = cursor
        take(doc.text[span.start:span.end])
        spans.append(replace(span, start=start, end=cursor))
        prev_end = span.end
    if prev_end < len(doc.text):
        take(doc.text[prev_end:])

    return replace(doc, text="".join(pieces), page_spans=spans), report.to_dict()


def parse_style_document(
    doc: LoadedDocument,
    *,
    config: Optional[ChunkingConfig] = None,
    known_customers: Optional[Iterable[str]] = None,
) -> list[KBChunk]:
    """以往方案 → 话术参考块。

    两处刻意与三库不同：

    **脱敏在切块之前**。切完再逐块脱，跨块的公司名就脱不掉了——
    「华运物流」落在上一块末尾、「股份有限公司」落在下一块开头，
    两块单看都不成词，正则谁也不命中，名字就这么漏出去了。

    **不试专用解析器**。以往方案是任意排版的 PPT/Word，没有
    `## 案例 3：` 这类约定结构；硬套只会拿到一块垃圾再回退，白跑一趟。
    """
    clean, redaction = redact_loaded_document(doc, known_customers)
    # 带上文档标识：脱敏发生在切块**之前**，所以每块挂的是同一份文档级留痕。
    # 汇总时必须靠它去重，否则金额条数会被乘上块数。
    redaction["source"] = doc.source_name
    chunks = _generic_chunks(clean, STYLE_KB, config=config)
    for c in chunks:
        # 机器可读的"这不是事实来源"标记。它跟着 chunk 走，所以即使将来
        # 有人把话术命中错接到 case_hits 上，kb_text() 也照样会把它排除。
        c.metadata["fact_usable"] = False
        c.metadata["redaction"] = redaction
        c.metadata.setdefault("doc_type", doc.doc_type)
    if chunks:
        logger.info("话术库入库 %s：%d 块，已脱敏 %s",
                    doc.source_name, len(chunks), redaction)
    return chunks


def parse_kb_document(
    doc: LoadedDocument,
    collection: str,
    *,
    config: Optional[ChunkingConfig] = None,
    known_customers: Optional[Iterable[str]] = None,
) -> list[KBChunk]:
    """一份文档 → 该知识库的 chunk 列表。

    两级策略：
      1. 先试该 collection 的**专用解析器**。文档若遵守约定结构
         （`## SR300-W40 …` / `## 案例 3：…` / `### 痛点 2 …`），
         就按知识单元切——一个型号/案例/痛点一块，引用粒度最好。
      2. 结构对不上（客户给的任意 PDF/Word/Excel 基本都是这种）→ 退到
         chunking.py 的通用结构化切块。

    先专用后通用，而不是直接一律通用：现有三份 md 的切法是被下游依赖的
    （known_models / customer_whitelist 都从 metadata 里取值），换成通用切块
    会让选型加权、客户白名单、量化数值引用同时失效。
    """
    if collection == STYLE_KB:
        return parse_style_document(doc, config=config, known_customers=known_customers)

    parser = KB_FILES.get(collection, (None, None))[1]
    if parser is not None:
        try:
            chunks = parser(doc.text, doc.source_name)  # type: ignore[operator]
        except Exception:                # 专用解析器是正则，脏文档上失败不该中断入库
            logger.warning("专用解析器在 %s 上失败，改用通用切块", doc.source_name, exc_info=True)
            chunks = []
        if chunks:
            ok, reason = _specialized_is_trustworthy(chunks, doc.text, collection)
            if ok:
                for c in chunks:
                    c.metadata.setdefault("doc_type", doc.doc_type)
                    c.metadata.setdefault("parser", "specialized")
                return chunks
            logger.info("%s 不适用 %s 的专用解析器（%s），改用通用切块",
                        doc.source_name, collection, reason)

    return _generic_chunks(doc, collection, config=config)


def _generic_chunks(
    doc: LoadedDocument, collection: str, *, config: Optional[ChunkingConfig] = None
) -> list[KBChunk]:
    """通用结构化切块 → KBChunk。专用解析器不适用时和话术库都走这里。"""
    out: list[KBChunk] = []
    for c in chunk_document(doc, config=config):
        meta = dict(c.metadata)
        meta["parser"] = "generic"
        out.append(KBChunk(
            # chunk_id 要在整个 collection 内唯一，且重复入库同一文件时保持稳定
            chunk_id=f"{collection}:{doc.source_name}#{c.index}",
            title=c.title,
            content=c.content,
            source=citation_of(c),
            collection=collection,
            metadata=meta,
        ))
    return out


def _source_tier(path: Path, text: str) -> str:
    """资料可信度分层：real（公司真实资料）/ simulated（模拟数据）/ provided（来源未标注）。

    kb_docs 里既有公司真实资料，也有早先为补齐行业而写的模拟补充——不能因为
    "放在 kb_docs 里"就当成真实的。文件名或开头声明里写了"模拟"就算模拟。
    """
    head = text[:300]
    if "模拟" in path.name or "模拟测试数据" in head or "模拟数据" in head:
        return "simulated"
    if "真实" in path.name:
        return "real"
    return "provided"


class KBManager:
    def __init__(self, settings: Optional[Settings] = None) -> None:
        self.settings = settings or get_settings()

    # -- 文件定位 ---------------------------------------------------------
    def resolve_path(self, collection: str) -> Path:
        """定位某个 collection 的主文件。

        约定的 `.md` 优先；找不到就按同名 stem 试其它受支持的扩展名——
        这样把「产品知识库_模拟.md」换成公司真实的「产品知识库_模拟.docx」
        或 `.pdf`，不用改一行代码或配置。
        """
        filename = KB_FILES[collection][0]
        primary = self.settings.testdata_dir / filename
        if primary.exists():
            return primary

        stem = Path(filename).stem
        for candidate in sorted(self.settings.testdata_dir.glob(f"{stem}.*")):
            if is_supported(candidate):
                logger.info("知识库 %s 使用替代格式：%s", collection, candidate.name)
                return candidate

        raise FileNotFoundError(
            f"知识库文件缺失：{primary}（同名的 "
            f"{'/'.join(sorted(SUPPORTED_EXTS))} 也没找到）\n"
            f"当前 TESTDATA_DIR = {self.settings.testdata_dir}\n"
            "模拟数据默认在 backend/data/testdata。放在别处时，"
            "请显式指定：\n"
            "  Windows : set TESTDATA_DIR=<绝对路径>\\测试数据\n"
            "  bash    : export TESTDATA_DIR=<绝对路径>/测试数据\n"
            "  docker  : compose 已固定挂到 /app/testdata，检查 deploy/.env 的 TESTDATA_DIR"
        )

    def extra_docs(self, collection: str) -> list[Path]:
        """用户自备文档目录：`<kb_docs_dir>/<collection>/*`。

        真实生产要把模拟数据换成公司文档。往这个目录
        丢 PDF/Word/PPT/Excel 即可，无需改解析器。
        """
        root = self.settings.kb_docs_dir / collection
        if not root.is_dir():
            return []
        # 旧版 .doc/.ppt/.xls 也放行：配了 MinerU 就能解析；没配则 load() 里
        # 逐份捕获异常跳过并记日志，不会影响其它文档入库。
        # `~$` 开头是 Office 编辑时的临时锁文件，不是内容。
        return sorted(p for p in root.rglob("*")
                      if p.is_file() and not p.name.startswith("~$")
                      and (is_supported(p) or p.suffix.lower() in LEGACY_EXTS))

    # -- 装载 -------------------------------------------------------------
    def load(self, collection: str) -> list[KBChunk]:
        base: list[KBChunk] = []
        # 话术库没有主文件：三库各有一份约定结构的 md 打底，它完全来自销售上传。
        if collection in KB_FILES:
            path = self.resolve_path(collection)
            tier = "simulated" if "模拟" in path.name else "base"
            for c in parse_kb_document(load_document(path), collection):
                c.metadata.setdefault("source_tier", tier)
                base.append(c)

        # 脱敏的后缀正则看不见没有后缀的简称（"云雀""蓝鲸"），所以把案例库里
        # 已知的客户名喂进去兜底。案例库的名字本身已经是脱敏过的别名，
        # 拿它当词典不会把新的真名带进来。
        known = self.customer_whitelist() if collection == STYLE_KB else None

        provided: list[KBChunk] = []
        for path in self.extra_docs(collection):
            try:
                doc = load_document(path)
                tier = _source_tier(path, doc.text)
                for c in parse_kb_document(doc, collection, known_customers=known):
                    c.metadata.setdefault("source_tier", tier)
                    provided.append(c)
            except DocumentLoadError as exc:
                # 单份文档坏掉不该让整个知识库起不来
                logger.warning("跳过无法解析的知识库文档 %s：%s", path.name, exc)

        # 同一知识单元（同一型号 / 案例 / 痛点）公司提供的资料覆盖内置模拟数据。
        # v2 资料上的 SR400 是 4 英寸屏手持终端，模拟库里写的是 5.5 英寸——
        # 两份并存的话，方案引哪一份参数取决于检索排序，同一个型号能写出两套参数。
        overridden = {c.chunk_id for c in provided}
        if overridden & {c.chunk_id for c in base}:
            logger.info("知识库 %s：公司资料覆盖模拟条目 %s", collection,
                        sorted(overridden & {c.chunk_id for c in base}))
        return [c for c in base if c.chunk_id not in overridden] + provided

    def load_all(self) -> dict[str, list[KBChunk]]:
        return {collection: self.load(collection) for collection in ALL_COLLECTIONS}

    def load_documents(
        self, paths: Iterable[Path | str], collection: str
    ) -> list[KBChunk]:
        """把任意一批文档切成指定 collection 的 chunk（不落盘，供 API 预览用）。"""
        known = self.customer_whitelist() if collection == STYLE_KB else None
        out: list[KBChunk] = []
        for path in paths:
            out.extend(parse_kb_document(load_document(Path(path)), collection,
                                         known_customers=known))
        return out

    def customer_whitelist(self) -> set[str]:
        """案例库中的脱敏客户名——只有这些名字允许出现在方案里（Harness D）。"""
        names = set()
        for chunk in self.load(CASE_KB):
            alias = chunk.metadata.get("customer_alias", "")
            if alias:
                names.add(alias)
        return names

    def known_models(self) -> set[str]:
        return {
            c.metadata["model"]
            for c in self.load(PRODUCT_KB)
            if c.metadata.get("is_model")
        }


def merge_redaction(chunks: Iterable[KBChunk]) -> dict:
    """把逐块的脱敏留痕合成一份文档级留痕。

    合成而不是只报总数：出了泄漏事故，「我们脱敏了」不算答案，
    「这份文档抹掉了这 3 个公司名」才算。公司名和联系人按集合去重
    （同一个名字在文档里出现十次是一件事），金额和联系方式按次数累计
    （每一处都是独立的一条商业信息）。
    """
    # 一份文档的所有 chunk 挂的是同一份文档级留痕（脱敏在切块之前做），
    # 所以先按文档去重再累加——否则一份切了 12 块的文档会把金额数报成 12 倍。
    per_doc: dict[str, dict] = {}
    for c in chunks:
        r = c.metadata.get("redaction")
        if r:
            per_doc[r.get("source") or c.source] = r

    orgs: set[str] = set()
    persons: set[str] = set()
    money = contacts = terms = 0
    for r in per_doc.values():
        orgs.update(r.get("orgs", []))
        persons.update(r.get("persons", []))
        money += r.get("money_count", 0)
        contacts += r.get("contacts_count", 0)
        terms += r.get("terms_count", 0)
    return {
        "orgs": sorted(orgs), "persons": sorted(persons),
        "money_count": money, "contacts_count": contacts, "terms_count": terms,
        "total": len(orgs) + len(persons) + money + contacts + terms,
        "documents": len(per_doc),
    }


def iter_all_chunks(chunks_by_collection: dict[str, list[KBChunk]]) -> Iterable[KBChunk]:
    for chunks in chunks_by_collection.values():
        yield from chunks
