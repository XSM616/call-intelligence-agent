"""OCR provider（扫描件 PDF 与图片输入的识别层）。

沿用项目既有的 provider 降级哲学：

    ppstructure : PaddleOCR PP-StructureV3。版面分析 + 表格识别，直接产出
                  Markdown。需要 `pip install "paddleocr[doc-parser]"`。
    paddle      : PaddleOCR PP-OCRv6（3.7 起的默认模型）。纯文字识别，
                  需要 `pip install paddleocr paddlepaddle`。
    off         : 不做 OCR。扫描件给出明确的安装提示，而不是静默返回空文本。

默认 `auto`：装了 paddleocr 就用 PP-OCRv6，没装就是 off。
PP-StructureV3 要**显式** `OCR_PROVIDER=ppstructure` 才启用（原因见 resolve_provider）。
无论走哪条，两个后端共用同一个出口 `OCREngine.recognize()`，
document_loader 那侧不需要知道差别——「用哪个模型」是运行时配置，不是架构决定。

为什么不上 PaddleOCR-VL：官方推荐配置是 8GB+ 显存 + vLLM 后端、CC≥8.0 的 N 卡，
CPU 只是"技术上支持"。挂上它，「开发机零配置也能跑通全链路」就不成立了。

—— 关于 OCR 结果的可信度 ——
本项目的红线是「LLM 只做组织表达，不做事实创造」。OCR 是另一个会**凭空造事实**
的环节：把 SR300 认成 SR3OO，下游就会引用一个不存在的型号。所以：
  1. 每页记录平均置信度，低于阈值的整页打警告
  2. 逐字段的低置信文本用 `⟨?⟩` 标注保留，而不是丢掉或假装正确
  3. chunk metadata 带 `ocr=True`，方案里的引用可以据此提示人工核对
"""

from __future__ import annotations

import hashlib
import json
import logging
import re
from dataclasses import dataclass, field
from functools import lru_cache
from pathlib import Path
from typing import Any, Optional, Sequence

from .config import Settings, get_settings

logger = logging.getLogger(__name__)

INSTALL_HINT = (
    "扫描件/图片需要 OCR，当前未安装。二选一：\n"
    "  pip install paddleocr paddlepaddle          # PP-OCRv6，纯文字识别，轻\n"
    '  pip install "paddleocr[doc-parser]"         # 追加 PP-StructureV3，表格能还原成 Markdown 表格'
)

# 识别不出的低置信片段用它标注——保留位置信息，但明确告诉人"这里没认准"
UNSURE_MARK = "⟨?⟩"


@dataclass
class OCRLine:
    """一行识别结果。box 为 (x0, y0, x1, y1)，用于重建阅读顺序。"""

    text: str
    confidence: float = 1.0
    box: tuple[float, float, float, float] = (0.0, 0.0, 0.0, 0.0)

    @property
    def top(self) -> float:
        return self.box[1]

    @property
    def left(self) -> float:
        return self.box[0]

    @property
    def height(self) -> float:
        return max(1.0, self.box[3] - self.box[1])


@dataclass
class OCRPage:
    """一页/一张图的识别结果。"""

    text: str = ""
    lines: list[OCRLine] = field(default_factory=list)
    engine: str = ""
    warnings: list[str] = field(default_factory=list)
    metadata: dict = field(default_factory=dict)

    @property
    def confidence(self) -> float:
        """按文本长度加权的平均置信度——长句认错的代价比短句大。"""
        if not self.lines:
            return 0.0
        total = sum(len(l.text) for l in self.lines) or len(self.lines)
        weighted = sum(l.confidence * (len(l.text) or 1) for l in self.lines)
        return weighted / total

    @property
    def is_empty(self) -> bool:
        return not self.text.strip()


class OCRUnavailable(RuntimeError):
    """未安装任何 OCR 后端。消息里带安装命令。"""


# --------------------------------------------------------------------------
# 版面重建：识别结果 → 有行有段的文本
# --------------------------------------------------------------------------

def lines_to_text(lines: Sequence[OCRLine], min_confidence: float = 0.5) -> str:
    """把带坐标的识别框重建成阅读顺序的文本。

    PaddleOCR 返回的是一堆无序的框，直接按返回顺序拼接会得到乱序文本。
    这里按「先分行、行内从左到右、行间从上到下」重建，并在行距明显变大时
    插入空行——空行是下游 chunking 切段落的依据，丢了整页就会糊成一段。
    """
    if not lines:
        return ""

    kept = [l for l in lines if l.text.strip()]
    if not kept:
        return ""

    # 按行分组：纵向中心相差小于半个行高就算同一行
    kept.sort(key=lambda l: (l.top, l.left))
    median_h = sorted(l.height for l in kept)[len(kept) // 2]
    rows: list[list[OCRLine]] = []
    for line in kept:
        if rows and abs(line.top - rows[-1][0].top) < median_h * 0.6:
            rows[-1].append(line)
        else:
            rows.append([line])

    out: list[str] = []
    prev_bottom: Optional[float] = None
    for row in rows:
        row.sort(key=lambda l: l.left)
        # 行距超过 1.6 倍行高 → 认为是新段落，补一个空行
        if prev_bottom is not None and row[0].top - prev_bottom > median_h * 1.6:
            out.append("")
        out.append(" ".join(_mark_unsure(l, min_confidence) for l in row).strip())
        prev_bottom = max(l.box[3] for l in row)

    text = "\n".join(out)
    return re.sub(r"\n{3,}", "\n\n", text).strip()


def _mark_unsure(line: OCRLine, min_confidence: float) -> str:
    """低置信片段保留原文但打标记。

    不丢弃：丢了下游连"这里有东西没认出来"都不知道。
    不静默通过：型号、数量、金额认错会直接变成方案里的假事实。
    """
    if line.confidence >= min_confidence:
        return line.text
    return f"{line.text}{UNSURE_MARK}"


# --------------------------------------------------------------------------
# 后端
# --------------------------------------------------------------------------

class _PaddleOCRBackend:
    """PP-OCRv6 / PP-OCRv5（`paddleocr` 基础安装）。

    PaddleOCR 2.x / 3.x 的 API 和返回结构都变过，这里做一层归一：
      2.x : ocr.ocr(img, cls=True) -> [[ [box, (text, score)], ... ]]
      3.x : ocr.predict(img)       -> [{rec_texts, rec_scores, rec_polys/dt_polys}]
    只认结构不认版本号，装的是哪个小版本都能跑。
    """

    name = "paddle"

    def __init__(self, settings: Settings) -> None:
        self.settings = settings
        self._ocr: Any = None

    def _engine(self) -> Any:
        if self._ocr is not None:
            return self._ocr
        try:
            from paddleocr import PaddleOCR  # type: ignore
        except ImportError as exc:
            raise OCRUnavailable(INSTALL_HINT) from exc

        lang = self.settings.ocr_lang

        # enable_mkldnn=False 是绕开上游 bug 的必需项，不是调优：
        # PaddleOCR 3.7.0 + PaddlePaddle 3.3.x 在 CPU 上跑推理会抛
        #   NotImplementedError: (Unimplemented) ConvertPirAttribute2RuntimeAttribute
        #   not support [pir::ArrayAttribute<pir::DoubleAttribute>]
        #   ... onednn_instruction.cc
        # 即新 PIR 执行器把算子属性转给 oneDNN 时遇到未实现的类型。3.2.x 及更早正常。
        # 见 PaddleOCR#18162 / Paddle#77340。mkldnn 只是 CPU 加速，关掉只损失速度。
        # 上游修好后可以设 OCR_ENABLE_MKLDNN=true 打开。
        base: dict[str, Any] = {"lang": lang}
        if not self.settings.ocr_enable_mkldnn:
            base["enable_mkldnn"] = False
        if self.settings.ocr_det_model:
            base["text_detection_model_name"] = self.settings.ocr_det_model
        if self.settings.ocr_rec_model:
            base["text_recognition_model_name"] = self.settings.ocr_rec_model

        # 文档方向分类 / 图像矫正是 3.x 默认开启的预处理，各自要多下一个模型、
        # 多花一次推理。对歪斜的拍照件有用，对规整扫描件是纯开销，故可配。
        preprocess: dict[str, Any] = {}
        if not self.settings.ocr_doc_preprocess:
            preprocess = {"use_doc_orientation_classify": False, "use_doc_unwarping": False}

        # 3.x 用 use_textline_orientation，2.x 用 use_angle_cls；参数名给错会直接 TypeError。
        # 逐个降级尝试，最后退到只给 lang（任何版本都接受）。
        for kwargs in (
            {**base, **preprocess, "use_textline_orientation": True},
            {**base, "use_textline_orientation": True},
            {**base, "use_angle_cls": True, "show_log": False},
            {"lang": lang},
        ):
            try:
                self._ocr = PaddleOCR(**kwargs)
                logger.info("PaddleOCR 初始化成功：%s", kwargs)
                return self._ocr
            except (TypeError, ValueError) as exc:
                logger.debug("PaddleOCR(%s) 不接受该参数组合：%s", kwargs, exc)
        raise OCRUnavailable("PaddleOCR 已安装但无法初始化，请检查 paddlepaddle 是否装好")

    def recognize(self, image_path: Path) -> OCRPage:
        engine = self._engine()
        raw: Any
        if hasattr(engine, "predict"):
            raw = engine.predict(str(image_path))
        else:                                        # 2.x
            raw = engine.ocr(str(image_path), cls=True)

        lines = _normalize_paddle_result(raw)
        page = OCRPage(
            text=lines_to_text(lines, self.settings.ocr_min_confidence),
            lines=lines,
            engine=self.name,
            metadata={"line_count": len(lines)},
        )
        return page


class _PPStructureBackend:
    """PP-StructureV3（`paddleocr[doc-parser]`）。

    比纯 OCR 多的是版面分析和表格识别，能直接吐 Markdown——表格还原成
    Markdown 表格，正好接住 chunking 那条「表格是原子块」的规则。
    扫描版报价单、产品参数表用它才有意义。
    """

    name = "ppstructure"

    def __init__(self, settings: Settings) -> None:
        self.settings = settings
        self._pipe: Any = None

    def _engine(self) -> Any:
        if self._pipe is not None:
            return self._pipe
        try:
            from paddleocr import PPStructureV3  # type: ignore
        except ImportError as exc:
            raise OCRUnavailable(
                'PP-StructureV3 需要：pip install "paddleocr[doc-parser]"'
            ) from exc
        self._pipe = PPStructureV3()
        return self._pipe

    def recognize(self, image_path: Path) -> OCRPage:
        results = self._engine().predict(str(image_path))
        markdown, lines = _normalize_structure_result(results)
        return OCRPage(
            text=markdown,
            lines=lines,
            engine=self.name,
            metadata={"has_markdown": bool(markdown), "line_count": len(lines)},
        )


def _normalize_paddle_result(raw: Any) -> list[OCRLine]:
    """把 PaddleOCR 各版本的返回值收敛成 OCRLine 列表。"""
    lines: list[OCRLine] = []
    if not raw:
        return lines

    for item in raw if isinstance(raw, (list, tuple)) else [raw]:
        # --- 3.x：字典式结果（或带 .json / .res 属性的对象）---
        data = item
        if not isinstance(data, dict):
            for attr in ("json", "res", "_json"):
                candidate = getattr(item, attr, None)
                if isinstance(candidate, dict):
                    data = candidate
                    break
        if isinstance(data, dict):
            data = data.get("res", data) if isinstance(data.get("res"), dict) else data
            texts = data.get("rec_texts")
            if texts is not None:
                scores = data.get("rec_scores") or [1.0] * len(texts)
                polys = (data.get("rec_polys") or data.get("dt_polys")
                         or data.get("rec_boxes") or [])
                for i, text in enumerate(texts):
                    lines.append(OCRLine(
                        text=str(text).strip(),
                        confidence=float(scores[i]) if i < len(scores) else 1.0,
                        box=_poly_to_box(polys[i] if i < len(polys) else None),
                    ))
                continue

        # --- 2.x：[[box, (text, score)], ...] ---
        if isinstance(item, (list, tuple)):
            for entry in item:
                parsed = _parse_v2_entry(entry)
                if parsed is not None:
                    lines.append(parsed)
    return lines


def _parse_v2_entry(entry: Any) -> Optional[OCRLine]:
    if not isinstance(entry, (list, tuple)) or len(entry) < 2:
        return None
    box, payload = entry[0], entry[1]
    if isinstance(payload, (list, tuple)) and len(payload) >= 2:
        text, score = payload[0], payload[1]
    else:
        text, score = payload, 1.0
    try:
        confidence = float(score)
    except (TypeError, ValueError):
        confidence = 1.0
    return OCRLine(text=str(text).strip(), confidence=confidence, box=_poly_to_box(box))


def _poly_to_box(poly: Any) -> tuple[float, float, float, float]:
    """四点多边形（或已经是 xyxy）→ 外接矩形。"""
    if poly is None:
        return (0.0, 0.0, 0.0, 0.0)
    try:
        pts = [(float(p[0]), float(p[1])) for p in poly]
    except (TypeError, ValueError, IndexError):
        try:
            vals = [float(v) for v in poly]
            if len(vals) == 4:
                return (vals[0], vals[1], vals[2], vals[3])
        except (TypeError, ValueError):
            pass
        return (0.0, 0.0, 0.0, 0.0)
    if not pts:
        return (0.0, 0.0, 0.0, 0.0)
    xs = [p[0] for p in pts]
    ys = [p[1] for p in pts]
    return (min(xs), min(ys), max(xs), max(ys))


def _normalize_structure_result(results: Any) -> tuple[str, list[OCRLine]]:
    """PP-StructureV3 → (Markdown, 行列表)。

    3.x 的结果对象上 markdown 可能是 str，也可能是 {'markdown_texts': ...} 字典，
    还可能只在 .json 里。挨个试，拿不到 Markdown 就退回用 OCR 行拼文本。
    """
    markdown_parts: list[str] = []
    lines: list[OCRLine] = []

    for item in results if isinstance(results, (list, tuple)) else [results]:
        md = getattr(item, "markdown", None)
        if isinstance(md, dict):
            md = md.get("markdown_texts") or md.get("text") or ""
        if isinstance(md, str) and md.strip():
            markdown_parts.append(md.strip())

        data = item if isinstance(item, dict) else getattr(item, "json", None)
        if isinstance(data, dict):
            inner = data.get("res") if isinstance(data.get("res"), dict) else data
            if not markdown_parts:
                candidate = inner.get("markdown")
                if isinstance(candidate, dict):
                    candidate = candidate.get("markdown_texts")
                if isinstance(candidate, str) and candidate.strip():
                    markdown_parts.append(candidate.strip())
            ocr_res = inner.get("overall_ocr_res") or inner
            if isinstance(ocr_res, dict) and ocr_res.get("rec_texts"):
                lines.extend(_normalize_paddle_result(ocr_res))

    markdown = "\n\n".join(markdown_parts).strip()
    if not markdown:
        markdown = lines_to_text(lines)
    return markdown, lines


class _NullBackend:
    """没装 OCR 时的占位后端。调用即抛带安装命令的异常。"""

    name = "off"

    def __init__(self, settings: Settings) -> None:
        self.settings = settings

    def recognize(self, image_path: Path) -> OCRPage:
        raise OCRUnavailable(INSTALL_HINT)


# --------------------------------------------------------------------------
# 引擎门面（含磁盘缓存）
# --------------------------------------------------------------------------

def _backend_available(name: str) -> bool:
    import importlib.util

    return importlib.util.find_spec("paddleocr") is not None


def resolve_provider(configured: str) -> str:
    """auto → 实际可用的后端名：装了 paddleocr 就是 paddle（PP-OCRv6），否则 off。

    **auto 永远不会自己选上 ppstructure**，要用必须显式 `OCR_PROVIDER=ppstructure`。
    两个原因：

    1. 探测不出来。`paddleocr` 基础包里就能 `from paddleocr import PPStructureV3`，
       import 成功不代表能跑——PP-StructureV3 真正依赖的是 `paddleocr[doc-parser]`
       → `paddlex[genai-client,ocr]` 这一串 extra。靠 import 判断会把只装了基础包的
       环境误判成"有 doc-parser"，然后在第一次识别时才炸。
    2. 就算能跑也不该偷偷用。PP-StructureV3 要额外拉版面检测、表格识别等一整套模型
       权重，比 PP-OCRv6 重得多。让轻装用户在毫不知情的情况下触发几百 MB 的下载，
       不是好的默认行为——重的那条路应当由人显式选择。
    """
    if configured != "auto":
        return configured
    return "paddle" if _backend_available("paddle") else "off"


class OCREngine:
    """对外统一入口。document_loader 只跟它打交道。

    带磁盘缓存：OCR 单页要 1~3 秒，而 `KBManager.load()` 每次进程启动都会重扫
    `kb_docs/`。没有缓存的话，知识库里放几份扫描件，每次起服务都要重跑一遍 OCR。
    缓存键 = 图片内容哈希 + 后端 + 语言，改了任何一项都会重新识别。
    """

    def __init__(self, settings: Optional[Settings] = None) -> None:
        self.settings = settings or get_settings()
        self.provider = resolve_provider(self.settings.ocr_provider)
        self._backend = {
            "ppstructure": _PPStructureBackend,
            "paddle": _PaddleOCRBackend,
        }.get(self.provider, _NullBackend)(self.settings)

    @property
    def available(self) -> bool:
        return self.provider != "off"

    @property
    def status(self) -> str:
        if not self.available:
            return "off（未安装 paddleocr）"
        return f"{self.provider}（lang={self.settings.ocr_lang}）"

    # -- 缓存 -------------------------------------------------------------
    def _cache_path(self, data: bytes) -> Path:
        digest = hashlib.sha256(data).hexdigest()[:32]
        key = f"{digest}-{self.provider}-{self.settings.ocr_lang}"
        root = self.settings.index_dir / "ocr_cache"
        root.mkdir(parents=True, exist_ok=True)
        return root / f"{key}.json"

    def _load_cache(self, path: Path) -> Optional[OCRPage]:
        if not path.exists():
            return None
        try:
            raw = json.loads(path.read_text(encoding="utf-8"))
        except (OSError, json.JSONDecodeError):
            return None
        return OCRPage(
            text=raw.get("text", ""),
            lines=[OCRLine(text=l["text"], confidence=l.get("confidence", 1.0),
                           box=tuple(l.get("box", (0, 0, 0, 0))))  # type: ignore[arg-type]
                   for l in raw.get("lines", [])],
            engine=raw.get("engine", self.provider),
            warnings=list(raw.get("warnings", [])),
            metadata={**raw.get("metadata", {}), "cached": True},
        )

    def _save_cache(self, path: Path, page: OCRPage) -> None:
        try:
            path.write_text(json.dumps({
                "text": page.text,
                "engine": page.engine,
                "warnings": page.warnings,
                "metadata": page.metadata,
                "lines": [{"text": l.text, "confidence": l.confidence, "box": list(l.box)}
                          for l in page.lines],
            }, ensure_ascii=False), encoding="utf-8")
        except OSError:                     # 缓存写不进去不该让识别失败
            logger.warning("OCR 缓存写入失败：%s", path, exc_info=True)

    # -- 识别 -------------------------------------------------------------
    def recognize_image(self, image_path: Path | str) -> OCRPage:
        """识别一张图片。未安装后端时抛 OCRUnavailable。"""
        image_path = Path(image_path)
        data = image_path.read_bytes()
        cache = self._cache_path(data)

        cached = self._load_cache(cache)
        if cached is not None:
            return cached

        page = self._backend.recognize(image_path)
        page.metadata.setdefault("source", image_path.name)

        threshold = self.settings.ocr_min_confidence
        if page.lines and page.confidence < threshold:
            page.warnings.append(
                f"{image_path.name} OCR 平均置信度 {page.confidence:.0%} 低于 "
                f"{threshold:.0%}，文中 {UNSURE_MARK} 处未认准，请人工核对后再用于方案"
            )
        self._save_cache(cache, page)
        return page


@lru_cache(maxsize=1)
def get_ocr() -> OCREngine:
    """全局单例。PaddleOCR 初始化要加载模型，每次新建会非常慢。"""
    return OCREngine()


def reset_ocr_cache() -> None:
    """测试用：改完配置后重新解析 provider。"""
    get_ocr.cache_clear()
