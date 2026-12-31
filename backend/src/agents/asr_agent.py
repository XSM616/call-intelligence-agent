"""ASR 转写 Node（spec 5.1）。

职责：
  1. 语音 → 文本（FunASR 离线转写，私有化部署，数据不出内网）
  2. 说话人分离（销售 / 客户）
  3. 按语义停顿切分为带时间戳的 segments
  4. 术语词典后处理纠错

provider：
  - funasr  ：真实转写（需要 GPU/CPU 模型，`pip install funasr`）
  - fixture ：直接消费已有的转写文本（测试数据就是这种形态），
              走完全一致的后处理链路（分段 + 说话人 + 术语纠错）

这样开发期没有 funasr 也能把下游全链路跑通，接入真实录音时只换 provider。
"""

from __future__ import annotations

import logging
import re
from dataclasses import dataclass
from pathlib import Path
from typing import Iterable, Optional

import yaml

from ..core.config import Settings, get_settings
from ..core.document_loader import load_document
from ..models.schemas import CallTranscript, Segment

logger = logging.getLogger(__name__)

# [00:00] 销售：内容      /      [01:22] 客户: 内容      /      [02:10] 无说话人的内容
#
# 说话人后面**必须**跟冒号：早先写成 `(销售|客户)?\s*[:：]?`，两个都可选，于是
# 任何以「销售」「客户」开头的正文都会被吃掉前两个字当说话人——文档转写进来时
# 「销售通话转写记录」直接变成 speaker=销售 + text=通话转写记录。
# 全部测试数据（375 行）的说话人后面都有冒号，收紧无风险。
_LINE_RE = re.compile(
    r"^\s*\[(?P<mm>\d{1,2}):(?P<ss>\d{2})\]\s*"
    r"(?:(?P<speaker>销售|客户|坐席|客服)\s*[:：]\s*)?(?P<text>.*)$"
)


@dataclass
class TermRule:
    canonical: str
    variant: str


class TermCorrector:
    """行业术语纠错器。

    最长优先替换：先按 variant 字符长度降序排序，避免「一维」抢在「一维码」前面
    命中导致越纠越错。大小写不敏感（ASR 输出的英文大小写不稳定）。
    """

    def __init__(self, rules: Iterable[TermRule]) -> None:
        self._rules = sorted(rules, key=lambda r: len(r.variant), reverse=True)

    @classmethod
    def from_yaml(cls, path: Path) -> "TermCorrector":
        if not path.exists():
            logger.warning("术语词典不存在，跳过纠错：%s", path)
            return cls([])
        data = yaml.safe_load(path.read_text(encoding="utf-8")) or {}
        rules: list[TermRule] = []
        for entry in data.get("terms", []):
            canonical = entry.get("canonical", "").strip()
            if not canonical:
                continue
            for variant in entry.get("variants", []):
                variant = str(variant).strip()
                # 变体等于正确写法时跳过，否则会产生"自我替换"的假纠错记录
                if variant and variant.lower() != canonical.lower():
                    rules.append(TermRule(canonical=canonical, variant=variant))
        return cls(rules)

    def correct(self, text: str) -> tuple[str, list[dict]]:
        """返回 (纠正后文本, 纠错记录)。"""
        corrections: list[dict] = []
        result = text
        for rule in self._rules:
            pattern = re.compile(re.escape(rule.variant), re.IGNORECASE)
            hits = pattern.findall(result)
            if not hits:
                continue
            result = pattern.sub(rule.canonical, result)
            corrections.append(
                {
                    "before": rule.variant,
                    "after": rule.canonical,
                    "term": rule.canonical,
                    "count": len(hits),
                }
            )
        return result, corrections




# 说话人别名。除了「坐席/客服」这类同义写法，还收了 OCR 的实际误识别：
# 实测扫描件里 5/6 处未归属的发言都是「销售」被认成「肖售」。
# 说话人是个只有两个取值、且出现在结构化位置上的固定词表，做定向纠错很安全；
# 遇到新的错法往这里加即可，三条说话人正则都从这张表生成。
_SPEAKER_ALIAS = {
    "坐席": "销售", "客服": "销售",
    "肖售": "销售", "消售": "销售", "销佳": "销售",
    "客戶": "客户", "容户": "客户", "客广": "客户",
}
_SPEAKER_PATTERN = "|".join(sorted({"销售", "客户", *_SPEAKER_ALIAS},
                                   key=len, reverse=True))

# 归一化用：单独成行的时间戳 / 说话人 / 表格行
_TS_ONLY_RE = re.compile(r"^\[?(\d{1,2}):(\d{2})\]?$")
_SPEAKER_ONLY_RE = re.compile(rf"^({_SPEAKER_PATTERN})\s*[:：]?$")
_SPEAKER_LEAD_RE = re.compile(rf"^({_SPEAKER_PATTERN})\s*[:：]\s*(?P<text>.+)$")
_TABLE_ROW_RE = re.compile(r"^\|(?P<cells>.+)\|$")
_MD_FURNITURE = ("#", ">", "```", "**", "---", "===")

# OCR 版面重建后的形态：转写表格的左栏（时间戳/说话人）和右栏（正文）处在同一
# 视觉行，会被拼成一行，且时间戳没有方括号——
#     00:00 周经理您好，我是示例科技的小陈，……听说你们华运在做分拨中心的扫
#     销售 码升级，今天方便耽误您十分钟吗？
# 即「时间戳 + 正文第一行」「说话人 + 正文第二行」。不认这两种，整篇会被当成
# 续行糊成几大段，说话人归属全丢，下游只看客户话术的需求提取就全错了。
_TS_LEAD_RE = re.compile(r"^\[?(?P<mm>\d{1,2}):(?P<ss>\d{2})\]?\s+(?P<text>\S.*)$")
# 说话人后面必须有空白且有后续内容——「销售通话转写记录」是连写的，不会误命中
_SPEAKER_INLINE_RE = re.compile(rf"^(?P<who>{_SPEAKER_PATTERN})\s+(?P<text>\S.*)$")

# 版面解析器（MinerU）把转写表格还原成 Markdown 表格时，左栏那一格里
# 时间戳和说话人是**上下两行**，转成单元格就粘成了一个 token：
#     | 00:00销售 | 周经理您好，我是示例科技的小陈…… |
# 只认「整格是时间戳」或「整格是说话人」的话，这一行两边都不匹配，
# 整篇转写会一段都解析不出来（实测：0 段）。
_TS_SPEAKER_CELL_RE = re.compile(
    rf"^\[?(?P<mm>\d{{1,2}}):(?P<ss>\d{{2}})\]?\s*(?P<who>{_SPEAKER_PATTERN})\s*[:：]?$"
)

# 文档里的章节标题（「二、需求画像提取结果」「第三章 …」）。转写文档常在正文
# 前后附封面和附录，不切断的话附录会整段粘到最后一个 segment 的尾巴上。
# 对话里几乎不会出现这种独占一行的编号标题，误伤风险很低。
_SECTION_HEADING_RE = re.compile(
    r"^\s*(?:第[一二三四五六七八九十百]+[章节部分]|[一二三四五六七八九十]+、)\s*\S{0,30}$"
)


def normalize_transcript_text(text: str) -> str:
    """把各种来源的转写排版收敛成 `[mm:ss] 说话人：内容` 一行一段。

    为什么需要这一层：转写从 PDF/Word 进来时，原本一行的内容会被拆散——
    PDF 里时间戳和说话人各占一个表格单元格，抽出来就是

        00:00
        销售
        周经理您好，……
        码升级，今天方便耽误您十分钟吗？

    直接喂给 _LINE_RE 一条都匹配不上，segments 为空，需求提取拿到空转写。
    这里把它重新拼回一行；同时兼容三种常见排版：
      1. 已经规范的 `[00:00] 销售：内容`（幂等，不会二次改写）
      2. Word 表格 `| 00:00 | 销售 | 内容 |`
      3. 没有时间戳的 `销售：内容`（按出现顺序补等距时间戳）
    """
    out: list[str] = []
    ts: str = ""
    speaker: str = ""
    buf: list[str] = []
    seen_marker = False
    suppress = False
    last_seconds = -1          # 已落段的最大时间戳，用于识破附录里的回引

    def flush() -> None:
        """把缓冲区落成一行。第一个时间戳/说话人之前的内容一律丢弃——
        那是文档的封面、标题、元信息表，不是对话；留着会变成一条张冠李戴的
        `[00:00] 销售：…` 段落，直接污染需求提取。"""
        nonlocal buf, last_seconds
        body = "".join(buf).strip()
        buf = []
        if not body or not seen_marker:
            return
        out.append(f"[{ts or '00:00'}] {speaker}：{body}" if speaker
                   else f"[{ts or '00:00'}] {body}")
        m = _TS_ONLY_RE.match(ts or "00:00")
        if m:
            last_seconds = max(last_seconds, int(m.group(1)) * 60 + int(m.group(2)))

    for raw in text.splitlines():
        line = raw.strip()
        if not line or line.startswith(_MD_FURNITURE):
            continue

        # --- 文档章节标题：段落到此为止，并停止收正文 ---
        # 章节标题之后是附录（需求画像表、销售判断……），不是对话。一直收到
        # 下一个时间戳/说话人出现为止——真正的对话必然带这两种标记之一。
        if _SECTION_HEADING_RE.match(line):
            flush()
            speaker = ""
            suppress = True
            continue

        # --- Word/PDF 表格：| 时间 | 说话人 | 内容 | ---
        m_tbl = _TABLE_ROW_RE.match(line)
        if m_tbl:
            cells = [c.strip() for c in m_tbl.group("cells").split("|")]
            if all(set(c) <= set("-: ") for c in cells):     # Markdown 分隔行
                continue
            # 逐格分类：时间戳 / 说话人 / 两者粘在一起 / 正文
            cell_ts, cell_spk, rest = "", "", []
            for cell in cells:
                both = _TS_SPEAKER_CELL_RE.match(cell)
                if both:
                    cell_ts = f"{int(both.group('mm')):02d}:{both.group('ss')}"
                    cell_spk = both.group("who")
                    continue
                only_ts = _TS_ONLY_RE.match(cell)
                if only_ts:
                    cell_ts = f"{int(only_ts.group(1)):02d}:{only_ts.group(2)}"
                    continue
                if _SPEAKER_ONLY_RE.match(cell):
                    cell_spk = cell.rstrip(":：")
                    continue
                if cell:
                    rest.append(cell)

            body = " ".join(rest)
            if body and (cell_ts or cell_spk):
                flush()
                seen_marker, suppress = True, False
                ts = cell_ts or ts
                speaker = _SPEAKER_ALIAS.get(cell_spk, cell_spk) or speaker
                buf = [body]
                flush()
            continue

        # --- 单独一行的时间戳：新一段的开始 ---
        m_ts = _TS_ONLY_RE.match(line)
        if m_ts:
            flush()
            seen_marker, suppress = True, False
            ts = f"{int(m_ts.group(1)):02d}:{m_ts.group(2)}"
            speaker = ""
            continue

        # --- 单独一行的说话人 ---
        m_spk = _SPEAKER_ONLY_RE.match(line)
        if m_spk:
            name = m_spk.group(1)
            who = _SPEAKER_ALIAS.get(name, name)
            # 标签可能出现在正文**之后**：OCR 版面里单行放得下的发言，
            # 左栏的说话人会掉到正文下一行独占一行。这时它属于刚攒的这一段，
            # 先 flush 再赋值等于把标签安给了下一段，整篇说话人集体错位一格。
            if buf and not speaker:
                speaker = who
                continue
            flush()
            seen_marker, suppress = True, False
            speaker = who
            continue

        # --- 已经规范的整行 ---
        m_line = _LINE_RE.match(line)
        if m_line and m_line.group("mm"):
            flush()
            seen_marker, suppress = True, False
            ts = f"{int(m_line.group('mm')):02d}:{m_line.group('ss')}"
            raw_spk = m_line.group("speaker") or ""
            speaker = _SPEAKER_ALIAS.get(raw_spk, raw_spk)
            buf = [m_line.group("text").strip()]
            continue

        # --- OCR 版面：「00:00 正文第一行」 ---
        m_ts_lead = _TS_LEAD_RE.match(line)
        if m_ts_lead:
            secs = int(m_ts_lead.group("mm")) * 60 + int(m_ts_lead.group("ss"))
            # 附录里的「原文依据」列长得和对话行一模一样（`06:16 已在比价；…`），
            # 光靠形状分不开。判据用时间：对话时间戳单调递增，附录是回引更早的点。
            # 所以正文已经走完、又处在章节标题之后、时间戳还往回跳 —— 那是附录。
            if suppress and out and secs <= last_seconds:
                continue
            flush()
            seen_marker, suppress = True, False
            ts = f"{int(m_ts_lead.group('mm')):02d}:{m_ts_lead.group('ss')}"
            speaker = ""          # 说话人在下一行左栏，等它来补
            buf = [m_ts_lead.group("text").strip()]
            continue

        # --- OCR 版面：「销售 正文第二行」 ---
        m_inline = _SPEAKER_INLINE_RE.match(line)
        if m_inline:
            who = _SPEAKER_ALIAS.get(m_inline.group("who"), m_inline.group("who"))
            if buf and not speaker:
                # 正在攒一段且还没定说话人 —— 这就是被拼进来的左栏标签：
                # 补上说话人，正文接着往下攒，**不能** flush（否则一段被劈成两段）
                speaker = who
                buf.append(m_inline.group("text").strip())
                continue
            flush()               # 否则当作新一轮发言
            seen_marker, suppress = True, False
            speaker = who
            ts = ts or "00:00"
            buf = [m_inline.group("text").strip()]
            continue

        # --- 没有时间戳的「销售：内容」 ---
        m_lead = _SPEAKER_LEAD_RE.match(line)
        if m_lead:
            flush()
            seen_marker, suppress = True, False
            name = m_lead.group(1)
            speaker = _SPEAKER_ALIAS.get(name, name)
            ts = ts or "00:00"
            buf = [m_lead.group("text").strip()]
            continue

        if not suppress:
            buf.append(line)      # 续行（PDF 折行）

    flush()

    # 全篇都没有时间戳时补等距时间戳，让下游的 timestamp 显示与切分逻辑照常工作
    if out and all(l.startswith("[00:00]") for l in out) and len(out) > 1:
        out = [re.sub(r"^\[00:00\]", f"[{i * 15 // 60:02d}:{i * 15 % 60:02d}]", l)
               for i, l in enumerate(out)]
    return "\n".join(out)


def parse_transcript_text(text: str) -> list[Segment]:
    """把 `[mm:ss] 说话人：内容` 形式的转写文本解析成 segments。

    没有说话人标注的行归到上一段（ASR 长句被折行的情况）；
    end 用下一段的 start 推断，最后一段按字数估一个时长。
    """
    segments: list[Segment] = []
    for raw_line in text.splitlines():
        line = raw_line.strip()
        if not line or line.startswith(("#", ">", "```", "|", "**", "---")):
            continue
        m = _LINE_RE.match(line)
        if not m:
            if segments:  # 续行
                segments[-1].text += line
            continue
        start = int(m.group("mm")) * 60 + int(m.group("ss"))
        content = m.group("text").strip()
        if not content:
            continue
        segments.append(
            Segment(
                speaker=m.group("speaker") or "unknown",
                text=content,
                start=float(start),
                end=float(start),
            )
        )

    # 一条都没解析出来 → 多半是 PDF/Word 抽出来的排版被打散了，归一化后重试。
    # normalize 的输出必然符合 _LINE_RE，所以最多递归一层。
    if not segments:
        normalized = normalize_transcript_text(text)
        if normalized and normalized != text:
            return parse_transcript_text(normalized)

    for i, seg in enumerate(segments):
        if i + 1 < len(segments):
            seg.end = max(segments[i + 1].start, seg.start)
        else:
            # 末段：按中文语速 ~4.5 字/秒 估
            seg.end = seg.start + max(2.0, len(seg.text) / 4.5)
    return segments


class ASRAgent:
    def __init__(self, settings: Optional[Settings] = None) -> None:
        self.settings = settings or get_settings()
        self.corrector = TermCorrector.from_yaml(
            self.settings.skills_dir / "need_extraction" / "term_dict.yaml"
        )

    # -- 对外入口 ---------------------------------------------------------
    def transcribe(
        self,
        *,
        audio_path: str = "",
        transcript_text: str = "",
        document_path: str = "",
        apply_correction: bool = True,
    ) -> CallTranscript:
        """录音 / 转写文本 / 转写文档 → CallTranscript。

        三条入口，优先级 transcript_text > document_path > audio_path：
          - transcript_text：已有文本（测试数据即此形态）
          - document_path  ：客户给的 PDF/Word/PPT/Excel 转写稿，先转 Markdown
                             再走与文本完全一致的归一化 + 分段 + 术语纠错
          - audio_path     ：真录音，需 provider=funasr
        """
        if transcript_text:
            raw_text = transcript_text
            model_name = "fixture"
        elif document_path:
            doc = load_document(document_path)
            if doc.is_empty:
                raise RuntimeError(
                    f"{Path(document_path).name} 未提取到文本。"
                    "若是扫描件 PDF 需先做 OCR；若是录音请走 audio_path。"
                )
            raw_text = normalize_transcript_text(doc.text) or doc.text
            model_name = f"document:{doc.doc_type}"
        elif audio_path and self.settings.asr_provider == "funasr":
            raw_text = self._funasr_transcribe(audio_path)
            model_name = self.settings.asr_model
        elif audio_path:
            raise RuntimeError(
                f"asr_provider={self.settings.asr_provider} 无法处理音频 {audio_path}；"
                "请安装 funasr 并设置 ASR_PROVIDER=funasr，或直接传 transcript_text。"
            )
        else:
            raise ValueError("transcript_text / document_path / audio_path 至少要给一个")

        corrections: list[dict] = []
        if apply_correction:
            raw_text, corrections = self.corrector.correct(raw_text)

        segments = parse_transcript_text(raw_text)
        return CallTranscript(
            audio_path=audio_path,
            segments=segments,
            full_text="\n".join(s.text for s in segments),
            asr_model=model_name,
            corrections=corrections,
        )

    # -- FunASR ----------------------------------------------------------
    def _funasr_transcribe(self, audio_path: str) -> str:
        """FunASR 离线转写 + 说话人分离（spec 5.1）。

        用 paraformer-zh + fsmn-vad + ct-punc + cam++ 说话人模型，
        输出 `[mm:ss] 销售/客户：内容` 形式，与 fixture 路径同构。
        """
        try:
            from funasr import AutoModel  # type: ignore
        except ImportError as exc:
            raise RuntimeError(
                "ASR_PROVIDER=funasr 但 funasr 未安装：pip install funasr modelscope"
            ) from exc

        # paraformer-zh 在两个下载源指向不同模型：ModelScope 上的带时间戳，按标点切句；
        # HF 上的不带，FunASR 退化为按 VAD 片段切句——所以把断句静音从默认 800ms 调短，
        # 否则一问一答停顿不够长时，两个人的话会并进同一段
        model = AutoModel(
            model=self.settings.asr_model,
            vad_model="fsmn-vad",
            vad_kwargs={"max_end_silence_time": 500},
            punc_model="ct-punc",
            spk_model="cam++",  # 声纹聚类做说话人分离
            hub=self.settings.asr_hub,
            disable_update=True,
        )
        # 销售通话是两方对话：不给定人数时聚类会把同一个人拆成好几类
        result = model.generate(input=audio_path, batch_size_s=300, preset_spk_num=2)
        return self._funasr_to_text(result)

    @staticmethod
    def _funasr_to_text(result: list[dict]) -> str:
        """FunASR 返回值 → `[mm:ss] 销售/客户：内容`。"""
        if not result:
            return ""

        sentences = result[0].get("sentence_info") or []
        if not sentences:
            return f"[00:00] {result[0].get('text', '')}"

        # 声纹聚类只给 spk id，需要映射到销售/客户。
        # 启发式：先开口的一般是销售（我方外呼），故 spk of first sentence -> 销售。
        first_spk = sentences[0].get("spk", 0)
        full, pos = result[0].get("text", ""), 0
        lines: list[str] = []
        for sent in sentences:
            start_ms = int(sent.get("start", 0))
            mm, ss = divmod(start_ms // 1000, 60)
            speaker = "销售" if sent.get("spk", 0) == first_spk else "客户"
            # 正文字段名随模式变：有时间戳时是 text，退化到 VAD 片段时是不带标点的 sentence
            text = sent.get("text")
            if not text:
                text, pos = _take_with_punct(full, pos, sent.get("sentence") or "")
            text = text.strip()
            if text:
                lines.append(f"[{mm:02d}:{ss:02d}] {speaker}：{text}")
        return "\n".join(lines)


def _take_with_punct(full: str, pos: int, bare: str) -> tuple[str, int]:
    """从带标点的全文里取出与 bare（无标点）对应的一段，返回 (带标点文本, 新位置)。

    对不上就原样返回 bare、位置不动——宁可少标点，也不能改字。
    """
    want = [c for c in bare if c.isalnum()]
    i = pos
    for c in want:
        while i < len(full) and not full[i].isalnum():
            i += 1
        if i >= len(full) or full[i].lower() != c.lower():
            return bare, pos
        i += 1
    while i < len(full) and not full[i].isalnum():
        i += 1
    return full[pos:i], i


# --------------------------------------------------------------------------
# 测试数据装载
# --------------------------------------------------------------------------

# 测试数据里样本标题的几种写法：
#   模拟通话转写.md      -> ## 样本 1：…
#   通话转写_ASR噪声版.md -> ## 噪声样本 1：…
#   PPTEval评测用例.md    -> ## 评测样本 1：…
#   多轮通话合并样本.md   -> ## 通话 1（2026-07-10，首次咨询）
_SAMPLE_HEADING_RE = re.compile(r"^##\s*(?:噪声样本|评测样本|样本|通话)\s*(\d+)")
_CODE_BLOCK_RE = re.compile(r"```(.*?)```", re.DOTALL)


def load_transcript_samples(path: Path) -> dict[str, str]:
    """从测试数据 md 里抽取「样本 N → 转写文本」。

    测试数据的格式是 `## 样本 1：xxx` 后跟一个 ``` 围栏包住的对话块，
    围栏外还有「预期需求画像」等说明文字——只取围栏内的内容。
    """
    text = path.read_text(encoding="utf-8")
    samples: dict[str, str] = {}
    current: Optional[str] = None
    buffer: list[str] = []

    for line in text.splitlines():
        heading = _SAMPLE_HEADING_RE.match(line.strip())
        if heading:
            if current and buffer:
                samples[current] = _first_code_block("\n".join(buffer))
            current = heading.group(1)
            buffer = []
            continue
        if current:
            buffer.append(line)

    if current and buffer:
        samples[current] = _first_code_block("\n".join(buffer))

    samples = {k: v for k, v in samples.items() if v.strip()}

    # 有些文件（如 超长通话_分块测试.md）整篇就是一段转写，没有样本级标题。
    # 这时把整个文件当作样本 1，调用方不必为它写特例。
    if not samples:
        whole = _first_code_block(text)
        if whole.strip():
            samples["1"] = whole

    return samples


def _first_code_block(chunk: str) -> str:
    m = _CODE_BLOCK_RE.search(chunk)
    if m:
        return m.group(1).strip()
    # 没有围栏就退回抓所有形如 [mm:ss] 的行
    return "\n".join(l for l in chunk.splitlines() if _LINE_RE.match(l.strip()))
