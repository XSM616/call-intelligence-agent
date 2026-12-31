"""需求提取评测（验收标准 2：与人工标注字段一致率 ≥ 85%）。

对齐《测试数据使用说明.md》步骤 2，但把里面示例脚本的 `pred == gold` 精确比较
换成**按字段类型分派的比较器**，原因：

  - gold 的 `barcode_types` 写作 `["Code128+QR"]`（一个字符串塞两种码），
    而提取器自然输出 `["Code128", "QR"]`——语义相同，字符串不等；
  - gold 的 `competitors` 是字符串 `"未提及"`，schema 里是 `List[str]`；
  - `daily_volume` 的 `"日产12000盒"` 与 `"日产 12000 盒"` 只差空格。

所以同时报两个口径，避免自欺：
  - strict ：原样字符串比较（等价于说明文档里的示例脚本）
  - lenient：按字段语义归一后比较（项目采用的口径）

两个口径都会打印每字段明细，哪个字段拖后腿一目了然。
通过 --dataset dev 或 --dataset test 可切到扩展集的合成对话与参考画像。
"""

from __future__ import annotations

import argparse
import json
import re
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Callable, Optional

import yaml

from ..agents.asr_agent import ASRAgent, load_transcript_samples
from ..agents.need_extractor import NeedExtractor
from ..core.config import Settings, get_settings
from ..models.schemas import NEED_FIELDS, NeedProfile

# gold 的 transcript_ref 形如 "通话转写_扩展20段.md 样本1"
_REF_RE = re.compile(r"(?P<file>[^\s]+\.md)\s*样本\s*(?P<index>\d+)")

LIST_FIELDS = {"barcode_types", "decision_roles", "concerns", "competitors"}
ENUM_FIELDS = {"industry", "scenario", "purchase_stage"}
TEXT_FIELDS = {"daily_volume", "budget_range"}

# legacy  —— 交付包里的 E01–E20（模板化长通话，历史基线）
# dev     —— v1 开发集 20 条，调规则/提示词用
# test    —— v1 测试集 100 条（AI 合成的困难片段，含 2026-11 复核修订）
# natural —— 口语化 / 长通话补充集：客户不照规格书说话，需求散在寒暄里
# robust  —— test 的保标签扰动版（中文数字、ASR 错字、寒暄、长通话、时间戳），
#            由 scripts/gen_robust_set.py 确定性生成，不要手改
# feedback —— 销售审核回流的真实样本（scripts/export_feedback_eval.py 导出），
#            需求画像以销售修正后的为准；label_quality 区分"改过"和"原样确认"
DATASETS = ("legacy", "dev", "test", "natural", "robust", "feedback")
FEEDBACK_PATH = Path(__file__).resolve().parents[2] / "data" / "eval" / "feedback" / "feedback.yaml"
EXTENDED_DATASETS = DATASETS[1:]
EXPANSION_DIR = Path(__file__).resolve().parents[2] / "data" / "eval" / "v1"


# --------------------------------------------------------------------------
# 归一化
# --------------------------------------------------------------------------

def _norm_scalar(value: Any) -> str:
    if value is None:
        return ""
    s = str(value).strip()
    if s in ("未提及", "unknown", "无", "N/A"):
        return ""
    return re.sub(r"\s+", "", s).lower()


def _split_codes(items: Any) -> set[str]:
    """把 ["Code128+QR"] 和 ["Code128","QR"] 拉平成同一个集合。

    括号里的限定语（"喷码(日期+批号)" 的 "日期+批号"）不能当成分隔符切开，
    所以先把括号内容摘出来保护，再按 + / 、 切分。
    """
    out: set[str] = set()
    for raw in _as_list(items):
        text = str(raw).strip()
        if not text:
            continue
        # 保护括号内容
        parens: list[str] = []

        def _stash(m: re.Match) -> str:
            parens.append(m.group(0))
            return f"\x00{len(parens) - 1}\x00"

        protected = re.sub(r"[（(][^)）]*[)）]", _stash, text)
        for piece in re.split(r"[+＋、,，/]", protected):
            piece = piece.strip()
            if not piece:
                continue
            restored = re.sub(r"\x00(\d+)\x00", lambda m: parens[int(m.group(1))], piece)
            norm = _norm_scalar(restored)
            if norm:
                out.add(norm)
    return out


def _as_list(value: Any) -> list[Any]:
    if value is None:
        return []
    if isinstance(value, list):
        return value
    s = str(value).strip()
    if not s or s in ("未提及", "unknown", "无"):
        return []
    return [s]


def _norm_quantity(value: Any) -> str:
    """产量/预算归一：只保留数字与单位，去掉「左右」「大概」这类模糊词。

    "日产12000盒" -> "日产12000盒"
    "旺季8000-10000盒/天" -> "8000-10000盒"（前缀/后缀差异不参与比较）
    """
    s = _norm_scalar(value)
    if not s:
        return ""
    s = re.sub(r"(左右|大概|大约|约|以内|上下)", "", s)
    s = s.replace("~", "-").replace("～", "-").replace("到", "-").replace("至", "-")
    nums = re.findall(r"\d+(?:\.\d+)?", s)
    units = re.findall(r"(盒|瓶|件|个|箱|料盒|托|台|袋|桶|包裹|片|万|千|元|家门店)", s)
    if not nums:
        return s
    return "-".join(nums) + "".join(dict.fromkeys(units))


# --------------------------------------------------------------------------
# 宽松口径的语义归一（2026-11 复核 v1 评测集时补的）
#
# 旧比较器在 v1 上把大量「格式不同、意思相同」判成错，真实模型的得分主要在
# 量格式而不是量理解：
#   - SKILL.md 要求码制「含限定语一并保留」，模型照做输出「盒上 DataMatrix」，
#     gold 写「DataMatrix」——比的应是识别载体，不是载体贴在哪；
#   - SKILL.md 要求「保留客户口径」，模型输出「一天六十四托」「四到六万」，
#     旧 _norm_quantity 只认阿拉伯数字；
#   - 量词表按「字符出现在哪儿都算」匹配，「这个岗最多2万」里的「个」被当成
#     量词，归一成「2个万」；「一台上限1.1万」与「1.1万/台」量词顺序不同也判错；
#   - 关注点是自由文本，整串相等的 Jaccard 几乎不可能命中（规则 5%、模型 4%）。
# 下面这组函数只在宽松口径里用，strict 口径保持原样字符串比较。
# --------------------------------------------------------------------------

# 码制规范名。顺序无关：每条规则独立判断字符串里有没有这个载体。
_CODE_CANON: tuple[tuple[re.Pattern, str], ...] = (
    (re.compile(r"data\s*matrix|\bdm码|得他矩阵|得塔矩阵|达特矩阵", re.I), "datamatrix"),
    (re.compile(r"code\s*128|扣德128|扣的128|靠得128|code一二八", re.I), "code128"),
    (re.compile(r"pdf\s*417|pdf四一七", re.I), "pdf417"),
    (re.compile(r"汉信码"), "汉信码"),
    (re.compile(r"(?<![a-z])qr(?![a-z])|酷儿码", re.I), "qr"),
    (re.compile(r"(?<![a-z])(?:ean|upc)", re.I), "ean"),
    (re.compile(r"一维码|条形码"), "一维码"),
    (re.compile(r"二维码"), "二维码"),
    (re.compile(r"喷码"), "喷码"),
)
# 用途/标准，不是载体："UDI 码用 DataMatrix 承载"。v1 标注规范明确只记载体。
_CODE_USAGE_RE = re.compile(r"udi|追溯码|溯源码|批次码|批号|gs1", re.I)
# 「Code128，不是 QR」——否定词到下一个标点之间的载体是被排除的。
# 否定词前必须是开头或标点，否则「识别」里的「别」也会被当成否定。
_NEGATED_SPAN_RE = re.compile(
    r"(?:^|(?<=[，,；;（(\s]))(?:不是|而不是|并非|而非|不要|别用|不用|撤掉|划掉)[^，,；;）)]*"
)


def _canon_codes(items: Any) -> set[str]:
    """码制 → 规范载体集合。认不出载体的条目保留归一后的原文（兼容旧 gold 的写法）。"""
    out: set[str] = set()
    for raw in _as_list(items):
        for piece in re.split(r"[+＋、/]", str(raw)):
            piece = _NEGATED_SPAN_RE.sub("", piece)
            found = {name for pat, name in _CODE_CANON if pat.search(piece)}
            if found:
                out |= found
            elif not _CODE_USAGE_RE.search(piece):
                norm = _norm_scalar(re.sub(r"[（(][^)）]*[)）]", "", piece))
                if norm:
                    out.add(norm)
    return out


_CN_DIGITS = {"零": 0, "〇": 0, "一": 1, "二": 2, "两": 2, "三": 3, "四": 4,
              "五": 5, "六": 6, "七": 7, "八": 8, "九": 9}
_CN_SMALL = {"十": 10, "百": 100, "千": 1000}
_CN_RUN_RE = re.compile(r"[零〇一二两三四五六七八九十百千万点]+")


def _cn_int(run: str) -> Optional[int]:
    """「一万八千」「一万八」「三百九十」「六十四」→ 整数；不像数字的返回 None。"""
    if not run or run.startswith(("万", "千", "百")):
        return None
    total, section, num, last_unit = 0, 0, 0, 1
    for ch in run:
        if ch in _CN_DIGITS:
            num = _CN_DIGITS[ch]
        elif ch in _CN_SMALL:
            unit = _CN_SMALL[ch]
            section += (num or 1) * unit
            num, last_unit = 0, unit
        elif ch == "万":
            section += num
            total += section * 10000
            section, num, last_unit = 0, 0, 10000
        else:
            return None
    # 口语省略末位单位：「一万八」= 18000、「三千五」= 3500、「四万一」= 41000
    if num and last_unit >= 100:
        section += num * (last_unit // 10)
        num = 0
    return total + section + num


def _cn_to_arabic(text: str) -> str:
    """把中文数字改写成阿拉伯数字，末尾的「万/千」保留为量级后缀。

    「一天六十四托」→「一天64托」、「四到六万」→「4到6万」、「七点二万」→「7.2万」、
    「八千到一万元」→「8千到1万元」。单个汉字只在后面紧跟量词时才改写——
    「一天」「一次」里的「一」不是数量，改了会抢在真正的数量前面被取走。
    """

    def repl(m: re.Match) -> str:
        run = m.group(0)
        if len(run) == 1:
            follow = text[m.end():m.end() + 2]
            if not follow.startswith((*_COUNT_UNITS, "到", "至", "-", "~", "～", "—")):
                return run
        suffix = ""
        # 只有「七点二万」「三千」这种前面没有量级字的，末尾万/千才是后缀；
        # 「一万八千」「五十万」的末位是数字本身的一部分
        if len(run) > 1 and run[-1] in "万千" and not any(c in "十百千万" for c in run[:-1]):
            suffix, run = run[-1], run[:-1]
        if "点" in run:
            head, _, tail = run.partition("点")
            whole = _cn_int(head) if head else 0
            if whole is None or not tail or any(c not in _CN_DIGITS for c in tail):
                return m.group(0)
            return f"{whole}.{''.join(str(_CN_DIGITS[c]) for c in tail)}{suffix}"
        value = _cn_int(run)
        if value is None:
            return m.group(0)
        return f"{value}{suffix}"

    return _CN_RUN_RE.sub(repl, text)


_COUNT_UNITS = ("料盒", "家门店", "包裹", "盒", "瓶", "件", "个", "箱", "托", "台", "袋", "桶",
                "片", "只", "组", "套", "卷", "张", "册", "杯", "包", "份", "家", "车")
_QTY_RE = re.compile(
    r"(?P<lo>\d+(?:\.\d+)?)\s*(?P<lo_mag>万|千)?\s*(?:元)?\s*"
    r"(?:(?:-|~|～|—|到|至)\s*(?P<hi>\d+(?:\.\d+)?)\s*(?P<hi_mag>万|千)?)?\s*"
    r"(?P<unit>" + "|".join(_COUNT_UNITS) + r")?"
)
# 「按什么计」：1.1万/台 与 1.1万（总包）是两回事。在改写中文数字之前的原文上判断。
_PER_UNIT_RULES: tuple[tuple[re.Pattern, str], ...] = (
    (re.compile(r"(?:/|每|单)\s*台|一台(?:的)?(?:上限|最多|不超过|预算|能花|设备|\s*[\d一二两三四五六七八九十])"
                r"|单价|单台|台价"), "台"),
    (re.compile(r"(?:/|每)\s*条?\s*线|一条线"), "线"),
    (re.compile(r"(?:/|每)\s*(?:家|个)?\s*店|一家店"), "店"),
    (re.compile(r"(?:/|每)\s*套"), "套"),
)
_MAG = {"万": 10_000, "千": 1_000, None: 1, "": 1}


@dataclass(frozen=True)
class _Quantity:
    lo: float
    hi: float
    unit: str
    per: str


def _parse_quantity(value: Any, kind: str = "volume") -> Optional[_Quantity]:
    """数量/金额 → (下限, 上限, 计数单位, 按什么计)。

    一句话里常有好几个数（「一台上限1.1万，总数没定」）：预算优先取带量级（万/千）
    的那个，产量优先取带量词的那个，都没有才取第一个。
    """
    raw = _norm_scalar(value)
    if not raw:
        return None
    s = _cn_to_arabic(raw)
    best, best_score = None, -1
    for m in _QTY_RE.finditer(s):
        has_mag = bool(m.group("lo_mag") or m.group("hi_mag"))
        score = (2 * has_mag + bool(m.group("unit"))) if kind == "budget" else \
                (2 * bool(m.group("unit")) + has_mag)
        if score > best_score:
            best, best_score = m, score
    if best is None:
        return None
    m = best
    lo, hi = float(m.group("lo")), float(m.group("hi")) if m.group("hi") else None
    hi_mag = m.group("hi_mag")
    lo_mag = m.group("lo_mag") or (hi_mag if hi is not None else None)  # 「4-6万」量级共用
    lo *= _MAG[lo_mag]
    hi = hi * _MAG[hi_mag or lo_mag] if hi is not None else lo
    per = next((name for pat, name in _PER_UNIT_RULES if pat.search(raw)), "")
    return _Quantity(lo=lo, hi=hi, unit=m.group("unit") or "", per=per)


def _quantity_equal(pred: Any, gold: Any, kind: str = "volume") -> bool:
    p, g = _parse_quantity(pred, kind), _parse_quantity(gold, kind)
    if p is None or g is None:
        return _norm_quantity(pred) == _norm_quantity(gold)
    close = (abs(p.lo - g.lo) <= 0.01 * max(g.lo, 1) and abs(p.hi - g.hi) <= 0.01 * max(g.hi, 1))
    unit_ok = not (p.unit and g.unit) or p.unit == g.unit
    return close and unit_ok and p.per == g.per


def _bigrams(s: str) -> set[str]:
    s = re.sub(r"[\W_]+", "", s.lower())
    return {s[i:i + 2] for i in range(len(s) - 1)} or ({s} if s else set())


def _concern_covered(gold_item: str, pred_items: list[str]) -> bool:
    g = re.sub(r"[\W_]+", "", gold_item.lower())
    gb = _bigrams(gold_item)
    for p_raw in pred_items:
        p = re.sub(r"[\W_]+", "", p_raw.lower())
        if not p or not g:
            continue
        if g in p or p in g:
            return True
        pb = _bigrams(p_raw)
        if gb and pb and 2 * len(gb & pb) / (len(gb) + len(pb)) >= 0.5:
            return True
        # 「强反光」vs「强光反射下读取」：字序不同、二元组不重合，但 gold 的字基本都在
        shared = len(set(g) & set(p))
        if shared >= 2 and shared * 3 >= len(set(g)) * 2:
            return True
    return False


def _concerns_equal(pred: Any, gold: Any) -> bool:
    """关注点：gold 里至少一半的条目能在预测中找到。

    「找到」= 互相包含、字二元组 Dice≥0.5、或 gold 至少 2/3 的字出现在同一条预测里。
    这是词面口径，近义改写（「整托采集」vs「整托扫描」）仍会判漏——
    要语义口径得上 LLM 裁判，那就不是确定性指标了。

    只看召回不看精确率：销售多知道一个客户关注点不会让方案变差，
    而模型把一句话拆成几条、换个说法，都不该算漏。
    """
    g = [str(x) for x in _as_list(gold) if str(x).strip()]
    p = [str(x) for x in _as_list(pred) if str(x).strip()]
    if not g or not p:
        return not g and not p
    covered = sum(_concern_covered(x, p) for x in g)
    return covered / len(g) >= 0.5


_BRAND_TAIL_RE = re.compile(r"(?:的)?(?:设备|样机|手持|读头|终端|厂家|公司|产品)$")


def _competitors_equal(pred: Any, gold: Any) -> bool:
    """竞品：互相包含即算同一家（「荻舟牌设备」=「荻舟牌」），多报少报都算错。"""
    p = {_BRAND_TAIL_RE.sub("", _norm_scalar(x)) for x in _as_list(pred)} - {""}
    g = {_BRAND_TAIL_RE.sub("", _norm_scalar(x)) for x in _as_list(gold)} - {""}
    if not p or not g:
        return not p and not g
    matched_g = all(any(a in b or b in a for b in p) for a in g)
    matched_p = all(any(a in b or b in a for b in g) for a in p)
    return matched_g and matched_p


def _person_names(items: Any) -> set[str]:
    """从 "生产负责人(周经理)" 中取出称呼「周经理」。

    职务前缀（生产负责人/质量主管…）在通话原文里往往根本没出现——它是标注人
    根据上下文补的。所以宽松口径只比对称呼，严格口径才比整串。
    """
    out: set[str] = set()
    for raw in _as_list(items):
        text = str(raw).strip()
        m = re.search(r"[（(]([^)）]+)[)）]", text)
        out.add(_norm_scalar(m.group(1) if m else text))
    return {x for x in out if x}


# --------------------------------------------------------------------------
# 比较器
# --------------------------------------------------------------------------

def compare_field(field_name: str, pred: Any, gold: Any, *, strict: bool) -> bool:
    if strict:
        return _strict_repr(pred) == _strict_repr(gold)

    if field_name in ENUM_FIELDS:
        return _norm_scalar(pred) == _norm_scalar(gold)
    if field_name in TEXT_FIELDS:
        return _quantity_equal(pred, gold, "budget" if field_name == "budget_range" else "volume")
    if field_name == "decision_roles":
        p, g = _person_names(pred), _person_names(gold)
        return p == g or (bool(p & g) and bool(g))
    if field_name == "barcode_types":
        return _canon_codes(pred) == _canon_codes(gold)
    if field_name == "concerns":
        return _concerns_equal(pred, gold)
    if field_name == "competitors":
        return _competitors_equal(pred, gold)
    if field_name in LIST_FIELDS:
        return _split_codes(pred) == _split_codes(gold)
    return _norm_scalar(pred) == _norm_scalar(gold)


def _strict_repr(value: Any) -> str:
    if isinstance(value, list):
        return json.dumps([str(v) for v in value], ensure_ascii=False)
    if value is None:
        return ""
    return str(value)


# --------------------------------------------------------------------------
# 评测
# --------------------------------------------------------------------------

@dataclass
class SampleResult:
    sample_id: str
    customer: str
    hits: dict[str, bool] = field(default_factory=dict)
    predicted: dict[str, Any] = field(default_factory=dict)
    gold: dict[str, Any] = field(default_factory=dict)

    @property
    def accuracy(self) -> float:
        return sum(self.hits.values()) / len(self.hits) if self.hits else 0.0


@dataclass
class EvalResult:
    mode: str
    samples: list[SampleResult] = field(default_factory=list)
    dataset: str = "legacy"

    @property
    def accuracy(self) -> float:
        total = sum(len(s.hits) for s in self.samples)
        hit = sum(sum(s.hits.values()) for s in self.samples)
        return hit / total if total else 0.0

    def field_accuracy(self) -> dict[str, float]:
        out: dict[str, float] = {}
        for f in NEED_FIELDS:
            vals = [s.hits[f] for s in self.samples if f in s.hits]
            out[f] = sum(vals) / len(vals) if vals else 0.0
        return out

    def to_dict(self) -> dict:
        return {
            "dataset": self.dataset,
            "mode": self.mode,
            "overall_accuracy": round(self.accuracy, 4),
            "sample_count": len(self.samples),
            "field_accuracy": {k: round(v, 4) for k, v in self.field_accuracy().items()},
            "per_sample": [
                {"sample_id": s.sample_id, "accuracy": round(s.accuracy, 4),
                 "missed": [f for f, ok in s.hits.items() if not ok],
                 "differences": {f: {"expected": s.gold[f], "actual": s.predicted[f]}
                                 for f, ok in s.hits.items() if not ok}}
                for s in self.samples
            ],
        }


def load_gold(settings: Optional[Settings] = None, *, dataset: str = "legacy") -> list[dict]:
    if dataset not in DATASETS:
        raise ValueError(f"未知评测集 {dataset!r}，可选 {DATASETS}")
    if dataset == "feedback":
        if not FEEDBACK_PATH.exists():
            raise FileNotFoundError(
                f"{FEEDBACK_PATH} 不存在：先跑 scripts/export_feedback_eval.py 导出销售审核样本")
        return yaml.safe_load(FEEDBACK_PATH.read_text(encoding="utf-8")) or []
    if dataset != "legacy":
        return yaml.safe_load((EXPANSION_DIR / f"{dataset}.yaml").read_text(encoding="utf-8"))
    s = settings or get_settings()
    path = s.testdata_dir / "需求画像标注_评测集.json"
    return json.loads(path.read_text(encoding="utf-8"))["samples"]


def resolve_transcript(ref: str, settings: Optional[Settings] = None) -> str:
    """把 gold 的 transcript_ref 解析成实际的通话文本。"""
    s = settings or get_settings()
    m = _REF_RE.search(ref)
    if not m:
        raise ValueError(f"无法解析 transcript_ref: {ref!r}")
    path = s.testdata_dir / m.group("file")
    samples = load_transcript_samples(path)
    index = m.group("index")
    if index not in samples:
        raise KeyError(f"{path.name} 中找不到样本 {index}")
    return samples[index]


def sample_transcript(sample: dict, settings: Settings) -> str:
    if "transcript" in sample:
        return sample["transcript"]
    return resolve_transcript(sample["transcript_ref"], settings)


def evaluate(
    extract_fn: Optional[Callable[[str], NeedProfile]] = None,
    *,
    settings: Optional[Settings] = None,
    use_llm: bool = False,
    strict: bool = False,
    limit: Optional[int] = None,
    dataset: str = "legacy",
) -> EvalResult:
    """跑评测集。

    extract_fn 缺省时用内置的 ASR 后处理 + NeedExtractor 链路，
    与线上 workflow 走同一套代码，避免"评测用一套、线上用另一套"。
    """
    s = settings or get_settings()
    if extract_fn is None:
        asr = ASRAgent(s)
        extractor = NeedExtractor(s)

        def extract_fn(text: str) -> NeedProfile:  # type: ignore[misc]
            transcript = asr.transcribe(transcript_text=text)
            return extractor.extract(transcript, use_llm=use_llm)

    mode = ("strict" if strict else "lenient") + ("+llm" if use_llm else "+rules")
    result = EvalResult(mode=mode, dataset=dataset)
    gold_samples = load_gold(s, dataset=dataset)
    if limit:
        gold_samples = gold_samples[:limit]

    for sample in gold_samples:
        text = sample_transcript(sample, s)
        profile = extract_fn(text)
        pred = profile.model_dump(mode="json")
        gold = sample["gold_need_profile"]

        customer = sample.get("customer") or sample.get("family", "")
        sr = SampleResult(sample_id=sample["sample_id"], customer=customer)
        for f in NEED_FIELDS:
            if f not in gold:
                continue
            sr.hits[f] = compare_field(f, pred.get(f), gold[f], strict=strict)
            sr.predicted[f] = pred.get(f)
            sr.gold[f] = gold[f]
        result.samples.append(sr)

    return result


def format_report(result: EvalResult) -> str:
    target = ""
    if result.dataset == "legacy":
        target = "   ✅ 达标(≥85%)" if result.accuracy >= 0.85 else "   ❌ 未达标(<85%)"
    lines = [
        f"=== 需求提取评测（{result.dataset}，{result.mode}）===",
        f"样本数: {len(result.samples)}   总体字段一致率: {result.accuracy:.2%}{target}",
        "",
        "-- 各字段一致率 --",
    ]
    for f, acc in sorted(result.field_accuracy().items(), key=lambda kv: kv[1]):
        bar = "█" * int(acc * 20)
        lines.append(f"  {f:<16} {acc:>7.2%}  {bar}")
    weak = [s for s in result.samples if s.accuracy < 1.0]
    if weak:
        lines += ["", "-- 未全对的样本 --"]
        for s in weak:
            missed = ", ".join(f for f, ok in s.hits.items() if not ok)
            lines.append(f"  {s.sample_id} ({s.customer}) {s.accuracy:>6.1%}  漏: {missed}")
    return "\n".join(lines)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="按九个字段评测通话需求提取")
    parser.add_argument("--dataset", choices=DATASETS, default="legacy")
    parser.add_argument("--strict", action="store_true", help="逐字段原样比对")
    parser.add_argument("--llm", action="store_true", help="允许提取器调用已配置的模型，并沿用规则兜底")
    parser.add_argument("--json", type=Path, help="保存总体、各字段及逐样本结果")
    args = parser.parse_args()
    report = evaluate(dataset=args.dataset, strict=args.strict, use_llm=args.llm)
    print(format_report(report))
    if args.json:
        args.json.write_text(json.dumps(report.to_dict(), ensure_ascii=False, indent=2), encoding="utf-8")
