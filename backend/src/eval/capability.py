"""型号能力矩阵 + 客户硬约束 —— 评测里唯一不依赖"首选是谁"主观判断的产品指标。

为什么要有它（2026-11 复核 v1 评测集时加的）：
  产品库的 Hit@1 是拿首位去比 gold 参考集合，而「参考集合里该有哪几台」本身
  有主观成分——同样是强反光，GPT 标的集合有时含 W40、有时不含。集合标宽了
  Hit@1 虚高，标窄了冤枉正确答案。
  「首位型号能不能满足客户明说的硬条件」则是客观的：客户要汉信码，首推一台
  不支持汉信码的机器，无论参考集合怎么标都是错的。实测 v1 测试集上首推
  SR300-S10 去读汉信码、PDF417 的情况都有——这类错误只看 Hit@1 是看不出性质的。

矩阵是产品库的手抄版（kb v2，2026-11）：SR400 / SR550 / M1 / FX420 / FX80 按
《产品资料_模拟_v2.md》，其余型号按《产品知识库_模拟.md》+《Vision-M1_功能特性说明.md》。
**资料没写的就不填**：v2 资料没列 SR400 与 M1 支持哪些码制，codes 记为 None
（码制约束对它们不判违反——"没写"不等于"不支持"，但也不会因此被当成满足）。
"""

from __future__ import annotations

import re
from dataclasses import dataclass, field
from typing import Any, Iterable, Optional

HANDHELD, DESKTOP, FIXED = "handheld", "desktop", "fixed"

# 码制用 need_eval._canon_codes 的规范名（小写 / 中文原名）
_1D = {"code128", "ean", "一维码"}


@dataclass(frozen=True)
class ProductCaps:
    form: str
    codes: Optional[frozenset[str]]   # None = 资料未列码制
    specs: frozenset[str]


def _caps(form: str, codes: Optional[Iterable[str]], specs: Iterable[str]) -> ProductCaps:
    return ProductCaps(form, None if codes is None else frozenset(codes), frozenset(specs))


# specs 词表：battery_12h / washable(IP67 可水洗) / ip65(≥IP65) / drop_1.5m / infrared /
# offset(内容偏移补偿) / labels_4(单次 4 标签比对) / io(IO 触发) / multi_label / portable(便携定位)
PRODUCTS: dict[str, ProductCaps] = {
    "SR100-S8": _caps(HANDHELD, {"datamatrix", "qr", "code128", "ean"},
                      {"portable", "fuzzy", "light"}),
    "SR300-S10": _caps(HANDHELD, {"datamatrix", "qr", "code128", "ean"},
                       {"offset", "light", "multi_direction", "continuous"}),
    "SR300-W40": _caps(HANDHELD, {"datamatrix", "qr", "code128", "ean", "pdf417"},
                       {"battery_12h", "ip65", "infrared", "fuzzy", "light"}),
    "SR300DP": _caps(HANDHELD, {"datamatrix", "qr", "code128", "pdf417"},
                     {"washable", "ip65", "drop_1.5m", "infrared", "offset", "fuzzy", "light",
                      "multi_direction"}),
    "SR300C": _caps(HANDHELD, {"一维码", "code128", "ean", "qr", "datamatrix"},
                    {"ip65", "infrared", "batch", "fuzzy", "light", "multi_direction"}),
    "SR350": _caps(FIXED, {"datamatrix", "qr", "code128", "ean"},
                   {"io", "line_sync", "continuous", "fuzzy", "light", "multi_direction"}),
    # ---- 以下按v2 资料 ----
    # 宣传页只写了二维影像引擎、≥3mil、±60°/360°，没列码制；IP65 + 1.5m 多次跌落；批量扫描
    "SR400": _caps(HANDHELD, None,
                   {"ip65", "drop_1.5m", "labels_4", "multi_label", "multi_direction", "ocr"}),
    # 资料列了全码制；防护等级、跌落、红外、偏移补偿都没写
    "SR550": _caps(HANDHELD, {"一维码", "datamatrix", "qr", "code128", "ean", "pdf417", "汉信码"},
                   {"labels_4", "multi_label", "light", "ocr"}),
    # 面扫/整托识别设备，非手持；资料没列码制
    "M1": _caps(FIXED, None, {"labels_4", "multi_label", "batch", "hands_free"}),
    "FX420": _caps(FIXED, {"一维码", "code128", "ean", "qr", "datamatrix", "pdf417"},
                    {"io", "ip65", "hands_free"}),
    "FX80": _caps(FIXED, {"一维码", "code128", "ean", "qr", "datamatrix"},
                   {"io", "ip65", "hands_free"}),
}

# 客户原话 → 硬约束。只认客户发言，销售的假设（"要加红外？"）不算。
_SPEC_RULES: tuple[tuple[re.Pattern, str], ...] = (
    (re.compile(r"(?:续航|连续(?:工作|用|使用)?)\s*12\s*小时|12\s*小时不换|一轮\s*12\s*小时"), "battery_12h"),
    (re.compile(r"水洗|拿水冲|水冲"), "washable"),
    (re.compile(r"IP\s*65", re.I), "ip65"),
    (re.compile(r"1\.5\s*米.{0,8}摔|摔.{0,8}1\.5\s*米"), "drop_1.5m"),
    (re.compile(r"红外"), "infrared"),
    (re.compile(r"偏移补偿"), "offset"),
    # 产品库里只有 SR100-S8 定位为「便携式」；客户点名要轻便/便携，其余型号没有依据
    (re.compile(r"轻便|便携"), "portable"),
    (re.compile(r"(?:四张|四个|4张|4个).{0,12}(?:同一幅画面|同画面|一次|一起|同框)|"
                r"(?:扫一次|一次).{0,6}看四个"), "labels_4"),
)
_NEGATED = re.compile(r"不(?:需要|用|要)|没有|撤掉|划掉|不是")


@dataclass
class Constraints:
    codes: set[str] = field(default_factory=set)
    form: Optional[str] = None
    specs: set[str] = field(default_factory=set)

    def describe(self) -> str:
        parts = []
        if self.codes:
            parts.append("码制=" + "/".join(sorted(self.codes)))
        if self.form:
            parts.append("形态=" + self.form)
        if self.specs:
            parts.append("规格=" + "/".join(sorted(self.specs)))
        return "；".join(parts) or "（无硬约束）"


_CUSTOMER_LINE_RE = re.compile(r"^\s*(?:\[\d{1,2}:\d{2}\]\s*)?客户\s*[:：]\s*(.*)$")


def _customer_text(transcript: str) -> str:
    """只取客户发言；兼容「客户：…」与「[00:12] 客户：…」两种写法。"""
    out = []
    for line in transcript.splitlines():
        m = _CUSTOMER_LINE_RE.match(line)
        if m:
            out.append(m.group(1))
    return "\n".join(out)


def derive_constraints(sample: dict, *, transcript: Optional[str] = None) -> Constraints:
    """从 gold 画像 + 客户原话导出硬约束。

    - 码制：gold barcode_types（已人工/模型标注过，客观）
    - 形态：由 gold 参考集合推出——全是手持=handheld，全是固定式（SR350/FX/M1）=fixed，
      混合=不限。形态是标注者读原文做的判断，这里不另起一套关键词规则。
    - 规格：客户原话里明说的（续航 12 小时、可水洗、IP65、红外、偏移补偿、四标签同画面）
    """
    from .need_eval import _canon_codes  # 与需求评测共用同一套码制归一，避免两处口径不一

    profile = sample.get("gold_need_profile") or {}
    codes = {c for c in _canon_codes(profile.get("barcode_types")) if c in _ALL_CODES}
    gold_products = set((sample.get("gold_retrieval") or {}).get("product") or [])
    forms = {PRODUCTS[m].form for m in gold_products if m in PRODUCTS}
    form = forms.pop() if len(forms) == 1 else None

    text = transcript if transcript is not None else str(sample.get("transcript") or "")
    customer = _customer_text(text) or text
    specs: set[str] = set()
    for sentence in re.split(r"[。！？\n]", customer):
        for pattern, spec in _SPEC_RULES:
            m = pattern.search(sentence)
            if m and not _NEGATED.search(sentence[max(0, m.start() - 6):m.start()]):
                specs.add(spec)
    return Constraints(codes=codes, form=form, specs=specs)


_ALL_CODES = set().union(*(p.codes for p in PRODUCTS.values() if p.codes)) | {"pdf417", "汉信码"}


def violations(model: Optional[str], c: Constraints) -> list[str]:
    """型号违反了哪些硬约束；空列表 = 全满足。认不出的型号（None/概览块）算违反。"""
    if model not in PRODUCTS:
        return ["不是具体型号"]
    caps = PRODUCTS[model]
    out = []
    for code in sorted(c.codes if caps.codes is not None else ()):
        ok = code in caps.codes or (code == "一维码" and bool(caps.codes & _1D))
        if not ok:
            out.append(f"不支持{code}")
    if c.form and caps.form != c.form:
        out.append(f"形态是{caps.form}，需要{c.form}")
    for spec in sorted(c.specs - caps.specs):
        out.append(f"缺{spec}")
    return out


def feasible(c: Constraints) -> set[str]:
    return {m for m in PRODUCTS if not violations(m, c)}


# 知识库两张速查表点名的首选（产品库「选型速查」+ 功能说明「功能与场景对照速查」）。
# 只收与具体问题挂钩的行；预算两行没有价格依据，不收。
QUICK_PICKS: tuple[tuple[re.Pattern, frozenset[str], str], ...] = (
    (re.compile(r"磨损|污损|褶皱|蹭掉|沾油"), frozenset({"SR300DP"}), "标签磨损/沾油/褶皱"),
    (re.compile(r"暗光|背光|太暗|暗房|夜班"), frozenset({"SR300-W40", "SR550"}), "车间太暗/背光"),
    (re.compile(r"反光"), frozenset({"SR300DP"}), "金属面反光"),
    (re.compile(r"水洗|摔"), frozenset({"SR300DP"}), "设备摔坏/要水洗"),
    (re.compile(r"贴错|错贴|漏贴|防错"), frozenset({"SR400", "SR550"}), "贴错/漏贴"),
)


def missing_quick_picks(sample: dict) -> list[tuple[str, list[str]]]:
    """速查表点名、满足硬约束、却不在 gold 参考集合里的型号（标注不完整的信号）。"""
    gold = set((sample.get("gold_retrieval") or {}).get("product") or [])
    if not gold:
        return []
    profile = sample.get("gold_need_profile") or {}
    concerns = " ".join(str(x) for x in profile.get("concerns") or [])
    c = derive_constraints(sample)
    ok = feasible(c)
    out = []
    for pattern, picks, label in QUICK_PICKS:
        if pattern.search(concerns):
            miss = sorted((picks & ok) - gold)
            if miss:
                out.append((label, miss))
    return out


def constraint_ok_at_1(ranked: list[Any], sample: dict) -> Optional[bool]:
    """首位是否满足全部硬约束；gold 参考集合为空（不该推荐）时无定义。

    取 ranked[0] 而不是第一个认得出的型号：方案组装用的就是 product_hits[0]，
    首位若是概览/速查块，方案里写的就不是一个具体型号。
    """
    gold = (sample.get("gold_retrieval") or {}).get("product") or []
    if not gold:
        return None
    top = ranked[0] if ranked else None
    return not violations(top, derive_constraints(sample))
