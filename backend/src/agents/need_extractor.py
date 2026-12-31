"""需求提取 Node（spec 5.2 / F-07 / F-08）。

两条实现路径，同一个输出契约：
  - LLM 路径（主）：三层 prompt 注入 + JSON Schema 约束输出
  - 规则路径（降级/兜底）：正则 + 关键词表

规则路径不只是"没有 key 时的备胎"，它还承担两个正经职责：
  1. 给 LLM 结果补洞——LLM 漏掉的字段用规则结果回填；
  2. 离线回归——评测脚本可以在不烧 token 的情况下跑全量样本。
"""

from __future__ import annotations

import logging
import re
from pathlib import Path
from typing import Optional

from ..core.config import Settings, get_settings
from ..core.llm import LLMClient, get_llm
from ..core.person_names import find_contacts
from ..observability import degradation
from ..models.schemas import (
    NEED_FIELDS,
    CallTranscript,
    Industry,
    NeedProfile,
    PurchaseStage,
    Scenario,
)

logger = logging.getLogger(__name__)


# --------------------------------------------------------------------------
# 关键词表（规则路径）
# --------------------------------------------------------------------------

INDUSTRY_KEYWORDS: list[tuple[str, Industry]] = [
    # 顺序敏感：更具体的放前面（"药品流通/药房" 要先于 "药品"）
    ("药品流通", Industry.DRUG_DISTRIBUTION),
    ("连锁药房", Industry.DRUG_DISTRIBUTION),
    ("药房", Industry.DRUG_DISTRIBUTION),
    ("医药流通", Industry.DRUG_DISTRIBUTION),
    ("医疗器械", Industry.MEDICAL_DEVICE),
    ("手术耗材", Industry.MEDICAL_DEVICE),
    ("医用耗材", Industry.MEDICAL_DEVICE),
    ("三类器械", Industry.MEDICAL_DEVICE),
    ("汽车零部件", Industry.AUTO),
    ("汽车零配件", Industry.AUTO),
    ("汽配", Industry.AUTO),
    ("冲压件", Industry.AUTO),
    ("紧固件", Industry.AUTO),
    ("变速箱", Industry.AUTO),
    ("发动机零部件", Industry.AUTO),
    ("汽车整车", Industry.AUTO_VEHICLE),
    ("整车", Industry.AUTO_VEHICLE),
    ("新能源电池", Industry.NEW_ENERGY_BATTERY),
    ("电池PACK", Industry.NEW_ENERGY_BATTERY),
    ("电芯", Industry.NEW_ENERGY_BATTERY),
    ("食品饮料", Industry.FOOD),
    ("调味料", Industry.FOOD),
    ("矿泉水", Industry.FOOD),
    ("果汁", Industry.FOOD),
    ("粮油", Industry.FOOD),
    ("电商物流", Industry.ECOMMERCE_LOGISTICS),
    ("快递", Industry.ECOMMERCE_LOGISTICS),
    ("云仓", Industry.ECOMMERCE_LOGISTICS),
    ("分拨中心", Industry.ECOMMERCE_LOGISTICS),
    ("仓配", Industry.ECOMMERCE_LOGISTICS),
    ("驿站", Industry.ECOMMERCE_LOGISTICS),
    ("日化", Industry.DAILY_CHEMICAL),
    ("洗护用品", Industry.DAILY_CHEMICAL),
    ("化工", Industry.CHEMICAL),
    ("涂料", Industry.CHEMICAL),
    ("家电", Industry.HOME_APPLIANCE),
    ("小家电", Industry.HOME_APPLIANCE),
    ("烟草", Industry.TOBACCO),
    ("中成药", Industry.DRUG),
    ("生物制药", Industry.DRUG),
    ("制药", Industry.DRUG),
    ("药厂", Industry.DRUG),
    ("药品", Industry.DRUG),
]

SCENARIO_KEYWORDS: list[tuple[str, Scenario]] = [
    ("整托批量识别", Scenario.PALLET_BATCH),
    ("整托批量", Scenario.PALLET_BATCH),
    ("产线嵌入识别", Scenario.LINE_EMBEDDED),
    ("产线嵌入", Scenario.LINE_EMBEDDED),
    ("防窜货溯源", Scenario.ANTI_DIVERSION),
    ("防窜货", Scenario.ANTI_DIVERSION),
    ("出入库识别", Scenario.INBOUND_OUTBOUND),
    ("出入库", Scenario.INBOUND_OUTBOUND),
    ("UDI合规", Scenario.UDI_COMPLIANCE),
    ("追溯码查询", Scenario.TRACE_QUERY),
    ("多标签复核", Scenario.MULTI_LABEL),
    ("双标签复核", Scenario.MULTI_LABEL),
    ("单标签识别", Scenario.SINGLE_LABEL),
    # --- 以下为客户口语写法，排在正式名称之后，只在没有正式表述时兜底 ---
    ("整托扫", Scenario.PALLET_BATCH),
    ("托板", Scenario.PALLET_BATCH),
    ("批量扫", Scenario.PALLET_BATCH),
    ("双标签", Scenario.MULTI_LABEL),
    ("两个标签", Scenario.MULTI_LABEL),
    ("追溯码", Scenario.TRACE_QUERY),
    ("UDI", Scenario.UDI_COMPLIANCE),
]
# 注意：不要把裸「窜货」放进上表。客户常把「窜货」作为*关注点*提起
#（"主要看重批量验真、窜货"），而场景其实是追溯码查询；裸词会抢在
# 显式场景声明之前命中。显式声明优先见 _match_scenario。

# 客户对场景的显式确认："对，追溯码查询，主要看重…" / "是多标签复核的场景"
SCENARIO_DECLARE_RE = re.compile(r"(?:对|是|就是)[，,]?\s*([一-龥A-Za-z]{2,10}?)(?:的场景|[，,。])")

# 限定语后缀：客户常写「DataMatrix(金属件)」「QR（瓶盖）」，半角/全角括号都要认。
# gold 标注保留了这个后缀，所以抽取时必须一并带上，否则字段对不上。
_QUALIFIER = r"(?:[（(][^)）]{1,16}[)）])?"

BARCODE_PATTERNS: list[str] = [
    r"DataMatrix" + _QUALIFIER,
    r"Code128" + _QUALIFIER,
    r"PDF417",
    r"EAN(?:/UPC)?",
    r"UPC",
    r"UDI" + _QUALIFIER,
    r"汉信码",
    r"喷码" + _QUALIFIER,
    r"面单一维码",
    r"一维码" + _QUALIFIER,
    r"二维码",
    r"QR" + _QUALIFIER,
]

# 客户口径的产量表述。两种写法都要认：
#   "日产12000盒左右"（阿拉伯数字 + 单位）
#   "旺季一天一万二，淡季五千"（中文数字，且**没有量词**）
# 所以量词是可选的——只要有时间范围词 + 数量，就算一次产量表述。
_NUM = r"[\d一二三四五六七八九十两百千万点\.]"
VOLUME_RE = re.compile(
    rf"(日产|日均|一天|每天|日处理量?)\s*({_NUM}+(?:\s*[-~到至]\s*{_NUM}+)?)\s*"
    r"(盒|瓶|件|个|箱|料盒|托|台|袋|桶|包裹|片)?"
)
STORE_RE = re.compile(r"(\d+)\s*家门店")
# 预算："预算8万" "2万/台" "领导说八万以内" "批了十万左右"
BUDGET_RE = re.compile(
    r"(?:预算|批了|批过|大概|不超过|控制在)?\s*"
    rf"({_NUM}+(?:\s*[-~到至]\s*{_NUM}+)?)\s*(万|千|元)\s*(/\s*台|每台)?"
)
ROLE_TITLE_RE = re.compile(
    r"(生产负责人|质量主管|运营经理|仓储主管|车间主任|站点负责人|技术负责人|设备部|信息部|"
    r"法规部|品控|品质|工艺|物流|采购|售后|厂长|老板|老师|主管|经理|部长|站长|总监|工程师)"
)
# 人名（姓 + 称呼）的判据在 core/person_names.py，与 Harness 的串客户拦截共用。
# 这里曾经自己写过一版 `[一-龥]{1,2}(?:经理|总|工|…)`，会把
# 「是人工」「间员工」「个加工」「的王经理」全抽成人名——判据只能有一份。


class NeedExtractor:
    """通话/问卷文本 → NeedProfile。"""

    def __init__(
        self,
        settings: Optional[Settings] = None,
        llm: Optional[LLMClient] = None,
    ) -> None:
        self.settings = settings or get_settings()
        self.llm = llm if llm is not None else get_llm()
        self._skill_md: Optional[str] = None

    # -- 对外入口 ---------------------------------------------------------
    def extract(
        self,
        transcript: CallTranscript | str,
        *,
        use_llm: bool = True,
        channel: str = "通话",
    ) -> NeedProfile:
        """提取需求画像。

        use_llm=False 时纯规则（评测/离线用）。LLM 失败会自动降级到规则，
        不会让整条链路挂掉。
        """
        if isinstance(transcript, str):
            text_for_llm = transcript
            customer_text = transcript
        else:
            text_for_llm = transcript.dialogue_text()
            # 需求以客户原话为准；客户段为空时（问卷通道）退回全文
            customer_text = transcript.customer_text() or text_for_llm

        rule_profile = self._extract_by_rules(customer_text, text_for_llm)

        if not use_llm or not self.llm.available:
            return rule_profile

        try:
            llm_profile = self._extract_by_llm(text_for_llm, channel=channel)
        except Exception as exc:  # noqa: BLE001 —— 任何失败都降级到规则，不能断链路
            logger.warning("LLM 需求提取失败，降级到规则路径：%s", exc)
            degradation.record("need_extraction", degradation.reason_of(exc), str(exc))
            return rule_profile

        return _backfill(llm_profile, rule_profile)

    # -- LLM 路径 ---------------------------------------------------------
    def _load_skill(self) -> str:
        """按需加载 Agent Skill（spec 5.7.3：只有该节点执行时才加载）。"""
        if self._skill_md is None:
            path: Path = self.settings.skills_dir / "need_extraction" / "SKILL.md"
            self._skill_md = path.read_text(encoding="utf-8") if path.exists() else ""
        return self._skill_md

    def _extract_by_llm(self, text: str, *, channel: str) -> NeedProfile:
        # 三层注入（spec 5.2）：行业背景 → 字段定义与规则 → 通话文本
        system = (
            f"你是{self.settings.company_name}的资深售前分析师。公司主营 "
            f"{self.settings.product_family} 系列工业级智能标签识别设备，"
            "服务药品追溯码、汽车零部件、食品饮料、电商物流等行业的标签核对与质量复核场景。\n"
            "你的任务：把一通销售通话（或一份客户问卷）提炼成结构化的客户需求画像。\n\n"
            "=== 提取规范 ===\n" + self._load_skill()
        )
        user = (
            f"以下是一段{channel}内容。请按规范提取需求画像，只输出 JSON。\n\n"
            f"```\n{text}\n```\n\n"
            "输出 JSON 结构：\n"
            "{\n"
            '  "industry": "枚举值",\n'
            '  "scenario": "枚举值",\n'
            '  "barcode_types": ["..."],\n'
            '  "daily_volume": "字符串或 null",\n'
            '  "budget_range": "字符串或 null",\n'
            '  "decision_roles": ["职务(称呼)"],\n'
            '  "concerns": ["..."],\n'
            '  "competitors": ["..."],\n'
            '  "purchase_stage": "枚举值",\n'
            '  "confidence": {"字段名": "明确|推测|未提及"},\n'
            '  "evidence": {"字段名": "支撑该字段的原文片段"}\n'
            "}\n\n"
            "再次强调：通话里没有出现的信息，一律标 未提及，绝对不要编造数字。"
        )
        data = self.llm.chat_json(system, user, schema=NEED_PROFILE_JSON_SCHEMA)
        return NeedProfile.model_validate(_sanitize(data))

    # -- 规则路径 ---------------------------------------------------------
    def _extract_by_rules(self, customer_text: str, full_text: str) -> NeedProfile:
        profile = NeedProfile()
        conf: dict[str, str] = {}
        evid: dict[str, str] = {}

        # industry：优先客户自述，其次全文
        for keyword, industry in INDUSTRY_KEYWORDS:
            if keyword in customer_text:
                profile.industry, conf["industry"], evid["industry"] = industry, "明确", keyword
                break
        else:
            for keyword, industry in INDUSTRY_KEYWORDS:
                if keyword in full_text:
                    profile.industry, conf["industry"], evid["industry"] = industry, "推测", keyword
                    break

        # scenario
        scenario, scen_conf, scen_evidence = _match_scenario(customer_text, full_text)
        if scenario is not None:
            profile.scenario = scenario
            conf["scenario"] = scen_conf
            evid["scenario"] = scen_evidence

        # barcode_types：优先取「码制问答」那一轮的客户回答
        codes = _extract_barcodes(_codetype_answer(full_text)) or _extract_barcodes(customer_text)
        if codes:
            profile.barcode_types = codes
            conf["barcode_types"] = "明确"
            evid["barcode_types"] = "、".join(codes)

        # daily_volume
        vm = VOLUME_RE.search(customer_text)
        sm = STORE_RE.search(customer_text)
        if vm:
            profile.daily_volume = f"{vm.group(1)}{vm.group(2).strip()}{vm.group(3) or ''}"
            conf["daily_volume"] = "明确"
            evid["daily_volume"] = vm.group(0)
        elif sm:
            profile.daily_volume = f"{sm.group(1)}家门店"
            conf["daily_volume"] = "明确"
            evid["daily_volume"] = sm.group(0)

        # budget_range：只在客户明确谈预算的句子里找，避免把产量数字当预算
        for sentence in re.split(r"[。！？\n]", customer_text):
            if not any(k in sentence for k in ("预算", "批了", "批过", "不超过", "价位", "万以内")):
                continue
            bm = BUDGET_RE.search(sentence)
            if bm:
                unit = bm.group(2)
                per = "/台" if bm.group(3) else ""
                profile.budget_range = f"{bm.group(1).strip()}{unit}{per}"
                conf["budget_range"] = "明确"
                evid["budget_range"] = sentence.strip()
                break

        # decision_roles：职务 + 称呼
        names = find_contacts(full_text)
        if names:
            name = names[0]
            titles = ROLE_TITLE_RE.findall(customer_text) or ROLE_TITLE_RE.findall(full_text)
            title = next((t for t in titles if t not in name), "")
            profile.decision_roles = [f"{title}({name})" if title else name]
            conf["decision_roles"] = "明确"
            evid["decision_roles"] = name

        # concerns："主要看重A、B" / "看重的是A"
        cm = re.search(r"(?:主要看重|比较看重|看重|关注|在意)\s*([^。！？\n]+)", customer_text)
        if cm:
            items = [c.strip() for c in re.split(r"[、,，]", cm.group(1)) if c.strip()]
            if items:
                profile.concerns = items
                conf["concerns"] = "明确"
                evid["concerns"] = cm.group(0)

        # competitors
        km = re.search(r"(某国产竞品|竞品[一-龥A-Za-z0-9]{0,6}|[A-Z]{2,4}\s*牌)", customer_text)
        if km and "竞品对比" not in km.group(0):
            profile.competitors = [km.group(1).strip()]
            conf["competitors"] = "明确"
            evid["competitors"] = km.group(0)

        # purchase_stage
        stage, stage_evidence = _infer_stage(customer_text, full_text, profile)
        if stage is not None:
            profile.purchase_stage = stage
            conf["purchase_stage"] = "明确"
            evid["purchase_stage"] = stage_evidence

        # 客户自己表示不确定 → 置信度降级为"推测"
        if re.search(r"(具体我也?说不太?准|我不太确定|回头问)", customer_text):
            if conf.get("barcode_types") == "明确":
                conf["barcode_types"] = "推测"

        for field in NEED_FIELDS:
            conf.setdefault(field, "未提及")

        profile.confidence = conf  # type: ignore[assignment]
        profile.evidence = evid
        return profile


def _match_scenario(
    customer_text: str, full_text: str
) -> tuple[Optional[Scenario], str, str]:
    """场景识别。显式声明 > 客户侧关键词 > 全文关键词。

    显式声明优先的理由：模板化通话里客户会明确确认场景（"对，追溯码查询，
    主要看重批量验真、窜货"），而后半句的关注点里常混有别的场景词。
    先认声明，能避免把关注点误判成场景。
    """
    valid = {s.value: s for s in Scenario}
    for m in SCENARIO_DECLARE_RE.finditer(customer_text):
        candidate = m.group(1).strip()
        if candidate in valid and valid[candidate] is not Scenario.UNKNOWN:
            return valid[candidate], "明确", m.group(0)

    for keyword, scenario in SCENARIO_KEYWORDS:
        if keyword in customer_text:
            return scenario, "明确", keyword
    for keyword, scenario in SCENARIO_KEYWORDS:
        if keyword in full_text:
            return scenario, "推测", keyword
    return None, "未提及", ""


_CODETYPE_QUESTION_RE = re.compile(r"(?:码.{0,8}(?:哪种|什么|类型)|(?:哪种|什么).{0,4}码)")


def _codetype_answer(dialogue: str) -> str:
    """定位「码制问答」那一轮，返回客户的回答。

    为什么需要它：客户在描述痛点时会顺带提到码制（"瓶盖二维码检测误剔高"），
    但那是问题陈述，不是他们要识别的码。销售问「你们要识别的码是哪种类型？」
    之后客户的回答才是答案。答案定位比全文扫描准得多。
    找不到问答对时返回空串，调用方自动退回全文扫描。
    """
    lines = [l.strip() for l in dialogue.splitlines() if l.strip()]
    for i, line in enumerate(lines):
        if "销售" not in line or not _CODETYPE_QUESTION_RE.search(line):
            continue
        for follow in lines[i + 1 : i + 3]:
            if "客户" in follow:
                return follow
    return ""


def _extract_barcodes(text: str) -> list[str]:
    """抽码制并消除包含关系。

    正则表里既有 `喷码` 也有 `喷码(日期+批号)`、既有 `一维码` 也有 `面单一维码`，
    同一处文本会被匹配出长短两条。保留信息量最大的那条：若 A 是 B 的子串则丢弃 A。
    """
    found: list[str] = []
    for pattern in BARCODE_PATTERNS:
        for m in re.finditer(pattern, text, re.IGNORECASE):
            value = m.group(0).strip()
            if value and not any(value.lower() == c.lower() for c in found):
                found.append(value)

    kept: list[str] = []
    for code in found:
        if any(code.lower() in other.lower() and code.lower() != other.lower() for other in found):
            continue  # 被更长的命中包含，丢弃
        if code.lower() not in {k.lower() for k in kept}:
            kept.append(code)
    return kept


def _infer_stage(
    customer_text: str, full_text: str, profile: NeedProfile
) -> tuple[Optional[PurchaseStage], str]:
    """采购阶段判定。顺序即优先级：决策 > 对比 > 了解 > 评估。

    评估排最后是因为它是**兜底**——前三个都靠明确话术命中，
    命不中但客户给了预算或在推进方案，才归为评估。
    （spec 5.2 的行文写作"决策>对比>评估>了解"，但它自己的规则列表里
    评估同样是最后的兜底项，以这里的实现为准。）
    """
    for pattern, stage in (
        (r"(批了|已经批|批过|预算已?下来|走流程|下单)", PurchaseStage.DECIDING),
        (r"(月底要定|对比一下|比较一下|看了.{0,8}竞品|还在选型|货比)", PurchaseStage.COMPARING),
        (r"(先了解|了解一下|明年|提前(?:了解|规划)|先看看|不急|再说)", PurchaseStage.LEARNING),
    ):
        m = re.search(pattern, customer_text)
        if m:
            return stage, m.group(0)
    if profile.budget_range:
        return PurchaseStage.EVALUATING, "客户已给出预算区间"
    if re.search(r"(方案|报价|试用|样机)", customer_text):
        return PurchaseStage.EVALUATING, "客户在推进方案"
    return None, ""


def _backfill(primary: NeedProfile, fallback: NeedProfile) -> NeedProfile:
    """用规则结果补 LLM 漏掉的字段。LLM 已填的字段不动。"""
    merged = primary.model_copy(deep=True)
    for field in NEED_FIELDS:
        if merged.is_filled(field) or not fallback.is_filled(field):
            continue
        setattr(merged, field, getattr(fallback, field))
        merged.confidence[field] = fallback.confidence.get(field, "推测")  # type: ignore[index]
        if field in fallback.evidence:
            merged.evidence.setdefault(field, fallback.evidence[field])
    for field in NEED_FIELDS:
        merged.confidence.setdefault(field, "未提及")  # type: ignore[arg-type]
    return merged


def _sanitize(data: dict) -> dict:
    """容忍 LLM 的常见走形：把 "未提及"/"unknown" 归一成空值。"""
    out = dict(data)
    for key in ("daily_volume", "budget_range"):
        v = out.get(key)
        if isinstance(v, str) and v.strip() in ("未提及", "unknown", "无", "N/A", ""):
            out[key] = None
    conf = out.get("confidence")
    if not isinstance(conf, dict):
        out["confidence"] = {}
    else:
        out["confidence"] = {
            k: (v if v in ("明确", "推测", "未提及") else "推测") for k, v in conf.items()
        }
    if not isinstance(out.get("evidence"), dict):
        out["evidence"] = {}
    else:
        out["evidence"] = {k: str(v) for k, v in out["evidence"].items()}
    return out


# vLLM guided decoding 用的 JSON Schema（spec 5.8.2 部署层约束）
NEED_PROFILE_JSON_SCHEMA: dict = {
    "type": "object",
    "properties": {
        "industry": {"type": "string", "enum": [e.value for e in Industry]},
        "scenario": {"type": "string", "enum": [e.value for e in Scenario]},
        "barcode_types": {"type": "array", "items": {"type": "string"}},
        "daily_volume": {"type": ["string", "null"]},
        "budget_range": {"type": ["string", "null"]},
        "decision_roles": {"type": "array", "items": {"type": "string"}},
        "concerns": {"type": "array", "items": {"type": "string"}},
        "competitors": {"type": "array", "items": {"type": "string"}},
        "purchase_stage": {"type": "string", "enum": [e.value for e in PurchaseStage]},
        "confidence": {
            "type": "object",
            "additionalProperties": {"type": "string", "enum": ["明确", "推测", "未提及"]},
        },
        "evidence": {"type": "object", "additionalProperties": {"type": "string"}},
    },
    "required": ["industry", "scenario", "barcode_types", "purchase_stage", "confidence"],
}
