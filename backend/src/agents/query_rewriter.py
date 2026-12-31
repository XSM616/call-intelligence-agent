"""Query 改写 Node（F-10 / spec 5.3）。

三层规则：
  1. 结构化拼接 —— 从需求画像拼出检索 Query，而不是拿通话原文去检索
  2. 术语同义映射 —— 客户口语对齐知识库口径（"条码老坏" → "条码损坏 识别失败"）
  3. 数量归一化 —— "一天几千盒" → "日处理量 3000-9000"

为什么不直接拿通话文本检索：通话里 70% 是寒暄和销售话术，向量检索会被稀释；
而且客户用口语（"扫不上"），知识库用书面语（"识别率"），词面根本对不上。
"""

from __future__ import annotations

import re
from pathlib import Path
from typing import Optional

import yaml

from ..core.config import Settings, get_settings
from ..models.schemas import NeedProfile, RewrittenQueries


class QueryRewriter:
    def __init__(self, settings: Optional[Settings] = None) -> None:
        self.settings = settings or get_settings()
        self._rules = self._load_rules()

    def _load_rules(self) -> dict:
        path: Path = self.settings.skills_dir / "query_rewriting" / "synonyms.yaml"
        if not path.exists():
            return {}
        return yaml.safe_load(path.read_text(encoding="utf-8")) or {}

    # -- 对外入口 ---------------------------------------------------------
    def rewrite(self, profile: NeedProfile, raw_text: str = "") -> RewrittenQueries:
        applied: list[str] = []

        industry = profile.industry.value if profile.industry.value != "unknown" else ""
        scenario = profile.scenario.value if profile.scenario.value != "unknown" else ""
        codes = " ".join(profile.barcode_types)

        # --- 第 1 层：结构化拼接 ---
        product_parts = [industry, scenario, codes, "标签核对方案"]
        case_parts = [industry, scenario, "客户案例"]
        pain_parts = [industry, "条码识别痛点 成本 损失"]
        applied.append("结构化拼接")

        # 环境困难词（暗光/油污/粉尘/反光/低温）——客户提到环境问题，
        # pain_query 必须带上环境词，才能命中「通用环境」跨行业痛点段。
        # 这是产品核心差异化：别的设备扫不上的地方，我们能扫上。
        env_words = _ENV_CONCERN_RE.findall(f"{' '.join(profile.concerns)} {raw_text}")
        if env_words:
            pain_parts.extend(env_words[:4])
            applied.append(f"环境痛点词({len(env_words)}项)")

        # --- 第 2 层：术语同义映射 ---
        concern_text = " ".join(profile.concerns)
        mapped = self._map_synonyms(f"{concern_text} {raw_text}")
        if mapped:
            product_parts.extend(mapped)
            pain_parts.extend(mapped)
            applied.append(f"同义映射({len(mapped)}项)")

        # 需求侧文本到此为止（结构化 + 同义映射），往后的场景补强只为召回服务
        guide_parts = [industry, scenario, codes, *mapped]

        # 场景关键词补强
        boost = (self._rules.get("scenario_boost") or {}).get(scenario, [])
        if boost:
            product_parts.extend(boost)
            case_parts.extend(boost[:2])
            applied.append("场景补强")

        # 行业痛点词
        pain_terms = (self._rules.get("industry_pain_terms") or {}).get(industry, [])
        if pain_terms:
            pain_parts.extend(pain_terms)
            applied.append("行业痛点词")

        # --- 第 3 层：数量归一化 ---
        normalized = self._normalize_quantity(
            " ".join(filter(None, [profile.daily_volume, profile.budget_range, raw_text]))
        )
        if normalized:
            product_parts.extend(normalized)
            guide_parts.extend(normalized)
            applied.append(f"数量归一化({len(normalized)}项)")

        # 关注点直接进产品 Query——「为什么适合」要对应 concerns
        if profile.concerns:
            product_parts.extend(profile.concerns)

        subqueries = self._subqueries(profile, industry, scenario, codes)
        if subqueries:
            applied.append(f"多查询({len(subqueries)}条)")

        return RewrittenQueries(
            product_query=_join(product_parts),
            case_query=_join(case_parts),
            pain_query=_join(pain_parts),
            raw_query=raw_text[:500],
            applied_rules=applied,
            product_subqueries=subqueries,
            rerank_questions=_rerank_questions(profile, industry, scenario, codes, env_words),
            guide_text=_join([*guide_parts, *profile.concerns]),
        )

    def _subqueries(
        self, profile: NeedProfile, industry: str, scenario: str, codes: str
    ) -> list[str]:
        """多查询：每个关注点单独一条（行业 + 场景 + 码制 + 该关注点 + 它的规范词）。

        主查询把行业、场景、码制、同义词、数量、关注点二十来个词拼成一条，
        一个向量要同时代表所有关注点，关注点越多，每一个被稀释得越厉害。
        拆开后每条子查询只表达一件事，由 RRF 把各自的召回合起来。

        与文档里常见的做法不同，这里不让 LLM 生成改写——子查询完全由画像
        规则拼出，结果可复现、可评测，与主查询的改写口径一致。
        """
        base = [industry, scenario, codes]
        return [
            _join([*base, concern, *self._map_synonyms(concern)])
            for concern in profile.concerns
            if concern.strip()
        ]

    # -- 规则 -------------------------------------------------------------
    def _map_synonyms(self, text: str) -> list[str]:
        """口语 → 知识库口径。命中哪个变体就补上规范词。"""
        out: list[str] = []
        for canonical, variants in (self._rules.get("synonyms") or {}).items():
            if canonical in text or any(v in text for v in variants):
                if canonical not in out:
                    out.append(canonical)
        return out

    def _normalize_quantity(self, text: str) -> list[str]:
        out: list[str] = []
        for rule in self._rules.get("quantity_rules") or []:
            pattern = rule.get("pattern", "")
            if not pattern:
                continue
            m = re.search(pattern, text)
            if not m:
                continue
            if "normalized" in rule:
                out.append(rule["normalized"])
            elif "template" in rule:
                try:
                    out.append(rule["template"].format(*m.groups()))
                except (IndexError, KeyError):
                    continue
        return out


def _rerank_questions(
    profile: NeedProfile, industry: str, scenario: str, codes: str, env_words: list[str],
) -> dict[str, str]:
    """交叉编码器用的自然语言问句。

    检索 Query 是给 BM25 和向量用的关键词堆（同义词、归一化数量都拼在里面），
    对召回有用；但交叉编码器是拿"问题-段落"对训练的，二十来个词的关键词堆
    会让它只盯着字面重合——实测会把"食品饮料单标签识别"字面一致的入门机型
    排到高速产线需求的第一位。问句只说客户要什么，不带改写噪声。
    """
    need = "，".join(x for x in (
        f"{industry}客户" if industry else "",
        f"{scenario}场景" if scenario else "",
        f"码制 {codes}" if codes else "",
        profile.daily_volume or "",
        "关注" + "、".join(profile.concerns) if profile.concerns else "",
    ) if x)
    if not need:
        return {}
    where = f"{industry}行业" if industry else ""
    env = f"，现场有{'、'.join(dict.fromkeys(env_words))}问题" if env_words else ""
    return {
        "product": f"{need}。哪款标签识别设备最合适？",
        "case": f"有没有{where}{scenario}的客户成功案例？",
        "pain": f"{where}条码识别有哪些痛点和量化损失{env}？",
    }


def _join(parts: list[str]) -> str:
    seen: set[str] = set()
    ordered: list[str] = []
    for p in parts:
        p = (p or "").strip()
        if p and p not in seen:
            seen.add(p)
            ordered.append(p)
    return " ".join(ordered)


# 环境困难关键词——命中任意一个就把环境词补进 pain_query
_ENV_CONCERN_RE = re.compile(
    r"(暗光|暗|光照不足|照明不足|灯光|太暗|看不清|反光|眩光|油污|油雾|粉尘|灰尘|"
    r"低温|高湿|潮湿|结露|冷冻|冷链|腐蚀|恶劣环境|环境差)"
)
