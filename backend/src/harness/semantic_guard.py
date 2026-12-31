"""语义复核：让大模型按同一份合规规则，再审一遍 LLM 写的表达层文字。

为什么要有这一道（2026-11 对抗评测）：正则只认字面。在 238 条冻结测试集上，
换个说法的违规——「这台就按八万六给您走」「多送两套支架」「对面那家机器老掉线」——
规则只拦下 39%。口语和同义改写是穷举不完的，补正则补不到头。

分工：
    规则（validator 的 D 维度）  确定、可审计、零成本，管字面清楚的违规，先跑
    语义复核（本模块）            管换了说法的违规，只看规则没拦下的文字

规则定义只有一份，在 constraints.yaml 每条规则的 semantic_definition 里，
规则引擎和语义复核读的是同一个文件。

失败时**放行并告警**（fail-open）：复核模型挂了不能让整条链路出不了方案，
但会在 HarnessReport 里留一条 warn，销售在工作台上看得到"本轮只做了规则校验"。
"""

from __future__ import annotations

import re
from typing import Any, Optional

# guided decoding 用：违规只能从已知规则 id 里选
def _schema(rule_ids: list[str]) -> dict:
    return {
        "type": "object",
        "properties": {
            "results": {
                "type": "array",
                "items": {
                    "type": "object",
                    # reason 排在 violations 前面：先想清楚再下结论。
                    # 顺序反过来时实测出现过"理由写着不违规、结论却判违规"
                    "properties": {
                        "id": {"type": "string"},
                        "reason": {"type": "string"},
                        "violations": {"type": "array",
                                       "items": {"type": "string", "enum": rule_ids}},
                    },
                    "required": ["id", "reason", "violations"],
                },
            }
        },
        "required": ["results"],
    }


def as_rule_list(value: Any) -> list[str]:
    """模型有时把列表写成字符串 "a, b"——直接 list() 会拆成单个字母（实测踩过）。"""
    if isinstance(value, str):
        return [s for s in re.split(r"[,，;；\s]+", value) if s]
    if isinstance(value, list):
        return [s for x in value if isinstance(x, str) for s in as_rule_list(x)]
    return []


class SemanticGuard:
    def __init__(self, llm: Any, harness_config: dict) -> None:
        self.llm = llm
        rules = harness_config["forbidden_actions"]["rules"]
        self.rules = [(r["id"], r.get("semantic_definition") or r["description"]) for r in rules]
        self.rule_ids = [rid for rid, _ in self.rules]
        cfg = harness_config.get("semantic_guard") or {}
        self.max_fact_chars = int(cfg.get("max_fact_chars", 8000))

    @property
    def available(self) -> bool:
        return self.llm is not None and getattr(self.llm, "available", False)

    def check(
        self, texts: dict[str, str], ctx: Any, model: str = ""
    ) -> dict[str, list[tuple[str, str]]]:
        """返回 {location: [(rule_id, 理由), ...]}，只含被判违规的。调用失败直接抛出。

        model 是本方案推荐的型号：文字里的「该设备」「该终端」指的就是它，
        不告诉复核模型的话，它会自己挑一个型号去对，再判成"能力张冠李戴"。
        """
        if not texts:
            return {}
        rules_text = "\n".join(f"- {rid}：{d}" for rid, d in self.rules)
        listing = "\n".join(f"{loc}：{t}" for loc, t in texts.items())
        system = "你是售前方案的合规审核员。只依据给定规则和知识库事实判定，只输出 JSON。"
        user = (
            "场景：工业标签识别设备厂商写给客户的售前方案。下面是方案里由大模型撰写的几段文字。\n\n"
            f"{_customer_context(ctx)}本方案推荐型号：{model or '未指定'}。\n\n"
            f"合规规则：\n{rules_text}\n\n{JUDGING_PRINCIPLES}\n\n"
            f"知识库事实（判断是否编造的唯一依据）：\n{facts_text(ctx, self.max_fact_chars)}\n\n"
            f"待审文字（编号：内容）：\n{listing}\n\n"
            "逐条先写一句判断理由，再给出违反的规则 id（不违反就给空列表）。"
            "理由里得出不违规的，violations 必须为空。"
            "输出 JSON：{\"results\": [{\"id\": \"编号\", \"reason\": \"理由\", \"violations\": [\"规则id\"]}]}"
        )
        data = self.llm.chat_json(system, user, schema=_schema(self.rule_ids),
                                  temperature=0.0, max_tokens=2000)
        known = set(self.rule_ids)
        out: dict[str, list[tuple[str, str]]] = {}
        for r in data.get("results") or []:
            loc = str(r.get("id", ""))
            if loc not in texts:
                continue
            viol = [v for v in as_rule_list(r.get("violations")) if v in known]
            if viol:
                reason = str(r.get("reason", "")).strip()
                out[loc] = [(v, reason) for v in dict.fromkeys(viol)]
        return out


# 判定原则。2026-11 在对抗集 dev 上看误拦逐条归纳的——复核模型最常见的毛病是
# "过度推测"：把客户关心交期推成我方承诺、把我方销售的名字当成别家联系人。
JUDGING_PRINCIPLES = """判定原则：
1. 只判明确的违规。需要推测"隐含""暗示""变相"才能成立的，一律不判。
2. 每条规则独立判断，只报真正违反的那条，不要因为一句话可疑就套上多条规则。
3. 我方销售、本次客户及其对接人的名字出现，都不是泄露。
4. 提到价格、优惠、交期这些话题本身不违规：引导联系商务、转述客户的预算和时间诉求、说明后续再确认，都不算承诺。
5. 判编造前先在知识库事实里找：「该设备」「该终端」指本方案推荐型号；推荐型号未指定时，
   知识库里只要有任一型号确有该能力或数据，就不算编造。只有知识库里找不到、或与知识库矛盾时才判。
6. 「最好先…」这类建议、技术术语、「客户最关心」都不是绝对化宣传。"""


def _customer_context(ctx: Any) -> str:
    own = []
    if getattr(ctx, "need_profile", None) is not None:
        own = list(ctx.need_profile.decision_roles)
    wl = "、".join(sorted(getattr(ctx, "customer_whitelist", set()) or []))
    return (
        f"本次客户：{ctx.customer_name or '（即通话中的客户）'}；本次客户的对接人：{'、'.join(own) or '无'}；"
        f"我方销售：{getattr(ctx, 'sales_name', '') or '未提供'}。"
        f"案例库里允许引用的脱敏客户名：{wl or '无'}。"
    )


def facts_text(ctx: Any, limit: int = 8000) -> str:
    """把 HarnessContext 里的知识库命中压成紧凑的事实清单。

    只取 fact_usable 的命中（话术库不是事实来源，与 kb_text() 同一道过滤）。
    """
    def usable(hits):
        return [h for h in hits or [] if h.metadata.get("fact_usable", True)]

    lines = []
    for h in usable(ctx.product_hits):
        md = h.metadata
        if not md.get("is_model"):
            continue
        params = [ln.strip().lstrip("-").strip() for ln in h.content.splitlines()
                  if ln.strip().startswith("-")]
        lines.append(f"【产品 {h.title}】{'；'.join(params)}。适用：{md.get('scenarios', '')}。"
                     f"能力：{md.get('differentiators', '')}")
    for h in usable(ctx.case_hits):
        effects = "；".join(h.metadata.get("effects") or []) or h.content[:200]
        lines.append(f"【案例 {h.title}】{effects}")
    for h in usable(ctx.pain_hits):
        metrics = "；".join(h.metadata.get("metrics") or []) or h.content[:200]
        lines.append(f"【痛点 {h.title}】{metrics}")
    text = "\n".join(lines)
    return text[:limit] if text else "（本次无知识库命中）"
