"""方案组装 Node（spec 5.5 / F-17）。

需求画像 + 三库命中 → 六段式 ProposalContent。

同样是双路径：
  - LLM 路径：走 ContextBuilder 的 25/30/20/25 分层 prompt
  - 规则路径：确定性组装（离线可跑、可回归、零成本）

无论走哪条路径，**参数与效果数据都从检索命中里搬运，不由模型生成**——
LLM 只决定"选哪个型号、怎么解释适配理由"。这样即使模型胡说，
Harness 的 C/D 维度也只需要校验少量自由文本，而不是全篇。
"""

from __future__ import annotations

import logging
import re
from datetime import date
from pathlib import Path
from typing import Optional, Sequence

from ..core.config import Settings, get_settings
from ..core.context_builder import ContextBuilder
from ..core.llm import LLMClient, get_llm
from ..harness.fields import set_expression
from ..observability import degradation
from ..models.schemas import (
    CaseReference,
    ComplementaryModel,
    CoverSection,
    IndustryDifficulty,
    NeedProfile,
    NeedUnderstanding,
    PainQuantification,
    ParamItem,
    ProductConfig,
    ProposalContent,
    RetrievalHit,
)

logger = logging.getLogger(__name__)

# 产品库正文里的参数行：`- 识别码制：DataMatrix、QR...`
_PARAM_LINE_RE = re.compile(r"^[-*]\s*([^：:]{2,12})[：:]\s*(.+)$")

# 组装时优先展示的参数（对销售最有说服力的几项）
_PREFERRED_PARAMS = ("识别码制", "识别速度", "复核能力", "防护等级", "安装方式", "接口")

# 单个型号最多带几条参数进方案。与 layouts.yaml 的 key_value.max_items 呼应：
# 参数页 = 型号 + 台数 + _MAX_PARAMS 条 = 8 行，正好是该布局的容量。
_MAX_PARAMS = 6


class ProposalAssembler:
    def __init__(
        self,
        settings: Optional[Settings] = None,
        llm: Optional[LLMClient] = None,
    ) -> None:
        self.settings = settings or get_settings()
        self.llm = llm if llm is not None else get_llm()
        self.context_builder = ContextBuilder()
        self._skill_md: Optional[str] = None

    def _load_skill(self) -> str:
        if self._skill_md is None:
            path: Path = self.settings.skills_dir / "proposal_assembly" / "SKILL.md"
            self._skill_md = path.read_text(encoding="utf-8") if path.exists() else ""
        return self._skill_md

    # ==================================================================
    def assemble(
        self,
        *,
        profile: NeedProfile,
        product_hits: Sequence[RetrievalHit],
        case_hits: Sequence[RetrievalHit],
        pain_hits: Sequence[RetrievalHit] = (),
        style_hits: Sequence[RetrievalHit] = (),
        difficulty_hits: Sequence[RetrievalHit] = (),
        customer_name: str = "",
        sales_name: str = "",
        proposal_id: str = "",
        use_llm: bool = True,
    ) -> ProposalContent:
        # style_hits 刻意不传进 _assemble_by_rules：规则组装填的全是事实字段
        # （参数 / 案例效果 / 痛点数字），话术库在那一层没有任何可用之处。
        # 它只在 LLM 润色时作为写法样本出现，也就是只影响"表达层"。
        base = self._assemble_by_rules(
            profile=profile,
            product_hits=product_hits,
            case_hits=case_hits,
            pain_hits=pain_hits,
            customer_name=customer_name,
            sales_name=sales_name,
            proposal_id=proposal_id,
        )
        # 定性难点原文照录、不进 LLM 润色（润色 schema 只有五个表达层字段，改不到它）
        base.industry_difficulties = _difficulties(difficulty_hits)

        if not use_llm or not self.llm.available:
            return base

        try:
            return self._enrich_by_llm(
                base, profile, product_hits, case_hits, pain_hits, style_hits
            )
        except Exception as exc:  # noqa: BLE001 —— 任何失败都退回规则组装
            logger.warning("LLM 方案组装失败，使用规则组装结果：%s", exc)
            degradation.record("proposal_enrich", degradation.reason_of(exc), str(exc))
            return base

    # ==================================================================
    # 规则组装
    # ==================================================================
    def _assemble_by_rules(
        self,
        *,
        profile: NeedProfile,
        product_hits: Sequence[RetrievalHit],
        case_hits: Sequence[RetrievalHit],
        pain_hits: Sequence[RetrievalHit],
        customer_name: str,
        sales_name: str,
        proposal_id: str,
    ) -> ProposalContent:
        industry = _clean(profile.industry.value)
        scenario = _clean(profile.scenario.value)

        # --- 1 封面 ---
        cover = CoverSection(
            title=f"{industry}{scenario}方案".strip() or "智能标签识别方案",
            customer_name=customer_name,
            sales=sales_name,
            date=date.today().isoformat(),
        )

        # --- 2 需求理解 ---
        need = NeedUnderstanding(
            industry=industry,
            scenario=scenario,
            barcode_types=list(profile.barcode_types),
            daily_volume=profile.daily_volume,
            budget_range=profile.budget_range,
            decision_roles=list(profile.decision_roles),
            concerns=list(profile.concerns),
            confidence=dict(profile.confidence),
        )

        # --- 3 产品配置 ---
        product = ProductConfig()
        if product_hits:
            top = product_hits[0]
            product.model = _model_title(top)
            product.quantity = _suggest_quantity(profile, top)
            product.params = _extract_params(top)
            product.match_reason = _match_reasons(profile, top)
            product.source = top.source
            product.complementary_models = _complementary_models(
                top, product_hits, case_hits
            )

        # --- 4 案例对标 ---
        case = CaseReference()
        if case_hits:
            top = case_hits[0]
            case.case = top.title
            case.effect = "；".join((top.metadata.get("effects") or [])[:2])
            case.source = f"案例库 {top.metadata.get('case_no', '')}".strip()
            case.match_reason = _case_match_reason(profile, top)

        # --- 5 量化价值 ---
        pains = [
            PainQuantification(
                pain=h.title,
                metric="；".join((h.metadata.get("metrics") or [])[:2]),
                source=h.source,
            )
            for h in pain_hits[:2]
            if h.metadata.get("metrics")
        ]
        value_summary = _value_summary(case, pains)

        # --- 6 下一步 ---
        next_steps = [
            "安排样机现场试用，实测识别率",
            "现场勘察产线节拍与安装条件",
            "商务对接（报价及交期请联系商务顾问获取）",
        ]

        return ProposalContent(
            proposal_id=proposal_id or f"P-{date.today().strftime('%Y%m%d')}-001",
            cover=cover,
            need_understanding=need,
            product_config=product,
            case_reference=case,
            pain_quantification=pains,
            value_summary=value_summary,
            next_steps=next_steps,
        )

    # ==================================================================
    # LLM 润色
    # ==================================================================
    def _enrich_by_llm(
        self,
        base: ProposalContent,
        profile: NeedProfile,
        product_hits: Sequence[RetrievalHit],
        case_hits: Sequence[RetrievalHit],
        pain_hits: Sequence[RetrievalHit],
        style_hits: Sequence[RetrievalHit] = (),
    ) -> ProposalContent:
        """让 LLM 改写"表达层"字段，事实层字段保持规则组装的结果。

        可改：方案标题、match_reason、case match_reason、value_summary、next_steps
        不可改：params（k/v/source）、case effect、pain metric —— 这些是事实。

        style_hits（以往优秀方案，已脱敏）只作为**写法样本**注入：
        它进的是"照着这个语气写"，不是"照着这个数字写"。防线有三道，
        缺一道都不够：
          1. 入库时脱敏，公司名/报价/联系人已经变成占位符；
          2. prompt 里明写禁止取用其中的数字与型号；
          3. 真正兜底的是**回写规则不变**——LLM 只被允许改那五个表达层字段，
             match_reason 还要逐条回产品库核对（见下方 _capability_claims_grounded），
             数值声明另有 Harness D 维度按三库底本核对。
        前两道是"劝"，第三道才是"拦"。
        """
        layered = self.context_builder.build(
            need_text=_render_need(profile),
            product_hits=product_hits,
            case_hits=case_hits,
            pain_hits=pain_hits,
            constraints_text=self._load_skill(),
        )

        system = (
            f"你是{self.settings.company_name}的资深售前顾问，正在撰写客户方案。"
            "你只负责组织表达，不创造任何事实数据。"
        )
        user = (
            layered.render()
            + _render_style_layer(style_hits)
            + "\n\n### 六、当前草稿（事实字段已由知识库填好，请勿改动数值）\n"
            + f"标题：{base.cover.title}\n"
            + f"推荐型号：{base.product_config.model}（{base.product_config.quantity}）\n"
            + f"参数：{[f'{p.k}={p.v}' for p in base.product_config.params]}\n"
            + f"案例：{base.case_reference.case} — {base.case_reference.effect}\n"
            + f"量化痛点：{[p.metric for p in base.pain_quantification]}\n\n"
            "### 七、任务\n"
            "改写下列**表达层**字段，使其更贴合该客户的关注点，只输出 JSON：\n"
            "{\n"
            '  "title": "方案标题（含客户行业与场景）",\n'
            '  "match_reason": ["为什么这个型号适合，每条对应一个客户关注点", "..."],\n'
            '  "case_match_reason": "这个案例为什么可对标",\n'
            '  "value_summary": ["价值要点，必须基于上文给出的效果/痛点数字", "..."],\n'
            '  "next_steps": ["下一步动作", "..."]\n'
            "}\n"
            "禁止出现：价格、折扣、优惠、赠送、交期、到货时间、其他客户联系人姓名、"
            "绝对化用语（最好/第一/100%保证）、竞品贬损。"
        )

        data = self.llm.chat_json(
            system, user, schema=PROPOSAL_ENRICH_JSON_SCHEMA, max_tokens=1200
        )
        out = base.model_copy(deep=True)

        if isinstance(data.get("title"), str) and data["title"].strip():
            out.cover.title = data["title"].strip()
        if isinstance(data.get("match_reason"), list) and data["match_reason"]:
            # LLM 很爱给型号"安"能力（如声称 M1 有多帧校验，理由是"同系列算法同源"）。
            # 产品库里 M1 条目根本没写这条 —— 这就是编造能力。
            # 逐条回产品库核对，核不过的直接丢弃，退回规则生成的理由。
            primary_kb = next(
                (h.content for h in product_hits
                 if _model_title(h) == out.product_config.model), ""
            )
            verified = [
                r for r in (str(x) for x in data["match_reason"])
                if _capability_claims_grounded(r, primary_kb)
            ]
            if verified:
                out.product_config.match_reason = verified[:4]
        if isinstance(data.get("case_match_reason"), str) and data["case_match_reason"].strip():
            out.case_reference.match_reason = data["case_match_reason"].strip()
        if isinstance(data.get("value_summary"), list) and data["value_summary"]:
            out.value_summary = [str(x) for x in data["value_summary"]][:5]
        if isinstance(data.get("next_steps"), list) and data["next_steps"]:
            out.next_steps = [str(x) for x in data["next_steps"]][:5]
        return out

    # ==================================================================
    # 校验后重写（Harness 反馈回路）
    # ==================================================================
    def revise(
        self,
        draft: ProposalContent,
        feedback: Sequence[dict],
        *,
        profile: NeedProfile,
        product_hits: Sequence[RetrievalHit],
        case_hits: Sequence[RetrievalHit],
        pain_hits: Sequence[RetrievalHit] = (),
    ) -> ProposalContent:
        """把 Harness 指出的问题原样交给 LLM，只重写被点名的几段。

        原来拦下就直接换成兜底话术——一段好好的价值总结，因为一句"包安装"
        整段变成「报价及交期请联系商务顾问获取」。现在先给一次改正的机会：
        告诉模型哪一段、违反哪条、原因是什么，让它保留合规的内容重写。

        只接受被点名的 location；适配理由照旧要回产品库核对能力词，核不过就保留原文
        （下一轮 Harness 会再拦，重写次数用完才落兜底话术）。LLM 失败直接抛出，
        由调用方决定退回。
        """
        if not feedback:
            return draft
        layered = self.context_builder.build(
            need_text=_render_need(profile),
            product_hits=product_hits,
            case_hits=case_hits,
            pain_hits=pain_hits,
            constraints_text=self._load_skill(),
        )
        issues = "\n".join(
            f"- {f['location']}｜原文：{f['original']}｜问题：{f['message']}" for f in feedback
        )
        system = (
            f"你是{self.settings.company_name}的资深售前顾问，正在修改未通过合规审核的方案段落。"
            "你只负责组织表达，不创造任何事实数据。"
        )
        user = (
            layered.render()
            + "\n\n### 六、未通过合规审核的段落\n" + issues
            + "\n\n### 七、任务\n逐条改写上面的段落：去掉违规内容，保留其中合规、有用的信息。"
            "数字和产品能力只能使用上文知识库里出现过的；不得出现价格、折扣、赠送、交期承诺、"
            "其他客户的名称或联系人、贬低竞品、绝对化用语。确实无法合规表达的，写一句不含该内容的中性表述。\n"
            "只输出 JSON：{\"revisions\": [{\"id\": \"段落编号\", \"text\": \"改写后的文字\"}]}"
        )
        data = self.llm.chat_json(system, user, schema=PROPOSAL_REVISE_JSON_SCHEMA, max_tokens=1200)

        wanted = {f["location"] for f in feedback}
        out = draft.model_copy(deep=True)
        primary_kb = next(
            (h.content for h in product_hits if _model_title(h) == out.product_config.model), ""
        )
        for r in data.get("revisions") or []:
            loc, text = str(r.get("id", "")), str(r.get("text", "")).strip()
            if loc not in wanted or not text:
                continue
            if loc.startswith("product_config.match_reason") and not _capability_claims_grounded(
                text, primary_kb
            ):
                continue
            set_expression(out, loc, text)
        return out


# vLLM guided decoding 用的 JSON Schema：只有五个表达层字段。
#
# 原来这次调用没传 schema，跑在 vLLM 上也只有 response_format=json_object
# （保证是个 JSON 对象，不保证字段和类型）。现在 schema 里**根本没有**
# params / effect / metric 这些事实字段，additionalProperties=false——
# 模型在解码层面就写不出参数，不只是"写了也会被丢掉"。
# value_summary / next_steps 的 maxItems 与回写时的 [:5] 截断一致；
# match_reason 不设上限——它要先逐条回产品库核对、丢掉核不过的再取前 4 条，
# 在解码层就限死 4 条会缩小可选池。
# 非 vLLM provider 忽略 schema，仍走 json_object，行为不变。
PROPOSAL_ENRICH_JSON_SCHEMA: dict = {
    "type": "object",
    "properties": {
        "title": {"type": "string"},
        "match_reason": {"type": "array", "items": {"type": "string"}},
        "case_match_reason": {"type": "string"},
        "value_summary": {"type": "array", "items": {"type": "string"}, "maxItems": 5},
        "next_steps": {"type": "array", "items": {"type": "string"}, "maxItems": 5},
    },
    "required": ["title", "match_reason", "case_match_reason", "value_summary", "next_steps"],
    "additionalProperties": False,
}

# 校验后重写：只回被点名段落的新文字
PROPOSAL_REVISE_JSON_SCHEMA: dict = {
    "type": "object",
    "properties": {
        "revisions": {
            "type": "array",
            "items": {
                "type": "object",
                "properties": {"id": {"type": "string"}, "text": {"type": "string"}},
                "required": ["id", "text"],
                "additionalProperties": False,
            },
        }
    },
    "required": ["revisions"],
    "additionalProperties": False,
}


# 单条写法样本注入多少字。给小值是有意的——
# 整页抄进去，LLM 会连里面的句子结构一起复制，包括那些**属于别的客户**的
# 具体表述；给两三百字只够传达语气和铺陈顺序，抄不动细节。
_STYLE_CHARS_PER_HIT = 260


def _render_style_layer(style_hits: Sequence[RetrievalHit]) -> str:
    """以往优秀方案的写法参考。空命中时返回空串，不占 prompt 位置。

    位置在「约束」之后、「草稿」之前：约束仍然要在事实素材之后被看到，
    而最末尾留给任务里的禁令列表（最近效应）。写法样本夹在中间，
    既读得到又不会成为 LLM 生成前看到的最后一件事。
    """
    usable = [h for h in style_hits if h.content.strip()]
    if not usable:
        return ""
    parts = [
        "\n\n### 五、以往优秀方案的写法参考（**仅供模仿表达**）\n"
        "以下节选自本公司过往方案，**已脱敏**：客户名→【客户】、报价→【金额】、"
        "联系人→【联系人】。\n"
        "只学它的：论证顺序、价值怎么铺陈、异议怎么接、下一步怎么提。\n"
        "**禁止**取用其中的任何数字、型号、客户名——那些属于别的客户，"
        "本方案的事实一律以上文第二、三节的知识库命中为准。\n"
    ]
    for i, h in enumerate(usable, 1):
        body = h.content.strip()[:_STYLE_CHARS_PER_HIT]
        parts.append(f"样例 {i}（{h.title}）：\n{body}")
    return "\n".join(parts)


# --------------------------------------------------------------------------
# 组装辅助
# --------------------------------------------------------------------------

def _clean(value: str) -> str:
    return "" if value in ("unknown", "其他") else value


def _model_title(hit: RetrievalHit) -> str:
    """从命中标题取「型号 + 定位」，如 "SR400 工业级多标签复核终端"。"""
    return hit.title.strip()


def _extract_params(hit: RetrievalHit) -> list[ParamItem]:
    """从产品库正文的「核心参数」区块搬运参数，逐条带 source。"""
    params: list[ParamItem] = []
    in_core = False
    for line in hit.content.splitlines():
        stripped = line.strip()
        if stripped.startswith("**核心参数**"):
            in_core = True
            continue
        if in_core and stripped.startswith("**"):
            break
        if not in_core:
            continue
        m = _PARAM_LINE_RE.match(stripped)
        if m:
            params.append(ParamItem(k=m.group(1).strip(), v=m.group(2).strip(), source=hit.source))

    # 优先展示对销售最有说服力的几项
    params.sort(key=lambda p: (_PREFERRED_PARAMS.index(p.k) if p.k in _PREFERRED_PARAMS else 99))

    # 差异化能力也是选型依据，作为一条参数带上（spec 5.5）。
    # ⚠️ 必须**先截断再追加**：它排序时落在最后（不在 _PREFERRED_PARAMS 里），
    # 而每个型号的核心参数都不止 5 条，先 append 再 [:5] 会把它 100% 截掉——
    # 实测 9 个型号无一幸免，这条能力从来没进过方案。
    diff = hit.metadata.get("differentiators")
    if diff:
        params = params[: _MAX_PARAMS - 1]
        params.append(ParamItem(k="差异化能力", v=str(diff), source=hit.source))
        return params
    return params[:_MAX_PARAMS]


def _complementary_models(
    primary: RetrievalHit,
    product_hits: Sequence[RetrievalHit],
    case_hits: Sequence[RetrievalHit],
) -> list[ComplementaryModel]:
    """从对标案例的成交配置里推导配套型号。

    依据是案例库里真实的成交配置——同行业客户当初就是这么配的，
    比我们自己"觉得应该再配一台"有说服力得多，而且天然带来源。
    只补进 product_hits 里也命中的型号，避免推荐检索没覆盖到的东西。
    """
    if not case_hits:
        return []
    primary_model = str(primary.metadata.get("model", ""))
    available = {str(h.metadata.get("model", "")): h for h in product_hits}

    out: list[ComplementaryModel] = []
    top_case = case_hits[0]
    for model in top_case.metadata.get("models") or []:
        if model == primary_model or model not in available or model in {c.model for c in out}:
            continue
        hit = available[model]
        out.append(
            ComplementaryModel(
                model=_model_title(hit),
                role=str(hit.metadata.get("positioning") or "").split("，")[0]
                or "配套终端",
                source=f"{top_case.metadata.get('case_no', '')} 成交配置："
                       f"{top_case.metadata.get('config', '')}",
            )
        )
    return out[:2]


def _suggest_quantity(profile: NeedProfile, hit: RetrievalHit) -> str:
    """按产量给一个保守的配置台数建议，并标明是估算。"""
    volume = max(
        [int(n) for n in re.findall(r"\d+", profile.daily_volume or "")] or [0]
    )
    if volume >= 30000:
        n = 4
    elif volume >= 10000:
        n = 2
    elif volume > 0:
        n = 1
    else:
        return "台数待现场勘察确认"
    return f"{n} 台（按 {profile.daily_volume} 估算，最终以现场勘察为准）"


def _match_reasons(profile: NeedProfile, hit: RetrievalHit) -> list[str]:
    """把「客户关注点」和该型号条目里**原文写着的能力**对上，一条 concern 一条理由。

    对不上的关注点不写理由——原来会写「XX 的{全部差异化能力}可覆盖该诉求」，
    那是没有依据的覆盖声明；宁可少一条，由 LLM 润色或销售补。
    """
    diff = str(hit.metadata.get("differentiators", ""))
    scenarios = str(hit.metadata.get("scenarios", ""))
    reasons: list[str] = []

    for concern in profile.concerns[:3]:
        matched = _capability_for(concern, diff, hit.content)
        if matched:
            reasons.append(f"针对「{concern}」：{matched}（内容依据：{hit.source}）")

    scenario = _clean(profile.scenario.value)
    if scenario and _scenario_covered(scenario, scenarios):
        reasons.insert(0, f"适用场景与客户「{scenario}」需求直接匹配（内容依据：{hit.source}）")

    # 客户没明说关注点、或关注点一条都对不上时，仍要给出适配理由，
    # 否则「推荐产品配置」页只有参数没有论证。退回到型号自身的差异化能力，仍然带来源。
    if not reasons and diff:
        for capability in _clauses(diff)[:3]:
            reasons.append(f"{capability}（内容依据：{hit.source}）")
    if not reasons:
        reasons.append(f"{_model_title(hit)} 覆盖客户所述识别场景（内容依据：{hit.source}）")
    return reasons[:4]


def _scenario_covered(scenario: str, kb_scenarios: str) -> bool:
    """场景名与产品库「适用场景」的措辞不完全一致，做关键词级匹配。

    需求侧写「整托批量识别」，产品库写「电商整托批量识别」；
    需求侧写「追溯码查询」，产品库写「药品追溯码查询与核对」。
    """
    if not kb_scenarios:
        return False
    if scenario in kb_scenarios:
        return True
    core = scenario.replace("识别", "").replace("查询", "").replace("合规", "")
    return bool(core) and core in kb_scenarios


# 客户关注点 → 型号条目里能回应它的能力的验证词。
# 命中后**引用条目原文那一条**，不再套写死的能力短语：原来「暗光」一律写成
# 「暗光环境识别优化（高亮补光 + 红外辅助定位）」，差异化能力里只有「补光」的型号
# （SR100-S8、v2 资料的 SR550）也被说成有红外——那是把别的型号的能力安过来。
_CAPABILITY_HINTS: list[tuple[str, tuple[str, ...]]] = [
    ("速度|节拍|快|效率", ("高速", "节拍", "连续", "帧率", "码/秒")),
    ("模糊|褶皱|磨损|损坏|不良|印刷|喷砂|电镀", ("多帧", "模糊", "深度学习", "复杂工况")),
    ("油污|粉尘|环境|腐蚀|恶劣", ("油污", "加固", "防护", "IP6")),
    ("暗|光照|照明|太暗|看不清|黑|反光|眩光|低照度", ("暗光", "补光", "红外", "偏振", "照明", "光源")),
    ("低温|高湿|潮湿|结露|冷冻|冷链", ("低温", "结露", "加固")),
    ("错贴|漏贴|复核|比对|一致", ("多标签", "防错贴", "比对", "批量扫描")),
    ("整托|批量|多码", ("整托", "批量", "多码", "面扫")),
    ("合规|追溯|UDI|验真|监管", ("追溯", "UDI", "核验", "GS1")),
    ("OCR|字符|文字|批次|日期", ("OCR", "字符")),
    ("对接|WMS|ERP|MES|PLC|IO|集成", ("接口", "IO", "Profinet", "ModBus", "广播", "数据输出")),
    ("固定|嵌入|安装|狭小|空间", ("固定", "嵌入", "狭小", "紧凑", "安装")),
]


def _clauses(text: str) -> list[str]:
    """按顿号/逗号/分号切分，括号里的顿号不切（「全码制覆盖（汉信码、DotCode、DPM）」是一条）。"""
    out, buf, depth = [], "", 0
    for ch in text:
        if ch in "（(":
            depth += 1
        elif ch in "）)":
            depth = max(0, depth - 1)
        if ch in "、，,；;" and depth == 0:
            if buf.strip():
                out.append(buf.strip())
            buf = ""
        else:
            buf += ch
    if buf.strip():
        out.append(buf.strip().rstrip("。"))
    return out


def _capability_for(concern: str, differentiators: str, content: str = "") -> str:
    """找出能回应该关注点、且该型号条目里**原文写着**的能力，原样引用。

    先看差异化能力，没有再看核心参数行（如 SR550 的「数据输出：…广播…」回应 WMS 对接）。
    没有验证词命中就返回空——宁可不写，也不要把别的型号的能力安到这个型号头上。
    """
    params = [ln.strip().lstrip("-").strip() for ln in content.splitlines()
              if re.match(r"^\s*-\s*[^：:]{1,12}[：:]", ln)]
    for pattern, evidence_words in _CAPABILITY_HINTS:
        if not re.search(pattern, concern):
            continue
        hits = [c for c in _clauses(differentiators) if any(w in c for w in evidence_words)]
        if hits:
            return "、".join(hits[:2])
        hits = [p for p in params if any(w in p for w in evidence_words)]
        if hits:
            return _shorten_param(hits[0])
    return ""


def _shorten_param(line: str, limit: int = 40) -> str:
    return line if len(line) <= limit else line[:limit].rstrip("、，,；; ") + "等"


# 产品库里出现的可宣称能力。方案里提到其中任何一条，该型号的知识库条目
# 就必须也写了它——否则就是把别的型号的能力安到这个型号头上。
_CLAIMABLE_CAPABILITIES = (
    "多帧校验", "模糊匹配", "内容偏移补偿", "多方向适配", "整托批量扫描",
    "多码同时识别", "油污环境识别优化", "高亮补光", "红外辅助定位",
    "暗光环境识别优化", "补光优化", "产线节拍同步", "IO 触发", "IO触发",
    "追溯码数据库", "UDI", "高拍仪免手持", "多标签同步识别", "防错贴",
    "全码制覆盖", "暗光", "红外", "补光",
)


def _capability_claims_grounded(reason: str, model_kb_text: str) -> bool:
    """该条适配理由里宣称的能力，是否都能在这个型号的产品库条目中找到。

    没有 KB 文本时放行（无从核对，不做无根据的判定）；
    理由里没提到任何可宣称能力时也放行（那是纯场景论述，不涉及参数）。
    """
    if not model_kb_text:
        return True
    claimed = [c for c in _CLAIMABLE_CAPABILITIES if c in reason]
    if not claimed:
        return True
    return all(c in model_kb_text for c in claimed)


def _case_match_reason(profile: NeedProfile, hit: RetrievalHit) -> str:
    """案例为什么可对标。这段文字会原样进方案，每一句都得是真的。

    rag_eval 的忠实度评测抓到过两句假话（E01 药厂）："同为药品流通行业"——「药品」
    只是「药品流通」的子串；"客户规模相近（120 家门店）"——这里从没拿客户的规模
    比较过，只是把案例规模填了进去。药厂对标药房连锁的追溯码案例没问题，
    问题在于把"相近"说成了"相同"。
    """
    parts: list[str] = []
    customer = _clean(profile.industry.value)
    case_industry = str(hit.metadata.get("industry", ""))
    if customer and customer == case_industry:
        parts.append(f"同为{case_industry}行业")
    elif customer and case_industry and (customer in case_industry or case_industry in customer):
        parts.append(f"相近行业（{case_industry}）")
    scenario = _clean(profile.scenario.value)
    if scenario and scenario in str(hit.metadata.get("scenario", "")):
        parts.append(f"同为{scenario}场景")
    scale = hit.metadata.get("scale")
    if scale:
        parts.append(f"案例规模：{scale}")
    return "，".join(parts) or "同类识别场景可参考"


def _difficulties(hits: Sequence[RetrievalHit]) -> list[IndustryDifficulty]:
    """痛点库定性条目 → 方案里的难点。每个字段取原文第一句，不改写。"""
    def first(body: str, label: str) -> str:
        m = re.search(rf"\*\*{label}\*\*[：:]\s*(.+)", body)
        if not m:
            return ""
        sent = re.split(r"(?<=[。；])", m.group(1).strip())[0]
        return sent.rstrip("。；")

    out = []
    for h in hits[:2]:
        title = re.sub(r"^\S+\s+难点\s*[A-Z]?\d+[：:]\s*", "", h.title).strip()
        out.append(IndustryDifficulty(
            title=title,
            phenomenon=first(h.content, "现象"),
            cause=first(h.content, "成因"),
            requirement=first(h.content, "对选型的要求"),
            source=first(h.content, "来源") or h.source,
        ))
    return out


def _value_summary(case: CaseReference, pains: Sequence[PainQuantification]) -> list[str]:
    """价值要点：优先用痛点库的钱/工时口径，再补案例效果。"""
    out: list[str] = []
    for p in pains:
        first = (p.metric or "").split("；")[0]
        if first:
            out.append(f"{first}（内容依据：{p.source}）")
    if case.effect:
        for piece in case.effect.split("；")[:2]:
            if piece.strip():
                out.append(f"{piece.strip()}（内容依据：{case.source}）")
    return out[:5] or ["识别效率与准确率提升（详见案例对标章节）"]


def _render_need(profile: NeedProfile) -> str:
    lines = [
        f"- 行业：{profile.industry.value}（{profile.confidence.get('industry', '未提及')}）",
        f"- 场景：{profile.scenario.value}（{profile.confidence.get('scenario', '未提及')}）",
        f"- 码制：{'、'.join(profile.barcode_types) or '未提及'}"
        f"（{profile.confidence.get('barcode_types', '未提及')}）",
        f"- 产量：{profile.daily_volume or '未提及'}",
        f"- 预算：{profile.budget_range or '未提及'}",
        f"- 决策角色：{'、'.join(profile.decision_roles) or '未提及'}",
        f"- 关注点：{'、'.join(profile.concerns) or '未提及'}",
        f"- 竞品：{'、'.join(profile.competitors) or '未提及'}",
        f"- 采购阶段：{profile.purchase_stage.value}",
    ]
    low = profile.low_confidence_fields()
    if low:
        lines.append(f"- ⚠️ 以下字段非「明确」，方案中需标注待确认：{'、'.join(low)}")
    return "\n".join(lines)
