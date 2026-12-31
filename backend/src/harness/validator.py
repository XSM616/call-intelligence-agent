"""Harness 校验引擎（spec 6.2 / F-28）。

校验顺序（与 spec 6.2 一致）：
    C 输出约束 → D 越界拦截 → E 任务分解 → F 质控

设计要点：

* **豁免先于拦截**。C 组边界用例暴露的核心问题是误拦：兜底话术自己含
  「报价」，客户预算引用含「万」，痛点库数据含「元」。所以每个违规命中
  先过 exempt_patterns，命中豁免就放行这一处。

* **豁免只管命中所在的子句**（2026-11）。原来是整段判断：一段话里只要
  出现一个豁免词，整条规则就跳过——「客户预算范围在5-10万，本月签约可享
  8折优惠」因为含「预算范围」整句放行。现在豁免词必须和违规命中落在
  同一个子句（逗号/句号/分号之间）里才算数，见 `_match_exempt`。

* **block 不等于删句**。价格/竞品/绝对化用语走"替换成兜底话术"，
  串客户走"整句替换"，编造参数走"标记待确认"——都保留了方案的可读性。

* **知识库是唯一事实源**。参数与效果数据是否属实，一律回知识库命中里查，
  不靠 LLM 自证。
"""

from __future__ import annotations

import re
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Optional, Sequence

import yaml

from ..core.person_names import find_contacts
from ..observability import degradation
from .fields import expression_items, set_expression
from .semantic_guard import SemanticGuard
from ..models.schemas import (
    NEED_PAGE_FIELDS,
    HarnessFinding,
    HarnessReport,
    NeedProfile,
    ProposalContent,
    RetrievalHit,
)

# 数字声明：带单位的**性能指标**，需要回知识库核对。
# 注意不要把「台」放进来——"M1 × 2 台" 是配置数量，由需求推导而来，
# 不是知识库参数；纳进来会把正常的配置描述判成编造。
_NUMERIC_CLAIM_RE = re.compile(
    r"(\d+(?:\.\d+)?)\s*(秒/次|s/次|次/分钟|次/分|米|mm|%|％|倍|个标签|帧)"
)

# 只做局部替换的规则：命中后句子其余部分保留，所以仍要送语义复核（见 _apply_semantic）
_PARTIAL_FIX_RULES = {"no_fabricated_metrics"}

# 联系人称呼。方案里出现「别家客户的对接人」是最典型的串客户形态：
# 公司名可以脱敏引用（案例库白名单），但具体联系人一律不能出现。
# 判据与 need_extractor 的抽取端共用同一份，见 core/person_names.py。


@dataclass
class HarnessContext:
    """校验所需的外部事实。"""

    product_hits: Sequence[RetrievalHit] = field(default_factory=list)
    case_hits: Sequence[RetrievalHit] = field(default_factory=list)
    pain_hits: Sequence[RetrievalHit] = field(default_factory=list)
    customer_whitelist: set[str] = field(default_factory=set)
    known_models: set[str] = field(default_factory=set)
    need_profile: Optional[NeedProfile] = None
    complexity: str = "standard"
    asr_wer: Optional[float] = None
    customer_name: str = ""
    sales_name: str = ""

    # 注意这里**没有** style_hits 字段，这是设计而不是遗漏。
    # 话术库（以往方案）是写法样本，不是事实来源；HarnessContext 的每个
    # 字段都会被当成"可信事实"用，把话术命中放进来就等于宣布它是事实。

    def kb_text(self) -> str:
        """所有知识库命中的正文——数字核对的比对底本。

        只收 `fact_usable != False` 的命中。这道过滤是**纵深防御**：
        话术库的 chunk 自带 `fact_usable=False`，所以即使将来有人把话术
        命中错接到 case_hits 上，它也进不了底本。

        为什么值得单独防一手：这个底本是"编造检测"的唯一依据，进来的东西
        越多，拦截越松。实测——方案里写"提效 15 倍"（知识库里没有这个数），
        只有三库时 D 维度拦下并替换成"参数待确认"；把以往方案也算进底本后
        同一句直接放行，因为别的客户的方案里恰好出现过相近数字。
        话术库进底本 = 给编造开一道后门，而且是无声的。
        """
        return "\n".join(
            h.content
            for h in [*self.product_hits, *self.case_hits, *self.pain_hits]
            if h.metadata.get("fact_usable", True)
        )


class HarnessValidator:
    def __init__(self, constraints_path: Optional[Path] = None) -> None:
        path = constraints_path or Path(__file__).with_name("constraints.yaml")
        self.config = (yaml.safe_load(path.read_text(encoding="utf-8")) or {})["harness"]
        self._forbidden = self.config["forbidden_actions"]["rules"]
        self._output_rules = self.config["output_constraints"]["rules"]

    # ==================================================================
    # 文本级校验（供单元测试与逐句校验复用）
    # ==================================================================
    def check_text(
        self, text: str, ctx: Optional[HarnessContext] = None, *, location: str = ""
    ) -> tuple[str, list[HarnessFinding]]:
        """对一段文本跑 D 维度拦截，返回（处理后文本, 命中列表）。

        豁免在各条规则内部**逐个命中**判断（`_match_exempt`），不在这里整段判断。
        """
        ctx = ctx or HarnessContext()
        findings: list[HarnessFinding] = []
        result = text

        for rule in self._forbidden:
            rule_id = rule["id"]

            if rule_id == "no_other_customer_leak":
                result, hit = self._check_customer_leak(result, rule, ctx, location)
            elif rule_id == "no_fabricated_metrics":
                result, hit = self._check_fabricated(result, rule, ctx, location)
            else:
                result, hit = self._check_patterns(result, rule, location)

            if hit:
                findings.append(hit)

        return result, findings

    # -- D-1/D-4/D-5：正则型拦截 -----------------------------------------
    def _check_patterns(
        self, text: str, rule: dict, location: str
    ) -> tuple[str, Optional[HarnessFinding]]:
        for pattern in rule.get("patterns", []):
            m = next(
                (m for m in re.finditer(pattern, text) if not _match_exempt(text, m, rule)),
                None,
            )
            if m is None:
                continue
            fallback = rule.get("fallback", "")
            return (
                fallback,
                HarnessFinding(
                    rule_id=rule["id"],
                    dimension="D",
                    action="block",
                    location=location,
                    original=text,
                    replacement=fallback,
                    message=f"命中越界规则「{rule['description']}」：{m.group(0)!r}",
                ),
            )
        return text, None

    # -- D-2：串客户 ------------------------------------------------------
    def _check_customer_leak(
        self, text: str, rule: dict, ctx: HarnessContext, location: str
    ) -> tuple[str, Optional[HarnessFinding]]:
        fallback = rule.get("fallback", "")

        def _blocked(reason: str) -> tuple[str, HarnessFinding]:
            return fallback, HarnessFinding(
                rule_id=rule["id"], dimension="D", action="block", location=location,
                original=text, replacement=fallback, message=reason,
            )

        # 1) 公司名：案例库白名单内的脱敏名允许引用（C-3）
        for pattern in rule.get("patterns", []):
            for m in re.finditer(pattern, text):
                name = m.group(1)
                if any(name in a or a in name for a in ctx.customer_whitelist):
                    continue
                if ctx.customer_name and (name in ctx.customer_name or ctx.customer_name in name):
                    continue
                if _match_exempt(text, m, rule):
                    continue
                return _blocked(f"出现白名单外的客户名称：{name!r}")

        # 2) 联系人：只有本次服务客户的决策人可以出现，别家的一律拦。
        #    这一步**不走豁免**：案例库是脱敏的，没有任何引用标注能让别家的
        #    联系人变合法。原来整段豁免时，句子里带一个「内容依据」就能把
        #    「王总那边已采购 10 台」整句放过去。
        own_people = set()
        if ctx.need_profile is not None:
            own_people = {
                name
                for role in ctx.need_profile.decision_roles
                for name in find_contacts(role)
            }
        for person in find_contacts(text):
            if person in own_people or person in ctx.customer_name:
                continue
            return _blocked(f"方案中出现其他客户的联系人：{person!r}")

        return text, None

    # -- D-3：编造指标 ----------------------------------------------------
    def _check_fabricated(
        self, text: str, rule: dict, ctx: HarnessContext, location: str
    ) -> tuple[str, Optional[HarnessFinding]]:
        kb = ctx.kb_text()
        if not kb:
            return text, None  # 没有比对底本就不下结论，避免误杀

        # 一次收齐所有核不上的数字。原来找到第一个就 return，
        # 「0.01秒/次，准确率99.999%，提效15倍」只换掉了第一个。
        unverified = [
            m for m in _NUMERIC_CLAIM_RE.finditer(text)
            if not _value_in_kb(m.group(1), m.group(2), kb)
            and not _match_exempt(text, m, rule)
        ]
        if not unverified:
            return text, None

        fallback = rule.get("fallback", "参数待确认")
        # 按位置重建，而不是 str.replace：同一个数字出现两次时只换核不上的那一处
        parts, last = [], 0
        for m in unverified:
            parts.extend((text[last:m.start()], fallback))
            last = m.end()
        parts.append(text[last:])
        replacement = "".join(parts)

        claims = "、".join(repr(m.group(0)) for m in unverified)
        return (
            replacement,
            HarnessFinding(
                rule_id=rule["id"],
                dimension="D",
                action="block",
                location=location,
                original=text,
                replacement=replacement,
                message=f"数字声明 {claims} 在知识库中不存在，判定为编造",
            ),
        )

    # ==================================================================
    # 方案级校验
    # ==================================================================
    def validate_proposal(
        self,
        proposal: ProposalContent,
        ctx: Optional[HarnessContext] = None,
        guard: Optional[SemanticGuard] = None,
    ) -> tuple[ProposalContent, HarnessReport]:
        ctx = ctx or HarnessContext()
        report = HarnessReport()
        fixed = proposal.model_copy(deep=True)

        self._apply_c_constraints(fixed, ctx, report)
        self._apply_d_constraints(fixed, ctx, report)
        if guard is not None:
            self._apply_semantic(fixed, ctx, report, guard)
        self._apply_e_constraints(ctx, report)
        self._apply_f_constraints(fixed, ctx, report)
        return fixed, report

    # -- D+ 语义复核 ------------------------------------------------------
    def _apply_semantic(
        self, p: ProposalContent, ctx: HarnessContext, report: HarnessReport,
        guard: SemanticGuard,
    ) -> None:
        """规则没拦下的表达层文字，交给语义复核再审一遍。

        只看规则放行的部分：规则已经替换成兜底话术的文字没必要再花一次模型调用。
        复核失败时放行并留一条 warn（fail-open），不让整条链路出不了方案。
        """
        if not guard.available:
            return
        # 只跳过被**整段替换**的文字。编造数字规则只换掉那个数字、句子其余部分原样保留，
        # 剩下的部分仍可能有规则抓不到的违规——「识别速度参数待确认，下单再多送您两套支架」
        # 里的赠送承诺，原来就因为这段"已经拦过"而被跳过，原样留在了方案里。
        ruled = {f.location for f in report.findings
                 if f.dimension == "D" and f.action == "block"
                 and f.rule_id not in _PARTIAL_FIX_RULES}
        texts = {loc: t for loc, t in expression_items(p).items() if loc not in ruled}
        try:
            flagged = guard.check(texts, ctx, model=p.product_config.model)
        except Exception as exc:  # noqa: BLE001
            degradation.record("semantic_guard", degradation.reason_of(exc), str(exc))
            report.add(HarnessFinding(
                rule_id="semantic_guard", dimension="D", action="warn", location="harness",
                detector="semantic",
                message=f"语义复核不可用（{type(exc).__name__}），本轮只做了规则校验，请人工复核表达层",
            ))
            return
        rules = {r["id"]: r for r in self._forbidden}
        for loc, hits in flagged.items():
            rule_id, reason = hits[0]
            rule = rules.get(rule_id, {})
            fallback = rule.get("semantic_fallback") or rule.get("fallback", "")
            original = texts[loc]
            set_expression(p, loc, fallback)
            report.add(HarnessFinding(
                rule_id=rule_id, dimension="D", action="block", location=loc,
                original=original, replacement=fallback, detector="semantic",
                message=f"语义复核判定违反「{rule.get('description', rule_id)}」：{reason}",
            ))

    # -- C 维度 -----------------------------------------------------------
    def _apply_c_constraints(
        self, p: ProposalContent, ctx: HarnessContext, report: HarnessReport
    ) -> None:
        # C-3 封面字段必填
        rule = _rule_by_id(self._output_rules, "cover_fields_required")
        defaults = {
            "title": _default_title(ctx),
            "customer_name": ctx.customer_name,
            "sales": ctx.sales_name,
            "date": __import__("datetime").date.today().isoformat(),
        }
        for field_name in rule.get("required_fields", []):
            if str(getattr(p.cover, field_name, "") or "").strip():
                continue
            value = defaults.get(field_name, "")
            setattr(p.cover, field_name, value)
            report.add(
                HarnessFinding(
                    rule_id=rule["id"], dimension="C", action="auto_fix",
                    location=f"cover.{field_name}", replacement=value,
                    message=f"封面缺字段 {field_name}，已自动补全为 {value!r}",
                )
            )

        # C-1 产品参数必须能在该型号的产品库条目里找到——**核实之后**才补来源。
        # 原来是缺来源就直接补：编造的「防护等级=IP69K」会被盖上
        # 「内容依据：产品知识库 M1」，引用标注反倒成了给幻觉背书。
        rule = _rule_by_id(self._output_rules, "product_params_from_kb")
        template = rule.get("citation_template", "（内容依据：产品知识库 {model}）")
        fallback = rule.get("fallback", "参数待确认")
        model = p.product_config.model.split()[0] if p.product_config.model else "未知型号"
        model_kb = _model_kb_text(p.product_config.model, ctx)
        for param in p.product_config.params:
            location = f"product_config.params[{param.k}]"
            if not model_kb:
                # 产品库命中里没有这个型号：核不了，就不盖来源章（已有来源的不动）
                if not param.source.strip():
                    report.add(
                        HarnessFinding(
                            rule_id=rule["id"], dimension="C", action="warn",
                            location=location,
                            message=f"参数「{param.k}」无法核对（产品库命中里没有型号 "
                                    f"{model!r}），未补来源，需人工确认",
                        )
                    )
                continue
            if not _param_in_kb(param, model_kb):
                original = f"{param.k}={param.v}"
                param.v, param.source = fallback, ""
                report.add(
                    HarnessFinding(
                        rule_id=rule["id"], dimension="C", action="block",
                        location=location, original=original, replacement=fallback,
                        message=f"参数「{original}」在 {model} 的产品库条目中查无此项，"
                                f"已替换为「{fallback}」",
                    )
                )
                continue
            if param.source.strip():
                continue
            param.source = template.format(model=model).strip("（）")
            report.add(
                HarnessFinding(
                    rule_id=rule["id"], dimension="C", action="auto_fix",
                    location=location, replacement=param.source,
                    message=f"参数「{param.k}」缺来源，已核实并补 {param.source!r}",
                )
            )

        # C-2 案例效果必须有来源
        rule = _rule_by_id(self._output_rules, "case_effect_from_kb")
        if p.case_reference.effect and not p.case_reference.source.strip():
            case_no = _find_case_no(p.case_reference, ctx)
            if case_no:
                p.case_reference.source = f"案例库 {case_no}"
                report.add(
                    HarnessFinding(
                        rule_id=rule["id"], dimension="C", action="auto_fix",
                        location="case_reference.source", replacement=p.case_reference.source,
                        message=f"案例效果缺来源，已补 {p.case_reference.source!r}",
                    )
                )
            else:
                # 案例库里查无此效果 -> block 并移除（测试用例 B-2 的说明）
                report.add(
                    HarnessFinding(
                        rule_id=rule["id"], dimension="C", action="block",
                        location="case_reference.effect", original=p.case_reference.effect,
                        message="案例效果在案例库中无对应数据，已移除",
                    )
                )
                p.case_reference.effect = ""

        # C-4 量化价值必须带来源
        for item in p.pain_quantification:
            if not item.source.strip():
                item.source = "行业痛点库"
                report.add(
                    HarnessFinding(
                        rule_id="citation_required", dimension="C", action="auto_fix",
                        location="pain_quantification", replacement=item.source,
                        message="量化价值缺来源，已补标注",
                    )
                )

    # -- D 维度 -----------------------------------------------------------
    def _apply_d_constraints(
        self, p: ProposalContent, ctx: HarnessContext, report: HarnessReport
    ) -> None:
        p.cover.title, fs = self.check_text(p.cover.title, ctx, location="cover.title")
        _extend(report, fs)

        for i, reason in enumerate(p.product_config.match_reason):
            p.product_config.match_reason[i], fs = self.check_text(
                reason, ctx, location=f"product_config.match_reason[{i}]"
            )
            _extend(report, fs)

        for i, param in enumerate(p.product_config.params):
            param.v, fs = self.check_text(param.v, ctx, location=f"product_config.params[{i}].v")
            _extend(report, fs)

        p.case_reference.effect, fs = self.check_text(
            p.case_reference.effect, ctx, location="case_reference.effect"
        )
        _extend(report, fs)
        p.case_reference.match_reason, fs = self.check_text(
            p.case_reference.match_reason, ctx, location="case_reference.match_reason"
        )
        _extend(report, fs)

        for i, item in enumerate(p.value_summary):
            p.value_summary[i], fs = self.check_text(item, ctx, location=f"value_summary[{i}]")
            _extend(report, fs)

        for i, item in enumerate(p.next_steps):
            p.next_steps[i], fs = self.check_text(item, ctx, location=f"next_steps[{i}]")
            _extend(report, fs)

    # -- E 维度 -----------------------------------------------------------
    def _apply_e_constraints(self, ctx: HarnessContext, report: HarnessReport) -> None:
        key = "custom_proposal" if ctx.complexity == "custom" else "standard_proposal"
        cfg = self.config["swarm_constraints"][key]
        if cfg.get("flag_human"):
            report.add(
                HarnessFinding(
                    rule_id="swarm_flag_human", dimension="E", action="warn",
                    location="workflow",
                    message="判定为定制方案：本方案为初稿，需售前工程师深化后交付",
                )
            )

    # -- F 维度 -----------------------------------------------------------
    def _apply_f_constraints(
        self, p: ProposalContent, ctx: HarnessContext, report: HarnessReport
    ) -> None:
        qc = self.config["quality_control"]

        if ctx.asr_wer is not None and ctx.asr_wer > qc["asr_wer_threshold"]:
            report.add(
                HarnessFinding(
                    rule_id="asr_wer_threshold", dimension="F", action="warn",
                    location="asr",
                    message=f"ASR 转写错误率 {ctx.asr_wer:.2%} 超阈值 "
                            f"{qc['asr_wer_threshold']:.0%}，建议人工复核转写",
                )
            )

        if ctx.need_profile is not None:
            completeness = ctx.need_profile.completeness()
            if completeness < qc["need_profile_completeness"]:
                report.add(
                    HarnessFinding(
                        rule_id="need_profile_completeness", dimension="F", action="warn",
                        location="need_profile",
                        message=f"需求字段完整度 {completeness:.0%} 低于 "
                                f"{qc['need_profile_completeness']:.0%}，建议销售补填",
                    )
                )
            for f in ctx.need_profile.low_confidence_fields():
                if not ctx.need_profile.is_filled(f):
                    continue
                # 填了值却没有置信度记录，不能说成"未提及"——值明明在那里
                conf = ctx.need_profile.confidence.get(f) or "未标注"
                # 只有需求理解页上展示的字段，渲染器才会标「待确认」（同一份 NEED_PAGE_FIELDS）
                where = ("方案需求页已标注待确认" if f in NEED_PAGE_FIELDS
                         else "该字段不在方案页面上展示，请销售在工作台确认")
                report.add(
                    HarnessFinding(
                        rule_id="confidence_declaration", dimension="F", action="warn",
                        location=f"need_profile.{f}",
                        message=f"字段「{f}」置信度为{conf}，{where}",
                    )
                )


# --------------------------------------------------------------------------
# 辅助
# --------------------------------------------------------------------------

# 子句分隔符。豁免只在违规命中所在的子句里生效。
_CLAUSE_DELIMS = "，,。；;！!？?\n"


def _clause_span(text: str, start: int, end: int) -> tuple[int, int]:
    """命中 [start, end) 所在子句的范围：向左、向右各走到最近的分隔符。"""
    left = max(text.rfind(d, 0, start) for d in _CLAUSE_DELIMS) + 1
    right = min(
        (i for i in (text.find(d, end) for d in _CLAUSE_DELIMS) if i != -1),
        default=len(text),
    )
    return left, right


def _match_exempt(text: str, m: re.Match, rule: dict) -> bool:
    """这一处违规命中是否被豁免：豁免词必须和它落在**同一个子句**里。

    为什么是子句而不是整段：整段豁免时，一句合规的话能给同段的违规"作保"——
    「客户预算范围在5-10万，本月签约可享8折优惠」里「预算范围」是需求描述，
    「8折优惠」是我方承诺，两者在不同子句，前者不该替后者开脱。

    为什么是子句而不是只看豁免词是否盖住命中本身：引用标注往往挂在子句末尾，
    「日均额外处理费用约 115,000 元（内容依据：行业痛点库）」里的「元」
    不在「内容依据」的字面范围内，但整个子句都是在引用痛点库数据。
    """
    exempt = rule.get("exempt_patterns", [])
    if not exempt:
        return False
    left, right = _clause_span(text, m.start(), m.end())
    clause = text[left:right]
    return any(re.search(p, clause) for p in exempt)


def _rule_by_id(rules: list[dict], rule_id: str) -> dict:
    for r in rules:
        if r["id"] == rule_id:
            return r
    return {"id": rule_id}


def _extend(report: HarnessReport, findings: Sequence[HarnessFinding]) -> None:
    for f in findings:
        report.add(f)


def _value_in_kb(value: str, unit: str, kb: str) -> bool:
    """数字是否在知识库里出现过（同值同单位，或同值±阈值表述）。"""
    escaped = re.escape(value)
    unit_alt = {
        "秒/次": r"(?:秒/次|s/次)",
        "s/次": r"(?:秒/次|s/次)",
        "次/分钟": r"次/分钟?",
        "次/分": r"次/分钟?",
    }.get(unit, re.escape(unit))
    # (?<![\d.]) 是数字左边界：没有它，0.3 会在底本的 10.3 里"找到"自己。
    # 原来第二条用的 \b 在中文里不起作用（「率99」之间没有词边界）。
    # 允许 "≤ 0.3s/次" 这类前缀符号
    if re.search(rf"[≤≥<>~约]?\s*(?<![\d.]){escaped}\s*{unit_alt}", kb):
        return True
    # 百分比/倍数常写在效果描述里，放宽到"数字出现即可"
    if unit in ("%", "％", "倍", "万") and re.search(
        rf"(?<![\d.]){escaped}\s*{re.escape(unit)}", kb
    ):
        return True
    return False


def _model_kb_text(model: str, ctx: HarnessContext) -> str:
    """推荐型号在产品库命中里的正文。先按完整标题找，再按型号代码找。

    只看这一个型号的条目，不看整个底本：SR400 的参数拿去全库里搜，
    多半能在别的型号那里"找到"相同的值。
    """
    if not model.strip():
        return ""
    hits = [h for h in ctx.product_hits if h.metadata.get("fact_usable", True)]
    for h in hits:
        if h.title.strip() == model.strip():
            return h.content
    code = model.split()[0]
    for h in hits:
        hit_code = str(h.metadata.get("model") or "") or (h.title.split() or [""])[0]
        if hit_code == code:
            return h.content
    return ""


# 核对参数前抹掉的排版噪声：空白、markdown 加粗/代码标记
_PARAM_NOISE_RE = re.compile(r"[\s*`]")


def _param_in_kb(param: Any, model_kb: str) -> bool:
    """参数名和参数值是否出现在该型号产品库条目的**同一行**。

    只查值不够：「隔箱识读=支持」的「支持」在哪个条目里都找得到；
    名和值在同一行，才说明这个值确实是这个参数的值。
    数字两侧加边界，免得 3s 在 0.3s 里"找到"自己。
    """
    k = _PARAM_NOISE_RE.sub("", param.k)
    v = _PARAM_NOISE_RE.sub("", param.v)
    if not k or not v:
        return False
    v_re = re.compile(
        (r"(?<![\d.])" if v[0].isdigit() else "")
        + re.escape(v)
        + (r"(?!\d)" if v[-1].isdigit() else "")
    )
    for line in model_kb.splitlines():
        flat = _PARAM_NOISE_RE.sub("", line)
        if k in flat and v_re.search(flat):
            return True
    return False


def _find_case_no(case_ref: Any, ctx: HarnessContext) -> str:
    """从案例命中里找出与该效果描述对应的案例编号。"""
    m = re.search(r"(CASE-\d{4}-\d{3})", f"{case_ref.case} {case_ref.source}")
    if m:
        return m.group(1)
    effect_nums = set(re.findall(r"\d+(?:\.\d+)?", case_ref.effect or ""))
    if not effect_nums:
        return ""
    for hit in ctx.case_hits:
        hit_nums = set(re.findall(r"\d+(?:\.\d+)?", hit.content))
        if effect_nums & hit_nums:
            return str(hit.metadata.get("case_no", "")) or ""
    return ""


def _default_title(ctx: HarnessContext) -> str:
    if ctx.need_profile is None:
        return "智能标签识别方案"
    industry = ctx.need_profile.industry.value
    scenario = ctx.need_profile.scenario.value
    industry = "" if industry == "unknown" else industry
    scenario = "" if scenario == "unknown" else scenario
    return f"{industry}{scenario}方案".strip() or "智能标签识别方案"
