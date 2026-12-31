"""LangGraph StateGraph 编排（spec 2.2 架构图）。

    ASR转写 → 需求提取 → 多通道合并 → 意图路由 → Query改写
              → 产品检索 ┐
              → 案例检索 ├→ 方案组装 → Harness校验 → PPT渲染 → 评测
              → 痛点检索 ┘

三路检索用 LangGraph 的并行分支（同层 fan-out / fan-in）。
LangGraph 不可用时自动退回顺序执行的等价实现——业务逻辑写在独立函数里，
图只负责编排，所以两条路径共用同一套节点代码，不会出现"图能跑、降级跑不通"。
"""

from __future__ import annotations

import logging
import time
from typing import Any, Optional

from ..agents.asr_agent import ASRAgent
from ..agents.intent_router import IntentRouter
from ..agents.need_extractor import NeedExtractor
from ..agents.need_merger import NeedMerger, apply_override
from ..agents.ppt_renderer import PPTRenderer
from ..agents.proposal_assembler import ProposalAssembler
from ..agents.query_rewriter import QueryRewriter
from ..agents.retrievers import KnowledgeBase
from ..core.config import Settings, get_settings
from ..core.context_builder import chunk_transcript
from ..eval.judges import AIJudge
from ..eval.ppt_eval import PPTEvaluator
from ..core.llm import LLMClient
from ..harness.fields import expression_items, is_expression_location
from ..harness.semantic_guard import SemanticGuard
from ..harness.validator import HarnessContext, HarnessValidator
from ..models.schemas import NeedProfile
from ..observability import degradation
from ..observability.langfuse_tracer import Tracer
from .state import CallAnalysisState

logger = logging.getLogger(__name__)


class CallAnalysisWorkflow:
    """通话分析 → 方案 PPT 的完整流水线。"""

    def __init__(self, settings: Optional[Settings] = None) -> None:
        self.settings = settings or get_settings()
        self.asr = ASRAgent(self.settings)
        self.extractor = NeedExtractor(self.settings)
        self.merger = NeedMerger()
        self.router = IntentRouter()
        self.rewriter = QueryRewriter(self.settings)
        self.kb = KnowledgeBase(self.settings)
        self.assembler = ProposalAssembler(self.settings)
        self.validator = HarnessValidator()
        self.guard = self._build_guard()
        self.renderer = PPTRenderer(self.settings)
        self.evaluator = PPTEvaluator(
            review_threshold=self.validator.config["quality_control"]["ppteval_review_threshold"]
        )
        self.judge = AIJudge()
        self._graph = None
        self._active_tracer: Optional[Tracer] = None

    def _build_guard(self) -> Optional[SemanticGuard]:
        """语义复核用的模型：HARNESS_GUARD_MODEL，没配就用主模型。离线模式下不启用。"""
        cfg = self.validator.config.get("semantic_guard") or {}
        if not cfg.get("enabled", False) or self.settings.llm_provider == "offline":
            return None
        model = self.settings.harness_guard_model or self.settings.llm_model
        llm = LLMClient(self.settings.model_copy(update={"llm_model": model}))
        return SemanticGuard(llm, self.validator.config) if llm.available else None

    # ==================================================================
    # 节点
    #
    # 每个节点**只返回自己改动的键**，不返回整个 state。
    # 三路检索是并行分支，若各自回传整个 state，LangGraph 会看到多个分支
    # 同时写 audio_path 等无关键，直接报 InvalidUpdateError。
    # ==================================================================
    def node_asr(self, state: CallAnalysisState) -> dict:
        transcript = self.asr.transcribe(
            audio_path=state.get("audio_path", ""),
            transcript_text=state.get("transcript_text", ""),
            document_path=state.get("document_path", ""),
        )
        return {
            "transcript": transcript,
            "segments": [s.model_dump() for s in transcript.segments],
            "asr_corrections": transcript.corrections,
        }

    def node_extract(self, state: CallAnalysisState) -> dict:
        transcript = state["transcript"]
        use_llm = state.get("use_llm", True)
        out: dict = {}

        # 超长转写先分块摘要再提取（Harness A 维度）
        max_chars = self.validator.config["context_window"]["max_transcript_chars"]
        chunked = chunk_transcript(transcript, max_chars=max_chars)
        if chunked.compression_ratio > 0:
            out["warnings"] = list(state.get("warnings") or []) + [
                f"转写超长（{chunked.original_chars} 字），已分块摘要，压缩 "
                f"{chunked.compression_ratio:.0%}"
            ]
            source_text = chunked.to_text()
        else:
            source_text = transcript

        profiles: list[NeedProfile] = list(state.get("prior_profiles") or [])
        labels = [f"历史第{i + 1}轮" for i in range(len(profiles))]

        profiles.append(self.extractor.extract(source_text, use_llm=use_llm))
        labels.append("本次通话")

        # 问卷通道（F-02）
        if state.get("questionnaire_text"):
            profiles.append(
                self.extractor.extract(
                    state["questionnaire_text"], use_llm=use_llm, channel="客户问卷"
                )
            )
            labels.append("客户问卷")

        if len(profiles) == 1:
            profile = profiles[0]
        else:
            merged = self.merger.merge(profiles, labels=labels)
            profile = merged.profile
            out["merge_report"] = merged.to_dict()

        # F-21：销售在工作台上改过的画像是最终裁决，覆盖在自动提取结果之上。
        # 注意不能把它塞进 profiles 走 merge——自动提取排在后面，
        # "同置信度取最新"会把销售改的值又覆盖回去（这正是之前的 bug）。
        override = state.get("profile_override")
        if override is not None:
            profile, changed = apply_override(profile, override)
            out["override_fields"] = changed
            if changed:
                out["warnings"] = list(out.get("warnings") or state.get("warnings") or []) + [
                    "已采用销售修正的需求画像字段：" + "、".join(changed)
                ]

        out["need_profile"] = profile
        return out

    def node_route(self, state: CallAnalysisState) -> dict:
        transcript = state.get("transcript")
        raw = transcript.full_text if transcript else state.get("transcript_text", "")
        decision = self.router.route(state["need_profile"], raw)
        out: dict = {
            "proposal_complexity": decision.complexity,
            "route": decision.to_dict(),
        }
        if decision.flag_human:
            out["warnings"] = list(state.get("warnings") or []) + [
                "判定为定制方案（" + "、".join(decision.reasons) + "），需售前工程师深化"
            ]
        return out

    def node_rewrite(self, state: CallAnalysisState) -> dict:
        transcript = state.get("transcript")
        raw = transcript.full_text if transcript else state.get("transcript_text", "")
        return {"rewritten_queries": self.rewriter.rewrite(state["need_profile"], raw)}

    def node_retrieve_product(self, state: CallAnalysisState) -> dict:
        q = state["rewritten_queries"]
        return {
            "product_hits": self.kb.search_products(
                q.product_query, profile=state["need_profile"],
                subqueries=q.product_subqueries,
                rerank_question=q.rerank_questions.get("product", ""),
                guide_text=q.guide_text,
            )
        }

    def node_retrieve_case(self, state: CallAnalysisState) -> dict:
        q = state["rewritten_queries"]
        return {"case_hits": self.kb.search_cases(
            q.case_query, profile=state["need_profile"],
            rerank_question=q.rerank_questions.get("case", ""),
        )}

    def node_retrieve_pain(self, state: CallAnalysisState) -> dict:
        q = state["rewritten_queries"]
        # 量化痛点与定性难点同一个库、同一条 query，分两次取：
        # 前者进「量化价值」，后者单独成页，互不占名额
        return {
            "pain_hits": self.kb.search_pains(
                q.pain_query, profile=state["need_profile"],
                rerank_question=q.rerank_questions.get("pain", ""),
            ),
            "difficulty_hits": self.kb.search_difficulties(
                q.pain_query, profile=state["need_profile"]),
        }

    def node_retrieve_style(self, state: CallAnalysisState) -> dict:
        """检索以往方案的写法参考。第四路并行，但**不是第四个事实来源**。

        单独成节点而不是塞进 node_assemble：它是一次真实检索，trace 里要能
        单独看到耗时和命中来源；摆在这里也让"三路事实 + 一路写法"的分工
        在图上一眼可见。命中在 node_harness 里被刻意不传给 HarnessContext。
        """
        q = state["rewritten_queries"]
        # 用产品 query 而不是把三条拼起来：要找的是"同类客户的方案怎么写"，
        # 产品 query 里已经带了行业和场景词，是四条里最贴这个目标的。
        return {"style_hits": self.kb.search_styles(q.product_query)}

    def node_assemble(self, state: CallAnalysisState) -> dict:
        return {
            "proposal": self.assembler.assemble(
                profile=state["need_profile"],
                product_hits=state.get("product_hits") or [],
                case_hits=state.get("case_hits") or [],
                pain_hits=state.get("pain_hits") or [],
                difficulty_hits=state.get("difficulty_hits") or [],
                style_hits=state.get("style_hits") or [],
                customer_name=state.get("customer_name", ""),
                sales_name=state.get("sales_name", ""),
                proposal_id=state.get("proposal_id", ""),
                use_llm=state.get("use_llm", True),
            )
        }

    def node_harness(self, state: CallAnalysisState) -> dict:
        ctx = HarnessContext(
            product_hits=state.get("product_hits") or [],
            case_hits=state.get("case_hits") or [],
            pain_hits=state.get("pain_hits") or [],
            # style_hits 刻意不传：HarnessContext 的每个字段都会被当成可信
            # 事实用，话术库是写法样本不是事实来源。详见 kb_text() 的注释。
            customer_whitelist=self.kb.customer_whitelist(),
            known_models=self.kb.known_models(),
            need_profile=state["need_profile"],
            complexity=state.get("proposal_complexity", "standard"),
            asr_wer=state.get("asr_wer"),
            customer_name=state.get("customer_name", ""),
            sales_name=state.get("sales_name", ""),
        )
        use_llm = state.get("use_llm", True)
        guard = getattr(self, "guard", None) if use_llm else None
        if guard is not None:
            checked, report = self.validator.validate_proposal(state["proposal"], ctx, guard=guard)
        else:
            checked, report = self.validator.validate_proposal(state["proposal"], ctx)

        # 表达层的违规（规则或语义复核发现的）进反馈回路；事实字段不在此列——它们本来就不归 LLM 写
        feedback = [
            {"location": f.location, "original": f.original, "rule_id": f.rule_id,
             "message": f.message, "detector": f.detector}
            for f in report.findings
            if f.dimension == "D" and f.action == "block" and is_expression_location(f.location)
        ]
        loop_cfg = getattr(self.validator, "config", {}).get("feedback_loop") or {}
        assembler = getattr(self, "assembler", None)
        if (feedback and use_llm and assembler is not None and assembler.llm.available
                and state.get("rewrite_attempts", 0) < int(loop_cfg.get("max_rewrites", 0))):
            # 这一轮只是中间态：proposal 保持 LLM 原稿交给 revise，兜底替换和告警都不落
            return {"harness_feedback": feedback, "rewrite_pending": True,
                    "harness_report": report.model_dump()}

        warnings = list(state.get("warnings") or [])
        log = state.get("revision_log") or []
        if log:
            fixed = sum(1 for e in log for it in e["items"] if it["after"] and it["after"] != it["before"])
            warnings.append(f"Harness 发现表达层问题，已让模型按反馈重写 {fixed} 段；"
                            f"重写后仍不合规的 {len(feedback)} 段已替换为兜底话术")
        warnings += [f.message for f in report.findings if f.action in ("block", "warn")]
        return {
            "proposal": checked,
            "harness_report": report.model_dump(),
            "harness_feedback": feedback,
            "rewrite_pending": False,
            "warnings": warnings,
        }

    def node_revise(self, state: CallAnalysisState) -> dict:
        """Harness 反馈回路：把校验发现的问题交给 LLM，只重写被点名的段落。"""
        attempt = state.get("rewrite_attempts", 0) + 1
        feedback = state.get("harness_feedback") or []
        error = None
        try:
            revised = self.assembler.revise(
                state["proposal"], feedback,
                profile=state["need_profile"],
                product_hits=state.get("product_hits") or [],
                case_hits=state.get("case_hits") or [],
                pain_hits=state.get("pain_hits") or [],
            )
        except Exception as exc:  # noqa: BLE001 —— 重写失败就带着原稿回 Harness，由它落兜底话术
            logger.warning("Harness 反馈重写失败：%s", exc)
            degradation.record("rewrite", degradation.reason_of(exc), str(exc))
            revised, error = state["proposal"], f"{type(exc).__name__}: {exc}"
        after = expression_items(revised)
        log = list(state.get("revision_log") or [])
        log.append({
            "attempt": attempt, "error": error,
            "items": [{"location": f["location"], "rule_id": f["rule_id"],
                       "detector": f["detector"], "before": f["original"],
                       "after": after.get(f["location"], "")} for f in feedback],
        })
        return {"proposal": revised, "rewrite_attempts": attempt,
                "revision_log": log, "rewrite_pending": False}

    def node_render(self, state: CallAnalysisState) -> dict:
        # 模板按**请求**给，不是只读全局配置——工作台上销售可以逐次换模板，
        # 而 renderer 是进程内复用的单例，不能为了换模板重建整条流水线
        result = self.renderer.render(
            state["proposal"], template=state.get("ppt_template") or None
        )
        return {
            "ppt_path": str(result.ppt_path),
            "render_report": result.to_dict(),
            "_render_result": result,
        }

    def node_eval(self, state: CallAnalysisState) -> dict:
        report = self.evaluator.evaluate(
            state["proposal"],
            render_result=state.get("_render_result"),  # type: ignore[arg-type]
            product_hits=state.get("product_hits") or [],
            case_hits=state.get("case_hits") or [],
        )
        warnings = list(state.get("warnings") or [])
        if report.action == "review":
            warnings.append(
                f"PPTEval 总分 {report.total} 低于 {self.evaluator.review_threshold}，需人工复核"
            )

        from ..models.schemas import HarnessReport

        harness = state.get("harness_report")
        judge = self.judge.judge(
            state["proposal"],
            profile=state["need_profile"],
            harness_report=HarnessReport.model_validate(harness) if harness else None,
            product_hits=state.get("product_hits") or [],
            case_hits=state.get("case_hits") or [],
            use_llm=state.get("use_llm", True),
        )
        return {
            "eval_report": report,
            "judge_report": judge.to_dict(),
            "warnings": warnings,
        }

    # ==================================================================
    # 编排
    # ==================================================================
    NODE_SEQUENCE = (
        ("asr", "node_asr"),
        ("need_extract", "node_extract"),
        ("intent_route", "node_route"),
        ("query_rewrite", "node_rewrite"),
        ("retrieve_product", "node_retrieve_product"),
        ("retrieve_case", "node_retrieve_case"),
        ("retrieve_pain", "node_retrieve_pain"),
        ("retrieve_style", "node_retrieve_style"),
        ("assemble", "node_assemble"),
        ("harness", "node_harness"),
        ("render", "node_render"),
        ("evaluate", "node_eval"),
    )
    # 只在 Harness 发现表达层违规时才走的节点，不在线性顺序里
    REVISE_NODE = ("revise", "node_revise")

    def _traced(self, span_name: str, fn):
        """把节点函数包一层 span。

        必须包在**节点内部**而不是 stream 循环里：LangGraph 的 stream 只在
        节点跑完后才吐 update，那时再开 span 只能记到 0ms，
        而并行分支的真实耗时正是这里最该看的东西。
        """

        def wrapped(state: CallAnalysisState) -> dict:
            tracer = self._active_tracer
            if tracer is None:
                return fn(state)
            with tracer.span(span_name) as rec:
                update = fn(state) or {}
                rec.metadata.update(_span_meta(span_name, update))
                return update

        wrapped.__name__ = span_name
        return wrapped

    def build_graph(self):
        """构建 LangGraph StateGraph。三路检索并行。"""
        if self._graph is not None:
            return self._graph
        from langgraph.graph import END, START, StateGraph

        g = StateGraph(CallAnalysisState)
        for span_name, method in (*self.NODE_SEQUENCE, self.REVISE_NODE):
            g.add_node(span_name, self._traced(span_name, getattr(self, method)))

        g.add_edge(START, "asr")
        g.add_edge("asr", "need_extract")
        g.add_edge("need_extract", "intent_route")
        g.add_edge("intent_route", "query_rewrite")
        # fan-out：并行检索。前三路是事实素材，第四路是写法参考——
        # 它同样只依赖改写后的 query，没有理由串行等。
        for n in ("retrieve_product", "retrieve_case", "retrieve_pain",
                  "retrieve_style"):
            g.add_edge("query_rewrite", n)
            g.add_edge(n, "assemble")   # fan-in
        g.add_edge("assemble", "harness")
        # 反馈回路：校验发现表达层违规 → 把问题交给 LLM 重写 → 回到 Harness 完整再校验一遍。
        # 次数上限在 constraints.yaml 的 feedback_loop.max_rewrites，用完仍不合规才落兜底话术。
        g.add_conditional_edges(
            "harness",
            lambda s: "revise" if s.get("rewrite_pending") else "render",
            {"revise": "revise", "render": "render"},
        )
        g.add_edge("revise", "harness")
        g.add_edge("render", "evaluate")
        g.add_edge("evaluate", END)

        self._graph = g.compile()
        return self._graph

    # ------------------------------------------------------------------
    def run(
        self,
        state: CallAnalysisState,
        *,
        use_graph: bool = True,
        tracer: Optional[Tracer] = None,
    ) -> CallAnalysisState:
        """执行全流程。use_graph=False 或 langgraph 不可用时走顺序等价实现。"""
        tracer = tracer or Tracer(self.settings)
        self._active_tracer = tracer
        state.setdefault("warnings", [])
        state.setdefault("use_llm", True)
        started = time.time()

        with degradation.collect() as degraded:
            state = self._execute(state, tracer, use_graph)
        # 降级清单随方案返回：不能让"欠费后全退回规则"这种事悄悄发生
        state["degraded"] = list(degraded)
        if degraded:
            state["warnings"] = list(state.get("warnings") or []) + [degradation.summarize(degraded)]

        state["trace"] = tracer.to_list()
        state["timings"] = tracer.timings()
        state["timings"]["total"] = round((time.time() - started) * 1000, 1)
        tracer.flush()
        return state

    def _execute(
        self, state: CallAnalysisState, tracer: Tracer, use_graph: bool
    ) -> CallAnalysisState:
        try:
            self.kb.ensure_loaded()
            if use_graph:
                try:
                    graph = self.build_graph()
                except ImportError as exc:
                    logger.info("langgraph 不可用，走顺序执行：%s", exc)
                    use_graph = False

            if use_graph:
                # span 已在节点内部记录（见 _traced），这里只负责汇总 state
                result: dict[str, Any] = dict(state)
                for chunk in self._graph.stream(state, stream_mode="updates"):
                    for _node_name, update in chunk.items():
                        result.update(update or {})
                state = result  # type: ignore[assignment]
            else:
                def step(span_name: str, method: str) -> None:
                    with tracer.span(span_name) as rec:
                        update = getattr(self, method)(state) or {}
                        state.update(update)  # type: ignore[typeddict-item]
                        rec.metadata.update(_span_meta(span_name, update))

                for span_name, method in self.NODE_SEQUENCE:
                    step(span_name, method)
                    # 与图上的条件边等价：harness → revise → harness，直到不再需要重写
                    while span_name == "harness" and state.get("rewrite_pending"):
                        step(*self.REVISE_NODE)
                        step("harness", "node_harness")
        except Exception as exc:  # noqa: BLE001
            logger.exception("工作流执行失败")
            state["final_error"] = f"{type(exc).__name__}: {exc}"
        return state


def _span_meta(node: str, payload: Any) -> dict[str, Any]:
    """给 trace 记摘要而不是整个 state——整个 state 太大且含长文本。"""
    if not isinstance(payload, dict):
        return {}
    meta: dict[str, Any] = {}
    if "transcript" in payload and payload["transcript"] is not None:
        t = payload["transcript"]
        meta["segments"] = len(t.segments)
        meta["corrections"] = len(t.corrections)
    if payload.get("need_profile") is not None:
        p = payload["need_profile"]
        meta["industry"] = p.industry.value
        meta["scenario"] = p.scenario.value
        meta["completeness"] = round(p.completeness(), 2)
    if payload.get("rewritten_queries") is not None:
        meta["applied_rules"] = payload["rewritten_queries"].applied_rules
    for key in ("product_hits", "case_hits", "pain_hits", "difficulty_hits", "style_hits"):
        if payload.get(key) is not None:
            meta[key] = [h.source for h in payload[key]]
    if payload.get("harness_report"):
        r = payload["harness_report"]
        meta["blocked"] = r.get("blocked")
        meta["auto_fixed"] = r.get("auto_fixed")
        meta["semantic_blocked"] = sum(
            1 for f in r.get("findings", [])
            if f.get("detector") == "semantic" and f.get("action") == "block")
    if "rewrite_pending" in payload:
        meta["rewrite_pending"] = payload["rewrite_pending"]
    if payload.get("rewrite_attempts"):
        meta["rewrite_attempts"] = payload["rewrite_attempts"]
    if payload.get("render_report"):
        meta["slides"] = payload["render_report"].get("slide_count")
        meta["design_issues"] = len(payload["render_report"].get("design_issues", []))
    if payload.get("eval_report") is not None:
        e = payload["eval_report"]
        meta["eval_total"] = e.total
        meta["eval_action"] = e.action
    return meta


def run_pipeline(
    *,
    transcript_text: str = "",
    audio_path: str = "",
    document_path: str = "",
    questionnaire_text: str = "",
    ppt_template: str = "",
    customer_name: str = "",
    sales_name: str = "",
    proposal_id: str = "",
    use_llm: bool = True,
    prior_profiles: Optional[list[NeedProfile]] = None,
    profile_override: Optional[NeedProfile] = None,
    settings: Optional[Settings] = None,
    use_graph: bool = True,
) -> CallAnalysisState:
    """便捷入口。"""
    wf = CallAnalysisWorkflow(settings)
    state: CallAnalysisState = {
        "transcript_text": transcript_text,
        "audio_path": audio_path,
        "document_path": document_path,
        "questionnaire_text": questionnaire_text,
        "customer_name": customer_name,
        "sales_name": sales_name,
        "proposal_id": proposal_id,
        "ppt_template": ppt_template,
        "use_llm": use_llm,
        "prior_profiles": prior_profiles or [],
        "profile_override": profile_override,
    }
    return wf.run(state, use_graph=use_graph)
