"""LangGraph State 定义（spec 第 4 章）。

与 spec 的差异（补齐，不改语义）：
  - 增加 rewritten_queries：spec 第 5.3 章有 Query 改写 Node，但 State 里漏了字段
  - 增加 pain_hits 的兄弟字段 route / eval_report / timings，均为下游节点实际所需
  - need_profile 用 NeedProfile 而非 dict，保持结构化契约一路到底
"""

from __future__ import annotations

from typing import Any, Literal, Optional, TypedDict

from ..models.schemas import (
    CallTranscript,
    EvalReport,
    NeedProfile,
    ProposalContent,
    RetrievalHit,
    RewrittenQueries,
)


class CallAnalysisState(TypedDict, total=False):
    # ---- 输入 ----
    audio_path: str
    transcript_text: str            # 已有转写时直接给（测试数据即此形态）
    document_path: str              # 转写稿文档（PDF/Word/PPT/Excel），见 document_loader
    questionnaire_text: str         # 问卷通道（F-02）
    prior_profiles: list[NeedProfile]   # 同客户历史轮次（F-09）
    profile_override: Optional[NeedProfile]
    """销售在工作台上手工修正的画像（F-21）。覆盖语义，见 need_merger.apply_override。"""
    customer_name: str
    sales_name: str
    proposal_id: str
    ppt_template: str          # 本次使用的 PPT 模板（空=用全局配置/内置版式）
    use_llm: bool

    # ---- ASR ----
    transcript: Optional[CallTranscript]
    segments: Optional[list[dict]]
    asr_wer: Optional[float]
    asr_corrections: Optional[list[dict]]

    # ---- 需求提取 / 合并 ----
    need_profile: Optional[NeedProfile]
    merge_report: Optional[dict]
    override_fields: Optional[list[str]]   # 实际被销售修正覆盖的字段（F-21 留痕）

    # ---- 路由 ----
    proposal_complexity: Literal["standard", "custom"]
    route: Optional[dict]

    # ---- Query 改写 ----
    rewritten_queries: Optional[RewrittenQueries]

    # ---- 检索 ----
    product_hits: Optional[list[RetrievalHit]]
    case_hits: Optional[list[RetrievalHit]]
    pain_hits: Optional[list[RetrievalHit]]
    difficulty_hits: Optional[list[RetrievalHit]]

    style_hits: Optional[list[RetrievalHit]]
    """以往优秀方案的写法参考（style_kb）。**与上面三个不是一类**。

    上面三个是事实素材，会进 HarnessContext 当编造检测的比对底本；
    这个只进 LLM 润色的"怎么写"层，**不进 node_harness 的 ctx**。
    原因见 kb_manager.STYLE_KB 与 validator.HarnessContext.kb_text 的注释。"""

    # ---- 方案 ----
    proposal: Optional[ProposalContent]
    ppt_path: Optional[str]
    render_report: Optional[dict]

    # ---- Harness / 评测 ----
    harness_report: Optional[dict]
    harness_feedback: Optional[list[dict]]
    """本轮校验在表达层发现的违规（location/原文/规则/原因），交给 revise 节点。"""
    rewrite_pending: bool
    """为真时 harness 之后走 revise 而不是 render（反馈回路的条件边看这个）。"""
    rewrite_attempts: int
    revision_log: Optional[list[dict]]
    """每次重写的留痕：改了哪几段、改前改后、是规则还是语义复核发现的。"""
    eval_report: Optional[EvalReport]
    judge_report: Optional[dict]

    # ---- 运行信息 ----
    degraded: list[dict]
    """本次生成中发生的降级（组件、原因），见 observability/degradation.py。"""
    warnings: list[str]
    timings: dict[str, float]
    trace: list[dict[str, Any]]
    final_error: Optional[str]
