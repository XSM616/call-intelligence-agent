"""检索层评测 + 生成层忠实度（验收 9 / F-31）。

两件事，判据来源刻意不同：

  检索   —— 对所选数据集的相关性标注算 Hit@1 / MRR / Recall@k /
            Precision@k，外加「负向拒绝」。纯确定性、不调 LLM：检索指标是用来
            做前后对比的，裁判自己会抖就没法比。
  忠实度 —— LLM 润色的表达层文字（适配理由 / 案例对标理由 / 价值总结）能不能被
            检索到的知识支撑。算法与 Ragas 的 Faithfulness 一致：先拆原子陈述，
            再逐条做 NLI 判定，得分 = 被支撑的陈述数 / 陈述总数。
            没有 LLM 就跳过——不拿启发式分冒充模型分。

为什么不直接 pip install ragas：它会带进 datasets + langchain 一整串依赖，
而这里真正要用的只有 Faithfulness 一个指标、两次 LLM 调用。与项目
"够用就自己做"的取舍一致（JWT、Prometheus 也是这么处理的）。
数字类事实不交给 LLM 裁判：Harness D 维度已经按知识库确定性地核对过了。

检索分两个层级评：

  pipeline  —— KnowledgeBase.search_*，即线上真正用的结果（含选型速查加权、
               同行业加权、痛点行业隔离等业务规则）。
  retriever —— HybridRetriever.search，只看 BM25 + 向量 + RRF + 重排本身。
               重排、多查询这类改动首先体现在这一层；业务规则会把它们的
               差异抹平一部分，所以两层都要看。

用法：
    python -m src.eval.rag_eval                     # 两个层级，gold 画像
    python -m src.eval.rag_eval --dataset test      # 扩展集的 100 条测试通话
    python -m src.eval.rag_eval --profile extracted # 用规则提取的画像（端到端口径）
    python -m src.eval.rag_eval --faithfulness 3    # 另跑 3 条样本的忠实度（需 LLM）
    python -m src.eval.rag_eval --faithfulness 3 --judge-model qwen-plus  # 裁判换一个模型
    python -m src.eval.rag_eval --ablation          # 消融：重排 / 多查询 / 重排问句各组对比
    python -m src.eval.rag_eval --json out.json     # 结果落盘，便于前后对比
"""

from __future__ import annotations

import argparse
import json
import logging
import re
import sys
from dataclasses import dataclass, field
from pathlib import Path
from statistics import mean
from typing import Any, Optional, Sequence

import yaml

from ..agents.asr_agent import ASRAgent
from ..agents.need_extractor import NeedExtractor
from ..agents.query_rewriter import QueryRewriter
from ..agents.retrievers import KnowledgeBase
from ..core.config import Settings, get_settings
from ..core.kb_manager import CASE_KB, PAIN_KB, PRODUCT_KB
from ..core.llm import LLMClient, get_llm
from ..harness.validator import HarnessContext
from ..models.schemas import NeedProfile, ProposalContent, RetrievalHit, RewrittenQueries
from .need_eval import DATASETS, load_gold, sample_transcript

GOLD_PATH = Path(__file__).with_name("retrieval_gold.yaml")

KBS = ("product", "case", "pain")
KB_LABELS = {"product": "产品", "case": "案例", "pain": "痛点"}
_COLLECTION = {"product": PRODUCT_KB, "case": CASE_KB, "pain": PAIN_KB}
LEVELS = ("pipeline", "retriever")

_PAIN_NO_RE = re.compile(r"痛点\s*(E?\d+)")


# --------------------------------------------------------------------------
# 标注
# --------------------------------------------------------------------------

def load_retrieval_gold(path: Optional[Path] = None) -> dict[str, dict[str, list[str]]]:
    """{sample_id: {"product": [...], "case": [...], "pain": [...]}}，保持文件顺序。"""
    raw = yaml.safe_load((path or GOLD_PATH).read_text(encoding="utf-8")) or {}
    out: dict[str, dict[str, list[str]]] = {}
    for sid, entry in (raw.get("samples") or {}).items():
        out[str(sid)] = {kb: [str(x) for x in (entry.get(kb) or [])] for kb in KBS}
    return out


def _evaluation_inputs(settings: Settings, dataset: str, gold_path: Optional[Path] = None) -> tuple[dict, dict]:
    samples = {row["sample_id"]: row for row in load_gold(settings, dataset=dataset)}
    if dataset == "legacy" or gold_path is not None:
        labels = load_retrieval_gold(gold_path)
    else:
        labels = {sid: row["gold_retrieval"] for sid, row in samples.items()}
    return samples, labels


def profile_from_gold(gold: dict) -> NeedProfile:
    """把评测集里的 gold 画像转成 NeedProfile。

    只做最小归一：「未提及」→ 空。码制保持标注原样（如 "Code128+QR"），
    不替它拆分——评的是检索，画像越贴近标注越能隔离掉提取误差。
    """

    def _opt(v: Any) -> Optional[str]:
        s = str(v).strip() if v is not None else ""
        return None if s in ("", "未提及") else s

    def _list(v: Any) -> list[str]:
        items = v if isinstance(v, list) else [v]
        return [s for s in (_opt(x) for x in items) if s]

    return NeedProfile(
        industry=_opt(gold.get("industry")) or "unknown",
        scenario=_opt(gold.get("scenario")) or "unknown",
        barcode_types=_list(gold.get("barcode_types")),
        daily_volume=_opt(gold.get("daily_volume")),
        budget_range=_opt(gold.get("budget_range")),
        decision_roles=_list(gold.get("decision_roles")),
        concerns=_list(gold.get("concerns")),
        competitors=_list(gold.get("competitors")),
        purchase_stage=_opt(gold.get("purchase_stage")) or "unknown",
    )


# --------------------------------------------------------------------------
# 指标（纯函数，单测直接测这一层）
# --------------------------------------------------------------------------

def hit_id(kb: str, hit: RetrievalHit) -> Optional[str]:
    """命中 → 标注里用的编号。认不出的返回 None（仍占一个名次）。"""
    md = hit.metadata
    if kb == "product":
        # 概览 / 选型速查 / 功能说明不是可引用素材，不对应任何标注
        return str(md.get("model")) if md.get("is_model") else None
    if kb == "case":
        return str(md.get("case_no") or "") or None
    m = _PAIN_NO_RE.search(str(md.get("pain_id", "")))
    return f"痛点{m.group(1)}" if m else None


def ranked_ids(kb: str, hits: Sequence[RetrievalHit]) -> list[Optional[str]]:
    """同一编号只保留第一次出现；None 保留——它们真实地占着名次。"""
    seen: set[str] = set()
    out: list[Optional[str]] = []
    for h in hits:
        i = hit_id(kb, h)
        if i is not None:
            if i in seen:
                continue
            seen.add(i)
        out.append(i)
    return out


def hit_at_1(ranked: Sequence[Optional[str]], relevant: set[str]) -> float:
    return 1.0 if ranked and ranked[0] in relevant else 0.0


def reciprocal_rank(ranked: Sequence[Optional[str]], relevant: set[str]) -> float:
    for i, x in enumerate(ranked):
        if x in relevant:
            return 1.0 / (i + 1)
    return 0.0


def recall_at_k(ranked: Sequence[Optional[str]], relevant: set[str], k: int) -> float:
    """分母取 min(k, |相关|)。

    相关项比 k 多时，满分就是把前 k 位全占满——否则 E04 这种有 6 条相关痛点的
    样本，top-5 做到完美也只有 0.83，指标会把"数据多"误报成"检索差"。
    """
    if not relevant:
        raise ValueError("标注为空的样本走负向拒绝，不算召回")
    got = len({x for x in ranked[:k] if x in relevant})
    return got / min(k, len(relevant))


def precision_at_k(ranked: Sequence[Optional[str]], relevant: set[str], k: int) -> Optional[float]:
    """分母是**实际返回的条数**，不是 k。

    痛点检索按设计会少返回（行业隔离后宁缺毋滥），把"少返回"算成错误
    就是在奖励凑数。一条都没返回时无定义。
    """
    top = list(ranked[:k])
    if not top:
        return None
    return sum(1 for x in top if x in relevant) / len(top)


@dataclass
class KBScore:
    ranked: list[Optional[str]]
    relevant: list[str]
    hit1: Optional[float] = None
    rr: Optional[float] = None
    recall: Optional[float] = None
    precision: Optional[float] = None
    rejected: Optional[bool] = None
    """只在标注为空时有值：一条都没返回 = 正确拒绝。"""

    @property
    def is_negative(self) -> bool:
        return not self.relevant

    def to_dict(self) -> dict:
        return {
            "ranked": self.ranked, "relevant": self.relevant,
            "hit@1": self.hit1, "rr": self.rr, "recall": self.recall,
            "precision": self.precision, "rejected": self.rejected,
        }


def score_ranking(ranked: Sequence[Optional[str]], relevant: Sequence[str], k: int) -> KBScore:
    rel = set(relevant)
    s = KBScore(ranked=list(ranked), relevant=list(relevant))
    if not rel:
        # 看的是"返回了几条"而不是"返回的认不认得出"——认不出的命中也是塞进方案的东西
        s.rejected = len(ranked[:k]) == 0
        return s
    s.hit1 = hit_at_1(ranked, rel)
    s.rr = reciprocal_rank(ranked, rel)
    s.recall = recall_at_k(ranked, rel, k)
    s.precision = precision_at_k(ranked, rel, k)
    return s


# --------------------------------------------------------------------------
# 检索评测
# --------------------------------------------------------------------------

@dataclass
class LevelResult:
    level: str
    k: int
    per_sample: dict[str, dict[str, KBScore]] = field(default_factory=dict)

    def summary(self) -> dict[str, dict[str, Any]]:
        out: dict[str, dict[str, Any]] = {}
        for kb in KBS:
            scores = [s[kb] for s in self.per_sample.values() if kb in s]
            pos = [x for x in scores if not x.is_negative]
            neg = [x for x in scores if x.is_negative]
            prec = [x.precision for x in pos if x.precision is not None]
            out[kb] = {
                "n": len(pos),
                "hit@1": _mean(x.hit1 for x in pos),
                "mrr": _mean(x.rr for x in pos),
                f"recall@{self.k}": _mean(x.recall for x in pos),
                f"precision@{self.k}": _mean(prec),
                "negatives": len(neg),
                # 原始检索器没有"拒绝"这个动作（它只排序不过滤），这一项只对 pipeline 有意义
                "rejection": (_mean(1.0 if x.rejected else 0.0 for x in neg)
                              if neg and self.level == "pipeline" else None),
            }
        return out


@dataclass
class RAGEvalResult:
    profile_source: str
    k: int
    config: dict[str, Any] = field(default_factory=dict)
    levels: dict[str, LevelResult] = field(default_factory=dict)
    queries: dict[str, dict[str, str]] = field(default_factory=dict)

    def to_dict(self) -> dict:
        return {
            "profile_source": self.profile_source,
            "k": self.k,
            "config": self.config,
            "summary": {lv: r.summary() for lv, r in self.levels.items()},
            "per_sample": {
                lv: {sid: {kb: sc.to_dict() for kb, sc in kbs.items()}
                     for sid, kbs in r.per_sample.items()}
                for lv, r in self.levels.items()
            },
        }


def retrieve(
    kb: KnowledgeBase,
    level: str,
    queries: RewrittenQueries,
    profile: NeedProfile,
) -> dict[str, list[RetrievalHit]]:
    """按层级取三库命中。pipeline 层与 workflow 的检索节点走同一组调用，
    避免"评测用一套、线上用另一套"。"""
    questions = queries.rerank_questions
    if level == "pipeline":
        return {
            "product": kb.search_products(
                queries.product_query, profile=profile,
                subqueries=queries.product_subqueries,
                rerank_question=questions.get("product", ""),
                guide_text=queries.guide_text,
            ),
            "case": kb.search_cases(
                queries.case_query, profile=profile,
                rerank_question=questions.get("case", ""),
            ),
            "pain": kb.search_pains(
                queries.pain_query, profile=profile,
                rerank_question=questions.get("pain", ""),
            ),
        }
    if level == "retriever":
        kb.ensure_loaded()
        out: dict[str, list[RetrievalHit]] = {}
        for name, query in (("product", queries.product_query),
                            ("case", queries.case_query),
                            ("pain", queries.pain_query)):
            extra = queries.product_subqueries if name == "product" else ()
            # 取全量排序：产品库要剔掉非型号块后再截 top-k，否则
            # "概览/功能说明排得靠前"会被误算成排序差——它们在线上本来就会被过滤
            out[name] = kb.retriever.search(
                _COLLECTION[name], query, top_k=10_000,
                extra_queries=kb.active_subqueries(extra),
                rerank_question=kb.active_question(questions.get(name, "")),
            )
        return out
    raise ValueError(f"未知评测层级：{level}")


def evaluate(
    *,
    settings: Optional[Settings] = None,
    kb: Optional[KnowledgeBase] = None,
    levels: Sequence[str] = LEVELS,
    profile_source: str = "gold",
    k: int = 5,
    limit: Optional[int] = None,
    gold_path: Optional[Path] = None,
    dataset: str = "legacy",
) -> RAGEvalResult:
    s = settings or get_settings()
    kb = kb or KnowledgeBase(s)
    kb.ensure_loaded()

    samples, labels = _evaluation_inputs(s, dataset, gold_path)
    asr, rewriter = ASRAgent(s), QueryRewriter(s)
    extractor = NeedExtractor(s) if profile_source == "extracted" else None

    result = RAGEvalResult(profile_source=profile_source, k=k, config={**describe_config(kb), "dataset": dataset})
    for lv in levels:
        result.levels[lv] = LevelResult(level=lv, k=k)

    for sid in list(labels)[:limit] if limit else list(labels):
        sample = samples[sid]
        transcript = asr.transcribe(transcript_text=sample_transcript(sample, s))
        if extractor is not None:
            profile = extractor.extract(transcript, use_llm=False)
        else:
            profile = profile_from_gold(sample["gold_need_profile"])
        queries = rewriter.rewrite(profile, transcript.full_text)
        result.queries[sid] = {
            "product": queries.product_query, "case": queries.case_query,
            "pain": queries.pain_query,
        }

        for lv in levels:
            hits = retrieve(kb, lv, queries, profile)
            per_kb: dict[str, KBScore] = {}
            for name in KBS:
                ranked = ranked_ids(name, hits[name])
                if lv == "retriever" and name == "product":
                    ranked = [x for x in ranked if x is not None]
                per_kb[name] = score_ranking(ranked, labels[sid][name], k)
            result.levels[lv].per_sample[sid] = per_kb

    return result


def describe_config(kb: KnowledgeBase) -> dict[str, Any]:
    """记下本次评测的检索配置——前后对比时没有这个就说不清比的是什么。"""
    s = kb.settings
    return {
        "embedding": kb.retriever.embedder.provider,
        "rerank": kb.retriever.reranker.backend if s.rerank_enabled else "off",
        "rerank_question": s.rerank_question_enabled,
        "multi_query": s.multi_query_enabled,
        "rrf_k": s.rrf_k,
        "candidate_k": s.retrieval_candidate_k,
    }


# --------------------------------------------------------------------------
# 消融
# --------------------------------------------------------------------------

ABLATION_VARIANTS: list[tuple[str, dict[str, Any]]] = [
    ("词面重排", {"rerank_provider": "lexical"}),
    ("云端重排", {"rerank_provider": "dashscope"}),
    ("云端重排+多查询", {"rerank_provider": "dashscope", "multi_query_enabled": True}),
    ("云端重排+重排问句", {"rerank_provider": "dashscope", "rerank_question_enabled": True}),
    ("云端重排+多查询+重排问句", {"rerank_provider": "dashscope", "multi_query_enabled": True,
                                  "rerank_question_enabled": True}),
]


@dataclass
class AblationRow:
    name: str
    result: Optional[RAGEvalResult]
    degraded: int = 0
    """云端重排失败、这一次退回词面重排的次数。不为 0 时这一行的数字掺了兜底结果。"""
    note: str = ""


class _DegradeCounter(logging.Handler):
    def __init__(self) -> None:
        super().__init__(logging.WARNING)
        self.count = 0

    def emit(self, record: logging.LogRecord) -> None:
        if "退回词面重排" in record.getMessage():
            self.count += 1


def ablation(
    *,
    settings: Optional[Settings] = None,
    variants: Sequence[tuple[str, dict[str, Any]]] = ABLATION_VARIANTS,
    profile_source: str = "gold",
    k: int = 5,
    limit: Optional[int] = None,
    dataset: str = "legacy",
) -> list[AblationRow]:
    """同一进程里顺序跑各组配置。

    必须顺序跑：并行开几个进程同时打云端重排接口，实测会被批量回 400，
    全部静默降级成词面重排——那几组"实验"比的其实是同一个东西。
    同一进程还能共享查询向量的进程内缓存，各组不必重复算 embedding。
    """
    base = settings or get_settings()
    retriever_logger = logging.getLogger("src.core.retriever")
    rows: list[AblationRow] = []
    for name, overrides in variants:
        s = base.model_copy(update=overrides)
        kb = KnowledgeBase(s)
        want = overrides.get("rerank_provider")
        if want and kb.retriever.reranker.provider != want:
            rows.append(AblationRow(name, None, note=f"{want} 不可用，跳过"))
            continue
        counter = _DegradeCounter()
        retriever_logger.addHandler(counter)
        try:
            result = evaluate(settings=s, kb=kb, profile_source=profile_source, k=k, limit=limit, dataset=dataset)
        finally:
            retriever_logger.removeHandler(counter)
        rows.append(AblationRow(name, result, degraded=counter.count))
    return rows


def format_ablation(rows: Sequence[AblationRow]) -> str:
    cols = [  # (层级, 库, 指标, 表头)
        ("pipeline", "product", "hit@1", "线上·产品Hit@1"),
        ("pipeline", "product", "mrr", "线上·产品MRR"),
        # 召回要和 Hit@1 摆在一起看：云端重排把首推排准了，但线上 R@5 从 0.946 掉到 0.921
        ("pipeline", "product", "recall@5", "线上·产品R@5"),
        ("retriever", "product", "hit@1", "检索·产品Hit@1"),
        ("retriever", "case", "hit@1", "检索·案例Hit@1"),
        ("retriever", "pain", "recall@5", "检索·痛点R@5"),
    ]
    width = max(len(r.name) for r in rows) + 2
    lines = ["=== 检索消融 ===",
             "  " + "配置".ljust(width) + "".join(f"{c[3]:>16}" for c in cols) + f"{'云端降级':>10}"]
    for r in rows:
        if r.result is None:
            lines.append(f"  {r.name.ljust(width)}{r.note}")
            continue
        summary = {lv: res.summary() for lv, res in r.result.levels.items()}
        cells = "".join(
            f"{_fmt(summary[lv][kb].get(metric)):>18}" for lv, kb, metric, _ in cols
        )
        lines.append(f"  {r.name.ljust(width)}{cells}{r.degraded:>10}")
    return "\n".join(lines)


# --------------------------------------------------------------------------
# 报告
# --------------------------------------------------------------------------

def format_report(result: RAGEvalResult, *, show_misses: bool = True) -> str:
    k = result.k
    cfg = "  ".join(f"{a}={b}" for a, b in result.config.items())
    lines = [f"=== 检索评测（画像={result.profile_source}，k={k}）===", f"配置：{cfg}"]
    titles = {
        "pipeline": "[pipeline] 线上实际结果（含业务规则）",
        "retriever": "[retriever] 只看混合检索 + 重排（不含业务规则）",
    }
    for lv, r in result.levels.items():
        lines += ["", titles.get(lv, lv),
                  f"  {'库':<4}{'样本':>4}{'Hit@1':>8}{'MRR':>8}{f'Recall@{k}':>11}"
                  f"{f'Precision@{k}':>14}{'负例':>6}{'负向拒绝':>10}"]
        for name, m in r.summary().items():
            lines.append(
                f"  {KB_LABELS[name]:<4}{m['n']:>5}{_fmt(m['hit@1']):>9}{_fmt(m['mrr']):>8}"
                f"{_fmt(m[f'recall@{k}']):>11}{_fmt(m[f'precision@{k}']):>14}"
                f"{m['negatives']:>6}{_fmt_pct(m['rejection']):>11}"
            )

    if show_misses and "pipeline" in result.levels:
        misses = []
        for sid, kbs in result.levels["pipeline"].per_sample.items():
            for name, sc in kbs.items():
                top = [x or "·" for x in sc.ranked[:k]]
                if sc.is_negative and sc.rejected is False:
                    misses.append(f"  {sid} {KB_LABELS[name]}：应不返回，实际 {top}")
                elif not sc.is_negative and (sc.hit1 or 0) < 1.0:
                    misses.append(f"  {sid} {KB_LABELS[name]}：期望 {sc.relevant}，实际 {top}")
        if misses:
            lines += ["", "-- pipeline 首位未命中 / 未正确拒绝 --", *misses]
    return "\n".join(lines)


def _mean(values: Any) -> Optional[float]:
    vals = [v for v in values if v is not None]
    return round(mean(vals), 4) if vals else None


def _fmt(v: Optional[float]) -> str:
    return "—" if v is None else f"{v:.3f}"


def _fmt_pct(v: Optional[float]) -> str:
    return "—" if v is None else f"{v:.0%}"


# --------------------------------------------------------------------------
# 忠实度（Ragas Faithfulness 同款：拆陈述 → 逐条 NLI）
# --------------------------------------------------------------------------

@dataclass
class FaithfulnessResult:
    score: Optional[float]
    statements: list[dict] = field(default_factory=list)
    judged_by: str = ""
    note: str = ""

    def to_dict(self) -> dict:
        return {"score": self.score, "judged_by": self.judged_by,
                "note": self.note, "statements": self.statements}


_SPLIT_SYSTEM = "你负责把方案文字拆成可以逐条核对的原子陈述。"
_SPLIT_TASK = (
    "把下面的文字拆成独立的原子陈述：每条只包含一个可核对的事实断言"
    "（型号能力、参数、案例效果、客户情况、数量关系）。"
    "纯表态、客套、行动建议不算陈述，直接略过。保持原意，不补充原文没有的信息。\n\n"
    "### 文字\n{texts}\n\n"
    '只输出 JSON：{{"statements": ["...", "..."]}}'
)
_NLI_SYSTEM = "你是严格的事实核对员，只依据给定的参考资料判断，不使用任何外部知识。"
_NLI_TASK = (
    "### 参考资料\n{contexts}\n\n### 待核对陈述\n{statements}\n\n"
    "逐条判断陈述能否**直接**从参考资料推出：能推出记 1；推不出、或与资料矛盾记 0。"
    "资料里没写的一律记 0，不要凭常识补全。\n"
    '只输出 JSON：{{"verdicts": [{{"index": 1, "verdict": 1, "reason": "一句话依据"}}]}}'
)


class FaithfulnessJudge:
    """只评 LLM 改写的**表达层**字段。

    事实层字段（参数、案例效果、痛点数字）是规则从知识库原样抄的，
    评它们等于评复制粘贴；下一步行动是建议不是断言，也不评。
    """

    def __init__(self, llm: Optional[LLMClient] = None) -> None:
        self.llm = llm if llm is not None else get_llm()

    @staticmethod
    def expression_texts(p: ProposalContent) -> list[str]:
        texts = [*p.product_config.match_reason, p.case_reference.match_reason, *p.value_summary]
        return [t.strip() for t in texts if t and t.strip()]

    def judge(
        self,
        proposal: ProposalContent,
        *,
        product_hits: Sequence[RetrievalHit] = (),
        case_hits: Sequence[RetrievalHit] = (),
        pain_hits: Sequence[RetrievalHit] = (),
        profile: Optional[NeedProfile] = None,
    ) -> FaithfulnessResult:
        if not self.llm.available:
            return FaithfulnessResult(None, judged_by="skipped", note="LLM 不可用，跳过忠实度评测")
        texts = self.expression_texts(proposal)
        if not texts:
            return FaithfulnessResult(None, judged_by=f"llm:{self.llm.model}", note="没有表达层文字")

        # 事实底本与 Harness 同源：kb_text() 会滤掉 fact_usable=False 的命中（话术库）
        kb_text = HarnessContext(
            product_hits=product_hits, case_hits=case_hits, pain_hits=pain_hits
        ).kb_text()
        # 需求画像也是合法依据——"贴合客户日产 1.2 万盒"说的是客户，不是知识库
        contexts = "\n\n".join(x for x in (_render_profile(profile), kb_text) if x)

        # 裁判调用失败（超时 / 返回不是 JSON）记成这一条的错误，不能让整轮评测崩掉。
        # 实测：qwen3.8-max 单次 90s 超时 × 重试 2 次，一条样本卡了 9 分钟后抛 APITimeoutError，
        # 之前的写法会把已经跑完的样本结果一起丢掉。
        try:
            split = self.llm.chat_json(
                _SPLIT_SYSTEM,
                _SPLIT_TASK.format(texts=_numbered(texts)),
                temperature=0.0, max_tokens=900,
            )
            statements = [str(x).strip() for x in (split.get("statements") or [])
                          if str(x).strip()]
            if not statements:
                return FaithfulnessResult(None, judged_by=f"llm:{self.llm.model}",
                                          note="没有可核对的陈述")
            nli = self.llm.chat_json(
                _NLI_SYSTEM,
                _NLI_TASK.format(contexts=contexts or "（无）", statements=_numbered(statements)),
                temperature=0.0, max_tokens=1500,
            )
        except Exception as exc:  # noqa: BLE001
            return FaithfulnessResult(None, judged_by="error",
                                      note=f"裁判调用失败：{type(exc).__name__}: {str(exc)[:200]}")
        verdicts: dict[int, dict] = {}
        for v in nli.get("verdicts") or []:
            try:
                verdicts[int(v.get("index"))] = v
            except (TypeError, ValueError, AttributeError):
                continue

        rows = []
        for i, st in enumerate(statements, 1):
            v = verdicts.get(i, {})
            # 漏判按"不支持"算：裁判没说能推出，就不能当它能推出
            ok = str(v.get("verdict", "0")).strip() in ("1", "true", "True")
            rows.append({"statement": st, "verdict": int(ok),
                         "reason": str(v.get("reason", "")) or ("裁判未给出判定" if not v else "")})
        supported = sum(r["verdict"] for r in rows)
        return FaithfulnessResult(
            round(supported / len(rows), 4), rows, judged_by=f"llm:{self.llm.model}",
            note=f"{supported}/{len(rows)} 条陈述有依据",
        )


def evaluate_faithfulness(
    n: int, *, settings: Optional[Settings] = None, judge: Optional[FaithfulnessJudge] = None,
    dataset: str = "legacy",
) -> dict[str, FaithfulnessResult]:
    """跑 n 条样本的完整 LLM 链路，再评表达层忠实度。会产生真实 LLM 调用。"""
    from ..graph.workflow import CallAnalysisWorkflow

    s = settings or get_settings()
    judge = judge or FaithfulnessJudge()
    if not judge.llm.available:
        return {}
    wf = CallAnalysisWorkflow(s)
    samples, labels = _evaluation_inputs(s, dataset)
    out: dict[str, FaithfulnessResult] = {}
    for sid in list(labels)[:n]:
        sample = samples[sid]
        state = wf.run({
            "transcript_text": sample_transcript(sample, s),
            "customer_name": sample.get("customer", ""),
            "proposal_id": f"RAGEVAL-{sid}",
            "use_llm": True,
        })
        if state.get("final_error"):
            out[sid] = FaithfulnessResult(None, judged_by="error", note=state["final_error"])
            continue
        out[sid] = judge.judge(
            state["proposal"],
            product_hits=state.get("product_hits") or [],
            case_hits=state.get("case_hits") or [],
            pain_hits=state.get("pain_hits") or [],
            profile=state.get("need_profile"),
        )
    return out


def _numbered(items: Sequence[str]) -> str:
    return "\n".join(f"{i}. {x}" for i, x in enumerate(items, 1))


def _render_profile(p: Optional[NeedProfile]) -> str:
    if p is None:
        return ""
    parts = [
        ("行业", p.industry.value), ("场景", p.scenario.value),
        ("码制", "、".join(p.barcode_types)), ("日处理量", p.daily_volume or ""),
        ("预算", p.budget_range or ""), ("关注点", "、".join(p.concerns)),
    ]
    body = "；".join(f"{k}={v}" for k, v in parts if v and v != "unknown")
    return f"[客户需求画像] {body}" if body else ""


# --------------------------------------------------------------------------
# CLI
# --------------------------------------------------------------------------

def main(argv: Optional[Sequence[str]] = None) -> int:
    ap = argparse.ArgumentParser(description="检索层评测 + 表达层忠实度")
    ap.add_argument("--dataset", choices=DATASETS, default="legacy")
    ap.add_argument("--profile", choices=("gold", "extracted"), default="gold")
    ap.add_argument("--level", choices=(*LEVELS, "both"), default="both")
    ap.add_argument("--k", type=int, default=5)
    ap.add_argument("--limit", type=int, default=None)
    ap.add_argument("--faithfulness", type=int, default=0, metavar="N",
                    help="另跑 N 条样本的忠实度评测（真实 LLM 调用）")
    ap.add_argument("--judge-model", default="", metavar="MODEL",
                    help="忠实度裁判用的模型（默认与生成同一个）。换一个模型可以避免"
                         "自己判自己；生成模型很慢时（实测 qwen3.8-max 单次超时）也可换快的")
    ap.add_argument("--json", type=Path, default=None, help="把完整结果写成 JSON")
    ap.add_argument("--ablation", action="store_true",
                    help="顺序跑 ABLATION_VARIANTS 各组配置并出对比表（云端组会真实调用重排接口）")
    args = ap.parse_args(argv)

    if args.ablation:
        rows = ablation(profile_source=args.profile, k=args.k, limit=args.limit, dataset=args.dataset)
        print(format_ablation(rows))
        if args.json:
            args.json.write_text(json.dumps(
                {r.name: {"degraded": r.degraded, "note": r.note,
                          **(r.result.to_dict() if r.result else {})} for r in rows},
                ensure_ascii=False, indent=2), encoding="utf-8")
            print(f"\n结果已写入 {args.json}")
        return 0

    levels = LEVELS if args.level == "both" else (args.level,)
    result = evaluate(levels=levels, profile_source=args.profile, k=args.k, limit=args.limit, dataset=args.dataset)
    print(format_report(result))
    payload = result.to_dict()

    if args.faithfulness:
        judge = None
        if args.judge_model:
            judge = FaithfulnessJudge(LLMClient(
                get_settings().model_copy(update={"llm_model": args.judge_model})))
        faith = evaluate_faithfulness(args.faithfulness, judge=judge, dataset=args.dataset)
        if not faith:
            print("\n忠实度：LLM 不可用，已跳过")
        else:
            scores = [r.score for r in faith.values() if r.score is not None]
            print(f"\n=== 表达层忠实度（{len(faith)} 条样本）===")
            for sid, r in faith.items():
                print(f"  {sid}  {_fmt(r.score)}  {r.note}")
                for row in r.statements:
                    if not row["verdict"]:
                        print(f"      ✗ {row['statement']}  —— {row['reason']}")
            if scores:
                print(f"  平均 {mean(scores):.3f}")
        payload["faithfulness"] = {sid: r.to_dict() for sid, r in faith.items()}

    if args.json:
        args.json.write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")
        print(f"\n结果已写入 {args.json}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
