"""Pydantic v2 数据契约。

设计原则（对应 spec 2.1 第 2 条）：需求提取是结构化契约，下游检索与组装
只依赖结构化字段，不依赖自由文本。

⚠️ 与 spec 第 4 章的偏差（有意为之，已在 README「规格偏差说明」记录）：
spec 把 industry / scenario 写成很窄的 Literal，但《需求画像标注_评测集.json》
的 gold 值覆盖了 化工/日化/家电/新能源电池/烟草/医疗器械/药品流通/汽车整车
以及 UDI合规/产线嵌入识别/防窜货溯源/出入库识别。若照 spec 的窄枚举实现，
在 spec 自己的评测集上必然拿不到验收标准 2 要求的 ≥85% 一致率。
因此这里取**超集**：spec 列出的值全部保留，另按 gold 集补齐。
"""

from __future__ import annotations

from datetime import date
from enum import Enum
from typing import Any, Literal, Optional

from pydantic import BaseModel, Field, field_validator

# --------------------------------------------------------------------------
# 枚举
# --------------------------------------------------------------------------

UNKNOWN = "unknown"
NOT_MENTIONED = "未提及"


class Industry(str, Enum):
    """客户行业。前 4 项来自 spec，其余按评测集 gold 值补齐。"""

    # --- spec 原有 ---
    DRUG = "药品"
    AUTO = "汽车零部件"
    FOOD = "食品饮料"
    OTHER = "其他"
    # --- 评测集补齐 ---
    ECOMMERCE_LOGISTICS = "电商物流"
    MEDICAL_DEVICE = "医疗器械"
    DRUG_DISTRIBUTION = "药品流通"
    CHEMICAL = "化工"
    DAILY_CHEMICAL = "日化"
    HOME_APPLIANCE = "家电"
    NEW_ENERGY_BATTERY = "新能源电池"
    TOBACCO = "烟草"
    AUTO_VEHICLE = "汽车整车"
    UNKNOWN = UNKNOWN


class Scenario(str, Enum):
    """应用场景。前 4 项来自 spec，其余按评测集 gold 值补齐。"""

    # --- spec 原有 ---
    SINGLE_LABEL = "单标签识别"
    MULTI_LABEL = "多标签复核"
    PALLET_BATCH = "整托批量识别"
    TRACE_QUERY = "追溯码查询"
    # --- 评测集补齐 ---
    UDI_COMPLIANCE = "UDI合规"
    LINE_EMBEDDED = "产线嵌入识别"
    ANTI_DIVERSION = "防窜货溯源"
    INBOUND_OUTBOUND = "出入库识别"
    UNKNOWN = UNKNOWN


class PurchaseStage(str, Enum):
    LEARNING = "了解"
    EVALUATING = "评估"
    COMPARING = "对比"
    DECIDING = "决策"
    UNKNOWN = UNKNOWN


Confidence = Literal["明确", "推测", "未提及"]
"""F-08 置信度标注：明确提到 / LLM 合理推断 / 未提及。"""

Speaker = Literal["销售", "客户", "unknown"]

ProposalComplexity = Literal["standard", "custom"]


# --------------------------------------------------------------------------
# ASR
# --------------------------------------------------------------------------


class Segment(BaseModel):
    """带说话人与时间戳的转写分段（F-04 / F-06）。"""

    speaker: Speaker = "unknown"
    text: str
    start: float = 0.0
    end: float = 0.0

    @property
    def timestamp(self) -> str:
        m, s = divmod(int(self.start), 60)
        return f"{m:02d}:{s:02d}"


class CallTranscript(BaseModel):
    """一通电话的转写产物。"""

    audio_path: str = ""
    segments: list[Segment] = Field(default_factory=list)
    full_text: str = ""
    asr_model: str = "text-fixture"
    wer: Optional[float] = None
    corrections: list[dict] = Field(default_factory=list)
    """术语词典纠错记录：[{before, after, term, count}]"""

    def customer_text(self) -> str:
        """只取客户说话内容——需求提取优先看客户说了什么（spec 5.2）。"""
        return "\n".join(
            f"[{s.timestamp}] {s.text}" for s in self.segments if s.speaker == "客户"
        )

    def dialogue_text(self) -> str:
        return "\n".join(
            f"[{s.timestamp}] {s.speaker}：{s.text}" for s in self.segments
        )


# --------------------------------------------------------------------------
# 需求画像
# --------------------------------------------------------------------------

NEED_FIELDS: tuple[str, ...] = (
    "industry",
    "scenario",
    "barcode_types",
    "daily_volume",
    "budget_range",
    "decision_roles",
    "concerns",
    "competitors",
    "purchase_stage",
)
"""F-07 的 9 个结构化字段。完整度、置信度、评测都以此为准。"""

NEED_PAGE_FIELDS: tuple[str, ...] = (
    "industry",
    "scenario",
    "barcode_types",
    "daily_volume",
    "budget_range",
    "decision_roles",
    "concerns",
)
"""方案「客户需求理解」页展示的字段（NEED_FIELDS 的子集，按页面顺序）。

competitors / purchase_stage 不上方案页——不该写给客户看。渲染器按这份清单
出页面、给非「明确」字段加「待确认」；Harness F 维度按同一份清单判断
低置信告警该说"页面已标注"还是"页面不展示、请销售确认"。两边只有这一份。
"""


class NeedProfile(BaseModel):
    """客户需求画像（F-07 / F-08）。"""

    industry: Industry = Industry.UNKNOWN
    scenario: Scenario = Scenario.UNKNOWN
    barcode_types: list[str] = Field(default_factory=list)
    daily_volume: Optional[str] = None
    budget_range: Optional[str] = None
    decision_roles: list[str] = Field(default_factory=list)
    concerns: list[str] = Field(default_factory=list)
    competitors: list[str] = Field(default_factory=list)
    purchase_stage: PurchaseStage = PurchaseStage.UNKNOWN

    confidence: dict[str, Confidence] = Field(default_factory=dict)
    """每字段: 明确 / 推测 / 未提及"""

    evidence: dict[str, str] = Field(default_factory=dict)
    """每字段的通话原文依据（可回溯，供销售核对）"""

    @field_validator("competitors", "barcode_types", "decision_roles", "concerns", mode="before")
    @classmethod
    def _coerce_list(cls, v: Any) -> list[str]:
        """容忍 LLM 或 gold 数据给出字符串而非数组（gold 里 competitors 就是 "未提及"）。"""
        if v is None:
            return []
        if isinstance(v, str):
            v = v.strip()
            if not v or v in (NOT_MENTIONED, UNKNOWN, "无"):
                return []
            return [v]
        return [str(x) for x in v if str(x).strip()]

    @field_validator("industry", mode="before")
    @classmethod
    def _coerce_industry(cls, v: Any) -> Any:
        return _coerce_enum(v, Industry, INDUSTRY_ALIASES)

    @field_validator("scenario", mode="before")
    @classmethod
    def _coerce_scenario(cls, v: Any) -> Any:
        return _coerce_enum(v, Scenario, SCENARIO_ALIASES)

    @field_validator("purchase_stage", mode="before")
    @classmethod
    def _coerce_stage(cls, v: Any) -> Any:
        return _coerce_enum(v, PurchaseStage, STAGE_ALIASES)

    @field_validator("daily_volume", "budget_range", mode="before")
    @classmethod
    def _blank_to_none(cls, v: Any) -> Optional[str]:
        if v is None:
            return None
        s = str(v).strip()
        if not s or s in (NOT_MENTIONED, UNKNOWN):
            return None
        return s

    # -- 质控 ------------------------------------------------------------
    def completeness(self) -> float:
        """需求字段完整度（Harness F 维度：低于阈值提示销售补填）。"""
        filled = sum(1 for f in NEED_FIELDS if self.is_filled(f))
        return filled / len(NEED_FIELDS)

    def is_filled(self, field: str) -> bool:
        value = getattr(self, field, None)
        if value is None:
            return False
        if isinstance(value, list):
            return len(value) > 0
        if isinstance(value, Enum):
            return value.value != UNKNOWN
        return bool(str(value).strip())

    def low_confidence_fields(self) -> list[str]:
        """置信度不是"明确"的字段——方案中要留占位或提示销售确认。"""
        return [f for f in NEED_FIELDS if self.confidence.get(f) != "明确"]


# 别名归一：把 LLM / 人工标注的各种写法收敛到枚举值
INDUSTRY_ALIASES: dict[str, str] = {
    "汽车": "汽车零部件",
    "汽配": "汽车零部件",
    "汽车零配件": "汽车零部件",
    "整车": "汽车整车",
    "医药": "药品",
    "制药": "药品",
    "药厂": "药品",
    "中成药": "药品",
    "医药流通": "药品流通",
    "药房": "药品流通",
    "食品": "食品饮料",
    "饮料": "食品饮料",
    "物流": "电商物流",
    "快递": "电商物流",
    "电商": "电商物流",
    "器械": "医疗器械",
    "电池": "新能源电池",
    "锂电": "新能源电池",
}

SCENARIO_ALIASES: dict[str, str] = {
    "整托批量": "整托批量识别",
    "批量识别": "整托批量识别",
    "整托": "整托批量识别",
    "追溯码": "追溯码查询",
    "多标签": "多标签复核",
    "双标签复核": "多标签复核",
    "单标签": "单标签识别",
    "UDI": "UDI合规",
    "udi合规": "UDI合规",
    "产线嵌入": "产线嵌入识别",
    "防窜货": "防窜货溯源",
    "窜货溯源": "防窜货溯源",
    "出入库": "出入库识别",
}

STAGE_ALIASES: dict[str, str] = {
    "了解→评估": "评估",
    "初步了解": "了解",
    "意向": "评估",
    "比价": "对比",
    "决策中": "决策",
    "已决策": "决策",
}


def _coerce_enum(value: Any, enum_cls: type[Enum], aliases: dict[str, str]) -> Any:
    """把自由文本收敛到枚举；无法归一时退回 unknown 而不是抛异常。

    需求提取的输入是 LLM 输出，宁可标 unknown 让销售补填，也不要让
    整条链路因为一个字段炸掉（对应 spec 8 能力边界：ASR/LLM 非 100% 准确）。
    """
    if value is None:
        return enum_cls(UNKNOWN) if UNKNOWN in {e.value for e in enum_cls} else value
    if isinstance(value, enum_cls):
        return value
    raw = str(value).strip()
    if not raw:
        return enum_cls(UNKNOWN)
    valid = {e.value for e in enum_cls}
    if raw in valid:
        return raw
    if raw in (NOT_MENTIONED,):
        return enum_cls(UNKNOWN)
    if raw in aliases and aliases[raw] in valid:
        return aliases[raw]
    # 宽松包含匹配：「汽车零部件（冲压件）」→「汽车零部件」
    for canonical in valid:
        if canonical != UNKNOWN and canonical in raw:
            return canonical
    for alias, canonical in aliases.items():
        if alias in raw and canonical in valid:
            return canonical
    return enum_cls(UNKNOWN)


# --------------------------------------------------------------------------
# 检索
# --------------------------------------------------------------------------


class RetrievalHit(BaseModel):
    """一条检索命中。source 必填——方案 PPT 的「内容依据」标注依赖它（F-15）。"""

    title: str
    content: str
    source: str
    score: float = 0.0
    collection: str = ""
    metadata: dict[str, Any] = Field(default_factory=dict)


class RewrittenQueries(BaseModel):
    """Query 改写产物（F-10 / spec 5.3）。"""

    product_query: str = ""
    case_query: str = ""
    pain_query: str = ""
    raw_query: str = ""
    applied_rules: list[str] = Field(default_factory=list)
    product_subqueries: list[str] = Field(default_factory=list)
    """多查询用的产品子查询（每条对应一个关注点），见 QueryRewriter._subqueries。"""
    rerank_questions: dict[str, str] = Field(default_factory=dict)
    """给交叉编码器重排用的自然语言问句，键为 product / case / pain。"""
    guide_text: str = ""
    """匹配「选型速查」用的需求侧文本：行业、场景、码制、关注点及其同义词、数量。
    不含场景补强词和「标签核对方案」——那是为召回加的，不是客户说的需求；
    拿它去匹配速查表，「单标签识别」补的「高速识别」会让每个单标签客户都命中「高速单标签」一行。"""


# --------------------------------------------------------------------------
# 方案内容
# --------------------------------------------------------------------------


class ParamItem(BaseModel):
    """产品参数条目——k/v/source 三元组，source 是硬约束。"""

    k: str
    v: str
    source: str


class CoverSection(BaseModel):
    title: str = ""
    customer_name: str = ""
    sales: str = ""
    date: str = Field(default_factory=lambda: date.today().isoformat())


class NeedUnderstanding(BaseModel):
    industry: str = ""
    scenario: str = ""
    barcode_types: list[str] = Field(default_factory=list)
    daily_volume: Optional[str] = None
    budget_range: Optional[str] = None
    decision_roles: list[str] = Field(default_factory=list)
    concerns: list[str] = Field(default_factory=list)
    confidence: dict[str, str] = Field(default_factory=dict)


class ComplementaryModel(BaseModel):
    """配套型号。

    存在的理由：案例库里的成交配置往往是组合方案（如 CASE-2025-001 的
    "M1 高拍仪 × 2 + SR550 手持终端 × 4"）。只推一个主机型，就等于把组合
    方案的效果全算在单机头上——这是引用失实，也会让选型和客户需求错位。
    """

    model: str
    role: str = ""      # 在方案中承担什么角色
    source: str = ""    # 依据（通常是案例库的成交配置）


class ProductConfig(BaseModel):
    model: str = ""
    quantity: str = ""
    params: list[ParamItem] = Field(default_factory=list)
    match_reason: list[str] = Field(default_factory=list)
    complementary_models: list[ComplementaryModel] = Field(default_factory=list)
    source: str = ""


class CaseReference(BaseModel):
    case: str = ""
    effect: str = ""
    source: str = ""
    match_reason: str = ""


class PainQuantification(BaseModel):
    """量化价值——来自行业痛点库（F-13），把「提升效率」升级为「降低 X 元/天」。"""

    pain: str = ""
    metric: str = ""
    source: str = ""


class IndustryDifficulty(BaseModel):
    """行业读码难点（定性）——来自痛点库里带「成因」的条目，原文照录，不经 LLM 改写。"""

    title: str = ""
    phenomenon: str = ""
    cause: str = ""
    requirement: str = ""
    source: str = ""


class ProposalContent(BaseModel):
    """结构化方案内容（PPT 的中间态）。字段与
    《方案中间态_ProposalContent样例.json》对齐，便于直接喂样例做回归。"""

    proposal_id: str = ""
    cover: CoverSection = Field(default_factory=CoverSection)
    need_understanding: NeedUnderstanding = Field(default_factory=NeedUnderstanding)
    product_config: ProductConfig = Field(default_factory=ProductConfig)
    case_reference: CaseReference = Field(default_factory=CaseReference)
    pain_quantification: list[PainQuantification] = Field(default_factory=list)
    industry_difficulties: list[IndustryDifficulty] = Field(default_factory=list)
    value_summary: list[str] = Field(default_factory=list)
    next_steps: list[str] = Field(default_factory=list)


# --------------------------------------------------------------------------
# Harness / 评测 / API
# --------------------------------------------------------------------------


class HarnessFinding(BaseModel):
    rule_id: str
    dimension: Literal["A", "B", "C", "D", "E", "F"]
    action: Literal["block", "auto_fix", "warn", "pass"]
    location: str = ""
    original: str = ""
    replacement: str = ""
    message: str = ""
    detector: Literal["rule", "semantic"] = "rule"
    """谁发现的：确定性规则，还是语义复核（大模型）。审计时两者要分开看。"""


class HarnessReport(BaseModel):
    passed: bool = True
    findings: list[HarnessFinding] = Field(default_factory=list)
    blocked: int = 0
    auto_fixed: int = 0
    warnings: int = 0

    def add(self, finding: HarnessFinding) -> None:
        self.findings.append(finding)
        if finding.action == "block":
            self.blocked += 1
            self.passed = False
        elif finding.action == "auto_fix":
            self.auto_fixed += 1
        elif finding.action == "warn":
            self.warnings += 1


class EvalReport(BaseModel):
    """PPTEval 三维评测结果（spec 第 9 章）。"""

    content: float = 0.0
    design: float = 0.0
    coherence: float = 0.0
    total: float = 0.0
    action: Literal["pass", "review"] = "pass"
    details: dict[str, Any] = Field(default_factory=dict)


class ProposalRequest(BaseModel):
    transcript_id: str = ""
    customer_name: str = ""
    sales_name: str = ""
    need_profile_override: Optional[dict] = None


class ProposalResponse(BaseModel):
    proposal_id: str
    ppt_path: str
    pdf_path: Optional[str] = None
    need_profile: dict = Field(default_factory=dict)
    proposal: dict = Field(default_factory=dict)
    harness_report: dict = Field(default_factory=dict)
    warnings: list[str] = Field(default_factory=list)
    eval_report: Optional[dict] = None
    elapsed_seconds: float = 0.0
    session_id: str = ""
    """本次使用的会话 ID（未使用会话时为空）。"""
    degraded: list[dict] = Field(default_factory=list)
    """本次生成中降级的环节（如欠费导致需求提取退回规则）。非空时前端应提示销售重点复核。"""
