"""全局配置与 provider 选择。

设计要点：spec 要求私有化部署（vLLM + Milvus + FunASR），但这些是 GPU/服务依赖。
本模块把每个外部依赖抽象成 provider，并给出**本地可跑的降级实现**，
使得同一套业务代码在「开发机（无 Milvus/无 vLLM）」和「生产（全套服务）」都能跑：

    LLM        vllm | dashscope | openai | offline(规则)
    Embedding  dashscope | local(BGE-M3) | hash(确定性伪向量)
    Rerank     local(bge-reranker) | dashscope(gte-rerank) | lexical(词面重合)
    VectorDB   milvus | local(内存 BM25+向量)
    ASR        funasr | fixture(直接读转写文本)

切换只改环境变量，不改业务代码。
"""

from __future__ import annotations

import logging
import os
from functools import lru_cache
from pathlib import Path
from typing import Literal, Optional

from pydantic import Field
from pydantic_settings import BaseSettings, SettingsConfigDict

# 项目根：backend/src/core/config.py -> backend/src/core -> ... -> call-intelligence-agent
PROJECT_ROOT = Path(__file__).resolve().parents[3]
BACKEND_ROOT = PROJECT_ROOT / "backend"

LLMProvider = Literal["vllm", "dashscope", "openai", "offline"]
EmbeddingProvider = Literal["dashscope", "local", "hash"]
RerankProvider = Literal["auto", "local", "dashscope", "lexical"]
VectorProvider = Literal["milvus", "local"]
ASRProvider = Literal["funasr", "fixture"]
OCRProvider = Literal["auto", "ppstructure", "paddle", "off"]
DocParserProvider = Literal["auto", "mineru", "mineru-api", "builtin"]

logger = logging.getLogger(__name__)

# 判断一个目录是不是测试数据目录的标志文件
_TESTDATA_MARKER = "产品知识库_模拟.md"


def discover_testdata_dir() -> Path:
    """定位测试数据目录（三个知识库 md + 评测集都在这里）。

    默认用仓库自带的模拟数据；容器里是固定挂载点。显式设了 TESTDATA_DIR 时不会走到这里——
    pydantic-settings 的环境变量优先级高于 default_factory。
    """
    candidates: list[Path] = [
        Path("/app/testdata"),                 # 容器内固定挂载点
        BACKEND_ROOT / "data" / "testdata",    # 仓库自带
    ]
    for path in candidates:
        if (path / _TESTDATA_MARKER).exists():
            logger.debug("测试数据目录：%s", path)
            return path

    # 一个都没命中：返回文档里写的那条，让报错信息指向期望位置
    return candidates[1]


class Settings(BaseSettings):
    model_config = SettingsConfigDict(
        env_file=str(PROJECT_ROOT / ".env"),
        env_file_encoding="utf-8",
        extra="ignore",
    )

    # ---- LLM -------------------------------------------------------------
    llm_provider: LLMProvider = "dashscope"
    llm_model: str = "qwen-plus"
    llm_base_url: str = "https://dashscope.aliyuncs.com/compatible-mode/v1"
    llm_api_key: str = ""
    llm_temperature: float = 0.2
    llm_timeout: float = 90.0
    llm_max_retries: int = 2

    # Harness 语义复核用哪个模型（空 = 与 LLM_MODEL 相同）。
    # 建议换一个比生成模型快的：它每份方案都要跑一次，且最好别让生成模型自己审自己。
    harness_guard_model: str = ""

    # 本地 vLLM（spec 5.8）：OpenAI 兼容，切过去只改这三项
    vllm_base_url: str = "http://localhost:8000/v1"
    vllm_model: str = "qwen14b"

    # ---- Embedding -------------------------------------------------------
    embedding_provider: EmbeddingProvider = "hash"
    embedding_model: str = "text-embedding-v3"
    embedding_dim: int = 1024

    # ---- 向量库 ----------------------------------------------------------
    vector_provider: VectorProvider = "local"
    milvus_uri: str = "http://localhost:19530"

    # ---- ASR -------------------------------------------------------------
    asr_provider: ASRProvider = "fixture"
    asr_model: str = "paraformer-zh"
    # 模型下载源：ms=ModelScope（国内默认）；hf=Hugging Face。首次使用自动下载，约 2GB
    asr_hub: Literal["ms", "hf"] = "ms"

    # ---- OCR（扫描件 PDF / 图片输入）------------------------------------
    # auto：装了 paddleocr[doc-parser] 用 PP-StructureV3（表格→Markdown 表格），
    #       只装了 paddleocr 用 PP-OCRv6，都没装则 off（给安装提示，不静默返回空）
    ocr_provider: OCRProvider = "auto"
    ocr_lang: str = "ch"
    ocr_dpi: int = 200
    """扫描件 PDF 光栅化的 DPI。200 是权衡：150 以下小字识别率明显掉，
    300 以上单页耗时翻倍而准确率几乎不涨。"""
    ocr_max_pages: int = 30
    """单份 PDF 最多 OCR 多少页。一份 500 页的扫描件能跑十几分钟，
    默认给个闸，超出的页数记警告而不是让请求一直挂着。"""
    ocr_min_confidence: float = 0.6
    """低于此置信度的文本会被标 ⟨?⟩ 并整页告警——OCR 认错型号/金额会直接
    变成方案里的假事实，必须显式暴露而不是悄悄放过。"""
    ocr_enable_mkldnn: bool = False
    """oneDNN CPU 加速。默认关是为了绕开上游 bug：PaddleOCR 3.7.0 +
    PaddlePaddle 3.3.x 开着它跑 CPU 推理会抛 ConvertPirAttribute2RuntimeAttribute
    未实现（PaddleOCR#18162 / Paddle#77340，3.2.x 及更早正常）。
    上游修好、或用回旧版 paddle 时可以打开换速度。"""
    ocr_doc_preprocess: bool = True
    """文档方向分类 + 图像矫正（3.x 默认开）。歪斜的拍照件靠它摆正。
    注意实测关掉反而更慢（矫正会把图像归一化，下游检测省事），别为了提速关它。"""
    # ---- 文档解析（PDF → 结构化块，见 core/doc_parser.py）---------------
    # 与 OCR 是两层：OCR 解决"像素→文字"，这一层解决"文字→结构（标题/表格/页码）"。
    # builtin = pypdf + 启发式推断，零配置；mineru = 版面分析，结构还原强得多。
    doc_parser: DocParserProvider = "auto"
    mineru_backend: str = "pipeline"
    """pipeline（CPU 可跑，OmniDocBench 86.5）/ hybrid-engine（需 8GB+ 显存，95.4）
    / vlm-engine。默认给 pipeline——没显卡的机器也能跑通，符合降级哲学。"""
    mineru_method: str = "auto"
    """auto | txt | ocr。auto 让 MinerU 自己判断数字原生还是扫描件。"""
    mineru_lang: str = "ch"
    mineru_timeout: float = 900.0
    """单份文档解析上限。MinerU 首次运行要下模型，别设太短。"""

    # ---- MinerU 在线 API（DOC_PARSER=mineru-api 时才生效）----------------
    # ⚠ 这条路会把文档上传到 mineru.net。auto 永远不会自动选它——数据出网
    # 必须是人显式写 DOC_PARSER=mineru-api 做出的决定。
    mineru_api_token: str = ""
    """免费申领：https://mineru.net/apiManage/token。别写进代码，用环境变量。"""
    mineru_api_base: str = "https://mineru.net"
    mineru_api_model: str = "pipeline"
    """pipeline | vlm | MinerU-HTML。在线跑不占本地资源，可直接用更强的 vlm。"""
    mineru_api_formula: bool = True
    mineru_api_table: bool = True
    mineru_api_timeout: float = 120.0
    """单次 HTTP 请求超时（不是整个任务的）。"""
    mineru_api_max_mb: float = 200.0
    """官方上限 ≤200MB / ≤200 页。超了先在本地拦下，别白传一趟。"""
    mineru_api_poll_interval: float = 3.0
    mineru_api_max_wait: float = 600.0
    """轮询解析结果的总时限。大文件排队时可能要等，别设太短。"""

    ocr_det_model: str = ""
    ocr_rec_model: str = ""
    """指定检测/识别模型，空则用 PaddleOCR 的默认（3.7 是 PP-OCRv6_medium）。
    PP-OCRv6 分 tiny/small/medium 三档（1.5M~34.5M 参数），CPU 上嫌慢就换轻档：
        OCR_DET_MODEL=PP-OCRv6_mobile_det
        OCR_REC_MODEL=PP-OCRv6_mobile_rec
    档位名以所装版本的模型库为准，填错会在初始化时报错并列出可用名。"""

    # ---- 路径 ------------------------------------------------------------
    testdata_dir: Path = Field(default_factory=lambda: discover_testdata_dir())
    output_dir: Path = Field(default_factory=lambda: PROJECT_ROOT / "outputs")
    index_dir: Path = Field(default_factory=lambda: BACKEND_ROOT / "data" / "index")
    # 用户自备知识库文档：<kb_docs_dir>/{product_kb,case_kb,pain_kb}/*.pdf|docx|pptx|xlsx|md
    # 生产环境把公司真实文档丢进来即可，与测试数据目录解耦（见 kb_manager.extra_docs）
    kb_docs_dir: Path = Field(default_factory=lambda: BACKEND_ROOT / "data" / "kb_docs")
    config_dir: Path = Field(default_factory=lambda: BACKEND_ROOT / "config")
    skills_dir: Path = Field(default_factory=lambda: BACKEND_ROOT / "skills")
    harness_dir: Path = Field(default_factory=lambda: BACKEND_ROOT / "src" / "harness")

    # ---- 检索 ------------------------------------------------------------
    retrieval_top_k: int = 5
    retrieval_candidate_k: int = 20
    rrf_k: int = 60
    rerank_enabled: bool = True
    rerank_provider: RerankProvider = "auto"
    """auto：装了 FlagEmbedding 用本地 bge-reranker-v2-m3；否则 LLM 走 DashScope
    且有 key 时用云端 gte-rerank-v2（与 Embedding 自动切 DashScope 同一口径——
    同一家、同一批知识库文本本来就会发过去做向量化）；都没有退回词面重排。"""
    rerank_model: str = "gte-rerank-v2"
    rerank_timeout: float = 10.0
    rerank_question_enabled: bool = False
    """交叉编码器重排时用自然语言问句代替关键词 Query（见 query_rewriter._rerank_questions）。

    默认关是消融的结论：主推型号 Hit@1 0.90 → 0.85、痛点召回 0.882 → 0.792——
    关键词 Query 里的知识库口径词（同义映射的产物）对交叉编码器同样有用，问句把它们丢了。"""
    multi_query_enabled: bool = False
    """产品检索的多查询（按关注点拆子查询，各自召回后 RRF 融合）。

    默认关是消融的结论：当前库太小，候选池本来就覆盖几乎全部产品块，云端重排下零增益。
    库扩到几百块以上再用 `python -m src.eval.rag_eval --ablation` 重评。"""

    # ---- 可观测性 --------------------------------------------------------
    langfuse_enabled: bool = False
    langfuse_host: str = "http://localhost:3000"
    langfuse_public_key: str = ""
    langfuse_secret_key: str = ""

    # ---- 鉴权（AUTH_MODE=off 开发期免鉴权；api_key / jwt 生产启用）-------
    auth_mode: Literal["off", "api_key", "jwt"] = "off"
    api_key: str = ""
    jwt_secret: str = ""
    jwt_ttl_seconds: int = 86400
    auth_jwt_users: str = ""
    """静态用户表 `alice:pw1,bob:pw2`。必须走 Settings：直接读 os.environ 的话，
    写在 .env 里的值取不到，会退化成"任意用户名都能领 token"。"""

    # ---- Redis 会话记忆（session_store：redis 可用时用 redis，否则本地内存）----
    redis_url: str = ""
    redis_prefix: str = "cia:session:"
    session_ttl_seconds: int = 604800  # 7 天

    # ---- Prometheus 监控 -------------------------------------------------
    metrics_enabled: bool = True

    # ---- PPT 渲染 --------------------------------------------------------
    ppt_template: str = ""
    """参考 PPT 模板（.pptx/.potx）路径。留空 = 用内置版式（绝对坐标绘制）。

    配上之后渲染改为「填模板版式的占位符」，字体/配色/母版/logo/页眉页脚
    全部天然继承，换公司模板不用改代码也不用改 layouts.yaml。
    模板缺占位符或加载失败一律降级到内置版式（见 ppt_renderer._open_presentation）。
    用 `python -m src.agents.ppt_template <模板路径>` 可以先看它会匹配成什么。"""

    # ---- 话术库（style_kb）----------------------------------------------
    style_top_k: int = 3
    """以往方案的写法参考取几条。刻意比 retrieval_top_k 小。

    它进的是 prompt 的"怎么写"层，不是"事实"层：给多了会挤占产品/案例命中的
    预算，而且样本越多 LLM 越容易顺手把里面的句子连数字一起抄过来——
    那些数字属于别的客户。"""

    style_enabled: bool = True
    """关掉就完全不检索话术库（已入库的文档仍在，只是不参与生成）。"""

    # ---- 业务 ------------------------------------------------------------
    company_name: str = "示例科技有限公司"
    product_family: str = "Vision-M1"

    def resolved_llm(self) -> tuple[str, str, str]:
        """返回 (base_url, api_key, model)，按 provider 解析。"""
        if self.llm_provider == "vllm":
            # vLLM 不校验 key，但 openai 客户端要求非空
            return self.vllm_base_url, self.llm_api_key or "EMPTY", self.vllm_model
        return self.llm_base_url, self.llm_api_key, self.llm_model


def _autodetect_credentials(s: Settings) -> Settings:
    """从常见环境变量里自动发现可用凭据，减少手工配置。

    优先级：显式 LLM_API_KEY > DASHSCOPE_API_KEY > ALIYUN_API_KEY > OPENAI_API_KEY。
    一个都没有 → 退到 offline（纯规则）provider，保证离线也能跑通全链路。
    """
    if s.llm_provider == "vllm":
        return s

    if not s.llm_api_key:
        for env_name, provider, base_url in (
            ("DASHSCOPE_API_KEY", "dashscope", "https://dashscope.aliyuncs.com/compatible-mode/v1"),
            ("ALIYUN_API_KEY", "dashscope", "https://dashscope.aliyuncs.com/compatible-mode/v1"),
            ("OPENAI_API_KEY", "openai", "https://api.openai.com/v1"),
        ):
            key = os.environ.get(env_name, "").strip()
            if key:
                s.llm_api_key = key
                # 只有在用户没显式指定 provider 时才覆盖
                if not os.environ.get("LLM_PROVIDER"):
                    s.llm_provider = provider  # type: ignore[assignment]
                    s.llm_base_url = base_url
                break

    if not s.llm_api_key and s.llm_provider != "offline":
        s.llm_provider = "offline"  # type: ignore[assignment]

    # Embedding 能用真向量就用真向量
    if s.embedding_provider == "hash" and s.llm_api_key and s.llm_provider == "dashscope":
        if not os.environ.get("EMBEDDING_PROVIDER"):
            s.embedding_provider = "dashscope"  # type: ignore[assignment]

    return s


@lru_cache(maxsize=1)
def get_settings() -> Settings:
    s = _autodetect_credentials(Settings())
    s.output_dir.mkdir(parents=True, exist_ok=True)
    s.index_dir.mkdir(parents=True, exist_ok=True)
    return s


def reset_settings_cache() -> None:
    """测试用：改完环境变量后重新解析。"""
    get_settings.cache_clear()
