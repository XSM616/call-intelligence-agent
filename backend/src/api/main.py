"""FastAPI 后端（spec 2.2 / 第 12 章目录结构）。

端点：
    POST /api/transcribe   录音/转写文本 → 分段转写（含术语纠错）
    POST /api/extract      转写文本 → 需求画像（支持多轮/多通道合并）
    POST /api/proposal     全链路 → 方案 PPT（含 Harness + PPTEval）
    GET  /api/proposal/{id}/download   下载 .pptx
    POST /api/session      开会话（多轮跟进，按用户隔离）
    GET  /api/session/{id} 读会话
    DELETE /api/session/{id}  结束会话
    POST /api/proposal/{id}/review     销售审核：确认/退回 + 改后的方案与画像（采纳率与数据回流）
    GET  /api/feedback/stats            直接采用率、各字段改动率
    GET  /api/kb/search    知识库检索调试
    GET  /api/health       provider 状态自检
    GET  /metrics           Prometheus 指标（监控/可观测性）
    POST /api/auth/token    签发 JWT（AUTH_MODE=jwt 时）

鉴权：AUTH_MODE=off 开发期免鉴权；api_key / jwt 生产启用（见 src/api/auth.py）。
除 health / metrics / auth/token 外的端点默认受保护。
"""

from __future__ import annotations

import logging
import shutil
import time
import uuid
from datetime import datetime, timezone
from pathlib import Path
from typing import Literal, Optional

from fastapi import Depends, FastAPI, File, Form, HTTPException, Request, UploadFile
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse, PlainTextResponse
from pydantic import BaseModel, Field

from ..agents.asr_agent import ASRAgent
from ..agents.need_extractor import NeedExtractor
from ..agents.need_merger import NeedMerger
from ..core.config import get_settings
from ..core.document_loader import (LEGACY_EXTS, SUPPORTED_EXTS, DocumentLoadError,
                                    is_supported)
from ..core.kb_manager import (ALL_COLLECTIONS, COLLECTIONS, STYLE_KB,
                               merge_redaction as _merge_redaction,
                               KBManager)
from ..core.llm import get_llm
from ..core.doc_parser import get_doc_parser
from ..core.ocr import get_ocr
from ..core.proposal_store import get_proposal_store, is_valid_proposal_id
from ..core.session_store import get_session_store
from ..eval.feedback import adoption_stats, diff_need, diff_proposal
from ..graph.workflow import CallAnalysisWorkflow
from ..models.schemas import NeedProfile, ProposalContent, ProposalResponse
from ..observability import metrics
from ..observability.audit import get_audit_log, harness_summary
from .auth import authenticate, create_token, require_sales

logger = logging.getLogger(__name__)
settings = get_settings()

app = FastAPI(
    title="智能通话分析方案推荐 Agent",
    description="通话录音/问卷 → 结构化需求 → 三库 RAG → 方案 PPT",
    version="1.0.0",
)
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_methods=["*"],
    allow_headers=["*"],
)


# ==========================================================================
# 通用中间件：HTTP 指标（Prometheus）
# ==========================================================================

@app.middleware("http")
async def http_metrics(request: Request, call_next):
    started = time.monotonic()
    response = await call_next(request)
    duration = time.monotonic() - started
    metrics.observe(
        "cia_http_request_duration_seconds", duration,
        "method", request.method, "endpoint", request.url.path,
    )
    metrics.inc(
        "cia_http_requests_total",
        "method", request.method,
        "endpoint", request.url.path,
        "status", str(response.status_code),
    )
    return response

# 重依赖只初始化一次（KB 索引构建要跑 embedding，不能每请求一次）
_workflow: Optional[CallAnalysisWorkflow] = None


def get_workflow() -> CallAnalysisWorkflow:
    global _workflow
    if _workflow is None:
        _workflow = CallAnalysisWorkflow(settings)
        _workflow.kb.ensure_loaded()
    return _workflow


UPLOAD_DIR = settings.output_dir / "uploads"
UPLOAD_DIR.mkdir(parents=True, exist_ok=True)


def _load_session_profile(user: str, session_id: str) -> Optional[NeedProfile]:
    """取该用户该会话已积累的需求画像。

    会话读写失败一律不影响主流程——会话是"少打几次字"的便利，
    不是业务必需品；Redis 抖一下不该让销售生成不出方案。
    """
    if not session_id:
        return None
    try:
        data = get_session_store().load_profile(user, session_id)
        return NeedProfile.model_validate(data) if data else None
    except Exception:  # noqa: BLE001
        logger.warning("会话读取失败，按无会话处理", exc_info=True)
        return None


def _save_session_profile(user: str, session_id: str, profile: NeedProfile) -> None:
    if not session_id:
        return
    try:
        get_session_store().save_profile(user, session_id, profile)
    except Exception:  # noqa: BLE001
        logger.warning("会话写入失败，本次结果未入会话", exc_info=True)


def _user_of(auth: dict) -> str:
    """指标与会话隔离用的用户标识。

    AUTH_MODE=off 时 authenticate() 返回 sub=""（键存在但为空），
    直接 `auth.get("sub", "anonymous")` 拿到的是空串，Top 用户排行会退化成
    一个空标签，所以这里对空值也兜到 anonymous。
    """
    return (auth.get("sub") or "").strip() or "anonymous"


# ==========================================================================
# 请求模型
# ==========================================================================


class TranscribeRequest(BaseModel):
    transcript_text: str = ""
    audio_path: str = ""
    document_path: str = ""
    """转写稿文档路径（PDF / Word / PPT / Excel / Markdown / txt / 图片）。

    客户经常把通话记录整理成 Word 或导出成 PDF 发过来，而不是给录音。
    走 document_loader 转成 Markdown 后，与 transcript_text 共用同一条
    归一化 + 分段 + 术语纠错链路。
    """
    apply_correction: bool = True


class ExtractRequest(BaseModel):
    transcript_text: str = ""
    questionnaire_text: str = ""
    prior_profiles: list[dict] = Field(default_factory=list)
    use_llm: bool = True
    session_id: str = ""
    """会话 ID（F-09 多轮跟进）。

    带上就自动接续该会话已积累的需求画像，并把本次合并结果存回去——
    多轮通话不必每次都把历史画像塞进请求体。会话按 `用户:session_id` 隔离，
    存储走 session_store（配了 REDIS_URL 就是 Redis，多实例共享；否则本地内存）。
    不带则完全无状态，行为与接入会话之前一致。
    """


class ProposalGenerateRequest(BaseModel):
    transcript_text: str = ""
    audio_path: str = ""
    document_path: str = ""
    """转写稿文档（PDF/Word/PPT/Excel）。同 TranscribeRequest.document_path。"""
    ppt_template: str = ""
    """本次使用的 PPT 模板路径。留空 = 用全局 PPT_TEMPLATE 配置。"""
    questionnaire_text: str = ""
    customer_name: str = ""
    sales_name: str = ""
    proposal_id: str = ""
    use_llm: bool = True
    session_id: str = ""
    """同 ExtractRequest.session_id。"""
    need_profile_override: Optional[dict] = None
    """销售在工作台上手动修正后的需求画像（F-21）。"""


# ==========================================================================
# 端点
# ==========================================================================


@app.get("/api/health")
def health() -> dict:
    llm = get_llm()
    return {
        "status": "ok",
        "providers": {
            "llm": llm.status,
            "llm_available": llm.available,
            "embedding": settings.embedding_provider,
            # 重排的 auto 要到建好检索器才知道落在哪一档；健康检查不为它去加载知识库
            "rerank": (_workflow.kb.retriever.reranker.backend
                       if _workflow is not None else settings.rerank_provider),
            "vector": settings.vector_provider,
            "asr": settings.asr_provider,
            "ocr": get_ocr().status,
            "ocr_available": get_ocr().available,
            # doc_parser 的 status 里带着「⚠ 文档出网」标记（配成 mineru-api 时），
            # 放进健康检查是为了让"文档会不会离开内网"一眼可见，而不是藏在配置里
            "doc_parser": get_doc_parser().status,
            "session": get_session_store().backend,
        },
        "auth_mode": settings.auth_mode,
        "testdata_dir": str(settings.testdata_dir),
        "testdata_exists": settings.testdata_dir.exists(),
    }


@app.get("/metrics", response_class=PlainTextResponse)
def metrics_endpoint() -> PlainTextResponse:
    """Prometheus 抓取端点（Grafana 数据源指向这里）。"""
    return PlainTextResponse(metrics.render_metrics())


class AuthTokenRequest(BaseModel):
    username: str = ""
    password: str = ""


@app.post("/api/auth/token")
def issue_token(req: AuthTokenRequest) -> dict:
    """签发 JWT（AUTH_MODE=jwt 时启用）。

    演示实现：用户名密码校验由外部接入（如对接企业 OA/钉钉）。
    默认约定：AUTH_JWT_USERS 环境变量 `user1:pwd1,user2:pwd2`；
    未配置时仅接受 username 非空（开发联调用）。
    """
    if settings.auth_mode != "jwt":
        raise HTTPException(400, "AUTH_MODE 非 jwt，未启用 token 签发")
    if not settings.jwt_secret:
        raise HTTPException(503, "服务端未配置 JWT_SECRET，无法签发 token")
    users = _jwt_users()
    if users:
        if req.password not in users.get(req.username, []):
            raise HTTPException(401, "用户名或密码错误")
    elif not req.username.strip():
        raise HTTPException(400, "username 必填")
    token = create_token(req.username.strip(), ttl_seconds=settings.jwt_ttl_seconds)
    return {"access_token": token, "token_type": "bearer", "expires_in": settings.jwt_ttl_seconds}


def _jwt_users() -> dict[str, list[str]]:
    """解析 AUTH_JWT_USERS（环境变量或 .env）：`alice:pw1,bob:pw2`。"""
    out: dict[str, list[str]] = {}
    for pair in settings.auth_jwt_users.split(","):
        if ":" in pair:
            u, p = pair.split(":", 1)
            out.setdefault(u.strip(), []).append(p)
    return out


def _run_transcribe(req: TranscribeRequest) -> dict:
    """转写的纯业务实现。

    单独抽出来是因为 /api/transcribe/upload 需要复用它：直接调用带
    `Depends(...)` 默认值的路由函数，拿到的 auth 会是 Depends 对象本身
    （FastAPI 只在走 HTTP 时才注入依赖），任何 `auth.get(...)` 都会 500。
    路由函数只负责鉴权与埋点，业务逻辑一律走这里。
    """
    if not any([req.transcript_text, req.audio_path, req.document_path]):
        raise HTTPException(400, "transcript_text / document_path / audio_path 至少提供一个")
    try:
        t = ASRAgent(settings).transcribe(
            audio_path=req.audio_path,
            transcript_text=req.transcript_text,
            document_path=req.document_path,
            apply_correction=req.apply_correction,
        )
    except DocumentLoadError as exc:
        # 加载失败的消息面向使用者（缺依赖 / 旧格式 / 扫描件），原样透传给前端
        raise HTTPException(400, str(exc)) from exc
    except RuntimeError as exc:
        raise HTTPException(400, str(exc)) from exc
    return {
        "segments": [s.model_dump() for s in t.segments],
        "full_text": t.full_text,
        "asr_model": t.asr_model,
        "corrections": t.corrections,
        "speaker_stats": {
            "客户": sum(1 for s in t.segments if s.speaker == "客户"),
            "销售": sum(1 for s in t.segments if s.speaker == "销售"),
        },
    }


@app.post("/api/transcribe")
def transcribe(req: TranscribeRequest, auth: dict = Depends(authenticate)) -> dict:
    metrics.inc("cia_user_calls_total", "user", _user_of(auth), "endpoint", "transcribe")
    return _run_transcribe(req)


AUDIO_EXTS = {".wav", ".mp3", ".m4a", ".flac", ".aac", ".ogg", ".wma", ".amr"}


@app.post("/api/transcribe/upload")
async def transcribe_upload(
    file: UploadFile = File(...), apply_correction: bool = Form(True),
    auth: dict = Depends(authenticate),
) -> dict:
    """上传录音（wav/mp3/m4a…）或转写稿（pdf/docx/pptx/xlsx/txt/md/csv/图片）。

    按扩展名分流：音频交给 ASR，其余一律走 document_loader
    （扫描件 PDF 与图片在 loader 内部自动走 OCR，见 core/ocr.py）。
    """
    metrics.inc("cia_user_calls_total", "user", _user_of(auth), "endpoint", "transcribe_upload")

    suffix = Path(file.filename or "upload").suffix.lower()
    if suffix not in AUDIO_EXTS and not is_supported(file.filename or "") \
            and suffix not in LEGACY_EXTS:
        raise HTTPException(
            400,
            f"不支持的文件类型 {suffix or '（无扩展名）'}。"
            f"音频：{'、'.join(sorted(AUDIO_EXTS))}；"
            f"文档：{'、'.join(sorted(SUPPORTED_EXTS))}"
        )

    # 保留原始文件名（去掉路径分量）便于排查，前缀 uuid 防重名覆盖
    safe_name = Path(file.filename or "upload").name
    dest = UPLOAD_DIR / f"{uuid.uuid4().hex}_{safe_name}"
    with dest.open("wb") as fh:
        shutil.copyfileobj(file.file, fh)

    if suffix in AUDIO_EXTS:
        return _run_transcribe(
            TranscribeRequest(audio_path=str(dest), apply_correction=apply_correction)
        )
    return _run_transcribe(
        TranscribeRequest(document_path=str(dest), apply_correction=apply_correction)
    )


# --------------------------------------------------------------------------
# 知识库文档入库（F-11/F-12/F-13 的输入侧）
# --------------------------------------------------------------------------

@app.post("/api/kb/upload")
async def kb_upload(
    file: UploadFile = File(...),
    collection: str = Form(...),
    persist: bool = Form(True),
    auth: dict = Depends(authenticate),
) -> dict:
    """上传知识库文档（PDF / Word / PPT / Excel / Markdown）并入库。

    `persist=True` 落到 `<KB_DOCS_DIR>/<collection>/`，重启后仍在；
    `persist=False` 只做一次切块预览，用来确认切得对不对再决定要不要入库。

    `collection=style_kb`（以往优秀方案）额外做两件事：
      - **入库即脱敏**，返回 `redaction` 留痕；`persist=False` 时正好可以
        先看一眼脱干净没有，再决定要不要真入库。
      - 传的是 .pptx 的话顺手登记成 PPT 模板——同一份文件既是话术样本
        也是版式样本，让销售传两遍是没道理的。
    """
    metrics.inc("cia_user_calls_total", "user", _user_of(auth), "endpoint", "kb_upload")

    if collection not in ALL_COLLECTIONS:
        raise HTTPException(400, f"collection 必须是 {'、'.join(ALL_COLLECTIONS)} 之一")

    safe_name = Path(file.filename or "upload").name
    target_dir = (settings.kb_docs_dir / collection) if persist else UPLOAD_DIR
    target_dir.mkdir(parents=True, exist_ok=True)
    dest = target_dir / (safe_name if persist else f"{uuid.uuid4().hex}_{safe_name}")
    with dest.open("wb") as fh:
        shutil.copyfileobj(file.file, fh)

    try:
        chunks = KBManager(settings).load_documents([dest], collection)
    except DocumentLoadError as exc:
        if persist:
            dest.unlink(missing_ok=True)   # 存不进去的文档不留在知识库目录里
        raise HTTPException(400, str(exc)) from exc

    if persist:
        # 检索器是进程内缓存的，不失效的话新文档要等重启才检索得到
        _invalidate_kb_cache()

    extra: dict = {}
    if collection == STYLE_KB:
        # 脱敏留痕。抹了什么必须能回答——真出了泄漏事故，
        # "我们脱敏了" 不算答案，"这份文档抹掉了这 3 个公司名" 才算。
        extra["redaction"] = _merge_redaction(chunks)
        if persist:
            # 同一份 .pptx 既是话术样本也是版式样本，不该让销售传两遍
            from ..agents.ppt_template import register_template
            extra["ppt_template"] = register_template(dest, settings)

    return {
        "collection": collection,
        "file": safe_name,
        "persisted": persist,
        "path": str(dest) if persist else "",
        "chunk_count": len(chunks),
        **extra,
        "chunks": [
            {
                "chunk_id": c.chunk_id,
                "title": c.title,
                "source": c.source,
                "chars": len(c.content),
                "preview": c.content[:200],
                "parser": c.metadata.get("parser", ""),
                "page": c.metadata.get("page"),
            }
            for c in chunks[:50]
        ],
    }


# --------------------------------------------------------------------------
# PPT 模板（F-20 渲染侧的样式来源）
# --------------------------------------------------------------------------

from ..agents.ppt_template import TEMPLATE_EXTS as _PPT_TEMPLATE_EXTS  # noqa: E402
from ..agents.ppt_template import template_dir as _template_dir  # noqa: E402

PPT_TEMPLATE_DIR = _template_dir(settings)


@app.get("/api/ppt/templates")
def list_ppt_templates(auth: dict = Depends(authenticate)) -> dict:
    """列出可用模板，并**顺带说明每个模板会被匹配成什么**。

    只列文件名没用——销售最常问的是"我传了模板为什么没生效"，
    答案基本都在"这个模板有没有带占位符的版式"上，所以这里直接把匹配结果带出来。
    """
    from ..agents.ppt_template import load_template

    PPT_TEMPLATE_DIR.mkdir(parents=True, exist_ok=True)
    out = []
    for path in sorted(PPT_TEMPLATE_DIR.iterdir()):
        if path.suffix.lower() not in _PPT_TEMPLATE_EXTS or path.name.startswith("~$"):
            continue
        item = {"name": path.name, "path": str(path),
                "size_kb": round(path.stat().st_size / 1024)}
        try:
            _, profile = load_template(path)
            item.update(usable=profile.usable, roles=profile.roles,
                        layout_count=len(profile.layouts))
        except Exception as exc:  # noqa: BLE001 —— 模板来源不可控
            item.update(usable=False, error=str(exc)[:200])
        out.append(item)
    return {"dir": str(PPT_TEMPLATE_DIR), "templates": out,
            "active": settings.ppt_template or ""}


@app.post("/api/ppt/templates/upload")
async def upload_ppt_template(
    file: UploadFile = File(...), auth: dict = Depends(authenticate),
) -> dict:
    """上传 PPT 模板。返回它会被匹配成什么，传完立刻能判断能不能用。"""
    metrics.inc("cia_user_calls_total", "user", _user_of(auth), "endpoint", "ppt_template_upload")

    name = Path(file.filename or "template.pptx").name
    suffix = Path(name).suffix.lower()
    if suffix not in _PPT_TEMPLATE_EXTS:
        raise HTTPException(
            400,
            f"模板必须是 {'、'.join(sorted(_PPT_TEMPLATE_EXTS))}；"
            "旧版 .ppt 是 OLE 二进制，请先另存为 .pptx")

    PPT_TEMPLATE_DIR.mkdir(parents=True, exist_ok=True)
    dest = PPT_TEMPLATE_DIR / name
    with dest.open("wb") as fh:
        shutil.copyfileobj(file.file, fh)

    from ..agents.ppt_template import load_template

    try:
        _, profile = load_template(dest)
    except Exception as exc:  # noqa: BLE001
        dest.unlink(missing_ok=True)      # 打不开的模板不留在目录里
        raise HTTPException(400, f"{name} 不是有效的 PPT 模板：{exc}") from exc

    return {
        "name": name,
        "path": str(dest),
        "usable": profile.usable,
        "roles": profile.roles,
        "layout_count": len(profile.layouts),
        "layouts": [l.describe() for l in profile.layouts],
        "hint": "" if profile.usable else
                "没有「标题 + 一个正文占位符」的版式，生成时会回落到内置版式"
                "（母版背景与 logo 仍然继承）。多半是模板全用手画文本框、没用占位符。",
    }


@app.get("/api/kb/stats")
def kb_stats(auth: dict = Depends(authenticate)) -> dict:
    """各知识库当前的 chunk 数与来源文件——上传完用它确认确实进去了。"""
    km = KBManager(settings)
    out: dict = {"kb_docs_dir": str(settings.kb_docs_dir), "collections": {}}
    for collection in ALL_COLLECTIONS:
        chunks = km.load(collection)
        item = {
            "chunk_count": len(chunks),
            # 话术库没有主文件——它完全来自销售上传，见 kb_manager.STYLE_KB
            "main_file": km.resolve_path(collection).name
                         if collection in COLLECTIONS else "",
            "extra_docs": [p.name for p in km.extra_docs(collection)],
            "generic_chunks": sum(1 for c in chunks
                                  if c.metadata.get("parser") == "generic"),
        }
        if collection == STYLE_KB:
            item["fact_usable"] = False   # 写法样本，不进事实核对底本
            item["redaction"] = _merge_redaction(chunks)
        out["collections"][collection] = item
    return out


def _invalidate_kb_cache() -> None:
    """丢掉进程内已建好的检索索引，下次请求重新装载。"""
    global _workflow
    if _workflow is not None:
        _workflow.kb._loaded = False
        _workflow.kb.ensure_loaded()


@app.post("/api/extract")
def extract(req: ExtractRequest, auth: dict = Depends(authenticate)) -> dict:
    metrics.inc("cia_user_calls_total", "user", _user_of(auth), "endpoint", "extract")
    if not req.transcript_text and not req.questionnaire_text:
        raise HTTPException(400, "transcript_text 与 questionnaire_text 至少提供一个")

    extractor = NeedExtractor(settings)
    asr = ASRAgent(settings)
    user = _user_of(auth)

    profiles: list[NeedProfile] = []
    labels: list[str] = []

    # 会话记忆：先接上该会话已积累的画像（F-09 多轮），再叠本次请求显式带的历史
    saved = _load_session_profile(user, req.session_id)
    if saved is not None:
        profiles.append(saved)
        labels.append("会话已有画像")
    for i, p in enumerate(req.prior_profiles):
        profiles.append(NeedProfile.model_validate(p))
        labels.append(f"历史第{i + 1}轮")

    if req.transcript_text:
        t = asr.transcribe(transcript_text=req.transcript_text)
        profiles.append(extractor.extract(t, use_llm=req.use_llm))
        labels.append("本次通话")
    if req.questionnaire_text:
        profiles.append(
            extractor.extract(req.questionnaire_text, use_llm=req.use_llm, channel="客户问卷")
        )
        labels.append("客户问卷")

    if len(profiles) == 1:
        profile, merge_report = profiles[0], None
    else:
        merged = NeedMerger().merge(profiles, labels=labels)
        profile, merge_report = merged.profile, merged.to_dict()

    _save_session_profile(user, req.session_id, profile)

    return {
        "need_profile": profile.model_dump(mode="json"),
        "completeness": round(profile.completeness(), 4),
        "low_confidence_fields": profile.low_confidence_fields(),
        "merge_report": merge_report,
        "session_id": req.session_id,
    }


@app.post("/api/proposal", response_model=ProposalResponse)
def generate_proposal(req: ProposalGenerateRequest, auth: dict = Depends(require_sales)) -> ProposalResponse:
    if not any([req.transcript_text, req.audio_path, req.document_path, req.questionnaire_text]):
        raise HTTPException(
            400,
            "请至少提供 transcript_text / document_path / audio_path / questionnaire_text 之一")
    # 编号会拼进 .pptx 的输出路径，必须在渲染之前拦——留档那一步的校验已经太晚
    if req.proposal_id and not is_valid_proposal_id(req.proposal_id):
        raise HTTPException(400, "proposal_id 只能包含字母、数字、下划线和短横线，最长 64 位")

    user = _user_of(auth)
    metrics.inc("cia_user_calls_total", "user", user, "endpoint", "proposal")
    if req.session_id:
        metrics.inc("cia_session_calls_total", "session", req.session_id)

    wf = get_workflow()
    state: dict = {
        "transcript_text": req.transcript_text,
        "audio_path": req.audio_path,
        "document_path": req.document_path,
        "ppt_template": req.ppt_template,
        "questionnaire_text": req.questionnaire_text,
        "customer_name": req.customer_name,
        "sales_name": req.sales_name or auth.get("sub", ""),
        "proposal_id": req.proposal_id or f"P-{uuid.uuid4().hex[:8]}",
        "use_llm": req.use_llm,
    }

    # 会话记忆：接上该会话已积累的画像（F-09），本次通话在此基础上合并
    saved = _load_session_profile(user, req.session_id)
    if saved is not None:
        state["prior_profiles"] = [saved]

    # F-21：销售改过的画像走覆盖语义（need_merger.apply_override），
    # 不能塞进 prior_profiles——那样会被本次自动提取按"同置信度取最新"覆盖回去
    if req.need_profile_override:
        state["profile_override"] = NeedProfile.model_validate(req.need_profile_override)

    result = wf.run(state)  # type: ignore[arg-type]

    if result.get("final_error"):
        raise HTTPException(500, f"流程执行失败：{result['final_error']}")

    # 可观测性：方案生成数按行业/场景统计（Top 客户画像排行）
    profile = result.get("need_profile")
    if profile is not None:
        metrics.inc(
            "cia_proposals_total",
            "industry", getattr(profile.industry, "value", "unknown"),
            "scenario", getattr(profile.scenario, "value", "unknown"),
        )

        # 本轮的最终画像存回会话，下一通电话直接接着谈
        _save_session_profile(user, req.session_id, profile)

    eval_report = result.get("eval_report")
    _archive_generated(state, result, user, req)
    return ProposalResponse(
        proposal_id=state["proposal_id"],
        ppt_path=result.get("ppt_path", ""),
        need_profile=result["need_profile"].model_dump(mode="json"),
        proposal=result["proposal"].model_dump(mode="json"),
        harness_report=result.get("harness_report") or {},
        warnings=result.get("warnings") or [],
        eval_report=eval_report.model_dump() if eval_report else None,
        elapsed_seconds=round(result.get("timings", {}).get("total", 0) / 1000, 2),
        session_id=req.session_id,
        degraded=result.get("degraded") or [],
    )


def _archive_generated(state: dict, result: dict, user: str, req: ProposalGenerateRequest) -> None:
    """方案原样留档 + 审计。

    留档失败不挡方案生成（销售还等着用），但会打 ERROR 日志并计数——
    审计缺一条是要被看见的事，不能静默。
    """
    pid = state["proposal_id"]
    transcript = result.get("transcript")
    harness = harness_summary(result.get("harness_report") or {})
    degraded = result.get("degraded") or []
    meta = {"customer_name": req.customer_name, "sales_name": state["sales_name"],
            "model": settings.llm_model, "guard_model": settings.harness_guard_model or settings.llm_model,
            "use_llm": req.use_llm, "rewrite_attempts": result.get("rewrite_attempts", 0)}
    try:
        get_proposal_store().save_generated(
            pid, user=user,
            transcript=transcript.dialogue_text() if transcript is not None else req.transcript_text,
            need_profile=result["need_profile"].model_dump(mode="json"),
            proposal=result["proposal"].model_dump(mode="json"),
            harness=harness, degraded=degraded, meta=meta,
        )
        eval_report = result.get("eval_report")
        get_audit_log().write(
            "proposal_generated", user=user, proposal_id=pid, meta=meta,
            harness=harness, revisions=result.get("revision_log") or [], degraded=degraded,
            eval_total=getattr(eval_report, "total", None),
        )
    except Exception:  # noqa: BLE001
        logger.error("方案 %s 留档/审计写入失败", pid, exc_info=True)
        metrics.inc("cia_degradations_total", "component", "audit", "reason", "write_failed")


# ==========================================================================
# 销售审核（采纳率统计与数据回流）
# ==========================================================================


class ProposalReviewRequest(BaseModel):
    decision: Literal["confirm", "reject"]
    """confirm = 确认发给客户；reject = 退回不用。"""
    proposal: Optional[dict] = None
    """销售改后的完整方案（ProposalContent 结构）。不给 = 原样采用。"""
    need_profile: Optional[dict] = None
    """销售修正后的需求画像。不给 = 原样采用。改过的画像会作为真实标注回流到评测集。"""
    comment: str = ""


@app.post("/api/proposal/{proposal_id}/review")
def review_proposal(
    proposal_id: str, req: ProposalReviewRequest, auth: dict = Depends(require_sales)
) -> dict:
    """记录销售对方案的审核：改了哪些字段、最终是否采用。

    和生成时留档的原样做对比，得到字段级改动。这是上线后最真实的效果信号：
    改得最多的字段，就是最该优化的环节。
    """
    store = get_proposal_store()
    try:
        record = store.load(proposal_id)
    except ValueError as exc:
        raise HTTPException(400, str(exc)) from exc
    if record is None:
        raise HTTPException(404, f"方案 {proposal_id} 不存在或未留档")

    generated = record["generated"]
    try:
        final_proposal = (ProposalContent.model_validate(req.proposal).model_dump(mode="json")
                          if req.proposal is not None else generated["proposal"])
        final_need = (NeedProfile.model_validate(req.need_profile).model_dump(mode="json")
                      if req.need_profile is not None else generated["need_profile"])
    except Exception as exc:  # noqa: BLE001 —— pydantic 校验失败
        raise HTTPException(422, f"方案或画像格式不对：{exc}") from exc

    proposal_edits = diff_proposal(generated["proposal"], final_proposal)
    need_edits = diff_need(generated["need_profile"], final_need)
    user = _user_of(auth)
    review = {
        "reviewer": user, "ts": datetime.now(timezone.utc).isoformat(),
        "decision": req.decision, "comment": req.comment,
        "proposal": final_proposal, "need_profile": final_need,
        "proposal_edits": proposal_edits, "need_edits": need_edits,
    }
    store.add_review(proposal_id, review)

    edited = bool(proposal_edits or need_edits)
    metrics.inc("cia_proposal_reviews_total", "decision", req.decision, "edited", "yes" if edited else "no")
    for field in [*proposal_edits, *(f"need.{f}" for f in need_edits)]:
        metrics.inc("cia_proposal_field_edits_total", "field", field)
    get_audit_log().write(
        "proposal_reviewed", user=user, proposal_id=proposal_id, decision=req.decision,
        comment=req.comment, proposal_edits=proposal_edits, need_edits=need_edits,
    )
    return {
        "proposal_id": proposal_id,
        "decision": req.decision,
        "adopted_unchanged": req.decision == "confirm" and not edited,
        "proposal_edits": sorted(proposal_edits),
        "need_edits": sorted(need_edits),
    }


@app.get("/api/feedback/stats")
def feedback_stats(auth: dict = Depends(authenticate)) -> dict:
    """直接采用率、确认率、各字段改动率（按改动频率从高到低）。"""
    return adoption_stats(get_proposal_store().records())


# ==========================================================================
# 会话（F-09 多轮跟进 / spec 11.2 按用户隔离）
# ==========================================================================


@app.post("/api/session")
def create_session(auth: dict = Depends(authenticate)) -> dict:
    """开一个新会话，返回 session_id。

    后续 /api/extract、/api/proposal 带上它，就能跨请求接续同一个客户的
    需求画像。会话按 `{prefix}{用户}:{session_id}` 存，用户之间天然隔离。
    """
    store = get_session_store()
    session_id = store.new_session_id()
    user = _user_of(auth)
    store.save(user, session_id, {})
    return {"session_id": session_id, "user": user, "backend": store.backend}


@app.get("/api/session/{session_id}")
def read_session(session_id: str, auth: dict = Depends(authenticate)) -> dict:
    data = get_session_store().load(_user_of(auth), session_id)
    if data is None:
        raise HTTPException(404, f"会话 {session_id} 不存在或已过期")
    return {"session_id": session_id, "data": data}


@app.delete("/api/session/{session_id}")
def end_session(session_id: str, auth: dict = Depends(authenticate)) -> dict:
    """结束会话。同时把 cia_session_active 降下来。"""
    get_session_store().delete(_user_of(auth), session_id)
    return {"session_id": session_id, "status": "deleted"}


@app.get("/api/proposal/{proposal_id}/download")
def download(proposal_id: str, auth: dict = Depends(authenticate)) -> FileResponse:
    # 只允许下载 output_dir 下的文件，防路径穿越
    safe_id = Path(proposal_id).name
    path = (settings.output_dir / f"{safe_id}.pptx").resolve()
    if settings.output_dir.resolve() not in path.parents or not path.exists():
        raise HTTPException(404, f"方案 {proposal_id} 不存在")
    return FileResponse(
        path,
        media_type="application/vnd.openxmlformats-officedocument.presentationml.presentation",
        filename=path.name,
    )


@app.get("/api/kb/search")
def kb_search(q: str, collection: str = "product_kb", top_k: int = 5,
              auth: dict = Depends(authenticate)) -> dict:
    wf = get_workflow()
    fn = {
        "product_kb": wf.kb.search_products,
        "case_kb": wf.kb.search_cases,
        "pain_kb": wf.kb.search_pains,
        "style_kb": wf.kb.search_styles,
    }.get(collection)
    if fn is None:
        raise HTTPException(400, f"未知知识库：{collection}"
                                 f"（可选 {'/'.join(ALL_COLLECTIONS)}）")
    return {
        "query": q,
        "collection": collection,
        # 话术库命中不是可引用素材，接口上也标出来，免得调用方拿去当事实用
        "fact_usable": collection != STYLE_KB,
        "hits": [h.model_dump() for h in fn(q, top_k=top_k)],
    }
