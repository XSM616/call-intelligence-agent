"""Streamlit 销售工作台（需求文档 7 非功能需求 / spec 2.2）。

四步走：上传通话 → 查看转写 → 编辑需求画像（F-21）→ 生成并预览方案。

直接 import 后端模块（同机部署），不经过 HTTP——省一次序列化，
且能直接拿到 trace / harness_report 这类结构化对象用于展示。
"""

from __future__ import annotations

import hashlib
import sys
import time
from pathlib import Path

import streamlit as st

BACKEND = Path(__file__).resolve().parents[1] / "backend"
if str(BACKEND) not in sys.path:
    sys.path.insert(0, str(BACKEND))

from src.agents.asr_agent import ASRAgent, load_transcript_samples  # noqa: E402
from src.core.config import get_settings  # noqa: E402
from src.core.document_loader import DocumentLoadError  # noqa: E402
from src.agents.ppt_template import register_template  # noqa: E402
from src.core.kb_manager import (ALL_COLLECTIONS, STYLE_KB,  # noqa: E402
                                 merge_redaction as _merge_redaction,
                                 KBManager)
from src.core.llm import get_llm  # noqa: E402
from src.agents.ppt_template import load_template  # noqa: E402
from src.core.ocr import get_ocr  # noqa: E402
from src.graph.workflow import CallAnalysisWorkflow  # noqa: E402
from src.models.schemas import Industry, NeedProfile, PurchaseStage, Scenario  # noqa: E402

st.set_page_config(page_title="智能通话分析方案推荐 Agent", page_icon="📞", layout="wide")


@st.cache_resource(show_spinner="正在加载知识库索引…")
def _workflow() -> CallAnalysisWorkflow:
    wf = CallAnalysisWorkflow()
    wf.kb.ensure_loaded()
    return wf


settings = get_settings()

TEMPLATE_DIR = settings.config_dir / "ppt_templates"

AUDIO_SUFFIXES = (".wav", ".mp3", ".m4a", ".flac", ".aac", ".ogg", ".wma", ".amr")

# ==========================================================================
# 侧边栏
# ==========================================================================
with st.sidebar:
    st.title("📞 销售工作台")
    llm = get_llm()
    st.caption(f"LLM：`{llm.status}`")
    st.caption(f"向量：`{settings.embedding_provider}` / `{settings.vector_provider}`")
    st.caption(f"ASR：`{settings.asr_provider}`")
    st.caption(f"OCR：`{get_ocr().status}`")

    st.divider()
    customer_name = st.text_input("客户名称", value="华东某中成药厂")
    sales_name = st.text_input("销售", value="陈晓宁")
    use_llm = st.toggle(
        "使用 LLM", value=llm.available, disabled=not llm.available,
        help="关闭则走纯规则链路（离线、零成本、可复现）",
    )

    st.divider()
    st.caption("加载测试样本")
    sample_file = st.selectbox(
        "样本文件",
        ["模拟通话转写.md", "通话转写_扩展20段.md", "通话转写_ASR噪声版.md",
         "多轮通话合并样本.md", "超长通话_分块测试.md"],
    )
    if st.button("载入样本", use_container_width=True):
        try:
            samples = load_transcript_samples(settings.testdata_dir / sample_file)
            if samples:
                key = sorted(samples, key=lambda x: int(x) if x.isdigit() else 0)[0]
                st.session_state["transcript_text"] = samples[key]
                st.session_state.pop("profile", None)
                st.success(f"已载入 {sample_file} 样本 {key}（共 {len(samples)} 段）")
            else:
                st.warning("该文件未解析出样本")
        except FileNotFoundError:
            st.error(f"找不到 {sample_file}")

st.title("智能通话分析方案推荐 Agent")

tab_input, tab_transcript, tab_need, tab_proposal = st.tabs(
    ["① 通话接入", "② 转写查看", "③ 需求画像", "④ 方案生成"]
)

# ==========================================================================
# ① 通话接入
# ==========================================================================
with tab_input:
    st.subheader("双通道接入")
    c1, c2 = st.columns(2)

    with c1:
        st.markdown("**通道一：通话录音 / 转写稿**")
        up = st.file_uploader(
            "上传录音（wav/mp3/m4a…）、转写稿（pdf/docx/pptx/xlsx/txt/md/csv）或图片（png/jpg，走 OCR）",
            type=["wav", "mp3", "m4a", "flac", "aac", "ogg",
                  "pdf", "docx", "pptx", "xlsx", "txt", "md", "csv",
                  "png", "jpg", "jpeg", "bmp", "tif", "tiff", "webp"],
        )
        if up is not None:
            dest = settings.output_dir / "uploads" / up.name
            dest.parent.mkdir(parents=True, exist_ok=True)
            dest.write_bytes(up.getvalue())

            if up.name.lower().endswith(AUDIO_SUFFIXES):
                if settings.asr_provider != "funasr":
                    st.warning(
                        f"当前 ASR_PROVIDER={settings.asr_provider}，无法转写音频。"
                        "请安装 funasr 并设置 ASR_PROVIDER=funasr，或直接上传转写稿。"
                    )
                else:
                    # Streamlit 每次交互都会重跑整个脚本，按内容哈希记住结果，避免重复转写
                    digest = hashlib.sha1(up.getvalue()).hexdigest()
                    if st.session_state.get("asr_digest") != digest:
                        try:
                            with st.spinner("语音转写中（首次会加载模型）…"):
                                t = ASRAgent(settings).transcribe(audio_path=str(dest))
                        except RuntimeError as exc:
                            st.error(str(exc))
                        else:
                            st.session_state["asr_digest"] = digest
                            st.session_state["asr_summary"] = (
                                f"已转写 {up.name}（FunASR）→ {len(t.segments)} 段，"
                                f"销售 {sum(1 for x in t.segments if x.speaker == '销售')} / "
                                f"客户 {sum(1 for x in t.segments if x.speaker == '客户')}"
                            )
                            st.session_state["transcript_text"] = "\n".join(
                                f"[{x.timestamp}] {x.speaker}：{x.text}" for x in t.segments
                            )
                            st.session_state.pop("profile", None)
                    if st.session_state.get("asr_digest") == digest:
                        st.success(st.session_state["asr_summary"])
            else:
                # 文档统一走 document_loader → 归一化 → 分段，与文本入口同一条链路
                try:
                    t = ASRAgent(settings).transcribe(document_path=str(dest))
                    st.session_state["transcript_text"] = "\n".join(
                        f"[{s.timestamp}] {s.speaker}：{s.text}" for s in t.segments
                    )
                    st.success(
                        f"已解析 {up.name}（{t.asr_model}）→ {len(t.segments)} 段，"
                        f"销售 {sum(1 for s in t.segments if s.speaker == '销售')} / "
                        f"客户 {sum(1 for s in t.segments if s.speaker == '客户')}"
                    )
                except (DocumentLoadError, RuntimeError, ValueError) as exc:
                    st.error(str(exc))

        st.session_state["transcript_text"] = st.text_area(
            "通话转写文本", value=st.session_state.get("transcript_text", ""), height=260,
            placeholder="[00:00] 销售：王经理您好…\n[00:08] 客户：方便，你说。",
        )

    with c2:
        st.markdown("**通道二：客户问卷 / 需求文档**")
        q_up = st.file_uploader(
            "上传需求文档（pdf/docx/pptx/xlsx/txt/md/csv/图片）",
            type=["pdf", "docx", "pptx", "xlsx", "txt", "md", "csv",
                  "png", "jpg", "jpeg", "bmp", "tif", "tiff", "webp"],
            key="questionnaire_upload",
        )
        if q_up is not None:
            dest = settings.output_dir / "uploads" / q_up.name
            dest.parent.mkdir(parents=True, exist_ok=True)
            dest.write_bytes(q_up.getvalue())
            try:
                # 问卷/需求文档不是对话，不做说话人分段，直接取归一化后的正文
                from src.core.document_loader import load_document

                doc = load_document(dest)
                if doc.is_empty:
                    st.error(f"{q_up.name} 未提取到文本（扫描件需先做 OCR）")
                else:
                    st.session_state["questionnaire_text"] = doc.text
                    st.success(f"已解析 {q_up.name}（{doc.doc_type}，{len(doc.text)} 字）")
            except DocumentLoadError as exc:
                st.error(str(exc))

        st.session_state["questionnaire_text"] = st.text_area(
            "问卷内容", value=st.session_state.get("questionnaire_text", ""), height=250,
            placeholder="客户需求调查问卷：\n批量面扫——一次性读取所有标签条码，漏读提示…",
        )

    # ---- 知识库文档入库 ---------------------------------------------------
    with st.expander("📚 知识库文档入库（把公司真实文档换掉模拟数据）"):
        st.caption(
            f"落盘目录：`{settings.kb_docs_dir}`。上传后立即重建索引，无需重启。"
            "遵守约定结构（`## 型号` / `## 案例 N：` / `### 痛点 N`）的文档按知识单元切；"
            "其余按标题层级通用切块，表格整块保留，引用带页码。"
        )
        st.caption(
            "**style_kb（以往优秀方案）与上面三库不是一类**：它是"
            "「怎么写」的样本，不是「事实是什么」的来源。入库时自动脱敏"
            "（客户名→【客户】、报价→【金额】、联系人→【联系人】），"
            "并且**不参与编造检测的事实核对**——方案里的数字仍然只认三库。"
            "传 .pptx 的话会同时登记成 PPT 模板，版式可以直接复用。"
        )
        kb_col, up_col = st.columns([1, 2])
        with kb_col:
            target = st.selectbox("入库到", ALL_COLLECTIONS, key="kb_collection")
            persist = st.checkbox("落盘保存", value=True, key="kb_persist")
        with up_col:
            kb_up = st.file_uploader(
                "选择文档",
                type=["pdf", "docx", "pptx", "xlsx", "md", "txt", "csv",
                      "png", "jpg", "jpeg", "bmp", "tif", "tiff", "webp"],
                key="kb_upload",
            )

        if kb_up is not None and st.button("解析并入库", key="kb_ingest"):
            target_dir = (settings.kb_docs_dir / target) if persist \
                else settings.output_dir / "uploads"
            target_dir.mkdir(parents=True, exist_ok=True)
            dest = target_dir / kb_up.name
            dest.write_bytes(kb_up.getvalue())
            try:
                chunks = KBManager(settings).load_documents([dest], target)
            except DocumentLoadError as exc:
                if persist:
                    dest.unlink(missing_ok=True)
                st.error(str(exc))
            else:
                if persist:
                    _workflow.clear()          # 丢掉缓存的检索索引，下次访问重建
                    st.success(f"已入库 {len(chunks)} 个切片，索引已重建")
                else:
                    st.info(f"预览：切出 {len(chunks)} 个切片（未落盘）")

                if target == STYLE_KB:
                    # 脱敏留痕要给人看见。「我们脱敏了」不是答案，
                    # 「这份文档抹掉了这 3 个公司名」才是。
                    red = _merge_redaction(chunks)
                    if red["total"]:
                        st.warning(
                            f"已脱敏 {red['total']} 处："
                            + "、".join(filter(None, [
                                f"公司名 {len(red['orgs'])}" if red["orgs"] else "",
                                f"联系人 {len(red['persons'])}" if red["persons"] else "",
                                f"金额 {red['money_count']}" if red["money_count"] else "",
                                f"联系方式 {red['contacts_count']}"
                                if red["contacts_count"] else "",
                                f"商务条款 {red['terms_count']}"
                                if red.get("terms_count") else "",
                            ]))
                            + ("　抹掉的公司名：" + "、".join(red["orgs"][:8])
                               if red["orgs"] else "")
                        )
                    else:
                        st.info("未检测到需要脱敏的内容——请人工再确认一遍再对外使用。")

                    if persist:
                        reg = register_template(dest, settings)
                        if reg["registered"]:
                            st.success(
                                f"同时登记为 PPT 模板：{reg['name']}"
                                f"（{'可用' if reg['usable'] else '版式不可用，会回落到内置版式'}）"
                            )
                st.dataframe(
                    [
                        {
                            "标题": c.title[:60],
                            "引用出处": c.source,
                            "字数": len(c.content),
                            "切法": c.metadata.get("parser", ""),
                            "预览": c.content[:80].replace("\n", " "),
                        }
                        for c in chunks[:30]
                    ],
                    use_container_width=True,
                )

# ==========================================================================
# ② 转写查看
# ==========================================================================
with tab_transcript:
    text = st.session_state.get("transcript_text", "")
    if not text:
        st.info("请先在「① 通话接入」提供通话内容")
    else:
        t = ASRAgent(settings).transcribe(transcript_text=text)
        m1, m2, m3, m4 = st.columns(4)
        m1.metric("分段数", len(t.segments))
        m2.metric("客户发言", sum(1 for s in t.segments if s.speaker == "客户"))
        m3.metric("销售发言", sum(1 for s in t.segments if s.speaker == "销售"))
        m4.metric("术语纠错", len(t.corrections))

        if t.corrections:
            st.success("术语词典纠错：" + "；".join(
                f"{c['before']} → {c['after']}（{c['count']} 处）" for c in t.corrections
            ))

        st.dataframe(
            [
                {"时间": s.timestamp, "说话人": s.speaker, "内容": s.text}
                for s in t.segments
            ],
            use_container_width=True, hide_index=True, height=420,
        )

# ==========================================================================
# ③ 需求画像（F-21 可编辑）
# ==========================================================================
with tab_need:
    if not (st.session_state.get("transcript_text") or st.session_state.get("questionnaire_text")):
        st.info("请先在「① 通话接入」提供通话或问卷内容")
    else:
        if st.button("🔍 提取需求画像", type="primary"):
            with st.spinner("提取中…"):
                wf = _workflow()
                state = {
                    "transcript_text": st.session_state.get("transcript_text", ""),
                    "questionnaire_text": st.session_state.get("questionnaire_text", ""),
                    "use_llm": use_llm,
                }
                upd = wf.node_asr(state)          # type: ignore[arg-type]
                state.update(upd)
                state.update(wf.node_extract(state))  # type: ignore[arg-type]
                st.session_state["profile"] = state["need_profile"]

        profile: NeedProfile | None = st.session_state.get("profile")
        if profile is not None:
            st.caption("字段可直接修改，修改后点「保存修正」再去生成方案（F-21）")
            col1, col2 = st.columns(2)
            with col1:
                industry = st.selectbox(
                    "行业", [e.value for e in Industry],
                    index=[e.value for e in Industry].index(profile.industry.value),
                )
                scenario = st.selectbox(
                    "应用场景", [e.value for e in Scenario],
                    index=[e.value for e in Scenario].index(profile.scenario.value),
                )
                barcodes = st.text_input("码制类型（逗号分隔）", ", ".join(profile.barcode_types))
                volume = st.text_input("产量规模", profile.daily_volume or "")
                budget = st.text_input("预算范围", profile.budget_range or "")
            with col2:
                roles = st.text_input("决策角色（逗号分隔）", ", ".join(profile.decision_roles))
                concerns = st.text_input("客户关注点（逗号分隔）", ", ".join(profile.concerns))
                competitors = st.text_input("竞品（逗号分隔）", ", ".join(profile.competitors))
                stage = st.selectbox(
                    "采购阶段", [e.value for e in PurchaseStage],
                    index=[e.value for e in PurchaseStage].index(profile.purchase_stage.value),
                )

            st.progress(profile.completeness(), text=f"需求完整度 {profile.completeness():.0%}")
            low = [f for f in profile.low_confidence_fields() if profile.is_filled(f)]
            if low:
                st.warning("以下字段非「明确」，方案中会标注待确认：" + "、".join(low))

            with st.expander("置信度与原文依据"):
                st.dataframe(
                    [
                        {"字段": k, "置信度": profile.confidence.get(k, "未提及"),
                         "原文依据": profile.evidence.get(k, "")}
                        for k in profile.confidence
                    ],
                    use_container_width=True, hide_index=True,
                )

            if st.button("💾 保存修正"):
                split = lambda s: [x.strip() for x in s.split(",") if x.strip()]  # noqa: E731
                st.session_state["profile"] = NeedProfile.model_validate(
                    {
                        **profile.model_dump(mode="json"),
                        "industry": industry, "scenario": scenario,
                        "barcode_types": split(barcodes),
                        "daily_volume": volume or None, "budget_range": budget or None,
                        "decision_roles": split(roles), "concerns": split(concerns),
                        "competitors": split(competitors), "purchase_stage": stage,
                    }
                )
                st.success("已保存")

# ==========================================================================
# ④ 方案生成
# ==========================================================================
with tab_proposal:
    # ---- PPT 模板（样式来源）------------------------------------------
    with st.expander("🎨 PPT 模板（用公司模板生成，不配则用内置版式）", expanded=False):
        st.caption(
            f"模板目录：`{TEMPLATE_DIR}`。生成时把内容填进模板版式的**占位符**，"
            "字体 / 配色 / 母版 / logo / 页眉页脚全部继承。"
            "模板需要带占位符的版式（Office、WPS 自带模板都有）；"
            "全用手画文本框的模板会回落到内置版式，母版背景与 logo 仍然生效。"
        )
        tpl_up = st.file_uploader("上传模板", type=["pptx", "potx", "pptm"],
                                  key="ppt_tpl_upload")
        if tpl_up is not None and st.button("保存模板", key="ppt_tpl_save"):
            TEMPLATE_DIR.mkdir(parents=True, exist_ok=True)
            dest = TEMPLATE_DIR / Path(tpl_up.name).name
            dest.write_bytes(tpl_up.getvalue())
            try:
                _, prof = load_template(dest)
                if prof.usable:
                    st.success(f"{dest.name} 可用 · 匹配到 "
                               + "、".join(f"{r}→[{i}]" for r, i in sorted(prof.roles.items())))
                else:
                    st.warning(f"{dest.name} 已保存，但没匹配到内容页版式"
                               "（需「标题 + 一个正文占位符」），生成时会回落到内置版式。")
                with st.popover("看它认出了哪些版式"):
                    st.code("\n".join(l.describe() for l in prof.layouts))
            except Exception as exc:  # noqa: BLE001
                dest.unlink(missing_ok=True)
                st.error(f"不是有效的 PPT 模板：{exc}")

        default_tpl = (f"（默认 · {Path(settings.ppt_template).name}）" if settings.ppt_template
                       else "（不用模板 · 内置版式）")
        choices = [default_tpl] + [
            p.name for p in sorted(TEMPLATE_DIR.glob("*"))
            if p.suffix.lower() in {".pptx", ".potx", ".pptm"} and not p.name.startswith("~$")
        ] if TEMPLATE_DIR.exists() else [default_tpl]
        picked = st.selectbox("本次生成使用", choices, key="ppt_tpl_pick")
        st.session_state["ppt_template"] = (
            "" if picked.startswith("（") else str(TEMPLATE_DIR / picked)
        )

    if not (st.session_state.get("transcript_text") or st.session_state.get("questionnaire_text")):
        st.info("请先在「① 通话接入」提供通话或问卷内容")
    elif st.button("🚀 生成方案 PPT", type="primary"):
        with st.spinner("全链路生成中（检索 → 组装 → 校验 → 渲染 → 评测）…"):
            wf = _workflow()
            t0 = time.time()
            state = {
                "transcript_text": st.session_state.get("transcript_text", ""),
                "questionnaire_text": st.session_state.get("questionnaire_text", ""),
                "customer_name": customer_name,
                "sales_name": sales_name,
                "use_llm": use_llm,
                "ppt_template": st.session_state.get("ppt_template", ""),
                # F-21：③ 页改过的画像走覆盖语义，销售改的值不会被本次自动提取盖掉
                "profile_override": st.session_state.get("profile"),
            }
            st.session_state["result"] = wf.run(state)  # type: ignore[arg-type]
            st.session_state["elapsed"] = time.time() - t0

    result = st.session_state.get("result")
    if result:
        if result.get("final_error"):
            st.error(f"生成失败：{result['final_error']}")
        else:
            ev = result.get("eval_report")
            hr = result.get("harness_report") or {}
            c1, c2, c3, c4 = st.columns(4)
            c1.metric("耗时", f"{st.session_state.get('elapsed', 0):.1f}s")
            c2.metric("页数", result.get("render_report", {}).get("slide_count", 0))
            c3.metric("Harness 拦截", hr.get("blocked", 0))
            c4.metric("PPTEval", f"{ev.total}" if ev else "—",
                      delta="需复核" if ev and ev.action == "review" else "正常交付")

            ppt = result.get("ppt_path")
            if ppt and Path(ppt).exists():
                st.download_button(
                    "⬇️ 下载方案 PPT", Path(ppt).read_bytes(), file_name=Path(ppt).name,
                    mime="application/vnd.openxmlformats-officedocument.presentationml.presentation",
                    type="primary",
                )

            if result.get("warnings"):
                with st.expander(f"⚠️ 提示（{len(result['warnings'])}）", expanded=True):
                    for w in result["warnings"]:
                        st.write("•", w)

            p = result.get("proposal")
            if p:
                st.subheader("方案内容预览")
                st.markdown(f"**封面**　{p.cover.title}｜{p.cover.customer_name}｜"
                            f"{p.cover.sales}｜{p.cover.date}")
                st.markdown(f"**推荐配置**　{p.product_config.model}　{p.product_config.quantity}")
                if p.product_config.params:
                    st.dataframe(
                        [{"参数": x.k, "值": x.v, "来源": x.source} for x in p.product_config.params],
                        use_container_width=True, hide_index=True,
                    )
                if p.product_config.match_reason:
                    st.markdown("**适配理由**")
                    for r in p.product_config.match_reason:
                        st.write("•", r)
                if p.case_reference.case:
                    st.markdown(f"**案例对标**　{p.case_reference.case}")
                    st.write(p.case_reference.effect, f"（{p.case_reference.source}）")
                if p.value_summary:
                    st.markdown("**量化价值**")
                    for v in p.value_summary:
                        st.write("•", v)
                if p.next_steps:
                    st.markdown("**下一步行动**")
                    for n in p.next_steps:
                        st.write("•", n)

            with st.expander("🔍 全链路 Trace（可回放定位）"):
                st.dataframe(
                    [
                        {"节点": s["node"], "耗时(ms)": s["duration_ms"],
                         "摘要": str(s.get("metadata", ""))[:120]}
                        for s in result.get("trace", [])
                    ],
                    use_container_width=True, hide_index=True,
                )

            with st.expander("🛡️ Harness 校验报告"):
                st.json(hr)

            if ev:
                with st.expander("📊 PPTEval 三维评测"):
                    st.json(ev.model_dump())
            if result.get("judge_report"):
                with st.expander("⚖️ AI Judge 四维评分"):
                    st.json(result["judge_report"])
