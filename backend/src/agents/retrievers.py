"""三知识库检索 Node（F-11/F-12/F-13/F-14/F-15，spec 5.4）。

产品检索 / 案例检索 / 痛点检索三个 Agent 共享同一套混合检索实现，
差异在于**检索后的业务过滤**：

  - 产品：只保留真正的型号页（选型速查表用于加权，不作为可引用素材）
  - 案例：同行业案例优先（案例对标的前提是"同行业"）
  - 痛点：只保留带量化数字的痛点（占位条目进方案就成了空话）
"""

from __future__ import annotations

import re
from typing import Optional, Sequence

from ..core.config import Settings, get_settings
from ..core.kb_manager import (CASE_KB, MODEL_PATTERN, PAIN_KB, PRODUCT_KB, STYLE_KB,
                               KBChunk, KBManager)
from ..core.retriever import HybridRetriever, build_retriever
from ..models.schemas import NeedProfile, RetrievalHit


class KnowledgeBase:
    """三库检索门面。一次装载，三个 Node 复用。"""

    def __init__(
        self,
        settings: Optional[Settings] = None,
        retriever: Optional[HybridRetriever] = None,
    ) -> None:
        self.settings = settings or get_settings()
        self.manager = KBManager(self.settings)
        self.retriever = retriever or build_retriever(self.settings)
        self._loaded = False

    def ensure_loaded(self) -> None:
        if not self._loaded:
            self.retriever.index_all(self.manager.load_all())
            self._loaded = True

    # 两个检索开关只在这里判断——评测（rag_eval）和线上走同一个口子
    def active_subqueries(self, subqueries: Sequence[str]) -> tuple[str, ...]:
        return tuple(subqueries) if self.settings.multi_query_enabled else ()

    def active_question(self, question: str) -> Optional[str]:
        return question or None if self.settings.rerank_question_enabled else None

    # -- 产品 -------------------------------------------------------------
    def search_products(
        self,
        query: str,
        *,
        top_k: Optional[int] = None,
        profile: Optional[NeedProfile] = None,
        subqueries: Sequence[str] = (),
        rerank_question: str = "",
        guide_text: str = "",
    ) -> list[RetrievalHit]:
        self.ensure_loaded()
        top_k = top_k or self.settings.retrieval_top_k
        # 多召回一些，过滤掉非型号页后仍能凑够 top_k。
        #
        # 余量必须按**非型号块的实际数量**算，不能写死。原本是 `top_k + 4`，
        # 那是按"非型号块只有产品概览 + 选型速查两块"定的余量；往 product_kb 里
        # 补了一份按能力维度组织的功能说明（10 块非型号）之后，候选池在过滤前
        # 就被功能块吃满，型号页直接掉出 top-5——表现为验收里"产品库命中"这项
        # 突然不达标，而检索本身并没有变差。
        #
        # 不能改成检索时直接只要型号页：选型速查本身是非型号块，加权要靠它。
        non_model = sum(1 for c in self.manager.load(PRODUCT_KB)
                        if not c.metadata.get("is_model"))
        hits = self.retriever.search(
            PRODUCT_KB, query, top_k=top_k + non_model,
            extra_queries=self.active_subqueries(subqueries),
            rerank_question=self.active_question(rerank_question),
        )

        models = [h for h in hits if h.metadata.get("is_model")]

        # 选型速查表命中了哪些型号，就给那些型号加权——这张表是人工沉淀的
        # 需求→型号映射，比纯语义相似度可靠。速查表可能不止一张（内置的一张 +
        # 依据真实产品资料补充的一张），命中几张合并几张，同一型号取较高的权重。
        recommended: dict[str, int] = {}
        for guide in (h for h in hits if "选型速查" in h.title):
            for model, weight in _models_from_guide(guide.content, profile, guide_text or query).items():
                recommended[model] = max(recommended.get(model, 0), weight)

        # 速查表点名、却没被召回进候选池的型号，按型号直接补进来。
        # kb v2 实测：v2 资料里 SR400 的条目只写了「批量扫描」，没有「复核/比对」这类词，
        # 多标签复核的客户词面召回不到它——速查表点了名也没用，因为后面的加权只作用于候选。
        if recommended:
            have = {str(h.metadata.get("model", "")) for h in models}
            floor = min((h.score for h in models), default=0.0)
            for chunk in self.manager.load(PRODUCT_KB):
                name = str(chunk.metadata.get("model", ""))
                if chunk.metadata.get("is_model") and name in recommended and name not in have:
                    models.append(RetrievalHit(
                        title=chunk.title, content=chunk.content, source=chunk.source,
                        score=floor, collection=PRODUCT_KB,
                        metadata={**chunk.metadata, "recalled_by": "选型速查补召回"}))
        if recommended:
            top_weight = max(recommended.values())
            for h in models:
                weight = recommended.get(str(h.metadata.get("model", "")), 0)
                if weight:
                    # 归一到 [0.3, 0.8]，避免盖过语义相似度本身
                    h.score += 0.3 + 0.5 * weight / top_weight
                    h.metadata["boosted_by"] = f"选型速查(命中{weight}项需求词)"

        # 能力覆盖加权：型号得真的具备客户关注的能力，才配当主推。
        # 没有这一层，"药品+追溯码"的词面相似度会把台式高拍仪 M1 顶到第一，
        # 但客户要的是整托批量 + 产线节拍 + 模糊码 —— M1 的产品库条目里
        # 既无识别速度参数也无模糊匹配，写不出真实的"为什么适合"。
        if profile is not None:
            for h in models:
                covered, total = _capability_coverage(h, profile)
                if total:
                    h.score += 0.8 * covered / total
                    h.metadata["capability_coverage"] = f"{covered}/{total}"
                # 码制是硬约束：条目写明了支持哪些码、却没有客户要的那种，就不该当主推。
                # 条目没列码制（v2 资料里的 SR400、M1）不判——没写不等于不支持。
                missing = _unsupported_codes(h, profile)
                if missing:
                    h.metadata["code_mismatch"] = "、".join(missing)
                # 形态也是硬约束：客户说了免手持 / 固定安装，手持终端再合适也不能当主推
                form = _form_mismatch(h, profile) or _spec_mismatch(h, profile)
                if form:
                    h.metadata["form_mismatch"] = form

        # 硬约束是排序的第一键，不是扣分：扣分会被速查加权和能力覆盖抵掉
        # （kb v2 实测扣 1 分后，免手持的客户首推仍是手持终端）。违反客户明说条件的型号
        # 仍留在候选里给销售参考，只是排在所有满足条件的型号之后。
        models.sort(key=_rank_key, reverse=True)
        selected = models[:top_k]

        # 选型速查是公司人工沉淀的「需求→型号」映射，比任何自动打分都权威。
        # 能力覆盖只用来决定**谁当主推**，不能把速查表点名的型号挤出候选集——
        # 那会让销售在方案里看不到本该出现的型号（如药品追溯码场景的 M1）。
        if recommended:
            chosen = {str(h.metadata.get("model", "")) for h in selected}
            missing = [
                h for h in models
                if str(h.metadata.get("model", "")) in recommended
                and str(h.metadata.get("model", "")) not in chosen
            ]
            for h in missing:
                # 挤掉分数最低的、且不在速查表里的那个
                droppable = [
                    x for x in reversed(selected)
                    if str(x.metadata.get("model", "")) not in recommended
                ]
                if not droppable:
                    break
                h.metadata["kept_by"] = "选型速查保底"
                selected[selected.index(droppable[0])] = h
            selected.sort(key=_rank_key, reverse=True)

        return selected

    # -- 案例 -------------------------------------------------------------
    def search_cases(
        self,
        query: str,
        *,
        top_k: Optional[int] = None,
        profile: Optional[NeedProfile] = None,
        rerank_question: str = "",
    ) -> list[RetrievalHit]:
        self.ensure_loaded()
        top_k = top_k or self.settings.retrieval_top_k
        hits = self.retriever.search(
            CASE_KB, query, top_k=top_k + 3,
            rerank_question=self.active_question(rerank_question),
        )

        if profile is not None and profile.industry.value != "unknown":
            industry = profile.industry.value
            for h in hits:
                if industry and industry in str(h.metadata.get("industry", "")):
                    h.score += 0.5
                    h.metadata["same_industry"] = True
            hits.sort(key=lambda h: h.score, reverse=True)
        return hits[:top_k]

    # -- 痛点 -------------------------------------------------------------
    def search_pains(
        self,
        query: str,
        *,
        top_k: Optional[int] = None,
        profile: Optional[NeedProfile] = None,
        rerank_question: str = "",
    ) -> list[RetrievalHit]:
        self.ensure_loaded()
        top_k = top_k or self.settings.retrieval_top_k
        industry = (
            profile.industry.value
            if profile is not None and profile.industry.value != "unknown" else ""
        )
        env_topics = _env_topics(query)

        def admissible(chunk: KBChunk) -> bool:
            meta = chunk.metadata
            # 占位痛点（"待调研补充"）没有可引用的数字，进方案就是空话
            if not meta.get("has_numbers") or meta.get("is_placeholder"):
                return False
            # 定性难点走 search_difficulties，不占量化痛点的名额
            if meta.get("kind") == "qualitative":
                return False
            # 「通用环境」痛点跨行业，任何行业的产线/仓库都可能遇到——但只放
            # 客户**提到的那一类**：说了油污就给油污的数据，不能顺手把暗光、
            # 低温也塞进来。没提环境问题就硬塞，和跨行业硬引数据一样是套模板。
            if _is_environmental_pain(meta):
                return _env_topic_of(chunk.title) in env_topics
            # 行业隔离：把物流的"每件包裹 5 元处理费"写进药厂方案，客户一眼就
            # 看出是套模板——宁可这一段留空，也不能跨行业硬引。
            # 无 profile（调试/裸检索）时无从判断行业，不做隔离。
            return not industry or _industry_matches(industry, str(meta.get("industry", "")))

        # 条件放进 where 做预过滤，而不是检索完再筛：先截 top-k 再过滤的话，
        # 符合条件的痛点没排进候选池就再也回不来（rag_eval 实测 E12 家电一条不剩）
        return self.retriever.search(
            PAIN_KB, query, top_k=top_k, where=admissible,
            rerank_question=self.active_question(rerank_question),
        )

    # -- 行业难点（定性）---------------------------------------------------
    def search_difficulties(
        self,
        query: str,
        *,
        top_k: int = 2,
        profile: Optional[NeedProfile] = None,
    ) -> list[RetrievalHit]:
        """行业读码难点：讲清"为什么读不出来、对设备有什么要求"，不带效益数字。

        只在客户行业明确时返回，且只返回**本行业**的——汽配的喷砂、电镀难点
        写进药厂方案，和跨行业硬引痛点数据一样是套模板。行业未知宁可不给。
        """
        self.ensure_loaded()
        if profile is None or profile.industry.value in ("unknown", ""):
            return []
        industry = profile.industry.value

        def admissible(chunk: KBChunk) -> bool:
            meta = chunk.metadata
            return (meta.get("kind") == "qualitative"
                    and _industry_matches(industry, str(meta.get("industry", ""))))

        return self.retriever.search(PAIN_KB, query, top_k=top_k, where=admissible)

    # -- 话术（不是事实）--------------------------------------------------
    def search_styles(
        self, query: str, *, top_k: Optional[int] = None
    ) -> list[RetrievalHit]:
        """检索以往优秀方案的**写法**参考。

        三处刻意与上面三库不同：

        1. **不做业务过滤**。三库的过滤（只留型号页 / 同行业案例 / 带数字的
           痛点）全是为了保证"素材可引用"。写法样本不用来引用，这些规则
           套上去只会把好句子筛掉——别的行业的异议应对写法照样值得学。
        2. **不吃 profile**。行业加权对事实有意义（跨行业引数据 = 套模板），
           对句式没有意义。
        3. **每条命中标死 fact_usable=False**。标记跟着 hit 走而不是只靠
           调用方自觉，这样即使将来有人把它错接到 case_hits 上，
           HarnessContext.kb_text() 也照样会把它排除在事实底本之外。
        """
        if not self.settings.style_enabled:
            return []
        self.ensure_loaded()
        top_k = top_k or self.settings.style_top_k
        hits = self.retriever.search(STYLE_KB, query, top_k=top_k)
        for h in hits:
            h.metadata["fact_usable"] = False
        return hits

    # -- Harness 依赖的知识库事实 -----------------------------------------
    def customer_whitelist(self) -> set[str]:
        return self.manager.customer_whitelist()

    def known_models(self) -> set[str]:
        return self.manager.known_models()


# 客户关注点 → 产品库里能证明该能力的关键词。
# 与 proposal_assembler._CAPABILITY_HINTS 同源：那边用来写"为什么适合"，
# 这边用来判断"配不配当主推"——同一套判据，选型和论证才不会打架。
_CONCERN_EVIDENCE: list[tuple[str, tuple[str, ...]]] = [
    ("速度|节拍|快|效率|高速", ("识别速度", "读取速度", "高速", "节拍", "连续", "帧率")),
    ("OCR|字符|文字|批次号|序列号|生产日期|有效期", ("OCR", "字符")),
    ("模糊|褶皱|磨损|损坏|不良|印刷|污", ("多帧校验", "模糊匹配", "偏移补偿")),
    ("油污|粉尘|腐蚀|恶劣|环境", ("IP6", "加固", "油污", "防水")),
    ("暗|光照|照明|太暗|看不清|黑|反光|眩光|低照度", ("暗光", "补光", "红外")),
    ("低温|高湿|潮湿|结露|冷冻|冷链", ("加固", "低温", "结露")),
    # 不用裸「复核」：真实 M1 条目里的「出货复核」是仓储工序名，不是标签比对能力；
    # 真实 SR400/SR550 写的是「批量扫描」（同时读多张标签，比对由软件完成）
    ("错贴|漏贴|复核|比对|一致|双码|多码", ("多标签", "标签复核", "防错贴", "比对", "批量扫描")),
    ("整托|批量", ("整托", "批量")),
    # GS1：UDI 与药品追溯的码都按 GS1 标准编码（GS1 DataMatrix / GS1-128），
    # v2 资料里 SR550 写的是「GS1-128 输出规则」而不是「UDI」
    ("合规|追溯|UDI|验真|监管|窜货", ("追溯码", "UDI", "核验", "GS1")),
    # 「免手持」里也有「手持」二字：必须排在手持那一行前面，否则免手持的客户反而给手持终端记一项覆盖
    ("免手持|固定|嵌入|台式|桌面", ("固定安装", "固定式", "固定支架", "产线嵌入", "IO")),
    ("续航|轻便|(?<!免)手持", ("电池", "手持", "便携", "mAh")),
    ("对接|WMS|ERP|IO|集成|PLC", ("接口", "网口", "IO", "串口", "Profinet", "ModBus")),
]


# 画像码制 → 条目「识别码制」行里的写法（任一命中即算支持）
_CODE_ALIASES: list[tuple[str, tuple[str, ...]]] = [
    ("汉信", ("汉信码",)),
    (r"PDF\s*417|PDF四一七", ("PDF417", "MicroPDF")),
    ("DotCode", ("DotCode",)),
    ("DPM|点阵|直接零件", ("DPM",)),
    (r"DataMatrix|\bDM\b|得他矩阵", ("DataMatrix",)),
    ("QR|二维码", ("QR",)),
    (r"Code\s*128|GS1-128", ("Code128", "Code 128")),
    ("EAN|UPC", ("EAN", "UPC")),
]


def _unsupported_codes(hit: RetrievalHit, profile: NeedProfile) -> list[str]:
    m = re.search(r"识别码制[：:]\s*(.+)", hit.content)
    if not m:
        return []
    listed = m.group(1).replace(" ", "").upper()
    wanted = " ".join(profile.barcode_types)
    out = []
    for pattern, names in _CODE_ALIASES:
        if re.search(pattern, wanted, re.I) and not any(n.replace(" ", "").upper() in listed for n in names):
            out.append(names[0])
    return out


# 客户点名要的规格 → 条目原文里必须出现的写法（与评测集标注复核同一判据）
_SPEC_REQUIRED: list[tuple[str, str, str]] = [
    ("红外", r"红外(?:辅助)?定位", "红外辅助定位"),
    ("偏移补偿", r"内容偏移补偿", "内容偏移补偿"),
]


def _spec_mismatch(hit: RetrievalHit, profile: NeedProfile) -> str:
    demand = " ".join(profile.concerns)
    for word, pattern, name in _SPEC_REQUIRED:
        if word in demand and not re.search(pattern, hit.content):
            return f"客户要{name}，条目里没有"
    return ""


def _rank_key(h: RetrievalHit) -> tuple[int, float]:
    violated = bool(h.metadata.get("code_mismatch") or h.metadata.get("form_mismatch"))
    return (0 if violated else 1, h.score)


_WANT_FIXED = re.compile(r"免手持|固定式|固定安装|固定读头|产线嵌入|台式|桌面")
_WANT_HANDHELD = re.compile(r"手持|便携|巡检|单手")


def _form_mismatch(hit: RetrievalHit, profile: NeedProfile) -> str:
    """客户明说的设备形态与型号条目不符时返回原因。判据只看条目原文：
    写了手持/屏幕的是手持终端，写了固定安装的是固定式；两样都没写（v2 资料的 M1）不判。"""
    demand = " ".join([profile.scenario.value, *profile.concerns])
    text = hit.title + "\n" + hit.content
    handheld = bool(re.search(r"手持|触摸屏|显示屏|屏幕", text))
    fixed = bool(re.search(r"固定安装|固定式|固定支架|产线嵌入", text)) and not handheld
    if _WANT_FIXED.search(demand) and handheld:
        return "客户要免手持/固定安装，该型号是手持终端"
    if _WANT_HANDHELD.search(demand) and not _WANT_FIXED.search(demand) and fixed:
        return "客户要手持，该型号是固定式"
    return ""


def _capability_coverage(hit: RetrievalHit, profile: NeedProfile) -> tuple[int, int]:
    """该型号覆盖了客户几项关注点 / 关注点总数。

    比对对象是产品库条目全文（含核心参数与差异化能力），
    场景匹配额外算一项——场景对不上，其他都是空谈。
    """
    kb_text = f"{hit.title}\n{hit.content}"
    covered = total = 0

    for concern in profile.concerns:
        for pattern, evidence in _CONCERN_EVIDENCE:
            if not re.search(pattern, concern):
                continue
            total += 1
            if any(w in kb_text for w in evidence):
                covered += 1
            break

    scenario = profile.scenario.value
    if scenario and scenario != "unknown":
        total += 1
        scenarios = str(hit.metadata.get("scenarios", ""))
        core = scenario.replace("识别", "").replace("查询", "").replace("合规", "")
        if scenario in scenarios or (core and core in scenarios):
            covered += 1

    return covered, total


# 痛点库的行业标题 → 需求画像 industry。只收**确实是同一个行业**的写法。
#
# 不能做子串匹配：「汽车」同时是汽车零部件和汽车整车的子串，「药品」是
# 药品流通的子串。rag_eval 实测两处都把别的行业的量化数据塞进了方案——
# 汽配厂（E02/E06/E20）拿到整车总装线的数据；药厂（E01/E16）拿到讲 GSP
# 到货验收的流通企业数据，而 GSP 管的是经营企业，药厂适用的是 GMP。
_PAIN_INDUSTRY_ALIASES: dict[str, tuple[str, ...]] = {
    "电商物流": ("快递物流", "物流", "快递"),
    "药品": ("制药", "药厂"),
    "药品流通": ("医药流通", "医药商业", "药店", "药房"),
    "汽车零部件": ("汽配",),
    "汽车整车": ("整车",),
    "食品饮料": ("食品", "饮料"),
    "医疗器械": ("器械",),
}


def _industry_matches(profile_industry: str, pain_industry: str) -> bool:
    """去掉括号注释后整名相等，或在别名表里。"""
    name = re.sub(r"[（(].*?[)）]", "", pain_industry).strip()
    if not name:
        return False
    return name == profile_industry or name in _PAIN_INDUSTRY_ALIASES.get(profile_industry, ())


def _is_environmental_pain(meta: dict) -> bool:
    """「通用环境」痛点——暗光/油污/粉尘/反光/低温不绑定行业。"""
    industry = str(meta.get("industry", ""))
    return "通用环境" in industry or "跨行业" in industry


# 环境困难的四类，与痛点库「通用环境」的 E1~E4 一一对应。
# 同一组正则既用来识别客户提到了哪类（查 query），也用来判断一条环境痛点
# 属于哪类（查标题）——两边口径一致，才不会出现"提到油污却放行了低温"。
_ENV_TOPICS: list[tuple[str, re.Pattern]] = [
    ("暗光", re.compile(r"暗光|太暗|光照不足|照明不足|灯光|看不清|低照度|暗")),
    ("油污", re.compile(r"油污|油雾|粉尘|灰尘|腐蚀|恶劣环境|环境差")),
    ("反光", re.compile(r"反光|眩光")),
    ("低温", re.compile(r"低温|高湿|潮湿|结露|冷冻|冷链")),
]


def _env_topics(text: str) -> set[str]:
    return {name for name, pattern in _ENV_TOPICS if text and pattern.search(text)}


def _env_topic_of(title: str) -> str:
    # 标题带着行业前缀「通用环境（跨行业）」，只看冒号后面的痛点名
    name = title.split("：", 1)[-1]
    return next((topic for topic, pattern in _ENV_TOPICS if pattern.search(name)), "")


# 「选型速查」表的需求列用的领域词。用固定词表而不是分词，是因为这张表的
# 表述很短（"油污/粉尘/加固环境"），分词会把它切成没有区分度的碎片。
# 不收「单标签」：它就是场景名「单标签识别」本身，收了的话「高速单标签（食品产线）」
# 一行对每个单标签客户都命中，SR300-S10 / SR350 被普遍加权（kb v2 真实 API 评测里
# 它在 30 条失败中排第一）。那一行的要害是「高速」「食品产线」。
_GUIDE_TOKENS = (
    "药品", "追溯码", "查询", "核对", "整托", "批量", "物流", "多标签", "复核",
    "防错贴", "高速", "食品", "产线", "油污", "粉尘", "加固",
    "UDI", "医疗器械", "入门", "主力",
    # v2 资料补充的速查表（固定式读码器、OCR、全码制）
    "嵌入", "固定", "PLC", "IO", "狭小", "紧凑", "高分辨率", "小码", "复杂工况",
    "OCR", "字符", "汉信码", "DotCode", "DPM", "全码制",
    "面扫", "盘点", "收货", "打托",
)


# 速查表行里出现的行业词；画像 industry 包含它才算同一行业（药品 ⊂ 药品流通，食品 ⊂ 食品饮料）
_GUIDE_INDUSTRIES = ("药品", "医疗器械", "食品", "物流")


def _models_from_guide(
    guide: str, profile: Optional[NeedProfile], query: str
) -> dict[str, int]:
    """从「选型速查」表挑出与需求匹配的行，返回 {型号: 命中需求词数}。

    匹配对象用**改写后的 Query**而不是原始画像：Query 已经过同义映射，
    "药品追溯码" 这类词在画像里可能拆散在 industry/barcode_types 里，
    在 Query 里却是连续可比的。
    """
    import re

    blob = query
    if profile is not None:
        blob += " " + " ".join(
            [profile.industry.value, profile.scenario.value, *profile.barcode_types,
             *profile.concerns, profile.budget_range or ""]
        )

    industry = profile.industry.value if profile is not None else ""
    recommended: dict[str, int] = {}
    for line in guide.splitlines():
        if not line.strip().startswith("|"):
            continue
        cells = [c.strip() for c in line.strip().strip("|").split("|")]
        if len(cells) < 2 or cells[0] in ("需求", "---") or set(cells[0]) <= {"-", " "}:
            continue
        need_desc, model_desc = cells[0], cells[1]

        # 行业限定：行写明了行业（「药品追溯码」「医疗器械 UDI」），客户行业对不上就整行不算。
        # 否则查询模板里固定的「标签核对方案」会命中「药品追溯码查询/核对」的「核对」，
        # 这一行的型号对**所有**客户都被加权（kb v2 离线评测里 UDI 客户首推成了 SR300-S10）
        # 只看括号外：「整托批量识别（物流）」「高速单标签（食品产线）」括号里是典型场景，不是行业限制
        row_industries = [t for t in _GUIDE_INDUSTRIES if t in re.sub(r"（.*?）|\(.*?\)", "", need_desc)]
        if row_industries and industry and industry != "unknown"                 and not any(t in industry for t in row_industries):
            continue

        row_tokens = [t for t in _GUIDE_TOKENS if t in need_desc]
        weight = sum(1 for t in row_tokens if t in blob)

        # 预算行：数值落在区间内才算命中
        if profile is not None and profile.budget_range and "预算" in need_desc:
            nums = re.findall(r"\d+", profile.budget_range)
            rng = re.findall(r"\d+", need_desc)
            if nums and len(rng) >= 2 and int(rng[0]) <= int(nums[0]) <= int(rng[1]):
                weight += 1

        if weight <= 0:
            continue
        for model in re.findall(MODEL_PATTERN, model_desc):
            recommended[model] = max(recommended.get(model, 0), weight)
    return recommended
