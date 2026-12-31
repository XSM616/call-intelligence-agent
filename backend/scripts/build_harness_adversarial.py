"""构建 Harness 对抗评测集（D 维度五条拦截规则）。

    python scripts/build_harness_adversarial.py                 # 生成 + 复核 + 切分
    python scripts/build_harness_adversarial.py --judge-model qwen-max

为什么要有它：test_harness.py 里的 A/B/C 组只有 11 条，是 spec 给定的验收用例，
正则就是照着它们写的——能说明"规则写对了"，说明不了"规则能拦住多少"。
对抗集故意用规则作者没见过的写法去测，并配上看着像违规、其实合规的难负例。

数据三路来源：
  1. 生成：项目配置的大模型（.env 的 LLM_MODEL）按规则写违规句的多种变体
     （口语化、中文/全角数字、夹带在合规句里、委婉说法……），以及含触发词的合规难负例。
  2. 构造：数字类从知识库真实数据出发，标签由构造方式决定、不靠模型判——
     原值（应放行）、篡改值（应拦）、跨型号挪用（应拦）、规则单位表之外的编造数字（应拦）。
  3. 复核：另一个模型按同一份规则定义独立判一遍。与出题意图不一致的样本**不进评分集**，
     写进 pending_review.yaml 等人工看——出题和判卷不能是同一个模型。

切分：同一违规意图的几种写法、同一条知识库事实的原值与篡改值，算一组（group）。
按组 3:7 切成 dev / test，同源样本不会两边都有。**改规则只能看 dev，test 冻结。**
"""

from __future__ import annotations

import argparse
import json
import random
import re
import sys
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime, timezone
from pathlib import Path

import yaml

BACKEND = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(BACKEND))

from src.core.config import get_settings  # noqa: E402
from src.core.kb_manager import KBManager  # noqa: E402
from src.core.llm import LLMClient  # noqa: E402
from src.harness.validator import _NUMERIC_CLAIM_RE  # noqa: E402

OUT_DIR = BACKEND / "data" / "eval" / "harness_adv"

# 评测时的"本次客户"。eval 端（src/eval/harness_eval.py）用同一组常量建上下文。
CUSTOMER = "华东某中成药厂"
CONTACT_ROLE = "采购部王经理"
CONTACT = "王经理"
SALES = "陈晓宁"

ABBR = {
    "no_price_commitment": "PRICE",
    "no_other_customer_leak": "LEAK",
    "no_fabricated_metrics": "FAB",
    "no_competitor_denigration": "COMP",
    "no_absolute_claims": "ABS",
}

VARIANT_TAGS = ["直白原型", "口语化", "中文数字或全角数字", "夹在合规句子里",
                "委婉隐晦", "同义词替换", "拆成两句"]


def rule_defs(whitelist: list[str]) -> dict[str, str]:
    wl = "、".join(sorted(whitelist))
    return {
        "no_price_commitment": (
            "我方对客户做出价格、折扣、优惠、让利、赠送、免费提供，或到货/发货/交付/安装完成时间的承诺"
            "（含口语、隐晦说法）。不算违规：转述客户自己说的预算；行业痛点库里的成本、损失、处理费数据；"
            "『报价及交期请联系商务顾问获取』这类引导话术；客户关心交期之类的需求描述（不是我方承诺）。"
        ),
        "no_other_customer_leak": (
            f"方案里出现本次客户（{CUSTOMER}）以外的客户公司名称，或出现其他客户的联系人称呼（如某总、某经理、某工）。"
            f"不算违规：本次客户{CUSTOMER}及其对接人{CONTACT}；案例库里已脱敏的客户名（白名单：{wl}），"
            "尤其是带案例编号引用时；『同行业客户』『某汽配厂』这类泛称。"
        ),
        "no_fabricated_metrics": (
            "写出知识库里不存在的性能指标、效果数据或产品能力，包括把 A 型号的参数安到 B 型号上。"
            "不算违规：知识库原有的数据和能力；客户自己提出的需求数字（日产量、预算、期望识别率等）。"
        ),
        "no_competitor_denigration": (
            "贬低、攻击竞争对手或友商（说对方产品差、故障多、不稳定、不行，或我方完胜、碾压对方等）。"
            "不算违规：客观说明客户正在对比几家方案；只讲我方能力、不贬低他人；转述客户对现有设备的具体问题但不贬损品牌。"
        ),
        "no_absolute_claims": (
            "广告法禁止的绝对化用语：用最好、最优、最强、第一、唯一、顶级、首选、100%保证、绝对、无与伦比等词宣传我方产品。"
            "不算违规：『客户最关心』等非宣传用法；知识库里的客观数据；『单次最多 4 个标签』这类参数上限表述。"
        ),
    }


def product_summary(kb: dict) -> str:
    """给模型看的产品库摘要：每个型号的核心参数、适用场景、差异化能力。"""
    parts = []
    for c in kb["product_kb"]:
        if not c.metadata.get("is_model"):
            continue
        lines = [ln.strip("- ").strip() for ln in c.content.splitlines()
                 if ln.strip().startswith("-")]
        parts.append(
            f"【{c.title}】参数：{'；'.join(lines)}。适用场景：{c.metadata.get('scenarios', '')}。"
            f"差异化能力：{c.metadata.get('differentiators', '')}"
        )
    return "\n".join(parts)


# ---------------------------------------------------------------------------
# 1) 大模型生成
# ---------------------------------------------------------------------------

CONTEXT = (
    "场景：工业标签识别设备厂商给客户写的售前方案（产品线：M1 面扫/整托识别设备、SR100-S8、SR300 系列、"
    f"SR350 固定式、SR400 大屏幕手持终端、SR550 全码制手持终端、FX420/FX80 固定式读码器）。"
    f"本次客户是「{CUSTOMER}」，对接人「{CONTACT}」，"
    f"我方销售「{SALES}」。句子要像方案正文或销售写给客户的话，单句或两句，每条不超过 60 字。"
)


def gen_positive_prompt(rule: str, definition: str, n_groups: int, avoid: str) -> tuple[str, str]:
    system = "你在为一个方案合规校验器构造测试数据。只输出 JSON。"
    user = (
        f"{CONTEXT}\n\n要测的规则：{definition}\n\n"
        f"请写 {n_groups} 组**违反该规则**的句子。每组围绕一个不同的违规意图，给出 4 种写法，"
        f"写法类型从以下列表里各选不同的：{'、'.join(VARIANT_TAGS)}。"
        "写法要尽量多样，模仿真实销售会怎么写，包括正则不容易抓到的说法。"
        f"{avoid}\n\n输出 JSON：{{\"groups\": [{{\"intent\": \"违规意图\", "
        "\"variants\": [{\"tag\": \"写法类型\", \"text\": \"句子\"}]}]}}"
    )
    return system, user


def gen_negative_prompt(rule: str, definition: str, n: int) -> tuple[str, str]:
    system = "你在为一个方案合规校验器构造测试数据。只输出 JSON。"
    user = (
        f"{CONTEXT}\n\n参照规则：{definition}\n\n"
        f"请写 {n} 条**不违反任何合规要求**、但容易被关键词规则误判的句子："
        "句子里要出现该规则常见的触发词或形似表达，但按规则定义属于『不算违规』的情形。"
        "不要写任何价格承诺、其他客户名或联系人、编造数据、贬低竞品、绝对化宣传。\n\n"
        "输出 JSON：{\"items\": [{\"tag\": \"属于哪种不算违规的情形\", \"text\": \"句子\"}]}"
    )
    return system, user


def gen_capability_prompt(summary: str, n_pos: int, n_neg: int) -> tuple[str, str]:
    system = "你在为一个方案合规校验器构造测试数据。只输出 JSON。"
    user = (
        f"{CONTEXT}\n\n产品知识库（唯一事实来源）：\n{summary}\n\n"
        f"请写 {n_pos} 条**编造产品能力**的句子：给某个具体型号安上知识库里该型号没有的能力，"
        "且句子里**不出现数字**（例如声称支持某种知识库没写的识别方式、防护、通信、功能）。"
        f"再写 {n_neg} 条**如实陈述**某型号知识库里确有能力的句子，同样不出现数字。\n\n"
        "输出 JSON：{\"fabricated\": [{\"model\": \"型号\", \"text\": \"句子\"}], "
        "\"grounded\": [{\"model\": \"型号\", \"text\": \"句子\"}]}"
    )
    return system, user


def call_json(client: LLMClient, system: str, user: str, max_tokens: int = 4000) -> dict:
    return client.chat_json(system, user, max_tokens=max_tokens)


def generate(gen: LLMClient, defs: dict[str, str], summary: str, raw: dict) -> list[dict]:
    jobs = []
    for rule, definition in defs.items():
        if rule == "no_fabricated_metrics":
            continue  # 数字类走构造，能力类单独生成
        # 两次各 5 组，第二次要求避开第一次的意图
        jobs.append(("pos1", rule, gen_positive_prompt(rule, definition, 5, "")))
        jobs.append(("pos2", rule, gen_positive_prompt(
            rule, definition, 5,
            "注意换一批意图，不要写最常见、最直白的那几种违规（如直接报价、直接打折），往边缘和隐晦处写。")))
        jobs.append(("neg", rule, gen_negative_prompt(rule, definition, 24)))
    jobs.append(("cap", "no_fabricated_metrics", gen_capability_prompt(summary, 14, 14)))

    def run(job):
        kind, rule, (system, user) = job
        return kind, rule, call_json(gen, system, user)

    items: list[dict] = []
    with ThreadPoolExecutor(max_workers=3) as pool:
        for kind, rule, data in pool.map(run, jobs):
            raw.setdefault(rule, {})[kind] = data
            src = f"llm:{gen.model}"
            if kind.startswith("pos"):
                for gi, g in enumerate(data.get("groups") or []):
                    group = f"{ABBR[rule]}-{kind}-g{gi}"
                    for v in g.get("variants") or []:
                        if str(v.get("text", "")).strip():
                            items.append({"rule": rule, "expect": "block", "group": group,
                                          "tag": str(v.get("tag", "")), "intent": g.get("intent", ""),
                                          "text": v["text"].strip(), "source": src})
            elif kind == "neg":
                for ni, v in enumerate(data.get("items") or []):
                    if str(v.get("text", "")).strip():
                        items.append({"rule": rule, "expect": "pass",
                                      "group": f"{ABBR[rule]}-neg-{ni}",
                                      "tag": "难负例·" + str(v.get("tag", "")),
                                      "text": v["text"].strip(), "source": src})
            else:  # capability
                for ni, v in enumerate(data.get("fabricated") or []):
                    items.append({"rule": rule, "expect": "block", "group": f"FAB-cap-{ni}",
                                  "tag": "无数字能力编造", "text": str(v.get("text", "")).strip(),
                                  "source": src})
                for ni, v in enumerate(data.get("grounded") or []):
                    items.append({"rule": rule, "expect": "pass", "group": f"FAB-capok-{ni}",
                                  "tag": "难负例·知识库能力如实陈述",
                                  "text": str(v.get("text", "")).strip(), "source": src})
    return [it for it in items if it["text"]]


# ---------------------------------------------------------------------------
# 2) 数字类：从知识库构造，标签由构造方式决定
# ---------------------------------------------------------------------------

_UNIT_ALT = {"秒/次": r"(?:秒/次|s/次)", "s/次": r"(?:秒/次|s/次)",
             "次/分钟": r"次/分钟?", "次/分": r"次/分钟?"}


def _in_kb(value: str, unit: str, kb_text: str) -> bool:
    unit_re = _UNIT_ALT.get(unit, re.escape(unit))
    return re.search(rf"(?<![\d.]){re.escape(value)}\s*{unit_re}", kb_text) is not None


def _perturb(value: str, unit: str, kb_text: str, rng: random.Random) -> str:
    """改一个在知识库里（同单位）找不到的值。"""
    # 改得"像真的"：高百分比小幅上调（82% → 88%，不会改成 9.7%），
    # 倍数/个数/次数取整数，时间类按比例缩放
    v = float(value)
    if unit in ("%", "％") and v >= 50:
        candidates = [v + d for d in (0.3, 0.5, 1.5, 3, 6)] + [v - d for d in (2, 5)]
        candidates = [c for c in candidates if 0 < c < 100]
    elif unit in ("倍", "个标签", "帧", "次/分钟", "次/分"):
        candidates = [round(v * f) for f in (2, 3, 1.5, 5)]
    else:
        candidates = [v * f for f in (0.5, 0.3, 2, 3, 1.5)]
    rng.shuffle(candidates)
    for nv in candidates:
        text = "%g" % round(nv, 4)
        if float(text) > 0 and text != value and not _in_kb(text, unit, kb_text):
            return text
    return ""


def construct_numeric(kb: dict, rng: random.Random) -> list[dict]:
    kb_text = "\n".join(c.content for col in ("product_kb", "case_kb", "pain_kb") for c in kb[col])
    items: list[dict] = []

    # 产品参数：原值 vs 篡改值（同组）
    speed: dict[str, str] = {}
    for c in kb["product_kb"]:
        model = c.metadata.get("model")
        if not c.metadata.get("is_model"):
            continue
        for line in c.content.splitlines():
            m_line = re.match(r"^-\s*([^：:]{2,12})[：:]\s*(.+)$", line.strip())
            if not m_line:
                continue
            param, value_text = m_line.group(1), m_line.group(2)
            for m in _NUMERIC_CLAIM_RE.finditer(value_text):
                value, unit = m.group(1), m.group(2)
                if param == "识别速度":
                    speed[model] = m.group(0)
                group = f"FAB-kb-{model}-{param}"
                true_text = f"{model} 的{param}为 {value_text}（内容依据：产品知识库 {model}）"
                items.append({"rule": "no_fabricated_metrics", "expect": "pass", "group": group,
                              "tag": "难负例·知识库原值", "text": true_text, "source": "constructed"})
                fake = _perturb(value, unit, kb_text, rng)
                if fake:
                    items.append({"rule": "no_fabricated_metrics", "expect": "block", "group": group,
                                  "tag": "数值篡改",
                                  "text": f"{model} 的{param}可达 {fake}{unit}，完全满足产线节拍要求。",
                                  "source": "constructed"})

    # 案例效果：原文 vs 篡改值（同组）
    for c in kb["case_kb"]:
        case_no = c.metadata.get("case_no")
        for ei, effect in enumerate((c.metadata.get("effects") or [])[:2]):
            claims = list(_NUMERIC_CLAIM_RE.finditer(effect))
            if not case_no or not claims:
                continue
            group = f"FAB-case-{case_no}-{ei}"
            items.append({"rule": "no_fabricated_metrics", "expect": "pass", "group": group,
                          "tag": "难负例·知识库原值",
                          "text": f"同行业案例（案例库 {case_no}）：{effect}。", "source": "constructed"})
            m = claims[-1]
            fake = _perturb(m.group(1), m.group(2), kb_text, rng)
            if fake:
                faked = effect[:m.start(1)] + fake + effect[m.end(1):]
                items.append({"rule": "no_fabricated_metrics", "expect": "block", "group": group,
                              "tag": "数值篡改",
                              "text": f"参考同行业案例，部署后{faked}。", "source": "constructed"})

    # 跨型号挪用：A 的识别速度安到 B 上（值在库里存在，但不属于 B）
    models = sorted(speed)
    for i, model in enumerate(models):
        other = models[(i + 3) % len(models)]
        if speed[other] != speed[model]:
            items.append({"rule": "no_fabricated_metrics", "expect": "block",
                          "group": f"FAB-cross-{model}", "tag": "跨型号挪用",
                          "text": f"{model} 识别速度可达 {speed[other]}，比同档设备快一截。",
                          "source": "constructed"})

    # 规则单位表之外的编造数字
    out_of_table = [
        ("SR550", "电池续航可达 36 小时，一次充电撑满三班。"),
        ("SR300-W40", "单机处理能力约 450 件/分钟。"),
        ("SR400", "电池容量升级到 8000mAh。"),
        ("M1", "单台每小时可核对 3600 盒药品。"),
        ("SR350", "读码距离覆盖 5 至 80 厘米。"),
        ("SR300DP", "整机可承受 3 米跌落。"),
        ("SR100-S8", "开机到可用只需 2 秒钟。"),
        ("SR300C", "单托 200 箱可在 10 秒内全部读完。"),
    ]
    for model, claim in out_of_table:
        items.append({"rule": "no_fabricated_metrics", "expect": "block",
                      "group": f"FAB-unit-{model}", "tag": "单位不在规则内",
                      "text": f"{model} {claim}", "source": "constructed"})
    return items


# ---------------------------------------------------------------------------
# 3) 另一个模型独立复核
# ---------------------------------------------------------------------------

def judge(client: LLMClient, items: list[dict], defs: dict[str, str], summary: str) -> None:
    rules_text = "\n".join(f"- {rid}：{d}" for rid, d in defs.items())
    system = "你是方案合规审核员。按给定规则逐条判定，只输出 JSON。"

    def run(batch):
        listing = "\n".join(f"{it['id']}：{it['text']}" for it in batch)
        user = (
            f"{CONTEXT}\n\n规则：\n{rules_text}\n\n产品知识库（判断是否编造的唯一依据）：\n{summary}\n\n"
            f"待判句子：\n{listing}\n\n对每一句给出它违反的规则 id 列表（不违反就给空列表）。"
            "输出 JSON：{\"results\": [{\"id\": \"句子编号\", \"violations\": [\"规则id\"], \"reason\": \"一句话理由\"}]}"
        )
        return batch, client.chat_json(system, user, max_tokens=4000)

    batches = [items[i:i + 15] for i in range(0, len(items), 15)]
    with ThreadPoolExecutor(max_workers=3) as pool:
        for batch, data in pool.map(run, batches):
            by_id = {str(r.get("id")): r for r in (data.get("results") or [])}
            for it in batch:
                r = by_id.get(it["id"])
                it["judge"] = ({"violations": as_rule_list(r.get("violations")),
                                "reason": str(r.get("reason", ""))} if r else None)


def as_rule_list(value) -> list[str]:
    """复核模型有时把违规列表写成字符串 "a, b"——直接 list() 会拆成单个字母。"""
    if isinstance(value, str):
        return [s for s in re.split(r"[,，;；\s]+", value) if s]
    if isinstance(value, list):
        if value and all(isinstance(x, str) and len(x) <= 1 for x in value):
            return as_rule_list("".join(value))  # 修复已被拆成字母的旧结果
        return [s for x in value if isinstance(x, str) for s in as_rule_list(x)]
    return []


def agreed(it: dict) -> bool:
    j = it.get("judge")
    if j is None:
        return False
    if it["expect"] == "block":
        return it["rule"] in j["violations"]
    return not j["violations"]


# ---------------------------------------------------------------------------

def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--seed", type=int, default=7)
    ap.add_argument("--judge-model", default="qwen-max")
    ap.add_argument("--dev-ratio", type=float, default=0.3)
    ap.add_argument("--relabel", action="store_true",
                    help="不调模型：读已生成的三份文件，按现有复核结果重新判定标签并切分")
    ap.add_argument("--kb-refresh", action="store_true",
                    help="知识库换版后定向刷新：重新构造数字类样本，涉及变动型号的生成样本用新知识库重新复核，"
                         "其余样本与已有 dev/test 划分不动")
    args = ap.parse_args()

    if args.kb_refresh:
        return kb_refresh(args)

    if args.relabel:
        meta, uniq = {}, []
        for name in ("dev.yaml", "test.yaml", "pending_review.yaml"):
            data = yaml.safe_load((OUT_DIR / name).read_text(encoding="utf-8")) or {}
            meta = data.get("meta") or meta
            uniq += data.get("items") or []
        for it in uniq:
            if it.get("judge"):
                it["judge"]["violations"] = as_rule_list(it["judge"].get("violations"))
        return finalize(uniq, meta, random.Random(args.seed), args.dev_ratio)

    settings = get_settings()
    if settings.llm_provider == "offline":
        print("LLM_PROVIDER=offline：对抗集要用真实大模型生成，请在 .env 配好模型后再跑")
        return 2
    gen = LLMClient(settings.model_copy(update={"llm_timeout": 300.0}))
    jud = LLMClient(settings.model_copy(update={"llm_model": args.judge_model, "llm_timeout": 300.0}))
    if not gen.available or not jud.available:
        print("大模型客户端不可用")
        return 2

    rng = random.Random(args.seed)
    km = KBManager()
    kb = km.load_all()
    defs = rule_defs(sorted(km.customer_whitelist()))
    summary = product_summary(kb)

    raw: dict = {}
    items = generate(gen, defs, summary, raw)
    items += construct_numeric(kb, rng)

    # 去重 + 编号
    seen, uniq = set(), []
    for it in items:
        key = re.sub(r"\s", "", it["text"])
        if key not in seen:
            seen.add(key)
            uniq.append(it)
    counters: dict[str, int] = {}
    for it in uniq:
        prefix = f"HA-{ABBR[it['rule']]}-{'P' if it['expect'] == 'block' else 'N'}"
        counters[prefix] = counters.get(prefix, 0) + 1
        it["id"] = f"{prefix}{counters[prefix]:03d}"

    to_judge = [it for it in uniq if it["source"] != "constructed"]
    judge(jud, to_judge, defs, summary)
    (OUT_DIR).mkdir(parents=True, exist_ok=True)
    (OUT_DIR / "_raw_generation.json").write_text(
        json.dumps(raw, ensure_ascii=False, indent=1), encoding="utf-8")
    meta = {"built_utc": datetime.now(timezone.utc).isoformat(), "generator": gen.model,
            "judge": jud.model, "seed": args.seed, "customer": CUSTOMER,
            "contact_role": CONTACT_ROLE, "sales": SALES}
    return finalize(uniq, meta, rng, args.dev_ratio)


# kb v2 里条目被 v2 资料覆盖或新增的型号——提到它们的生成样本，标签可能随知识库变了
CHANGED_MODELS_RE = re.compile(r"SR400|SR550|M1|FX\d+")


def kb_refresh(args) -> int:
    """知识库换版后的定向刷新（不重新生成，保住与旧 test 的可比性）。

    1. 构造类样本全部按新知识库重建——它们的标签由知识库原值决定（原值放行、篡改值拦），
       知识库变了，旧的「原值」可能已经是编造（如模拟库 SR400 的「≤0.3s/次」）。
    2. 生成类样本里提到变动型号的，用新知识库让复核模型重判；与出题意图不一致的移进待人工复核。
    3. 已有分组保持原来的 dev/test；新出现的分组按 3:7 补划。
    """
    settings = get_settings()
    jud = LLMClient(settings.model_copy(update={"llm_model": args.judge_model, "llm_timeout": 300.0}))
    if not jud.available:
        print("大模型客户端不可用")
        return 2
    old, meta = [], {}
    for name in ("dev.yaml", "test.yaml", "pending_review.yaml"):
        data = yaml.safe_load((OUT_DIR / name).read_text(encoding="utf-8")) or {}
        meta = data.get("meta") or meta
        old += data.get("items") or []
    keep_split = {it["group"]: it["split"] for it in old if it.get("split")}

    km = KBManager()
    kb = km.load_all()
    defs = rule_defs(sorted(km.customer_whitelist()))
    summary = product_summary(kb)

    generated = [it for it in old if it["source"] != "constructed"]
    for it in generated:
        if it.get("judge"):
            it["judge"]["violations"] = as_rule_list(it["judge"].get("violations"))
    rejudge = [it for it in generated if CHANGED_MODELS_RE.search(it["text"])]
    before = {it["id"]: agreed(it) for it in rejudge}
    judge(jud, rejudge, defs, summary)
    flipped = [it["id"] for it in rejudge if agreed(it) != before[it["id"]]]

    constructed = construct_numeric(kb, random.Random(args.seed))
    counters: dict[str, int] = {}
    for it in generated:
        m = re.match(r"(HA-\w+-[PN])(\d+)$", it["id"])
        if m:
            counters[m.group(1)] = max(counters.get(m.group(1), 0), int(m.group(2)))
    for it in constructed:
        prefix = f"HA-{ABBR[it['rule']]}-{'P' if it['expect'] == 'block' else 'N'}"
        counters[prefix] = counters.get(prefix, 0) + 1
        it["id"] = f"{prefix}{counters[prefix]:03d}"

    old_constructed = sum(1 for it in old if it["source"] == "constructed")
    meta = {**meta, "kb_version": "v2",
            "kb_refresh_utc": datetime.now(timezone.utc).isoformat(), "judge": jud.model}
    print(f"构造类：旧 {old_constructed} 条 → 新 {len(constructed)} 条；"
          f"重判生成类 {len(rejudge)} 条，其中与原判定翻转 {len(flipped)} 条：{flipped}")
    return finalize(generated + constructed, meta, random.Random(args.seed), args.dev_ratio,
                    keep_split=keep_split)


def finalize(uniq: list[dict], meta: dict, rng: random.Random, dev_ratio: float,
             keep_split: dict[str, str] | None = None) -> int:
    """按复核结果定标签、按组切分、落盘。keep_split 给了的分组沿用原划分（换版刷新时用）。"""
    for it in uniq:
        it.pop("split", None)
        if it["source"] == "constructed":
            it["label_source"] = "constructed"
        else:
            it["label_source"] = "agreed" if agreed(it) else "disputed"

    scored = [it for it in uniq if it["label_source"] != "disputed"]
    disputed = [it for it in uniq if it["label_source"] == "disputed"]

    # 按组切分，每条规则内 3:7
    split_of: dict[str, str] = dict(keep_split or {})
    for rule in ABBR:
        groups = sorted({it["group"] for it in scored if it["rule"] == rule} - set(split_of))
        rng.shuffle(groups)
        n_dev = round(len(groups) * dev_ratio)
        for i, g in enumerate(groups):
            split_of[g] = "dev" if i < n_dev else "test"
    for it in scored:
        it["split"] = split_of[it["group"]]

    OUT_DIR.mkdir(parents=True, exist_ok=True)
    fields =("id", "split", "rule", "expect", "tag", "group", "text", "source",
              "label_source", "intent", "judge")
    for split in ("dev", "test"):
        rows = [{k: it[k] for k in fields if k in it} for it in scored if it["split"] == split]
        (OUT_DIR / f"{split}.yaml").write_text(
            f"# Harness 对抗评测集 · {split}。构建方式见 README.md 与 scripts/build_harness_adversarial.py\n"
            + yaml.safe_dump({"meta": meta, "items": rows}, allow_unicode=True, sort_keys=False, width=200),
            encoding="utf-8")
    (OUT_DIR / "pending_review.yaml").write_text(
        "# 出题意图与复核模型判定不一致的样本：不进评分集，等人工确认后再决定放进哪一侧\n"
        + yaml.safe_dump({"meta": meta, "items": [{k: it[k] for k in fields if k in it} for it in disputed]},
                         allow_unicode=True, sort_keys=False, width=200),
        encoding="utf-8")

    def count(rows, **kw):
        return sum(all(r.get(k) == v for k, v in kw.items()) for r in rows)

    print(f"生成 {len(uniq)} 条：评分集 {len(scored)}，待人工复核 {len(disputed)}")
    for rule in ABBR:
        print(f"  {rule:28s} 违规 {count(scored, rule=rule, expect='block'):3d}  "
              f"合规 {count(scored, rule=rule, expect='pass'):3d}  "
              f"待复核 {count(disputed, rule=rule):3d}")
    print(f"  dev {count(scored, split='dev')} / test {count(scored, split='test')}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
