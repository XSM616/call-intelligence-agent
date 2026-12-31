"""入库脱敏：把以往方案里的客户身份与商业条款抹掉，只留写法。

—— 为什么需要这一层 ——

以往优秀方案是最好的话术参考，但它同时携带三类**不该跨客户流动**的东西：
客户身份（公司名、联系人）、商业条款（报价、折扣、交期）、联系方式。
不脱敏就入库，等于让 A 客户的报价有机会出现在 B 客户的方案里——
而且这类事故往往在方案已经发出去之后才被发现。

—— 与 Harness 拦截的取舍方向相反 ——

Harness 拦截怕**误伤**：兜底话术自己含「报价」、客户预算含「万」，
所以那边是"豁免先于拦截"，宁可漏拦也不能把正常内容拦没。

脱敏反过来，怕**漏网**：
    多脱敏的代价 = 参考文本里少一个词；
    漏脱敏的代价 = 客户数据泄漏。
两者不对等，所以这里一律取宽判据。识别不准就多打码，不赌。

—— 保留占位而不是删除 ——

`报价 25 万` → `报价【金额】`，不是 `报价`。
入库目的是学「怎么写」，句子结构本身就是要学的东西；
直接删词会让句子塌掉，学出来的话术是残的。
"""

from __future__ import annotations

import re
from dataclasses import dataclass, field
from typing import Iterable, Optional

from .person_names import find_contacts

# 占位符——用中括号是为了在参考文本里一眼可辨，不会被误当成真实内容
MASK_ORG = "【客户】"
MASK_PERSON = "【联系人】"
MASK_MONEY = "【金额】"
MASK_CONTACT = "【联系方式】"
MASK_TERM = "【商务条款】"

# 公司名后缀。长的排前面，避免「食品厂」被「厂」抢先匹配掉。
# 这张表刻意做宽——物流/电商类公司简称常常不带「公司/集团」
#（实测 Harness 的拦截正则就漏了「云雀速运」「蓝鲸物流」这类）。
_ORG_SUFFIX = (
    "股份有限公司|有限责任公司|有限公司|集团有限公司|"
    "药业集团|制药集团|医药集团|物流集团|"
    "汽配厂|食品厂|机械厂|化工厂|制药厂|药厂|酒厂|电子厂|服装厂|"
    "配送中心|分拨中心|物流中心|研究院|设计院|"
    "药业|制药|医药|药房|大药房|连锁|"
    "速运|快递|物流|仓储|供应链|"
    "科技|电子|实业|商贸|贸易|机械|电器|化工|能源|电池|"
    "烟草|超市|医院|诊所|器械|集团|公司|企业|工厂|中心|厂"
)
# 末尾再吃一个可选的机构词：`江苏某动力电池厂` 里 `电池` 先命中，
# 不吃这个尾巴就会剩下一个孤零零的「厂」（→ `【客户】厂`）。
# 用可选后缀而不是把「电池厂」「机械厂」逐个补进表里——那是打地鼠。
_ORG_RE = re.compile(rf"([一-龥]{{1,10}}?(?:{_ORG_SUFFIX})(?:厂|公司|集团|中心|店|部)?)")

# 公司名不会以虚词开头。不掐掉的话「…公司**与**永泰食品厂」会整体命中，
# 连接词被一起抹进占位符 → `【客户】【客户】【客户】签了 3 年框架`，
# 句子结构没了；「已在江苏某电池厂落地」同理会连「已在」一起吃掉。
# 而保留占位符（而不是删词）的全部目的就是保住句子结构，
# 所以这里的过度匹配不能按"宁多勿漏"放过——它损害的正是入库要学的东西。
#
# 这张表是启发式的，做不到完备：中文里公司名左边没有可靠的形态边界，
# 正则只能从"上一处匹配结束的地方"往后找。漏掉一两个虚词的后果是
# 占位符多吃一两个字（句子略生硬），**不是泄漏**——方向上是安全的那一侧。
_ORG_LEAD_STOP = ("的与和及或跟同为在给从对向由让被替把是而但则就都也还很更等到再又且并另若如因所之了过着"
                  "已正位于将曾该本其")

# 一个实体被切成相邻两段（`蓝鲸物流` + `分拨中心`）时会连出 `【客户】【客户】`。
# 合并只是可读性——参考文本是拿给 LLM 当few-shot的，重复占位符是噪声。
_DUP_MASK_RE = re.compile(rf"(?:{re.escape(MASK_ORG)}){{2,}}")

# 「万 / 千 / 亿」后面跟量词时是**数量**不是金额：日产 2 万只、日均 8 万票。
# 不排除的话业务规模数字会被一起抹掉，而规模恰恰是话术里最该保留的东西
#（"日均八万票"是论证的前提，抹了整句就没意义了）。
_COUNTER = "票|件|盒|瓶|台|个|人|只|条|箱|支|袋|吨|米|平|㎡|次|单|套|包|卷|张"
_MONEY_RE = re.compile(
    r"[¥￥$]\s*\d+(?:\.\d+)?"                       # 带货币符号，一定是钱
    r"|\d+(?:\.\d+)?\s*(?:万元|千元|元|块钱|块|RMB|rmb)"   # 带货币单位
    rf"|\d+(?:\.\d+)?\s*[亿万千](?!\s*(?:{_COUNTER}))"   # 裸「万/千/亿」，后面不是量词
    r"(?:\s*(?:以内|以下|左右|上下|封顶|起))?"
)
# 折扣与交期。这两样最初漏了，是实测一份真方案时抓出来的——
# 金额都抹干净了，「如年内签约可享 8.5 折，交期 30 天」原样留着。
#
# 它们比金额更该抹：金额还可能是公开定价，折扣和交期是**逐笔谈出来的
# 商务承诺**，跨客户流动的杀伤力更大。而且 Harness 的禁令清单里本来就
# 明写着方案不许出现「折扣/优惠/交期/到货时间」——留在参考文本里等于
# 一边禁止 LLM 写、一边把范例摆在它面前，纯负面。
#
# `折` 的负向前瞻挡住折旧/折射/折叠/折返/折腾这些常见词；
# 交期要求带数字，避免把「交期我们再谈」这种没有实质内容的句子也抹掉。
_TERM_RE = re.compile(
    r"(?:[一二三四五六七八九十]|\d+(?:\.\d+)?)\s*折(?!旧|射|叠|返|腾|扣的)"
    r"|(?:交期|交货期|货期|到货)\s*[约为]?\s*\d+\s*(?:个)?\s*(?:天|周|月|工作日)"
    r"|\d+\s*(?:个)?\s*(?:天|周|月|工作日)\s*(?:内)?\s*(?:交货|到货|交付|发货)"
)

# 手机号 / 座机 / 邮箱
_CONTACT_RE = re.compile(
    r"(?:1[3-9]\d{9})"
    r"|(?:0\d{2,3}-?\d{7,8})"
    r"|(?:[A-Za-z0-9._%+-]+@[A-Za-z0-9.-]+\.[A-Za-z]{2,})"
)


@dataclass
class RedactionReport:
    """脱敏留痕。入库时记下来——出了事要能回答"这份文档抹了什么"。"""

    orgs: list[str] = field(default_factory=list)
    persons: list[str] = field(default_factory=list)
    money: list[str] = field(default_factory=list)
    contacts: list[str] = field(default_factory=list)
    terms: list[str] = field(default_factory=list)
    """折扣与交期。与金额分开记：出事故时"漏了个报价"和"漏了个折扣"
    要采取的动作不一样，混在一个计数里就问不出来了。"""

    @property
    def total(self) -> int:
        return (len(self.orgs) + len(self.persons) + len(self.money)
                + len(self.contacts) + len(self.terms))

    def to_dict(self) -> dict:
        return {
            "orgs": sorted(set(self.orgs)),
            "persons": sorted(set(self.persons)),
            "money_count": len(self.money),
            "contacts_count": len(self.contacts),
            "terms_count": len(self.terms),
            "total": self.total,
        }

    def merge(self, other: "RedactionReport") -> None:
        """并入另一份留痕。

        提供这个方法而不是让调用方逐字段 extend：逐字段抄一遍的写法
        在加字段时必然漏（本模块加 `terms` 时就漏了一次，表现为文本
        抹干净了但账上是 0 —— 掩码正确、留痕说谎，比直接报错更难发现）。
        """
        for name in self.__dataclass_fields__:
            getattr(self, name).extend(getattr(other, name))

    def summary(self) -> str:
        parts = []
        if self.orgs:
            parts.append(f"公司名 {len(set(self.orgs))}")
        if self.persons:
            parts.append(f"联系人 {len(set(self.persons))}")
        if self.money:
            parts.append(f"金额 {len(self.money)}")
        if self.contacts:
            parts.append(f"联系方式 {len(self.contacts)}")
        if self.terms:
            parts.append(f"商务条款 {len(self.terms)}")
        return "、".join(parts) or "无"


def redact(
    text: str,
    *,
    keep: Iterable[str] = (),
    extra_orgs: Iterable[str] = (),
) -> tuple[str, RedactionReport]:
    """脱敏。返回 (脱敏后文本, 留痕)。

    keep       ：不脱敏的名字。**本公司名必须放进来**——把卖方自己的名字
                 抹掉，参考文本会变得莫名其妙（"【客户】的 SR550"）。
    extra_orgs ：额外的精确匹配词典。后缀正则再宽也会漏（"云雀""蓝鲸"没后缀），
                 所以调用方应当把知识库里已知的客户名喂进来兜底。
    """
    report = RedactionReport()
    keep_set = {k.strip() for k in keep if k and k.strip()}

    def _protected(name: str) -> bool:
        return any(k in name or name in k for k in keep_set)

    # 1) 后缀正则先跑，再跑词典——顺序不能反。
    #    词典里常是简称（"云雀""蓝鲸"），先替换会把「云雀速运」切成
    #    `【客户】速运`：占位符里的方括号不在汉字区间，后缀正则再也接不上
    #    前面的字，剩下的「速运」就永远留在文本里了。
    def _sub_org(m: re.Match) -> str:
        name = m.group(1)
        lead = ""
        while len(name) > 2 and name[0] in _ORG_LEAD_STOP:
            lead, name = lead + name[0], name[1:]
        if _protected(name):
            return lead + name
        report.orgs.append(name)
        return lead + MASK_ORG

    text = _ORG_RE.sub(_sub_org, text)

    # 2) 词典兜住没有后缀的简称（"云雀""蓝鲸"这类正则看不见的）
    for org in sorted({o.strip() for o in extra_orgs if o and o.strip()},
                      key=len, reverse=True):
        if _protected(org) or org not in text:
            continue
        report.orgs.append(org)
        text = text.replace(org, MASK_ORG)

    # 3) 联系方式——放在人名之前，避免邮箱里的字母被当成人名的一部分
    def _sub_contact(m: re.Match) -> str:
        report.contacts.append(m.group(0))
        return MASK_CONTACT

    text = _CONTACT_RE.sub(_sub_contact, text)

    # 4) 人名（姓 + 称呼），复用与 Harness 串客户拦截同源的判据
    for person in find_contacts(text):
        if _protected(person):
            continue
        report.persons.append(person)
        text = text.replace(person, MASK_PERSON)

    # 5) 折扣与交期——必须排在金额**之前**。
    #    「8.5 折」里的 `8.5` 会被金额正则的裸数字分支盯上吗？不会（后面不是
    #    万/千/亿/元），但「优惠 2 万元，交期 30 天」这类句子里两条规则会争抢
    #    同一段数字；先抹条款，剩下的才交给金额，顺序固定下来结果才可复现。
    def _sub_term(m: re.Match) -> str:
        report.terms.append(m.group(0))
        return MASK_TERM

    text = _TERM_RE.sub(_sub_term, text)

    # 6) 金额——最后做，前面的替换可能带出新的数字上下文
    def _sub_money(m: re.Match) -> str:
        report.money.append(m.group(0))
        return MASK_MONEY

    text = _MONEY_RE.sub(_sub_money, text)

    return _DUP_MASK_RE.sub(MASK_ORG, text), report


def redact_document(text: str, settings=None, known_customers: Optional[Iterable[str]] = None):
    """按项目配置脱敏：自动保留本公司名，自动带上知识库已知客户名词典。"""
    from .config import get_settings

    settings = settings or get_settings()
    keep = [settings.company_name, settings.product_family]
    return redact(text, keep=keep, extra_orgs=known_customers or ())
