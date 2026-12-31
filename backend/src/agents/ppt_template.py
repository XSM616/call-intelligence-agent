"""参考 PPT 模板分析：把模板里的版式映射到本项目的六种页面角色。

—— 为什么要有这一层 ——

原来的渲染是 `Presentation()` 开一张空白，再用 `Cm()` 绝对坐标画矩形和文本框，
样式（配色、字号、字体）全部写死在 `config/ppt_templates/layouts.yaml`。
后果是换公司模板 = 改 YAML，而且母版、logo、页眉页脚这些根本用不上。

这一层让渲染改为**基于模板的版式**：`Presentation(公司模板.pptx)` 之后，
把内容填进模板自带版式的**占位符**里，字体/配色/logo/页眉页脚全部天然继承。

—— 与 PPTAgent 的取舍 ——

PPTAgent（arXiv 2501.03936）的做法是：把参考 PPT 每页渲染成图 → 图像 embedding
聚类 → LLM 给每簇抽一份 `content_schema` → 生成时选簇、填 schema、让 LLM 写编辑
代码在模板页副本上执行。能力更强：**任意** PPT 都能当参考，哪怕作者没用占位符、
全是手画文本框。

本模块走的是**占位符结构匹配**，不用 LLM、不渲染图、不做聚类。理由三条：

  1. 占位符是 PPT 格式里**本来就有的结构化信息**，就是设计给这件事的。
     标准模板（含 Office/WPS 自带与绝大多数公司模板）都带完整占位符，
     直接读比"渲染成图再猜回来"稳得多，也快得多。
  2. 项目哲学是能用规则就不用 LLM（query_rewriter 同理）——规则可复现、可测试，
     不会因为模型抽风就换个版式。
  3. PPTAgent 那套要 LibreOffice 渲染 + 图像 embedding 模型 + 多轮 LLM，
     会直接打破"开发机零配置也能跑通全链路"。

代价说清楚：**模板必须用了占位符**。全是手画文本框的模板匹配不到版式，
这时回落到原来的绝对坐标画法——仍然继承母版背景与 logo，只是版式不跟模板走。
"""

from __future__ import annotations

import logging
import shutil
from dataclasses import dataclass, field
from pathlib import Path
from typing import Optional

logger = logging.getLogger(__name__)

# 本项目的页面角色 → 需要的占位符组合
COVER = "cover"
SECTION = "section_transition"
CONTENT = "content"
TITLE_ONLY = "title_only"
BLANK = "blank"

# python-pptx 的占位符类型名（str(ph.type) 形如 "CENTER_TITLE (0)"）
_TITLE_TYPES = {"TITLE", "CENTER_TITLE", "VERTICAL_TITLE"}
_BODY_TYPES = {"BODY", "OBJECT", "SUBTITLE", "VERTICAL_BODY", "VERTICAL_OBJECT"}
# 这些是母版自动填充的，跟"这个版式能放什么内容"无关，匹配时必须排除，
# 否则每个版式看起来都"有占位符"，评分全部拉平
_CHROME_TYPES = {"DATE", "FOOTER", "SLIDE_NUMBER"}


@dataclass
class LayoutInfo:
    """模板里的一个版式。"""

    index: int
    name: str
    title_idx: Optional[int] = None      # 标题占位符的 idx
    body_idxs: list[int] = field(default_factory=list)
    has_picture: bool = False
    is_center_title: bool = False        # 封面型（居中大标题）

    @property
    def body_count(self) -> int:
        return len(self.body_idxs)

    def describe(self) -> str:
        parts = []
        if self.title_idx is not None:
            parts.append("居中标题" if self.is_center_title else "标题")
        if self.body_idxs:
            parts.append(f"正文×{self.body_count}")
        if self.has_picture:
            parts.append("图片")
        return f"[{self.index}] {self.name}（{'+'.join(parts) or '空白'}）"


@dataclass
class TemplateProfile:
    """一个模板的分析结果 + 角色→版式的映射。"""

    source: str
    layouts: list[LayoutInfo] = field(default_factory=list)
    roles: dict[str, int] = field(default_factory=dict)

    def layout_for(self, role: str) -> Optional[LayoutInfo]:
        idx = self.roles.get(role)
        if idx is None:
            return None
        return next((l for l in self.layouts if l.index == idx), None)

    @property
    def usable(self) -> bool:
        """至少匹配到内容页才算可用——只有封面没有内容页没意义。"""
        return CONTENT in self.roles

    def summary(self) -> str:
        got = "、".join(f"{r}→[{i}]" for r, i in sorted(self.roles.items()))
        return f"{self.source}：{len(self.layouts)} 个版式，匹配 {got or '无'}"


def analyze_layouts(prs) -> list[LayoutInfo]:
    """遍历模板的 slide_layouts，读出每个版式的占位符结构。"""
    infos: list[LayoutInfo] = []
    for i, layout in enumerate(prs.slide_layouts):
        info = LayoutInfo(index=i, name=layout.name or f"Layout {i}")
        for ph in layout.placeholders:
            fmt = ph.placeholder_format
            type_name = str(fmt.type).split(" ")[0].split(".")[-1].upper()
            if type_name in _CHROME_TYPES:
                continue
            if type_name in _TITLE_TYPES and info.title_idx is None:
                info.title_idx = fmt.idx
                info.is_center_title = type_name == "CENTER_TITLE"
            elif type_name in _BODY_TYPES:
                info.body_idxs.append(fmt.idx)
            elif type_name == "PICTURE":
                info.has_picture = True
        infos.append(info)
    return infos


def match_roles(layouts: list[LayoutInfo]) -> dict[str, int]:
    """把版式分配给页面角色。打分取最高，不够格的角色干脆不给。

    每个角色的判据都写成"这个角色实际需要什么"，而不是靠版式名字匹配——
    模板名字是作者随手起的（中文模板尤其），`Title Slide` 这种英文名靠不住。
    """
    roles: dict[str, int] = {}
    used: set[int] = set()

    def best(score_fn, *, avoid_used: bool = True) -> Optional[int]:
        """打分取最高。同分时优先挑**还没被别的角色占用**的版式。

        为什么需要这条：`Title and Content` 和 `Section Header` 的占位符结构
        完全一样（标题 + 一个正文位），纯按结构打分必然平手，按索引取小的就会
        让章节过渡页和内容页用同一个版式，整份 PPT 看起来没有层次。
        靠版式名字区分不可靠——模板名是作者随手起的，中文模板尤其。
        "不同角色尽量用不同版式"是个不依赖名字的判据。
        """
        scored = [(score_fn(l), 1 if (avoid_used and l.index not in used) else 0,
                   -l.index, l.index) for l in layouts]
        scored = [s for s in scored if s[0] > 0]
        return max(scored)[3] if scored else None

    # 封面：要标题 + 一个副标题位；居中标题是强信号
    def cover_score(l: LayoutInfo) -> int:
        if l.title_idx is None:
            return 0
        return 10 + (6 if l.is_center_title else 0) + (3 if l.body_count == 1 else 0) \
            - (4 if l.has_picture else 0)

    # 章节过渡：标题 + 最多一个正文位，且**不是**封面那张
    def section_score(l: LayoutInfo) -> int:
        if l.title_idx is None or l.is_center_title or l.has_picture:
            return 0
        return 10 + (5 if l.body_count == 1 else 0) - (3 if l.body_count > 1 else 0)

    # 内容页：标题 + 正好一个正文位（两栏版式留给以后，先不用）
    def content_score(l: LayoutInfo) -> int:
        if l.title_idx is None or l.is_center_title or l.has_picture:
            return 0
        if l.body_count != 1:
            return 0
        return 10

    # 纯标题页
    def title_only_score(l: LayoutInfo) -> int:
        if l.title_idx is None or l.has_picture:
            return 0
        return 10 if l.body_count == 0 else 0

    # 空白页：兜底用，绝对坐标画法要落在它上面
    def blank_score(l: LayoutInfo) -> int:
        return 10 if (l.title_idx is None and not l.body_idxs and not l.has_picture) else 0

    # 分配顺序 = 重要性顺序。内容页占整份 PPT 的多数，先保证它挑到最合适的；
    # 剩下的角色再从余下版式里挑，挑不到才回头共用。
    for role, fn in ((CONTENT, content_score), (COVER, cover_score),
                     (SECTION, section_score), (TITLE_ONLY, title_only_score),
                     (BLANK, blank_score)):
        idx = best(fn)
        if idx is not None:
            roles[role] = idx
            used.add(idx)

    # 章节页没匹配到就退到纯标题页，再不行跟内容页共用（有总比没有强）
    if SECTION not in roles:
        fallback = roles.get(TITLE_ONLY, roles.get(CONTENT))
        if fallback is not None:
            roles[SECTION] = fallback

    return roles


def load_template(path: Path | str) -> tuple[object, TemplateProfile]:
    """打开模板并分析。返回 (Presentation 对象, 分析结果)。

    调用方拿到的 Presentation **已经带着模板的母版与版式**，
    后续 `add_slide(prs.slide_layouts[idx])` 出来的页天然继承样式。
    """
    from pptx import Presentation  # 延迟导入，保持模块本身零副作用

    path = Path(path)
    if not path.exists():
        raise FileNotFoundError(f"PPT 模板不存在：{path}")

    prs = Presentation(str(path))
    layouts = analyze_layouts(prs)
    profile = TemplateProfile(source=path.name, layouts=layouts,
                              roles=match_roles(layouts))
    logger.info("模板分析：%s", profile.summary())
    return prs, profile


TEMPLATE_EXTS = {".pptx", ".potx", ".pptm"}
"""可当模板用的扩展名。旧版 .ppt 是 OLE 二进制，python-pptx 打不开。"""


def template_dir(settings=None) -> Path:
    from ..core.config import get_settings
    return (settings or get_settings()).config_dir / "ppt_templates"


def register_template(src: Path | str, settings=None) -> dict:
    """把一份 .pptx 复制进模板目录并分析。返回给人看的登记结果。

    用途是让「以往优秀方案」这一份上传同时兑现两件事：话术进 style_kb，
    版式进模板库。同一份文件本来就承载这两样东西，让销售传两遍没道理。

    **复制而不是引用**原路径：模板目录是销售可以单独增删的，
    话术库里那份文档被删掉，不该顺带让已经在用的模板失效。

    任何失败都只返回 registered=False，不抛异常——调用方那边话术入库
    通常已经成功了，模板只是附赠，不能反过来把主流程搞挂。
    """
    src = Path(src)
    if src.suffix.lower() not in TEMPLATE_EXTS:
        return {"registered": False, "reason": f"{src.suffix or '无扩展名'} 不是 PPT 模板格式"}

    dest = template_dir(settings) / src.name
    dest.parent.mkdir(parents=True, exist_ok=True)
    try:
        if src.resolve() != dest.resolve():
            shutil.copyfile(src, dest)
        _, profile = load_template(dest)
    except Exception as exc:  # noqa: BLE001 —— 模板来源不可控
        if dest.exists() and src.resolve() != dest.resolve():
            dest.unlink(missing_ok=True)
        return {"registered": False, "reason": str(exc)[:200]}

    return {
        "registered": True, "name": dest.name, "path": str(dest),
        "usable": profile.usable, "roles": profile.roles,
        "hint": "" if profile.usable else
                "版式里没有「标题 + 正文占位符」，生成时会回落到内置版式"
                "（母版背景与 logo 仍然继承）。",
    }


def describe_template(path: Path | str) -> str:
    """给人看的模板说明——排查"为什么我的模板没生效"时用。"""
    _, profile = load_template(path)
    lines = [profile.summary(), ""]
    role_of = {v: k for k, v in profile.roles.items()}
    for l in profile.layouts:
        mark = f"  ← {role_of[l.index]}" if l.index in role_of else ""
        lines.append(f"  {l.describe()}{mark}")
    if not profile.usable:
        lines.append("")
        lines.append("⚠ 没匹配到内容页版式（需要「标题 + 一个正文占位符」的版式）。")
        lines.append("  多半是模板全用手画文本框、没用占位符——会回落到内置版式，")
        lines.append("  母版背景与 logo 仍然继承，但版式不跟模板走。")
    return "\n".join(lines)
