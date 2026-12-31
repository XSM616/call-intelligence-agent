"""生成演示用的 PPT 模板（虚构品牌，不含任何真实公司的标识）。

    cd backend && python scripts/build_demo_template.py

渲染器只看**占位符结构**，不看版式名字（见 src/agents/ppt_template.py），所以这里做的事是：
从 python-pptx 自带的空白模板出发，把每个版式的装饰图形和占位符摆好。
换成自己公司的模板时不需要这个脚本，直接把带占位符的 .pptx 放进模板目录即可。

内容版式必须排在章节版式前面：两者占位符结构相同，匹配同分时取索引小的。
"""

from __future__ import annotations

import sys
from pathlib import Path

from lxml import etree
from pptx import Presentation
from pptx.oxml.ns import qn
from pptx.util import Inches

A = "http://schemas.openxmlformats.org/drawingml/2006/main"
P = "http://schemas.openxmlformats.org/presentationml/2006/main"
NAVY, TEAL, PALE, INK, WHITE = "12304A", "1BA39C", "F3F6F9", "26323D", "FFFFFF"
BRAND = "示例科技"
W, H = 13.333, 7.5
OUT = Path(__file__).resolve().parents[1] / "config" / "ppt_templates" / "示例科技_方案模板.pptx"


def _sp(name: str, x, y, w, h, *, geom: str = "rect", fill: str | None = None, line: str | None = None,
        ph: str = "", body: str = "", box: bool = False):
    fill_xml = f'<a:solidFill><a:srgbClr val="{fill}"/></a:solidFill>' if fill else "<a:noFill/>"
    line_xml = (f'<a:ln w="9525"><a:solidFill><a:srgbClr val="{line}"/></a:solidFill></a:ln>'
                if line else "<a:ln><a:noFill/></a:ln>")
    lock = '<p:cNvSpPr><a:spLocks noGrp="1"/></p:cNvSpPr>' if ph else (
        '<p:cNvSpPr txBox="1"/>' if box else "<p:cNvSpPr/>")
    geom_xml = "" if ph else f'<a:prstGeom prst="{geom}"><a:avLst/></a:prstGeom>{fill_xml}{line_xml}'
    return etree.fromstring(
        f'<p:sp xmlns:p="{P}" xmlns:a="{A}"><p:nvSpPr><p:cNvPr id="0" name="{name}"/>{lock}'
        f'<p:nvPr>{ph}</p:nvPr></p:nvSpPr><p:spPr><a:xfrm>'
        f'<a:off x="{Inches(x)}" y="{Inches(y)}"/><a:ext cx="{Inches(w)}" cy="{Inches(h)}"/></a:xfrm>'
        f'{geom_xml}</p:spPr>{body or "<p:txBody><a:bodyPr/><a:lstStyle/><a:p/></p:txBody>"}</p:sp>')


def _body(prompt: str, size: int, color: str, *, bold=False, anchor="t", algn="l", bullet=False,
          spacing=0, after=0) -> str:
    font = '<a:latin typeface="Arial"/><a:ea typeface="微软雅黑"/>'
    indent = 'marL="314325" indent="-314325"' if bullet else 'marL="0" indent="0"'
    bu = (f'<a:buClr><a:srgbClr val="{TEAL}"/></a:buClr><a:buFont typeface="Arial"/><a:buChar char="•"/>'
          if bullet else "<a:buNone/>")
    return (f'<p:txBody><a:bodyPr anchor="{anchor}" lIns="0" tIns="0" rIns="0" bIns="0"><a:normAutofit/></a:bodyPr>'
            f'<a:lstStyle><a:lvl1pPr {indent} algn="{algn}"><a:lnSpc><a:spcPct val="120000"/></a:lnSpc>'
            f'<a:spcBef><a:spcPts val="0"/></a:spcBef><a:spcAft><a:spcPts val="{after * 100}"/></a:spcAft>{bu}'
            f'<a:defRPr sz="{size * 100}" b="{int(bold)}" spc="{spacing}">'
            f'<a:solidFill><a:srgbClr val="{color}"/></a:solidFill>{font}</a:defRPr></a:lvl1pPr></a:lstStyle>'
            f'<a:p><a:r><a:rPr lang="zh-CN"/><a:t>{prompt}</a:t></a:r></a:p></p:txBody>')


def _text(name, x, y, w, h, text, size, color, **kw):
    return _sp(name, x, y, w, h, body=_body(text, size, color, **kw), box=True)


def _fill(layout, name: str, bg: str, shapes: list) -> None:
    tree = layout.shapes._spTree
    for child in list(tree):
        if child.tag not in (qn("p:nvGrpSpPr"), qn("p:grpSpPr")):
            tree.remove(child)
    for i, sp in enumerate(shapes, start=2):
        sp.find(".//" + qn("p:cNvPr")).set("id", str(i))
        tree.append(sp)
    c_sld = layout._element.cSld
    c_sld.set("name", name)
    old = c_sld.find(qn("p:bg"))
    if old is not None:
        c_sld.remove(old)
    c_sld.insert(0, etree.fromstring(
        f'<p:bg xmlns:p="{P}" xmlns:a="{A}"><p:bgPr><a:solidFill><a:srgbClr val="{bg}"/></a:solidFill>'
        f'<a:effectLst/></p:bgPr></p:bg>'))


def _header(prompt: str) -> list:
    return [
        _sp("标题条", 0, 0, W, 1.05, fill=NAVY), _sp("强调色", 0, 1.05, W, 0.06, fill=TEAL),
        _sp("标题", 0.75, 0.2, 9.8, 0.7, ph='<p:ph type="title"/>',
            body=_body(prompt, 26, WHITE, bold=True, anchor="ctr", spacing=80)),
        _text("品牌", 10.8, 0.33, 1.8, 0.4, BRAND, 14, "BFD4E2", algn="r", anchor="ctr", spacing=150),
    ]


def build(out: Path = OUT) -> Path:
    prs = Presentation()
    prs.slide_width, prs.slide_height = Inches(W), Inches(H)
    layouts = list(prs.slide_layouts)
    cover, content, section, title_only, blank = (layouts[i] for i in (0, 1, 2, 5, 6))

    _fill(cover, "封面", NAVY, [
        _sp("装饰圆 1", 9.3, -1.6, 6.2, 6.2, geom="ellipse", fill="1A4261"),
        _sp("装饰圆 2", 10.9, 3.9, 4.4, 4.4, geom="ellipse", fill="17697A"),
        _sp("强调色", 0.95, 2.35, 0.09, 1.75, fill=TEAL),
        _sp("标题", 1.3, 2.2, 8.6, 1.35, ph='<p:ph type="ctrTitle"/>',
            body=_body("单击此处编辑方案标题", 40, WHITE, bold=True, anchor="b", spacing=100)),
        _sp("副标题", 1.3, 3.72, 8.6, 0.5, ph='<p:ph type="subTitle" idx="1"/>',
            body=_body("客户 · 销售 · 日期", 16, "BFD4E2", spacing=60)),
        _text("品牌", 1.3, 0.75, 4, 0.45, BRAND, 18, WHITE, bold=True, spacing=200),
        _text("页脚", 1.3, 6.65, 7, 0.35, "智能识别解决方案", 12, "8FA9BB", spacing=100),
    ])
    _fill(content, "内容", PALE, _header("单击此处编辑标题") + [
        _sp("卡片", 0.75, 1.5, 11.83, 5.4, geom="rect", fill=WHITE, line="DCE4EB"),
        _sp("卡片强调色", 0.75, 1.5, 0.07, 5.4, fill=TEAL),
        _sp("正文", 1.25, 1.85, 10.9, 4.75, ph='<p:ph type="body" idx="1"/>',
            body=_body("单击此处编辑正文", 18, INK, bullet=True, after=8)),
    ])
    _fill(section, "章节", NAVY, [
        _sp("装饰圆", 8.6, 0.9, 7.2, 7.2, geom="ellipse", fill="1A4261"),
        _sp("章节号", 1.3, 2.35, 5, 0.6, ph='<p:ph type="body" idx="1"/>',
            body=_body("PART 01", 22, TEAL, bold=True, anchor="b", spacing=300)),
        _sp("标题", 1.3, 3.05, 9, 1.0, ph='<p:ph type="title"/>',
            body=_body("单击此处编辑章节标题", 38, WHITE, bold=True, spacing=100)),
        _sp("强调色", 1.3, 4.2, 1.1, 0.07, fill=TEAL),
    ])
    _fill(title_only, "仅标题", PALE, _header("单击此处编辑标题"))
    _fill(blank, "空白", WHITE, [])

    # 只留这五个版式
    master = prs.slide_masters[0]
    keep = {id(l.part) for l in (cover, content, section, title_only, blank)}
    lst = master._element.find(qn("p:sldLayoutIdLst"))
    for entry in list(lst):
        rid = entry.get(qn("r:id"))
        if id(master.part.related_part(rid)) not in keep:
            lst.remove(entry)
            master.part.drop_rel(rid)

    props = prs.core_properties
    props.title, props.author, props.last_modified_by = "方案模板（演示）", "", ""
    out.parent.mkdir(parents=True, exist_ok=True)
    prs.save(str(out))
    return out


if __name__ == "__main__":
    path = build()
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
    from src.agents.ppt_template import load_template

    print(path, load_template(path)[1].roles)
