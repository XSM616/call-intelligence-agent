"""参考 PPT 模板：版式分析、角色匹配、渲染时的继承与降级。

思路借鉴 PPTAgent（arXiv 2501.03936）的「用参考 PPT 而不是硬编码版式」，
但归纳方式换成**占位符结构匹配**——不渲染成图、不聚类、不调 LLM。
这里测的就是这条规则链路，以及模板出问题时的降级。
"""

from __future__ import annotations

import sys
from pathlib import Path

import pytest
from pptx import Presentation
from pptx.util import Cm

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from src.agents.ppt_template import (BLANK, CONTENT, COVER, SECTION,  # noqa: E402
                                     TITLE_ONLY, LayoutInfo, TemplateProfile,
                                     analyze_layouts, load_template, match_roles)
from src.core.config import Settings  # noqa: E402


# ==========================================================================
# 版式分析
# ==========================================================================

def test_analyze_reads_placeholder_structure():
    layouts = analyze_layouts(Presentation())
    by_name = {l.name: l for l in layouts}

    cover = by_name["Title Slide"]
    assert cover.is_center_title and cover.body_count == 1

    content = by_name["Title and Content"]
    assert content.title_idx is not None and content.body_count == 1
    assert not content.is_center_title

    blank = by_name["Blank"]
    assert blank.title_idx is None and blank.body_count == 0


def test_chrome_placeholders_are_ignored():
    """日期/页脚/页码是母版自动填的，跟"这个版式能放什么内容"无关。

    不排除的话每个版式都"有占位符"，打分全部拉平，匹配就失去意义。
    """
    blank = next(l for l in analyze_layouts(Presentation()) if l.name == "Blank")
    # Blank 版式其实带着 DATE/FOOTER/SLIDE_NUMBER 三个占位符
    assert blank.body_count == 0, "chrome 占位符不该被算成正文位"


# ==========================================================================
# 角色匹配
# ==========================================================================

def test_roles_matched_on_default_template():
    roles = match_roles(analyze_layouts(Presentation()))
    assert roles[COVER] == 0        # Title Slide
    assert roles[CONTENT] == 1      # Title and Content
    assert roles[TITLE_ONLY] == 5   # Title Only
    assert roles[BLANK] == 6        # Blank


def test_section_does_not_reuse_content_layout():
    """`Title and Content` 与 `Section Header` 的占位符结构完全一样。

    纯按结构打分必然平手，取索引小的会让章节页和内容页共用同一个版式，
    整份 PPT 没有层次。判据是"不同角色优先用不同版式"——不依赖版式名字，
    因为模板名是作者随手起的，中文模板尤其靠不住。
    """
    roles = match_roles(analyze_layouts(Presentation()))
    assert roles[SECTION] != roles[CONTENT]
    assert roles[SECTION] == 2      # Section Header


def test_content_wins_when_only_one_usable_layout():
    """只有一个可用版式时，内容页优先——它占整份 PPT 的多数。"""
    only = [LayoutInfo(index=0, name="Only", title_idx=0, body_idxs=[1])]
    roles = match_roles(only)
    assert roles[CONTENT] == 0
    assert roles[SECTION] == 0, "没有别的版式时允许共用"


def test_layouts_without_title_are_not_content():
    layouts = [LayoutInfo(index=0, name="NoTitle", body_idxs=[1])]
    roles = match_roles(layouts)
    assert CONTENT not in roles
    assert TITLE_ONLY not in roles


def test_picture_layouts_are_not_picked_for_text_pages():
    """图文版式留给以后放图，别拿来当正文页——正文会被挤进小半边。"""
    layouts = [
        LayoutInfo(index=0, name="Pic", title_idx=0, body_idxs=[1], has_picture=True),
        LayoutInfo(index=1, name="Plain", title_idx=0, body_idxs=[1]),
    ]
    roles = match_roles(layouts)
    assert roles[CONTENT] == 1


def test_profile_usable_requires_content_layout():
    """只有封面没有内容页 = 不可用，应当整体降级到内置版式。"""
    no_content = TemplateProfile(source="x.pptx", layouts=[], roles={COVER: 0})
    assert not no_content.usable
    ok = TemplateProfile(source="x.pptx", layouts=[], roles={CONTENT: 1})
    assert ok.usable


# ==========================================================================
# 加载
# ==========================================================================

def _make_template(path: Path, *, with_brand: bool = True) -> Path:
    """造一个 16:9 模板，可选在母版塞一个品牌形状用于验证继承。"""
    import copy

    from pptx.enum.shapes import MSO_SHAPE

    prs = Presentation()
    prs.slide_width, prs.slide_height = Cm(33.87), Cm(19.05)
    if with_brand:
        tmp = prs.slides.add_slide(prs.slide_layouts[6])
        band = tmp.shapes.add_shape(MSO_SHAPE.RECTANGLE, Cm(0), Cm(18.4),
                                    Cm(33.87), Cm(0.65))
        band.name = "BrandBand"
        # MasterShapes 不开放 add_shape，只能把 XML 深拷进母版的 spTree
        prs.slide_master.shapes._spTree.append(copy.deepcopy(band._element))
        # 撤掉临时页要**两步**：摘 sldIdLst + drop_rel。只做第一步的话
        # slide part 仍挂在 presentation 上，模板文件里就带着一张孤儿页，
        # 之后用它渲染保存时会报 Duplicate name 并多出一页。
        sld_lst = prs.slides._sldIdLst
        rid = next(r for r, rel in prs.part.rels.items()
                   if getattr(rel, "target_part", None) is tmp.part)
        for sld in list(sld_lst):
            if sld.rId == rid:
                sld_lst.remove(sld)
                break
        prs.part.drop_rel(rid)
    prs.save(str(path))
    return path


def test_load_template_returns_profile(tmp_path):
    path = _make_template(tmp_path / "brand.pptx")
    prs, profile = load_template(path)

    assert profile.source == "brand.pptx"
    assert profile.usable
    assert any(s.name == "BrandBand" for s in prs.slide_master.shapes)


def test_load_missing_template_raises(tmp_path):
    with pytest.raises(FileNotFoundError):
        load_template(tmp_path / "nope.pptx")


# ==========================================================================
# 渲染集成
# ==========================================================================

def _proposal():
    from src.models.schemas import (CaseReference, CoverSection, NeedUnderstanding,
                                    ProductConfig, ProposalContent)

    return ProposalContent(
        proposal_id="TPLTEST",
        cover=CoverSection(customer_name="华东某药厂", sales_name="陈晓宁",
                           title="药品追溯码方案"),
        need_understanding=NeedUnderstanding(
            industry="药品", scenario="整托批量识别",
            barcode_types=["DataMatrix"], confidence={"industry": "明确"}),
        product_config=ProductConfig(model="SR550", quantity="2 台"),
        case_reference=CaseReference(case="CASE-2025-001", effect="效率提升 8 倍",
                                     source="客户案例库 CASE-2025-001"),
        value_summary=["错码率从 2.1% 降至 0.05%"],
        next_steps=["三个工作日内出方案"],
    )


def test_render_without_template_unchanged(tmp_path):
    """默认不配模板——输出必须和加这个功能之前一致（用 Blank 版式手画）。"""
    from src.agents.ppt_renderer import PPTRenderer

    out = tmp_path / "plain.pptx"
    PPTRenderer(Settings(output_dir=tmp_path)).render(_proposal(), output_path=out)

    prs = Presentation(str(out))
    assert len(prs.slides) > 0
    assert all(s.slide_layout.name == "Blank" for s in prs.slides)
    assert all(not sh.is_placeholder for s in prs.slides for sh in s.shapes)


def test_render_with_template_uses_layouts_and_placeholders(tmp_path):
    """配了模板：内容进占位符、版式来自模板、母版品牌元素被继承。"""
    from src.agents.ppt_renderer import PPTRenderer

    tpl = _make_template(tmp_path / "brand.pptx")
    out = tmp_path / "branded.pptx"
    PPTRenderer(Settings(output_dir=tmp_path, ppt_template=str(tpl))).render(
        _proposal(), output_path=out)

    prs = Presentation(str(out))
    names = {s.slide_layout.name for s in prs.slides}
    assert names != {"Blank"}, "应该用模板版式，而不是全部落在空白页上"
    assert any(sh.is_placeholder for s in prs.slides for sh in s.shapes)
    # 品牌元素靠母版继承，渲染代码里一个坐标都没写
    assert any(sh.name == "BrandBand" for sh in prs.slide_master.shapes)


def test_slides_inside_template_never_reach_the_output(tmp_path):
    """模板只借版式。「以往优秀方案」登记成的模板里有别的客户的正文，不能跟进新方案。"""
    from src.agents.ppt_renderer import PPTRenderer

    tpl = _make_template(tmp_path / "old_proposal.pptx")
    prs = Presentation(str(tpl))
    for _ in range(3):
        s = prs.slides.add_slide(prs.slide_layouts[1])
        s.shapes.title.text = "永泰食品厂 报价 12.8 万"
    prs.save(str(tpl))

    out = tmp_path / "new.pptx"
    result = PPTRenderer(Settings(output_dir=tmp_path, ppt_template=str(tpl))).render(
        _proposal(), output_path=out)

    rendered = Presentation(str(out))
    texts = [sh.text_frame.text for s in rendered.slides for sh in s.shapes if sh.has_text_frame]
    assert not any("永泰食品厂" in t for t in texts)
    assert len(rendered.slides) == result.slide_count


def test_broken_template_degrades_instead_of_failing(tmp_path):
    """模板文件坏掉不该让方案交不出来——生成方案是主线业务。"""
    from src.agents.ppt_renderer import PPTRenderer

    bad = tmp_path / "broken.pptx"
    bad.write_bytes(b"this is not a pptx at all")

    out = tmp_path / "fallback.pptx"
    result = PPTRenderer(Settings(output_dir=tmp_path, ppt_template=str(bad))).render(
        _proposal(), output_path=out)

    assert out.exists() and result.slide_count > 0


def test_missing_template_path_degrades(tmp_path):
    from src.agents.ppt_renderer import PPTRenderer

    out = tmp_path / "fallback2.pptx"
    result = PPTRenderer(
        Settings(output_dir=tmp_path, ppt_template=str(tmp_path / "nope.pptx"))
    ).render(_proposal(), output_path=out)

    assert out.exists() and result.slide_count > 0


def test_citation_survives_template_mode(tmp_path):
    """来源引用是 Harness C 的硬要求，换渲染路径不能把它弄丢。"""
    from src.agents.ppt_renderer import PPTRenderer

    tpl = _make_template(tmp_path / "brand.pptx", with_brand=False)
    out = tmp_path / "cited.pptx"
    result = PPTRenderer(Settings(output_dir=tmp_path, ppt_template=str(tpl))).render(
        _proposal(), output_path=out)

    assert result.citations, "模板模式下引用列表不该为空"
    text = "\n".join(sh.text_frame.text
                     for s in Presentation(str(out)).slides
                     for sh in s.shapes if sh.has_text_frame)
    assert "内容依据" in text


def test_no_orphan_slide_when_layout_cannot_hold_content(tmp_path):
    """回退时撤掉的那一页必须真的消失，不能变成孤儿 part。

    只从 sldIdLst 摘索引、不 drop_rel 的话，slide part 仍挂在 presentation 上，
    保存时被写进包里和重新编号的页撞名（UserWarning: Duplicate name），
    打开后会多出一张不该有的页。
    """
    import warnings

    from src.agents.ppt_renderer import PPTRenderer

    tpl = _make_template(tmp_path / "brand.pptx")
    out = tmp_path / "noorphan.pptx"
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        result = PPTRenderer(
            Settings(output_dir=tmp_path, ppt_template=str(tpl))
        ).render(_proposal(), output_path=out)

    dups = [w for w in caught if "Duplicate name" in str(w.message)]
    assert not dups, f"包里出现重名分部：{[str(w.message) for w in dups]}"
    assert len(Presentation(str(out)).slides) == result.slide_count


# ==========================================================================
# 按请求切换 + 上传入口
# ==========================================================================

def test_per_request_template_overrides_global(tmp_path):
    """renderer 是进程内单例，模板必须能按次覆盖，且不留状态。

    工作台上销售会逐次换模板；如果只读全局配置，换模板就得重建整条流水线
    （KB 索引要重建，几秒起步）。这里验证来回切都对、互不污染。
    """
    from src.agents.ppt_renderer import PPTRenderer

    tpl = _make_template(tmp_path / "brand.pptx")
    renderer = PPTRenderer(Settings(output_dir=tmp_path))   # 全局未配模板

    plain = tmp_path / "a.pptx"
    renderer.render(_proposal(), output_path=plain)
    branded = tmp_path / "b.pptx"
    renderer.render(_proposal(), output_path=branded, template=str(tpl))
    plain2 = tmp_path / "c.pptx"
    renderer.render(_proposal(), output_path=plain2)

    assert {s.slide_layout.name for s in Presentation(str(plain)).slides} == {"Blank"}
    assert {s.slide_layout.name for s in Presentation(str(branded)).slides} != {"Blank"}
    assert {s.slide_layout.name for s in Presentation(str(plain2)).slides} == {"Blank"}, \
        "用过模板之后再不传，必须回到内置版式——不能残留上一次的状态"


def test_upload_endpoint_reports_matched_roles(tmp_path, monkeypatch):
    """上传完要当场告诉用户"这个模板能不能用"，而不是等生成完才发现没生效。"""
    from fastapi.testclient import TestClient

    from src.api import main as api

    monkeypatch.setattr(api, "PPT_TEMPLATE_DIR", tmp_path / "tpl")
    client = TestClient(api.app)

    src = _make_template(tmp_path / "src.pptx")
    with src.open("rb") as fh:
        resp = client.post("/api/ppt/templates/upload", files={"file": ("公司.pptx", fh)})

    body = resp.json()
    assert resp.status_code == 200
    assert body["usable"] is True
    assert body["roles"]["content"] is not None
    assert (tmp_path / "tpl" / "公司.pptx").exists()


def test_upload_rejects_legacy_ppt(tmp_path, monkeypatch):
    from fastapi.testclient import TestClient

    from src.api import main as api

    monkeypatch.setattr(api, "PPT_TEMPLATE_DIR", tmp_path / "tpl")
    client = TestClient(api.app)

    resp = client.post("/api/ppt/templates/upload",
                       files={"file": ("老模板.ppt", b"\xd0\xcf\x11\xe0")})
    assert resp.status_code == 400
    assert "另存为" in resp.json()["detail"]


def test_upload_rejects_corrupt_file_without_keeping_it(tmp_path, monkeypatch):
    """打不开的模板不能留在目录里——否则下次列表里就多一个永远用不了的条目。"""
    from fastapi.testclient import TestClient

    from src.api import main as api

    tpl_dir = tmp_path / "tpl"
    monkeypatch.setattr(api, "PPT_TEMPLATE_DIR", tpl_dir)
    client = TestClient(api.app)

    resp = client.post("/api/ppt/templates/upload",
                       files={"file": ("坏的.pptx", b"definitely not a pptx")})
    assert resp.status_code == 400
    assert not (tpl_dir / "坏的.pptx").exists()


def test_list_endpoint_includes_match_result(tmp_path, monkeypatch):
    from fastapi.testclient import TestClient

    from src.api import main as api

    tpl_dir = tmp_path / "tpl"
    tpl_dir.mkdir()
    _make_template(tpl_dir / "brand.pptx")
    monkeypatch.setattr(api, "PPT_TEMPLATE_DIR", tpl_dir)

    body = TestClient(api.app).get("/api/ppt/templates").json()
    names = {t["name"]: t for t in body["templates"]}
    assert "brand.pptx" in names
    assert names["brand.pptx"]["usable"] is True
