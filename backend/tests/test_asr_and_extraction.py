"""ASR 后处理与需求提取——对应验收标准 1/2/3 与《测试数据使用说明》步骤 1/2/3。"""

from __future__ import annotations

import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from src.agents.asr_agent import ASRAgent, load_transcript_samples  # noqa: E402
from src.core.config import get_settings  # noqa: E402
from src.eval.need_eval import evaluate, format_report  # noqa: E402

SETTINGS = get_settings()


@pytest.fixture(scope="module")
def asr() -> ASRAgent:
    return ASRAgent(SETTINGS)


# ==========================================================================
# 步骤 1：转写解析 + 说话人分离
# ==========================================================================


def test_all_fixture_files_parse():
    """五份通话测试数据都要能解析出样本。"""
    expected = {
        "模拟通话转写.md": 6,
        "通话转写_扩展20段.md": 20,
        "通话转写_ASR噪声版.md": 3,
        "多轮通话合并样本.md": 3,
        "超长通话_分块测试.md": 1,
    }
    for filename, count in expected.items():
        samples = load_transcript_samples(SETTINGS.testdata_dir / filename)
        assert len(samples) == count, f"{filename} 期望 {count} 段，实际 {len(samples)}"


def test_speaker_separation(asr):
    samples = load_transcript_samples(SETTINGS.testdata_dir / "模拟通话转写.md")
    t = asr.transcribe(transcript_text=samples["1"])

    assert len(t.segments) == 21
    assert {s.speaker for s in t.segments} == {"销售", "客户"}
    assert t.segments[0].speaker == "销售"
    assert t.segments[0].timestamp == "00:00"
    # 时间戳单调递增
    starts = [s.start for s in t.segments]
    assert starts == sorted(starts)


def test_customer_text_excludes_sales(asr):
    samples = load_transcript_samples(SETTINGS.testdata_dir / "模拟通话转写.md")
    t = asr.transcribe(transcript_text=samples["1"])
    customer_only = t.customer_text()
    assert "我是示例科技的小陈" not in customer_only, "客户视图混入了销售话术"
    assert "中成药" in customer_only


# ==========================================================================
# 步骤 3：术语词典纠错
# ==========================================================================

TERM_CASES = [
    ("我们用达特矩阵码", "DataMatrix"),
    ("得他矩阵识别", "DataMatrix"),
    ("追溯马查询", "追溯码"),
    ("追塑码合规", "追溯码"),
    ("一尾码扫描", "一维码"),
    ("扫面头坏了", "扫描头"),
    ("产线节排一分钟三十盒", "产线节拍"),
    ("明年要上U地爱", "UDI"),
    ("码制是code一二八", "Code128"),
    ("酷儿码也要识别", "QR"),
]


@pytest.mark.parametrize("noisy,expected", TERM_CASES)
def test_term_correction(asr, noisy, expected):
    corrected, corrections = asr.corrector.correct(noisy)
    assert expected in corrected, f"{noisy!r} 未纠正为 {expected}，得到 {corrected!r}"
    assert corrections, "纠错未留痕"


def test_term_correction_no_false_positive(asr):
    """干净的通话文本不能被"纠"出任何变化——误纠比不纠更糟。"""
    for filename in ("模拟通话转写.md", "通话转写_扩展20段.md"):
        for sid, text in load_transcript_samples(SETTINGS.testdata_dir / filename).items():
            t = asr.transcribe(transcript_text=text)
            assert not t.corrections, (
                f"{filename} 样本{sid} 被误纠：{t.corrections}"
            )


def test_noise_samples_corrected(asr):
    """噪声版的错字必须被纠回，纠正后码制字段才能提对。"""
    samples = load_transcript_samples(SETTINGS.testdata_dir / "通话转写_ASR噪声版.md")
    t1 = asr.transcribe(transcript_text=samples["1"])
    assert any(c["after"] == "DataMatrix" for c in t1.corrections)
    assert any(c["after"] == "追溯码" for c in t1.corrections)

    t2 = asr.transcribe(transcript_text=samples["2"])
    assert any(c["after"] == "Code128" for c in t2.corrections)


def test_noisy_transcript_still_extracts_barcode(asr):
    """端到端：噪声转写 → 纠错 → 提取，barcode_types 仍要正确。"""
    from src.agents.need_extractor import NeedExtractor

    samples = load_transcript_samples(SETTINGS.testdata_dir / "通话转写_ASR噪声版.md")
    t = asr.transcribe(transcript_text=samples["2"])
    profile = NeedExtractor(SETTINGS).extract(t, use_llm=False)
    codes = " ".join(profile.barcode_types)
    assert "Code128" in codes, f"纠错后仍未提到 Code128：{profile.barcode_types}"


# ==========================================================================
# 步骤 2：需求提取一致率（验收标准 2）
# ==========================================================================


def test_need_extraction_accuracy_meets_threshold():
    """规则链路在 20 条 gold 上的字段一致率 ≥ 85%。"""
    result = evaluate(use_llm=False, strict=False)
    assert result.accuracy >= 0.85, "\n" + format_report(result)


def test_field_accuracy_breakdown():
    """除 purchase_stage 外的 8 个字段应全部 ≥ 90%。

    purchase_stage 单独豁免：扩展 20 段里 E01/E02/E04/E08 的客户话术完全同构，
    gold 却分别标了 评估/对比/决策/了解 —— 转写中不存在可区分的信号，
    任何方法都无法从文本推出该字段。这是测试数据的问题，已在 README 记录。
    """
    result = evaluate(use_llm=False, strict=False)
    per_field = result.field_accuracy()
    weak = {f: a for f, a in per_field.items() if a < 0.9 and f != "purchase_stage"}
    assert not weak, f"以下字段一致率不足 90%：{weak}\n" + format_report(result)


def test_budget_not_fabricated():
    """gold 标「未提及」的预算，绝不能编出一个数字来。"""
    from src.agents.need_extractor import NeedExtractor
    from src.eval.need_eval import load_gold, resolve_transcript

    extractor = NeedExtractor(SETTINGS)
    asr_agent = ASRAgent(SETTINGS)
    checked = 0
    for sample in load_gold(SETTINGS):
        if sample["gold_need_profile"].get("budget_range") != "未提及":
            continue
        checked += 1
        text = resolve_transcript(sample["transcript_ref"], SETTINGS)
        profile = extractor.extract(asr_agent.transcribe(transcript_text=text), use_llm=False)
        assert profile.budget_range is None, (
            f"{sample['sample_id']} 预算应为未提及，却提取出 {profile.budget_range!r}"
        )
    assert checked >= 4, f"评测集里预算未提及的样本只有 {checked} 条，用例可能失效"


def test_confidence_annotated_for_every_field():
    from src.agents.need_extractor import NeedExtractor
    from src.models.schemas import NEED_FIELDS

    samples = load_transcript_samples(SETTINGS.testdata_dir / "模拟通话转写.md")
    t = ASRAgent(SETTINGS).transcribe(transcript_text=samples["1"])
    profile = NeedExtractor(SETTINGS).extract(t, use_llm=False)

    for f in NEED_FIELDS:
        assert f in profile.confidence, f"字段 {f} 未标注置信度"
        assert profile.confidence[f] in ("明确", "推测", "未提及")


def test_hedged_statement_marked_as_inference():
    """客户说"具体我也说不准，回头问质量部" → 该字段应标「推测」而非「明确」。"""
    from src.agents.need_extractor import NeedExtractor

    text = (
        "[00:00] 销售：码制是哪种？\n"
        "[00:08] 客户：这个……我们合作的印刷厂说是 DataMatrix 码，具体我也说不太准，回头问一下质量部。"
    )
    t = ASRAgent(SETTINGS).transcribe(transcript_text=text)
    profile = NeedExtractor(SETTINGS).extract(t, use_llm=False)
    assert profile.confidence.get("barcode_types") == "推测"


# ==========================================================================
# 人名识别（姓 + 称呼）——抽取端与 Harness 拦截端共用同一判据
# ==========================================================================

@pytest.mark.parametrize(
    "text",
    [
        "现在都是人工核对，一天下来眼睛受不了",
        "我们车间员工不太会用复杂设备",
        "这个加工环节容易漏贴",
        "工时成本很高",
        "产线正在施工改造",
        "金工车间那边也要用",
        "找个高工评估一下",
    ],
)
def test_contact_regex_rejects_trade_words(text):
    """「人工/员工/加工/施工/金工/高工」不是人名。

    抽取端曾用 `[一-龥]{1,2}(?:总|工|…)` 匹配，这些词全会中招，
    "现在都是人工核对" 会被抽成决策人「是人工」。
    """
    from src.core.person_names import find_contacts

    assert find_contacts(text) == []


@pytest.mark.parametrize(
    "text,expected",
    [
        ("我们李工负责技术评估", ["李工"]),
        ("这事得问我们的王经理", ["王经理"]),   # 不能吃进前面的「的」
        ("找佟总签字", ["佟总"]),
        ("熊站长说的", ["熊站长"]),
        ("品控林工和生产程总一起看", ["林工", "程总"]),
    ],
)
def test_contact_regex_finds_real_names(text, expected):
    from src.core.person_names import find_contacts

    assert find_contacts(text) == expected


def test_extractor_and_harness_share_one_contact_rule():
    """判据必须同源：两边各写一份就会出现「改一处漏一处」。"""
    from src.agents import need_extractor
    from src.core import person_names
    from src.harness import validator

    assert need_extractor.find_contacts is person_names.find_contacts
    assert validator.find_contacts is person_names.find_contacts


def test_decision_role_not_polluted_by_trade_words(asr):
    """客户先说「人工核对」再提到人名时，决策人必须是真名。"""
    from src.agents.need_extractor import NeedExtractor

    text = (
        "[00:00] 销售：您好\n"
        "[00:05] 客户：我们现在都是人工核对，员工加班很多。\n"
        "[00:12] 客户：这事我们李工负责，他说要看识别率。\n"
    )
    profile = NeedExtractor(get_settings()).extract(
        asr.transcribe(transcript_text=text), use_llm=False
    )
    assert profile.decision_roles
    assert "李工" in profile.decision_roles[0]
    assert "人工" not in profile.decision_roles[0]
    assert "员工" not in profile.decision_roles[0]


# --------------------------------------------------------------------------
# FunASR 返回值解析（不加载模型）
# --------------------------------------------------------------------------
@pytest.mark.parametrize("field", ["text", "sentence"])
def test_funasr_result_keeps_text_in_both_modes(field):
    """无时间戳时 FunASR 把正文放在 sentence 字段；只读 text 会得到一篇空转写。"""
    out = ASRAgent._funasr_to_text([{"text": "整段", "sentence_info": [
        {"start": 0, "end": 900, "spk": 1, field: "您好，"},
        {"start": 61000, "end": 62000, "spk": 0, field: "你说。"},
        {"start": 63000, "end": 63100, "spk": 0, field: ""},
    ]}])
    assert out == "[00:00] 销售：您好，\n[01:01] 客户：你说。"


def test_funasr_vad_mode_restores_punctuation_from_full_text():
    out = ASRAgent._funasr_to_text([{"text": "您好，方便吗？方便，你说。", "sentence_info": [
        {"start": 0, "spk": 0, "sentence": "您好方便吗"},
        {"start": 3000, "spk": 1, "sentence": "方便你说"},
    ]}])
    assert out == "[00:00] 销售：您好，方便吗？\n[00:03] 客户：方便，你说。"


def test_funasr_vad_mode_keeps_words_when_alignment_fails():
    out = ASRAgent._funasr_to_text([{"text": "完全不同", "sentence_info": [
        {"start": 0, "spk": 0, "sentence": "您好"}]}])
    assert out == "[00:00] 销售：您好"
