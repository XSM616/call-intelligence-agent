"""新增能力测试：鉴权（JWT/API Key）、Prometheus 指标、会话存储降级。"""

from __future__ import annotations

import re
import sys
import time
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from src.api.auth import create_token, verify_token  # noqa: E402
from src.core.config import get_settings, reset_settings_cache  # noqa: E402
from src.core.session_store import SessionStore, reset_session_store  # noqa: E402
from src.observability import metrics  # noqa: E402


# ==========================================================================
# 鉴权：JWT 签发/校验（HS256，标准库实现）
# ==========================================================================

def test_jwt_roundtrip():
    settings = get_settings()
    settings.jwt_secret = "test-secret"
    token = create_token("sales_a", ttl_seconds=3600, secret="test-secret")
    payload = verify_token(token, secret="test-secret")
    assert payload is not None
    assert payload["sub"] == "sales_a"
    assert payload["exp"] > time.time()


def test_jwt_tampered_rejected():
    token = create_token("sales_a", secret="test-secret")
    bad = token[:-1] + ("A" if token[-1] != "A" else "B")
    assert verify_token(bad, secret="test-secret") is None


def test_jwt_expired_rejected():
    token = create_token("sales_a", ttl_seconds=-10, secret="test-secret")
    assert verify_token(token, secret="test-secret") is None


def test_jwt_wrong_secret_rejected():
    token = create_token("sales_a", secret="secret-a")
    assert verify_token(token, secret="secret-b") is None


# ==========================================================================
# Prometheus 指标：计数/直方图/文本渲染
# ==========================================================================

def test_metrics_counter_and_render():
    metrics.inc("cia_test_counter", "endpoint", "/api/proposal", "status", "200")
    metrics.inc("cia_test_counter", "endpoint", "/api/proposal", "status", "200")
    rendered = metrics.render_metrics()
    assert 'cia_test_counter{endpoint="/api/proposal",status="200"} 2' in rendered


def test_metrics_histogram():
    metrics.observe("cia_test_hist", 0.05, "method", "POST")
    metrics.observe("cia_test_hist", 0.8, "method", "POST")
    rendered = metrics.render_metrics()
    assert 'cia_test_hist_count{method="POST"} 2' in rendered
    assert 'cia_test_hist_bucket{method="POST",le="0.1"}' in rendered
    # _sum 必须是真实累加值，不是桶中点估算
    assert 'cia_test_hist_sum{method="POST"} 0.85' in rendered


def test_metrics_llm_usage():
    metrics.llm_call("dashscope", "qwen-plus", "chat_json", prompt_tokens=100, completion_tokens=50)
    rendered = metrics.render_metrics()
    assert 'cia_llm_calls_total{provider="dashscope",model="qwen-plus",operation="chat_json"} 1' in rendered
    assert 'cia_llm_tokens_total{provider="dashscope",model="qwen-plus",type="prompt"} 100' in rendered
    assert 'cia_llm_tokens_total{provider="dashscope",model="qwen-plus",type="completion"} 50' in rendered


# Prometheus exposition format v0.0.4 的样本行与元数据行文法。
# 这条正则是这一组测试的重点：之前标签之间漏了逗号，`in rendered` 式的断言
# 照样能过（因为断言里也漏了逗号），但 Prometheus 抓取会整段解析失败。
_SAMPLE_RE = re.compile(
    r"^[a-zA-Z_:][a-zA-Z0-9_:]*"
    r'(\{[a-zA-Z_][a-zA-Z0-9_]*="(?:[^"\\]|\\.)*"'
    r'(,[a-zA-Z_][a-zA-Z0-9_]*="(?:[^"\\]|\\.)*")*,?\})?'
    r"\s(-?[0-9]+(\.[0-9]+)?([eE][-+]?[0-9]+)?|[+-]?Inf|NaN)(\s[0-9]+)?$"
)
_META_RE = re.compile(
    r"^# (HELP|TYPE) [a-zA-Z_:][a-zA-Z0-9_:]*\s.+$"
)


def test_metrics_output_is_valid_prometheus_format():
    """整份 /metrics 文本逐行过文法校验——含带引号的标签值。"""
    metrics.inc("cia_user_calls_total", "user", 'sales"a\\b', "endpoint", "proposal")
    metrics.observe("cia_http_request_duration_seconds", 0.2, "method", "POST", "endpoint", "/x")
    metrics.record_session("sales_fmt", "sess-1")

    for line in metrics.render_metrics().splitlines():
        if not line:
            continue
        if line.startswith("#"):
            assert _META_RE.match(line), f"非法元数据行: {line!r}"
        else:
            assert _SAMPLE_RE.match(line), f"非法样本行: {line!r}"


def test_metrics_help_type_precede_samples():
    """每个指标族的 HELP/TYPE 必须出现在它的样本之前，且只出现一次。"""
    metrics.inc("cia_proposals_total", "industry", "药品", "scenario", "追溯码查询")
    lines = metrics.render_metrics().splitlines()

    seen_type: set[str] = set()
    for line in lines:
        if line.startswith("# TYPE "):
            name = line.split()[2]
            assert name not in seen_type, f"{name} 的 TYPE 出现了多次"
            seen_type.add(name)
        elif line and not line.startswith("#"):
            family = re.match(r"^[a-zA-Z_:][a-zA-Z0-9_:]*", line).group(0)
            base = re.sub(r"_(bucket|sum|count)$", "", family)
            assert base in seen_type, f"样本 {family} 出现在它的 TYPE 之前"


# ==========================================================================
# 会话存储：redis 不可用时本地内存降级（TTL + 隔离）
# ==========================================================================

def test_session_store_memory_fallback():
    reset_settings_cache()
    settings = get_settings()
    settings.redis_url = ""  # 强制走本地内存
    reset_session_store()
    store = SessionStore()
    session_id = store.new_session_id()
    store.save("user_a", session_id, {"need_profile": {"industry": "药品"}})

    # 同用户同会话能读到
    assert store.load("user_a", session_id)["need_profile"]["industry"] == "药品"

    # 用户隔离：user_b 读不到 user_a 的会话
    assert store.load("user_b", session_id) is None


def test_session_store_profile_api():
    reset_settings_cache()
    settings = get_settings()
    settings.redis_url = ""
    reset_session_store()
    store = SessionStore()
    session_id = store.new_session_id()

    from src.models.schemas import Industry, NeedProfile, Scenario

    profile = NeedProfile(industry=Industry.DRUG, scenario=Scenario.TRACE_QUERY)
    store.save_profile("sales_x", session_id, profile)
    loaded = store.load_profile("sales_x", session_id)
    assert loaded["industry"] == "药品"
    assert loaded["scenario"] == "追溯码查询"


def test_session_store_delete():
    reset_settings_cache()
    settings = get_settings()
    settings.redis_url = ""
    reset_session_store()
    store = SessionStore()
    session_id = store.new_session_id()
    store.save("u", session_id, {"a": 1})
    assert store.load("u", session_id) is not None
    store.delete("u", session_id)
    assert store.load("u", session_id) is None


# ==========================================================================
# 会话接入 API：多轮接续 + 用户隔离（spec 验收 14）
# ==========================================================================

@pytest.fixture()
def client():
    from fastapi.testclient import TestClient

    from src.api.main import app

    reset_settings_cache()
    get_settings().redis_url = ""      # 走本地内存降级，CI 不依赖 Redis
    reset_session_store()
    return TestClient(app)


def test_session_carries_profile_across_requests(client):
    """第二通电话只补产量，行业/场景应从会话里接上（F-09）。"""
    sid = client.post("/api/session").json()["session_id"]

    first = client.post("/api/extract", json={
        "session_id": sid, "use_llm": False,
        "transcript_text": "[00:00] 销售：您好\n[00:05] 客户：我们是做药品的，要做追溯码查询。\n",
    }).json()
    assert first["need_profile"]["industry"] == "药品"
    assert first["need_profile"]["daily_volume"] is None

    second = client.post("/api/extract", json={
        "session_id": sid, "use_llm": False,
        "transcript_text": "[00:00] 销售：产量多少\n[00:05] 客户：日产15000盒左右。\n",
    }).json()
    # 本次转写里没有「药品」，能出现只可能来自会话
    assert second["need_profile"]["industry"] == "药品"
    assert second["need_profile"]["scenario"] == "追溯码查询"
    assert "15000" in second["need_profile"]["daily_volume"]
    assert "会话已有画像" in second["merge_report"]["sources"]


def test_session_is_isolated_between_users(client):
    """销售 A 的会话 ID 落到销售 B 手上也读不到内容——key 里带用户。"""
    from src.core.session_store import SessionStore

    store = SessionStore()
    sid = store.new_session_id()
    store.save("sales_a", sid, {"need_profile": {"industry": "药品"}})

    assert store.load("sales_a", sid) is not None
    assert store.load("sales_b", sid) is None


def test_session_without_id_stays_stateless(client):
    """不传 session_id 时行为与接入会话之前完全一致。"""
    body = {"use_llm": False,
            "transcript_text": "[00:00] 客户：我们是做药品的。\n"}
    assert client.post("/api/extract", json=body).json()["session_id"] == ""


def test_active_session_metric_tracks_lifecycle(client):
    sid = client.post("/api/session").json()["session_id"]
    active = [l for l in client.get("/metrics").text.splitlines()
              if l.startswith("cia_session_active")]
    assert active, "开会话后 cia_session_active 应有样本"

    assert client.delete(f"/api/session/{sid}").json()["status"] == "deleted"
    assert client.get(f"/api/session/{sid}").status_code == 404


def test_session_store_records_metric_on_both_backends():
    """回归：Redis 分支曾提前 return，跳过 record_session，指标在生产恒为 0。"""
    import inspect

    from src.core import session_store

    src = inspect.getsource(session_store.SessionStore.save)
    record_at = src.index("record_session")
    redis_return = src.index("return", src.index("setex"))
    assert record_at < redis_return, "record_session 必须在 Redis 分支 return 之前"


# ==========================================================================
# 鉴权与路径安全的回归用例
# ==========================================================================

def _forge_with_empty_secret(sub: str) -> str:
    """不经过 create_token，按攻击者的做法用空密钥直接签一个 HS256 token。"""
    import json

    from src.api.auth import _b64url_encode, _sign

    head = _b64url_encode(json.dumps({"alg": "HS256", "typ": "JWT"}).encode())
    body = _b64url_encode(json.dumps({"sub": sub, "exp": int(time.time()) + 999}).encode())
    return f"{head}.{body}.{_sign(f'{head}.{body}', '')}"


def test_api_key_mode_rejects_jwt_signed_with_empty_secret(client, monkeypatch):
    settings = get_settings()
    monkeypatch.setattr(settings, "auth_mode", "api_key")
    monkeypatch.setattr(settings, "api_key", "real-key")
    monkeypatch.setattr(settings, "jwt_secret", "")
    forged = {"Authorization": f"Bearer {_forge_with_empty_secret('attacker')}"}
    assert client.get("/api/feedback/stats", headers=forged).status_code == 401
    assert client.get("/api/feedback/stats", headers={"X-API-Key": "real-key"}).status_code == 200


def test_token_refused_without_jwt_secret(client, monkeypatch):
    from src.api import main

    monkeypatch.setattr(main.settings, "auth_mode", "jwt")
    monkeypatch.setattr(main.settings, "jwt_secret", "")
    assert client.post("/api/auth/token", json={"username": "a"}).status_code == 503


def test_jwt_users_from_dotenv_are_enforced(client, monkeypatch, tmp_path):
    """写在 .env（而不是系统环境变量）里的用户表也必须生效。"""
    from src.api import main
    from src.core.config import Settings

    monkeypatch.delenv("AUTH_JWT_USERS", raising=False)
    env = tmp_path / ".env"
    env.write_text("AUTH_JWT_USERS=alice:pw1,bob:pw2\n", encoding="utf-8")
    monkeypatch.setattr(main.settings, "auth_jwt_users", Settings(_env_file=env).auth_jwt_users)
    monkeypatch.setattr(main.settings, "auth_mode", "jwt")
    monkeypatch.setattr(main.settings, "jwt_secret", "s")
    # 前面的用例会重置配置缓存，签发 token 时读到的可能是另一个 Settings 对象
    monkeypatch.setattr(get_settings(), "jwt_secret", "s")

    def login(user: str, password: str) -> int:
        return client.post("/api/auth/token",
                           json={"username": user, "password": password}).status_code

    assert login("alice", "pw1") == 200
    assert login("alice", "wrong") == 401
    assert login("mallory", "x") == 401


@pytest.mark.parametrize("bad", ["../escaped", "a/b", "..\\x", "P-1\n", "x" * 65])
def test_proposal_id_cannot_escape_output_dir(client, bad):
    resp = client.post("/api/proposal", json={
        "transcript_text": "[00:00] 客户：我们做药品的。", "use_llm": False, "proposal_id": bad})
    assert resp.status_code == 400
