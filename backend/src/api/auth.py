"""鉴权层（用户新增需求：生产部署必备）。

两种认证方式，按配置选择（auth_mode）：
  - api_key：X-API-Key 头。适合服务间调用 / 内部系统对接，最简单。
  - jwt：Authorization: Bearer <token>。适合销售工作台登录后调用，
        支持按用户（sales_name）维度做会话隔离与用量统计。

实现零重依赖：JWT 用标准库 hmac/hashlib/base64 做 HS256 签名，
不引入 PyJWT——与项目"本地无外部服务也能跑"的降级哲学一致。

启用方式（.env）：
  AUTH_MODE=api_key        # 默认：不配 key 时自动降级为关闭（开发期）
  AUTH_MODE=jwt
  API_KEY=xxxx             # api_key 模式下的静态密钥
  JWT_SECRET=xxxx          # jwt 模式下的签名密钥（HS256）
"""

from __future__ import annotations

import base64
import hashlib
import hmac
import json
import logging
import time
from typing import Optional

from fastapi import Depends, HTTPException, Request, status
from fastapi.security import HTTPAuthorizationCredentials, HTTPBearer

from ..core.config import get_settings

logger = logging.getLogger(__name__)

_bearer = HTTPBearer(auto_error=False)


def _b64url_encode(data: bytes) -> str:
    return base64.urlsafe_b64encode(data).rstrip(b"=").decode("ascii")


def _b64url_decode(data: str) -> bytes:
    padding = "=" * (-len(data) % 4)
    return base64.urlsafe_b64decode(data + padding)


def _sign(payload_b64: str, secret: str) -> str:
    """HMAC-SHA256 签名（JWT HS256）。"""
    sig = hmac.new(secret.encode("utf-8"), payload_b64.encode("ascii"), hashlib.sha256)
    return _b64url_encode(sig.digest())


def create_token(subject: str, *, ttl_seconds: int = 86400, secret: Optional[str] = None) -> str:
    """签发 JWT。subject 传销售工号/用户名（如 sales_name）。"""
    settings = get_settings()
    secret = secret or settings.jwt_secret
    if not secret:
        raise ValueError("JWT_SECRET 未配置，拒绝用空密钥签发 token")
    header = {"alg": "HS256", "typ": "JWT"}
    payload = {"sub": subject, "iat": int(time.time()), "exp": int(time.time()) + ttl_seconds}
    head_b64 = _b64url_encode(json.dumps(header, separators=(",", ":")).encode("utf-8"))
    pay_b64 = _b64url_encode(json.dumps(payload, separators=(",", ":")).encode("utf-8"))
    signing_input = f"{head_b64}.{pay_b64}"
    return f"{signing_input}.{_sign(signing_input, secret)}"


def verify_token(token: str, *, secret: Optional[str] = None) -> Optional[dict]:
    """校验 JWT。合法返回 payload，非法返回 None。"""
    settings = get_settings()
    secret = secret or settings.jwt_secret
    # 空密钥的签名谁都算得出来。api_key 模式通常不配 JWT_SECRET，
    # 不在这里拦，伪造一个 Bearer token 就能绕过 API Key
    if not secret:
        return None
    try:
        head_b64, pay_b64, sig = token.split(".")
        signing_input = f"{head_b64}.{pay_b64}"
        expected = _sign(signing_input, secret)
        if not hmac.compare_digest(sig, expected):
            return None
        payload = json.loads(_b64url_decode(pay_b64))
        if payload.get("exp", 0) < time.time():
            return None
        return payload
    except Exception:  # noqa: BLE001 —— 任何解析失败都视为无效 token
        return None


def _api_key_ok(key: str) -> bool:
    settings = get_settings()
    if not settings.api_key:
        return False
    return hmac.compare_digest(key.strip(), settings.api_key)


def authenticate(
    request: Request,
    credentials: Optional[HTTPAuthorizationCredentials] = Depends(_bearer),
) -> dict:
    """FastAPI 依赖：校验请求身份，返回 {sub, auth_mode}。

    未启用鉴权（AUTH_MODE=off / 未配置任何密钥）时直接放行——开发期零配置。
    启用后所有受保护端点必须带合法凭据，否则 401。
    """
    settings = get_settings()
    mode = settings.auth_mode

    if mode == "off":
        return {"sub": "", "auth_mode": "off"}

    # 1) API Key：X-API-Key 头
    api_key = request.headers.get("X-API-Key", "")
    if api_key and _api_key_ok(api_key):
        return {"sub": "service", "auth_mode": "api_key"}

    # 2) JWT：Authorization: Bearer
    if credentials is not None:
        payload = verify_token(credentials.credentials)
        if payload:
            return {"sub": payload.get("sub", ""), "auth_mode": "jwt"}

    raise HTTPException(
        status_code=status.HTTP_401_UNAUTHORIZED,
        detail="未认证：请提供 X-API-Key 或有效的 Bearer Token",
        headers={"WWW-Authenticate": "Bearer"},
    )


def require_sales(
    auth: dict = Depends(authenticate),
) -> dict:
    """要求调用者是已登录的销售（jwt 模式且 sub 非空）。

    api_key 模式（服务间调用）视作系统级调用，同样放行；
    off 模式（开发期）放行。
    """
    if auth["auth_mode"] == "off" or auth["auth_mode"] == "api_key":
        return auth
    if not auth.get("sub"):
        raise HTTPException(status.HTTP_401_UNAUTHORIZED, "无效的用户身份")
    return auth
