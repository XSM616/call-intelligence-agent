"""Redis 分布式会话记忆与隔离（用户新增需求）。

用途：
  1. 会话记忆——多轮通话/多通道需求合并的中间态（prior_profiles）跨请求持久化；
     一次通话的多轮录音（F-09）不再要求在同一请求里传齐。
  2. 会话隔离——按 user 维度隔离会话，销售 A 看不到销售 B 的草稿；
     key 结构 `cia:session:{user}:{session_id}`，天然按用户分区。
  3. 可观测性——record_session/end_session 联动 Prometheus 活跃会话指标。

provider 降级（与项目其他 provider 同哲学）：
  - redis_url 配置且 redis 包可用 → redis
  - 否则 → 本地内存（单实例开发/演示够用，进程重启即失）

启用方式（.env）：
  REDIS_URL=redis://localhost:6379/0
  不配则自动用本地内存。
"""

from __future__ import annotations

import json
import logging
import threading
import time
import uuid
from typing import Any, Optional

from ..core.config import get_settings
from ..observability import metrics

logger = logging.getLogger(__name__)

# 本地内存降级实现（进程内 dict + TTL 惰性清理）
_MEM: dict[str, tuple[float, str]] = {}  # key -> (expire_at, json)
_MEM_LOCK = threading.Lock()


class SessionStore:
    """会话读写门面。key = {prefix}{user}:{session_id}。"""

    def __init__(self) -> None:
        settings = get_settings()
        self._redis_url = settings.redis_url
        self._prefix = settings.redis_prefix
        self._ttl = settings.session_ttl_seconds
        self._redis = None
        self._use_redis = False
        if self._redis_url:
            self._init_redis()

    def _init_redis(self) -> None:
        try:
            import redis  # type: ignore

            self._redis = redis.Redis.from_url(self._redis_url, decode_responses=True)
            self._redis.ping()
            self._use_redis = True
            logger.info("会话存储使用 Redis：%s", self._redis_url)
        except Exception as exc:  # noqa: BLE001
            logger.warning("Redis 不可用，降级到本地内存会话：%s", exc)
            self._redis = None
            self._use_redis = False

    @property
    def backend(self) -> str:
        """当前实际生效的存储后端——降级是静默的，健康检查得能看出来。"""
        return "redis" if self._use_redis else "memory"

    # -- key 管理 ---------------------------------------------------------
    def _key(self, user: str, session_id: str) -> str:
        return f"{self._prefix}{user}:{session_id}"

    @staticmethod
    def new_session_id() -> str:
        return uuid.uuid4().hex[:12]

    # -- 读写 -------------------------------------------------------------
    def save(self, user: str, session_id: str, data: dict[str, Any]) -> None:
        """保存会话状态。data 需 JSON 可序列化（结构化的 prior_profiles 等）。"""
        payload = json.dumps(data, ensure_ascii=False)
        # ⚠️ 活跃会话埋点要覆盖两条路径。曾经写在函数末尾、而 Redis 分支提前
        # return，结果只有内存降级路径才记指标——恰好生产用的那条不记，
        # cia_session_active 在接了 Redis 的环境里恒为 0。
        metrics.record_session(user, session_id)
        if self._use_redis and self._redis is not None:
            try:
                self._redis.setex(self._key(user, session_id), self._ttl, payload)
                return
            except Exception:  # noqa: BLE001
                logger.warning("Redis 写入失败，降级内存", exc_info=True)
                self._use_redis = False
        with _MEM_LOCK:
            _MEM[self._key(user, session_id)] = (time.time() + self._ttl, payload)

    def load(self, user: str, session_id: str) -> Optional[dict[str, Any]]:
        key = self._key(user, session_id)
        if self._use_redis and self._redis is not None:
            try:
                raw = self._redis.get(key)
                if raw is None:
                    return None
                self._redis.expire(key, self._ttl)  # 滚动续期
                return json.loads(raw)
            except Exception:  # noqa: BLE001
                logger.warning("Redis 读取失败，降级内存", exc_info=True)
                self._use_redis = False
        with _MEM_LOCK:
            item = _MEM.get(key)
            if item is None:
                return None
            expire_at, payload = item
            if expire_at < time.time():
                _MEM.pop(key, None)
                return None
            return json.loads(payload)

    def delete(self, user: str, session_id: str) -> None:
        key = self._key(user, session_id)
        metrics.end_session(user, session_id)   # 同 save()：两条路径都要埋点
        if self._use_redis and self._redis is not None:
            try:
                self._redis.delete(key)
                return
            except Exception:  # noqa: BLE001
                self._use_redis = False
        with _MEM_LOCK:
            _MEM.pop(key, None)

    # -- 会话状态 ---------------------------------------------------------
    def save_profile(self, user: str, session_id: str, profile: Any) -> None:
        """保存需求画像中间态（NeedProfile → dict）。"""
        data = self.load(user, session_id) or {}
        data["need_profile"] = profile.model_dump(mode="json") if hasattr(profile, "model_dump") else profile
        self.save(user, session_id, data)

    def load_profile(self, user: str, session_id: str) -> Optional[dict]:
        data = self.load(user, session_id) or {}
        return data.get("need_profile")


_store: Optional[SessionStore] = None


def get_session_store() -> SessionStore:
    global _store
    if _store is None:
        _store = SessionStore()
    return _store


def reset_session_store() -> None:
    global _store
    _store = None
