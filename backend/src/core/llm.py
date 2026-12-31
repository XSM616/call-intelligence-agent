"""LLM 客户端封装（OpenAI 兼容协议）。

一套代码同时对接：
  - vLLM 本地推理服务（spec 5.8，私有化部署）
  - DashScope / Qwen 云端（开发期用）
  - OpenAI

结构化输出走两级保障（对应 spec 5.8.2「部署层管语法、应用层管语义」）：
  1. 部署层：vLLM 的 guided decoding（extra_body.guided_json）/ 其他家的
     response_format=json_object，让模型直接吐合法 JSON；
  2. 应用层：本模块的 `_extract_json` 兜底解析（去 markdown 围栏、截取最外层
     花括号），再交给 Pydantic 强校验。

`available` 为 False 时调用方应走规则降级——离线也要能跑通全链路。
"""

from __future__ import annotations

import json
import logging
import re
import time
from typing import Any, Optional

from .config import Settings, get_settings

logger = logging.getLogger(__name__)


class LLMUnavailable(RuntimeError):
    """没有可用的 LLM provider（未配置 key 或依赖缺失）。"""


class LLMClient:
    def __init__(self, settings: Optional[Settings] = None) -> None:
        self.settings = settings or get_settings()
        self._client: Any = None
        self._init_error: Optional[str] = None
        if self.settings.llm_provider != "offline":
            self._init_client()

    # -- 生命周期 ---------------------------------------------------------
    def _init_client(self) -> None:
        try:
            from openai import OpenAI
        except ImportError as exc:  # pragma: no cover
            self._init_error = f"openai 包未安装: {exc}"
            logger.warning("LLM 不可用，降级到规则模式：%s", self._init_error)
            return

        base_url, api_key, _ = self.settings.resolved_llm()
        if not api_key:
            self._init_error = "未配置 API key"
            return
        try:
            self._client = OpenAI(
                base_url=base_url,
                api_key=api_key,
                timeout=self.settings.llm_timeout,
                max_retries=self.settings.llm_max_retries,
            )
        except Exception as exc:  # pragma: no cover
            self._init_error = str(exc)
            logger.warning("LLM 初始化失败，降级到规则模式：%s", exc)

    @property
    def available(self) -> bool:
        return self._client is not None

    @property
    def model(self) -> str:
        return self.settings.resolved_llm()[2]

    @property
    def status(self) -> str:
        if self.available:
            return f"{self.settings.llm_provider}:{self.model}"
        return f"offline（{self._init_error or '未配置'}）"

    # -- 调用 -------------------------------------------------------------
    def chat(
        self,
        system: str,
        user: str,
        *,
        temperature: Optional[float] = None,
        max_tokens: int = 2048,
    ) -> str:
        if not self.available:
            raise LLMUnavailable(self._init_error or "LLM provider = offline")
        started = time.monotonic()
        resp = self._client.chat.completions.create(
            model=self.model,
            messages=[
                {"role": "system", "content": system},
                {"role": "user", "content": user},
            ],
            temperature=self.settings.llm_temperature if temperature is None else temperature,
            max_tokens=max_tokens,
        )
        _record_usage(self, "chat", resp, started)
        return (resp.choices[0].message.content or "").strip()

    def chat_json(
        self,
        system: str,
        user: str,
        *,
        schema: Optional[dict] = None,
        temperature: Optional[float] = None,
        max_tokens: int = 2048,
    ) -> dict:
        """结构化输出。有 schema 且跑在 vLLM 上时启用 guided decoding。"""
        if not self.available:
            raise LLMUnavailable(self._init_error or "LLM provider = offline")

        kwargs: dict[str, Any] = {
            "model": self.model,
            "messages": [
                {"role": "system", "content": system},
                {"role": "user", "content": user},
            ],
            "temperature": self.settings.llm_temperature if temperature is None else temperature,
            "max_tokens": max_tokens,
        }

        started = time.monotonic()

        if schema and self.settings.llm_provider == "vllm":
            # vLLM guided decoding：JSON Schema 级约束，输出必然合法
            kwargs["extra_body"] = {"guided_json": schema}
        else:
            kwargs["response_format"] = {"type": "json_object"}

        try:
            resp = self._client.chat.completions.create(**kwargs)
        except Exception as exc:
            # 某些兼容端点不支持 response_format，去掉重试一次
            if "response_format" in kwargs:
                logger.debug("response_format 不被支持，退回纯文本模式：%s", exc)
                kwargs.pop("response_format", None)
                resp = self._client.chat.completions.create(**kwargs)
            else:
                raise
        _record_usage(self, "chat_json", resp, started)
        raw = (resp.choices[0].message.content or "").strip()
        return _extract_json(raw)


def _extract_json(raw: str) -> dict:
    """从模型输出里抠出 JSON 对象。

    依次尝试：直接 parse → 去 markdown 围栏 → 截取最外层 {...}。
    """
    if not raw:
        raise ValueError("LLM 返回空内容")

    try:
        parsed = json.loads(raw)
        if isinstance(parsed, dict):
            return parsed
    except json.JSONDecodeError:
        pass

    fence = re.search(r"```(?:json)?\s*(.+?)```", raw, re.DOTALL)
    if fence:
        try:
            parsed = json.loads(fence.group(1).strip())
            if isinstance(parsed, dict):
                return parsed
        except json.JSONDecodeError:
            pass

    start, end = raw.find("{"), raw.rfind("}")
    if start != -1 and end > start:
        try:
            parsed = json.loads(raw[start : end + 1])
            if isinstance(parsed, dict):
                return parsed
        except json.JSONDecodeError:
            pass

    raise ValueError(f"无法从 LLM 输出解析 JSON：{raw[:200]}")


def _record_usage(client: LLMClient, operation: str, resp: object, started: float) -> None:
    """记录一次 LLM 调用的 token 消耗与耗时（Prometheus 指标）。"""
    try:
        from ..observability.metrics import LLMUsage, llm_call

        prompt_tokens, completion_tokens = LLMUsage.from_response(resp)
        llm_call(
            client.settings.llm_provider,
            client.model,
            operation,
            prompt_tokens=prompt_tokens,
            completion_tokens=completion_tokens,
            duration_seconds=time.monotonic() - started,
        )
    except Exception:  # noqa: BLE001 —— 监控失败不影响主流程
        logger.debug("LLM 用量上报失败", exc_info=True)


_default_client: Optional[LLMClient] = None


def get_llm() -> LLMClient:
    global _default_client
    if _default_client is None:
        _default_client = LLMClient()
    return _default_client


def reset_llm() -> None:
    global _default_client
    _default_client = None
