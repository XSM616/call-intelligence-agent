"""审计日志：谁生成了哪份方案、Harness 拦了什么改成了什么、销售审核时改了什么。

为什么要有：方案是发给客户的对外材料。出了合规问题（报价承诺、串客户、编造参数），
要能回答"这句话是模型写的还是销售改的、当时有没有被拦、拦下后换成了什么"。
Langfuse 记的是调试用的链路追踪，会采样、会过期，不能当审计凭据。

存储：按天切分的 JSONL，只追加不修改（outputs/audit/audit-YYYY-MM-DD.jsonl）。
零依赖，和项目"本地零外部服务也能跑"的哲学一致；上生产时用 Filebeat 之类
把这个目录采到日志平台即可，格式不用变。开关是 constraints.yaml 的 quality_control.audit_log。

记录里含方案原文片段（被拦下的句子），属于内部数据，保留期限按公司数据制度执行。
"""

from __future__ import annotations

import json
import threading
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Iterator, Optional

import yaml

from ..core.config import get_settings


class AuditLog:
    def __init__(self, directory: Path, enabled: bool = True) -> None:
        self.directory = Path(directory)
        self.enabled = enabled
        self._lock = threading.Lock()

    def write(self, event: str, *, user: str, proposal_id: str, **payload: Any) -> None:
        if not self.enabled:
            return
        now = datetime.now(timezone.utc)
        record = {"ts": now.isoformat(), "event": event, "user": user,
                  "proposal_id": proposal_id, **payload}
        line = json.dumps(record, ensure_ascii=False, default=str)
        path = self.directory / f"audit-{now:%Y-%m-%d}.jsonl"
        with self._lock:
            self.directory.mkdir(parents=True, exist_ok=True)
            with path.open("a", encoding="utf-8") as f:
                f.write(line + "\n")

    def read(self, proposal_id: Optional[str] = None) -> Iterator[dict]:
        """按时间顺序读出全部记录（可按方案过滤）。审计查询和测试用。"""
        for path in sorted(self.directory.glob("audit-*.jsonl")):
            for line in path.read_text(encoding="utf-8").splitlines():
                if not line.strip():
                    continue
                rec = json.loads(line)
                if proposal_id is None or rec.get("proposal_id") == proposal_id:
                    yield rec


def harness_summary(report: dict) -> dict:
    """从 HarnessReport 里摘审计要的部分：拦了什么、谁拦的、改成了什么。"""
    findings = report.get("findings") or []
    return {
        "blocked": [
            {k: f.get(k) for k in ("rule_id", "detector", "location", "original", "replacement")}
            for f in findings if f.get("action") == "block"
        ],
        "auto_fixed": report.get("auto_fixed", 0),
        "warnings": [f.get("message") for f in findings if f.get("action") == "warn"],
    }


_audit: Optional[AuditLog] = None


def get_audit_log() -> AuditLog:
    global _audit
    if _audit is None:
        s = get_settings()
        enabled = True
        try:
            cfg = yaml.safe_load((s.harness_dir / "constraints.yaml").read_text(encoding="utf-8"))
            enabled = bool(cfg["harness"]["quality_control"].get("audit_log", True))
        except Exception:  # noqa: BLE001 —— 读不到配置时宁可多记
            pass
        _audit = AuditLog(s.output_dir / "audit", enabled=enabled)
    return _audit
