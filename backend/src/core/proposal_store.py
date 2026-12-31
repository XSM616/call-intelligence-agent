"""方案留档：系统生成的方案原样存一份，销售审核后的版本和改动也存进来。

为什么要存"生成时的原样"：采纳率、哪些字段最常被改、销售修正后的需求画像
（= 真实标注）都要拿"系统给的"和"销售最后发出去的"做对比。只存最终版就什么都算不出来。

存储：一份方案一个 JSON 文件（outputs/proposals/<proposal_id>.json），写入先落临时文件再替换，
不会写出半截文件。单实例足够；多实例部署时换成数据库表，接口不变。
"""

from __future__ import annotations

import json
import re
import threading
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Optional

from .config import get_settings

# proposal_id 会拼进文件路径，只允许安全字符，防路径穿越
_ID_RE = re.compile(r"^[A-Za-z0-9_\-]{1,64}$")


def is_valid_proposal_id(proposal_id: str) -> bool:
    return bool(_ID_RE.fullmatch(proposal_id or ""))


class ProposalStore:
    def __init__(self, directory: Path) -> None:
        self.directory = Path(directory)
        self._lock = threading.Lock()

    def _path(self, proposal_id: str) -> Path:
        if not is_valid_proposal_id(proposal_id):
            raise ValueError(f"非法的方案编号：{proposal_id!r}")
        return self.directory / f"{proposal_id}.json"

    def _write(self, path: Path, record: dict) -> None:
        self.directory.mkdir(parents=True, exist_ok=True)
        tmp = path.with_suffix(".tmp")
        tmp.write_text(json.dumps(record, ensure_ascii=False, indent=1, default=str), encoding="utf-8")
        tmp.replace(path)

    def save_generated(
        self, proposal_id: str, *, user: str, transcript: str, need_profile: dict,
        proposal: dict, harness: dict, degraded: list, meta: Optional[dict] = None,
    ) -> None:
        record = {
            "proposal_id": proposal_id,
            "created_at": datetime.now(timezone.utc).isoformat(),
            "created_by": user,
            "meta": meta or {},
            "transcript": transcript,
            "generated": {"need_profile": need_profile, "proposal": proposal},
            "harness": harness,
            "degraded": degraded,
            "reviews": [],
        }
        path = self._path(proposal_id)
        with self._lock:
            self._write(path, record)

    def load(self, proposal_id: str) -> Optional[dict]:
        path = self._path(proposal_id)
        if not path.exists():
            return None
        return json.loads(path.read_text(encoding="utf-8"))

    def add_review(self, proposal_id: str, review: dict[str, Any]) -> dict:
        """追加一次审核（可多次：退回修改后再确认）。最后一次为准。"""
        path = self._path(proposal_id)
        with self._lock:
            record = json.loads(path.read_text(encoding="utf-8"))
            record["reviews"].append(review)
            self._write(path, record)
        return record

    def records(self) -> list[dict]:
        if not self.directory.exists():
            return []
        return [json.loads(p.read_text(encoding="utf-8"))
                for p in sorted(self.directory.glob("*.json"))]


_store: Optional[ProposalStore] = None


def get_proposal_store() -> ProposalStore:
    global _store
    if _store is None:
        _store = ProposalStore(get_settings().output_dir / "proposals")
    return _store
