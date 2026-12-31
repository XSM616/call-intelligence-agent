"""用真实模型检查每条测试通话的九个字段。

从 backend 运行 python -m pytest -q -s scripts/live_need_eval.py。
只会调用 pytest 实际选中的样本，支持 -k T001 单条复跑。
"""

from __future__ import annotations

import hashlib
import json
import time
from concurrent.futures import FIRST_COMPLETED, ThreadPoolExecutor, wait
from datetime import datetime, timezone
from itertools import islice

import pytest
from openai import APIError

from src.agents.asr_agent import ASRAgent
from src.agents.need_extractor import NeedExtractor
from src.core.config import get_settings
from src.core.llm import LLMClient
from src.eval.need_eval import EXPANSION_DIR, compare_field, load_gold
from src.models.schemas import NEED_FIELDS


CASES = {r["sample_id"]: r for r in load_gold(dataset="test")}


def _run_case(sample_id, asr, extractor):
    row = CASES[sample_id]
    dialogue = asr.transcribe(transcript_text=row["transcript"]).dialogue_text()
    started = time.monotonic()
    try:
        # 与线上共用提示词、真实请求及画像解析，直接测模型分支，避免规则回填。
        profile = extractor._extract_by_llm(dialogue, channel="通话")
    except APIError as exc:
        result = {"status": "api_error", "error": type(exc).__name__,
                  "http_status": getattr(exc, "status_code", None), "provider_code": exc.code}
    except ValueError as exc:
        result = {"status": "invalid_output", "error": type(exc).__name__}
    else:
        predicted = profile.model_dump(mode="json", include=set(NEED_FIELDS))
        expected = row["gold_need_profile"]
        missed = {f: {"expected": expected[f], "actual": predicted[f]} for f in NEED_FIELDS
                  if not compare_field(f, predicted[f], expected[f], strict=False)}
        result = {"status": "scored", "predicted": predicted, "differences": missed}
    return {"sample_id": sample_id, "seconds": round(time.monotonic() - started, 2), **result}


def _save(path, metadata, selected, results):
    ordered = [results[sid] for sid in selected if sid in results]
    scored = [r for r in ordered if r["status"] == "scored"]
    hits = {f: sum(f not in r["differences"] for r in scored) for f in NEED_FIELDS}
    total = len(scored) * len(NEED_FIELDS)
    payload = {
        **metadata, "selected": len(selected), "finished": len(ordered),
        "scored": len(scored), "all_fields_correct": sum(not r["differences"] for r in scored),
        "correct_fields": sum(hits.values()), "scored_fields": total,
        "field_accuracy": round(sum(hits.values()) / total, 4) if total else None,
        "field_hits": hits, "per_sample": ordered,
    }
    tmp = path.with_suffix(".tmp")
    tmp.write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")
    tmp.replace(path)


@pytest.fixture(scope="module")
def live_results(request):
    selected = [item.callspec.params["sample_id"] for item in request.session.items
                if item.module is request.module]
    settings = get_settings()
    client = LLMClient(settings)
    if not client.available:
        pytest.exit("真实模型客户端不可用，请检查模型配置和凭证。", returncode=2)
    extractor = NeedExtractor(settings, llm=client)
    asr = ASRAgent(settings)
    output = settings.output_dir / "eval_v1"
    output.mkdir(parents=True, exist_ok=True)
    now = datetime.now(timezone.utc)
    path = output / f"need_live_{now:%Y%m%dT%H%M%S%fZ}.json"
    metadata = {"started_utc": now.isoformat(), "provider": settings.llm_provider,
                "model": client.model, "mode": "llm_only", "dataset": "test",
                "temperature": settings.llm_temperature, "timeout_seconds": settings.llm_timeout,
                "dataset_sha256": hashlib.sha256((EXPANSION_DIR / "test.yaml").read_bytes()).hexdigest()}
    results = {}
    print(f"Model: {client.model} | {len(selected)} samples | {path}", flush=True)

    def record(result):
        sid = result["sample_id"]
        results[sid] = result
        _save(path, metadata, selected, results)
        if result["status"] != "scored":
            print(f"{sid} {result['status']}: {result['error']} HTTP={result.get('http_status')} "
                  f"code={result.get('provider_code')}", flush=True)
        if len(results) == 1 or len(results) % 10 == 0:
            print(f"Completed {len(results)}/{len(selected)}", flush=True)

    first = _run_case(selected[0], asr, extractor)
    record(first)
    if first["status"] == "api_error":
        pytest.exit(f"首次真实模型请求失败，详见 {path}", returncode=2)

    remaining = iter(selected[1:])
    stop = False
    api_failures = 0
    with ThreadPoolExecutor(max_workers=4) as pool:
        pending = {pool.submit(_run_case, sid, asr, extractor) for sid in islice(remaining, 4)}
        while pending:
            done, pending = wait(pending, return_when=FIRST_COMPLETED)
            for future in done:
                result = future.result()
                record(result)
                api_failures = api_failures + 1 if result["status"] == "api_error" else 0
                if result.get("http_status") in (401, 402, 403, 404) or api_failures >= 4:
                    stop = True
            if not stop:
                pending.update(pool.submit(_run_case, sid, asr, extractor)
                               for sid in islice(remaining, len(done)))
    if stop:
        pytest.exit(f"模型服务请求失败，本轮提前结束，详见 {path}", returncode=2)
    return results


@pytest.mark.parametrize("sample_id", list(CASES))
def test_live_need_fields(sample_id, live_results):
    result = live_results[sample_id]
    assert result["status"] == "scored", result
    assert not result["differences"], result["differences"]
