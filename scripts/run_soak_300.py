#!/usr/bin/env python3
"""300-image zero-crash soak test against llama-server using the frozen v2 JSON schema grammar."""

from __future__ import annotations

import argparse
import base64
import json
import math
import mimetypes
import time
import urllib.error
import urllib.request
from pathlib import Path
from typing import Any

from foodmini.data.manifest import read_manifest
from foodmini.training.formatting import FormatTaxMode, Qwen35ConversationAdapter
from foodmini.validation import load_schema_v2, validate_prediction_v2
from scripts.generate_evaluation import expected_output


def _data_url(path: Path) -> str:
    mime = mimetypes.guess_type(path.name)[0] or "image/jpeg"
    return f"data:{mime};base64,{base64.b64encode(path.read_bytes()).decode()}"


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--manifest", type=Path, required=True)
    parser.add_argument("--url", default="http://127.0.0.1:8091/v1/chat/completions")
    parser.add_argument("--count", type=int, default=300)
    parser.add_argument("--max-tokens", type=int, default=384)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()

    records = read_manifest(args.manifest)
    if not records:
        raise ValueError("manifest is empty")
    total_count = len(records) if args.count <= 0 else args.count
    schema = load_schema_v2()
    adapter = Qwen35ConversationAdapter()
    sys_prompt = adapter.v2_system_prompt(FormatTaxMode.DIRECT_JSON)
    usr_prompt = adapter.v2_user_prompt()

    crashes = 0
    valid_v2 = 0
    latencies: list[float] = []
    outputs: list[dict[str, Any]] = []

    for idx in range(total_count):
        rec = records[idx % len(records)]
        img_path = Path(rec.local_image_path or rec.image_path_or_url)
        body = {
            "messages": [
                {"role": "system", "content": sys_prompt},
                {
                    "role": "user",
                    "content": [
                        {"type": "image_url", "image_url": {"url": _data_url(img_path)}},
                        {"type": "text", "text": usr_prompt},
                    ],
                },
            ],
            "json_schema": schema,
            "temperature": 0,
            "top_k": 1,
            "seed": 42,
            "max_tokens": args.max_tokens,
            "cache_prompt": False,
            "chat_template_kwargs": {"enable_thinking": False},
        }
        started = time.perf_counter()
        raw_text = ""
        error = None
        try:
            req = urllib.request.Request(
                args.url,
                data=json.dumps(body).encode(),
                headers={"Content-Type": "application/json"},
                method="POST",
            )
            with urllib.request.urlopen(req, timeout=120) as resp:
                payload = json.loads(resp.read().decode())
            raw_text = str(payload["choices"][0]["message"]["content"] or "")
        except Exception as exc:
            crashes += 1
            error = f"{exc.__class__.__name__}: {exc}"
        latency = time.perf_counter() - started
        latencies.append(latency)
        val_errors = validate_prediction_v2(raw_text, schema) if error is None else [error]
        ok = error is None and not val_errors
        valid_v2 += int(ok)
        outputs.append(
            {
                "soak_index": idx,
                "example_id": rec.example_id,
                "ok": ok,
                "error": error,
                "validation_errors": val_errors,
                "raw_text": raw_text,
                "expected": expected_output(rec),
                "latency_seconds": round(latency, 4),
            }
        )
        if (idx + 1) % 25 == 0:
            print(f"SOAK {idx + 1}/{total_count}: valid={valid_v2}, crashes={crashes}", flush=True)

    latencies.sort()
    summary = {
        "total_requests": total_count,
        "crashes": crashes,
        "schema_v2_valid_rate": round(valid_v2 / total_count, 4),
        "mean_latency_seconds": round(sum(latencies) / len(latencies), 4),
        "p95_latency_seconds": round(latencies[math.ceil(0.95 * len(latencies)) - 1], 4),
        "max_latency_seconds": round(latencies[-1], 4),
        "passed": crashes == 0 and valid_v2 == total_count,
    }
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(
        "".join(json.dumps(x, sort_keys=True) + "\n" for x in outputs), encoding="utf-8"
    )
    args.output.with_suffix(".summary.json").write_text(
        json.dumps(summary, indent=2, sort_keys=True) + "\n", encoding="utf-8"
    )
    print(json.dumps(summary, indent=2, sort_keys=True))
    return 0 if summary["passed"] else 2


if __name__ == "__main__":
    raise SystemExit(main())
