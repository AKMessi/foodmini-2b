#!/usr/bin/env python3
"""300-image zero-crash soak test against llama-server using the frozen v2 JSON schema grammar."""

from __future__ import annotations

import argparse
import base64
import io
import json
import math
import mimetypes
import time
import urllib.error
import urllib.request
from pathlib import Path
from typing import Any

from PIL import Image

from foodmini.data.manifest import read_manifest
from foodmini.training.formatting import FormatTaxMode, Qwen35ConversationAdapter
from foodmini.validation import load_schema_v2, validate_prediction_v2
from scripts.generate_evaluation import expected_output

# Flat grammar-safe fallback in case a llama.cpp version rejects oneOf/$defs in json_schema
FLAT_V2_GRAMMAR_SCHEMA: dict[str, Any] = {
    "type": "object",
    "additionalProperties": False,
    "required": ["is_food", "ambiguity", "foods"],
    "properties": {
        "is_food": {"type": "boolean"},
        "ambiguity": {
            "type": "string",
            "enum": ["clear", "partial_occlusion", "low_quality_or_ambiguous"],
        },
        "foods": {
            "type": "array",
            "maxItems": 12,
            "items": {
                "type": "object",
                "additionalProperties": False,
                "required": ["name", "mass_bucket", "estimated_mass_g"],
                "properties": {
                    "name": {"type": "string", "minLength": 1, "maxLength": 100},
                    "mass_bucket": {
                        "type": "string",
                        "enum": [
                            "1-5g",
                            "6-15g",
                            "16-30g",
                            "31-60g",
                            "61-120g",
                            "121-250g",
                            "251-500g",
                            "gt_500g",
                        ],
                    },
                    "estimated_mass_g": {"type": "integer", "minimum": 1, "maximum": 3000},
                    "cooking_method": {
                        "type": "string",
                        "enum": [
                            "raw",
                            "grilled",
                            "roasted",
                            "fried",
                            "boiled",
                            "steamed",
                            "baked",
                            "mixed_or_unknown",
                        ],
                    },
                },
            },
        },
    },
}


def _data_url(path: Path, max_dim: int = 1024) -> str:
    """Normalize image to RGB JPEG <= max_dim so huge Wikimedia PNG/CMYK files never crash llama-server."""
    try:
        with Image.open(path) as img:
            rgb = img.convert("RGB")
            rgb.thumbnail((max_dim, max_dim))
            buf = io.BytesIO()
            rgb.save(buf, format="JPEG", quality=90)
            return f"data:image/jpeg;base64,{base64.b64encode(buf.getvalue()).decode()}"
    except Exception:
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
    active_grammar_schema: dict[str, Any] = schema

    for idx in range(total_count):
        rec = records[idx % len(records)]
        img_path = Path(rec.local_image_path or rec.image_path_or_url)
        if not img_path.is_file():
            continue
        img_url = _data_url(img_path)

        def _make_body(gschema: dict[str, Any]) -> dict[str, Any]:
            return {
                "messages": [
                    {"role": "system", "content": sys_prompt},
                    {
                        "role": "user",
                        "content": [
                            {"type": "image_url", "image_url": {"url": img_url}},
                            {"type": "text", "text": usr_prompt},
                        ],
                    },
                ],
                "json_schema": gschema,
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
            body = _make_body(active_grammar_schema)
            req = urllib.request.Request(
                args.url,
                data=json.dumps(body).encode(),
                headers={"Content-Type": "application/json"},
                method="POST",
            )
            try:
                with urllib.request.urlopen(req, timeout=180) as resp:
                    payload = json.loads(resp.read().decode())
            except urllib.error.HTTPError as http_err:
                if http_err.code == 400 and active_grammar_schema is schema:
                    print(
                        "INFO: llama-server rejected oneOf schema with HTTP 400; switching to flat v2 grammar schema.",
                        flush=True,
                    )
                    active_grammar_schema = FLAT_V2_GRAMMAR_SCHEMA
                    req2 = urllib.request.Request(
                        args.url,
                        data=json.dumps(_make_body(active_grammar_schema)).encode(),
                        headers={"Content-Type": "application/json"},
                        method="POST",
                    )
                    with urllib.request.urlopen(req2, timeout=180) as resp:
                        payload = json.loads(resp.read().decode())
                else:
                    raise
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

    done_count = max(1, len(outputs))
    latencies.sort()
    summary = {
        "total_requests": len(outputs),
        "crashes": crashes,
        "schema_v2_valid_rate": round(valid_v2 / done_count, 4),
        "mean_latency_seconds": round(sum(latencies) / len(latencies), 4) if latencies else None,
        "p95_latency_seconds": (
            round(latencies[math.ceil(0.95 * len(latencies)) - 1], 4) if latencies else None
        ),
        "max_latency_seconds": round(latencies[-1], 4) if latencies else None,
        "passed": crashes == 0 and valid_v2 == len(outputs),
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
