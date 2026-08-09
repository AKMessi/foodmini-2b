#!/usr/bin/env python3
"""Canonical FoodMini llama-server client with constrained JSON and one retry."""

from __future__ import annotations

import argparse
import base64
import json
import mimetypes
import time
import urllib.error
import urllib.request
from dataclasses import asdict
from pathlib import Path
from typing import Any

from validate_mobile_output import load_mobile_schema, validate_mobile_output

ROOT = Path(__file__).resolve().parents[1]
DEFAULT_PROMPT = ROOT / "prompts/foodmini_mobile_v1.txt"


def image_data_url(path: Path) -> str:
    mime = mimetypes.guess_type(path.name)[0] or "image/jpeg"
    return f"data:{mime};base64,{base64.b64encode(path.read_bytes()).decode()}"


def post_json(url: str, body: dict[str, Any]) -> tuple[int, dict[str, Any], str]:
    request = urllib.request.Request(
        url,
        data=json.dumps(body).encode(),
        headers={"Content-Type": "application/json"},
        method="POST",
    )
    try:
        with urllib.request.urlopen(request, timeout=180) as response:
            raw = response.read().decode()
            return response.status, json.loads(raw), raw
    except urllib.error.HTTPError as error:
        raw = error.read().decode()
        try:
            value = json.loads(raw)
        except json.JSONDecodeError:
            value = {"error": raw}
        return error.code, value, raw


def infer(
    image: Path,
    *,
    url: str,
    prompt: str,
    schema: dict[str, Any],
    seed: int = 42,
    max_tokens: int = 128,
    retry: bool = True,
) -> dict[str, Any]:
    messages = [
        {
            "role": "user",
            "content": [
                {"type": "image_url", "image_url": {"url": image_data_url(image)}},
                {"type": "text", "text": prompt},
            ],
        }
    ]
    body = {
        "messages": messages,
        "json_schema": schema,
        "temperature": 0,
        "top_k": 1,
        "seed": seed,
        "max_tokens": max_tokens,
        "cache_prompt": False,
        "chat_template_kwargs": {"enable_thinking": False},
    }
    attempts: list[dict[str, Any]] = []
    total_started = time.perf_counter()
    for attempt_index in range(2 if retry else 1):
        started = time.perf_counter()
        try:
            status, response, raw_response = post_json(url, body)
            message = response.get("choices", [{}])[0].get("message", {})
            raw_output = message.get("content") or ""
            validation = validate_mobile_output(raw_output, schema)
            error = None if status == 200 else f"HTTP {status}"
        # Return a structured failure; never pass malformed output through.
        except Exception as caught:
            status = 0
            response = {}
            raw_response = ""
            raw_output = ""
            validation = validate_mobile_output(raw_output, schema)
            error = f"{caught.__class__.__name__}: {caught}"
        attempts.append(
            {
                "attempt": attempt_index + 1,
                "http_status": status,
                "raw_response": raw_response,
                "raw_output": raw_output,
                "response": response,
                "validation": asdict(validation),
                "error": error,
                "latency_seconds": time.perf_counter() - started,
            }
        )
        if error is None and validation.semantic_valid:
            return {
                "ok": True,
                "output": validation.value,
                "failure": None,
                "attempts": attempts,
                "retry_count": attempt_index,
                "latency_seconds": time.perf_counter() - total_started,
            }
    return {
        "ok": False,
        "output": None,
        "failure": {
            "code": "foodmini_invalid_output",
            "message": "llama.cpp did not return semantically valid FoodMini JSON",
            "validation_errors": attempts[-1]["validation"]["errors"],
        },
        "attempts": attempts,
        "retry_count": len(attempts) - 1,
        "latency_seconds": time.perf_counter() - total_started,
    }


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("image", type=Path)
    parser.add_argument("--url", default="http://127.0.0.1:8091/v1/chat/completions")
    parser.add_argument("--prompt", type=Path, default=DEFAULT_PROMPT)
    parser.add_argument("--schema", type=Path)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--max-tokens", type=int, default=128)
    parser.add_argument("--no-retry", action="store_true")
    args = parser.parse_args()
    schema = load_mobile_schema(args.schema) if args.schema else load_mobile_schema()
    result = infer(
        args.image,
        url=args.url,
        prompt=args.prompt.read_text(encoding="utf-8").strip(),
        schema=schema,
        seed=args.seed,
        max_tokens=args.max_tokens,
        retry=not args.no_retry,
    )
    print(json.dumps(result, indent=2, sort_keys=True))
    return 0 if result["ok"] else 2


if __name__ == "__main__":
    raise SystemExit(main())
