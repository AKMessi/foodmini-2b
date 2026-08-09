#!/usr/bin/env python3
"""Run deterministic FoodMini binary forensics through llama-server."""

from __future__ import annotations

import argparse
import base64
import json
import mimetypes
import re
import time
import urllib.error
import urllib.request
from pathlib import Path
from typing import Any

PROMPT = """Look carefully at the image.
Is the primary content edible food or drink?
Answer exactly:
FOOD
or
NOT_FOOD"""


def read_jsonl(path: Path) -> list[dict[str, Any]]:
    return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line]


def normalize_decision(text: str) -> str | None:
    matches = re.findall(r"(?m)^\s*(NOT_FOOD|FOOD)\s*$", text.upper())
    return matches[-1] if matches else None


def write_jsonl(path: Path, records: list[dict[str, Any]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(
        "".join(json.dumps(record, sort_keys=True) + "\n" for record in records),
        encoding="utf-8",
    )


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
            parsed = json.loads(raw)
        except json.JSONDecodeError:
            parsed = {"error": raw}
        return error.code, parsed, raw


def image_data_url(path: Path) -> str:
    mime = mimetypes.guess_type(path.name)[0] or "image/jpeg"
    return f"data:{mime};base64,{base64.b64encode(path.read_bytes()).decode()}"


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--url", default="http://127.0.0.1:8091/v1/chat/completions")
    parser.add_argument("--manifest", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--prompt-dir", type=Path, required=True)
    parser.add_argument("--variant", required=True)
    parser.add_argument("--max-examples", type=int)
    parser.add_argument("--max-new-tokens", type=int, default=12)
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()

    records = read_jsonl(args.manifest)
    if args.max_examples is not None:
        records = records[: args.max_examples]
    results: list[dict[str, Any]] = []
    args.prompt_dir.mkdir(parents=True, exist_ok=True)
    for index, record in enumerate(records, start=1):
        image_path = Path(record["local_image_path"])
        messages = [
            {
                "role": "user",
                "content": [
                    {"type": "image_url", "image_url": {"url": image_data_url(image_path)}},
                    {"type": "text", "text": PROMPT},
                ],
            }
        ]
        body: dict[str, Any] = {
            "messages": messages,
            "temperature": 0,
            "top_k": 1,
            "seed": args.seed,
            "max_tokens": args.max_new_tokens,
            "cache_prompt": False,
            "chat_template_kwargs": {"enable_thinking": False},
        }
        started = time.perf_counter()
        error = None
        status = 0
        response: dict[str, Any] = {}
        raw_response = ""
        try:
            status, response, raw_response = post_json(args.url, body)
            if status != 200:
                error = f"HTTP {status}: {raw_response}"
        except Exception as caught:  # Preserve request failures as benchmark records.
            error = f"{caught.__class__.__name__}: {caught}"
        latency = time.perf_counter() - started
        message = response.get("choices", [{}])[0].get("message", {}) if response else {}
        raw_output = message.get("content") or ""
        decision = normalize_decision(raw_output)
        expected = "NOT_FOOD" if record["is_non_food"] else "FOOD"
        prompt_record = {
            "example_id": record["example_id"],
            "variant": args.variant,
            "messages_without_embedded_image_bytes": [
                {
                    "role": "user",
                    "content": [
                        {
                            "type": "image_url",
                            "image_url": {"url": "data:<mime>;base64,<redacted>"},
                        },
                        {"type": "text", "text": PROMPT},
                    ],
                }
            ],
            "rendered_message": "embedded GGUF Jinja; image_url first; enable_thinking=false",
            "system_prompt": None,
            "user_prompt": PROMPT,
            "image_token_placement": "first user-content item before prompt text",
            "generation_parameters": {
                key: value for key, value in body.items() if key != "messages"
            },
        }
        result = {
            **prompt_record,
            "expected_decision": expected,
            "http_status": status,
            "request_body_without_image_bytes": {
                **{key: value for key, value in body.items() if key != "messages"},
                "messages": prompt_record["messages_without_embedded_image_bytes"],
            },
            "response": response,
            "raw_response": raw_response,
            "raw_output": raw_output,
            "reasoning_content": message.get("reasoning_content"),
            "normalized_decision": decision,
            "latency_seconds": latency,
            "error": error,
            "correct": decision == expected,
        }
        results.append(result)
        write_jsonl(args.output, results)
        (args.prompt_dir / f"{record['example_id']}.{args.variant}.json").write_text(
            json.dumps(prompt_record, indent=2, sort_keys=True) + "\n", encoding="utf-8"
        )
        print(f"{args.variant}: {index}/{len(records)}", flush=True)

    food = [record for record in results if record["expected_decision"] == "FOOD"]
    nonfood = [record for record in results if record["expected_decision"] == "NOT_FOOD"]
    summary = {
        "variant": args.variant,
        "records": len(results),
        "food_acceptance": (
            sum(record["normalized_decision"] == "FOOD" for record in food) / len(food)
            if food
            else None
        ),
        "nonfood_rejection": (
            sum(record["normalized_decision"] == "NOT_FOOD" for record in nonfood) / len(nonfood)
            if nonfood
            else None
        ),
        "accuracy": sum(bool(record["correct"]) for record in results) / len(results),
        "errors": sum(record["error"] is not None for record in results),
        "invalid_decisions": sum(record["normalized_decision"] is None for record in results),
        "mean_latency_seconds": sum(float(record["latency_seconds"]) for record in results)
        / len(results),
    }
    args.output.with_suffix(".summary.json").write_text(
        json.dumps(summary, indent=2, sort_keys=True) + "\n", encoding="utf-8"
    )
    print(json.dumps(summary, sort_keys=True))
    return 0 if summary["errors"] == 0 else 2


if __name__ == "__main__":
    raise SystemExit(main())
