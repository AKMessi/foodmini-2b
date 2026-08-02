#!/usr/bin/env python3
"""Generate resumable Food-R1 raw, parsed, and filtered JSONL artifacts."""

from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

from foodmini.data.manifest import read_manifest
from foodmini.teacher.backends import (
    TEACHER_ID,
    TEACHER_REVISION,
    LocalTransformersBackend,
    OpenAICompatibleBackend,
)
from foodmini.teacher.prompt import PROMPT_VERSION, build_teacher_prompt
from foodmini.teacher.validation import validate_teacher_output
from foodmini.utils.jsonl import AppendOnlyJsonl
from foodmini.utils.provenance import collect_provenance


def _extract_json(text: str) -> dict:
    stripped = text.strip()
    if stripped.startswith("```"):
        lines = stripped.splitlines()
        stripped = "\n".join(lines[1:-1])
        if stripped.lstrip().startswith("json"):
            stripped = stripped.lstrip()[4:].lstrip()
    value = json.loads(stripped)
    if not isinstance(value, dict):
        raise ValueError("teacher response must be a JSON object")
    return value


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("manifest", type=Path)
    parser.add_argument("output_dir", type=Path)
    parser.add_argument("--backend", choices=("http", "transformers"), default="http")
    parser.add_argument("--endpoint", default="http://127.0.0.1:8080")
    parser.add_argument("--seed", type=int, default=20260802)
    parser.add_argument("--max-retries", type=int, default=2)
    args = parser.parse_args()
    args.output_dir.mkdir(parents=True, exist_ok=True)
    backend = (
        OpenAICompatibleBackend(args.endpoint)
        if args.backend == "http"
        else LocalTransformersBackend()
    )
    raw = AppendOnlyJsonl(args.output_dir / "raw_responses.jsonl", key_field="example_id")
    parsed = AppendOnlyJsonl(args.output_dir / "parsed_responses.jsonl", key_field="example_id")
    filtered = AppendOnlyJsonl(args.output_dir / "filtered_responses.jsonl", key_field="example_id")
    provenance = collect_provenance(
        model_identifier=TEACHER_ID,
        model_revision=TEACHER_REVISION,
        manifest_path=args.manifest,
        config_path=None,
        random_seed=args.seed,
    )
    prompt = build_teacher_prompt()
    failures = 0
    for record in read_manifest(args.manifest):
        raw_record = raw.get(record.example_id)
        if raw_record is None:
            if not record.local_image_path:
                print(f"skip {record.example_id}: local image is required")
                failures += 1
                continue
            started = time.perf_counter()
            response = None
            retry_errors: list[str] = []
            attempts = 0
            for attempts in range(1, args.max_retries + 2):
                try:
                    response = backend.generate(
                        image_path=Path(record.local_image_path), prompt=prompt, seed=args.seed
                    )
                    break
                except Exception as error:  # boundary records external/runtime failures
                    retry_errors.append(f"{type(error).__name__}: {error}")
            latency = time.perf_counter() - started
            raw_record = {
                "example_id": record.example_id,
                "image_sha256": record.sha256,
                "model_id": TEACHER_ID,
                "model_revision": TEACHER_REVISION,
                "prompt_version": PROMPT_VERSION,
                "seed": args.seed,
                "attempt_count": attempts,
                "retry_count": max(0, attempts - 1),
                "retry_errors": retry_errors,
                "latency_seconds": latency,
                "runtime_metadata": response.runtime_metadata if response else {},
                "raw_response": response.text if response else None,
                "error": retry_errors[-1] if response is None else None,
            }
            raw.append(raw_record)
        if filtered.contains(record.example_id):
            continue
        response_text = raw_record.get("raw_response")
        if not isinstance(response_text, str):
            failures += 1
            continue
        try:
            output = _extract_json(response_text)
            decision = validate_teacher_output(output, record)
            parsed.append({"example_id": record.example_id, "output": output})
            filtered.append(
                {
                    "example_id": record.example_id,
                    "output": output,
                    "validation": decision.to_dict(),
                }
            )
        except (ValueError, json.JSONDecodeError) as error:
            filtered.append(
                {
                    "example_id": record.example_id,
                    "output": None,
                    "validation": {
                        "status": "rejected",
                        "rejection_reasons": ["unparseable_json"],
                        "parse_error": str(error),
                    },
                }
            )
            failures += 1
    provenance.finish(estimated_compute_cost_usd=None)
    provenance.write(args.output_dir / "provenance.json")
    return 1 if failures else 0


if __name__ == "__main__":
    raise SystemExit(main())
