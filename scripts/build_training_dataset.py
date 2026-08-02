#!/usr/bin/env python3
"""Build a deterministic, leakage-safe Qwen multimodal SFT mixture."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import yaml

from foodmini.data.manifest import read_jsonl_objects, read_manifest, write_jsonl_objects
from foodmini.data.models import SplitRole
from foodmini.training.dataset_builder import (
    build_mixture,
    build_partial_supervision,
    build_smoke_supervision,
)
from foodmini.training.formatting import Qwen35ConversationAdapter


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("manifest", type=Path)
    parser.add_argument("config", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--teacher-filtered", type=Path)
    parser.add_argument("--role", choices=("train", "validation"), default="train")
    args = parser.parse_args()
    config = yaml.safe_load(args.config.read_text(encoding="utf-8"))
    if config.get("data", {}).get("supervision_mode") == "reviewed_field_level_partial":
        records = read_manifest(args.manifest)
        is_smoke = int(config.get("data", {}).get("max_train_examples", 0)) == 20
        supervision = (
            build_smoke_supervision(records)
            if is_smoke
            else build_partial_supervision(records, required_role=SplitRole(args.role))
        )
        write_jsonl_objects(args.output, (item.to_dict() for item in supervision))
        counts: dict[str, int] = {}
        for item in supervision:
            counts[item.task_type.value] = counts.get(item.task_type.value, 0) + 1
        print(
            json.dumps(
                {"count": len(supervision), "task_counts": counts, "output": str(args.output)},
                sort_keys=True,
            )
        )
        return 0
    teacher = {}
    if args.teacher_filtered:
        teacher = {item["example_id"]: item for item in read_jsonl_objects(args.teacher_filtered)}
    mixture = config.get("mixture_percentages") or config.get("data", {}).get("mixture_percentages")
    total = config.get("total_examples") or config.get("data", {}).get("train_examples")
    seed = config.get("seed") or config.get("training", {}).get("seed")
    if mixture is None or total is None or seed is None:
        raise ValueError("config must define mixture percentages, total examples, and seed")
    examples = build_mixture(
        read_manifest(args.manifest),
        teacher_outputs=teacher,
        percentages=mixture,
        total=int(total),
        seed=int(seed),
    )
    adapter = Qwen35ConversationAdapter()
    output = [
        {
            **item,
            "messages": adapter.messages(
                image=item["image"],
                user_prompt="Analyze the image for food and return the required JSON.",
                assistant_output=item["assistant_output"],
            ),
        }
        for item in examples
    ]
    write_jsonl_objects(args.output, output)
    print(json.dumps({"count": len(output), "output": str(args.output)}, sort_keys=True))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
