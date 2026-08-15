"""Fail-closed validation for v0.2 GPU configurations."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import yaml

BASE_ID = "Qwen/Qwen3.5-2B"
BASE_REVISION = "15852e8c16360a2fea060d615a32b45270f8a8fc"
ADAPTER_SHA256 = "679a5b80d5c953eb1d145e13a37ac8e3c3f989e9126603ba1601617cc89c7560"


def load_v02_config(path: Path) -> dict[str, Any]:
    value = yaml.safe_load(path.read_text(encoding="utf-8"))
    if not isinstance(value, dict):
        raise ValueError("configuration must be a mapping")
    model = value.get("model", {})
    training = value.get("training", {})
    data = value.get("data", {})
    if model.get("id") != BASE_ID or model.get("revision") != BASE_REVISION:
        raise ValueError("configuration must use the pinned Qwen3.5-2B base")
    if model.get("starting_adapter_sha256") != ADAPTER_SHA256:
        raise ValueError("configuration must use the selected step-300 adapter")
    if model.get("quantization") != "nf4_double_quant_bf16":
        raise ValueError("v0.2 requires NF4 double quantization with BF16 compute")
    if training.get("assistant_target_only_loss") is not True:
        raise ValueError("assistant-target-only loss is mandatory")
    if training.get("micro_batch_size") != 1 or training.get("gradient_accumulation_steps") != 4:
        raise ValueError("bounded v0.2 recipe requires microbatch 1 and accumulation 4")
    if float(training.get("epochs", 0)) > 1:
        raise ValueError("v0.2 defaults to at most one epoch")
    if not 2e-5 <= float(training.get("learning_rate", 0)) <= 3e-5:
        raise ValueError("v0.2 learning rate must remain from 2e-5 to 3e-5")
    if not data.get("train_records") or not data.get("validation_benchmark"):
        raise ValueError("training and validation paths are required")
    if value.get("evaluation", {}).get("checkpoint_selection") != "canonical_recall_first":
        raise ValueError("generation checkpoint selection must be canonical-recall-first")
    if value.get("budget", {}).get("max_experiment_usd", 99) > 2.70:
        raise ValueError("experiment cap exceeds the v0.2 handoff budget")
    return value
