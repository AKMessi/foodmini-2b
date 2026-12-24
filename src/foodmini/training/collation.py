"""Qwen multimodal collation without importing GPU libraries at module import time."""

from __future__ import annotations

from collections.abc import Callable
from typing import Any


def make_multimodal_collator(processor: Any, torch_module: Any) -> Callable:
    """Return a collator that pads text and concatenates variable visual patch tensors."""

    def collate(features: list[dict[str, Any]]) -> dict[str, Any]:
        if not features:
            raise ValueError("cannot collate an empty feature list")
        batch: dict[str, Any] = {}
        pad_id = processor.tokenizer.pad_token_id
        if pad_id is None:
            pad_id = processor.tokenizer.eos_token_id
        if pad_id is None:
            raise RuntimeError("processor tokenizer exposes neither pad_token_id nor eos_token_id")
        keys = set(features[0])
        if any(set(feature) != keys for feature in features):
            raise RuntimeError("processor fields differ across examples")
        for key in features[0]:
            tensors = [feature[key] for feature in features]
            if key in {"input_ids", "attention_mask", "labels", "token_type_ids", "mm_token_type_ids"}:
                padding_value = -100 if key == "labels" else (pad_id if key == "input_ids" else 0)
                batch[key] = torch_module.nn.utils.rnn.pad_sequence(
                    tensors, batch_first=True, padding_value=padding_value
                )
            elif key == "pixel_values":
                batch[key] = torch_module.cat(tensors, dim=0)
            elif key in {"image_grid_thw", "video_grid_thw"}:
                if tensors[0].ndim == 2:
                    batch[key] = torch_module.cat(tensors, dim=0)
                else:
                    batch[key] = torch_module.stack(tensors, dim=0)
            elif all(tensor.shape == tensors[0].shape for tensor in tensors):
                batch[key] = torch_module.stack(tensors)
            else:
                raise RuntimeError(f"unsupported variable-shaped processor field: {key}")
        return batch

    return collate
