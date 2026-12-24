"""Discover language, multimodal projector, and optional top-K vision LoRA targets."""

from __future__ import annotations

import re
from dataclasses import dataclass
from typing import Any

VISION_MARKERS = ("vision", "visual", "image", "vit")
PROJECTOR_MARKERS = ("merger", "projector", "mm_projector", "multi_modal_projector")
UNSAFE_OUTPUT_MARKERS = ("lm_head", "output", "classifier", "score")
LANGUAGE_MARKERS = ("language_model", "text_model", "model.layers", "decoder.layers")
VISION_BLOCK_PATTERN = re.compile(r"(?:blocks|layers)\.(\d+)\.")


@dataclass(frozen=True)
class ModuleDiscoveryReport:
    candidates: tuple[str, ...]
    excluded_vision: tuple[str, ...]
    excluded_outputs: tuple[str, ...]
    selected_targets: tuple[str, ...]
    selected_projector_targets: tuple[str, ...] = ()
    selected_vision_targets: tuple[str, ...] = ()

    def to_dict(self) -> dict[str, list[str]]:
        return {
            "candidates": list(self.candidates),
            "excluded_vision": list(self.excluded_vision),
            "excluded_outputs": list(self.excluded_outputs),
            "selected_targets": list(self.selected_targets),
            "selected_projector_targets": list(self.selected_projector_targets),
            "selected_vision_targets": list(self.selected_vision_targets),
        }


def _is_linear(module: Any) -> bool:
    name = type(module).__name__.lower()
    return name in {"linear", "linear4bit", "linear8bitlt"} or (
        hasattr(module, "in_features")
        and hasattr(module, "out_features")
        and hasattr(module, "weight")
    )


def _vision_block_index(module_name: str) -> int | None:
    match = VISION_BLOCK_PATTERN.search(module_name)
    return int(match.group(1)) if match else None


def discover_lora_targets(
    model: Any,
    *,
    include_projector: bool = False,
    vision_top_k_blocks: int = 0,
) -> ModuleDiscoveryReport:
    if vision_top_k_blocks < 0:
        raise ValueError("vision_top_k_blocks must be non-negative")

    all_linears: list[str] = []
    vision_block_indices: set[int] = set()
    for name, module in model.named_modules():
        if not name or not _is_linear(module):
            continue
        all_linears.append(name)
        lowered = name.lower()
        if any(marker in lowered for marker in VISION_MARKERS):
            idx = _vision_block_index(lowered)
            if idx is not None:
                vision_block_indices.add(idx)

    allowed_vision_blocks: set[int] = set()
    if vision_top_k_blocks > 0 and vision_block_indices:
        top_sorted = sorted(vision_block_indices, reverse=True)
        allowed_vision_blocks = set(top_sorted[:vision_top_k_blocks])

    candidates: list[str] = []
    excluded_vision: list[str] = []
    excluded_outputs: list[str] = []
    selected: list[str] = []
    selected_projector: list[str] = []
    selected_vision: list[str] = []

    for name in all_linears:
        candidates.append(name)
        lowered = name.lower()
        is_projector = any(marker in lowered for marker in PROJECTOR_MARKERS)
        is_vision = any(marker in lowered for marker in VISION_MARKERS)

        if is_projector and include_projector:
            selected.append(name)
            selected_projector.append(name)
        elif is_vision:
            idx = _vision_block_index(lowered)
            if idx is not None and idx in allowed_vision_blocks:
                selected.append(name)
                selected_vision.append(name)
            else:
                excluded_vision.append(name)
        elif any(marker in lowered for marker in UNSAFE_OUTPUT_MARKERS):
            excluded_outputs.append(name)
        elif any(marker in lowered for marker in LANGUAGE_MARKERS):
            selected.append(name)

    if not selected:
        raise RuntimeError(
            "No supported language-model linear LoRA targets were discovered. "
            f"Inspected {len(candidates)} candidate linear modules; "
            "architecture review is required."
        )
    return ModuleDiscoveryReport(
        candidates=tuple(sorted(candidates)),
        excluded_vision=tuple(sorted(excluded_vision)),
        excluded_outputs=tuple(sorted(excluded_outputs)),
        selected_targets=tuple(sorted(selected)),
        selected_projector_targets=tuple(sorted(selected_projector)),
        selected_vision_targets=tuple(sorted(selected_vision)),
    )
