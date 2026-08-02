"""Discover language-side LoRA targets from the real runtime architecture."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

VISION_MARKERS = ("vision", "visual", "image", "vit")
UNSAFE_OUTPUT_MARKERS = ("lm_head", "output", "classifier", "score")
LANGUAGE_MARKERS = ("language_model", "text_model", "model.layers", "decoder.layers")


@dataclass(frozen=True)
class ModuleDiscoveryReport:
    candidates: tuple[str, ...]
    excluded_vision: tuple[str, ...]
    excluded_outputs: tuple[str, ...]
    selected_targets: tuple[str, ...]

    def to_dict(self) -> dict[str, list[str]]:
        return {
            "candidates": list(self.candidates),
            "excluded_vision": list(self.excluded_vision),
            "excluded_outputs": list(self.excluded_outputs),
            "selected_targets": list(self.selected_targets),
        }


def _is_linear(module: Any) -> bool:
    name = type(module).__name__.lower()
    return name in {"linear", "linear4bit", "linear8bitlt"} or (
        hasattr(module, "in_features")
        and hasattr(module, "out_features")
        and hasattr(module, "weight")
    )


def discover_lora_targets(model: Any) -> ModuleDiscoveryReport:
    candidates: list[str] = []
    vision: list[str] = []
    outputs: list[str] = []
    selected: list[str] = []
    for name, module in model.named_modules():
        if not name or not _is_linear(module):
            continue
        candidates.append(name)
        lowered = name.lower()
        if any(marker in lowered for marker in VISION_MARKERS):
            vision.append(name)
        elif any(marker in lowered for marker in UNSAFE_OUTPUT_MARKERS):
            outputs.append(name)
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
        excluded_vision=tuple(sorted(vision)),
        excluded_outputs=tuple(sorted(outputs)),
        selected_targets=tuple(sorted(selected)),
    )
