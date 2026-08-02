from __future__ import annotations

import json
from dataclasses import dataclass
from types import SimpleNamespace

import pytest

from foodmini.training.collation import make_multimodal_collator
from foodmini.training.formatting import (
    PRODUCTION_SYSTEM_PROMPT,
    Qwen35ConversationAdapter,
    assistant_start_index,
)
from foodmini.training.lifecycle import REQUIRED_GATES, SmokeLifecycle
from foodmini.training.module_discovery import discover_lora_targets


@dataclass
class SizeDictLike:
    shortest_edge: int
    longest_edge: int

    def get(self, key: str, default=None):
        return getattr(self, key, default)

    def __setitem__(self, key: str, value: int) -> None:
        setattr(self, key, value)


def test_qwen_size_dict_contract_is_mutable_and_mapping_like() -> None:
    size = SizeDictLike(shortest_edge=65_536, longest_edge=16_777_216)
    assert callable(size.get)
    size["longest_edge"] = 262_144
    size["shortest_edge"] = min(size.get("shortest_edge"), size.longest_edge)
    assert (size.shortest_edge, size.longest_edge) == (65_536, 262_144)


def test_multimodal_collator_preserves_grid_rows() -> None:
    torch = pytest.importorskip("torch")
    processor = SimpleNamespace(
        tokenizer=SimpleNamespace(pad_token_id=0, eos_token_id=1)
    )
    collate = make_multimodal_collator(processor, torch)
    features = [
        {
            "input_ids": torch.tensor([1, 2]),
            "labels": torch.tensor([-100, 2]),
            "attention_mask": torch.tensor([1, 1]),
            "pixel_values": torch.zeros((2, 4)),
            "image_grid_thw": torch.tensor([1, 2, 3]),
        },
        {
            "input_ids": torch.tensor([1]),
            "labels": torch.tensor([1]),
            "attention_mask": torch.tensor([1]),
            "pixel_values": torch.zeros((3, 4)),
            "image_grid_thw": torch.tensor([1, 4, 5]),
        },
    ]
    batch = collate(features)
    assert batch["pixel_values"].shape == (5, 4)
    assert batch["image_grid_thw"].shape == (2, 3)


class MockProcessor:
    def apply_chat_template(self, conversation, *, tokenize, add_generation_prompt):
        return {
            "conversation": conversation,
            "tokenize": tokenize,
            "generation": add_generation_prompt,
        }


class Linear:
    in_features = 4
    out_features = 4
    weight = object()


class MockModel:
    def named_modules(self):
        return [
            ("model.visual.blocks.0.proj", Linear()),
            ("model.language_model.layers.0.q_proj", Linear()),
            ("lm_head", Linear()),
        ]


def test_qwen_conversation_formatting_uses_mock_processor(valid_non_food) -> None:
    result = Qwen35ConversationAdapter().render(
        MockProcessor(),
        image="image.jpg",
        user_prompt="analyze",
        assistant_output=valid_non_food,
    )
    assert result["conversation"][1]["content"][0]["type"] == "image"
    assistant = result["conversation"][-1]["content"][0]["text"]
    assert json.loads(assistant) == valid_non_food
    assert not result["generation"]


def test_production_prompt_spells_out_strict_contract() -> None:
    for required in (
        "is_food",
        "foods",
        "uncertainties",
        "direct_nutrition_estimate",
        "estimated_mass_g",
        "mass_range_g",
        "visible_ingredients",
        "cooking_method",
        "confidence",
    ):
        assert required in PRODUCTION_SYSTEM_PROMPT
    assert "Do not emit markdown or extra keys" in PRODUCTION_SYSTEM_PROMPT


def test_module_discovery_excludes_vision_and_head() -> None:
    report = discover_lora_targets(MockModel())
    assert report.selected_targets == ("model.language_model.layers.0.q_proj",)
    assert report.excluded_vision == ("model.visual.blocks.0.proj",)
    assert report.excluded_outputs == ("lm_head",)


def test_module_discovery_fails_without_language_targets() -> None:
    class Empty:
        def named_modules(self):
            return [("visual.proj", Linear())]

    with pytest.raises(RuntimeError, match="No supported"):
        discover_lora_targets(Empty())


def test_checkpoint_resume_lifecycle_requires_every_gate() -> None:
    state = SmokeLifecycle()
    for gate in REQUIRED_GATES:
        state.mark(gate)
    state.schema_valid_generation_rate = 1.0
    state.training_task_schema_valid_rate = 1.0
    state.non_food_total = 8
    state.non_food_correct = 6
    state.peak_vram_mb = 100
    state.peak_host_memory_mb = 200
    state.elapsed_seconds = 10
    state.estimated_cost_usd = 0.69
    assert state.passed
    state.gates["checkpoint_resumed"] = False
    assert not state.passed


def test_assistant_only_label_boundary() -> None:
    assert assistant_start_index([1, 2, 3, 4], [1, 2, 3]) == 3
    with pytest.raises(ValueError, match="not a prefix"):
        assistant_start_index([1, 9, 3], [1, 2])
