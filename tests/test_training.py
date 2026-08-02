from __future__ import annotations

import json

import pytest

from foodmini.training.formatting import Qwen35ConversationAdapter, assistant_start_index
from foodmini.training.lifecycle import REQUIRED_GATES, SmokeLifecycle
from foodmini.training.module_discovery import discover_lora_targets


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
