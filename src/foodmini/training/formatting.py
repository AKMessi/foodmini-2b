"""Model-specific multimodal formatting isolated behind an adapter."""

from __future__ import annotations

import json
from dataclasses import dataclass
from typing import Any, Protocol

from foodmini.training.supervision import SupervisionTaskType


class ChatTemplateProcessor(Protocol):
    def apply_chat_template(
        self, conversation: list[dict[str, Any]], *, tokenize: bool, add_generation_prompt: bool
    ) -> Any: ...


PRODUCTION_SYSTEM_PROMPT = (
    "Return only one compact JSON object using the complete contract with exactly these top-level "
    "keys: is_food, foods, "
    "uncertainties, direct_nutrition_estimate. Each food must have exactly name, "
    "estimated_mass_g, mass_range_g (with integer minimum and maximum), visible_ingredients, "
    "cooking_method, and confidence (low, medium, or high). For food images, foods must be "
    "non-empty and direct_nutrition_estimate must contain integer calories_kcal, protein_g, "
    "carbohydrates_g, fat_g, and fibre_g. Use honest uncertainty and only visible evidence. "
    "For non-food images return exactly {\"is_food\":false,\"foods\":[],\"uncertainties\":[],"
    "\"direct_nutrition_estimate\":null}. Do not emit markdown or extra keys."
)
SYSTEM_PROMPT = PRODUCTION_SYSTEM_PROMPT

TRAINING_PROMPTS = {
    SupervisionTaskType.FOOD_RECOGNITION: (
        "Training task: food_recognition. Return only compact JSON with is_food=true and the "
        "grounded visible food names. Do not add mass, ranges, ingredients, cooking method, "
        "confidence, uncertainty, or nutrition."
    ),
    SupervisionTaskType.PORTION_NUTRITION: (
        "Training task: portion_nutrition. Return only compact JSON containing the annotated food "
        "names, measured component grams, measured total grams, and only the measured nutrition "
        "fields supported by this record. Do not add ranges, fibre, ingredients, cooking method, "
        "confidence, or uncertainty unless explicitly present in the target schema."
    ),
    SupervisionTaskType.NON_FOOD: (
        "Training task: non_food. Return exactly the complete non-food JSON object with is_food "
        "false, empty foods and uncertainties, and null direct_nutrition_estimate."
    ),
    SupervisionTaskType.FULL_FOOD_SCHEMA: PRODUCTION_SYSTEM_PROMPT,
}


def assistant_start_index(full_token_ids: list[int], prompt_token_ids: list[int]) -> int:
    """Locate the response boundary and fail if the processor templates do not share a prefix."""
    if len(prompt_token_ids) >= len(full_token_ids):
        raise ValueError("assistant response tokens are absent from the formatted training example")
    if full_token_ids[: len(prompt_token_ids)] != prompt_token_ids:
        raise ValueError(
            "processor prompt tokens are not a prefix of the full conversation; "
            "assistant-only label masking is unsafe"
        )
    return len(prompt_token_ids)


@dataclass(frozen=True)
class Qwen35ConversationAdapter:
    """Official Qwen processor convention: typed image/text message content."""

    system_prompt: str = SYSTEM_PROMPT

    @staticmethod
    def _conversation(
        *,
        image: str,
        system_prompt: str,
        user_prompt: str,
        assistant_output: dict[str, Any] | None,
    ) -> list[dict[str, Any]]:
        conversation: list[dict[str, Any]] = [
            {"role": "system", "content": [{"type": "text", "text": system_prompt}]},
            {
                "role": "user",
                "content": [
                    {"type": "image", "image": image},
                    {"type": "text", "text": user_prompt},
                ],
            },
        ]
        if assistant_output is not None:
            conversation.append(
                {
                    "role": "assistant",
                    "content": [
                        {
                            "type": "text",
                            "text": json.dumps(
                                assistant_output,
                                ensure_ascii=False,
                                separators=(",", ":"),
                                sort_keys=True,
                            ),
                        }
                    ],
                }
            )
        return conversation

    def messages(
        self, *, image: str, user_prompt: str, assistant_output: dict[str, Any] | None = None
    ) -> list[dict[str, Any]]:
        return self._conversation(
            image=image,
            system_prompt=self.system_prompt,
            user_prompt=user_prompt,
            assistant_output=assistant_output,
        )

    def training_messages(
        self,
        *,
        image: str,
        task_type: SupervisionTaskType,
        assistant_output: dict[str, Any] | None,
    ) -> list[dict[str, Any]]:
        return self._conversation(
            image=image,
            system_prompt=TRAINING_PROMPTS[task_type],
            user_prompt=f"Apply only the {task_type.value} training contract to this image.",
            assistant_output=assistant_output,
        )

    def production_messages(self, *, image: str) -> list[dict[str, Any]]:
        return self._conversation(
            image=image,
            system_prompt=PRODUCTION_SYSTEM_PROMPT,
            user_prompt="Analyze this image using the complete production food-analysis schema.",
            assistant_output=None,
        )

    def render(
        self,
        processor: ChatTemplateProcessor,
        *,
        image: str,
        user_prompt: str,
        assistant_output: dict[str, Any] | None,
        tokenize: bool = False,
    ) -> Any:
        return processor.apply_chat_template(
            self.messages(image=image, user_prompt=user_prompt, assistant_output=assistant_output),
            tokenize=tokenize,
            add_generation_prompt=assistant_output is None,
        )
