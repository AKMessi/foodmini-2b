"""Model-specific multimodal formatting isolated behind an adapter."""

from __future__ import annotations

import json
from dataclasses import dataclass
from enum import Enum
from typing import Any, Protocol

from foodmini.training.supervision import SupervisionTaskType


class FormatTaxMode(str, Enum):
    DIRECT_JSON = "direct_json"
    ANALYSIS_THEN_JSON = "analysis_then_json"


@dataclass(frozen=True)
class OptionalContext:
    """Optional on-device context and/or iPhone Pro LiDAR geometry cues.

    Never encodes ground-truth calories or mass. Must be evaluated both with
    and without context (50% dropout during training) so RGB-only performance
    never degrades.
    """

    meal_slot: str | None = None
    locale_cuisine_prior: str | None = None
    plate_volume_cm3: float | None = None
    reference_scale_note: str | None = None

    def format_block(self) -> str:
        lines: list[str] = []
        if self.meal_slot:
            lines.append(f"- meal_slot: {self.meal_slot.strip()}")
        if self.locale_cuisine_prior:
            lines.append(f"- cuisine_prior: {self.locale_cuisine_prior.strip()}")
        if self.plate_volume_cm3 is not None:
            lines.append(f"- lidar_estimated_volume_cm3: {self.plate_volume_cm3:.1f}")
        if self.reference_scale_note:
            lines.append(f"- scale_cue: {self.reference_scale_note.strip()}")
        if not lines:
            return ""
        return "Optional on-device context:\n" + "\n".join(lines)


PRODUCTION_V2_SYSTEM_PROMPT = (
    "You are FoodMini, a strict on-device food analysis vision model. "
    "Inspect the actual image carefully and identify only clearly visible edible food or drink. "
    "Return one compact JSON object with keys in this exact order: "
    "is_food, ambiguity, foods. "
    "ambiguity must be one of: clear, partial_occlusion, low_quality_or_ambiguous. "
    "For non-food images (including empty plates, menus, receipts, packaging without visible food, "
    "hands, or blurry non-food scenes), return exactly "
    "{\"is_food\":false,\"ambiguity\":\"clear\",\"foods\":[]} "
    "(or \"low_quality_or_ambiguous\" when severely blurred/dark). "
    "For food images, foods must contain 1 to 12 distinct visible components, each with keys in "
    "this exact order: name, mass_bucket, estimated_mass_g (and optional cooking_method only when "
    "visibly supported). "
    "mass_bucket must be one of: 1-5g, 6-15g, 16-30g, 31-60g, 61-120g, 121-250g, 251-500g, gt_500g, "
    "and estimated_mass_g must be a whole integer inside that bucket. "
    "Never repeat a food name, never invent invisible seasonings (salt, oil, pepper, vinegar), "
    "and do not emit markdown or extra keys."
)

PRODUCTION_V2_ANALYSIS_SYSTEM_PROMPT = (
    PRODUCTION_V2_SYSTEM_PROMPT
    + " Before the JSON object, write at most one short <analysis>...</analysis> line "
    "(under 35 words) listing only visible items and rough portion sizes, immediately followed "
    "by the compact JSON object."
)

PRODUCTION_V2_USER_PROMPT = "Analyze this image and return the FoodMini v2 JSON response."


def canonicalize_v2_target(payload: dict[str, Any]) -> dict[str, Any]:
    """Enforce canonical cognitive key order (never alphabetical sort_keys).

    Alphabetical sorting puts ``estimated_mass_g`` before ``name`` and ``foods``
    before ``is_food``, inverting autoregressive conditioning. This helper guarantees
    identical key order across SFT targets, GRPO rewards, and GBNF grammars.
    """
    ordered_foods: list[dict[str, Any]] = []
    for item in payload.get("foods", []):
        food_obj: dict[str, Any] = {
            "name": item["name"],
            "mass_bucket": item["mass_bucket"],
            "estimated_mass_g": int(item["estimated_mass_g"]),
        }
        if "cooking_method" in item and item["cooking_method"] is not None:
            food_obj["cooking_method"] = item["cooking_method"]
        ordered_foods.append(food_obj)
    return {
        "is_food": bool(payload["is_food"]),
        "ambiguity": str(payload.get("ambiguity", "clear")),
        "foods": ordered_foods,
    }


def serialize_canonical_json(payload: dict[str, Any], *, v2: bool = True) -> str:
    """Serialize compact JSON preserving exact canonical key order (sort_keys=False)."""
    ordered = canonicalize_v2_target(payload) if v2 else payload
    return json.dumps(ordered, ensure_ascii=False, separators=(",", ":"), sort_keys=False)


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

    @staticmethod
    def v2_system_prompt(mode: FormatTaxMode = FormatTaxMode.DIRECT_JSON) -> str:
        if mode == FormatTaxMode.ANALYSIS_THEN_JSON:
            return PRODUCTION_V2_ANALYSIS_SYSTEM_PROMPT
        return PRODUCTION_V2_SYSTEM_PROMPT

    @staticmethod
    def v2_user_prompt(context: OptionalContext | None = None) -> str:
        if context is None:
            return PRODUCTION_V2_USER_PROMPT
        block = context.format_block()
        if not block:
            return PRODUCTION_V2_USER_PROMPT
        return f"{PRODUCTION_V2_USER_PROMPT}\n\n{block}"

    def v2_messages(
        self,
        *,
        image: str,
        assistant_output: dict[str, Any] | None = None,
        mode: FormatTaxMode = FormatTaxMode.DIRECT_JSON,
        analysis_text: str | None = None,
        context: OptionalContext | None = None,
    ) -> list[dict[str, Any]]:
        """Single byte-identical prompt contract for BOTH v2 training and v2 inference."""
        conversation: list[dict[str, Any]] = [
            {
                "role": "system",
                "content": [{"type": "text", "text": self.v2_system_prompt(mode)}],
            },
            {
                "role": "user",
                "content": [
                    {"type": "image", "image": image},
                    {"type": "text", "text": self.v2_user_prompt(context)},
                ],
            },
        ]
        if assistant_output is not None:
            serialized = serialize_canonical_json(assistant_output, v2=True)
            if mode == FormatTaxMode.ANALYSIS_THEN_JSON and analysis_text:
                text = f"<analysis>{analysis_text.strip()}</analysis>\n{serialized}"
            else:
                text = serialized
            conversation.append(
                {
                    "role": "assistant",
                    "content": [{"type": "text", "text": text}],
                }
            )
        return conversation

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
