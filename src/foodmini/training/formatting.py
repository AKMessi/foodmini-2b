"""Model-specific multimodal formatting isolated behind an adapter."""

from __future__ import annotations

import json
from dataclasses import dataclass
from typing import Any, Protocol


class ChatTemplateProcessor(Protocol):
    def apply_chat_template(
        self, conversation: list[dict[str, Any]], *, tokenize: bool, add_generation_prompt: bool
    ) -> Any: ...


SYSTEM_PROMPT = (
    "Return only compact JSON conforming to the FoodMini food analysis schema. "
    "Describe visible evidence and uncertainty; reject non-food images."
)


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

    def messages(
        self, *, image: str, user_prompt: str, assistant_output: dict[str, Any] | None = None
    ) -> list[dict[str, Any]]:
        conversation: list[dict[str, Any]] = [
            {"role": "system", "content": [{"type": "text", "text": self.system_prompt}]},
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
