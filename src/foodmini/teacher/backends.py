"""Teacher backends with all heavyweight imports deferred until execution."""

from __future__ import annotations

import base64
import json
import mimetypes
import urllib.request
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Protocol

TEACHER_ID = "zy12123/Food-R1"
TEACHER_REVISION = "c70e0d6585b1e81923432df46014d6ce32855e3f"


@dataclass(frozen=True)
class BackendResponse:
    text: str
    runtime_metadata: dict[str, object]


class TeacherBackend(Protocol):
    def generate(self, *, image_path: Path, prompt: str, seed: int) -> BackendResponse: ...


class OpenAICompatibleBackend:
    def __init__(self, endpoint: str, model: str = TEACHER_ID, timeout_seconds: int = 180) -> None:
        base = endpoint.rstrip("/")
        self.endpoint = (
            base + "/chat/completions" if base.endswith("/v1") else base + "/v1/chat/completions"
        )
        self.model = model
        self.timeout_seconds = timeout_seconds

    def generate(self, *, image_path: Path, prompt: str, seed: int) -> BackendResponse:
        mime = mimetypes.guess_type(image_path.name)[0] or "image/jpeg"
        encoded = base64.b64encode(image_path.read_bytes()).decode("ascii")
        body = {
            "model": self.model,
            "seed": seed,
            "temperature": 0,
            "messages": [
                {
                    "role": "user",
                    "content": [
                        {
                            "type": "image_url",
                            "image_url": {"url": f"data:{mime};base64,{encoded}"},
                        },
                        {"type": "text", "text": prompt},
                    ],
                }
            ],
        }
        request = urllib.request.Request(
            self.endpoint,
            data=json.dumps(body).encode("utf-8"),
            headers={"Content-Type": "application/json"},
            method="POST",
        )
        with urllib.request.urlopen(request, timeout=self.timeout_seconds) as response:
            payload = json.loads(response.read().decode("utf-8"))
        return BackendResponse(
            text=payload["choices"][0]["message"]["content"],
            runtime_metadata={"backend": "openai_compatible", "endpoint": self.endpoint},
        )


class LocalTransformersBackend:
    """Future backend; construction does not load or download weights."""

    def __init__(self, model_id: str = TEACHER_ID, revision: str = TEACHER_REVISION) -> None:
        self.model_id = model_id
        self.revision = revision
        self._model: Any | None = None
        self._processor: Any | None = None

    def generate(self, *, image_path: Path, prompt: str, seed: int) -> BackendResponse:
        try:
            import torch
            import transformers
            from transformers import AutoModelForImageTextToText, AutoProcessor
        except ImportError as error:
            raise RuntimeError(
                "local Transformers teacher backend requires the approved training environment"
            ) from error
        if self._processor is None or self._model is None:
            self._processor = AutoProcessor.from_pretrained(
                self.model_id, revision=self.revision, trust_remote_code=False
            )
            self._model = AutoModelForImageTextToText.from_pretrained(
                self.model_id,
                revision=self.revision,
                trust_remote_code=False,
                dtype="auto",
                device_map="auto",
            )
        assert self._processor is not None and self._model is not None
        processor: Any = self._processor
        model: Any = self._model
        torch.manual_seed(seed)
        messages = [
            {
                "role": "system",
                "content": [
                    {
                        "type": "text",
                        "text": (
                            "You are a structured visual evidence extractor. Obey the requested "
                            "JSON contract exactly and never emit Markdown, advice, or reasoning."
                        ),
                    }
                ],
            },
            {
                "role": "user",
                "content": [
                    {"type": "image", "image": str(image_path)},
                    {"type": "text", "text": prompt},
                ],
            },
            {"role": "assistant", "content": [{"type": "text", "text": "{"}]},
        ]
        inputs = processor.apply_chat_template(
            messages,
            tokenize=True,
            add_generation_prompt=False,
            continue_final_message=True,
            return_dict=True,
            return_tensors="pt",
        ).to(model.device)
        with torch.no_grad():
            generated = model.generate(
                **inputs, max_new_tokens=512, do_sample=False, use_cache=True
            )
        tail = generated[:, inputs["input_ids"].shape[1] :]
        text = "{" + processor.batch_decode(tail, skip_special_tokens=True)[0]
        return BackendResponse(
            text=text,
            runtime_metadata={
                "backend": "transformers",
                "transformers_version": transformers.__version__,
                "device": str(model.device),
                "model_id": self.model_id,
                "revision": self.revision,
            },
        )
