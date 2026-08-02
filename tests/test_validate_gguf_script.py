from pathlib import Path
from types import SimpleNamespace

import pytest

from scripts.validate_gguf import (
    build_command,
    parse_last_object,
    record_image_sha256,
    require_success,
)


def test_validator_uses_canonical_manifest_sha256_field() -> None:
    record = SimpleNamespace(sha256="a" * 64)
    assert record_image_sha256(record) == "a" * 64


def test_validator_extracts_last_json_object_from_cli_output() -> None:
    prediction, error = parse_last_object('runtime log\n{"is_food":false,"foods":[]}')
    assert error is None
    assert prediction == {"is_food": False, "foods": []}


def test_mtmd_command_omits_unsupported_reasoning_flag() -> None:
    command = build_command(Path("mtmd"), Path("model"), Path("mmproj"), "image.jpg")
    assert "--reasoning" not in command
    assert command[command.index("--image") + 1] == "image.jpg"
    assert "--system-prompt" not in command
    assert "--jinja" not in command
    assert "--log-disable" not in command
    assert "food-analysis schema" in command[command.index("--prompt") + 1]


def test_gguf_validator_stops_after_runtime_failure() -> None:
    with pytest.raises(RuntimeError, match="return code -11; batch stopped"):
        require_success(-11, "q4", "example-1")
