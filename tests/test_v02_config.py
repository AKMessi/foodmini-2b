from copy import deepcopy
from pathlib import Path

import pytest

from foodmini.training.v02_config import load_v02_config

ROOT = Path(__file__).resolve().parents[1]


@pytest.mark.parametrize(
    "name", ["train_v02_language_lora.yaml", "train_v02_multimodal_repair.yaml"]
)
def test_v02_configs_are_valid(name: str) -> None:
    config = load_v02_config(ROOT / "configs" / name)
    assert config["training"]["assistant_target_only_loss"] is True
    assert config["training"]["epochs"] <= 1


def test_config_rejects_high_learning_rate(tmp_path: Path) -> None:
    import yaml

    source = load_v02_config(ROOT / "configs/train_v02_language_lora.yaml")
    value = deepcopy(source)
    value["training"]["learning_rate"] = 0.00015
    path = tmp_path / "bad.yaml"
    path.write_text(yaml.safe_dump(value), encoding="utf-8")
    with pytest.raises(ValueError, match="learning rate"):
        load_v02_config(path)
