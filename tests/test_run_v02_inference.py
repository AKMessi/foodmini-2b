import base64
from pathlib import Path

from PIL import Image

from scripts.run_v02_inference import image_data_uri


def test_local_image_data_uri(tmp_path: Path) -> None:
    path = tmp_path / "x.png"
    Image.new("RGB", (2, 2), "red").save(path)
    uri = image_data_uri(str(path))
    assert uri.startswith("data:image/png;base64,")
    assert base64.b64decode(uri.split(",", 1)[1])
