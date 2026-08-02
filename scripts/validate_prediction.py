"""Repository-local wrapper for FoodMini prediction validation."""

from __future__ import annotations

import sys
from pathlib import Path


def run() -> int:
    sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
    from foodmini.validation import main

    return main()


if __name__ == "__main__":
    raise SystemExit(run())
