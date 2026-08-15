#!/usr/bin/env python3
"""Compute coverage-aware v0.2 portion metrics from matched canonical IDs."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

from foodmini.evaluation.portions import PortionExample, evaluate_portions


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("predictions", type=Path)
    args = parser.parse_args()
    examples = [
        PortionExample(**json.loads(line))
        for line in args.predictions.read_text(encoding="utf-8").splitlines()
        if line.strip()
    ]
    print(json.dumps(evaluate_portions(examples), indent=2, sort_keys=True))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
