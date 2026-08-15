# FoodMini v0.2 CPU Baseline

Measured on 2026-08-15 IST before v0.2 implementation, using the existing local Python 3.14
environment.

| Check | Baseline result |
|---|---|
| `python -m pytest` | Collection failed: `scripts/validate_gguf.py` imported POSIX-only `resource` on Windows |
| pytest excluding that module | 86 passed |
| schema/manifest/provenance/evaluation/nutrition/audit/salvage subset | 31 passed |
| `python -m ruff check .` | passed |
| `python -m ruff format --check .` | 22 pre-existing files would be reformatted; 66 already formatted |
| `python -m mypy src scripts` | 15 pre-existing errors in seven legacy GPU/HF scripts |

The collection failure is a real cross-platform CPU-test defect and is fixed in the first v0.2
change. The formatting baseline is recorded rather than rewriting unrelated legacy files. Mypy
failures concern legacy `resource` typing, Transformers `generate` typing, a callback parameter
name, and a nullable Hugging Face sibling list; v0.2 changed files will be type-checked separately
and the full result will remain visible in the final report.

No model weights were loaded, no dataset was downloaded, no GPU was used, and no cost was incurred.
