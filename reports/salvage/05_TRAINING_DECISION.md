# Surgical Training Decision

## Decision: skip repair training

Runtime repair and the compact constrained contract pass the no-training gates on the frozen
40-image diagnostic set:

| Gate | Required | BF16 result | Status |
|---|---:|---:|---|
| JSON syntax with grammar | 100% | 100% | pass |
| Semantic validity | >=97.5% | 100% | pass |
| Food acceptance | >=90% | 100% | pass |
| Non-food rejection | >=85% | 90% | pass |
| Merged/BF16 binary decision agreement | >=95% | 100% | pass |
| Image crashes | 0 | 0 | pass |

Additional diagnostic results were component F1 43.96% and matched-component mass MAE 54.50 g.
Those are reported without changing the no-training decision criteria. The Q4 diagnostic later
improved matched-component MAE to 48.29 g and retained 39.33% component F1.

The original all-food rejection is not weight-level: adapter-loaded Transformers, fresh merged
Transformers, `llama-mtmd-cli`, and `llama-server` all score 40/40 on the isolated binary task. The
old evaluation required unsupervised uncertainty and direct-nutrition fields, placed the full
instruction into an atypical user-only CLI turn, and did not use the compact constrained contract.
Training around that evaluation mismatch would violate the mission's central engineering rule.

Consequently there was no paid repair run, no checkpoint selection, and no repaired adapter upload.
