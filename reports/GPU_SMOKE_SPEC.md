# Mandatory 20-example GPU smoke specification

Status: specified and CPU-tested only. No GPU smoke has been run.

## Fixed inputs

- Student: `Qwen/Qwen3.5-2B`.
- Revision: `15852e8c16360a2fea060d615a32b45270f8a8fc`.
- Dataset: exactly 20 locally available, audited images: 12 food and 8 non-food, one image per example.
- Initial adapter: language-model-only LoRA, rank 16, alpha 32, dropout 0.05.
- Vision encoder: frozen.
- Quantization request: 4-bit NF4 with double quantization and BF16 compute where the approved runtime
  actually supports them.
- Maximum optimizer steps: 60.
- Maximum estimated smoke cost: USD 0.69.

## Exact pass criteria

The smoke passes only when every criterion below is evidenced in `smoke_result.json`, predictions,
logs, checkpoints, and provenance:

- all 20 images load;
- student and processor load at the pinned revision;
- successful multimodal forward pass;
- successful backward pass;
- no out-of-memory error;
- LoRA targets discovered from the real architecture;
- adapter saved;
- adapter reloaded;
- checkpoint resumed;
- at least one post-training structured generation;
- 100% schema-valid output on the controlled generation checks;
- at least 6 of 8 non-food images rejected correctly;
- peak VRAM recorded;
- total elapsed time recorded;
- estimated cost at or below USD 0.69;
- no full training automatically started.

Forward or backward alone is not a pass. Unsupported Transformers/PEFT/bitsandbytes/TRL behavior,
an adapter reload that was not demonstrated, a missing resumed checkpoint, or an invalid controlled
generation is a failed smoke result and must be reported as such.

## Required environment

Set `POD_START_TIMESTAMP` to the actual UTC Pod creation timestamp, not the Python start time. The
command refuses malformed budget variables. Install the pinned project training dependencies only on
the approved Pod and prepare `data/training/smoke_20.jsonl` from an audited manifest first.

## Exact first smoke command

Run from the repository root on the approved RunPod instance after setting the actual Pod start time:

```bash
bash scripts/run_smoke.sh
```

The wrapper requires `POD_START_TIMESTAMP`, starts the independent watchdog, runs budget preflight,
invokes only the guarded smoke entrypoint, stops its watchdog on exit, and prints the manual Pod
termination instruction. This is an operator-invoked Phase 2 action. Phase 1 did not execute it.
