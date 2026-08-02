# FoodMini-2B Phase 1 pipeline architecture

Status: CPU-side implementation complete; no model weights, datasets, training, uploads, or paid
services were used.

## Immutable identities

- Student: `Qwen/Qwen3.5-2B` at
  `15852e8c16360a2fea060d615a32b45270f8a8fc`.
- Teacher: `zy12123/Food-R1` at
  `c70e0d6585b1e81923432df46014d6ce32855e3f`.
- Preferred mobile path: MLX Swift LM with Qwen3.5 Vision support, subject to the Phase 0
  deployment caveats and future device validation.

## Data flow

```text
licensed source records
        |
        v
canonical JSONL manifest --> provenance/licence/image audit
        |                         |
        |                         +--> exact + perceptual duplicate/leakage report
        |
        +--> grounded labels -------------------------+
        |                                              |
        +--> immutable Food-R1 raw responses           |
                  |                                    |
                  +--> parsed --> scored/filter status |
                                                       v
                    grounded supervision builder (train role only; gold wins)
                                                       |
                                                       v
          task schema + task prompt --> 20-example supervision JSONL
                                                       |
                                                       v
                    guarded QLoRA entrypoint --> adapter/checkpoints/provenance
                                                       |
                                                       v
                    structured predictions --> evaluation + nutrition grounding
```

No auditing tool silently removes a record. Critical split leakage produces a non-zero exit status.
Teacher raw output is append-only; parsing and filtering are separate so policy changes never mutate
the source observation. Teacher outputs can enter a mixture only with `accepted` status, while grounded
records remain the target whenever they exist.

## Canonical boundaries

- `schemas/food_analysis.schema.json` owns the production response contract.
- `schemas/training/` owns the smaller training-only response contracts for `food_recognition`,
  `portion_nutrition`, and `non_food`. They do not change or weaken the production contract.
- `src/foodmini/data/` owns source provenance, labels, roles, and deterministic JSONL I/O.
- `src/foodmini/teacher/` owns the concise evidence prompt, endpoint interface, and noisy-teacher
  quality decisions.
- `src/foodmini/training/supervision.py` validates grounded target values, explicit supervised and
  unsupervised field paths, a source for every serialized target leaf, and inherited provenance.
- `src/foodmini/training/formatting.py` is the only Qwen-specific conversation layer. It selects a
  task-specific training prompt/schema or the separate complete production prompt, relies on the
  processor chat template, and can be tested with a mock processor.
- `src/foodmini/training/collation.py` masks every prompt/image token from language-model loss; only
  the explicitly serialized, grounded assistant target contributes labels.
- `src/foodmini/training/module_discovery.py` inspects the real model. It does not encode guessed Qwen
  projection names.
- `src/foodmini/evaluation/` owns metrics and the central catastrophic-output definition.
- `src/foodmini/nutrition/` owns deterministic name/state lookup and mass scaling.
- `src/foodmini/utils/budget.py` and `provenance.py` are independent of GPU availability.

## Safety gates

The training entrypoint validates the pin, 20-record count, exact 3/9/8 task mixture, 12/8 class
balance, every task target, manifest inheritance, 60-step cap, and budget environment before importing
GPU libraries. It prints per-task counts and requires `--execute-smoke`. A Trainer callback records
cost at optimizer-step boundaries and requests save-and-stop before either the experiment's USD 0.69
cap or the USD 6.50 overall compute ceiling. The process never deletes a Pod and always reminds the
operator that Python termination does not end billing.

The smoke lifecycle cannot pass unless image loading, model loading, forward, backward, adapter save,
adapter reload, checkpoint save, checkpoint resume, task-schema generation, and production-schema
generation have all been marked as demonstrated. Missing labels are never scored. Output safety, VRAM,
elapsed time, and cost are additional mandatory gates.
