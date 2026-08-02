---
language: en
license: apache-2.0
base_model: Qwen/Qwen3.5-2B
library_name: transformers
pipeline_tag: image-text-to-text
tags:
  - food
  - vision-language
  - qlora
  - qwen3.5
---

# FoodMini-Qwen3.5-2B-v0.1

FoodMini-Qwen3.5-2B-v0.1 is a budget-bounded research adaptation of the native multimodal
Qwen3.5-2B model for food/non-food classification, visible food decomposition, and portion-mass
estimation. It is the strongest checkpoint selected from this controlled run; it is **not** claimed
to be the globally best 2B food model and is not production-safe without constrained decoding and
application validation.

## Model details

- Base: `Qwen/Qwen3.5-2B`, revision
  `15852e8c16360a2fea060d615a32b45270f8a8fc` (Apache-2.0).
- Teacher tested: `zy12123/Food-R1`, revision
  `c70e0d6585b1e81923432df46014d6ce32855e3f`.
- Teacher result: 25 BF16 outputs; 23 rejected, two review, zero accepted. No teacher response entered
  training. The release is therefore grounded gold-only QLoRA, not a successful distilled model.
- Method: frozen vision encoder; NF4/double-quantized base with BF16 compute; assistant-target-only
  loss; rank 16, alpha 32, dropout 0.05 language-only LoRA.
- Trainable parameters: 16,819,200 of 1,380,124,480 loaded parameters (1.219%).
- Targets: 186 runtime-discovered language attention, gated-linear-attention, and MLP projections;
  embeddings, `lm_head`, and vision modules excluded. The exact list is preserved in
  `artifacts/principal_v0_1/lora_targets.json`.
- Selected checkpoint: step 300 of a completed 427-step, one-epoch run. Selection used frozen
  validation, not test data.

## Data and licences

Training contains 1,708 records: 1,600 Nutrition5k dishes with measured component mass and published
nutrition, and 108 non-food images from Wikimedia Commons. Nutrition5k is CC BY 4.0. Commons records
are individually public-domain, CC0, CC BY, or CC BY-SA and retain attribution metadata. Validation
contains 111 separate Nutrition5k dishes and 12 Commons negatives. Evaluation contains 180 official
Nutrition5k test dishes and 24 Commons negatives. Exact checksum, perceptual-near-duplicate,
source/group, and manifest-ID leakage audits passed after recorded removals.

No CalorieBench/MM-Food-100K, Khana, Recipe1M, Food-101, FoodSeg103, scraped Indian-food mirror, or
other unresolved/restricted source entered training. No Indian-food specialization claim is made.

## Partial supervision and provenance

Nutrition5k records supervise only food state, recorded names, exact measured mass, and published
calories/protein/carbohydrate/fat. Fibre, mass ranges, ingredients, cooking method, and uncertainty
were left unsupervised because they were absent. Non-food records supervise only the exact non-food
branch. No missing field was guessed or filled with a placeholder. Raw teacher outputs, parsed
outputs, ground truth, quality decisions, and rejection reasons are separate immutable artifacts.

## Evaluation

| Metric | Vanilla | FoodMini v0.1 |
|---|---:|---:|
| Food/non-food accuracy | 74.02% | 77.94% |
| Component precision / recall / F1 | 25.56 / 6.83 / 10.78% | 65.99 / 13.92 / 22.99% |
| Portion mass MAE | 59.18 g | 45.13 g |
| Direct calorie MAE | 138.66 kcal | 102.77 kcal |
| Database-grounded calorie MAE | 182.55 kcal | 188.12 kcal |
| Valid JSON | 75.98% | 78.92% |
| Strict production-schema valid | 10.78% | 10.78% |
| Catastrophic-output rate | 89.71% | 89.71% |

The identity-plus-mass database route did not outperform direct nutrition in this experiment. Its
name-lookup coverage was only 26.96%. Ingredient, mass-range, uncertainty, and fibre metrics are null
because those labels were not genuinely present.

## Intended use

This checkpoint is for research, reproducibility, and development of locally executed food-image
assistants with explicit user correction. A suitable app should use the model to propose visible food
identity/mass and then perform deterministic database lookup, while retaining uncertainty and letting
the user edit every component. On-device inference can reduce the need to transmit sensitive meal
photos to a server, but privacy still depends on the surrounding app, logs, backups, and analytics.

## Prohibited and unsuitable use

Do not use this model for diagnosis, treatment, insulin dosing, eating-disorder intervention,
allergen assurance, legal compliance, autonomous medical decisions, or any safety-critical nutrition
workflow. Do not present output as a measurement or use it without user review. Do not use it to infer
sensitive personal characteristics from images.

## Limitations and known failures

Visual nutrition estimation is inherently uncertain. Hidden oil, ingredients, density, fillings,
sauces, and portion depth cannot be determined reliably from one photograph. Outputs are estimates,
not medical measurements, and users should review and correct predictions. The model is not medical
advice.

The dominant v0.1 failure is strict structure: malformed/truncated JSON, scalar instead of object mass
ranges, missing required fields, misplaced fields, and incompatible numeric types. Recall is low,
mixed plates are often collapsed, 100 g defaults recur, hidden ingredients may be overclaimed, and
there is no cuisine-diverse or Indian benchmark. The catastrophic-output rate makes unconstrained
production use inappropriate.

## Deployment status

- Adapter: completed and tested.
- Merged BF16 Hugging Face checkpoint: completed and compared against adapter inference.
- Multimodal GGUF BF16/Q8_0/Q5_K_M/Q4_K_M plus F16 projector: conversion and Linux image inference
  tested; see GGUF reports for quality and checksums.
- MLX 4-bit: Apple-Silicon conversion script prepared, not converted or device-tested.
- iPhone: not tested.

## Reproducibility

The repository preserves the exact base/teacher revisions, llama.cpp commit, dependency lock,
training configuration, 186 target modules, seed 20260802, data and configuration checksums,
resumable checkpoint, selected adapter, merged-model manifest, raw and parsed predictions, cost log,
and per-artifact checksums. Production schema SHA-256 is
`c8983b007e77adc91064a11f007bdc1f8c332bc453cfb84ede2f94e545ba6e97`.

## Acknowledgements and citation

This work depends on Qwen3.5, Nutrition5k, Food-R1 as a rejected/noisy teacher feasibility target,
Wikimedia Commons contributors, Hugging Face Transformers/PEFT, llama.cpp, MLX-VLM, and MLX Swift LM.
Retain source licences and attributions when redistributing artifacts.

```bibtex
@software{foodmini_qwen35_2b_v01,
  title = {FoodMini-Qwen3.5-2B-v0.1},
  year = {2026},
  note = {Budget-bounded grounded food vision-language QLoRA research checkpoint}
}
```
