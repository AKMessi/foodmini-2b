# FoodMini Mobile Frozen Evaluation

## Release classification

**USABLE_USER_CORRECTED_PROTOTYPE**

The final Q4_K_M release clears every target gate on the untouched frozen 100-image set. It is not
nutrition ground truth; component recall and single-image mass uncertainty still require user
correction.

The set contains 80 food and 20 non-food images and has manifest SHA-256
`aeec7b07e60be37162fec168a30edcea9060993d122416cf0d421c741533411b`. It was frozen before prompt
selection and was not opened for inference until the final benchmark.

## Results

| Metric | Adapter Transformers | Merged Transformers | BF16 GGUF | Q4_K_M GGUF |
|---|---:|---:|---:|---:|
| JSON valid | 64% | 64% | 100% | 100% |
| Compact schema valid | 62% | 61% | 100% | 100% |
| Semantic valid | 62% | 61% | 100% | 100% |
| Catastrophic output | 38% | 39% | 0% | 0% |
| Food acceptance | 53.75% | 53.75% | 100% | 100% |
| Non-food rejection | 85% | 80% | 80% | 100% |
| Food/non-food accuracy | 60% | 59% | 96% | 100% |
| Component precision | 55.45% | 55.36% | 54.48% | 59.92% |
| Component recall | 12.63% | 12.84% | 31.47% | 31.88% |
| Component F1 | 20.57% | 20.84% | 39.90% | 41.62% |
| Matched-component mass MAE | 33.41 g | 32.77 g | 39.84 g | 40.84 g |
| Matched-component mass MAPE | 74.19% | 71.99% | 447.37% | 552.05% |
| Mass-scored components | 61 | 62 | 152 | 154 |
| Mean latency | 3.990 s | 2.473 s | 0.607 s | 0.469 s |
| p95 latency | 7.537 s | 4.649 s | 1.116 s | 0.830 s |
| Peak VRAM | 4,683.64 MiB | 4,619.48 MiB | 4,956 MiB | 2,560 MiB |
| Peak host RAM | 5,145.57 MiB | 5,180.02 MiB | 8,182.60 MiB | 9,506.13 MiB |
| Retry rate | 0% | 0% | 0% | 0% |
| Crash count | 0 | 0 | 0/100 | 0/100 |

Transformers does not apply llama.cpp's JSON-schema grammar. Its compact generations frequently
hit the 128-token bound on mixed plates, so its structure/food metrics above treat malformed or
truncated results as application failures. The raw `is_food` decision appears before truncation and
is used only for the required cross-runtime decision-agreement calculation; malformed output is
never counted as a valid application response.

## Cross-runtime agreement

| Comparison | Classification agreement | Exact component-set agreement | Component agreement F1 |
|---|---:|---:|---:|
| Adapter vs merged Transformers | 99% | 95% | 91.39% |
| Merged Transformers vs BF16 GGUF | 98% | 49% | 35.58% |
| BF16 GGUF vs Q4_K_M GGUF | 96% | 66% | 77.61% |

The adapter/fresh-merge binary diagnostic agreement was 100% (40/40), and both llama.cpp variants
had zero image-ingestion failures. The Q4 diagnostic component-F1 loss versus BF16 was 4.63
percentage points, below the strict >5-point Q5 fallback condition.

## Gate disposition for final Q4

| Gate | Required | Result |
|---|---:|---:|
| JSON validity with grammar | 100% | 100% |
| Compact schema validity | >=99% | 100% |
| Catastrophic output | 0% | 0% |
| Food acceptance | >=90% | 100% |
| Non-food rejection | >=85% | 100% |
| Component F1 | >=30% | 41.62% |
| Portion mass MAE where scored | <=50 g | 40.84 g |
| Merged/BF16 decision agreement | >=95% | 98% |
| BF16/Q4 decision agreement | >=95% | 96% |
| 100 Q4 llama.cpp image runs | zero crashes | 0 crashes |

## Metric interpretation

Component scoring uses exact names after lowercase punctuation/whitespace normalization. Mass is
scored only where a predicted component has an exact normalized-name match, so the coverage count
must accompany MAE. The very high mass MAPE is driven by measured ingredients with tiny masses;
neither MAE nor MAPE makes this suitable for autonomous nutrition tracking. Raw per-image outputs,
errors, timings, expected labels, and runtime parameters are preserved in
`artifacts/salvage/final_*_predictions.jsonl`.
