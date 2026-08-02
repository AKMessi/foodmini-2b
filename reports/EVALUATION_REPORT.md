# Final Evaluation Report

## Frozen evaluation protocol

The release comparison uses the frozen 204-record manifest with 180 Nutrition5k official-test
dishes and 24 independently licensed Wikimedia Commons non-food negatives. The manifest SHA-256 is
`eec9e5f5f564dd9c59972d4a2f50d61e43ceb05812b987b948eaf1d32ae04c2a`. Predictions were generated
once for vanilla Qwen3.5-2B and once for the validation-selected step-300 adapter, then retained per
example. No test result was used to choose the checkpoint.

| Metric | Vanilla Qwen3.5-2B | FoodMini step 300 |
|---|---:|---:|
| Valid JSON | 75.98% | 78.92% |
| Production-schema valid | 10.78% | 10.78% |
| Catastrophic-output rate | 89.71% | 89.71% |
| Food/non-food accuracy | 74.02% | 77.94% |
| False food detection | 12.50% | 12.50% |
| False non-food rejection | 27.78% | 23.33% |
| Component precision | 25.56% | 65.99% |
| Component recall | 6.83% | 13.92% |
| Component F1 | 10.78% | 22.99% |
| Portion mass MAE | 59.18 g | 45.13 g |
| Portion mass MAPE | 236.44% | 122.76% |
| Direct calorie MAE | 138.66 kcal | 102.77 kcal |
| Direct calorie MAPE | 176.39% | 82.17% |
| Database-grounded calorie MAE | 182.55 kcal | 188.12 kcal |
| Database-grounded calorie MAPE | 203.34% | 85.41% |
| Database lookup coverage | 26.47% | 26.96% |
| Direct protein/carbohydrate/fat MAE | 9.69 / 10.71 / 9.39 g | 8.68 / 9.75 / 6.64 g |
| Database protein/carbohydrate/fat MAE | 11.45 / 18.91 / 9.83 g | 10.83 / 14.24 / 11.17 g |
| Mean latency | 8.29 s | 12.05 s |
| Peak allocated VRAM | 1,917.94 MiB | 1,981.62 MiB |
| Peak host RSS | 5,170.84 MiB | 5,178.02 MiB |

The FoodMini adapter improves classification, component F1, mass error, and direct nutrition error,
but it does **not** improve the catastrophic-output rate or strict schema-validity rate. It therefore
remains a research checkpoint, not an application-safe structured-output component.

## Nutrition hypothesis

The central hypothesis is not supported by this run. For the selected adapter, direct calorie MAE
was 102.77 kcal while predicted identity/mass plus the deterministic lookup produced 188.12 kcal MAE.
The lookup path covered only 26.96% of examples because generated names were often missing,
malformed, or not mapped. Its MAPE (85.41%) was also slightly worse than direct generation (82.17%).
This result tests the implemented lookup path, not a hypothetical perfect identity normalizer.

## Unscored fields and scope limits

Ingredient precision/recall/F1, mass-range coverage, uncertainty coverage, and fibre MAE are null:
the frozen records do not contain genuine ground truth for those fields. They were not converted to
zeros. The evaluation set does not include a separately verified Indian-food cohort, so no claim
about Indian-dish specialization is supported. Food-R1 had zero accepted responses and was not run
as a final benchmark due to its failed quality gate.

Machine-readable aggregates and all per-example predictions are under `artifacts/final/`.
