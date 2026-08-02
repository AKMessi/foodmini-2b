# Reviewed field-level partial supervision

## Why incomplete labels are not filled

An absent annotation is not a negative label and not a zero. A plausible visual estimate is also not a
measurement. Inventing mass, ranges, fibre, ingredients, cooking methods, or nutrition would train the
student toward undocumented guesses and make later evaluation appear more grounded than it is.
FoodMini therefore fails closed: every serialized target leaf must be explicitly supervised and must
cite an approved grounded source kind plus the image's provenance page.

## Separate production and training contracts

`schemas/food_analysis.schema.json` remains the complete, strict production inference contract. The
production prompt always requests that full object. It is not weakened for incomplete datasets.

Training-only schemas under `schemas/training/` describe only what a source can teach:

- `food_recognition`: `is_food` and one or more grounded food names;
- `portion_nutrition`: grounded component names, measured integer component masses, measured total
  mass, and only nutrition values present in the source;
- `non_food`: the exact complete production non-food response;
- `full_food_schema`: reserved for a future record where every required production field is grounded
  or accepted by a separately documented policy.

Targets never use nulls, zeros, dummy strings, synthetic uncertainty ranges, or guessed values to stand
in for missing annotations.

## Supervision in the smoke set

| Examples | Count | Task | Serialized supervision |
|---|---:|---|---|
| `food-001`–`food-003` Nutrition5k meals | 3 | `portion_nutrition` | Food state; annotated component names; measured component mass rounded to integer grams; deterministic sum of measured components; annotated calories, protein, carbohydrates, and fat |
| `food-004`–`food-012` | 9 | `food_recognition` | Food state and verified names only: Indian thali, masala dosa, chapati, biryani rice, idli/sambar, gulab jamun, chai latte, pizza, and pasta pomodoro |
| `nonfood-001`–`nonfood-008` | 8 | `non_food` | Exact `is_food: false`, empty `foods` and `uncertainties`, and null direct nutrition |

Nutrition5k fibre is absent and remains unsupervised. Exact measured mass does not create a mass range.
The measured examples do not supervise visual ingredients, cooking method, confidence, or uncertainty
text. Recognition examples do not supervise mass, ranges, ingredients, cooking method, confidence,
uncertainty, nutrition, or total mass.

## Loss restriction

The formatter chooses the prompt and explicit JSON serialization from `task_type`. The processor builds
the multimodal conversation. The collator labels only assistant-target tokens; system/user prompt and
image tokens receive the ignore index. Because an unsupervised field is absent from the explicit target,
it produces no token and cannot contribute language-model loss. The implementation does not modify
tokenized JSON through string replacement.

Before training, validation requires:

- the target to pass its task schema;
- every target leaf to map to an explicit supervised semantic field;
- every supervised field to have at least one source;
- every target leaf to cite its exact target path and approved grounded source kind;
- each omitted semantic field to carry an explicit reason;
- checksum, image path, dataset, revision, provenance URL, and licence to match the canonical manifest;
- the exact 3/9/8 task composition.

## Evaluation boundary

Training-task validation parses task-specific generations against their training schema and checks the
adapter lifecycle. Controlled production validation uses the complete production prompt/schema and
checks structure, food state, grounded names/aliases, physical bounds, non-food rejection, and
catastrophic-output absence. No metric is computed against a missing reference value. Production-schema
validity in this smoke demonstrates runtime plumbing, not final semantic quality.

## Remaining scientific limitations

- Nine food examples teach identity but no portion, ingredients, preparation, nutrition, or calibrated
  uncertainty.
- Three measured meals are too few for portion or nutrition conclusions, and component annotations do
  not establish visual visibility.
- The smoke set is an engineering fixture, not a representative benchmark.
- Multi-task instruction tuning may transfer poorly across the partial and complete output contracts.
- Complete production JSON remains prompt-dependent until real constrained-decoding/device tests.

## Adding full-schema examples later

A later reviewed phase may add `full_food_schema` examples only when every required value is genuinely
grounded or an explicit supervision policy has been documented and approved. Such records must retain
per-field sources, uncertainty policy, licence, provenance, checksum, and split isolation. Accepted
Food-R1 output remains noisy supervision, never ground truth, and cannot override grounded labels.
