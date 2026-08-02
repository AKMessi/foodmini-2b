# Smoke acceptance criteria

`data/manifests/smoke_controlled_checks.jsonl` covers all eight non-food images and nine representative
food images: all three measured Nutrition5k meals plus thali, masala dosa, chapati, biryani, idli with
sambar, and gulab jamun.

For every controlled example:

- the response must parse as one JSON object and validate against `schemas/food_analysis.schema.json`;
- `is_food` must equal the expected state;
- all schema physical bounds and food/non-food invariants must hold;
- catastrophic-output count must be zero;
- required grounded names may use only the recorded aliases;
- tableware, furniture, and other listed non-food objects must not be emitted as foods;
- a non-food response must contain no food entry at all (`*` prohibition);
- gram accuracy is not scored for recognition-only food images.

The three Nutrition5k examples carry measured training fields, but controlled production generation
does not require an exact mass, nutrition, or fibre score. Fibre is absent from Nutrition5k and is
never filled. Recognition-only examples are not scored for mass, ranges, ingredients, cooking method,
or nutrition.

The overall paid smoke passes only when all Phase 1 gates are evidenced:

- all 20 images load;
- all 20 task-specific targets validate, with exact counts of 3 `portion_nutrition`, 9
  `food_recognition`, and 8 `non_food`;
- no serialized target value lacks both a supervised-field declaration and a source;
- all 8 non-food records have the exact complete grounded non-food target;
- pinned student and processor load;
- real module inventory and LoRA target report exist;
- one multimodal forward and backward pass succeed without OOM;
- the bounded run stops, saves a checkpoint, resumes it, saves an adapter, and reloads it;
- task-specific post-training generations validate against their training schemas;
- complete production-prompt generations run for the controlled checks;
- every controlled response is schema valid with zero catastrophic flags;
- at least 6 of 8 non-food examples are rejected correctly;
- grounded food-name/alias checks are evaluated only when a name label exists;
- no metric is computed against an absent label;
- VRAM, peak host memory, elapsed time, provenance, and estimated cost are recorded;
- estimated total Pod cost is no more than USD 0.69;
- no production training is started or scheduled.

This is primarily an engineering compatibility test, not a claim of final food-recognition, portion,
nutrition, calibration, or deployment quality. The production schema remains strict and complete.
