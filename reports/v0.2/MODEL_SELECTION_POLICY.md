# FoodMini v0.2 Model Selection Policy

`src/foodmini/v02_model_selection.py` first hard-rejects candidates with food or non-food acceptance
below 90%, semantic validity below 99%, repetition or truncation above 1%, a component-hallucination
explosion, or matched-mass MAE more than 20% worse than the baseline. These are engineering guardrails,
not achieved v0.2 metrics.

Surviving candidates are ranked lexicographically by canonical recall, canonical F1, canonical
precision, food acceptance, non-food rejection, matched-component mass MAE, total-meal mass MAE,
semantic validity, and only then validation loss. Checkpoint path is the final deterministic
tie-breaker. The frozen legacy 100-image benchmark is never an input to this ranking.
