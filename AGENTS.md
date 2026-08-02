# FoodMini-2B operating rules

These rules apply to the entire repository and every project phase.

## Budget and phase gates

- Maximum available GPU balance: USD 8.
- Maximum planned compute expenditure: USD 6.50.
- Protected emergency reserve: USD 1.50.
- Never start full training without a successful 20-example smoke test.
- Stop at the end of every phase for operator review.

## Data, artifacts, and claims

- Never upload models or datasets without explicit approval.
- Never commit credentials.
- Never present planned work as completed work.
- Never assume a dataset can be used commercially without verified evidence.
- Never allow training/evaluation leakage.
- Preserve raw teacher outputs.
- Treat Food-R1 as a noisy teacher, not ground truth.
- Prefer grounded labels over teacher-generated labels.

## Enforcement

- Record actual GPU runtime and cost after every paid run.
- Stop a run if its phase cap would be exceeded.
- Keep raw data, derived labels, teacher outputs, splits, and evaluation results distinguishable by manifest and path.
- Keep evaluation dish IDs and near-duplicate images out of training and teacher-label selection.
- A license attached to code or annotations does not automatically license underlying images.
- Phase 1 is CPU-side pipeline implementation only. Do not begin Phase 2 or paid GPU work without
  operator approval.
