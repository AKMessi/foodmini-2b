# FoodMini-Qwen3.5-2B-v0.1 Final Status

## Overall outcome

The controlled v0.1 run completed training, validation-based checkpoint selection, frozen evaluation,
merge verification, multimodal GGUF conversion/validation, mobile conversion preparation, and local
artifact preservation within the effective budget. The result is scientifically useful but not
production-ready: strict schema validity is 10.78%, catastrophic-output rate is 89.71%, no teacher
output passed filtering, and GGUF food acceptance regressed severely.

## Deliverable classification

| Deliverable | Classification | Evidence / limitation |
|---|---|---|
| Initial environment, cache, checkpoint, backup, cost audit | completed and tested | GPU/environment report and preserved audit logs |
| Fast CPU regression suite | completed and tested | 85 tests passed; Ruff passed; changed-file mypy passed |
| Repaired 20-example engineering smoke | completed and tested | forward/backward/save/resume/reload/generation complete |
| Smoke semantic acceptance | blocked | 6/17 schema-valid and 11 catastrophic; criterion not weakened |
| Production schema | completed and tested | unchanged SHA-256 `c8983b...e97` |
| Legally screened frozen data split | completed and tested | 1,708 train, 123 validation, 204 evaluation, 50 calibration |
| Indian-food training/evaluation slice | blocked | no sufficiently useful verified source was acquired in time; no questionable source used |
| Food-R1 teacher feasibility/generation | completed and tested | 25 BF16 plus one Q8 feasibility response preserved |
| Accepted Food-R1 distillation set | blocked | zero accepted; 23 rejected, two review, one feasibility-only |
| Principal QLoRA training | completed and tested | all 427 planned steps / one epoch completed |
| Gold finishing pass | not attempted | not applicable because principal training was already gold-only |
| Validation-based model selection | completed and tested | step 300 selected lexicographically |
| Vanilla versus final frozen evaluation | completed and tested | 204 predictions per variant and per-example metrics preserved |
| Food-R1 final benchmark | not attempted | zero accepted teacher data and failed scalable teacher quality gate |
| Final adapter and resumable checkpoint | completed and tested | saved and reload-capable |
| Merged BF16 Hugging Face model | completed and tested | compared on 35 actual images against adapter-loaded inference |
| BF16/Q8/Q5/Q4 multimodal GGUF set | completed and tested | all loaded and ran 10 food + 5 non-food images each |
| GGUF application quality | blocked | all precisions rejected the 10-food subset; not a merged-model replacement |
| F16 projector | completed and tested | actual image inference passed |
| Q8 projector | blocked | upstream quantizer rejects `clip` projector architecture |
| MLX 4-bit conversion script | completed but not device-tested | exact Apple-Silicon script prepared; Linux guard tested |
| MLX conversion | blocked | requires Apple Silicon; not run on this Linux Pod |
| iPhone deployment | not attempted | no device was available; no phone claim made |
| Private Hugging Face upload | blocked | `HF_TOKEN` and `FINAL_HF_REPO` absent; no upload attempted |
| Private Git preservation | completed and tested | final branch push status and commit are recorded in operator handoff |
| Final local archive | completed and tested | one archive under `/workspace/foodmini-final`; listing verified |

## Final interpretation

FoodMini step 300 improves food/non-food accuracy, component F1, portion mass, and direct nutrition
over vanilla on the frozen set. It does not improve strict schema validity or catastrophic output.
The implemented database route also fails to beat direct calorie generation. Those negative results
are part of the deliverable and constrain the model's intended use to research and user-corrected
prototyping.

Large merged and GGUF weights remain outside the compact final archive and are referenced by absolute
path, byte size, and SHA-256 in the machine-readable manifest/checksum files. Preserve the entire
`/workspace/foodmini-final/merged`, `/workspace/foodmini-final/gguf`, and final archive before manually
terminating the Pod.

**Stopping Python, Codex, tmux, or SSH does not stop RunPod billing. Manually terminate the RunPod
after downloading or otherwise preserving the files.**
