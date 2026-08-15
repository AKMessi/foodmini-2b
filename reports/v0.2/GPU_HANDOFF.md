# FoodMini v0.2-alpha GPU Handoff

## Immutable facts

- Base: `Qwen/Qwen3.5-2B` at `15852e8c16360a2fea060d615a32b45270f8a8fc`.
- Starting model: selected FoodMini v0.1 step-300 adapter, not the bare base.
- Adapter source: private `AKMESSI/FoodMini-2B-GGUF`, revision
  `498ad0719dda91a1874b456a4368c84e10a6330d`, subfolder `adapter/`.
- Adapter tensor SHA-256: `679a5b80d5c953eb1d145e13a37ac8e3c3f989e9126603ba1601617cc89c7560`.
- Verified llama.cpp revision: `272700b360944e40816a7ea13da8cd723119000a`.
- Future private release destination: `AKMESSI/FoodMini-2B-v0.2-Alpha-GGUF`; do not overwrite v0.1.

## Prepared data

| Artifact | Records | SHA-256 |
|---|---:|---|
| `data/training/v02_train.jsonl` | 1,708 | `640ff4daa24ecbb35a97f79a338933391f1b9b89b68dc8d485a248346233fbef` |
| `data/manifests/v02_validation.jsonl` | 52 | `c672d7477376038c2cc1be99238e365fc83f6405974da70a9e1aadefbb14048d` |
| `data/manifests/v02_production_test.jsonl` | 0 | `e3b0c44298fc1c149afbf4c8996fb92427ae41e4649b934ca495991b7852b855` |
| `data/manifests/v02_training_freeze.json` | freeze metadata | `c2750b107b61ed974e38bb1d479eac525cb1052ccfbc37b18b4628398ee12be4` |

The training set has 1,600 `recognition_and_mass`, zero `recognition_only`, and 108 `non_food`
records. The initial validation set has 50 measured Nutrition5k dishes plus two independently
screened non-food examples. The production test is intentionally unpopulated; no external production
claim may be made from the 52-image engineering validation set.

Approved-with-attribution sources are Nutrition5k and the existing per-file-screened Commons
negatives. Khana, MetaFood3D, and FoodNExTDB are research-only. FoodSeg103 and Open Food Facts require
manual licence review. The full audit is `artifacts/v0.2/dataset_audit.json`.

Materialize exactly the required 1,760 images after cloning to a volume with at least 49 GB free (80
GB is recommended):

```bash
export PYTHONPATH=src
python scripts/materialize_v02_images.py \
  --source-manifest data/manifests/frozen_v0_1/principal_train.jsonl \
  --source-manifest data/manifests/frozen_v0_1/principal_calibration.jsonl \
  --source-manifest data/manifests/frozen_v0_1/principal_validation.jsonl \
  --training-records data/training/v02_train.jsonl \
  --validation-benchmark data/manifests/v02_validation.jsonl \
  --destination-root . --resume --execute
```

## First-run recipe

Recommended GPU: one RTX 4090 24 GB. An RTX A5000/3090 24 GB is acceptable if materially cheaper.
The v0.1 run measured 4,023.93 MiB peak allocated VRAM and 15,274.06 MiB peak host RSS, but allow
12–16 GB VRAM for library/kernel variance and generation evaluation. Engineering estimate: 55–75
minutes for the one-epoch language-LoRA continuation, plus 30–50 minutes for baseline/checkpoint/
merge/parity evaluation and conversion. These are estimates, not measured v0.2 results.

Remaining balance assumption: about $3.13. Hard experiment cap: $2.65. Preservation reserve: $0.45.
Run one primary training job and at most one retry for a diagnosed code/environment defect; do not
sweep hyperparameters.

Download and verify only the adapter payload, then run the required baseline before training:

```bash
huggingface-cli download AKMESSI/FoodMini-2B-GGUF \
  --revision 498ad0719dda91a1874b456a4368c84e10a6330d \
  --include 'adapter/*' --local-dir artifacts/v01_source
sha256sum artifacts/v01_source/adapter/adapter_model.safetensors

python scripts/run_v02_inference.py \
  --benchmark data/manifests/v02_validation.jsonl --backend transformers \
  --model Qwen/Qwen3.5-2B \
  --revision 15852e8c16360a2fea060d615a32b45270f8a8fc \
  --adapter artifacts/v01_source/adapter \
  --output artifacts/v02_gpu/baseline_predictions.jsonl --execute
python scripts/evaluate_v02_harness.py \
  --benchmark data/manifests/v02_validation.jsonl \
  --predictions artifacts/v02_gpu/baseline_predictions.jsonl --runtime v01_adapter \
  --output artifacts/v02_gpu/baseline_metrics.json
```

Exact future training command:

```bash
export I_UNDERSTAND_THIS_IS_PAID=1
python scripts/train_v02.py --config configs/train_v02_language_lora.yaml \
  --adapter-dir artifacts/v01_source/adapter --output-dir artifacts/v02_language_lora --execute
```

Evaluate every saved checkpoint with `run_v02_inference.py`, aggregate it with
`evaluate_v02_harness.py`, and select with:

```bash
python scripts/select_v02_checkpoint.py \
  --baseline artifacts/v02_gpu/baseline_metrics.json \
  --candidate artifacts/v02_gpu/checkpoint-100.metrics.json \
  --candidate artifacts/v02_gpu/checkpoint-200.metrics.json \
  --candidate artifacts/v02_gpu/checkpoint-300.metrics.json \
  --candidate artifacts/v02_gpu/checkpoint-400.metrics.json \
  --output artifacts/v02_gpu/checkpoint_selection.json
```

Use only candidates that exist. Selection is canonical recall, canonical F1, canonical precision,
food acceptance, non-food rejection, mass MAE, total-mass MAE, semantic validity, then loss. Hard
gates reject collapse, repetition, truncation, schema instability, hallucination explosion, and a
greater-than-20% mass regression.

The optional `configs/train_v02_multimodal_repair.yaml` must not run unless an external benchmark
shows a visual bottleneck, the language-only continuation fails to improve recall sufficiently, and
at least its entire worst-case cost remains under the $2.65 cap while preserving $0.45. It keeps the
vision encoder frozen and gates only selected projector/merger parameters.

## Stop conditions and outputs

Stop immediately on leakage, checksum mismatch, food/non-food collapse, repeated/truncated outputs,
schema instability, hallucination explosion, major mass regression, a projected cap breach, or less
than $0.45 preservation reserve. Save the current adapter/checkpoint and cost log before stopping.

Expected preserved outputs are raw predictions, metric JSON, failure rankings, checkpoint selection,
adapter and processor, merge/parity evidence, BF16 and Q4 metrics, cost/runtime log, checksums, release
manifest, Git commit, and private Hugging Face commit. BF16 and Q4 conversion must use the pinned
llama.cpp revision, `--no-mtp`, the F16 projector, and the verified compact server contract. Run the
legacy 100-image set only as regression after selection; never use it to pick the checkpoint.

End-to-end nutrition evaluation must use `evaluate_end_to_end_nutrition.py` with an explicit provider.
Unresolved canonical IDs remain unresolved and reduce coverage; they are never assigned guessed values.

Safe termination requires: files flushed, paid runtime/cost recorded, Git pushed and remote SHA matched,
private HF files uploaded, remote byte counts and SHA-256 re-downloaded/verified, no active upload, and
the operator told that the Pod can be terminated.
