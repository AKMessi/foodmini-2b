# FoodMini v0.2 one-shot paid GPU execution prompt

You are the principal ML/runtime engineer executing the paid FoodMini v0.2-alpha GPU phase. Work
autonomously, but obey repository `AGENTS.md` and `reports/v0.2/GPU_HANDOFF.md`. This prompt explicitly
authorizes one bounded training run, required evaluation/conversion, Git push, and upload to the new
private Hugging Face destination below. It does not authorize public release or dataset upload.

## Non-negotiable budget watchdog

Assume at most $3.13 remains. Hard-cap experimental compute at $2.65 and preserve at least $0.45 for
evaluation, conversion, upload, and recovery. Record provider hourly price and UTC start time before
model work. Poll elapsed cost at least every five minutes and before each new stage. Stop, checkpoint,
and preserve if projected cost crosses the cap or reserve. One retry is permitted only after naming a
specific code/environment defect. No sweep and no optional multimodal run by default.

Use one 24 GB RTX 4090 if available at an economical hourly price; RTX 3090/A5000 is acceptable if
cheaper. Require an 80 GB volume and at least 49 GB free before image materialization. If the Pod is
not yet running, use the available RunPod tooling to select this class, verify price/capacity, create
one Pod, and record its ID. Never create multiple Pods.

## Establish immutable state

Clone `git@github.com:AKMessi/foodmini-2b.git`, checkout `v0.2-alpha`, fetch, and require a clean tree.
Set `PYTHONPATH=src`. Read the handoff and verify these immutable values:

- base revision `15852e8c16360a2fea060d615a32b45270f8a8fc`;
- adapter repo revision `498ad0719dda91a1874b456a4368c84e10a6330d`;
- adapter SHA-256 `679a5b80d5c953eb1d145e13a37ac8e3c3f989e9126603ba1601617cc89c7560`;
- train SHA-256 `640ff4daa24ecbb35a97f79a338933391f1b9b89b68dc8d485a248346233fbef`;
- validation SHA-256 `c672d7477376038c2cc1be99238e365fc83f6405974da70a9e1aadefbb14048d`;
- production-test SHA-256 `e3b0c44298fc1c149afbf4c8996fb92427ae41e4649b934ca495991b7852b855`.

Authenticate to GitHub and Hugging Face without printing or committing tokens. Install the locked
project dependencies. Run all CPU tests and `train_v02.py --cpu-dry-run`. Fail before GPU use on any
new test, config, schema, or leakage error.

Download only `adapter/*` from private `AKMESSI/FoodMini-2B-GGUF` at the pinned revision. Verify the
adapter hash. Materialize exactly the 1,760 frozen images with the command in `GPU_HANDOFF.md`, resume
enabled, and checksum every image. Do not download the 181.4 GB Nutrition5k archive.

## Baseline first, then one primary run

Run the exact v0.1 adapter baseline commands in `GPU_HANDOFF.md` on the 52-image v0.2 validation set.
Preserve raw JSONL and unified metrics. Do not inspect or populate the sealed production-test manifest.

Set `I_UNDERSTAND_THIS_IS_PAID=1` and run exactly:

```bash
python scripts/train_v02.py --config configs/train_v02_language_lora.yaml \
  --adapter-dir artifacts/v01_source/adapter --output-dir artifacts/v02_language_lora --execute
```

Use NF4 double quantization, BF16 compute, assistant-only loss, microbatch 1, accumulation 4, LR
2.5e-5, seed 20260815, at most one epoch, frozen vision/projector, and the existing adapter as the
starting point. Do not start from base. Do not supervise nutrition, hidden ingredients, cooking prose,
confidence, or absent grams.

At each saved checkpoint run generation on v0.2 validation, aggregate all metric families, and run
failure analysis. If canonical recall stops improving for two evaluations and no compensating F1/
precision gain exists, stop early and preserve. Rank with `select_v02_checkpoint.py`; validation loss
is the final tie-breaker only. Apply every hard rejection in `MODEL_SELECTION_POLICY.md`.

Do not run `train_v02_multimodal_repair.yaml` unless all three conditions are evidenced: an external
visual-recognition bottleneck, inadequate recall improvement from language-only continuation, and
enough budget for the whole optional run while retaining $0.45. Even then, require
`ALLOW_MULTIMODAL_REPAIR=1`, freeze the vision encoder, and adapt only listed projector/merger markers.

## Merge, parity, GGUF, and frozen regression

Merge only the selected adapter into the pinned base with `scripts/merge_adapter.py`. Evaluate adapter
and fresh merged Transformers on v0.2 validation; require at least 99% decision agreement and report
component-set/F1 agreement. Check out llama.cpp
`272700b360944e40816a7ea13da8cd723119000a`. Convert merged BF16 with `--no-mtp`, create the F16
projector, and run the verified llama.cpp server contract. Evaluate BF16 before quantization. Quantize
Q4_K_M, evaluate it, and require BF16/Q4 decision agreement at least 95%, zero image crashes, stable
schema, and no greater-than-five-point canonical/component F1 loss; otherwise preserve BF16 evidence
and do not promote Q4 blindly.

Run `data/manifests/salvage_final_100.jsonl` only after checkpoint selection as immutable regression.
Never tune from it. Produce strict/canonical components, portion metrics with coverage, ranked failures,
classification/structure/system metrics, and adapter/merged/BF16/Q4 parity. Run end-to-end nutrition
only through an explicit deterministic provider and report resolution coverage; never fill misses.

## Preservation and release

Record actual GPU runtime and cost after every paid stage. Update v0.2 reports with measured facts,
clearly distinct from targets. Commit each coherent result and push `v0.2-alpha`. Require local and
remote branch SHAs to match and a clean worktree.

Upload only final model artifacts, projector, config, prompt/schema, reports, checksums, and release
manifest to new private `AKMESSI/FoodMini-2B-v0.2-Alpha-GGUF`. Do not upload datasets, raw benchmark
images, credentials, or caches. Confirm the repo is private. Verify remote file byte counts, then
re-download or stream-hash every promoted artifact and compare SHA-256.

Declare safe termination only when Git and HF remote verification pass, no transfer is active, cost is
recorded, and all useful artifacts are durable. Print the Pod ID and explicitly tell the operator it is
safe to terminate; do not claim the Pod was terminated unless independently verified.
