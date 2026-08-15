# FoodMini v0.2 Multiview Preparation

Status: **BLOCKED_NO_SAFE_STORAGE**

Audit date: 2026-08-15 IST. This report records measured local state and the mandatory hard stop. No
video, model, dataset archive, or frame payload was downloaded. No GPU, CUDA, RunPod, inference,
training, conversion, or paid service was used.

## Starting state - measured facts

- Repository: `git@github.com:AKMessi/foodmini-2b.git`.
- Branch: `v0.2-alpha`.
- Required starting HEAD: `e0499a9f2f2045b298a0d56776b270696493a9cf`; observed exact match.
- Worktree: clean and synchronized with `origin/v0.2-alpha`.
- Python: 3.14.3; pip: 26.0.1.
- ffmpeg/ffprobe: available, ffmpeg build `2025-03-27-git-114fccc4a5`.
- Current training records: 1,600 measured Nutrition5k food records and 108 screened non-food
  records in `data/training/v02_train.jsonl`.
- Primary v0.2 validation: 52 records; unchanged.
- Sealed production test: zero records; unchanged.
- Local Nutrition5k video files: zero.
- Local Nutrition5k video-index records: zero.

## Disk preflight - hard blocker

The repository requires a 30 GiB emergency free-space floor before large acquisition or extraction.
The only fixed local volumes were:

| Volume | Size | Free | Floor result |
|---|---:|---:|---|
| `C:` | 280.11 GiB | 14.81 GiB | fail |
| `D:` | 195.31 GiB | 12.34 GiB | fail |

Repository Python/test caches occupy only 103,802,887 bytes (98.99 MiB), so deleting them could not
bring either volume near the floor. No unrelated user caches or files were deleted. Because both
volumes begin below the floor, even streaming one video at a time would violate the stated safety
gate before the first accepted frame was written.

## Official source accessibility - measured sample

The approved source revision remains `c1f80d7227568cd2e3e8dd6ea214f6b08d5cccf1`. The official
[Nutrition5k repository](https://github.com/google-research-datasets/Nutrition5k) documents a 181.4
GB complete archive and side-angle videos organized by dish. Read-only Google Cloud Storage object
listing succeeded for the first three frozen training dishes:

| Dish | Video objects | Bytes | Cameras |
|---|---:|---:|---|
| `dish_1556572657` | 2 | 75,759,226 | C, D |
| `dish_1556573514` | 4 | 131,090,825 | A, B, C, D |
| `dish_1556575014` | 4 | 96,251,133 | A, B, C, D |

This proves that official per-dish source objects are reachable for the sample. It does not prove
full 1,600-dish video coverage. The three-dish mean is 101,033,728 bytes per dish; extrapolating that
small, non-representative sample would imply roughly 161.7 GB for 1,600 dishes. That is an engineering
estimate, not a measured download total, and materialization was correctly not attempted.

## Pre-extraction split audit - measured facts

The definitive frozen Nutrition5k group map contains:

| Role | Records | Unique dish IDs | Unique image SHA-256 |
|---|---:|---:|---:|
| training | 1,600 | 1,600 | 1,600 |
| validation | 111 | 111 | 111 |
| calibration | 50 | 50 | 50 |
| evaluation/test | 180 | 180 | 180 |

All six pairwise role comparisons have zero dish-ID crossings and zero SHA-256 crossings. Source
split values are respectively `rgb_train`, `rgb_train_heldout`, `rgb_train_calibration`, and
`rgb_test`. The existing pre-extraction dish grouping passes. No alternate video frame was generated,
so no frame-level leakage claim is made.

## Materialization outcome - measured facts

- Original measured food records/dishes: 1,600 / 1,600.
- Candidate frames extracted: 0.
- Accepted frames: 0.
- Rejected frames: 0.
- Rejection breakdown: not applicable; extraction never started.
- Dishes with verified usable video in bounded sample: 3.
- Dishes without usable video: unknown until full source indexing is safe.
- Final multiview manifest: not created.
- Multiview manifest SHA-256: not available.
- Image inventory hash: not available.
- Current single-view manifest remains unchanged: 2,806,737 bytes and SHA-256
  `640ff4daa24ecbb35a97f79a338933391f1b9b89b68dc8d485a248346233fbef`.

## Pipeline findings

The existing `scripts/build_nutrition5k_multiview.py` is a useful prototype but is not sufficient to
freeze the requested final dataset without further verified execution. It currently implements
deterministic normalized timestamps, minimum dimensions, a low-contrast check, SHA-256, dHash, and a
dHash near-duplicate threshold of five. It does not yet implement pHash, explicit black/white and blur
thresholds, motion/transition checks, a stable source-revision/video/timestamp training-record schema,
or dish-balanced sampling in the trainer. Those changes must be validated against real extracted
frames rather than tuned speculatively without source data.

## Required unblock

Provide a local or attached volume that can remain at least 30 GiB free after selected frames,
indexes, resumable video/source cache, and audit files are written. An 80-200 GB free workspace is a
reasonable operational target; exact need should be recomputed from a complete object-only index
before downloading. Resume from this report and `artifacts/v0.2/multiview_preflight.json`.

No GPU handoff/config/prompt hash was changed because no final multiview count, manifest, image
inventory, weighting policy, or runtime estimate exists to insert truthfully.

## CPU verification of preserved state

- pytest: 117 passed.
- Ruff lint: passed.
- mypy (`src` and `scripts`): passed with no issues in 98 source files.
- compileall (`src`, `scripts`, and `tests`): passed.
- Changed-file formatting: no Python source changed. A repository-wide Ruff format check identified
  20 pre-existing legacy files that it would reformat; they were intentionally not rewritten.
- Benchmark schema validation: 52 validation records valid; empty production-test manifest valid.
- Current single-view leakage audit: passed for 1,708 train, 52 validation, and zero production
  records with no reported issue.
- Current single-view CPU training dry-run: passed; 1,708 records loaded, all loss masks valid, and
  12 fixture records serialized and collated.

These checks verify that the preserved baseline remains usable. They do not satisfy any multiview
acceptance gate because no multiview source was materialized.
