# FoodMini v0.2 Dataset Audit

Audit date: 2026-08-15. Statuses govern FoodMini production-capable training; public access alone is
not approval. The machine-readable source of truth is `artifacts/v0.2/dataset_audit.json`.

| Dataset | Status | Size and labels | Exact v0.2 role |
|---|---|---|---|
| [Nutrition5k](https://github.com/google-research-datasets/Nutrition5k) ([paper](https://arxiv.org/abs/2103.03375)) | `APPROVED_WITH_ATTRIBUTION` | 5,006 plates; four videos; measured ingredient/total grams; calories/macros; 181.4 GB full archive | measured mass and grouped multiview supervision |
| Existing screened [Wikimedia Commons](https://commons.wikimedia.org/) negatives | `APPROVED_WITH_ATTRIBUTION` | 144 records with per-file rights/provenance | hard `non_food` supervision; preserve split and attribution |
| [Khana](https://khana.omkarprabhu.in/) ([paper](https://arxiv.org/abs/2509.06006)) | `RESEARCH_ONLY` | 131,000+ web images, 80 Indian dishes, 6.4 GB; no grams | excluded from production training; official page is non-commercial and disclaims underlying copyright |
| [MetaFood3D](https://lorenz.ecn.purdue.edu/~food3d/) ([paper](https://arxiv.org/abs/2409.01966)) | `RESEARCH_ONLY` | current official page: 637 objects/108 types; weight, FNDDS nutrition, RGB-D, mesh | excluded from production training; CC BY-NC 4.0 and access approval required |
| [FoodSeg103](https://xiongweiwu.github.io/foodseg103.html) ([paper](https://arxiv.org/abs/2105.05409)) | `REQUIRES_MANUAL_LICENSE_REVIEW` | 9,490 images; ingredient masks/classes; no grams | high-value recognition-only candidate after authoritative dataset terms |
| [Open Food Facts Images](https://registry.opendata.aws/openfoodfacts-images/) | `REQUIRES_MANUAL_LICENSE_REVIEW` | large monthly packaged-food corpus; CC BY-SA | selected packaged-food/beverage recognition after share-alike legal design review |
| [FoodNExTDB](https://github.com/AI4Food/FoodNExtDB) | `RESEARCH_ONLY` | 9,263 real food/drink images; 50,000+ expert annotations; no grams | research-only external evaluation; commercial use explicitly prohibited |

## Source-derived conclusions

Nutrition5k is the only audited broad source here that combines official commercial permission with
measured component grams. Its official repository says every dish has four rotating side-angle
videos and that published models sampled every fifth frame; this supports a conservative 2–4-frame
pipeline while retaining dish groups. Its nutrition values are dataset metadata, not Food-R1 output.

The official FoodSeg103 page gives size and label detail but no authoritative licence text. A
third-party mirror's licence field is not sufficient evidence, so use is blocked rather than guessed.
Khana and FoodNExTDB are useful recognition benchmarks but explicitly non-commercial. MetaFood3D is
measured and technically valuable but explicitly CC BY-NC 4.0. Open Food Facts is share-alike; whether
the intended model and attribution mechanism comply needs manual legal review.

No dataset payload was downloaded. The full Nutrition5k archive exceeds both current free space and
the mandatory 30 GB reserve. `scripts/download_v02_dataset.py` therefore supports dry-run, destination,
resume, sample planning, checksum when published, provenance, and disk preflight, but execution remains
an explicit later action.
