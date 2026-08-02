# Dataset audit

Audit date: 2026-08-02. No dataset was downloaded. “Training allowed” and “redistribution allowed” are separate conclusions. An annotation license does not cure uncertain copyright in source images.

## Decision table

| Dataset | Useful labels | Training status | Commercial status | Redistribution status | FoodMini decision |
|---|---|---|---|---|---|
| Nutrition5k | 5,006 dishes; ingredient names and per-ingredient mass; total mass, calories, macros; official dish splits | **Allowed by stated license.** | **Allowed by stated license.** | **Allowed with Creative Commons obligations.** | Primary grounded supervision and held-out mass benchmark. Download only a manifest-selected RGB subset in Phase 1. |
| CalorieBench-80K | food identity, estimated portions/calories, advice, 5K CoT | **Research/non-commercial only.** | **Not allowed without separate permission.** | Metadata/annotations are OpenRAIL; inherited image redistribution must be checked. | Do not use in the first experiment. Never use its 5K test split for training. |
| MM-Food-100K | identity, ingredients, estimated portions/nutrition/cooking, food probability | **Research/non-commercial only.** | **Not allowed without separate license.** | Restricted; images are accessed by URLs and rights require review. | Quarantine. Labels are largely estimated and not equivalent to measured mass. |
| FoodDialogues | Nutrition5k images plus GPT-4-generated dialogue | Apache-2.0 metadata, but generated derivative/provenance review required | Unclear for production because the release combines source images and generated text | Unclear as a combined bundle | Exclude initially; use original Nutrition5k labels instead. |
| Khana | 131K+ web images, 80 Indian dishes | **Non-commercial research/education only.** | **Not allowed.** | Dataset says it does not own image copyright. | Evaluation/research candidate only, never production training or redistribution. |
| Indian Spices Image Dataset | 10,991 captured images, 19 spice classes | **Allowed under CC BY 4.0.** | **Allowed with attribution.** | **Allowed with attribution.** | Good Indian ingredient-visibility auxiliary set; controlled images limit meal-domain transfer. |
| Massive Indian Foods / HF mirror | 4,770 images, 15 dish classes, scraped via Google Images | Mirror claims CC0 | **Unverified:** curator likely cannot dedicate third-party images to CC0 | **Unverified** | Quarantine despite CC0 metadata. Do not train until image-level rights are proven. |
| Khana/FoodLens-like restaurant sets | Indian dish classification/multilabel | FoodLens release/license not located; Khana is research-only | Unverified or forbidden | Unverified | Taxonomy can inform label vocabulary; images stay excluded without permission. |
| Food-101 | 101K class images, noisy train/clean test | Official page provides a download but no dataset license | Unverified | Unverified underlying images | Evaluation-only pending rights clarification. Preserve official split. |
| VireoFood-172 | 110,241 images, 172 dishes, 353 ingredient labels | Access requires signed agreement and discretionary approval | Agreement must be reviewed; do not assume commercial use | Agreement-controlled | Do not use until agreement is obtained and archived. |
| Recipe1M/Recipe1M+ | image-recipe pairs and ingredient text | Access is agreement-controlled and commonly non-commercial research | Not cleared | Not cleared; scraped source content | Exclude from a production-oriented first run. |
| FoodSeg103 | ingredient masks on images curated from Recipe1M | Repo/annotation release says Apache-2.0, but source-image rights inherit Recipe1M concerns | Unclear | Unclear for images | Annotation research candidate only; provenance conflict blocks initial use. |

## Primary-source evidence

### Nutrition5k

The [official Google Research dataset repository](https://github.com/google-research-datasets/Nutrition5k) documents measured ingredient mass, dish mass, calories/macros, official train/test dish IDs, and 181.4 GB for the full multimedia archive. It states that all Nutrition5k data are under “Creative Commons V4.0,” links to CC BY 4.0, and explicitly permits commercial sharing/adaptation. The repo was archived read-only in April 2026, but the license statement remains available.

Use constraints for this project:

- Split at `dish_id`, never at video frame; all views/incremental scans of one dish stay together.
- Reserve the official test dishes for evaluation only.
- Begin with one selected RGB frame per training dish; do not fetch the 181.4 GB archive wholesale.
- Labels are strong for mass/nutrition but cuisine coverage is biased toward a few California cafeterias, as the official page itself warns.

### CalorieBench-80K and MM-Food-100K

The Food-R1 release's CalorieBench card contains only `license: openrail` metadata and no license text. The source [MM-Food-100K card](https://huggingface.co/datasets/Codatta/MM-Food-100K/blob/main/README.md) says OpenRAIL-M, non-commercial use, and separate permission for commercial use. CalorieBench derives from MM-Food-100K, so refinement does not remove upstream restrictions. The [Food-R1 paper](https://arxiv.org/html/2606.04986v1) says GPT-4.1 filtered samples, Qwen2.5-VL-72B aligned portions, and GPT-4o generated CoT; those labels are curated synthetic estimates, not scale measurements.

### Indian coverage

- The [Khana project page](https://khana.omkarprabhu.in/) explicitly limits use to non-commercial research/education and says it does not own the web-image copyrights. This is research-only, even if useful for Indian taxonomy and evaluation.
- The [Indian Spices Mendeley record](https://data.mendeley.com/datasets/vg77y9rtjb/3) declares CC BY 4.0 and describes captured, controlled-condition images. It is the cleanest verified Indian-image training candidate found, although it teaches loose-spice appearance rather than plated-food mass.
- The [FoodLens Google Research publication page](https://research.google/pubs/foodlens-fine-grained-and-multi-label-classification-ofindian-food-images/) verifies 30K images and 140+ Indian dishes, but no public dataset license/download was found. Publication is not permission.
- The Hugging Face Massive Indian Foods mirror claims CC0 but states images were scraped from Google Images. That provenance makes the asserted dedication insufficient evidence for underlying image rights; exclude it.
- A [6,000+ Indian recipe-text dataset](https://data.mendeley.com/datasets/xsphgmmh7b/1) declares CC BY 4.0 but says it was crawled from Archana's Kitchen. The platform license may not clear underlying website text. It also lacks paired images/mass, so it is not recommended for the first experiment.

### Other Food-R1 sources

The [VireoFood-172 official page](https://fvl.fudan.edu.cn/dataset/vireofood172/list.htm) requires an agreement and approval. The [Food-101 official page](https://data.vision.ee.ethz.ch/cvl/datasets_extra/food-101/) contains no license statement. The [FoodSeg103 repository](https://github.com/LARC-CMU-SMU/FoodSeg103-Benchmark-v1) uses Apache-2.0 for its release, but its images derive from Recipe1M; verify upstream terms before any use.

## First-data recommendation

Use only 20 operator-owned or explicitly licensed images for the mandatory smoke test: 12 food and 8 non-food. Ground food identity/components manually; attach scale-measured mass when possible. Food-R1 may produce a parallel raw suggestion, but it may not overwrite grounded labels.

For the first substantive experiment after the smoke gate, use a small, manifest-selected Nutrition5k training subset plus operator-owned non-food negatives and Indian meal photos. Do not use CalorieBench, MM-Food-100K, Khana, Recipe1M, Food-101, or scraped Indian mirrors until their stated restrictions match the intended product use.

## Leakage controls

- Immutable content SHA-256 and perceptual hash before split assignment.
- Group by dish, capture session, source URL, and near-duplicate cluster.
- Keep official test IDs isolated before sampling or teacher annotation.
- Do not tune prompts, schemas, early stopping, or thresholds on the final test set.
- Store `raw_teacher_output` separately from normalized and human-corrected labels.
- Record label origin per field: measured, human-visible, database-derived, teacher-estimated, or unknown.
