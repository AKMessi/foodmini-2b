# FoodMini mobile salvage — frozen diagnostic and final sets

## Outcome

Two disjoint, legally screened sets were deterministically selected from the existing frozen v0.1
validation and evaluation partitions. All 140 image files were downloaded and their bytes match the
recorded source SHA-256 values.

| Set | Food | Non-food | Selection source | Manifest SHA-256 |
|---|---:|---:|---|---|
| diagnostic | 30 | 10 | frozen validation | `10ea988494c7e6c8f416a7f2786901295f4bb42dbd0064adba80269bf6a36d24` |
| final | 80 | 20 | frozen evaluation/test | `aeec7b07e60be37162fec168a30edcea9060993d122416cf0d421c741533411b` |

The diagnostic food subset contains 20 simple records with one or two measured components and 10
mixed records with at least three measured components. The final subset contains 30 simple and 50
mixed food records. All food records have measured component masses from Nutrition5k. The screened
held-out partitions do not contain an independently annotated pure-beverage example, so no beverage
label was invented or imported from training-only smoke data.

## Leakage and provenance checks

- diagnostic/final example-ID overlap: 0
- diagnostic/final SHA-256 overlap: 0
- selected record overlap with principal training IDs: 0
- selected image SHA-256 overlap with principal training: 0
- unique image SHA-256 values: 140/140
- cross-set 256-bit dHash pairs at Hamming distance <=12: 0
- original frozen split audit: no train/validation/calibration/test crossing after exclusions
- final test records were not used for prompt or checkpoint selection

Every row preserves the source dataset, source revision, creator, licence, provenance URL, manifest
ID, image SHA-256, food/non-food label, known components, and measured masses where available.

For Commons records, the original data builder used the MediaWiki 640-pixel thumbnail while the
manifest retains the full-resolution source URL. The salvage downloader resolves the exact thumbnail
through the recorded page ID, verifies that the MediaWiki timestamp still equals the frozen source
revision, and then verifies the frozen byte hash. It never accepts the current full-resolution bytes
as a substitute.
