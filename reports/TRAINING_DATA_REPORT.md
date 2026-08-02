# Training Data Report

## Frozen production-oriented split

The principal v0.1 run uses 1,708 training records: 1,600 Nutrition5k dishes with measured
component masses, measured total mass, calories, protein, carbohydrate and fat, plus 108
Wikimedia Commons non-food images. Validation contains 111 separate Nutrition5k dishes and 12
separate Commons negatives. The frozen test set contains 180 official Nutrition5k test dishes and
24 Commons negatives. Fifty additional Nutrition5k dishes are isolated for calibration.

Nutrition5k is used under CC BY 4.0 at source commit
`c1f80d7227568cd2e3e8dd6ea214f6b08d5cccf1`. Commons records are individually restricted to
public domain, CC0, CC BY, or CC BY-SA releases, and retain the source page, creator, revision,
licence, and attribution obligations. No restricted or unresolved source enters the run.

## Supervision

The 1,600 food records use reviewed field-level partial supervision. Only food state, recorded
component names, measured component mass, measured total mass, and published calories/macros are
supervised. Nutrition5k fibre, ingredients, cooking method, uncertainty, and mass ranges are not
supervised. The 108 non-food records supervise only the exact non-food branch. The generated SFT
set contains 1,600 `portion_nutrition` and 108 `non_food` tasks.

## Leakage controls

All 2,085 acquired records have unique SHA-256 image checksums and unique manifest IDs. A 256-bit
16x16 dHash audit at Hamming distance 12 found no train/validation/calibration/test crossing after
removing nine Nutrition5k validation near-duplicate endpoints and one transformed Commons
duplicate. Nutrition5k grouping uses dish ID with one overhead image per dish; official test IDs
never enter training or teacher selection.

Frozen checksums are in `data/manifests/frozen_v0_1/principal_checksums.sha256`. The principal
train, validation, test, and calibration manifest checksums are respectively
`60088602be49b50cca22e0b7d6decbc33a5855dce0810ba9d4f4ceef97b9b102`,
`1f6c5f63f5cc585a58d8e33e48509830aa2be2fa95bed225ad74edc8fd27be74`,
`eec9e5f5f564dd9c59972d4a2f50d61e43ceb05812b987b948eaf1d32ae04c2a`, and
`9c0952ee9705d66efb9f3d04687d21ebb952f1466b07603b2d2d09211f06536c`.

