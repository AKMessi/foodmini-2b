# FoodMini v0.2 Data Plan

The frozen starting composition is grounded Nutrition5k measured-mass records plus screened Commons
non-food records. `data/training/v02_train.jsonl` is generated deterministically from the v0.1 frozen
training manifest; recognition-only sources can be added only after their licences are approved.

`configs/v02_data.yaml` keeps task sampling configurable. Family weights start at 1.0. Mixed plates
receive a modest 1.25 boost and measured small components 1.2 because omissions and tiny sides are
known product weaknesses. Indian recognition remains 1.0—not because the need is low, but because no
audited Indian image dataset is currently cleared for production-capable training. These are reasoned
defaults and future operator overrides, not tuned optima.

Nutrition5k multiview expansion must stay at 2–4 non-near-duplicate frames per dish, preserve measured
labels unchanged, and split exclusively at dish group level. It must not multiply redundant adjacent
video frames until effective diversity collapses. Recognition-only examples serialize names and no
grams. Non-food examples serialize only the compact non-food contract.

The sealed production manifest is intentionally empty until real, legitimately annotated examples
are collected. Its target is approximately 1,500–2,000 images across the coverage tags defined by the
benchmark schema; zero is the measured prepared count today, not an implied benchmark achievement.

The initial checkpoint-selection validation manifest contains 52 real, non-leaking records: 50
measured Nutrition5k calibration dishes and two screened Commons non-food examples not present in
training or either legacy regression manifest. This small seed validates the harness and enables an
initial run, but it does not satisfy the future real-world benchmark coverage target.
