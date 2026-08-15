# FoodMini v0.2 Leakage Policy

Training, v0.2 validation, sealed production test, and legacy regression are separate layers. The
production test is unavailable to prompt, alias, taxonomy, target, sampling, and checkpoint decisions.

Before training, `scripts/audit_v02_leakage.py` must report `passed: true`. It rejects cross-split
stable example IDs, SHA-256 content, dish IDs, video IDs, source-image IDs, and dHash/pHash neighbors.
Every view or video frame from a measured dish remains in one split. Alias changes must be derived from
training/validation evidence or independent public taxonomy sources, never production-test errors.

Exact and perceptual hashes are evidence about image similarity, not proof of label equivalence. A
flagged pair requires removal or a documented grouping correction; the training command must not offer
an ignore-leakage flag.
