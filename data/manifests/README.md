# Dataset manifests

No dataset payload is part of Phase 0. Before any sample enters training, teacher labeling, validation, or evaluation, create a manifest that records:

- source URL, owner, version or revision, retrieval date, and checksum;
- the exact license text or agreement and a local evidence path;
- separate conclusions for access, training, commercial use, and redistribution;
- image-level rights when they differ from annotation or repository rights;
- whether labels are measured, human-grounded, database-derived, or model-generated;
- immutable train/validation/test assignment and grouping key;
- perceptual-hash and provenance-group deduplication results;
- whether the sample has ever been seen by Food-R1 or another teacher;
- raw teacher-output path and any subsequent normalization path.

Unknown is not permission. A dataset with uncertain image rights is quarantined until cleared. Official test splits and near-duplicates remain evaluation-only.

The canonical Phase 1 format is implemented by `src/foodmini/data/models.py`; use
`scripts/validate_manifest.py` and `scripts/audit_datasets.py` before any downstream use. The older
`manifest.example.json` is a Phase 0 shape guide, not evidence for a real dataset and not itself a
canonical training manifest.
