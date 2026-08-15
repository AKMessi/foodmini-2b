# FoodMini v0.2 Low-Disk Multiview Pilot

Status: **PASS_SAFE_FOR_FULL_RUN**

## Measured pilot result

The pilot processed 25 deterministically and evenly spaced dish IDs from the frozen 1,600-dish
Nutrition5k training split. It selected at most three evenly distributed camera objects per dish and
one deterministic frame index per selected raw H.264 stream.

| Measurement | Result |
|---|---:|
| Processed dishes | 25 |
| Dishes with usable side-angle video | 24 |
| Source-missing dishes | 1 |
| Source bytes downloaded | 489,669,526 |
| Largest source object | 43,068,616 bytes |
| Peak temporary footprint | 43,252,490 bytes |
| Candidate frames | 69 |
| Accepted frames | 69 |
| Rejected frames | 0 |
| Rejection rate | 0% |
| Mean accepted views/dish | 2.76 |
| Median accepted views/dish | 3 |
| View distribution | 0: 1 dish; 2: 3 dishes; 3: 21 dishes |
| Selected image bytes | 12,274,117 |
| Mean selected image bytes | 177,885.75 |
| Mean final bytes/processed dish | 490,964.68 |
| Measured processing time | 388.41 seconds |
| Mean time/dish | 15.54 seconds |

All 69 materialized candidates passed the image-quality and within-dish duplicate gates. The lower
two-view cases reflect source-camera availability. No mass, component, or nutrition value was
created or inferred.

## Quality and integrity gates

- Images must be at least 224 pixels in both dimensions.
- Mean luma at or below 5 is near-black; at or above 250 is near-white.
- Luma standard deviation must be at least 8.
- Laplacian variance must be at least 18.
- Exact SHA-256 duplicates are rejected.
- Within-dish dHash or pHash distance at or below 5 is rejected as a near duplicate.
- Raw source-object MD5 is checked against official GCS metadata.
- Frame selection uses counted raw-H.264 frame indices because the streams have no seekable
  timestamps. Timestamp metadata is derived from the selected index and measured frame rate.
- Selected images and per-dish JSONL state are replaced atomically.
- Only one source object is retained temporarily, then deleted immediately after its frame is
  finalized.

## Measured disk safety rule

The pilot began with 12.344 GiB free on `D:` and ended with 12.325 GiB free after retaining selected
images. `C:` remained at 14.813 GiB free and is not used for dataset materialization.

The full-run rule reserves 6.0 GiB free on `D:` for operational recovery, 0.5 GiB for Git,
manifests, and reports, and the measured 0.0403 GiB peak temporary object footprint. This permits a
maximum final selected-data footprint of 5.804 GiB. The projected selected-image footprint is only
0.732 GiB, leaving a projected 5.072 GiB margin beyond all stated reserves.

The pipeline checks this reserve before every source-object download and stops rather than weakening
image quality if the reserve cannot be maintained.

## Full-run projection - engineering estimate

Linear projection from the 25-dish pilot to 1,600 dishes gives:

| Projection | Estimate |
|---|---:|
| Transient network transfer | 31,338,849,664 bytes (29.19 GiB) |
| Final selected images | 785,543,488 bytes (0.732 GiB) |
| Accepted measured food views | approximately 4,416 |
| Dishes without video | approximately 64 |
| Wall time | approximately 24,858 seconds (6.91 hours) |

These are estimates, not achieved full-dataset counts. The pilot is spread across sorted dish IDs but
is still a sample; final counts are determined only by the complete source traversal.

## Pilot decision

The selected output safely fits the measured disk envelope. The automatic gate therefore authorizes
continuing the same sequential pipeline through all 1,600 frozen training dishes without downloading
the full Nutrition5k archive or using GPU compute.
