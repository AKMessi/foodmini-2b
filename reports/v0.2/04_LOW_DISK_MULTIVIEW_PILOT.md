# FoodMini v0.2 Low-Disk Multiview Pilot

Status: **PAUSED_AFTER_EXTENDED_PILOT**

Recommendation: **A) CONTINUE LOCALLY**, after operator review of this report.

## Safe pause

The single locked worker was stopped immediately after the atomic state journal advanced from 68 to
69 completed dishes. No materializer, curl, ffprobe, or ffmpeg child remains. The work directory is
empty, and the 69-row resumable journal is preserved at
`artifacts/v0.2/low_disk_multiview_state_v2.jsonl`.

- State journal SHA-256: `e13540efdf9f21f40d1d0607f01bfd6167f9ad3bfa8329abc60149e6c5fbd326`.
- Candidate audit SHA-256: `3fe142531b6e4790b12cd85b87f1109be38a090bb6b6eb07131319779a63fea7`.

No GPU, CUDA, model inference, training, generated labels, or paid service was used.

## Measured extended-pilot result

The first 25 dishes were deterministically spread across the frozen 1,600-dish training split. The
subsequent dishes followed the normal sorted resume order. All statistics below use only the 69
durable completed-dish rows; an interrupted next-dish transfer is not counted.

| Measurement | Result |
|---|---:|
| Completed dishes | 69 |
| Dishes with usable side-angle video | 67 |
| Source-missing dishes | 2 |
| Verified source bytes downloaded | 2,861,961,185 (2.665 GiB) |
| Candidate frames | 198 |
| Accepted frames | 198 |
| Rejected frames | 0 |
| Rejection rate | 0% |
| Rejection reasons | none |
| Mean accepted views/dish | 2.8696 |
| Median accepted views/dish | 3 |
| View distribution | 0: 2 dishes; 2: 3 dishes; 3: 64 dishes |
| Selected image bytes | 39,468,866 (0.0368 GiB) |
| Mean selected image bytes | 199,337.71 |
| Peak temporary footprint | 575,917,596 bytes (0.5364 GiB) |
| Active per-dish processing time | 1,650.11 seconds (27.50 minutes) |
| Full observation span | 3,889.49 seconds (64.82 minutes) |
| Active throughput | 2.5089 dishes/minute |
| Span throughput, including engineering pauses | 1.0644 dishes/minute |

The 575.9 MB peak came from one official high-bitrate outlier. It was processed and removed safely.
The normal pipeline retains only one source object at a time and checks available space before every
download.

## Current disk state

| Volume | Free bytes | Free GiB |
|---|---:|---:|
| `C:` | 13,892,980,736 | 12.9388 |
| `D:` | 13,199,568,896 | 12.2931 |

The measured rule reserves 6.0 GiB on `D:` for operational recovery, 0.5 GiB for Git/manifests, and
the measured 0.5364 GiB peak temporary footprint. This permits a 5.2934 GiB final selected-image
footprint. The projection is 0.8524 GiB, leaving a 4.4411 GiB margin beyond every reserve.

## Full-run projection - engineering estimate

Linear scaling from the 69 durable dishes gives:

| Projection for 1,600 dishes | Estimate |
|---|---:|
| Transient official-source transfer | 66,364,317,333 bytes (61.81 GiB) |
| Final selected images | 915,220,081 bytes (0.852 GiB) |
| Accepted measured food views | approximately 4,591 |
| Source-missing dishes | approximately 46 |
| Active uninterrupted processing | 38,263 seconds (10.63 hours) |
| Span-scaled duration including current engineering pauses | 25.05 hours |
| Projected `D:` free after retained-image growth | 12,323,817,681 bytes (11.477 GiB) |

The active projection is the relevant estimate for a resumed unattended run. The span projection is
reported separately and includes code diagnosis, commits, process restarts, and manual observation;
it should not be treated as steady-state throughput.

## Recommendation

**A) CONTINUE LOCALLY.**

- Storage is safe by a wide measured margin: projected final free space is 11.477 GiB, more than the
  6 GiB emergency reserve.
- Approximately 10.63 active hours is reasonable as an unattended overnight CPU/network job.
- Moving 61.81 GiB of source processing to a paid RunPod would consume the protected training budget
  and would still require data transfer and final-image preservation.
- The implemented direct-GCS, curl-resume, single-object, atomic-state pipeline already addresses
  the obvious safe throughput improvements.
- Range-only partial source reads or skipping official MD5 verification could reduce transfer, but
  would weaken the requested integrity guarantees and are not recommended.

The remaining dishes were not resumed after this analysis, in accordance with the operator request.
