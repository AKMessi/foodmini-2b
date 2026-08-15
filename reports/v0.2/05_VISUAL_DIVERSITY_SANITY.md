# FoodMini v0.2 Multiview Visual-Diversity Sanity Check

Status: **PASS**

The low-disk worker remained stopped throughout this check. No source object was downloaded and no
durable materialization state was changed.

## Selection

The sample is deterministic and representative of the 69 completed pilot dishes: all three
two-view dishes were included, then 12 three-view dishes were selected at evenly spaced positions
after sorting eligible dishes by downloaded source bytes and dish ID. This covers source objects
from 6.8 MiB through the 586.4 MiB outlier.

The 15 inspected groups were:

`dish_1556572657`, `dish_1556575083`, `dish_1557853154`, `dish_1557861795`,
`dish_1558026714`, `dish_1558028142`, `dish_1558031019`, `dish_1558031566`,
`dish_1558629818`, `dish_1558641007`, `dish_1558723866`, `dish_1561739719`,
`dish_1563305883`, `dish_1565724620`, and `dish_1568666303`.

## Measured result

| Measurement | Result |
|---|---:|
| Dish groups visually inspected | 15 |
| Retained views visually inspected | 42 |
| Within-dish pairs inspected | 39 |
| Clearly distinct view groups | 15 |
| Suspicious near-duplicate pairs | 0 |
| Minimum dHash distance | 17 |
| Minimum pHash distance | 14 |
| Minimum normalized pixel MAD | 0.126888 |
| Pairs at/below dHash rejection threshold (5) | 0 |
| Pairs at/below pHash rejection threshold (5) | 0 |

Three temporary five-dish contact sheets were rendered under
`data/derived/multiview_sanity/`. They are reproducible inspection aids and remain Git-ignored.
The machine-readable result is
`artifacts/v0.2/visual_diversity_sanity.json`.

## Visual assessment

Every retained group showed a meaningful camera/viewpoint change. Changes included different
camera stations, plate rotation, perspective, crop, and visible component geometry. The closest
pHash/MAD pair, `dish_1558723866` camera B versus camera D, still changes camera, plate pose, food
placement in frame, and perspective; it is not a neighboring-frame duplicate. The closest dHash
pair, `dish_1558641007` camera B versus camera D, is likewise a clear alternate view.

The zero pilot rejections are therefore explained by selecting sparse frames from distinct source
camera segments, not by a visibly ineffective filter.

## Decision

**Current deterministic sampling is acceptable.** No duplicate or quality threshold adjustment is
justified by this check. The existing dHash and pHash Hamming-distance thresholds of 5 are retained;
raising them solely because the pilot had zero rejections would risk deleting legitimate alternate
views without evidence.

Per the operator gate, the resumable sequential materializer may continue from its existing 69-dish
state.
