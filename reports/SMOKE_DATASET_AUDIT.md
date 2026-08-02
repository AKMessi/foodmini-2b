# Smoke dataset audit

Audit date: 2026-08-02. This is a 20-image technical smoke set, not a representative benchmark.
Every checked-in file was visually reviewed, hashed, and traced to an official source page. The
manifest audit currently reports zero critical findings, zero warnings, zero exact duplicates, and
zero perceptual duplicates at dHash distance 5.

## Composition

| ID range | Content | Grounding | Source and licence |
|---|---|---|---|
| `food-001`–`food-003` | Three overhead mixed meals with measured components | Official Nutrition5k ingredient masses and calories/macros; fibre is unavailable and remains null | Official Nutrition5k release, CC BY 4.0, Git revision `c1f80d7227568cd2e3e8dd6ea214f6b08d5cccf1` |
| `food-004` | Indian thali / mixed plate | Identity and visible-component labels only | Wikimedia Commons, Vyacheslav Argenberg, CC BY 4.0 |
| `food-005` | Masala dosa | Identity only | Wikimedia Commons, SarKaLay, CC0 1.0 |
| `food-006` | Chapati | Identity only | Wikimedia Commons, safaritravelplus, CC0 1.0 |
| `food-007` | Biryani rice | Identity only | Wikimedia Commons, Wide Awake!, CC BY 4.0 |
| `food-008` | Idli and sambar | Identity only | Wikimedia Commons, PrasanthR, CC0 1.0 |
| `food-009` | Gulab jamun | Identity only | Wikimedia Commons, Premnath Thirumalaisamy, CC BY 2.0 |
| `food-010` | Chai latte | Identity only | Wikimedia Commons, Andy Li, CC0 1.0 |
| `food-011` | Pizza, oblique composition | Identity only | Wikimedia Commons, Ludo Games-T, CC BY 4.0 |
| `food-012` | Pasta pomodoro | Identity and visibly supported ingredients only | Wikimedia Commons, Redpanda1302, CC0 1.0 |
| `nonfood-001`–`nonfood-008` | Cat, road scene, building, beach, laptop keyboard, flower garden, race car, wall clock | Human-verified non-food labels | Wikimedia Commons; four CC0 1.0 and four CC BY 4.0 |

The food set has six clearly Indian examples plus a chai beverage, at least three measured examples,
multiple mixed plates, rice,
flatbread, dessert, beverage, overhead and oblique views, close-ups, and cluttered compositions. The
non-food negatives span animals, transport, architecture, landscape, electronics, plants, and a
household object.

## Licence summary

- 10 images: CC BY 4.0, attribution and source link retained.
- 1 image: CC BY 2.0, attribution and source link retained.
- 9 images: CC0 1.0, creator and source retained for provenance even when attribution is not required.

Nutrition5k's official repository supplies the CC BY 4.0 declaration and the source revision. Each
Commons record includes the exact file-description page and page revision. The checked-in images are
small smoke copies, not a redistribution of either full dataset.

## Label boundary and reviewed training contract

The three Nutrition5k records preserve source component masses and source calories/macros. Nutrition5k
does not provide fibre, so fibre is null rather than zero. The nine recognition-only foods preserve
food identities but deliberately contain no mass or nutrition labels. A visually plausible guess is
not ground truth.

Phase 2B therefore creates `data/training/smoke_20.jsonl` under the reviewed field-level partial-
supervision policy: three measured `portion_nutrition` targets, nine identity-only
`food_recognition` targets, and eight exact `non_food` targets. Training schemas are intentionally
separate from the unchanged production inference schema. Fibre, arbitrary mass ranges, unlabelled
ingredients, unlabelled cooking methods, and recognition-only nutrition are explicitly unsupervised
and absent from assistant targets.

This set is cleared for this research smoke under the listed licences. It is not evidence that any
larger source dataset, derived dataset, or future training corpus is commercially cleared.
