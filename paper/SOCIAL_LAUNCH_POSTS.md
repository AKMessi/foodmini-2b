# FoodMini-2B v2 — Final Social Launch Copy (Zero AI Slop)

> **Pro tip for X algorithm reach:** Attach `paper/launch_video/FoodMini-2B-v2-Launch.mp4` directly to Post 1 and keep external links in Reply 1 (or the final reply) so X doesn't suppress reach on the main video post.

---

## Option A: Single-Post Video Banger (Best for X Reach)

### Post 1 *(attach `FoodMini-2B-v2-Launch.mp4`)*
my v0.1 2B food model was embarrassing. 10.8% valid JSON, 188 kcal error, and it guessed "109g" literally 108 times in a row.

spent ~$10 on colab rebuilding the whole stack on Qwen3.5-2B instead of throwing more parameters at it.

FoodMini-2B v2 is live now — 1.3 GB Q4_K_M, Apache-2.0, runs in 0.35s on A100 / 0.61s on L4, 0 crashes across 768 untouched test images:

- 61.9 kcal DB calorie MAE (BF16) / 63.0 (Q5) / 64.2 (Q4) — beats Google's Nutrition5k CVPR'21 single-RGB baseline (~70.6 kcal) without the VLM predicting a single calorie
- 16.5g visible mass MAE (44% lower than per-food constant median baselines)
- 99.0% balanced acc on 300 hard non-food negatives (menus, receipts, empty plates, pet food)
- 90.4% empirical 90% split conformal coverage

the trick wasn't a bigger model. stop asking a 2B VLM to memorize USDA tables. let the VLM output visible items + log mass buckets, and let a deterministic 13.5k-entry USDA linker + conformal layer do the math.

weights, paper (with DOI), and code below.

### Reply 1 *(links + honest caveat)*
everything is open (Apache-2.0, 100% commercial-clean data — no scraped non-commercial sets):

GGUFs (Q4_K_M, Q5_K_M, Q8_0, BF16 + mmproj + imatrix):
https://huggingface.co/AKMESSI/FoodMini-2B-v2-GGUF

paper on alphaXiv (DOI: 10.83249/pydw-1j71):
https://www.alphaxiv.org/abs/2612.foodmini

code + reproducible colab notebooks:
https://github.com/AKMessi/foodmini-2b

one honest caveat: this is trained/benchmarked on Nutrition5k cafeteria dishes and is obviously not a medical device. also we tested passing a scalar LiDAR plate volume in text and it did basically nothing (34.65g vs 34.67g plate MAE) — left that negative result right in the paper.

---

## Option B: Viralmaxxed 6-Post Humanized Thread (Best Overall for X)

### 1/6 *(attach `FoodMini-2B-v2-Launch.mp4`)*
every "snap a photo to count calories" app either sends your lunch to a giant cloud API or confidently logs an empty table as 450 kcal.

so I tried training a tiny 2B model to run offline on a phone.

v0.1 was a disaster. 10.8% valid JSON, 188 kcal off, and it literally guessed "109g" 108 times in a row.

spent ~$10 on Colab rebuilding the whole thing on Qwen3.5-2B.

FoodMini-2B v2 is live — 1.3 GB, Apache-2.0, runs in 0.35s, and just beat Google's original Nutrition5k RGB paper (61.9 vs ~70.6 kcal error) without the model predicting a single calorie.

here's the whole story (including a bug that made me lose my mind):

### 2/6 *(attach `paper/figures/fig1_accuracy_progression.png`)*
first realization: asking a 2B model to output calories directly is just asking it to lie.

it has 2 billion parameters. why waste them memorizing USDA tables?

so I split the job in two:
- the 2B model ONLY looks at the plate, lists visible foods, picks a rough size bucket ("61-120g"), and refines the grams
- boring deterministic code looks up the exact food in 13,545 official USDA records and adds honest 90% error bars

no hidden oil hallucinations (literally 0.0% across 768 test images). every calorie traces back to a real USDA ID.

### 3/6
the bug that nearly broke my brain:

after connecting the full 13,545-food USDA database, calorie error was STILL terrible (145 kcal). half the plate was showing up as 0 kcal.

chicken? 0 kcal. eggs? 0 kcal. strawberries? 0 kcal.

turns out my parser checked `if "raw" in name` and `if "cooked" in name`.

"raw" is a substring of "stRAWberries, canned".
"cooked" is a substring of "unCOOKED rice".

so canned strawberries got tagged raw, conflicted with fresh strawberries, and returned null.

fixing 4 bugs like that jumped USDA coverage from 27% -> 99.5% and cut error 3x for $0 in compute.

### 4/6 *(attach `paper/figures/fig2_calibration_and_buckets.png`)*
to kill the "guess 109g for everything" collapse, three things actually mattered:

1. stopped freezing vision — trained full BF16 LoRA on the language layers + vision projector + top 4 ViT blocks
2. weighted loss 2.5x on numbers and size buckets so JSON brackets didn't drown out portion grams
3. ran 400 steps of GRPO RL where the reward literally calls the live USDA database on every rollout

result on 768 completely untouched photos (468 meals + 300 hard non-food traps like menus, receipts, laptops, pet food):
- 16.5g average portion error (44% better than guessing each food's median weight)
- 99.0% food vs non-food accuracy (0 false positives on menus & receipts)
- 90.4% empirical 90% conformal coverage

### 5/6
two things that surprised me:

good surprise: calibrating 4-bit GGUF with a tiny domain imatrix fixed Qwen3.5 quantization completely. the 1.3 GB Q4 model ran 768 images straight with 0 crashes, matched BF16 on 99.6% of plates, ran 7.6x faster (0.35s), and actually beat BF16 on exact food recall.

honest flop: I thought passing an iPhone LiDAR / RealSense dish volume number in the prompt would crush portion error. it did basically nothing (34.65g vs 34.67g). one whole-plate number can't tell the model which pile is chicken vs flat spinach. left that negative result right in the paper.

(also my favorite eval moment: the model predicted `beef: 118g` on a `steak: 118g` plate — exact to the single gram — and strict string-matching scored it 0%.)

### 6/6
total compute for the entire project (SFT + two GRPO runs + quantization + evals): ~$10 on Colab.

100% open weights, commercial-clean data (no sketchy scrapes), Apache-2.0, and clearly not a medical device.

weights (1.3 GB Q4_K_M, Q5_K_M, Q8_0, BF16 + mmproj):
https://huggingface.co/AKMESSI/FoodMini-2B-v2-GGUF

7-page paper on alphaXiv (DOI: 10.83249/pydw-1j71):
https://www.alphaxiv.org/abs/2612.foodmini

code + reproducible Colab notebooks:
https://github.com/AKMessi/foodmini-2b

go break it on your messiest dinner photos and reply with the worst fails — global & Indian food benchmarks are next.

---

## Option C: Viralmaxxed Humanized LinkedIn Post *(attach `FoodMini-2B-v2-Launch.mp4` — under 3,000 chars, plain text ready to paste!)*

Every "snap a photo to count calories" app either sends your meal photos to a huge cloud API, or confidently logs an empty table as a 450 kcal lunch.

I tried building a tiny 2B model to run completely offline on a phone.

My v0.1 prototype was brutally bad — 10.8% valid JSON, 188 kcal average error, and it collapsed onto guessing "109g" literally 108 times in a row.

Instead of scaling up, I spent ~$10 on Google Colab rebuilding the whole stack from scratch on Qwen3.5-2B. Today I'm open-sourcing FoodMini-2B v2 (1.3 GB 4-bit GGUF, Apache-2.0, paper + DOI).

The core fix: stop asking a 2B model to memorize nutrition tables.
- The 2B VLM only rejects non-food images, lists visible foods, picks a log-spaced size bucket ("61-120g"), and refines integer grams.
- Deterministic code links each item to 13,545 official public-domain USDA records (exact fdc_id provenance) and adds 90% split conformal mass intervals.

Favorite debugging bug along the way:
Half of every plate was still returning 0 kcal (chicken, eggs, strawberries, rice) because naive substring checks tagged "Strawberries, canned" as "raw" ("raw" inside "stRAWberries") and "Rice, uncooked" as "cooked". Fixing 4 bugs like that jumped USDA coverage from 27% to 99.5% and cut error 3x for $0 in compute.

What fixed portion accuracy & quantization:
- Full BF16 LoRA (no NF4) on language layers + vision projector (visual.merger) + top-4 ViT blocks
- 2.5x loss weighting on mass buckets and integer grams
- 400-step GRPO/DAPO RL with a live USDA calorie reward
- Domain imatrix quantization to fix Qwen3.5 Gated-DeltaNet drift

Results on 768 untouched test images (468 Nutrition5k dishes + 300 real-world hard negatives):
- 61.9 kcal DB calorie MAE on BF16 / 63.0 on Q5_K_M / 64.2 on 1.3 GB Q4_K_M (beats Nutrition5k CVPR'21 RGB ~70.6 kcal without the VLM predicting a single calorie)
- 16.5g visible mass MAE (44% lower than per-food median baselines; mode collapse cured)
- 99.0% balanced acc on 300 hard negatives (0% FPs on menus & receipts)
- 90.4% empirical 90% conformal coverage
- 0 crashes across 768 images on llama-server (0.35s mean / 0.68s p95 A100; 99.6% BF16-Q4 parity)

Honest negative result in the paper: passing a scalar LiDAR plate volume in text did basically nothing (34.65g vs 34.67g plate MAE) — real 3D lift needs per-component depth fusion.

100% commercial-clean data, ~$10 total compute, not a medical device. Next up: Indian & global food benchmarks.

Paper (alphaXiv, DOI 10.83249/pydw-1j71): https://www.alphaxiv.org/abs/2612.foodmini
Weights (GGUF): https://huggingface.co/AKMESSI/FoodMini-2B-v2-GGUF
Code & Colab notebooks: https://github.com/AKMessi/foodmini-2b
