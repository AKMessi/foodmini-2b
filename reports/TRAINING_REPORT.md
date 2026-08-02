# Principal Training Report

## Outcome

The principal experiment completed all 427 planned optimizer steps (one complete epoch) without a
budget or watchdog stop. It is a grounded gold-only QLoRA experiment, not a successful distilled
experiment: zero Food-R1 records passed the teacher quality filter, so no rejected or unreviewed
teacher output entered training.

Training used 1,708 records: 1,600 Nutrition5k portion/nutrition examples and 108 Wikimedia
Commons non-food negatives. Micro-batch size was one, gradient accumulation was four, peak learning
rate was `1.5e-4`, and the seed was 20260802. The run took 3,198.91 seconds including preprocessing and
final saves. The Trainer loop took 3,097.12 seconds at 0.138 optimizer steps/s. Recorded stage cost
was USD 0.636565.

## Adapter configuration

The pinned Qwen3.5-2B base was loaded in NF4 with double quantization and BF16 compute. The vision
encoder remained frozen. Rank-16, alpha-32, dropout-0.05 LoRA was applied to every discovered safe
language-model attention, gated-linear-attention, and MLP linear projection. Vision modules,
embeddings, and output heads were excluded. The complete 186-module list is preserved in
`artifacts/principal_v0_1/lora_targets.json` and the final training result. Trainable parameters were
16,819,200 of 1,380,124,480 loaded parameters (1.219%).

Peak allocated VRAM was 4,023.93 MiB and peak host RSS was 15,274.06 MiB. Checkpoints were resumable
and contained adapter, optimizer, scheduler, RNG, and Trainer state.

## Validation and selection

Assistant-target-only validation loss improved monotonically at the scheduled measurements:
0.30534 (step 100), 0.27939 (200), 0.26925 (300), 0.24597 (400), and 0.24370 (427).

Production-schema generation was compared separately on 24 frozen validation records for steps
300, 375, and 427. Step 300 was selected under the predeclared lexicographic rule: catastrophic
output rate 0.500 versus 0.542 for both later checkpoints; schema-valid rate 0.500 versus 0.458;
and food/non-food accuracy 1.000 versus 0.917 and 0.958. This deliberately rejects selection by
token loss alone. The selected adapter SHA-256 is
`679a5b80d5c953eb1d145e13a37ac8e3c3f989e9126603ba1601617cc89c7560`.

No gold-only finishing pass was run because the accepted teacher count was zero and the principal
run was already gold-only. Extra epochs were not justified by the experiment plan.
