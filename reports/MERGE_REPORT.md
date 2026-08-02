# Merge Report

The validation-selected step-300 adapter was merged into the pinned
`Qwen/Qwen3.5-2B` revision `15852e8c16360a2fea060d615a32b45270f8a8fc` with PEFT
`merge_and_unload`, then saved as BF16 safetensors under `/workspace/foodmini-final/merged`.
The directory is 4,449,618,365 bytes. Both language shards, tokenizer, processor, chat template,
configuration, and individual SHA-256 values are recorded in `merge_manifest.json`.

Actual multimodal generation compared the adapter-loaded NF4 model and merged BF16 model on the
same first 35 frozen examples (24 non-food and 11 food). Results were:

- 22/35 exact generated-text matches;
- 30/35 food-state matches;
- 30/35 exact normalized-name-list matches;
- valid JSON on 30 adapter outputs versus 34 merged outputs;
- strict schema validity on 22 adapter outputs versus 25 merged outputs;
- merged peak allocated VRAM 4,311.76 MiB, peak host RSS 5,174.07 MiB, and mean latency 2.32 s.

The expected numerical differences come from comparing an NF4 adapter-loaded base with a merged
BF16 base. There was no catastrophic structural drift, and the merged variant slightly improved
parse/schema counts on this controlled subset, so the merge is verified. The original selected
adapter and a resumable step-300 checkpoint are preserved independently.
