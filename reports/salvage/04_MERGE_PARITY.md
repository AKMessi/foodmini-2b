# Fresh Merge Parity

The pinned `Qwen/Qwen3.5-2B` revision
`15852e8c16360a2fea060d615a32b45270f8a8fc` was freshly loaded in BF16, paired with the selected
step-300 adapter, merged with PEFT `merge_and_unload`, and saved with the processor and tokenizer.

On the frozen 40-image binary diagnostic set:

- adapter-loaded Transformers decisions: 40/40 correct;
- freshly merged Transformers decisions: 40/40 correct;
- adapter versus merged agreement: 40/40 (100%);
- generation errors: zero.

The required >=99% merge gate passes. No missing vision configuration, processor metadata, chat
template, tokenizer, or generation configuration was observed. The merged checkpoint is preserved
at `artifacts/salvage/merged`; the selected adapter SHA-256 is
`679a5b80d5c953eb1d145e13a37ac8e3c3f989e9126603ba1601617cc89c7560`.
