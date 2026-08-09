# Binary Inference Parity

## Result

The selected adapter, fresh merge, existing BF16 GGUF, and both pinned llama.cpp multimodal entry
points correctly classified all 40 frozen diagnostic images. The base model also scored 40/40 on
this deliberately obvious binary control. There were no invalid decisions, request failures, or
image-ingestion failures.

| Runtime | Food accepted | Non-food rejected | Accuracy | Errors |
|---|---:|---:|---:|---:|
| Base Qwen3.5-2B Transformers | 30/30 | 10/10 | 100% | 0 |
| FoodMini adapter Transformers | 30/30 | 10/10 | 100% | 0 |
| Fresh merged FoodMini Transformers | 30/30 | 10/10 | 100% | 0 |
| Existing FoodMini BF16 GGUF, `llama-mtmd-cli` | 30/30 | 10/10 | 100% | 0 |
| Existing FoodMini BF16 GGUF, `llama-server` | 30/30 | 10/10 | 100% | 0 |

This is **CASE A**: adapter, merge, and BF16 GGUF all recognize food. Weight repair is not indicated.

## Recovered inference contract

- llama.cpp commit: `272700b360944e40816a7ea13da8cd723119000a`
- one image per request, parallel 1, temperature 0, seed 42, prompt cache disabled
- image is the first content item in the user turn
- dynamic projector token sizing; a 640x480 control image produced 300 image embeddings
- `llama-server` uses embedded Jinja with `chat_template_kwargs={"enable_thinking":false}`
- `llama-mtmd-cli` uses its working built-in non-Jinja template path

The old validation combined a large unsupervised production contract into the user message and
forced 1,024 visual tokens. A controlled test shows that 1,024 tokens alone still recognizes an
obvious food image, so it is not independently sufficient to explain the old rejection. The
decisive repair is replacing the mismatched production prompt/schema and using a canonical server
chat contract. The earlier BF16 failure was therefore an inference-contract evaluation failure,
not quantization damage.

Raw predictions are preserved under `artifacts/salvage/binary_*.jsonl`; exact rendered-message
records are under `artifacts/salvage/rendered_prompts/`.
