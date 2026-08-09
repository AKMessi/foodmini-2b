---
base_model: Qwen/Qwen3.5-2B
pipeline_tag: image-text-to-text
tags:
- gguf
- llama.cpp
- multimodal
- food
---

# FoodMini-2B Mobile GGUF

FoodMini is a narrow multimodal model for a user-corrected mobile meal prototype. It detects
whether an image primarily contains food or drink, names visible food components, and estimates a
whole-gram mass for each. Nutrition lookup and all calorie, macro, and fibre arithmetic belong in
deterministic application code outside the model.

- Base: `Qwen/Qwen3.5-2B`, revision
  `15852e8c16360a2fea060d615a32b45270f8a8fc`
- Selected FoodMini checkpoint: v0.1 step 300
- Deployment runtime: llama.cpp only
- Intended platforms: iPhone/iOS, Android, and desktop reference inference
- Exact llama.cpp commit: `272700b360944e40816a7ea13da8cd723119000a`
- Primary artifact: `FoodMini-2B-Mobile-Q4_K_M.gguf`
- Mandatory projector: `FoodMini-2B-Mobile-mmproj-F16.gguf`
- MLX is not used

## Output contract

```json
{
  "type": "object",
  "properties": {
    "is_food": {"type": "boolean"},
    "foods": {
      "type": "array",
      "maxItems": 8,
      "items": {
        "type": "object",
        "properties": {
          "name": {"type": "string", "minLength": 1, "maxLength": 100},
          "mass_g": {"type": "integer", "minimum": 1, "maximum": 3000}
        },
        "required": ["name", "mass_g"],
        "additionalProperties": false
      }
    }
  },
  "required": ["is_food", "foods"],
  "additionalProperties": false
}
```

Semantic invariants are `is_food=false => foods=[]` and `is_food=true => foods` contains at least
one item. Apply the included JSON schema as a llama.cpp grammar. Use the included canonical prompt,
temperature 0, top-k 1, seed 42, 128 maximum generated tokens, parallel 1, one image per request,
prompt cache disabled, and `enable_thinking=false`.

See `LLAMACPP_RUNTIME.md` for the exact tested build, server command, and image request format. The
conversion used BF16 `--no-mtp`, then direct Q4_K_M quantization without requantization or an
importance matrix.

## Frozen 100-image Q4 result

| Metric | Result |
|---|---:|
| JSON validity with grammar | 100% |
| Compact schema validity | 100% |
| Semantic validity | 100% |
| Catastrophic output | 0% |
| Food acceptance | 100% |
| Non-food rejection | 100% |
| Food/non-food accuracy | 100% |
| Component precision / recall / F1 | 59.92% / 31.88% / 41.62% |
| Matched-component mass MAE | 40.84 g |
| Matched-component mass MAPE | 552.05% |
| llama.cpp crashes | 0/100 |
| Mean / p95 desktop latency | 0.469 s / 0.830 s |

The high MAPE reflects difficult very-small-mass components; MAE is scored only for components with
an exact normalized-name match and has 154 scored components. Read `EVALUATION_REPORT.md` and
`MODEL_LIMITATIONS.md` before use.

## Intended integration

```text
image -> llama.cpp FoodMini -> compact JSON -> semantic validation
      -> name normalization -> local nutrition database
      -> deterministic nutrition arithmetic -> user correction -> meal record
```

Single-image portion estimation is uncertain and user correction is expected. This release is not
medical advice, nutrition ground truth, or an autonomous nutrition model. No Indian-food
specialization is claimed. Zero Food-R1 teacher samples entered v0.1 training, so this release does
not claim Food-R1 distillation.
