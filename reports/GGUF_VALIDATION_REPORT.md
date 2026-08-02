# GGUF Validation Report

## Actual image inference

Every released language GGUF was loaded with the F16 projector at pinned llama.cpp commit
`272700b360944e40816a7ea13da8cd723119000a`. Each processed the same 10 real Nutrition5k food images
and five Commons non-food images through CUDA `llama-mtmd-cli`, the embedded Qwen chat template,
1,024 visual tokens, temperature zero, seed 42, and at most 256 generated tokens. All 60 processes
returned exit code zero. Per-example raw output, parsed output, schema errors, catastrophe reasons,
latency, GPU memory, host memory, and image SHA-256 are preserved.

| Variant | Valid JSON | Schema valid | Food/non-food accuracy | Catastrophic | Mean latency | Peak GPU | Peak child RAM |
|---|---:|---:|---:|---:|---:|---:|---:|
| BF16 | 100% | 33.33% | 33.33% | 66.67% | 4.52 s | 5,532 MiB | 3,909.50 MiB |
| Q8_0 | 100% | 33.33% | 33.33% | 66.67% | 3.51 s | 3,840 MiB | 2,227.63 MiB |
| Q5_K_M | 100% | 33.33% | 33.33% | 66.67% | 3.78 s | 3,268 MiB | 1,654.66 MiB |
| Q4_K_M | 100% | 33.33% | 33.33% | 66.67% | 3.07 s | 3,138 MiB | 1,524.08 MiB |

Multimodal runtime support is therefore verified, but food acceptance quality is poor: all four
GGUF variants rejected the 10-food subset as non-food. The merged Transformers reference was 86.67%
correct on food state on the same 15 examples; Q4 matched its food state only 6/15 times and exact
prediction only 5/15. This material regression means the GGUFs are compatibility/research artifacts,
not validated replacements for the merged reference in a food application.

Q4 and Q5 had identical aggregate metrics, all 15 name lists matched, all 15 food states matched,
and 6/15 full prediction objects matched. No quality benefit for Q5 was measurable on this small
subset. Q4 was 136,724,480 bytes smaller and faster on this RTX 4090 test, so it remains the primary
size candidate; that is not an iPhone performance claim.

## Reproduction commands

The validated CLI shape is:

```bash
/path/to/llama-mtmd-cli \
  -m /workspace/foodmini-final/gguf/FoodMini-2B-Q4_K_M.gguf \
  --mmproj /workspace/foodmini-final/gguf/FoodMini-2B-mmproj-F16.gguf \
  --image /absolute/path/to/image.jpg \
  --prompt 'Analyze only visible evidence. Return one compact JSON object matching the FoodMini food-analysis schema.' \
  --gpu-layers 99 --ctx-size 4096 \
  --image-min-tokens 1024 --image-max-tokens 1024 \
  --predict 256 --temperature 0 --seed 42
```

An exact llama-server launch command for the same files is:

```bash
/path/to/llama-server \
  -m /workspace/foodmini-final/gguf/FoodMini-2B-Q4_K_M.gguf \
  --mmproj /workspace/foodmini-final/gguf/FoodMini-2B-mmproj-F16.gguf \
  --host 127.0.0.1 --port 8080 --ctx-size 4096 --gpu-layers 99 --jinja
```

`llama-mtmd-cli` image inference is tested. The server launch shape follows official libmtmd
documentation but was not separately server-benchmarked after the corrected conversion. Earlier
Food-R1 grammar/server failures are unrelated teacher-runtime records and are not evidence that this
release server path passed.
