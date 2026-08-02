# GGUF Conversion Report

## Compatibility audit

The audited upstream is official llama.cpp commit
`272700b360944e40816a7ea13da8cd723119000a`. Its converter maps the exact
`Qwen3_5ForConditionalGeneration` language architecture and Qwen3.5 vision projector, and libmtmd
supports local language GGUF plus `--mmproj` image ingestion. CUDA was built for the RTX 4090's
SM89 target; a CPU build was also retained for conversion/quantization.

The first default language conversion completed but wrote `block_count=25` for a merged model with
24 language layers and no MTP tensors. Actual loading failed at missing tensor
`blk.24.attn_norm.weight` and then segfaulted. This is the same off-by-one MTP-metadata family as
upstream llama.cpp issue #24737. Logs preserve the original file hashes, missing-tensor trace, and
SIGSEGV. A distinct conversion using the converter's official `--no-mtp` flag produced 320 tensors,
loaded correctly, and replaced the invalid files. The invalid binaries were removed after their
logs/hashes were preserved because the network volume quota could not retain two full release sets.

Reproducible commands from the pinned checkout:

```bash
python convert_hf_to_gguf.py /workspace/foodmini-final/merged \
  --outfile /workspace/foodmini-final/gguf/FoodMini-2B-BF16.gguf \
  --outtype bf16 --no-mtp

python convert_hf_to_gguf.py /workspace/foodmini-final/merged \
  --outfile /workspace/foodmini-final/gguf/FoodMini-2B-mmproj-F16.gguf \
  --outtype f16 --mmproj

build-cpu/bin/llama-quantize FoodMini-2B-BF16.gguf FoodMini-2B-Q8_0.gguf Q8_0
build-cpu/bin/llama-quantize FoodMini-2B-BF16.gguf FoodMini-2B-Q5_K_M.gguf Q5_K_M
build-cpu/bin/llama-quantize FoodMini-2B-BF16.gguf FoodMini-2B-Q4_K_M.gguf Q4_K_M
```

No requantization or importance matrix was used; the supported K-quant route did not accept an
image-domain importance matrix. Projector Q8_0 was attempted once and rejected by the quantizer with
`unsupported model architecture: 'clip'`; only the working F16 projector is released.

## Release files

| File | Bytes | SHA-256 |
|---|---:|---|
| FoodMini-2B-BF16.gguf | 3,775,708,544 | `0a43d57f8898f03bdb26a3fec70bfec6261c76b703354f074f75284230265505` |
| FoodMini-2B-Q8_0.gguf | 2,012,011,904 | `6d1bc089953edb6b2c62bf57adbc2e653679eeb897a05139b73e22612518679d` |
| FoodMini-2B-Q5_K_M.gguf | 1,411,120,512 | `85e0f9e0fa20567263afba4bafa7c14538685de03574cc8f1f47f75c52868796` |
| FoodMini-2B-Q4_K_M.gguf | 1,274,396,032 | `31a60320ec1352b88733e7209fc0d1b14608a95771b94eeee60891b1ed5685d4` |
| FoodMini-2B-mmproj-F16.gguf | 668,226,624 | `cfb43987c1621bfeb184160d7f61f08eb63a362d9e9e691f1e27bdf4fae62e89` |

All files are under `/workspace/foodmini-final/gguf/`. No Q8 projector was produced. The official
multimodal documentation is https://github.com/ggml-org/llama.cpp/blob/master/docs/multimodal.md.
