# Mobile GGUF Conversion Report

## Selected artifacts

No repair training occurred, so the final model is the original validation-selected step-300
FoodMini adapter merged into pinned `Qwen/Qwen3.5-2B` revision
`15852e8c16360a2fea060d615a32b45270f8a8fc`. A fresh merge achieved 100% binary agreement with the
adapter. The source BF16 GGUF then achieved 100% diagnostic binary accuracy and passed the compact
contract, proving that the existing conversion contains the selected model correctly.

To minimize paid compute and avoid an unnecessary byte-for-byte reconversion, the already
checksum-verified BF16, Q4_K_M, and F16 projector were promoted under mobile release names. Their
source conversion used exact llama.cpp commit
`272700b360944e40816a7ea13da8cd723119000a` and these commands:

```bash
python convert_hf_to_gguf.py MERGED_DIR \
  --outfile FoodMini-2B-Mobile-BF16.gguf \
  --outtype bf16 --no-mtp

python convert_hf_to_gguf.py MERGED_DIR \
  --outfile FoodMini-2B-Mobile-mmproj-F16.gguf \
  --outtype f16 --mmproj

llama-quantize \
  FoodMini-2B-Mobile-BF16.gguf \
  FoodMini-2B-Mobile-Q4_K_M.gguf \
  Q4_K_M
```

`--no-mtp` is required: the default conversion previously wrote an invalid extra-block MTP layout
for this 24-layer checkpoint. No requantization and no importance matrix were used.

## Final files

| File | Bytes | SHA-256 |
|---|---:|---|
| `FoodMini-2B-Mobile-Q4_K_M.gguf` | 1,274,396,032 | `31a60320ec1352b88733e7209fc0d1b14608a95771b94eeee60891b1ed5685d4` |
| `FoodMini-2B-Mobile-mmproj-F16.gguf` | 668,226,624 | `cfb43987c1621bfeb184160d7f61f08eb63a362d9e9e691f1e27bdf4fae62e89` |
| diagnostic `FoodMini-2B-Mobile-BF16.gguf` | 3,775,708,544 | `0a43d57f8898f03bdb26a3fec70bfec6261c76b703354f074f75284230265505` |

Q4 lost 4.63 percentage points of component F1 versus BF16 on the diagnostic set and lost zero
food-acceptance points. This is below the strict >5-point Q5 fallback condition, so no Q5, Q6, or Q8
artifact was created for this release.
