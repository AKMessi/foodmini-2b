# FoodMini mobile salvage — Phase 2 source verification

## Outcome

All required source artifacts and the pinned base model were downloaded into `HF_HOME` and verified.
The source repository remained unchanged. Q8 and Q5 were intentionally not downloaded.

## Source repository

Private repository: `AKMESSI/FoodMini-2B-GGUF`  
Observed revision: `498ad0719dda91a1874b456a4368c84e10a6330d`

| Artifact | Bytes | SHA-256 | Result |
|---|---:|---|---|
| `adapter/adapter_model.safetensors` | 67,332,688 | `679a5b80d5c953eb1d145e13a37ac8e3c3f989e9126603ba1601617cc89c7560` | exact |
| `gguf/FoodMini-2B-BF16.gguf` | 3,775,708,544 | `0a43d57f8898f03bdb26a3fec70bfec6261c76b703354f074f75284230265505` | exact |
| `gguf/FoodMini-2B-Q4_K_M.gguf` | 1,274,396,032 | `31a60320ec1352b88733e7209fc0d1b14608a95771b94eeee60891b1ed5685d4` | exact |
| `gguf/FoodMini-2B-mmproj-F16.gguf` | 668,226,624 | `cfb43987c1621bfeb184160d7f61f08eb63a362d9e9e691f1e27bdf4fae62e89` | exact |

The downloaded `checksums.sha256` contains these same values. Adapter configuration and README were
also downloaded. Remote LFS sizes were checked before transfer, then local sizes and hashes were
checked independently after transfer.

## Base model

- repository: `Qwen/Qwen3.5-2B`
- pinned revision: `15852e8c16360a2fea060d615a32b45270f8a8fc`
- primary model file: 4,548,221,488 bytes
- primary model SHA-256: `aa33250c4fc64891ddfaba3a314fd9542ea371843c387178b425fbcc5ed680b1`
- Hugging Face cache verification: 13 files checked, no missing or extra files

Disk remained far above the 8 GiB emergency floor after both downloads.
