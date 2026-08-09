# Final FoodMini Mobile Salvage Status

Status: `FOODMINI_MOBILE_SALVAGE_COMPLETE`

Classification: **USABLE_USER_CORRECTED_PROTOTYPE**

- Repair training required: no
- Root cause: legacy oversized unsupervised output contract and atypical CLI chat formatting; the
  selected adapter, fresh merge, BF16 GGUF, and projector were intact
- Selected checkpoint: FoodMini v0.1 step 300
- llama.cpp: `272700b360944e40816a7ea13da8cd723119000a`
- Q4: `/workspace/foodmini-mobile-release/FoodMini-2B-Mobile-Q4_K_M.gguf` (1,274,396,032 bytes, `31a60320ec1352b88733e7209fc0d1b14608a95771b94eeee60891b1ed5685d4`)
- Projector: `/workspace/foodmini-mobile-release/FoodMini-2B-Mobile-mmproj-F16.gguf` (668,226,624 bytes, `cfb43987c1621bfeb184160d7f61f08eb63a362d9e9e691f1e27bdf4fae62e89`)
- Frozen Q4 JSON/schema/semantic validity: 100% /
  100% / 100%
- Frozen Q4 food acceptance / non-food rejection: 100% /
  100%
- Frozen Q4 component F1: 41.62%
- Frozen Q4 matched-component mass MAE: 40.84 g
- Frozen Q4 crashes: 0/100
- Git branch: `salvage/mobile-llamacpp-v0.1`
- Git preservation base: `bacabc5e2e5a702a7409cc89c83587322ceb70f1`
- Private HF repo: `AKMESSI/FoodMini-2B-Mobile-GGUF` at `2c2ecf38208fda20d160c40794ab01d977218c94`
- HF privacy and remote-byte verification: pass
- Elapsed: 5964 seconds
- Estimated compute spend: $0.4473
- Estimated remaining compute budget: $2.6527

All required release files, manifest, and checksums are remotely verified. All useful code,
diagnostics, and raw benchmark records are pushed to the Git branch. The operator must still
terminate the RunPod manually to stop billing.
