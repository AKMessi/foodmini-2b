# Phase 0 status

Status: **complete; stopped before Phase 1**  
Audit date: 2026-08-02

## Exact conclusions

1. The recommended student is the official [`Qwen/Qwen3.5-2B`](https://huggingface.co/Qwen/Qwen3.5-2B), revision `15852e8c16360a2fea060d615a32b45270f8a8fc`. It is a post-trained native image-text model with `Qwen3_5ForConditionalGeneration`, not a text-only checkpoint. The model repository is Apache-2.0.
2. The verified teacher is [`zy12123/Food-R1`](https://huggingface.co/zy12123/Food-R1), revision `c70e0d6585b1e81923432df46014d6ce32855e3f`. Its config is Qwen3-VL and its BF16 tensor index is 17.53 GB, consistent with approximately 8.77B parameters. The Hugging Face UI's “770k” display is wrong for the full release.
3. The Food-R1 checkpoint metadata and project repo say Apache-2.0, but the checkpoint repository lacks its own license file. Local teacher use is supported by the published release; checkpoint redistribution remains blocked pending explicit clarification.
4. Transformers and the official processor support Qwen3.5 multimodal inference. PEFT, TRL and bitsandbytes support the generic pieces needed for multimodal QLoRA. No primary source verifies this exact end-to-end combination, so QLoRA is **plausible, not proven** until the mandatory smoke test.
5. MLX Swift LM is the recommended iPhone prototype because its official release explicitly includes Qwen3.5 Vision and iOS-capable VLM support. llama.cpp is a fallback: it has iOS/Metal and observed Qwen3.5 vision operation, but its official ready-model list omits Qwen3.5 and open issues show regressions.
6. Nutrition5k is the strongest grounded mass source found and its official page permits commercial use under its Creative Commons v4/CC BY 4.0 statement. Use only selected RGB data and preserve dish-level official splits.
7. CalorieBench-80K/MM-Food-100K and Khana are non-commercial/research-only. Recipe1M/Vireo are agreement-controlled; Food-101 has no verified license on its official page; scraped Indian-food mirrors remain uncertain even if a mirror claims CC0.
8. The cleanest Indian auxiliary source found is the Indian Spices Image Dataset (CC BY 4.0), but it is controlled spice imagery, not plated-food mass supervision. Operator-owned, weighed Indian meal photos are higher priority.
9. The first experiment is a 20-example frozen-vision QLoRA smoke test, not full training. Estimated secure RTX 4090 time is 0.5–1.0 GPU-hour and USD 0.35–0.69 at the audited USD 0.69/hour rate, with a hard USD 0.69 cap.
10. No large model/dataset was downloaded, no paid service was used, nothing was uploaded, and no training or deployment test was performed.

## Unresolved blockers

- End-to-end Qwen3.5-2B multimodal QLoRA module selection, memory use and adapter save/reload are untested.
- iPhone 14 Pro peak memory, latency, thermal behavior and vision correctness are unmeasured for both MLX and llama.cpp.
- Food-R1 checkpoint redistribution needs clearer license placement.
- Commercially safe, diverse Indian plated-food images with measured mass remain scarce.
- FoodLens has attractive Indian coverage but no public dataset license/access was verified.
- Qwen3.5 llama.cpp conversion/mmproj correctness is not stable enough to promise.
- A single RGB image lacks absolute scale; honest mass intervals require calibration and measured evaluation.

## Recommended next operator decision

Approve or reject Phase 1's `qwen35_2b_qlora_smoke_20`. Approval should authorize only the exact 20-example smoke workflow and up to USD 0.69, not the later 256/64 run.

## Compute budget state

- Phase 0 GPU hours: **0**
- Phase 0 paid cost: **USD 0**
- Remaining reported balance: **USD 8.00**
- Maximum future planned expenditure: **USD 6.50**
- Protected reserve: **USD 1.50**
