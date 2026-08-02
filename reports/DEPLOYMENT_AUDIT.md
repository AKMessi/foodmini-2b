# Deployment audit

Target: 4-bit local inference on iPhone 14 Pro and newer. Phase 0 verified software support only; it did not convert a model or benchmark a phone.

## Recommendation

Use **MLX Swift LM as the primary Phase 1 deployment prototype** and keep **llama.cpp/GGUF as an experimental fallback**. Neither path is accepted for production until the fine-tuned adapter can be merged, quantized, loaded with vision, constrained to the JSON schema, and measured on an actual iPhone 14 Pro.

## MLX Swift path

The official [`ml-explore/mlx-swift-lm`](https://github.com/ml-explore/mlx-swift-lm) project supports LLMs and VLMs in Swift, documents iOS/macOS examples, and includes grammar-constrained JSON generation through MLXGuidedGeneration. Its [2.31.3 release notes](https://github.com/ml-explore/mlx-swift-lm/releases/tag/2.31.3) explicitly list Qwen3.5 Vision support and Qwen3.5 performance optimization. Current 3.x documentation continues to expose the VLM stack.

Proposed validation sequence:

1. Merge the PEFT adapter into the pinned BF16 student on a development machine.
2. Convert the merged checkpoint to MLX format with the official toolchain; do not use an unverified third-party quantization as the canonical artifact.
3. Quantize language weights to 4-bit. Preserve the vision encoder at the precision required by the converter/runtime unless an image-quality test proves safe quantization.
4. Package weights locally in the app or an explicitly approved distribution channel; the project may not upload them during research without approval.
5. Apply JSON Schema/grammar constrained decoding, then validate the final object with the same semantic checks used in Python.
6. Benchmark cold load, first-image encoder latency, decode tokens/s, peak resident memory, app termination, thermal throttling, and battery use on iPhone 14 Pro, 15 Pro, and one newer device.

Why this is preferred: Qwen3.5 Vision support and a native Swift/iOS VLM API are explicitly released by the Apple MLX maintainers. This is stronger evidence than inferring support from generic tensor operations.

Remaining MLX blockers:

- No primary source found with a Qwen3.5-2B Vision benchmark on iPhone 14 Pro.
- A 4-bit artifact's exact size and peak memory cannot be inferred from weight bits alone; vision activations, KV cache, tokenizer, Metal buffers and app memory all count.
- Adapter merge and conversion correctness for this future FoodMini checkpoint must be tested after training.
- iPhone 14 Pro feasibility is plausible from the model scale, but **not verified**. Keep image resolution and context small and avoid long thinking traces.

## llama.cpp path

llama.cpp officially provides ARM/Metal support, 4-bit GGUF quantization, an iOS XCFramework, and a [SwiftUI iPhone example](https://github.com/ggml-org/llama.cpp/blob/master/examples/llama.swiftui/README.md). Its [multimodal documentation](https://github.com/ggml-org/llama.cpp/blob/master/docs/multimodal.md) describes separate model and `mmproj` GGUF files.

Current evidence is mixed for this exact model:

- Official llama.cpp issue reports and fixes demonstrate that Qwen3.5 vision can run with a GGUF text model and vision projector.
- The official ready-to-use multimodal model list currently includes Qwen2-VL and Qwen2.5-VL but **does not list Qwen3.5**.
- Official issues report Qwen3.5 vision projector performance regressions and batch-size-sensitive incorrect vision behavior, for example [issue #21272](https://github.com/ggml-org/llama.cpp/issues/21272) and [issue #19929](https://github.com/ggml-org/llama.cpp/issues/19929).

Conclusion: llama.cpp compatibility is experimental, not fabricated or guaranteed. If evaluated, pin a known commit, convert both model and projector from the merged official checkpoint, run image-conditioned correctness tests before quantization, then repeat after Q4. Do not accept text-only generation as proof of VLM compatibility.

## Older fallback model

If both Qwen3.5 deployment paths fail on the iPhone 14 Pro, the least disruptive fallback is the official `Qwen/Qwen2-VL-2B-Instruct`, because llama.cpp's official multimodal list includes a ready Qwen2-VL-2B GGUF route. This is a contingency, not the recommended student, and changing checkpoints requires a new operator-approved phase decision.

## Structured output on device

Model prompting alone is insufficient. Production decoding should be constrained to the schema where supported, followed by deterministic validation:

- reject extra keys and invalid enum values;
- require `minimum <= estimate <= maximum`;
- enforce empty components and null mass/nutrition for non-food;
- cap component count and generation tokens to control memory/latency;
- if generation cannot be repaired deterministically, return an application-level parse error rather than inventing values.

The checked-in schema intentionally keeps secondary nutrition nullable and demands visual evidence for every emitted cooking method.

## Artifact and license obligations

Qwen3.5-2B is Apache-2.0, so distributing a merged/quantized derivative is generally permitted when the Apache license, notices, attribution, and change disclosures are preserved. Dataset restrictions are separate; a production artifact should only be trained from commercially cleared inputs. The app must include required notices for the model and runtime libraries. This is not legal advice.
