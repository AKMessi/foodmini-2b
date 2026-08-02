# Quantization Report

## Training and reference formats

Principal training loaded the pinned student in NF4 with double quantization and BF16 compute; only
LoRA parameters were updated. The selected adapter was merged into an unquantized BF16 Hugging Face
reference checkpoint before deployment conversion.

## GGUF

The corrected BF16 language GGUF was quantized directly with the pinned llama.cpp quantizer into
Q8_0, Q5_K_M, and Q4_K_M. No requantization was used. The F16 multimodal projector was converted
directly from the merged Hugging Face architecture. An attempted projector Q8_0 conversion failed
because the generic quantizer rejects the `clip` architecture; it was not mislabeled as complete.
Checksums, sizes, runtime validation, and the Q4/Q5 comparison are in the two dedicated GGUF reports.

## MLX

An Apple-Silicon-only 4-bit conversion is prepared with `mlx-vlm==0.6.7`. It was not run on Linux.
A 5-bit MLX variant was not prepared because the supported, reproducible first target is 4-bit and
no Mac-side validation environment was available. See `scripts/convert_mlx_macos.sh` and the iPhone
guide.
