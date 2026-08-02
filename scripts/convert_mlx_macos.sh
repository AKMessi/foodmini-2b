#!/usr/bin/env bash
set -euo pipefail

# Run on an Apple Silicon Mac after copying the merged Hugging Face checkpoint.
# This script intentionally performs no upload and never reads a Hugging Face token.
if [[ "$(uname -s)" != "Darwin" || "$(uname -m)" != "arm64" ]]; then
  echo "ERROR: MLX conversion requires an Apple Silicon Mac (Darwin arm64)." >&2
  exit 2
fi

if [[ $# -lt 3 || $# -gt 4 ]]; then
  echo "Usage: $0 MERGED_HF_DIR MLX_4BIT_DIR TEST_IMAGE [PYTHON]" >&2
  exit 2
fi

merged_hf_dir="$(cd "$1" && pwd)"
mlx_4bit_dir="$2"
test_image="$(cd "$(dirname "$3")" && pwd)/$(basename "$3")"
python_bin="${4:-python3}"

if [[ ! -f "$merged_hf_dir/config.json" || ! -f "$merged_hf_dir/processor_config.json" ]]; then
  echo "ERROR: input is not the complete merged FoodMini Hugging Face directory." >&2
  exit 2
fi
if [[ ! -f "$test_image" ]]; then
  echo "ERROR: test image does not exist: $test_image" >&2
  exit 2
fi

conversion_env="$(mktemp -d -t foodmini-mlx-convert.XXXXXX)"
"$python_bin" -m venv "$conversion_env"
"$conversion_env/bin/python" -m pip install --upgrade pip
"$conversion_env/bin/python" -m pip install 'mlx-vlm==0.6.7'

"$conversion_env/bin/mlx_vlm.convert" \
  --hf-path "$merged_hf_dir" \
  --mlx-path "$mlx_4bit_dir" \
  --quantize \
  --q-bits 4

"$conversion_env/bin/mlx_vlm.generate" \
  --model "$mlx_4bit_dir" \
  --image "$test_image" \
  --prompt 'Return only compact JSON describing whether the image contains food and the visible foods.' \
  --max-tokens 256 \
  --temperature 0

echo "Conversion and Mac-side smoke inference completed: $mlx_4bit_dir"
echo "The output is not iPhone-tested until it is run through the MLX Swift LM app checklist."
