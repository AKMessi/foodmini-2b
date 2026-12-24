#!/usr/bin/env bash
set -euo pipefail

# Build BF16 + imatrix-calibrated Q8_0 / Q5_K_M / Q4_K_M GGUFs + mmproj-F16
# for FoodMini-2B v2 (mitigates Qwen3.5 Gated-DeltaNet quantization sensitivity).

if [[ $# -lt 4 ]]; then
  echo "Usage: $0 MERGED_HF_DIR LLAMACPP_DIR CALIBRATION_TXT OUT_DIR" >&2
  exit 2
fi

MERGED_HF_DIR="$(cd "$1" && pwd)"
LLAMACPP_DIR="$(cd "$2" && pwd)"
CALIBRATION_TXT="$(cd "$(dirname "$3")" && pwd)/$(basename "$3")"
OUT_DIR="$4"
mkdir -p "$OUT_DIR"

BF16_GGUF="$OUT_DIR/FoodMini-2B-v2-BF16.gguf"
MMPROJ_GGUF="$OUT_DIR/FoodMini-2B-v2-mmproj-F16.gguf"
IMATRIX_DAT="$OUT_DIR/foodmini_v2_imatrix.dat"

echo "[1/5] Exporting BF16 GGUF..."
python3 "$LLAMACPP_DIR/convert_hf_to_gguf.py" \
  "$MERGED_HF_DIR" \
  --outtype bf16 \
  --outfile "$BF16_GGUF"

echo "[2/5] Exporting F16 multimodal projector..."
python3 "$LLAMACPP_DIR/convert_hf_to_gguf.py" \
  "$MERGED_HF_DIR" \
  --mmproj \
  --outtype f16 \
  --outfile "$MMPROJ_GGUF"

echo "[3/5] Computing domain importance matrix (imatrix) from held-out calibration text..."
"$LLAMACPP_DIR/build/bin/llama-imatrix" \
  -m "$BF16_GGUF" \
  -f "$CALIBRATION_TXT" \
  -o "$IMATRIX_DAT" \
  --chunks 96 \
  -ngl 99

echo "[4/5] Quantizing Q8_0, Q5_K_M (+imatrix), and Q4_K_M (+imatrix)..."
"$LLAMACPP_DIR/build/bin/llama-quantize" \
  "$BF16_GGUF" \
  "$OUT_DIR/FoodMini-2B-v2-Q8_0.gguf" \
  Q8_0

"$LLAMACPP_DIR/build/bin/llama-quantize" \
  --imatrix "$IMATRIX_DAT" \
  "$BF16_GGUF" \
  "$OUT_DIR/FoodMini-2B-v2-Q5_K_M.gguf" \
  Q5_K_M

"$LLAMACPP_DIR/build/bin/llama-quantize" \
  --imatrix "$IMATRIX_DAT" \
  "$BF16_GGUF" \
  "$OUT_DIR/FoodMini-2B-v2-Q4_K_M.gguf" \
  Q4_K_M

echo "[5/5] Writing SHA-256 checksums..."
(cd "$OUT_DIR" && sha256sum *.gguf *.dat > checksums.sha256)
cat "$OUT_DIR/checksums.sha256"
