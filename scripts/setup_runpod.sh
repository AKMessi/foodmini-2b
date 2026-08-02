#!/usr/bin/env bash
set -euo pipefail

EXPECTED_PYTHON_MINOR="3.11"
PYTHON_BIN="${FOODMINI_PYTHON_BIN:-python3}"
VENV_DIR="${FOODMINI_VENV:-/workspace/foodmini-venv}"
STATE_DIR="${FOODMINI_SETUP_STATE:-/workspace/.foodmini-setup}"
LOCK_FILE="${FOODMINI_REQUIREMENTS_LOCK:-requirements-lock.txt}"
MIN_FREE_GIB="${FOODMINI_MIN_FREE_GIB:-30}"
MODE="${1:-install}"

if [[ "$MODE" != "install" && "$MODE" != "--verify-only" ]]; then
  echo "Usage: bash scripts/setup_runpod.sh [--verify-only]" >&2
  exit 2
fi

echo "=== FoodMini RunPod environment audit ==="
uname -a
if [[ -r /etc/os-release ]]; then
  grep -E '^(NAME|VERSION|ID)=' /etc/os-release || true
fi
command -v nvidia-smi >/dev/null 2>&1 && nvidia-smi || {
  echo "ERROR: nvidia-smi is unavailable; a CUDA GPU Pod is required." >&2
  exit 2
}
command -v nvcc >/dev/null 2>&1 && nvcc --version || echo "INFO: nvcc is absent; PyTorch runtime CUDA may still be usable."

if [[ ! -f "$LOCK_FILE" ]]; then
  echo "ERROR: dependency lock not found: $LOCK_FILE" >&2
  exit 2
fi

if ! command -v "$PYTHON_BIN" >/dev/null 2>&1; then
  echo "ERROR: requested Python executable is unavailable: $PYTHON_BIN" >&2
  exit 2
fi
base_python_minor="$($PYTHON_BIN -c 'import sys; print(f"{sys.version_info.major}.{sys.version_info.minor}")')"
echo "Base Python: $($PYTHON_BIN --version 2>&1) at $(command -v "$PYTHON_BIN")"
if [[ "$base_python_minor" != "$EXPECTED_PYTHON_MINOR" ]]; then
  echo "ERROR: the planned image must provide CPython $EXPECTED_PYTHON_MINOR.x." >&2
  exit 2
fi

if [[ "$MODE" == "install" ]]; then
  if [[ ! -w /workspace ]]; then
    echo "ERROR: /workspace must exist and be writable." >&2
    exit 2
  fi
  packages=(ca-certificates curl git jq rsync python3-venv)
  missing=()
  for package in "${packages[@]}"; do
    dpkg-query -W -f='${Status}' "$package" 2>/dev/null | grep -q 'ok installed' || missing+=("$package")
  done
  if (( ${#missing[@]} > 0 )); then
    if [[ "$(id -u)" -eq 0 ]]; then
      apt-get update
      DEBIAN_FRONTEND=noninteractive apt-get install -y --no-install-recommends "${missing[@]}"
    elif command -v sudo >/dev/null 2>&1; then
      sudo apt-get update
      sudo DEBIAN_FRONTEND=noninteractive apt-get install -y --no-install-recommends "${missing[@]}"
    else
      echo "ERROR: missing system packages (${missing[*]}) and no root/sudo access." >&2
      exit 2
    fi
  else
    echo "System package gate already satisfied; apt installation skipped."
  fi

  "$PYTHON_BIN" -m venv "$VENV_DIR"
fi

if [[ ! -x "$VENV_DIR/bin/python" ]]; then
  echo "ERROR: isolated environment is missing: $VENV_DIR" >&2
  exit 2
fi
# shellcheck disable=SC1091
source "$VENV_DIR/bin/activate"

python_minor="$(python -c 'import sys; print(f"{sys.version_info.major}.{sys.version_info.minor}")')"
echo "Python: $(python --version 2>&1) at $(command -v python)"
if [[ "$python_minor" != "$EXPECTED_PYTHON_MINOR" ]]; then
  echo "ERROR: expected CPython $EXPECTED_PYTHON_MINOR.x, found $python_minor." >&2
  exit 2
fi

mkdir -p "$STATE_DIR"
lock_hash="$(sha256sum "$LOCK_FILE" | awk '{print $1}')"
stamp="$STATE_DIR/requirements-${lock_hash}.done"
if [[ "$MODE" == "install" && ! -f "$stamp" ]]; then
  python -m pip install --upgrade pip
  python -m pip install --requirement "$LOCK_FILE"
  printf '%s\n' "$lock_hash" > "$stamp"
elif [[ "$MODE" == "install" ]]; then
  echo "Matching dependency lock was already installed; pip installation skipped."
fi

python - <<'PY'
import importlib
import platform

modules = [
    "accelerate", "bitsandbytes", "datasets", "huggingface_hub", "jsonschema",
    "peft", "PIL", "safetensors", "sentencepiece", "torch", "torchvision",
    "transformers", "trl", "yaml",
]
print("Platform:", platform.platform())
for name in modules:
    module = importlib.import_module(name)
    print(f"import {name}: {getattr(module, '__version__', 'ok')}")
PY

python - <<'PY'
import torch
from bitsandbytes.cextension import lib

print("PyTorch:", torch.__version__)
print("PyTorch CUDA runtime:", torch.version.cuda)
print("CUDA available:", torch.cuda.is_available())
if not torch.cuda.is_available():
    raise SystemExit("ERROR: torch.cuda.is_available() is false")
print("GPU:", torch.cuda.get_device_name(0))
if not getattr(lib, "compiled_with_cuda", False):
    raise SystemExit("ERROR: bitsandbytes did not load a CUDA-enabled native library")
print("bitsandbytes CUDA native library: available")
PY

free_kib="$(df -Pk /workspace | awk 'NR==2 {print $4}')"
required_kib="$(( MIN_FREE_GIB * 1024 * 1024 ))"
df -h /workspace
if (( free_kib < required_kib )); then
  echo "ERROR: at least ${MIN_FREE_GIB} GiB free under /workspace is required." >&2
  exit 2
fi

for name in GPU_HOURLY_USD MAX_COMPUTE_USD PROTECTED_RESERVE_USD POD_START_TIMESTAMP; do
  if [[ -z "${!name:-}" ]]; then
    echo "ERROR: required environment variable $name is not set." >&2
    exit 2
  fi
done
if [[ -n "${HF_TOKEN:-}" ]]; then
  echo "HF_TOKEN: set (value intentionally hidden)"
else
  echo "HF_TOKEN: not set; the public student repository may not require it."
fi

export PYTHONPATH="${PYTHONPATH:-}:$(pwd)/src"
python scripts/budget_guard.py --projected-hours 0
echo "Environment verification completed. GPU compatibility is still unproven until the real model smoke runs."
