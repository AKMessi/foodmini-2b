#!/usr/bin/env python3
"""Generate the 6 turnkey Google Colab Pro notebooks for FoodMini-2B v2 end-to-end execution."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parents[1]
OUT_DIR = ROOT / "notebooks" / "colab"


def md_cell(source: str) -> dict[str, Any]:
    return {
        "cell_type": "markdown",
        "metadata": {},
        "source": [line + "\n" for line in source.strip("\n").splitlines()],
    }


def code_cell(source: str) -> dict[str, Any]:
    return {
        "cell_type": "code",
        "execution_count": None,
        "metadata": {},
        "outputs": [],
        "source": [line + "\n" for line in source.strip("\n").splitlines()],
    }


def make_notebook(cells: list[dict[str, Any]], *, accelerator: str | None = None) -> dict[str, Any]:
    meta: dict[str, Any] = {
        "colab": {"provenance": []},
        "kernelspec": {"display_name": "Python 3", "name": "python3"},
        "language_info": {"name": "python"},
    }
    if accelerator:
        meta["accelerator"] = accelerator
    return {
        "nbformat": 4,
        "nbformat_minor": 5,
        "metadata": meta,
        "cells": cells,
    }


REPO_BRANCH = "v2/production-pipeline"

SETUP_REPO_CELL = """\
from google.colab import drive
import base64, getpass, os, subprocess
from pathlib import Path

drive.mount('/content/drive')
DRIVE_ROOT = Path('/content/drive/MyDrive/foodmini-v2')
DRIVE_ROOT.mkdir(parents=True, exist_ok=True)

REPO_DIR = Path('/content/foodmini-2b')
BRANCH = 'v2/production-pipeline'
REPO_URL = 'https://github.com/AKMessi/foodmini-2b.git'

def _get_github_token() -> str:
    try:
        from google.colab import userdata
        tok = userdata.get('GITHUB_TOKEN')
        if tok:
            return tok.strip()
    except Exception:
        pass
    if os.environ.get('GITHUB_TOKEN'):
        return os.environ['GITHUB_TOKEN'].strip()
    return getpass.getpass('Private GitHub repo detected — paste GitHub PAT (or add GITHUB_TOKEN in Colab Secrets): ').strip()

def _git(args: list[str], *, token: str = '') -> subprocess.CompletedProcess:
    cmd = ['git']
    if token:
        auth = base64.b64encode(f'x-access-token:{token}'.encode()).decode()
        cmd += ['-c', f'http.extraheader=AUTHORIZATION: basic {auth}']
    cmd += args
    env = {**os.environ, 'GIT_TERMINAL_PROMPT': '0'}
    return subprocess.run(cmd, env=env, text=True, capture_output=True)

if not REPO_DIR.exists():
    res = _git(['clone', '--branch', BRANCH, REPO_URL, str(REPO_DIR)])
    if res.returncode != 0:
        tok = _get_github_token()
        res = _git(['clone', '--branch', BRANCH, REPO_URL, str(REPO_DIR)], token=tok)
    if res.returncode != 0:
        raise RuntimeError(f'git clone failed:\\n{res.stderr}')
else:
    res = _git(['-C', str(REPO_DIR), 'fetch', 'origin', BRANCH])
    if res.returncode != 0:
        tok = _get_github_token()
        res = _git(['-C', str(REPO_DIR), 'fetch', 'origin', BRANCH], token=tok)
    if res.returncode != 0:
        raise RuntimeError(f'git fetch failed:\\n{res.stderr}')
    subprocess.run(['git', '-C', str(REPO_DIR), 'checkout', BRANCH], check=True)
    subprocess.run(['git', '-C', str(REPO_DIR), 'reset', '--hard', f'origin/{BRANCH}'], check=True)

os.chdir(REPO_DIR)
os.environ['PYTHONPATH'] = f"{REPO_DIR / 'src'}:{REPO_DIR}"
# Keep HF_HOME on fast local NVMe (never Google Drive FUSE, which corrupts HF blob symlinks)
os.environ['HF_HOME'] = '/content/hf_cache'
# Set your live CU/hr from Runtime -> View resources for exact cost tracking:
os.environ.setdefault('COLAB_CU_PER_HOUR', '0.0')
print('Working dir:', os.getcwd(), '| Branch:', BRANCH, '| Drive root:', DRIVE_ROOT)
"""

INSTALL_TRAIN_DEPS_CELL = """\
!pip -q install -U "transformers>=4.52" "peft>=0.15" "accelerate>=1.5" "bitsandbytes" "outlines" "pillow" "jsonschema" "pyyaml" "datasets"
!python -c "import torch; print('CUDA:', torch.cuda.is_available(), torch.cuda.get_device_name(0) if torch.cuda.is_available() else 'CPU')"
"""

RESTORE_DATA_CELL = """\
import tarfile
from pathlib import Path

DATA_CACHE = Path('/content/drive/MyDrive/foodmini-v2/data_cache')
for archive in sorted(DATA_CACHE.glob('*.tar')):
    marker = Path('/content/foodmini-2b/.extracted_' + archive.stem)
    if not marker.exists():
        print('Extracting', archive.name)
        with tarfile.open(archive) as tf:
            tf.extractall('/content/foodmini-2b')
        marker.touch()
print('Local data ready.')
"""


def build_all() -> list[Path]:
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    notebooks: dict[str, dict[str, Any]] = {}

    # 00: Hydrate data (FREE CPU runtime - 0 CUs!)
    notebooks["00_hydrate_data.ipynb"] = make_notebook(
        [
            md_cell(
                "# 00 — Hydrate Data & Build Frozen v2 Benchmarks (FREE CPU Runtime — 0 CUs)\n\n"
                "**Runtime:** Select **CPU** (0 Compute Units burned).\n\n"
                "Downloads Nutrition5k overhead RGB + RealSense depth (`plate_volume_cm3`), "
                "full public-domain USDA FDC (Foundation + SR Legacy + FNDDS), "
                ">=300 rights-verified hard non-food negatives, synthetic Layer 4 phone robustness grid, "
                "and caches everything into `MyDrive/foodmini-v2/data_cache/`."
            ),
            code_cell(SETUP_REPO_CELL),
            code_cell("!pip -q install pillow jsonschema pyyaml datasets"),
            code_cell(
                "# 1. Download full Nutrition5k RGB + RealSense depth (CC BY 4.0)\n"
                "!python scripts/prepare_nutrition5k_v2.py \\\n"
                "  --root data/raw/nutrition5k \\\n"
                "  --output-dir data/manifests/frozen_v2 \\\n"
                "  --max-train 3200 --validation 200 --calibration 200 --max-evaluation 500 \\\n"
                "  --include-depth --workers 32"
            ),
            code_cell(
                "# 2. Download >=300 hard phone-camera non-food negatives (PD/CC0/CC-BY/CC-BY-SA)\n"
                "!python scripts/prepare_hard_negatives.py \\\n"
                "  --image-dir data/raw/hard_negatives/images \\\n"
                "  --output-dir data/manifests/frozen_v2 \\\n"
                "  --train 450 --validation 60 --evaluation 300"
            ),
            code_cell(
                "# 3. Download & unify public-domain USDA FDC (Foundation + SR Legacy + FNDDS)\n"
                "!python scripts/prepare_usda_fdc_full.py \\\n"
                "  --download-dir data/raw/usda_zips \\\n"
                "  --output data/usda_fdc_full_reference.json"
            ),
            code_cell(
                "# 4. Build Layer 4 phone degradation grid (on evaluation split)\n"
                "!python scripts/build_robustness_grid.py \\\n"
                "  --manifest data/manifests/frozen_v2/nutrition5k_v2_evaluation.jsonl \\\n"
                "  --output-dir data/manifests/frozen_v2/robustness \\\n"
                "  --max-examples 100"
            ),
            code_cell(
                "# 5. Build canonical Contract v2 SFT train & validation JSONL (100% round-trip verified)\n"
                "!python scripts/build_v2_dataset.py \\\n"
                "  --food-manifest data/manifests/frozen_v2/nutrition5k_v2_train.jsonl \\\n"
                "  --non-food-manifest data/manifests/frozen_v2/hard_negatives_train.jsonl \\\n"
                "  --geometry-volumes data/manifests/frozen_v2/geometry_volumes_cm3.json \\\n"
                "  --output data/training/v2_train.jsonl\n\n"
                "!python scripts/build_v2_dataset.py \\\n"
                "  --food-manifest data/manifests/frozen_v2/nutrition5k_v2_validation.jsonl \\\n"
                "  --non-food-manifest data/manifests/frozen_v2/hard_negatives_validation.jsonl \\\n"
                "  --geometry-volumes data/manifests/frozen_v2/geometry_volumes_cm3.json \\\n"
                "  --output data/training/v2_val.jsonl --no-oversample"
            ),
            code_cell(
                "# 6. Pack fast tarballs to Google Drive so GPU sessions restore in ~20s\n"
                "import tarfile\n"
                "from pathlib import Path\n"
                "CACHE = Path('/content/drive/MyDrive/foodmini-v2/data_cache')\n"
                "CACHE.mkdir(parents=True, exist_ok=True)\n"
                "for name, paths in [\n"
                "    ('n5k_images.tar', ['data/raw/nutrition5k/images']),\n"
                "    ('hard_negatives.tar', ['data/raw/hard_negatives/images']),\n"
                "    ('manifests_and_usda.tar', ['data/manifests/frozen_v2', 'data/training', 'data/usda_fdc_full_reference.json']),\n"
                "]:\n"
                "    with tarfile.open(CACHE / name, 'w') as tf:\n"
                "        for p in paths:\n"
                "            if Path(p).exists():\n"
                "                tf.add(p)\n"
                "    print('Saved', name, round((CACHE / name).stat().st_size / 1e6, 1), 'MB')\n"
            ),
        ]
    )

    # 01: Parity & Baselines (L4 GPU)
    notebooks["01_parity_and_baselines.ipynb"] = make_notebook(
        [
            md_cell(
                "# 01 — Parity Diagnostic, Zero-Shot Baselines & Format-Tax A/B (L4 GPU)\n\n"
                "**Runtime:** Select **L4 GPU** (~10–15 CUs).\n"
                "1. Evaluates zero-shot `Qwen/Qwen3.5-2B` under Contract v2 grammar (`direct_json` vs `analysis_then_json`).\n"
                "2. Measures matched-grammar parity and establishes honest constant + zero-shot baselines on frozen Layer 1 & Layer 2."
            ),
            code_cell(SETUP_REPO_CELL),
            code_cell(INSTALL_TRAIN_DEPS_CELL),
            code_cell(RESTORE_DATA_CELL),
            code_cell(
                "OUT = Path('/content/drive/MyDrive/foodmini-v2/artifacts/p2_baselines')\n"
                "OUT.mkdir(parents=True, exist_ok=True)\n"
                "# Combine eval food + hard negatives into one frozen eval manifest\n"
                "eval_food = Path('data/manifests/frozen_v2/nutrition5k_v2_evaluation.jsonl').read_text().splitlines()\n"
                "eval_neg = Path('data/manifests/frozen_v2/hard_negatives_evaluation.jsonl').read_text().splitlines()\n"
                "COMBINED = Path('data/manifests/frozen_v2/combined_eval.jsonl')\n"
                "COMBINED.write_text('\\n'.join(eval_food + eval_neg) + '\\n')\n"
                "print('Combined eval records:', len(eval_food) + len(eval_neg))"
            ),
            code_cell(
                "# Format-Tax A/B on 80 validation dishes: direct_json vs analysis_then_json\n"
                "!python scripts/generate_evaluation.py \\\n"
                "  data/manifests/frozen_v2/nutrition5k_v2_validation.jsonl \\\n"
                "  /content/drive/MyDrive/foodmini-v2/artifacts/p2_baselines/zeroshot_direct_val.jsonl \\\n"
                "  --variant zeroshot_direct_json --contract v2 --format-tax-mode direct_json \\\n"
                "  --constrained-decoding --max-examples 80 --max-new-tokens 192\n\n"
                "!python scripts/generate_evaluation.py \\\n"
                "  data/manifests/frozen_v2/nutrition5k_v2_validation.jsonl \\\n"
                "  /content/drive/MyDrive/foodmini-v2/artifacts/p2_baselines/zeroshot_analysis_val.jsonl \\\n"
                "  --variant zeroshot_analysis_then_json --contract v2 --format-tax-mode analysis_then_json \\\n"
                "  --max-examples 80 --max-new-tokens 256"
            ),
            code_cell(
                "# Score both arms cleanly with USDA FDC full linker + constant baselines\n"
                "!python scripts/evaluate_v2.py \\\n"
                "  --predictions /content/drive/MyDrive/foodmini-v2/artifacts/p2_baselines/zeroshot_direct_val.jsonl \\\n"
                "  --usda-reference data/usda_fdc_full_reference.json \\\n"
                "  --train-manifest data/manifests/frozen_v2/nutrition5k_v2_train.jsonl \\\n"
                "  --output-json /content/drive/MyDrive/foodmini-v2/artifacts/p2_baselines/zeroshot_direct_summary.json"
            ),
        ],
        accelerator="GPU",
    )

    # 02: Mandatory 20-Example Smoke (L4 or A100)
    notebooks["02_smoke_20_v2.ipynb"] = make_notebook(
        [
            md_cell(
                "# 02 — Mandatory 20-Example v2 Smoke Gate (L4 or A100 — ~2 CUs)\n\n"
                "**Hard rule (`AGENTS.md`):** Never launch full training until this 20-example "
                "forward/backward/save/reload/generate smoke passes with zero NaNs and 100% v2 schema validity."
            ),
            code_cell(SETUP_REPO_CELL),
            code_cell(INSTALL_TRAIN_DEPS_CELL),
            code_cell(RESTORE_DATA_CELL),
            code_cell(
                "!python scripts/train_v2_sft.py \\\n"
                "  --config configs/v2_smoke.yaml \\\n"
                "  --train-jsonl data/training/v2_train.jsonl \\\n"
                "  --val-jsonl data/training/v2_val.jsonl \\\n"
                "  --output-dir /content/drive/MyDrive/foodmini-v2/artifacts/p3_smoke20 \\\n"
                "  --smoke-20 --execute"
            ),
        ],
        accelerator="GPU",
    )

    # 03: SFT + Vision Projector / Resolution Ablation (A100 + High-RAM)
    notebooks["03_sft_vision_ablation.ipynb"] = make_notebook(
        [
            md_cell(
                "# 03 — Contract v2 SFT + Vision-Projector / Top-4 ViT / Resolution Training (A100 + High-RAM)\n\n"
                "**Runtime:** Select **A100 GPU + High-RAM** (~35–48 CUs).\n"
                "Trains on full cleaned Nutrition5k (~3.2k) + hard negatives + 50% LiDAR volume conditioning, "
                "with 2.5x numeric/bucket loss weighting and auto-checkpointing to Drive every 100 steps."
            ),
            code_cell(SETUP_REPO_CELL),
            code_cell(INSTALL_TRAIN_DEPS_CELL),
            code_cell(RESTORE_DATA_CELL),
            code_cell(
                "!python scripts/train_v2_sft.py \\\n"
                "  --config configs/v2_sft_ablation.yaml \\\n"
                "  --train-jsonl data/training/v2_train.jsonl \\\n"
                "  --val-jsonl data/training/v2_val.jsonl \\\n"
                "  --output-dir /content/drive/MyDrive/foodmini-v2/artifacts/p4_sft_v2 \\\n"
                "  --execute"
            ),
            code_cell(
                "# Evaluate selected SFT checkpoint on frozen validation split (RGB-only)\n"
                "!python scripts/generate_evaluation.py \\\n"
                "  data/manifests/frozen_v2/nutrition5k_v2_validation.jsonl \\\n"
                "  /content/drive/MyDrive/foodmini-v2/artifacts/p4_sft_v2/val_preds.jsonl \\\n"
                "  --variant sft_v2 --contract v2 --constrained-decoding \\\n"
                "  --adapter /content/drive/MyDrive/foodmini-v2/artifacts/p4_sft_v2/adapter \\\n"
                "  --max-pixels 393216 --max-new-tokens 192\n\n"
                "!python scripts/evaluate_v2.py \\\n"
                "  --predictions /content/drive/MyDrive/foodmini-v2/artifacts/p4_sft_v2/val_preds.jsonl \\\n"
                "  --usda-reference data/usda_fdc_full_reference.json \\\n"
                "  --train-manifest data/manifests/frozen_v2/nutrition5k_v2_train.jsonl \\\n"
                "  --output-json /content/drive/MyDrive/foodmini-v2/artifacts/p4_sft_v2/val_summary.json"
            ),
        ],
        accelerator="GPU",
    )

    # 04: GRPO / DAPO RLVR (A100 + High-RAM)
    notebooks["04_grpo_rlvr.ipynb"] = make_notebook(
        [
            md_cell(
                "# 04 — Verifiable-Reward GRPO / DAPO RLVR (A100 + High-RAM)\n\n"
                "**Runtime:** Select **A100 GPU + High-RAM** (~55–80 CUs).\n"
                "Optimizes directly against visible-component F1 (with count + hidden-seasoning penalties), "
                "log-space mass + whole-plate mass, live USDA DB calorie accuracy, and 2x non-food rejection.\n"
                "Saves immutable rollouts + 50-rollout human audit file to Drive."
            ),
            code_cell(SETUP_REPO_CELL),
            code_cell(INSTALL_TRAIN_DEPS_CELL),
            code_cell(RESTORE_DATA_CELL),
            code_cell(
                "!python scripts/train_v2_grpo.py \\\n"
                "  --config configs/v2_grpo.yaml \\\n"
                "  --sft-adapter /content/drive/MyDrive/foodmini-v2/artifacts/p4_sft_v2/adapter \\\n"
                "  --train-jsonl data/training/v2_train.jsonl \\\n"
                "  --usda-reference data/usda_fdc_full_reference.json \\\n"
                "  --output-dir /content/drive/MyDrive/foodmini-v2/artifacts/p5_grpo_v2 \\\n"
                "  --execute"
            ),
        ],
        accelerator="GPU",
    )

    # 05: Merge, imatrix GGUF, Parity, 300-Image Soak & Final Untouched Eval (L4 GPU)
    notebooks["05_quant_imatrix_soak_eval.ipynb"] = make_notebook(
        [
            md_cell(
                "# 05 — Merge, `imatrix` GGUF Export, Parity, 300-Image Soak & Final Evaluation (L4 GPU)\n\n"
                "**Runtime:** Select **L4 GPU** (~12–18 CUs).\n"
                "1. Merges winning v2 adapter into BF16 Hugging Face checkpoint.\n"
                "2. Compiles pinned `llama.cpp`, computes domain `imatrix` on held-out calibration text, "
                "exports `BF16`, `Q8_0`, `Q5_K_M (+imatrix)`, `Q4_K_M (+imatrix)`, and `mmproj-F16`.\n"
                "3. Runs conformal calibration on Layer 3, full Layer 1–5 untouched evaluation, and 300-image soak.\n"
                "**Does NOT upload anywhere without explicit operator approval (`AGENTS.md`).**"
            ),
            code_cell(SETUP_REPO_CELL),
            code_cell(INSTALL_TRAIN_DEPS_CELL),
            code_cell(RESTORE_DATA_CELL),
            code_cell(
                "# 1. Merge winning adapter (defaults to GRPO; swap to p4_sft_v2 if SFT won validation)\n"
                "ADAPTER = '/content/drive/MyDrive/foodmini-v2/artifacts/p5_grpo_v2/adapter'\n"
                "MERGED = '/content/merged_v2_bf16'\n"
                "!python scripts/merge_adapter.py --adapter {ADAPTER} --output {MERGED}"
            ),
            code_cell(
                "# 2. Build llama.cpp with CUDA + prepare calibration text for imatrix\n"
                "!if [ ! -d /content/llama.cpp ]; then git clone --depth 1 https://github.com/ggml-org/llama.cpp /content/llama.cpp; fi\n"
                "!cmake -S /content/llama.cpp -B /content/llama.cpp/build -DGGML_CUDA=ON -DLLAMA_CURL=OFF\n"
                "!cmake --build /content/llama.cpp/build --config Release -j $(nproc) --target llama-server llama-quantize llama-imatrix\n"
                "cal_lines = Path('data/training/v2_val.jsonl').read_text().splitlines()[:150]\n"
                "Path('/content/imatrix_cal.txt').write_text('\\n'.join(cal_lines) + '\\n')\n"
                "!bash scripts/build_imatrix_gguf.sh /content/merged_v2_bf16 /content/llama.cpp /content/imatrix_cal.txt /content/drive/MyDrive/foodmini-v2/gguf_v2"
            ),
            code_cell(
                "# 3. Final untouched Layer 1-5 evaluation + Layer 3 conformal calibration fit\n"
                "OUT = Path('/content/drive/MyDrive/foodmini-v2/artifacts/p6_final')\n"
                "OUT.mkdir(parents=True, exist_ok=True)\n"
                "eval_food = Path('data/manifests/frozen_v2/nutrition5k_v2_evaluation.jsonl').read_text().splitlines()\n"
                "eval_neg = Path('data/manifests/frozen_v2/hard_negatives_evaluation.jsonl').read_text().splitlines()\n"
                "Path('data/manifests/frozen_v2/combined_eval.jsonl').write_text('\\n'.join(eval_food + eval_neg) + '\\n')\n"
                "!python scripts/generate_evaluation.py \\\n"
                "  data/manifests/frozen_v2/nutrition5k_v2_calibration.jsonl \\\n"
                "  /content/drive/MyDrive/foodmini-v2/artifacts/p6_final/cal_preds.jsonl \\\n"
                "  --variant final_v2_merged --contract v2 --merged /content/merged_v2_bf16 \\\n"
                "  --max-pixels 393216 --max-new-tokens 192\n\n"
                "!python scripts/generate_evaluation.py \\\n"
                "  data/manifests/frozen_v2/combined_eval.jsonl \\\n"
                "  /content/drive/MyDrive/foodmini-v2/artifacts/p6_final/final_eval_preds.jsonl \\\n"
                "  --variant final_v2_merged --contract v2 --merged /content/merged_v2_bf16 \\\n"
                "  --max-pixels 393216 --max-new-tokens 192\n\n"
                "!python scripts/evaluate_v2.py \\\n"
                "  --predictions /content/drive/MyDrive/foodmini-v2/artifacts/p6_final/final_eval_preds.jsonl \\\n"
                "  --calibration-predictions /content/drive/MyDrive/foodmini-v2/artifacts/p6_final/cal_preds.jsonl \\\n"
                "  --usda-reference data/usda_fdc_full_reference.json \\\n"
                "  --train-manifest data/manifests/frozen_v2/nutrition5k_v2_train.jsonl \\\n"
                "  --output-json /content/drive/MyDrive/foodmini-v2/artifacts/p6_final/final_eval_summary.json"
            ),
            code_cell(
                "# 4. Launch llama-server on Q4_K_M (+imatrix) and run 300-image zero-crash soak test\n"
                "import subprocess, time\n"
                "GGUF_DIR = '/content/drive/MyDrive/foodmini-v2/gguf_v2'\n"
                "server = subprocess.Popen([\n"
                "    '/content/llama.cpp/build/bin/llama-server',\n"
                "    '-m', f'{GGUF_DIR}/FoodMini-2B-v2-Q4_K_M.gguf',\n"
                "    '--mmproj', f'{GGUF_DIR}/FoodMini-2B-v2-mmproj-F16.gguf',\n"
                "    '--port', '8091', '-ngl', '99', '-c', '4096', '--parallel', '1',\n"
                "])\n"
                "time.sleep(10)\n"
                "try:\n"
                "    subprocess.run([\n"
                "        'python', 'scripts/run_soak_300.py',\n"
                "        '--manifest', 'data/manifests/frozen_v2/nutrition5k_v2_evaluation.jsonl',\n"
                "        '--count', '300',\n"
                "        '--output', '/content/drive/MyDrive/foodmini-v2/artifacts/p6_final/soak_q4_300.jsonl',\n"
                "    ], check=True)\n"
                "finally:\n"
                "    server.terminate()\n"
            ),
        ],
        accelerator="GPU",
    )

    written: list[Path] = []
    for filename, nb in notebooks.items():
        path = OUT_DIR / filename
        path.write_text(json.dumps(nb, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
        written.append(path)
    return written


def main() -> int:
    paths = build_all()
    print(json.dumps([str(p) for p in paths], indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
