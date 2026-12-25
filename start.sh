#!/bin/bash
set -euo pipefail
export TORCH_CUDA_ARCH_LIST="9.0"
export CUDA_ARCH="90"
export PYTORCH_CUDA_ALLOC_CONF="expandable_segments:True"
cd /workspace/ComfyUI
if [[ ! -d /runpod-volume/ComfyUI/models ]]; then
    echo "[startup] Missing /runpod-volume/ComfyUI/models" >&2
    exit 1
fi
exec python -u rp_handler.py
