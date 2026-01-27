#!/usr/bin/env bash
# Convert a HumanOmni checkpoint (e.g. actionr1) to LLM GGUF + mmproj GGUF.
# Requires: python3, torch, safetensors, sentencepiece, gguf, transformers.
# From llama.cpp root: uv pip install torch safetensors sentencepiece; uv pip install -e gguf-py transformers.
#
# Usage: ./convert_humanomni_to_gguf.sh /path/to/actionr1
#
# Creates:
#   <dir>/model.gguf         - Qwen2 LLM only
#   <dir>/mmproj-model-*.gguf - SigLIP + humanomni projector
#
# Then: llama-cli -m <dir>/model.gguf --mmproj <dir>/mmproj-model-f16.gguf ...

set -e
SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
LLAMA_ROOT="$(cd "$SCRIPT_DIR/../../.." && pwd)"
MODEL_DIR="$(cd "$1" && pwd)"

PY="${UV_RUN_PY:-python3}"

echo "==> HumanOmni checkpoint: $MODEL_DIR"
echo "==> Step 1: Surgery (extract vision + mm_projector)"
"$PY" "$SCRIPT_DIR/humanomni_surgery.py" -m "$MODEL_DIR"

VISION_DIR="$MODEL_DIR/vision_extract"
PROJ_BIN="$MODEL_DIR/mm_projector.bin"
echo "==> Step 2: Convert LLM to GGUF"
"$PY" "$LLAMA_ROOT/convert_hf_to_gguf.py" "$MODEL_DIR" --outfile "$MODEL_DIR/model.gguf" --outtype f16

echo "==> Step 3: Convert vision+projector to mmproj GGUF"
"$PY" "$SCRIPT_DIR/convert_image_encoder_to_gguf.py" \
  -m "$VISION_DIR" \
  --llava-projector "$PROJ_BIN" \
  --projector-type humanomni \
  --clip-model-is-siglip \
  -o "$MODEL_DIR"

echo "==> Done. Run:"
echo "    llama-cli -m $MODEL_DIR/model.gguf --mmproj $MODEL_DIR/mmproj-model-f16.gguf ..."
