#!/usr/bin/env bash
# =============================================================================
# Action R1 完整流水线：HF checkpoint -> GGUF 转换 -> 量化（可选）-> 视频推理
# =============================================================================
#
# 前置要求：
#   - Python3, torch, safetensors, sentencepiece, gguf, transformers
#     (llama.cpp 根目录) uv pip install torch safetensors sentencepiece
#     uv pip install -e gguf-py transformers
#   - ffmpeg, ffprobe（视频推理时）
#   - 已编译 llama.cpp：llama-mtmd-cli, llama-quantize
#
# 用法：
#   ./ACTION_R1_FULL_PIPELINE.sh <hf_checkpoint_dir> [video.mp4 "prompt"]
#
# 示例：
#   ./ACTION_R1_FULL_PIPELINE.sh /path/to/actionr1
#   ./ACTION_R1_FULL_PIPELINE.sh /path/to/actionr1 /path/to/video.mp4 "As an action expert; what is the most obvious action?"
#
# 可选环境变量：
#   ACTIONR1_USE_QUANTIZED=1  使用 Q4_K_M 量化 LLM（默认用 f16）
#   FFMPEG, FFPROBE            ffmpeg/ffprobe 路径（若不在 PATH）
#   LD_LIBRARY_PATH            ffmpeg 库路径（若用自编译 ffmpeg）
# =============================================================================

set -e

HF_DIR="${1:?Usage: $0 <hf_checkpoint_dir> [video.mp4 \"prompt\"]}"
VIDEO="${2:-}"
PROMPT="${3:-}"
USE_QUANTIZED="${ACTIONR1_USE_QUANTIZED:-0}"

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
LLAMA_ROOT="$(cd "$SCRIPT_DIR/../../.." && pwd)"
BUILD_DIR="${LLAMA_BUILD_DIR:-$LLAMA_ROOT/build/bin}"
PY="${UV_RUN_PY:-python3}"

# -----------------------------------------------------------------------------
# Step 1: Surgery（提取 vision + mm_projector）
# -----------------------------------------------------------------------------
echo "==> Step 1: Surgery (vision_extract + mm_projector.bin)"
"$PY" "$SCRIPT_DIR/humanomni_surgery.py" -m "$HF_DIR"

VISION_DIR="$HF_DIR/vision_extract"
PROJ_BIN="$HF_DIR/mm_projector.bin"

# -----------------------------------------------------------------------------
# Step 2: LLM -> GGUF (f16)
# -----------------------------------------------------------------------------
echo "==> Step 2: Convert LLM to GGUF (f16)"
"$PY" "$LLAMA_ROOT/convert_hf_to_gguf.py" "$HF_DIR" \
  --outfile "$HF_DIR/model.gguf" \
  --outtype f16

# -----------------------------------------------------------------------------
# Step 3: Vision + Projector -> mmproj GGUF
# -----------------------------------------------------------------------------
echo "==> Step 3: Convert vision+projector to mmproj GGUF"
"$PY" "$SCRIPT_DIR/convert_image_encoder_to_gguf.py" \
  -m "$VISION_DIR" \
  --llava-projector "$PROJ_BIN" \
  --projector-type humanomni \
  --clip-model-is-siglip \
  -o "$HF_DIR"

# -----------------------------------------------------------------------------
# Step 4 (可选): 量化 LLM -> Q4_K_M
# -----------------------------------------------------------------------------
if [[ "$USE_QUANTIZED" == "1" ]]; then
  echo "==> Step 4: Quantize LLM to Q4_K_M"
  "$BUILD_DIR/llama-quantize" \
    "$HF_DIR/model.gguf" \
    "$HF_DIR/model-Q4_K_M.gguf" \
    Q4_K_M
  LLM_GGUF="$HF_DIR/model-Q4_K_M.gguf"
else
  LLM_GGUF="$HF_DIR/model.gguf"
fi

MMPROJ="$HF_DIR/mmproj-model-f16.gguf"
echo ""
echo "==> Convert 完成."
echo "    LLM:    $LLM_GGUF"
echo "    mmproj: $MMPROJ"
echo ""

# -----------------------------------------------------------------------------
# Step 5 (可选): 视频推理
# -----------------------------------------------------------------------------
if [[ -n "$VIDEO" && -n "$PROMPT" ]]; then
  echo "==> Step 5: Video inference"
  export ACTIONR1_MODEL_DIR="$HF_DIR"
  export ACTIONR1_USE_QUANTIZED="$USE_QUANTIZED"
  [[ -n "${LD_LIBRARY_PATH:-}" ]] && export LD_LIBRARY_PATH
  [[ -n "${FFMPEG:-}" ]] && export FFMPEG
  [[ -n "${FFPROBE:-}" ]] && export FFPROBE
  "$SCRIPT_DIR/run_actionr1_video.sh" "$VIDEO" "$PROMPT" "$HF_DIR"
else
  echo "==> 跳过视频推理（未提供 video + prompt）"
  echo "    运行推理示例："
  echo "      ACTIONR1_MODEL_DIR=$HF_DIR $SCRIPT_DIR/run_actionr1_video.sh \\"
  echo "        /path/to/video.mp4 \"Your prompt here\""
  if [[ "$USE_QUANTIZED" != "1" ]]; then
    echo "    或使用量化模型："
    echo "      ACTIONR1_USE_QUANTIZED=1 ACTIONR1_MODEL_DIR=$HF_DIR $SCRIPT_DIR/run_actionr1_video.sh \\"
    echo "        /path/to/video.mp4 \"Your prompt\""
  fi
fi
