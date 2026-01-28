#!/usr/bin/env bash
# Run Action R1 (HumanOmni) on a video with a text prompt.
# Uses 16 evenly-spaced frames (matches config num_frames) and llama-cli.
#
# Requires: ffmpeg, ffprobe, llama-cli (and optionally llama-quantize).
#
# Usage:
#   ./run_actionr1_video.sh <video> "<prompt>" [model_dir]
#
# Examples:
#   ./run_actionr1_video.sh /path/to/001.mp4 "As an action recognition expert; throughout the video, which action conveyed by the characters is the most obvious to you?"
#   ./run_actionr1_video.sh /path/to/001.mp4 "Describe the main action." /path/to/actionr1
#
# Optional env:
#   ACTIONR1_MODEL_DIR     default model dir (if not passed as 3rd arg)
#   ACTIONR1_USE_QUANTIZED set to 1 to use model-Q4_K_M.gguf (quantize first if missing)
#   LLAMA_BUILD_DIR        directory with llama-cli, llama-quantize (default: ../../build/bin)
#   LLAMA_CLI              path to llama-cli or llama-mtmd-cli (overrides LLAMA_BUILD_DIR)
#   FFMPEG / FFPROBE       paths to ffmpeg/ffprobe if not in PATH
#   ACTIONR1_DRY_RUN       set to 1 to extract frames, print the inference command, and exit
#   ACTIONR1_CTX_LEN       context size for inference (default 4096; increase if "memory slot" errors)

set -e
DRY_RUN="${ACTIONR1_DRY_RUN:-0}"
CTX_LEN="${ACTIONR1_CTX_LEN:-4096}"

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
LLAMA_ROOT="$(cd "$SCRIPT_DIR/../../.." && pwd)"
VIDEO="$1"
PROMPT="${2:?Usage: $0 <video> \"<prompt>\" [model_dir]}"
MODEL_DIR="${3:-${ACTIONR1_MODEL_DIR}}"
if [[ -z "$MODEL_DIR" ]]; then
  # Default: actionr1 next to llama.cpp (e.g. fall/actionr1 when fall/llama.cpp)
  MODEL_DIR="$LLAMA_ROOT/../actionr1"
fi
if [[ ! -d "$MODEL_DIR" ]]; then
  echo "ERR: Model dir not found: $MODEL_DIR. Pass as 3rd arg or set ACTIONR1_MODEL_DIR." >&2
  exit 1
fi
BUILD_DIR="${LLAMA_BUILD_DIR:-$LLAMA_ROOT/build/bin}"
# Prefer llama-mtmd-cli for single-turn image+prompt (exits after one response)
if [[ -z "$LLAMA_CLI" ]]; then
  if [[ -x "$BUILD_DIR/llama-mtmd-cli" ]]; then
    CLI="$BUILD_DIR/llama-mtmd-cli"
  else
    CLI="$BUILD_DIR/llama-cli"
  fi
else
  CLI="$LLAMA_CLI"
fi
QUANTIZE="${LLAMA_QUANTIZE:-$BUILD_DIR/llama-quantize}"
USE_QUANTIZED="${ACTIONR1_USE_QUANTIZED:-0}"
NUM_FRAMES=3
SIZE=224

# Model paths
if [[ "$USE_QUANTIZED" == "1" ]]; then
  LLM_GGUF="$MODEL_DIR/model-Q4_K_M.gguf"
else
  LLM_GGUF="$MODEL_DIR/model.gguf"
fi
MMPROJ="$MODEL_DIR/mmproj-model-f16.gguf"

FFMPEG="${FFMPEG:-ffmpeg}"
FFPROBE="${FFPROBE:-ffprobe}"
run_ffmpeg_ok() {
  if [[ "$1" == */* ]]; then
    [[ -x "$1" ]]
  else
    command -v "$1" &>/dev/null
  fi
}
if ! run_ffmpeg_ok "$FFMPEG"; then
  echo "ERR: ffmpeg not found. Install via: apt install ffmpeg" >&2
  echo "     Or set FFMPEG=/path/to/ffmpeg" >&2
  exit 1
fi
if ! run_ffmpeg_ok "$FFPROBE"; then
  echo "ERR: ffprobe not found. Install ffmpeg (apt install ffmpeg) or set FFPROBE=/path/to/ffprobe" >&2
  exit 1
fi
if [[ ! -f "$VIDEO" ]]; then
  echo "ERR: Video not found: $VIDEO" >&2
  exit 1
fi
if [[ ! -f "$LLM_GGUF" ]]; then
  if [[ "$USE_QUANTIZED" == "1" ]]; then
    echo "Quantized model not found. Creating model-Q4_K_M.gguf..."
    if [[ ! -f "$MODEL_DIR/model.gguf" ]]; then
      echo "ERR: $MODEL_DIR/model.gguf missing. Run convert_humanomni_to_gguf.sh first." >&2
      exit 1
    fi
    "$QUANTIZE" "$MODEL_DIR/model.gguf" "$LLM_GGUF" Q4_K_M
  else
    echo "ERR: $LLM_GGUF not found. Run convert_humanomni_to_gguf.sh first." >&2
    exit 1
  fi
fi
if [[ ! -f "$MMPROJ" ]]; then
  echo "ERR: $MMPROJ not found. Run convert_humanomni_to_gguf.sh first." >&2
  exit 1
fi
if [[ ! -x "$CLI" ]]; then
  echo "ERR: llama-cli / llama-mtmd-cli not found: $CLI" >&2
  echo "     Build llama.cpp (with mtmd), then set LLAMA_BUILD_DIR or LLAMA_CLI." >&2
  exit 1
fi

FRAME_DIR="$(mktemp -d)"
trap 'rm -rf "$FRAME_DIR"' EXIT

TOTAL_FRAMES=$("$FFPROBE" -v error -count_frames -select_streams v:0 \
  -show_entries stream=nb_read_frames -of csv=p=0 "$VIDEO")

STEP=$(( TOTAL_FRAMES / NUM_FRAMES ))
(( STEP < 1 )) && STEP=1

"$FFMPEG" -y -i "$VIDEO" \
  -vf "select='not(mod(n,$STEP))',scale=$SIZE:$SIZE:force_original_aspect_ratio=decrease,\
pad=$SIZE:$SIZE:(ow-iw)/2:(oh-ih)/2" \
  -vsync vfr \
  "$FRAME_DIR/frame_%02d.jpg"

# Collect frame_00 .. frame_15 (or frame_01 .. frame_16) in order
FRAMES=()
for i in $(seq -w 0 $((NUM_FRAMES - 1))); do
  f="$FRAME_DIR/frame_${i}.jpg"
  [[ -f "$f" ]] && FRAMES+=("$f")
done
if [[ ${#FRAMES[@]} -lt NUM_FRAMES ]]; then
  for i in $(seq 1 "$NUM_FRAMES"); do
    f="$FRAME_DIR/frame_$(printf '%02d' "$i").jpg"
    [[ -f "$f" ]] && FRAMES+=("$f")
  done
fi
if [[ ${#FRAMES[@]} -lt NUM_FRAMES ]]; then
  echo "ERR: Could not extract $NUM_FRAMES frames. Got ${#FRAMES[@]}." >&2
  exit 1
fi
IMAGES_CSV="$(IFS=,; echo "${FRAMES[*]:0:$NUM_FRAMES}")"

echo "==> Running $(basename "$CLI") (model: $LLM_GGUF, mmproj: $MMPROJ)"
echo "==> Prompt: $PROMPT"
if [[ "$DRY_RUN" == "1" ]]; then
  trap - EXIT
  echo ""
  echo "Dry run. Inference command (copy-paste to run manually):"
  echo ""
  if [[ "$(basename "$CLI")" == "llama-mtmd-cli" ]]; then
    echo "  $CLI -m \"$LLM_GGUF\" --mmproj \"$MMPROJ\" --image \"$IMAGES_CSV\" -p \"$PROMPT\" -c $CTX_LEN -ngl 99"
  else
    echo "  $CLI -m \"$LLM_GGUF\" --mmproj \"$MMPROJ\" --image \"$IMAGES_CSV\" -p \"$PROMPT\" -c $CTX_LEN -ngl 99 -st"
  fi
  echo ""
  echo "Frames (for --image) saved in: $FRAME_DIR"
  exit 0
fi
run_mtmd() {
  "$CLI" -m "$LLM_GGUF" --mmproj "$MMPROJ" \
    --image "$IMAGES_CSV" \
    -p "$PROMPT" \
    -c "$CTX_LEN" \
    -ngl 99 \
    "$@"
}
if [[ "$(basename "$CLI")" == "llama-mtmd-cli" ]]; then
  run_mtmd
else
  run_mtmd -st
fi
