#!/bin/bash
#
# ActionR1 Video Inference Script
# Performs video+text inference using llama.cpp with ActionR1 model
#
# Usage: ./actionr1_video_inference.sh <video_path> <text_prompt>
#

set -e

# Configuration
LLAMA_CPP_DIR="/home/tianyichen/fall/llama.cpp"
PYTHON_VENV="/home/tianyichen/fall/llama.cpp/.venv/bin/python"
MODEL_PATH="/home/tianyichen/fall/actionr1_q4_k_m.gguf"
MMPROJ_PATH="/home/tianyichen/fall/actionr1_mmproj_f16.gguf"
FRAME_EXTRACT_SCRIPT="/home/tianyichen/fall/extract_video_frames.py"
TEMP_FRAMES_DIR="/tmp/actionr1_frames_$$"

# Check arguments
if [ $# -lt 2 ]; then
    echo "Usage: $0 <video_path> <text_prompt>"
    exit 1
fi

VIDEO_PATH="$1"
TEXT_PROMPT="$2"

echo "Extracting frames..."
$PYTHON_VENV "$FRAME_EXTRACT_SCRIPT" "$VIDEO_PATH" -o "$TEMP_FRAMES_DIR" -n 16

echo "Running inference..."
cd "$LLAMA_CPP_DIR"

# Find multimodal binary
if [ -f "build/bin/llama-llava-cli" ]; then
    BINARY="build/bin/llama-llava-cli"
else
    BINARY="build/bin/llama-cli"
fi

# Build image arguments
IMAGE_ARGS=""
for frame in "$TEMP_FRAMES_DIR"/frame_*.jpg; do
    IMAGE_ARGS="$IMAGE_ARGS --image $frame"
done

$BINARY --model "$MODEL_PATH" --mmproj "$MMPROJ_PATH" $IMAGE_ARGS --prompt "$TEXT_PROMPT" --temp 0.7

# Cleanup
rm -rf "$TEMP_FRAMES_DIR"
