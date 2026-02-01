#!/bin/bash
# Simple ActionR1 Video Inference
# Usage: ./actionr1_inference_simple.sh <video_path> <prompt>

set -e

VIDEO="$1"
PROMPT="${2:-As an action recognition expert; throughout the video, which action conveyed by the characters is the most obvious to you?}"
FRAMES_DIR="/tmp/actionr1_frames_$$"

if [ -z "$VIDEO" ]; then
    echo "Usage: $0 <video_path> [prompt]"
    echo "Example: $0 /home/tianyichen/fall/001.mp4 \"What is happening?\""
    exit 1
fi

echo "=== ActionR1 Video Inference ==="
echo "Video: $VIDEO"
echo "Prompt: $PROMPT"
echo ""

# Extract 16 frames
echo "[1/2] Extracting frames..."
/home/tianyichen/fall/extract_video_frames_ffmpeg.sh "$VIDEO" "$FRAMES_DIR" 8

# Build comma-separated frame list
FRAMES=$(ls "$FRAMES_DIR"/frame_*.jpg | tr '\n' ',' | sed 's/,$//')

# Run inference
echo ""
echo "[2/2] Running inference..."
echo "================================================"

cd /home/tianyichen/fall/llama.cpp
./build/bin/llama-mtmd-cli \
    -m /home/tianyichen/fall/actionr1_f16.gguf \
    --mmproj /home/tianyichen/fall/actionr1_mmproj_f16.gguf \
    --image "$FRAMES" \
    -p "<video>
$PROMPT" \
    --temp 0.7 \
    -n 256 \
    --ctx-size 4096 \
    -ngl 0

echo ""
echo "================================================"

# Cleanup
rm -rf "$FRAMES_DIR"
echo "✓ Inference complete"
