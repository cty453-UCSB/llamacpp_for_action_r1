#!/bin/bash
# Extract frames from video using ffmpeg
# Usage: ./extract_video_frames_ffmpeg.sh <video_path> <output_dir> [num_frames]

VIDEO_PATH="$1"
OUTPUT_DIR="${2:-/tmp/actionr1_frames}"
NUM_FRAMES="${3:-16}"

if [ -z "$VIDEO_PATH" ]; then
    echo "Usage: $0 <video_path> [output_dir] [num_frames]"
    exit 1
fi

mkdir -p "$OUTPUT_DIR"

# Get video duration and calculate frame rate for uniform sampling
DURATION=$(ffprobe -v error -show_entries format=duration -of default=noprint_wrappers=1:nokey=1 "$VIDEO_PATH")
FPS=$(echo "scale=2; $NUM_FRAMES / $DURATION" | bc)

echo "Extracting $NUM_FRAMES frames from $VIDEO_PATH..."
ffmpeg -i "$VIDEO_PATH" -vf "fps=$FPS,scale=224:224:force_original_aspect_ratio=increase,crop=224:224" \
    "$OUTPUT_DIR/frame_%03d.jpg" -y -loglevel warning

EXTRACTED=$(ls -1 "$OUTPUT_DIR"/frame_*.jpg 2>/dev/null | wc -l)
echo "✓ Extracted $EXTRACTED frames to $OUTPUT_DIR"
ls -1 "$OUTPUT_DIR"/frame_*.jpg | head -n $NUM_FRAMES
