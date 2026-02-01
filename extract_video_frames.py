#!/usr/bin/env python3
"""
Extract frames from video for ActionR1 inference
Mimics the frame extraction logic from humanomni/mm_utils.py
"""
import os
import argparse
import numpy as np
from PIL import Image
from decord import VideoReader, cpu
import sys

def frame_sample(duration, mode='uniform', num_frames=16, fps=None):
    """Sample frame indices from video duration"""
    if mode == 'uniform':
        # Uniform sampling
        if duration <= num_frames:
            return list(range(duration))
        else:
            step = duration / num_frames
            return [int(i * step) for i in range(num_frames)]
    elif mode == 'fps':
        # FPS-based sampling
        step = int(fps / fps)  # Usually 1
        return list(range(0, duration, step))[:num_frames]
    else:
        raise ValueError(f"Unsupported mode: {mode}")

def extract_frames(video_path, output_dir, num_frames=16, start_sec=None, end_sec=None):
    """
    Extract frames from video file
    
    Args:
        video_path: Path to input video
        output_dir: Directory to save extracted frames
        num_frames: Number of frames to extract (default: 16)
        start_sec: Start time in seconds (optional)
        end_sec: End time in seconds (optional)
    """
    # Create output directory
    os.makedirs(output_dir, exist_ok=True)
    
    # Load video
    print(f"Loading video: {video_path}")
    vreader = VideoReader(video_path, ctx=cpu(0), num_threads=1)
    fps = vreader.get_avg_fps()
    num_frames_in_video = len(vreader)
    
    print(f"Video info:")
    print(f"  FPS: {fps:.2f}")
    print(f"  Total frames: {num_frames_in_video}")
    print(f"  Duration: {num_frames_in_video / fps:.2f} seconds")
    
    # Determine frame range
    f_start = 0 if start_sec is None else max(int(start_sec * fps) - 1, 0)
    f_end = num_frames_in_video - 1 if end_sec is None else min(int(end_sec * fps) - 1, num_frames_in_video - 1)
    frame_indices = list(range(f_start, f_end + 1))
    
    # Sample frames uniformly
    duration = len(frame_indices)
    sampled_indices = [frame_indices[i] for i in frame_sample(duration, mode='uniform', num_frames=num_frames)]
    
    print(f"Extracting {len(sampled_indices)} frames...")
    print(f"  Frame indices: {sampled_indices}")
    
    # Extract and save frames
    frames = vreader.get_batch(sampled_indices).asnumpy()
    
    frame_paths = []
    for idx, frame in enumerate(frames):
        # Convert from RGB numpy array to PIL Image
        img = Image.fromarray(frame)
        
        # Save frame
        output_path = os.path.join(output_dir, f"frame_{idx:03d}.jpg")
        img.save(output_path, quality=95)
        frame_paths.append(output_path)
        
    print(f"✓ Saved {len(frame_paths)} frames to: {output_dir}")
    
    # Print frame list for llama.cpp
    print(f"\nFrame paths for llama.cpp:")
    for path in frame_paths:
        print(f"  {path}")
    
    return frame_paths

def main():
    parser = argparse.ArgumentParser(description="Extract video frames for ActionR1 inference")
    parser.add_argument("video_path", help="Path to input video file")
    parser.add_argument("--output-dir", "-o", default="/tmp/actionr1_frames", 
                        help="Output directory for frames (default: /tmp/actionr1_frames)")
    parser.add_argument("--num-frames", "-n", type=int, default=16,
                        help="Number of frames to extract (default: 16)")
    parser.add_argument("--start", "-s", type=float, default=None,
                        help="Start time in seconds")
    parser.add_argument("--end", "-e", type=float, default=None,
                        help="End time in seconds")
    
    args = parser.parse_args()
    
    if not os.path.exists(args.video_path):
        print(f"Error: Video file not found: {args.video_path}", file=sys.stderr)
        sys.exit(1)
    
    extract_frames(args.video_path, args.output_dir, args.num_frames, args.start, args.end)

if __name__ == "__main__":
    main()
