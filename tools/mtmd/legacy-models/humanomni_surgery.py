#!/usr/bin/env python3
"""
Extract vision tower and mm_projector from a HumanOmni checkpoint (e.g. actionr1)
so you can run convert_image_encoder_to_gguf.py and convert_hf_to_gguf.py.

Usage:
  python humanomni_surgery.py -m /path/to/actionr1

Creates:
  - <model_dir>/vision_extract/   : HF-style SigLIP dir (config.json + model.safetensors)
  - <model_dir>/mm_projector.bin  : face-branch MLP only (mm.0, mm.2) for humanomni mmproj

Then:
  1. convert_hf_to_gguf.py <model_dir> --outfile model.gguf ...
  2. convert_image_encoder_to_gguf.py -m <model_dir>/vision_extract \\
       --llava-projector <model_dir>/mm_projector.bin --projector-type humanomni \\
       --clip-model-is-siglip -o <model_dir>
  3. llama-cli -m model.gguf --mmproj <model_dir>/mmproj-model-*.gguf ...
"""

from __future__ import annotations

import argparse
import json
import os
from pathlib import Path

import torch
from safetensors import safe_open
from safetensors.torch import save_file


# Strip this so we keep "vision_model.*" (SiglipVisionModel state_dict)
VISION_PREFIX = "model.vision_tower.vision_tower."
FACE_PREFIX = "model.mm_projector.mlp_2xgelu_face."


def load_checkpoint(path: Path) -> dict[str, torch.Tensor]:
    p = path / "model.safetensors"
    if not p.exists():
        raise FileNotFoundError(f"Expected {p}")
    out = {}
    with safe_open(p, framework="pt", device="cpu") as f:
        for k in f.keys():
            out[k] = f.get_tensor(k).clone()
    return out


def main() -> None:
    ap = argparse.ArgumentParser(description="Extract vision + mm_projector from HumanOmni checkpoint")
    ap.add_argument("-m", "--model-dir", type=Path, required=True, help="Path to HumanOmni checkpoint (e.g. actionr1)")
    args = ap.parse_args()
    model_dir = args.model_dir.resolve()
    if not model_dir.is_dir():
        raise SystemExit(f"Not a directory: {model_dir}")

    print(f"Loading checkpoint from {model_dir} ...")
    checkpoint = load_checkpoint(model_dir)

    # 1. Vision extract
    vision_keys = [k for k in checkpoint if k.startswith(VISION_PREFIX) and "vision_model." in k]
    if not vision_keys:
        raise SystemExit(f"No keys matching '{VISION_PREFIX}*vision_model.*' found")
    vision_out = {}
    for k in vision_keys:
        new_k = k[len(VISION_PREFIX) :]
        vision_out[new_k] = checkpoint[k]
    vision_dir = model_dir / "vision_extract"
    vision_dir.mkdir(parents=True, exist_ok=True)
    vision_sf = vision_dir / "model.safetensors"
    save_file(vision_out, str(vision_sf))
    print(f"Saved {len(vision_out)} vision tensors to {vision_sf}")

    # SigLIP vision config: infer from checkpoint. patch_embed is (768, 3, 16, 16) -> patch_size 16.
    v_cfg = {
        "architectures": ["SiglipVisionModel"],
        "model_type": "siglip_vision_model",
        "hidden_size": 768,
        "image_size": 224,
        "intermediate_size": 3072,
        "num_attention_heads": 12,
        "num_hidden_layers": 12,
        "patch_size": 16,
        "layer_norm_eps": 1e-6,
        "hidden_act": "gelu",
        "torch_dtype": "float32",
    }
    # convert_image_encoder expects vision_config and text_config when not --vision-only;
    # we only have vision. Add dummy text_config to avoid KeyError (unused when llava-projector).
    cfg = {**v_cfg, "vision_config": v_cfg, "text_config": {"hidden_size": 768}}
    cfg_path = vision_dir / "config.json"
    with open(cfg_path, "w") as f:
        json.dump(cfg, f, indent=2)
    print(f"Wrote {cfg_path}")

    # 2. mm_projector face branch only (mlp_2xgelu_face -> 0, 2 for humanomni mm.0 / mm.2)
    face_keys = [f"{FACE_PREFIX}{i}.{s}" for i in (0, 2) for s in ("weight", "bias")]
    missing = [k for k in face_keys if k not in checkpoint]
    if missing:
        raise SystemExit(f"Missing mm_projector face keys: {missing}")
    proj = {
        f"{i}.{s}": checkpoint[f"{FACE_PREFIX}{i}.{s}"].float().clone()
        for i in (0, 2) for s in ("weight", "bias")
    }
    bin_path = model_dir / "mm_projector.bin"
    torch.save(proj, bin_path)
    print(f"Saved mm_projector (face branch) to {bin_path}")

    print("\nNext steps:")
    print(f"  1. convert_hf_to_gguf.py {model_dir} --outfile model.gguf ...")
    print(f"  2. convert_image_encoder_to_gguf.py -m {vision_dir} \\")
    print(f"       --llava-projector {bin_path} --projector-type humanomni \\")
    print(f"       --clip-model-is-siglip -o {model_dir}")
    print(f"  3. llama-cli -m model.gguf --mmproj <mmproj-*.gguf> ...")


if __name__ == "__main__":
    main()
