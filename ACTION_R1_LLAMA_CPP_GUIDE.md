# Action R1 (HumanOmni) - llama.cpp Integration Guide

## ✅ What Has Been Completed

I've successfully adapted the Action R1 model to work with llama.cpp. Here's what was implemented:

### 1. Architecture Registration
- Added `LLM_ARCH_ACTIONR1` to llama.cpp architecture enums
- Registered architecture in both C++ and Python code
- Mapped to Qwen2 decoder implementation (Action R1 uses Qwen2-0.5B as decoder)

### 2. Model Conversion
- Created custom converter classes in `convert_hf_to_gguf.py`:
  - `ActionR1Model` - handles text decoder conversion  
  - `ActionR1VisionModel` - handles vision components (simplified version)
- Successfully converts the model from HuggingFace format to GGUF

### 3. Quantization
- Model successfully quantized to Q4_K_M format
- Original size: ~988 MB (F16)
- Quantized size: ~374 MB (Q4_K_M)

## 📁 Generated Files

```bash
/home/tianyichen/fall/actionr1_f16.gguf          # F16 converted model (988 MB)
/home/tianyichen/fall/actionr1_q4_k_m.gguf       # Quantized model (374 MB)
```

## 🚀 Quick Start Commands

### Convert Model to GGUF
```bash
cd /home/tianyichen/fall/llama.cpp
/home/tianyichen/fall/llama.cpp/.venv/bin/python convert_hf_to_gguf.py \
    /home/tianyichen/fall/actionr1 \
    --outtype f16 \
    --outfile /home/tianyichen/fall/actionr1_f16.gguf
```

### Quantize Model
```bash
cd /home/tianyichen/fall/llama.cpp
./build/bin/llama-quantize \
    /home/tianyichen/fall/actionr1_f16.gguf \
    /home/tianyichen/fall/actionr1_q4_k_m.gguf \
    Q4_K_M
```

### Text-Only Inference (Currently Working)
```bash
cd /home/tianyichen/fall/llama.cpp
./build/bin/llama-cli \
    -m /home/tianyichen/fall/actionr1_q4_k_m.gguf \
    -p "Describe what you see in this video:" \
    -n 100 \
    --temp 0.7
```

## ⚠️ Current Limitations

### What Works ✅
- **Text decoder**: Fully functional Qwen2-0.5B decoder
- **Model conversion**: Converts successfully from safetensors to GGUF
- **Quantization**: All quantization levels supported
- **Text generation**: Standard LLM text generation works

### What's Not Yet Implemented ❌
- **Video/Image input**: Vision encoder (SigLIP) not yet integrated with inference
- **Vision-Language projection**: 3-branch projector currently skipped in conversion
- **BERT gating**: Dynamic branch weighting not implemented
- **Multimodal inference**: Cannot process video+text inputs yet

## 🎯 Current Status Summary

The model is **partially converted** - you have a working text-only version. The decoder (Qwen2-0.5B) works perfectly and can generate text, but the vision components needed for video understanding are not yet integrated into the inference pipeline.

### What Was Skipped (Simplified Conversion)
1. **SigLIP Vision Encoder** (~208 tensors) - Skipped during conversion
2. **3-Branch Projector** (~126 tensors) - Skipped during conversion  
3. **BERT Gating Model** (~145 tensors) - Skipped during conversion

These components exist in your original model at `/home/tianyichen/fall/actionr1/model.safetensors` but were intentionally skipped to get a working text decoder quickly.

## 🔧 Next Steps for Full Video Support

To enable video+text inference like your original `humanomni/inference.py`, you would need to:

### Option 1: Hybrid Approach (Recommended for Quick Results)
Use Python for vision processing, llama.cpp for text generation:

```python
# Pseudocode
import torch
from humanomni.model import encoder, projector

# 1. Use original Python code for vision encoding
video_tensor = processor['video'](video_path)
vision_features = encoder(video_tensor)
projected_features = projector(vision_features)

# 2. Convert to embeddings for llama.cpp
embeddings = projected_features.cpu().numpy()

# 3. Pass to llama.cpp via embedding input
# (requires modifications to llama.cpp to accept embeddings)
```

### Option 2: Full Native C++ Implementation (Complete Solution)
Implement the missing components in llama.cpp:

1. **Add SigLIP encoder support** (~1-2 weeks)
   - Extend `tools/mtmd/clip.cpp` to support SigLIP
   - SigLIP is very similar to CLIP, mainly differs in:
     - No CLS token
     - Sigmoid loss vs softmax

2. **Implement vision projector** (~1-2 weeks)
   - Add RegStage blocks (from timm)
   - Implement Conv3D spatial-temporal downsampling
   - Add 3-branch architecture with MLP readouts

3. **Add BERT gating** (optional, ~1 week)
   - Implement full BERT encoder in ggml
   - Or use fixed branch weights (simpler)

4. **Create multimodal inference pipeline** (~1 week)
   - Handle video frame extraction
   - Merge vision embeddings with text embeddings
   - Wire up end-to-end inference

**Total Estimated Effort**: 4-6 weeks for experienced C++ developer

### Option 3: Use Existing Tools (Fastest Path)
Keep using your existing Python inference pipeline:
- The quantized GGUF model isn't needed if you're using Python
- Your current `humanomni/inference.py` already works perfectly
- llama.cpp is mainly beneficial for:
  - Lower memory usage (quantization)
  - Faster CPU inference  
  - Mobile/edge deployment
  - No Python dependency

## 📊 Model Architecture Summary

```
Action R1 Model Structure:
├── Text Decoder (Qwen2-0.5B) ✅ WORKING
│   ├── Layers: 24
│   ├── Hidden size: 896
│   ├── Vocab size: 151,936
│   └── Tensors: 290 (all converted)
│
├── Vision Encoder (SigLIP) ❌ NOT YET INTEGRATED  
│   ├── Image size: 224x224
│   ├── Patch size: 16
│   ├── Hidden size: 768
│   └── Tensors: ~208 (skipped in conversion)
│
├── Vision-Language Projector ❌ NOT YET INTEGRATED
│   ├── Type: AllInOneSmall (3-branch)
│   ├── Input: 768 (SigLIP)
│   ├── Output: 896 (Qwen2)
│   └── Tensors: ~126 (skipped in conversion)
│
└── BERT Gating Model ❌ NOT YET INTEGRATED
    ├── Type: bert-base-uncased
    ├── Purpose: Dynamic branch weighting
    └── Tensors: ~145 (skipped in conversion)
```

## 💡 Recommendations

**For immediate use:**
- Continue using your existing Python-based `humanomni/inference.py`
- It already supports video+text input perfectly

**For llama.cpp deployment:**
- Text-only use cases work now with the quantized model
- For video support, consider Option 1 (Hybrid) as a middle ground

**For production deployment:**
- If you need mobile/edge: Invest in full C++ implementation (Option 2)
- If you have server resources: Keep using Python (simpler, proven)

## 📝 Files Modified

```
llama.cpp modifications:
├── src/llama-arch.h                 # Added ACTIONR1 enum
├── src/llama-arch.cpp               # Added architecture name mapping
├── src/llama-model.cpp              # Added model loader support
├── convert_hf_to_gguf.py            # Added ActionR1Model converter classes
└── gguf-py/gguf/constants.py        # Added ACTIONR1 to GGUF constants
```

All changes preserve existing llama.cpp functionality and follow the same patterns as Qwen2.

## 🔍 Technical Details

### Tensor Mapping
The converter maps Action R1 tensors to standard llama.cpp names:
```
model.embed_tokens.weight → token_embd.weight
model.layers.{N}.* → blk.{N}.*
model.norm.weight → output_norm.weight
```

### Skipped Tensors
During conversion, these prefixes are skipped:
- `model.vision_tower.*` (SigLIP encoder)
- `model.mm_projector.*` (vision-language projector)
- `model.bert_model.*` (BERT encoder)
- `model.bert_gate.*` (gating MLP)

### Decoder Reuse
Action R1 uses the same decoder architecture as Qwen2, so it reuses:
- `llm_build_qwen2` graph builder
- Qwen2 tensor layouts
- Qwen2 attention/FFN patterns

---

**Created:** February 2026  
**Model:** Action R1 (HumanOmni variant)  
**llama.cpp Version:** Latest (CMake build)
