# Numerical Correctness: HumanOmni vs LLaMA / SigLIP / Other MLLMs

This document compares the **attention, MLP, normalization, and positional encoding** of the HumanOmni adaptation (Qwen2 LLM + SigLIP vision + face-branch MLP projector) against vanilla LLaMA, other MLLMs in llama.cpp (LLaVA, InternVL, Qwen2-VL, MiniCPM-V, etc.), and the reference HuggingFace implementations. It summarizes the C++ and conversion changes made for numerical match.

---

## 0. HumanOmni vs other MLLMs in llama.cpp

| Aspect | HumanOmni | LLaVA | InternVL | Qwen2-VL | MiniCPM-V |
|--------|-----------|-------|----------|----------|-----------|
| **Vision** | SigLIP, patch-only | CLIP ViT, class token | CLIP / 6B ViT (RMSNorm) | Custom ViT + **M-RoPE** | SigLIP, patch-only |
| **Position (vision)** | Learned 1D | Learned 1D | Learned 1D | **M-RoPE** on Q,K | Learned 1D |
| **Norm (vision)** | LayerNorm | LayerNorm | LayerNorm or RMSNorm | LayerNorm / RMS | LayerNorm |
| **FFN (vision)** | GELU erf | GELU (tanh) / config | GELU | GELU | GELU / config |
| **Projector** | MLP (face), GELU erf | MLP, GELU | Pre-norm + MLP, GELU | Merger + FFN | Resampler (cross-attn) |
| **LLM** | Qwen2 | Various | Various | Qwen2-VL (merger) | Various |

HumanOmni shares the **LLaVA-style** ViT + MLP projector flow (`clip_graph_llava`), but uses **SigLIP** weights (no class token), **GELU erf** in vision FFN and projector, and **post_layernorm** on the encoder output before the projector. Classic LLaVA skips post_ln and often uses an intermediate layer; we apply it for SigLIP.

---

## 1. LLM (Qwen2) vs vanilla LLaMA

HumanOmni uses a **Qwen2** decoder, not LLaMA. The GGUF is exported as `MODEL_ARCH.QWEN2` and built via `llm_build_qwen2` in `src/models/qwen2.cpp`.

| Component | LLaMA | Qwen2 (HumanOmni) | llama.cpp |
|-----------|--------|-------------------|-----------|
| **Norm** | RMSNorm | RMSNorm | `build_norm(..., LLM_NORM_RMS)` → `ggml_rms_norm` + scale. Formula: `x * w / sqrt(mean(x²) + ε)` with `rms_norm_eps` = 1e-6. |
| **Attention** | RoPE, scale 1/√d | Same | `ggml_rope_ext` with `freq_base` (rope_theta), `freq_scale`. Qwen2 uses `rope_theta` = 1e6 (from GGUF). No `rope_factors` (unlike LLaMA 3). |
| **Q/K/V** | Optional bias | Bias | `bq`, `bk`, `bv` used in Qwen2 build. |
| **Attention scale** | 1/√(n_embd_head) | Same | `kq_scale = 1.0f / sqrtf(n_embd_head)` in `build_attn`. |
| **QK norm** | LLaMA 4 only | None | Not used for Qwen2. |
| **FFN** | SwiGLU | SwiGLU | `build_ffn(..., LLM_FFN_SILU, LLM_FFN_PAR)` → `ggml_swiglu_split`. No FFN biases. |
| **RoPE** | θ=1e4 typical | θ=1e6 | `rope_freq_base` from GGUF (`llama.rope.freq_base`). |

**Conclusion:** The Qwen2 build and shared graph (RMSNorm, RoPE, attention, SwiGLU) already match the intended math. No kernel changes were required for the LLM.

---

## 2. Vision encoder (SigLIP) vs generic ViT

HumanOmni uses **SigLIP** (`google/siglip-base-patch16-224`) as the vision tower. The mmproj uses the shared LLaVA-style graph (`clip_graph_llava`) with SigLIP weights; the ViT loop uses `build_norm` / `build_attn` / `build_ffn` with `hparams.ffn_op`.

| Component | HF SigLIP | llama.cpp (mtmd) |
|-----------|-----------|-------------------|
| **Norm** | LayerNorm | `NORM_TYPE_NORMAL` → `ggml_norm` (mean + var, then × weight + bias). Same as HF LayerNorm. |
| **Attention** | `scale = head_dim**-0.5`, no causal mask | Same scale, non-causal. |
| **Position** | Learned 1D embeddings | `model.position_embeddings` + `build_inp` patch layout. |
| **FFN** | `fc1 → GELU → fc2` | `build_ffn` with `ffn_op` = `FFN_GELU` or `FFN_GELU_ERF`. |

**GELU difference:** PyTorch `nn.GELU` default is the **exact erf** formulation `0.5·x·(1+erf(x/√2))`. `ggml_gelu` uses the **tanh approximation**. For numerical match with HF SigLIP we use **`ggml_gelu_erf`**.

**Post‑layernorm:** HF SigLIP applies `post_layernorm` to the encoder output before the pooler / projector. The legacy convert skipped `vision_model.post_layernorm` for all LLaVA-style projectors (classic LLaVA uses intermediate layers). For SigLIP/HumanOmni we **include** post_layernorm so the encoder output matches HF.

**Changes:**
- When converting with `--clip-model-is-siglip` or `--projector-type humanomni`, the converter writes `clip.use_gelu_erf` = true. The loader sets `hparams.ffn_op = FFN_GELU_ERF`, so the SigLIP ViT uses `ggml_gelu_erf` in `build_ffn`.
- For SigLIP/HumanOmni we **do not skip** `vision_model.post_layernorm.weight` / `vision_model.post_layernorm.bias`; they are written to GGUF as `v.post_ln.*`. The loader uses `model.post_ln_w` / `model.post_ln_b`, and `clip_graph_llava` applies them after the ViT loop.

---

## 3. Projector (HumanOmni face-branch MLP)

We use only the **face** branch of the HumanOmni projector, mapped to `mm.0` / `mm.2` (same layout as LLaVA MLP). Structure: `Linear → GELU → Linear`.

| Component | HF (face branch) | llama.cpp |
|-----------|-------------------|-----------|
| **Layout** | `mm_projector.mlp_2xgelu_face.{0,2}.{weight,bias}` | `mm.0` / `mm.2` in GGUF, `model.mm_0_w/b`, `model.mm_2_w/b`. |
| **Activation** | `nn.GELU` (exact erf) | Previously `ggml_gelu` (tanh). |

**Change:** For `PROJECTOR_TYPE_HUMANOMNI`, the LLaVA projector path in `clip_graph_llava::build()` now uses a **dedicated branch** that calls `ggml_gelu_erf` between the two linears, matching HF.

---

## 4. Summary of C++ and conversion updates

1. **`clip-impl.h`**  
   - Added `KEY_USE_GELU_ERF` (`"clip.use_gelu_erf"`).

2. **`clip.cpp`**  
   - Read `use_gelu_erf` from GGUF.  
   - If set, use `FFN_GELU_ERF` for the vision FFN (SigLIP ViT); else keep existing `use_gelu` / `use_silu` / `gelu_quick` logic.

3. **`models/llava.cpp`**  
   - New `else if (proj_type == PROJECTOR_TYPE_HUMANOMNI)` projector block: same `mm.0` / `mm.2` layout as MLP, but `ggml_gelu_erf` instead of `ggml_gelu`.

4. **`legacy-models/convert_image_encoder_to_gguf.py`**  
   - When `--clip-model-is-siglip` or `--projector-type humanomni`, set `clip.use_gelu_erf` = true in the mmproj GGUF.  
   - **`should_skip_tensor`:** Add `include_vision_post_ln`. For SigLIP/HumanOmni, do **not** skip `vision_model.post_layernorm.*`; keep skipping them for classic LLaVA (CLIP + llava projector).

---

## 5. Unchanged / TODO

- **Multi-branch projector and BERT gate:** We only support the simplified face-branch MLP. Full HumanOmni multi-branch + BERT gating is out of scope and left as TODO.
- **Vision preprocessing:** Same as LLaVA-style (resize, pad, normalize). Multi-frame or video-specific preprocessing may differ later.
- **RoPE / RMSNorm / attention kernels:** No modifications; existing implementations already match the intended formulas for Qwen2 and SigLIP.

---

## 6. References

- **Qwen2:** `src/models/qwen2.cpp`, `llama-graph.cpp` (`build_norm`, `build_attn`, `build_ffn`).
- **SigLIP:** HF `transformers.models.siglip.modeling_siglip`, `SiglipVisionTransformer`, `SiglipMLP`.
- **RoPE:** `ggml_rope_ext`; `freq_base` from `llama.rope.freq_base` in GGUF.
- **GELU:** `ggml_gelu` (tanh) vs `ggml_gelu_erf` (exact); PyTorch `nn.GELU` uses erf by default.
