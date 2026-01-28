# HumanOmni Adaptation Report: llama.cpp Changes

Detailed report of every code change made to adapt HumanOmni (Action R1) to llama.cpp. For each change: what was modified, why, and the exact reference (HumanOmni model or other llama.cpp model).

---

## 0. HumanOmni Model Reference (Sources)

**Config** (`config.json`): `architectures`: `["HumanOmniQwen2ForCausalLM"]`, `model_type`: `"HumanOmni_qwen2"`; `mm_vision_tower`: `"google/siglip-base-patch16-224"`; `mm_projector_type`: `"all_in_one_small"`; `mm_vision_select_feature`: `"patch"`, `mm_vision_select_layer`: -2; `image_aspect_ratio`: `"pad"`.

**Checkpoint** (`model.safetensors`): Vision under `model.vision_tower.vision_tower.*` (SiglipVisionModel-style); face projector under `model.mm_projector.mlp_2xgelu_face.{0,2}.{weight,bias}` (Linear -> GELU -> Linear).

**HF SigLIP**: `transformers.models.siglip` uses `post_layernorm` on encoder output; MLP uses `nn.GELU` (erf).

---

## 1. `tools/mtmd/clip-impl.h`

### 1.1 Add `KEY_USE_GELU_ERF`

**Location**: After `KEY_USE_GELU` (around line 27).

**Change**: New macro `#define KEY_USE_GELU_ERF "clip.use_gelu_erf"`.

**Why**: GGUF needs a flag for "use exact erf GELU". Loader reads it and sets `hparams.ffn_op = FFN_GELU_ERF` for SigLIP ViT FFN and HumanOmni projector.

**Reference**:
- **HumanOmni / SigLIP**: HF SigLIP uses `nn.GELU` (erf). `transformers.models.siglip` SiglipMLP / SiglipVisionTransformer.
- **llama.cpp**: Same pattern as `KEY_USE_GELU`, `KEY_USE_SILU` in `clip-impl.h`.

### 1.2 Add `PROJECTOR_TYPE_HUMANOMNI` and name mapping

**Location**: `enum projector_type` (around line 237); `PROJECTOR_TYPE_NAMES` (around line 271).

**Change**:
- In enum: `PROJECTOR_TYPE_HUMANOMNI` with comment.
- In map: `{ PROJECTOR_TYPE_HUMANOMNI, "humanomni" }`.

**Why**: HumanOmni uses SigLIP + face-branch MLP, distinct from LLaVA/LDP. Needs its own `projector_type` for loader, graph, preprocessing.

**Reference**:
- **HumanOmni**: `config` `mm_projector_type`, `mm_vision_tower`.
- **llama.cpp**: Other MLLMs use dedicated projector types (e.g. `PROJECTOR_TYPE_MLP`, `PROJECTOR_TYPE_GLM_EDGE`).

---

## 2. `tools/mtmd/clip.cpp`

### 2.1 Graph builder: `PROJECTOR_TYPE_HUMANOMNI` -> `clip_graph_llava`

**Location**: Around lines 832-840, `switch (model.proj_type)`.

**Change**: Add `case PROJECTOR_TYPE_HUMANOMNI:` to the same branch as `MLP`/`LDP`/ etc., all using `builder = std::make_unique<clip_graph_llava>(ctx, img)`.

**Why**: HumanOmni vision pipeline matches LLaVA (ViT -> optional post-LN -> MLP projector). Only projector internals (GELU erf) differ, handled in `llava.cpp`.

**Reference**:
- **HumanOmni**: SigLIP ViT, patch-only; projector `Linear -> GELU -> Linear`.
- **llama.cpp**: `llava.cpp` "this graph is used by llava, granite and glm"; `clip_graph_llava` implements that flow.

### 2.2 `has_llava_projector` includes `PROJECTOR_TYPE_HUMANOMNI`

**Location**: Around lines 1040-1044.

**Change**: Add `|| model.proj_type == PROJECTOR_TYPE_HUMANOMNI` to the condition that sets `hparams.has_llava_projector`.

**Why**: HumanOmni uses LLaVA-style llava projector (mm.0 / mm.2). Must share input/output format, positions/patches logic.

**Reference**:
- **HumanOmni**: Face MLP mapped to mm.0 / mm.2.
- **llama.cpp**: `has_llava_projector` used for MLP, LDP, etc. for preprocessing and patch handling.

### 2.3 Read `use_gelu_erf` and set `FFN_GELU_ERF`

**Location**: Around lines 1046-1069.

**Change**: Add `bool use_gelu_erf`, `get_bool(KEY_USE_GELU_ERF, ...)`. If `use_gelu_erf`, set `hparams.ffn_op = FFN_GELU_ERF` (before `use_gelu` / `use_silu`). Comment references PyTorch nn.GELU default, HF SigLIP/HumanOmni.

**Why**: SigLIP ViT MLP uses erf GELU. `ggml_gelu` is tanh approx; would diverge. `FFN_GELU_ERF` -> `ggml_gelu_erf` in `build_ffn` matches HF.

**Reference**:
- **HumanOmni / SigLIP**: HF SiglipMLP uses `nn.GELU` (erf).
- **llama.cpp**: `build_ffn` already supports `FFN_GELU_ERF`; this wires GGUF -> `hparams.ffn_op`.

### 2.4 Loader branch for `PROJECTOR_TYPE_HUMANOMNI` (no extra params)

**Location**: Around lines 1238-1241.

**Change**: New `case PROJECTOR_TYPE_HUMANOMNI:` with empty block and comment "No extra params. SigLIP + MLP use standard vision config from GGUF."

**Why**: All needed params come from standard GGUF (vision blocks, mm.*, use_gelu_erf). No special hparams like Qwen2-VL or MinicPM-V.

**Reference**:
- **HumanOmni**: Standard SigLIP + simple MLP.
- **llama.cpp**: Other "no extra params" types just break.

### 2.5 Vision FFN up/down swap: `is_ffn_swapped` + `PROJECTOR_TYPE_HUMANOMNI` and `ne[0] == n_ff`

**Location**: Around lines 1404-1424.

**Change**:
1. Add `PROJECTOR_TYPE_HUMANOMNI` to the `is_ffn_swapped` projector-type list.
2. Swap condition: keep `layer.ff_down_w->ne[0] == hparams.n_embd` OR add `(model.proj_type == PROJECTOR_TYPE_HUMANOMNI && hparams.n_ff > 0 && layer.ff_down_w->ne[0] == hparams.n_ff)`.

**Why**: Convert maps `mlp.fc1` -> `ffn_down`, `mlp.fc2` -> `ffn_up`. SigLIP fc1 = expansion, fc2 = projection. `build_ffn` expects up = expansion, down = projection. So we need to swap. For HumanOmni, stored `ffn_down` (fc1) can have `ne[0] == n_ff`; original condition only had `ne[0] == n_embd`. Without the extra check, swap was not applied and `ggml_can_mul_mat` failed in `build_ffn`.

**Reference**:
- **HumanOmni / SigLIP**: HF SiglipMLP fc1/fc2 sizes; `convert_image_encoder_to_gguf.py` line 71 `mlp.fc1` -> `ffn_down`, `mlp.fc2` -> `ffn_up`.
- **llama.cpp**: `build_ffn` uses up then down; `ggml_mul_mat` dimension rules. Other legacy models use `is_ffn_swapped` for wrong naming.

### 2.6 Projector tensors: `PROJECTOR_TYPE_HUMANOMNI` loads only mm.0, mm.2

**Location**: Around lines 1463-1473.

**Change**: New `case PROJECTOR_TYPE_HUMANOMNI:` that loads only `mm.0` and `mm.2` (weight/bias) plus `image_newline`. No mm.1, mm.3, mm.4.

**Why**: We use only the face-branch MLP (Linear -> GELU -> Linear) as mm.0 / mm.2. Multi-branch and BERT gate are TODO.

**Reference**:
- **HumanOmni**: `model.mm_projector.mlp_2xgelu_face.{0,2}.{weight,bias}`; surgery -> mm_projector.bin -> GGUF mm.0 / mm.2.
- **llama.cpp**: `TN_LLAVA_PROJ` "mm.%d.%s"; LLaVA MLP uses mm.0, mm.2.

### 2.7 Image preprocessing: `PROJECTOR_TYPE_HUMANOMNI` with LLaVA

**Location**: Around lines 3066-3072.

**Change**: Add `PROJECTOR_TYPE_HUMANOMNI` to the same branch as `MLP`/`LDP`/`COGVLM` (pad_to_square / spatial_unpad). Comment: "HumanOmni uses same preprocessing as LLaVA. TODO: multi-frame video path may differ."

**Why**: SigLIP 224x224, patch-only; `image_aspect_ratio` "pad". Same as LLaVA-style preprocessing.

**Reference**:
- **HumanOmni**: `config` `image_aspect_ratio`, `mm_vision_tower` SigLIP.
- **llama.cpp**: LLaVA pad logic (see comments in clip.cpp).

### 2.8 `n_patches` / input layout: `PROJECTOR_TYPE_HUMANOMNI` with MLP

**Location**: Around lines 3206-3212.

**Change**: Add `PROJECTOR_TYPE_HUMANOMNI` to the branch that does nothing (with `MLP`, `MLP_NORM`, `JANUS_PRO`).

**Why**: SigLIP patch-only, no class token. Same fixed-size patch layout as LLaVA MLP.

**Reference**:
- **HumanOmni**: SigLIP, `mm_vision_select_feature` "patch".
- **llama.cpp**: MLP-style models use same n_patches logic.

### 2.9 Positions / patches inputs: `PROJECTOR_TYPE_HUMANOMNI` with LLaVA

**Location**: Around lines 3640-3663.

**Change**: Add `PROJECTOR_TYPE_HUMANOMNI` to the branch that sets `positions` and `patches` (with MLP, LDP, etc.).

**Why**: Same ViT + projector graph; positions [0..n_pos-1], patches [patch_offset..]. No class token -> patch_offset 0.

**Reference**:
- **HumanOmni**: SigLIP patch-only.
- **llama.cpp**: `clip_graph_llava` uses these inputs; same as other llava-projector types.

### 2.10 `clip_n_mmproj_embd`: `PROJECTOR_TYPE_HUMANOMNI` with MLP

**Location**: Around lines 3761-3765.

**Change**: Add `PROJECTOR_TYPE_HUMANOMNI` to the branch that returns `ctx->model.mm_2_w->ne[1]` (with MLP, PIXTRAL, LIGHTONOCR).

**Why**: Projector output dim = second linear out_features. HumanOmni uses mm.2 same as MLP.

**Reference**:
- **HumanOmni**: Face MLP second linear.
- **llama.cpp**: MLP etc. use `mm_2_w->ne[1]`.

---

## 3. `tools/mtmd/models/llava.cpp`

### 3.1 Projector: `PROJECTOR_TYPE_HUMANOMNI` uses `ggml_gelu_erf`

**Location**: Around lines 166-186.

**Change**: New `else if (proj_type == PROJECTOR_TYPE_HUMANOMNI)` block. Same structure as `PROJECTOR_TYPE_MLP` (mm.0 -> add bias -> activation -> mm.2 -> add bias) but use `ggml_gelu_erf` instead of `ggml_gelu`. Comment: "HumanOmni face-branch MLP: Linear->GELU->Linear. Use exact erf GELU to match HF (PyTorch nn.GELU default)."

**Why**: Face branch uses `nn.GELU` (erf). `ggml_gelu` is tanh; would mismatch. `ggml_gelu_erf` aligns with HF.

**Reference**:
- **HumanOmni**: `model.mm_projector.mlp_2xgelu_face` uses GELU.
- **llama.cpp**: `build_ffn` `FFN_GELU_ERF` uses `ggml_gelu_erf`; same activation, different place (projector here).

---

## 4. `tools/mtmd/legacy-models/convert_image_encoder_to_gguf.py`

### 4.1 `should_skip_tensor`: `include_vision_post_ln`, do not skip post_layernorm for SigLIP/HumanOmni

**Location**: Around lines 19-47.

**Change**:
- Add `include_vision_post_ln: bool = False`.
- `visual_projection.weight` still always skipped.
- For `vision_model.post_layernorm.weight` / `vision_model.post_layernorm.bias`: skip only if `not include_vision_post_ln`. So when `include_vision_post_ln` is True (SigLIP/HumanOmni), we **do not** skip; they are written to GGUF.

**Why**: HF SigLIP applies `post_layernorm` to encoder output. Classic LLaVA uses intermediate layers and skips it. HumanOmni uses full SigLIP output -> must include post_layernorm for numerical match.

**Reference**:
- **HumanOmni / SigLIP**: HF `SiglipVisionTransformer.forward` uses `self.post_layernorm(encoder_outputs.last_hidden_state)`.
- **llama.cpp**: `clip_graph_llava` applies `model.post_ln_w` / `model.post_ln_b` after ViT when present; loader expects `v.post_ln.*`.

### 4.2 `--projector-type` humanomni; description and `clip.projector_type`

**Location**: Around lines 119, 219-221.

**Change**: Add `"humanomni"` to `--projector-type` choices. If `projector_type == "humanomni"`, set description to "image encoder for HumanOmni (SigLIP + MLP)". Always write `clip.projector_type` from `args.projector_type`.

**Why**: Script must support HumanOmni explicitly; GGUF stores type so loader resolves `PROJECTOR_TYPE_HUMANOMNI`.

**Reference**:
- **HumanOmni**: Distinct projector type.
- **llama.cpp**: `clip_projector_type_from_string` maps string -> enum; same as "mlp", "ldp", etc.

### 4.3 `block_count`: do not drop last layer for HumanOmni

**Location**: Around lines 289-295.

**Change**: When no `feature_layers`, `drop_last = has_llava_projector and projector_type != "humanomni"`. If `drop_last`, `block_count = num_hidden_layers - 1`; else use full `num_hidden_layers`. HumanOmni -> no drop.

**Why**: LLaVA often drops last layer; HumanOmni uses full SigLIP encoder including last layer and post_layernorm.

**Reference**:
- **HumanOmni**: Full ViT + post_ln.
- **llama.cpp**: `clip_graph_llava` layer count must match.

### 4.4 `use_gelu_erf`: set when SigLIP or HumanOmni

**Location**: Around lines 360-363.

**Change**: `use_gelu_erf = bool(args.clip_model_is_siglip or getattr(args, "projector_type", "mlp") == "humanomni")`. If True, `fout.add_bool("clip.use_gelu_erf", True)`.

**Why**: SigLIP and HumanOmni use erf GELU. Converter must set the flag so loader sets `FFN_GELU_ERF`.

**Reference**:
- **HumanOmni / SigLIP**: HF `nn.GELU` default.
- **llama.cpp**: Loader reads `KEY_USE_GELU_ERF` and sets `hparams.ffn_op`.

### 4.5 Do not drop last vision layer before loading projector (HumanOmni)

**Location**: Around lines 369-377.

**Change**: When `projector_type != "humanomni"`, optionally `pop(-1)` or truncate by `feature_layers`. For HumanOmni, do neither; keep all encoder layers.

**Why**: Same as block_count; must keep full encoder for HumanOmni.

**Reference**: Same as 4.3.

### 4.6 HumanOmni projector keys `0.weight` / `2.weight` -> `mm.0.*` / `mm.2.*`

**Location**: Around lines 378-385.

**Change**: When `projector_type == "humanomni"` and key matches `^\d+\.(weight|bias)$` (e.g. `0.weight`, `2.bias`) and `"mm_projector" not in name`, prepend `"mm."` so we get `mm.0.weight`, etc. Otherwise use `get_tensor_name`.

**Why**: Surgery writes `mm_projector.bin` with keys `0.weight`, `0.bias`, `2.weight`, `2.bias`. GGUF expects `mm.0.*`, `mm.2.*` per `TN_LLAVA_PROJ`. Prepending `mm.` aligns names.

**Reference**:
- **HumanOmni**: surgery script output format.
- **llama.cpp**: Loader uses `TN_LLAVA_PROJ` "mm.%d.%s".

### 4.7 `include_vision_post_ln` and caller

**Location**: Around lines 393-401.

**Change**: `include_vision_post_ln = bool(args.clip_model_is_siglip or getattr(args, "projector_type", "mlp") == "humanomni")`. Pass it into `should_skip_tensor` when iterating `state_dict`.

**Why**: Ensures we do not skip post_layernorm for SigLIP/HumanOmni.

**Reference**: Same as 4.1.

---

## 5. `convert_hf_to_gguf.py`

### 5.1 Register `HumanOmniQwen2ForCausalLM` and skip vision/projector/BERT/audio

**Location**: Around lines 3497-3524.

**Change**:
- In `@ModelBase.register`, add `"HumanOmniQwen2ForCausalLM"`.
- In `modify_tensors`, skip any tensor whose name starts with or contains vision/projector/BERT/audio-related substrings (`vision_tower`, `multi_modal_projector`, `mm_projector`, `bert_model`, `bert_gate`, `audio_*`, etc.). `return` without yielding. Only LLM tensors are written to GGUF.

**Why**: HumanOmni single checkpoint has LLM + vision + projector. We split: LLM -> `convert_hf_to_gguf` -> `model.gguf`; vision + projector -> surgery + `convert_image_encoder_to_gguf` -> mmproj. So HF->GGUF step must export only LLM.

**Reference**:
- **HumanOmni**: `config` architectures; checkpoint keys.
- **llama.cpp**: Other MLLMs (e.g. LLaVA, InternVL) skip vision/projector in `modify_tensors` the same way.

---

## 6. `tools/mtmd/legacy-models/humanomni_surgery.py` (new file)

**Role**: From single HumanOmni checkpoint, extract vision (SigLIP) and face-branch projector for the two convert scripts.

**Logic**:
- **Vision**: Collect keys `model.vision_tower.vision_tower.*` containing `vision_model.*`; strip prefix; save as `vision_extract/model.safetensors`. Write `vision_extract/config.json` with SiglipVisionModel config (`patch_size` 16, `layer_norm_eps` 1e-6, `hidden_act` "gelu", etc.) and dummy `text_config` / `vision_config` for `convert_image_encoder_to_gguf`.
- **Projector**: Keep only `model.mm_projector.mlp_2xgelu_face.{0,2}.{weight,bias}`; save as `mm_projector.bin` with keys `0.weight`, `0.bias`, `2.weight`, `2.bias`, float32.

**Reference**:
- **HumanOmni**: Checkpoint key layout; `config` vision/projector.
- **llama.cpp**: `convert_image_encoder_to_gguf` expects HF-style vision dir and `--llava-projector` bin.

---

## 7. `tools/mtmd/legacy-models/convert_humanomni_to_gguf.sh` (new file)

**Role**: Run surgery -> `convert_hf_to_gguf` -> `convert_image_encoder_to_gguf` with HumanOmni-specific args (`--projector-type humanomni`, `--clip-model-is-siglip`, etc.). No new C++ or Python logic; orchestration only.

**Reference**: HumanOmni conversion workflow and existing scripts.

---

## 8. Other New/Updated Files (no C++ logic)

- **`run_actionr1_video.sh`**, **`ACTION_R1_FULL_PIPELINE.*`**: Video extraction + inference CLI wiring. Usage helpers, not model adaptation.
- **`README.md`** (mtmd): HumanOmni conversion/run instructions.
- **`NUMERICAL_CORRECTNESS_HUMANOMNI.md`**: Documents numerical choices (GELU erf, post_ln, etc.) and references.

---

## 9. References Summary

| Source | Where used |
|--------|------------|
| **HumanOmni config** | surgery, block_count, preprocessing, projector type |
| **HumanOmni checkpoint keys** | surgery extraction; convert skip/mapping |
| **HF SigLIP** | GELU erf, post_layernorm, vision config |
| **convert `get_tensor_name`** (fc1->ffn_down, fc2->ffn_up) | is_ffn_swapped and swap condition |
| **llama.cpp** (`clip_graph_llava`, `build_ffn`, `TN_LLAVA_PROJ`, etc.) | builder choice, loader, preprocessing, positions/patches, n_mmproj_embd, projector graph |

---

## 10. TODO (not implemented)

- **Multi-branch projector + BERT gate**: Only face-branch MLP supported.
- **Multi-frame / video-specific preprocessing**: Same as single-image LLaVA for now.
- **`mm_vision_select_layer`**: Uses full ViT + post_ln; no per-layer feature selection.
