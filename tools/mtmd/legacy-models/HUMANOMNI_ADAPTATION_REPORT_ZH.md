# HumanOmni 适配报告：llama.cpp 变更说明

本文档逐项列出为适配 HumanOmni（Action R1）对 llama.cpp 所做的代码修改。每条变更包含：修改内容、修改原因，以及具体依据（HumanOmni 模型或 llama.cpp 中其他模型）。

---

## 0. HumanOmni 模型参考（依据来源）

**配置**（`config.json`）：`architectures`: `["HumanOmniQwen2ForCausalLM"]`，`model_type`: `"HumanOmni_qwen2"`；`mm_vision_tower`: `"google/siglip-base-patch16-224"`；`mm_projector_type`: `"all_in_one_small"`；`mm_vision_select_feature`: `"patch"`，`mm_vision_select_layer`: -2；`image_aspect_ratio`: `"pad"`。

**Checkpoint**（`model.safetensors`）：视觉部分在 `model.vision_tower.vision_tower.*`（SiglipVisionModel 风格）；人脸投影器在 `model.mm_projector.mlp_2xgelu_face.{0,2}.{weight,bias}`（Linear -> GELU -> Linear）。

**HF SigLIP**：`transformers.models.siglip` 在 encoder 输出上使用 `post_layernorm`；MLP 使用 `nn.GELU`（erf 版）。

---

## 1. `tools/mtmd/clip-impl.h`

### 1.1 新增 `KEY_USE_GELU_ERF`

**位置**：在 `KEY_USE_GELU` 之后（约第 27 行）。

**修改**：新增宏 `#define KEY_USE_GELU_ERF "clip.use_gelu_erf"`。

**原因**：GGUF 需要标记「使用精确 erf 版 GELU」。Loader 读取后为 SigLIP ViT FFN 和 HumanOmni 投影器设置 `hparams.ffn_op = FFN_GELU_ERF`。

**依据**：
- **HumanOmni / SigLIP**：HF SigLIP 使用 `nn.GELU`（erf）。见 `transformers.models.siglip` 中 SiglipMLP / SiglipVisionTransformer。
- **llama.cpp**：与 `clip-impl.h` 中 `KEY_USE_GELU`、`KEY_USE_SILU` 等用法一致。

### 1.2 新增 `PROJECTOR_TYPE_HUMANOMNI` 及名称映射

**位置**：`enum projector_type`（约第 237 行）；`PROJECTOR_TYPE_NAMES`（约第 271 行）。

**修改**：
- 枚举中增加 `PROJECTOR_TYPE_HUMANOMNI` 及注释。
- 映射表中增加 `{ PROJECTOR_TYPE_HUMANOMNI, "humanomni" }`。

**原因**：HumanOmni 使用 SigLIP + 人脸分支 MLP，与 LLaVA/LDP 等不同，需要独立的 `projector_type`，供 loader、图构建、预处理等分支使用。

**依据**：
- **HumanOmni**：`config` 中 `mm_projector_type`、`mm_vision_tower`。
- **llama.cpp**：其他 MLLM 使用各自 projector 类型（如 `PROJECTOR_TYPE_MLP`、`PROJECTOR_TYPE_GLM_EDGE`）。

---

## 2. `tools/mtmd/clip.cpp`

### 2.1 图构建器：`PROJECTOR_TYPE_HUMANOMNI` -> `clip_graph_llava`

**位置**：约第 832–840 行，`switch (model.proj_type)`。

**修改**：在与 `MLP`/`LDP` 等同一分支中增加 `case PROJECTOR_TYPE_HUMANOMNI:`，均使用 `builder = std::make_unique<clip_graph_llava>(ctx, img)`。

**原因**：HumanOmni 视觉流水线与 LLaVA 一致（ViT -> 可选 post-LN -> MLP projector）。只有投影器内部（GELU erf）不同，在 `llava.cpp` 中单独处理。

**依据**：
- **HumanOmni**：SigLIP ViT、patch-only；投影器为 `Linear -> GELU -> Linear`。
- **llama.cpp**：`llava.cpp` 注释「this graph is used by llava, granite and glm」；`clip_graph_llava` 实现该流程。

### 2.2 `has_llava_projector` 包含 `PROJECTOR_TYPE_HUMANOMNI`

**位置**：约第 1040–1044 行。

**修改**：在设置 `hparams.has_llava_projector` 的条件中增加 `|| model.proj_type == PROJECTOR_TYPE_HUMANOMNI`。

**原因**：HumanOmni 使用 LLaVA 风格的 llava projector（mm.0 / mm.2），须共用输入/输出格式及 positions/patches 等逻辑。

**依据**：
- **HumanOmni**：人脸 MLP 映射为 mm.0 / mm.2。
- **llama.cpp**：`has_llava_projector` 用于 MLP、LDP 等的预处理与 patch 处理。

### 2.3 读取 `use_gelu_erf` 并设置 `FFN_GELU_ERF`

**位置**：约第 1046–1069 行。

**修改**：增加 `bool use_gelu_erf`、`get_bool(KEY_USE_GELU_ERF, ...)`。若 `use_gelu_erf` 为真，则设置 `hparams.ffn_op = FFN_GELU_ERF`（优先于 `use_gelu` / `use_silu`）。注释中引用 PyTorch nn.GELU 默认行为及 HF SigLIP/HumanOmni。

**原因**：SigLIP ViT MLP 使用 erf 版 GELU。`ggml_gelu` 为 tanh 近似，会导致数值偏差。`FFN_GELU_ERF` 在 `build_ffn` 中对应 `ggml_gelu_erf`，与 HF 一致。

**依据**：
- **HumanOmni / SigLIP**：HF SiglipMLP 使用 `nn.GELU`（erf）。
- **llama.cpp**：`build_ffn` 已支持 `FFN_GELU_ERF`；此处将 GGUF 与 `hparams.ffn_op` 打通。

### 2.4 `PROJECTOR_TYPE_HUMANOMNI` 的 loader 分支（无额外参数）

**位置**：约第 1238–1241 行。

**修改**：新增 `case PROJECTOR_TYPE_HUMANOMNI:`，分支体为空，注释为「No extra params. SigLIP + MLP use standard vision config from GGUF.」

**原因**：所需参数均来自标准 GGUF（vision blocks、mm.*、use_gelu_erf）。无需像 Qwen2-VL、MinicPM-V 那样读取特殊 hparams。

**依据**：
- **HumanOmni**：标准 SigLIP + 简单 MLP。
- **llama.cpp**：其他「无额外参数」类型同样直接 break。

### 2.5 视觉 FFN 的 up/down 交换：`is_ffn_swapped` 加入 `PROJECTOR_TYPE_HUMANOMNI` 及 `ne[0] == n_ff` 条件

**位置**：约第 1404–1424 行。

**修改**：
1. 在 `is_ffn_swapped` 的 projector 类型列表中加入 `PROJECTOR_TYPE_HUMANOMNI`。
2. 交换条件：保留 `layer.ff_down_w->ne[0] == hparams.n_embd`，**或** 增加 `(model.proj_type == PROJECTOR_TYPE_HUMANOMNI && hparams.n_ff > 0 && layer.ff_down_w->ne[0] == hparams.n_ff)`。

**原因**：转换脚本将 `mlp.fc1` -> `ffn_down`，`mlp.fc2` -> `ffn_up`。SigLIP 中 fc1 为扩张层、fc2 为投影层。`build_ffn` 期望 up = 扩张、down = 投影，因此需要交换。HumanOmni 存成 `ffn_down` 的实为 fc1，其 `ne[0]` 可能为 `n_ff`；原条件只有 `ne[0] == n_embd`。不加该判定时不会触发交换，`build_ffn` 中 `ggml_can_mul_mat` 会断言失败。

**依据**：
- **HumanOmni / SigLIP**：HF SiglipMLP 中 fc1/fc2 的尺寸；`convert_image_encoder_to_gguf.py` 第 71 行 `mlp.fc1` -> `ffn_down`、`mlp.fc2` -> `ffn_up`。
- **llama.cpp**：`build_ffn` 先 up 再 down；`ggml_mul_mat` 的维度规则。其他「命名错误」的旧模型同样通过 `is_ffn_swapped` 修正。

### 2.6 投影器张量：`PROJECTOR_TYPE_HUMANOMNI` 仅加载 mm.0、mm.2

**位置**：约第 1463–1473 行。

**修改**：新增 `case PROJECTOR_TYPE_HUMANOMNI:`，只加载 `mm.0`、`mm.2` 的 weight/bias 及 `image_newline`，不加载 mm.1、mm.3、mm.4。

**原因**：当前仅使用人脸分支 MLP（Linear -> GELU -> Linear）作为 mm.0 / mm.2。多分支与 BERT gate 为 TODO。

**依据**：
- **HumanOmni**：`model.mm_projector.mlp_2xgelu_face.{0,2}.{weight,bias}`；surgery -> mm_projector.bin -> GGUF mm.0 / mm.2。
- **llama.cpp**：`TN_LLAVA_PROJ` 为 `"mm.%d.%s"`；LLaVA MLP 使用 mm.0、mm.2。

### 2.7 图像预处理：`PROJECTOR_TYPE_HUMANOMNI` 与 LLaVA 同支

**位置**：约第 3066–3072 行。

**修改**：在与 `MLP`/`LDP`/`COGVLM` 相同的分支（pad_to_square / spatial_unpad）中加入 `PROJECTOR_TYPE_HUMANOMNI`。注释：「HumanOmni uses same preprocessing as LLaVA. TODO: multi-frame video path may differ.」

**原因**：SigLIP 224x224、patch-only；`image_aspect_ratio` 为 "pad"。与 LLaVA 风格预处理一致。

**依据**：
- **HumanOmni**：`config` 中 `image_aspect_ratio`、`mm_vision_tower` SigLIP。
- **llama.cpp**：clip.cpp 中 LLaVA pad 逻辑（见注释）。

### 2.8 `n_patches` / 输入布局：`PROJECTOR_TYPE_HUMANOMNI` 与 MLP 同支

**位置**：约第 3206–3212 行。

**修改**：在「什么都不做」的分支（与 `MLP`、`MLP_NORM`、`JANUS_PRO` 相同）中加入 `PROJECTOR_TYPE_HUMANOMNI`。

**原因**：SigLIP 仅 patch、无 class token，与 LLaVA MLP 相同的固定尺寸 patch 布局。

**依据**：
- **HumanOmni**：SigLIP，`mm_vision_select_feature` "patch"。
- **llama.cpp**：MLP 系模型使用相同 n_patches 逻辑。

### 2.9 positions / patches 输入：`PROJECTOR_TYPE_HUMANOMNI` 与 LLaVA 同支

**位置**：约第 3640–3663 行。

**修改**：在设置 `positions`、`patches` 的分支（与 MLP、LDP 等相同）中加入 `PROJECTOR_TYPE_HUMANOMNI`。

**原因**：同一套 ViT + projector 图；positions [0..n_pos-1]，patches [patch_offset..]。无 class token 时 patch_offset 为 0。

**依据**：
- **HumanOmni**：SigLIP patch-only。
- **llama.cpp**：`clip_graph_llava` 使用这些输入；与其他 llava-projector 类型一致。

### 2.10 `clip_n_mmproj_embd`：`PROJECTOR_TYPE_HUMANOMNI` 与 MLP 同支

**位置**：约第 3761–3765 行。

**修改**：在返回 `ctx->model.mm_2_w->ne[1]` 的分支（与 MLP、PIXTRAL、LIGHTONOCR 相同）中加入 `PROJECTOR_TYPE_HUMANOMNI`。

**原因**：投影器输出维度即第二层线性的 out_features。HumanOmni 使用 mm.2，与 MLP 相同。

**依据**：
- **HumanOmni**：人脸 MLP 第二层线性。
- **llama.cpp**：MLP 等使用 `mm_2_w->ne[1]`。

---

## 3. `tools/mtmd/models/llava.cpp`

### 3.1 投影器：`PROJECTOR_TYPE_HUMANOMNI` 使用 `ggml_gelu_erf`

**位置**：约第 166–186 行。

**修改**：新增 `else if (proj_type == PROJECTOR_TYPE_HUMANOMNI)` 分支。结构与 `PROJECTOR_TYPE_MLP` 相同（mm.0 -> 加 bias -> 激活 -> mm.2 -> 加 bias），但激活改用 `ggml_gelu_erf` 而非 `ggml_gelu`。注释：「HumanOmni face-branch MLP: Linear->GELU->Linear. Use exact erf GELU to match HF (PyTorch nn.GELU default).」

**原因**：人脸分支使用 `nn.GELU`（erf）。`ggml_gelu` 为 tanh 近似，会不一致。使用 `ggml_gelu_erf` 与 HF 对齐。

**依据**：
- **HumanOmni**：`model.mm_projector.mlp_2xgelu_face` 使用 GELU。
- **llama.cpp**：`build_ffn` 中 `FFN_GELU_ERF` 使用 `ggml_gelu_erf`；同一激活，此处用在投影器。

---

## 4. `tools/mtmd/legacy-models/convert_image_encoder_to_gguf.py`

### 4.1 `should_skip_tensor`：`include_vision_post_ln`，SigLIP/HumanOmni 不跳过 post_layernorm

**位置**：约第 19–47 行。

**修改**：
- 增加参数 `include_vision_post_ln: bool = False`。
- `visual_projection.weight` 仍一律跳过。
- 对 `vision_model.post_layernorm.weight` / `vision_model.post_layernorm.bias`：仅当 `not include_vision_post_ln` 时跳过。因此当 `include_vision_post_ln` 为 True（SigLIP/HumanOmni）时**不跳过**，会写入 GGUF。

**原因**：HF SigLIP 在 encoder 输出上应用 `post_layernorm`。经典 LLaVA 使用中间层并跳过它。HumanOmni 使用完整 SigLIP 输出，必须包含 post_layernorm 以数值对齐。

**依据**：
- **HumanOmni / SigLIP**：HF `SiglipVisionTransformer.forward` 使用 `self.post_layernorm(encoder_outputs.last_hidden_state)`。
- **llama.cpp**：`clip_graph_llava` 在 ViT 之后、存在时应用 `model.post_ln_w` / `model.post_ln_b`；loader 预期 `v.post_ln.*`。

### 4.2 `--projector-type` humanomni；description 与 `clip.projector_type`

**位置**：约第 119、219–221 行。

**修改**：在 `--projector-type` 的 choices 中增加 `"humanomni"`。若 `projector_type == "humanomni"`，则将 description 设为 "image encoder for HumanOmni (SigLIP + MLP)"。始终根据 `args.projector_type` 写入 `clip.projector_type`。

**原因**：脚本需显式支持 HumanOmni；GGUF 存储类型以便 loader 解析为 `PROJECTOR_TYPE_HUMANOMNI`。

**依据**：
- **HumanOmni**：独立 projector 类型。
- **llama.cpp**：`clip_projector_type_from_string` 将字符串映射为枚举；与 "mlp"、"ldp" 等用法相同。

### 4.3 `block_count`：HumanOmni 不丢弃最后一层

**位置**：约第 289–295 行。

**修改**：当无 `feature_layers` 时，`drop_last = has_llava_projector and projector_type != "humanomni"`。若 `drop_last`，则 `block_count = num_hidden_layers - 1`；否则使用完整 `num_hidden_layers`。HumanOmni 不丢层。

**原因**：LLaVA 常丢弃最后一层；HumanOmni 使用完整 SigLIP encoder（含最后一层与 post_layernorm）。

**依据**：
- **HumanOmni**：完整 ViT + post_ln。
- **llama.cpp**：`clip_graph_llava` 层数须一致。

### 4.4 `use_gelu_erf`：SigLIP 或 HumanOmni 时设置

**位置**：约第 360–363 行。

**修改**：`use_gelu_erf = bool(args.clip_model_is_siglip or getattr(args, "projector_type", "mlp") == "humanomni")`。若为 True，则 `fout.add_bool("clip.use_gelu_erf", True)`。

**原因**：SigLIP 与 HumanOmni 使用 erf 版 GELU。转换脚本必须设置该标志，loader 才能设置 `FFN_GELU_ERF`。

**依据**：
- **HumanOmni / SigLIP**：HF `nn.GELU` 默认。
- **llama.cpp**：Loader 读取 `KEY_USE_GELU_ERF` 并设置 `hparams.ffn_op`。

### 4.5 加载 projector 前不丢弃最后一层视觉层（HumanOmni）

**位置**：约第 369–377 行。

**修改**：当 `projector_type != "humanomni"` 时，才可选执行 `pop(-1)` 或按 `feature_layers` 截断。HumanOmni 下两者都不做，保留全部 encoder 层。

**原因**：与 block_count 一致；HumanOmni 须保留完整 encoder。

**依据**：同 4.3。

### 4.6 HumanOmni 投影器键名 `0.weight` / `2.weight` -> `mm.0.*` / `mm.2.*`

**位置**：约第 378–385 行。

**修改**：当 `projector_type == "humanomni"` 且键名匹配 `^\d+\.(weight|bias)$`（如 `0.weight`、`2.bias`）且 `"mm_projector" not in name` 时，为其加上 `"mm."` 前缀，得到 `mm.0.weight` 等；否则走 `get_tensor_name`。

**原因**：surgery 写出的 `mm_projector.bin` 键为 `0.weight`、`0.bias`、`2.weight`、`2.bias`。GGUF 按 `TN_LLAVA_PROJ` 预期 `mm.0.*`、`mm.2.*`。加 `mm.` 前缀使名称一致。

**依据**：
- **HumanOmni**：surgery 脚本输出格式。
- **llama.cpp**：Loader 使用 `TN_LLAVA_PROJ` `"mm.%d.%s"`。

### 4.7 `include_vision_post_ln` 与调用处

**位置**：约第 393–401 行。

**修改**：`include_vision_post_ln = bool(args.clip_model_is_siglip or getattr(args, "projector_type", "mlp") == "humanomni")`。遍历 `state_dict` 调用 `should_skip_tensor` 时传入该参数。

**原因**：确保 SigLIP/HumanOmni 下不跳过 post_layernorm。

**依据**：同 4.1。

---

## 5. `convert_hf_to_gguf.py`

### 5.1 注册 `HumanOmniQwen2ForCausalLM` 并跳过 vision/projector/BERT/audio

**位置**：约第 3497–3524 行。

**修改**：
- 在 `@ModelBase.register` 中增加 `"HumanOmniQwen2ForCausalLM"`。
- 在 `modify_tensors` 中，若张量名以或包含 vision/projector/BERT/audio 相关子串（`vision_tower`、`multi_modal_projector`、`mm_projector`、`bert_model`、`bert_gate`、`audio_*` 等），则 `return` 不 yield。仅 LLM 张量写入 GGUF。

**原因**：HumanOmni 单 checkpoint 同时包含 LLM、vision、projector。我们拆分：LLM -> `convert_hf_to_gguf` -> `model.gguf`；vision + projector -> surgery + `convert_image_encoder_to_gguf` -> mmproj。因此 HF->GGUF 步骤只导出 LLM。

**依据**：
- **HumanOmni**：`config` 的 architectures；checkpoint 键名。
- **llama.cpp**：其他 MLLM（如 LLaVA、InternVL）在 `modify_tensors` 中同样跳过 vision/projector。

---

## 6. `tools/mtmd/legacy-models/humanomni_surgery.py`（新文件）

**作用**：从 HumanOmni 单 checkpoint 中抽取视觉（SigLIP）与人脸分支投影器，供两个转换脚本使用。

**逻辑**：
- **视觉**：收集键为 `model.vision_tower.vision_tower.*` 且包含 `vision_model.*` 的张量；去掉前缀后保存为 `vision_extract/model.safetensors`。编写 `vision_extract/config.json`，包含 SiglipVisionModel 配置（`patch_size` 16、`layer_norm_eps` 1e-6、`hidden_act` "gelu" 等）及占位用 `text_config` / `vision_config`，满足 `convert_image_encoder_to_gguf` 的读取要求。
- **投影器**：仅保留 `model.mm_projector.mlp_2xgelu_face.{0,2}.{weight,bias}`；保存为 `mm_projector.bin`，键为 `0.weight`、`0.bias`、`2.weight`、`2.bias`，float32。

**依据**：
- **HumanOmni**：checkpoint 键布局；`config` 中 vision/projector。
- **llama.cpp**：`convert_image_encoder_to_gguf` 期望 HF 风格 vision 目录与 `--llava-projector` 的 bin。

---

## 7. `tools/mtmd/legacy-models/convert_humanomni_to_gguf.sh`（新文件）

**作用**：依次执行 surgery -> `convert_hf_to_gguf` -> `convert_image_encoder_to_gguf`，并传入 HumanOmni 专用参数（`--projector-type humanomni`、`--clip-model-is-siglip` 等）。无新增 C++ 或 Python 逻辑，仅流程编排。

**依据**：HumanOmni 转换流程与既有脚本。

---

## 8. 其他新增/更新文件（无 C++ 逻辑）

- **`run_actionr1_video.sh`**、**`ACTION_R1_FULL_PIPELINE.*`**：视频抽帧与推理 CLI 串联；使用层面的辅助，非模型适配。
- **`README.md`**（mtmd）：HumanOmni 转换与运行说明。
- **`NUMERICAL_CORRECTNESS_HUMANOMNI.md`**：记录 GELU erf、post_ln 等数值选择及依据。

---

## 9. 依据来源汇总

| 来源 | 使用位置 |
|------|----------|
| **HumanOmni config** | surgery、block_count、预处理、projector 类型 |
| **HumanOmni checkpoint 键** | surgery 抽取；convert 的跳过/映射 |
| **HF SigLIP** | GELU erf、post_layernorm、vision 配置 |
| **convert `get_tensor_name`**（fc1->ffn_down、fc2->ffn_up） | is_ffn_swapped 与交换条件 |
| **llama.cpp**（`clip_graph_llava`、`build_ffn`、`TN_LLAVA_PROJ` 等） | builder 选择、loader、预处理、positions/patches、n_mmproj_embd、projector 图 |

---

## 10. TODO（未实现）

- **多分支 projector + BERT gate**：目前仅支持人脸分支 MLP。
- **多帧 / 视频专用预处理**：当前与单图 LLaVA 相同。
- **`mm_vision_select_layer`**：使用完整 ViT + post_ln；未实现按层选取特征。
