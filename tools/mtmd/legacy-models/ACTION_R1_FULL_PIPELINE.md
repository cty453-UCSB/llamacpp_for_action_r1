# Action R1：HF → GGUF 转换与推理完整流程

针对 **HF 格式的 Action R1 checkpoint**，从转换为 GGUF 到运行视频推理的完整执行代码。

---

## 0. 前置要求

- **llama.cpp** 已 clone 并完成编译（含 `llama-mtmd-cli`、`llama-quantize`）
- **Python** 依赖：`torch`、`safetensors`、`sentencepiece`、`gguf`、`transformers`
- **视频推理** 额外需要：`ffmpeg`、`ffprobe`

```bash
# 在 llama.cpp 根目录
cd /path/to/llama.cpp
uv pip install torch safetensors sentencepiece
uv pip install -e gguf-py transformers

# 编译（若尚未编译）
mkdir -p build && cd build && cmake .. -DGGML_CUDA=on  # 或按需配置
cmake --build . --config Release
```

---

## 1. 一键流水线（推荐）

假设 HF checkpoint 在 `/path/to/actionr1`（含 `config.json`、`model.safetensors` 等）：

```bash
cd /path/to/llama.cpp
chmod +x tools/mtmd/legacy-models/ACTION_R1_FULL_PIPELINE.sh

# 仅转换
./tools/mtmd/legacy-models/ACTION_R1_FULL_PIPELINE.sh /path/to/actionr1

# 转换 + 使用 Q4_K_M 量化 + 视频推理
ACTIONR1_USE_QUANTIZED=1 ./tools/mtmd/legacy-models/ACTION_R1_FULL_PIPELINE.sh \
  /path/to/actionr1 \
  /path/to/video.mp4 \
  "As an action recognition expert; throughout the video, which action conveyed by the characters is the most obvious to you?"
```

若使用 **自编译 ffmpeg**（如 `~/local/ffmpeg`），需设置库路径：

```bash
LD_LIBRARY_PATH="/home/$USER/local/ffmpeg/lib:$LD_LIBRARY_PATH" \
FFMPEG=/home/$USER/local/ffmpeg/bin/ffmpeg \
FFPROBE=/home/$USER/local/ffmpeg/bin/ffprobe \
ACTIONR1_USE_QUANTIZED=1 \
./tools/mtmd/legacy-models/ACTION_R1_FULL_PIPELINE.sh \
  /path/to/actionr1 \
  /path/to/video.mp4 \
  "As an action recognition expert; throughout the video, which action conveyed by the characters is the most obvious to you?"
```

---

## 2. 分步执行（转换 → 推理）

### 2.1 转换：HF → GGUF

```bash
cd /path/to/llama.cpp
HF_DIR=/path/to/actionr1
SCRIPT=tools/mtmd/legacy-models
PY=${UV_RUN_PY:-python3}

# Step 1: Surgery（提取 vision + mm_projector）
"$PY" "$SCRIPT/humanomni_surgery.py" -m "$HF_DIR"

# Step 2: LLM → model.gguf (f16)
"$PY" convert_hf_to_gguf.py "$HF_DIR" --outfile "$HF_DIR/model.gguf" --outtype f16

# Step 3: Vision + Projector → mmproj GGUF
"$PY" "$SCRIPT/convert_image_encoder_to_gguf.py" \
  -m "$HF_DIR/vision_extract" \
  --llava-projector "$HF_DIR/mm_projector.bin" \
  --projector-type humanomni \
  --clip-model-is-siglip \
  -o "$HF_DIR"
```

得到：
- `$HF_DIR/model.gguf`
- `$HF_DIR/mmproj-model-f16.gguf`

### 2.2 可选：量化 LLM

```bash
BUILD=build/bin  # 或你的 build 目录
"$BUILD/llama-quantize" "$HF_DIR/model.gguf" "$HF_DIR/model-Q4_K_M.gguf" Q4_K_M
```

### 2.3 视频推理

```bash
# 使用 f16 模型
ACTIONR1_MODEL_DIR=/path/to/actionr1 \
  ./tools/mtmd/legacy-models/run_actionr1_video.sh \
  /path/to/video.mp4 \
  "As an action recognition expert; throughout the video, which action conveyed by the characters is the most obvious to you?"

# 使用 Q4_K_M 量化模型
ACTIONR1_USE_QUANTIZED=1 ACTIONR1_MODEL_DIR=/path/to/actionr1 \
  ./tools/mtmd/legacy-models/run_actionr1_video.sh \
  /path/to/video.mp4 \
  "As an action recognition expert; throughout the video, which action conveyed by the characters is the most obvious to you?"
```

自编译 ffmpeg 时：

```bash
LD_LIBRARY_PATH="/home/$USER/local/ffmpeg/lib:$LD_LIBRARY_PATH" \
FFMPEG=/home/$USER/local/ffmpeg/bin/ffmpeg \
FFPROBE=/home/$USER/local/ffmpeg/bin/ffprobe \
ACTIONR1_USE_QUANTIZED=1 \
ACTIONR1_MODEL_DIR=/path/to/actionr1 \
./tools/mtmd/legacy-models/run_actionr1_video.sh \
  /path/to/video.mp4 \
  "Your prompt here"
```

### 2.4 直接调用 llama-mtmd-cli（跳过 run_actionr1_video）

先抽帧，再跑 CLI：

```bash
# 抽 3 帧示例（需 ffmpeg）
FRAMES=$(mktemp -d)
ffprobe -v error -count_frames -select_streams v:0 -show_entries stream=nb_read_frames -of csv=p=0 /path/to/video.mp4
# 用 ffmpeg 导出 frame_00.jpg, frame_01.jpg, ... 到 $FRAMES，此处略

./build/bin/llama-mtmd-cli \
  -m /path/to/actionr1/model.gguf \
  --mmproj /path/to/actionr1/mmproj-model-f16.gguf \
  --image "$FRAMES/frame_00.jpg,$FRAMES/frame_01.jpg,$FRAMES/frame_02.jpg" \
  -p "As an action recognition expert; throughout the video, which action conveyed by the characters is the most obvious to you?" \
  -c 4096 \
  -ngl 99
```

推荐用 `run_actionr1_video.sh` 做抽帧 + 调用，省去手写 ffmpeg。

---

## 3. 常用环境变量

| 变量 | 含义 |
|------|------|
| `ACTIONR1_MODEL_DIR` | 模型目录（含 `model.gguf`、`mmproj-model-f16.gguf`） |
| `ACTIONR1_USE_QUANTIZED=1` | 使用 `model-Q4_K_M.gguf`（若无则先量化） |
| `ACTIONR1_CTX_LEN` | 推理 context 长度，默认 4096；若报 “memory slot” 可改为 8192 |
| `FFMPEG` / `FFPROBE` | ffmpeg / ffprobe 路径 |
| `LD_LIBRARY_PATH` | ffmpeg 等库路径（自编译时常用） |
| `LLAMA_BUILD_DIR` | 含 `llama-mtmd-cli`、`llama-quantize` 的目录 |

---

## 4. 故障排查

- **“ffmpeg not found”**：安装 ffmpeg，或设置 `FFMPEG`、`FFPROBE`；自编译时加 `LD_LIBRARY_PATH`。
- **“failed to find a memory slot”**：增大 context，例如 `ACTIONR1_CTX_LEN=8192`。
- **“GGML_ASSERT(ggml_can_mul_mat)”**：已通过 HumanOmni FFN up/down 交换修复；若仍出现，请用最新 `clip.cpp`。
