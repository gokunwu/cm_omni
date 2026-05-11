# Data Format

## 1. JSONL（开发与小规模）

每行一个样本，例如：

```json
{"text": "hello world", "image": [[0.1, 0.2]], "audio": [[0.3, 0.4]], "video": [[0.5, 0.6]]}
```

字段说明：
- `text`: string，必需
- `image`: `List[List[float]]`，可选，形状约 `[N_patch, C_img]`
- `audio`: `List[List[float]]`，可选，形状约 `[T_audio, C_audio]`
- `video`: `List[List[float]]`，可选，形状约 `[T_video, C_video]`

## 1.1 多模态样例（分字段示意）

text 样例：

```json
{"text": "describe the image and read the spoken prompt"}
```

image 样例（已提取 patch 特征）：

```json
{"image": [[0.12, -0.08, 0.31], [0.05, 0.11, -0.22]]}
```

image 原始文件路径样例（启用 `runtime.enable_raw_media_frontend=true`）：

```json
{"image": "/data/images/sample_001.jpg"}
```

audio 样例（已提取帧特征）：

```json
{"audio": [[0.01, 0.02, -0.01], [0.03, 0.00, 0.04], [0.02, -0.01, 0.01]]}
```

audio 原始文件路径样例：

```json
{"audio": "/data/audio/sample_001.wav"}
```

video 样例（已提取帧特征）：

```json
{"video": [[0.2, -0.1, 0.0], [0.25, -0.05, 0.1]]}
```

video 原始文件路径样例：

```json
{"video": "/data/video/sample_001.mp4"}
```

## 2. WebDataset（大规模文本/图像）

- 使用 `.tar` shards。
- 通过 `src/cm_omni/data/webdataset_loader.py` 加载。
- 本地未安装 `webdataset` 时返回空数据集并告警（graceful fallback）。

## 3. Parquet（大规模音频/视频特征）

- 通过 `src/cm_omni/data/parquet_loader.py` 读取。
- 依赖 `pandas+pyarrow`。
- 本地缺失依赖时返回空记录并告警（graceful fallback）。

## 4. Collator 输出字段

`OmniBatchCollator` 输出：
- `text_input_ids`: `[B, T_text]`
- `attention_mask`: `[B, T_text]`
- `text_labels`: `[B, T_text]`（pad 位置为 `-100`）
- `image_inputs`: `[B, T_img, C]` 或 `None`
- `audio_inputs`: `[B, T_aud, C]` 或 `None`
- `video_inputs`: `[B, T_vid, C]` 或 `None`
- `speech_labels`: `[B, T, K]` 或 `None`

当 `runtime.speech_codec_backend=hf_encodec` 且样本缺失 `speech_labels/codec_tokens` 时，
pipeline 会尝试对 `audio` 路径执行 neural codec 编码，自动生成 `speech_labels`。

## 5. Talker 训练数据样例

Talker 阶段可直接喂隐状态监督（不经过前端 encoder）：

```json
{
  "hidden_states": [[0.01, -0.02, 0.03], [0.04, 0.01, -0.01]],
  "text_labels": [12, 45],
  "speech_labels": [[101, 55, 9, 7], [88, 40, 2, 1]]
}
```

字段说明：
- `hidden_states`: `[T, D]`
- `text_labels`: `[T]`
- `speech_labels`: `[T, K]`（`K=num_speech_codebooks`）

## 6. 3B Data Manifest（strict 模式）

示例：`configs/manifests/stage2_omni_pretrain_3b_manifest.yaml`

字段：
- `stage`: 阶段名
- `train` / `eval`: 列表
- 每条 entry 包含：
  - `path`
  - `format` (`jsonl` / `parquet` / `webdataset`)
  - `required_fields`

校验命令：

```bash
bash scripts/16_validate_data_manifest.sh configs/manifests/stage2_omni_pretrain_3b_manifest.yaml
```
