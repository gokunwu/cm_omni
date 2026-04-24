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
