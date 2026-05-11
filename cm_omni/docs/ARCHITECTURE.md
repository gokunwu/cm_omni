# Architecture

## 1. 总览

`CMOmniModel` = `OmniInputEncoders` + `ThinkerModel` + `TalkerModel`

1. `OmniInputEncoders`
- Text: token embedding
- Image: patch feature projection
- Audio: block-wise temporal pooling + projection
- Video: block-wise temporal pooling + projection

2. `ThinkerModel`
- 多层 Transformer block
- 注意力中支持 TMRoPE-like 时间对齐
- 统一融合序列推理（text/image/audio/video 拼接）

3. `TalkerModel`
- text logits head
- speech logits head（`num_codebooks x speech_vocab_size`）
- GRU 状态路径支持流式解码

4. `SpeechCodecTokenizer` / `HFEncodecCodec` / `DummyRVQCodec`
- 训练数据侧：把波形编码为离散 speech tokens（`[B, T, K]`）。
- 训练目标侧：作为 `speech_labels` 监督 `TalkerModel.speech_head`。
- 推理后处理侧：把 Talker 生成的 speech tokens 解码回波形。

5. Raw Media Frontends
- `image`: PIL 路径加载 + 自适应池化生成 patch 特征序列
- `audio`: torchaudio 读取 + log-mel 特征
- `video`: decord 读取抽帧 + 帧级特征向量
- 启用方式：`runtime.enable_raw_media_frontend=true`
- strict 模式：`runtime.strict_media_frontend=true`

## 2. Thinker-Talker 流程

1. 四模态输入编码到统一 `d_model`
2. 拼接后构造 `position_ids/modality_ids/time_ids`
3. Thinker 进行跨模态因果推理
4. Talker 输出文本 token 与 speech token logits
5. speech token 可通过 codec 解码为音频

关系图（逻辑）：

1. `text/image/audio/video` -> `OmniInputEncoders`
2. `OmniInputEncoders` -> `ThinkerModel`（含 TMRoPE）
3. `ThinkerModel.hidden_states` -> `TalkerModel`
4. `TalkerModel.text_logits` -> 文本 token
5. `TalkerModel.speech_logits` -> speech token -> `SpeechCodecTokenizer.decode`

## 3. TMRoPE-like 设计

- 文本、图像、音频、视频共享 RoPE 基础形式。
- 音频/视频通过模态倍率调制 `time_ids` 相位，实现时间对齐风格编码。
- 支持长上下文 scaling（`rope_scaling`）。

## 4. Block-wise Encoder 作用

- `AudioBlockEncoder`：先按 `audio_block_size` 聚合帧，再映射到 `d_model`。
- `VideoBlockEncoder`：先按 `video_block_size` 聚合时间帧，再映射到 `d_model`。
- 目标：降低长时序音视频 token 数，控制注意力成本，并保持时间结构。

## 5. Streaming Talker

- `StreamingTalkerDecoder` 维护 GRU 隐状态。
- `step()` 单步增量解码 speech/text logits。
- `decode_sequence()` 可与 full forward 对齐。

## 6. 训练可扩展点

- FSDP 封装：仅 Linux + CUDA 环境启用。
- DeepSpeed 封装：仅 Linux + CUDA + deepspeed 可用时启用。
- Speech codec：`SpeechCodecTokenizer` 协议接口支持 `hf_encodec` 本地模型后端。
