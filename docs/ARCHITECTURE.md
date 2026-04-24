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

## 2. Thinker-Talker 流程

1. 四模态输入编码到统一 `d_model`
2. 拼接后构造 `position_ids/modality_ids/time_ids`
3. Thinker 进行跨模态因果推理
4. Talker 输出文本 token 与 speech token logits

## 3. TMRoPE-like 设计

- 文本、图像、音频、视频共享 RoPE 基础形式。
- 音频/视频通过模态倍率调制 `time_ids` 相位，实现时间对齐风格编码。
- 支持长上下文 scaling（`rope_scaling`）。

## 4. Streaming Talker

- `StreamingTalkerDecoder` 维护 GRU 隐状态。
- `step()` 单步增量解码 speech/text logits。
- `decode_sequence()` 可与 full forward 对齐。

## 5. 训练可扩展点

- FSDP 封装：仅 Linux + CUDA 环境启用。
- DeepSpeed 封装：仅 Linux + CUDA + deepspeed 可用时启用。
- Speech codec：`SpeechCodecTokenizer` 协议接口可替换真实神经 codec。
