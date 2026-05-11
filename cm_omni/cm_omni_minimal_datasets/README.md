# CM-Omni 最小训练数据样例包

本包包含三类最小数据，用于在 GPU 服务器上验证 from-scratch 训练工程的读取、collator、forward、loss、checkpoint 链路。

## 目录

```text
data/
  text_pretrain.jsonl              文本预训练样例
  omni_sft.jsonl                   多模态理解样例：image/audio + text -> text
  omni_sft_video_optional.jsonl    视频样例模板：替换真实 assets/video_001.mp4 后启用
  talker_codec.jsonl               Talker 训练样例：text -> codec tokens
  *_train.jsonl                    训练切分
  *_val.jsonl                      验证切分

assets/
  image_001.png 或 image_001.ppm   合成测试图片
  audio_001.wav                    合成正弦波音频
  video_001_PLACEHOLDER.txt        视频占位说明
```

## 使用建议

1. 先用这些数据跑 tiny 模型 10-100 step，验证训练代码闭环。
2. 不要用这些样例评估模型效果，它们只用于工程链路测试。
3. Talker 的 codec_tokens 是合成占位 token，不是真实 speech codec 输出；正式训练需要用 EnCodec/SoundStream/SpeechTokenizer 等 codec 生成真实 token。
4. 如果训练代码要求字段名为 `image`、`audio`、`video`，建议在 data loader 中兼容 `path` 字段。
