# 数据格式说明

## 1. 文本预训练样例

```json
{"id": "text_000001", "source": "synthetic_demo", "text": "训练文本..."}
```

## 2. 多模态理解样例

```json
{
  "id": "omni_000001_image",
  "modality": ["image", "text"],
  "messages": [
    {
      "role": "user",
      "content": [
        {"type": "image", "path": "assets/image_001.png"},
        {"type": "text", "text": "请描述这张图片。"}
      ]
    },
    {
      "role": "assistant",
      "content": [
        {"type": "text", "text": "这是回答。"}
      ]
    }
  ]
}
```

## 3. Talker codec-token 样例

单 codebook：

```json
{
  "text": "你好，我是一个原生多模态助手。",
  "codec_format": "single_codebook_demo",
  "codec_tokens": [12, 53, 98, 104]
}
```

多 codebook/RVQ：

```json
{
  "text": "Thinker 负责理解和推理。",
  "codec_format": "rvq_multicodebook_demo",
  "num_codebooks": 4,
  "codec_tokens": [[12,31,44,52], [15,37,49,61]]
}
```
