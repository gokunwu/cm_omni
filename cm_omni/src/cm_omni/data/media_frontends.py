"""Raw media frontends for image/audio/video feature extraction."""

from __future__ import annotations

import math
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
from torch import Tensor


def _fit_feature_tensor(value: Tensor, seq_len: int, feat_dim: int) -> Tensor:
    tensor = value.to(torch.float32)
    if tensor.ndim == 1:
        tensor = tensor.unsqueeze(0)
    elif tensor.ndim > 2:
        tensor = tensor.reshape(tensor.shape[0], -1)

    if tensor.shape[-1] < feat_dim:
        pad = torch.zeros((tensor.shape[0], feat_dim - tensor.shape[-1]), dtype=tensor.dtype)
        tensor = torch.cat([tensor, pad], dim=-1)
    elif tensor.shape[-1] > feat_dim:
        tensor = tensor[:, :feat_dim]

    if tensor.shape[0] < seq_len:
        repeat = (seq_len + tensor.shape[0] - 1) // max(tensor.shape[0], 1)
        tensor = tensor.repeat(repeat, 1)
    return tensor[:seq_len, :]


def _image_to_dense_vector(image_hw3: Tensor, feat_dim: int) -> Tensor:
    chw = image_hw3.permute(2, 0, 1).unsqueeze(0)
    side = max(1, int(math.ceil(math.sqrt(float(feat_dim) / 3.0))))
    pooled = F.adaptive_avg_pool2d(chw, (side, side)).flatten()
    if pooled.numel() < feat_dim:
        out = torch.zeros((feat_dim,), dtype=pooled.dtype)
        out[: pooled.numel()] = pooled
        return out
    return pooled[:feat_dim]


def load_image_feature_sequence(path: str | Path, seq_len: int, feat_dim: int) -> Tensor:
    try:
        from PIL import Image  # type: ignore
    except Exception as exc:
        raise RuntimeError("Pillow is required for raw image frontend") from exc

    image = Image.open(path).convert("RGB")
    tensor = torch.from_numpy(np.array(image)).to(torch.float32) / 255.0
    vec = _image_to_dense_vector(tensor, feat_dim=feat_dim)
    features = vec.unsqueeze(0).repeat(max(seq_len, 1), 1)
    return _fit_feature_tensor(features, seq_len=seq_len, feat_dim=feat_dim)


def load_audio_waveform(path: str | Path, sample_rate: int = 24000) -> Tensor:
    waveform: Tensor
    sr: int
    try:
        import torchaudio  # type: ignore

        waveform, sr = torchaudio.load(str(path))
    except Exception:
        try:
            import soundfile as sf  # type: ignore
        except Exception as exc:
            raise RuntimeError("torchaudio or soundfile is required for raw audio frontend") from exc
        data, sr = sf.read(str(path), always_2d=True, dtype="float32")
        waveform = torch.from_numpy(data.T.copy())

    if waveform.ndim != 2:
        raise ValueError(f"Unexpected waveform shape from {path}: {tuple(waveform.shape)}")
    if waveform.size(0) > 1:
        waveform = waveform.mean(dim=0, keepdim=True)
    if sr != sample_rate:
        try:
            import torchaudio  # type: ignore

            waveform = torchaudio.functional.resample(waveform, orig_freq=sr, new_freq=sample_rate)
        except Exception:
            try:
                import librosa  # type: ignore
            except Exception as exc:
                raise RuntimeError("Resampling requires torchaudio.functional or librosa") from exc
            resampled = librosa.resample(waveform.squeeze(0).numpy(), orig_sr=sr, target_sr=sample_rate)
            waveform = torch.from_numpy(np.asarray(resampled, dtype=np.float32)).unsqueeze(0)
    return waveform.to(torch.float32)


def load_audio_feature_sequence(path: str | Path, seq_len: int, feat_dim: int, sample_rate: int = 24000) -> Tensor:
    waveform = load_audio_waveform(path, sample_rate=sample_rate)
    n_mels = max(8, min(128, feat_dim))
    try:
        import torchaudio  # type: ignore

        mel = torchaudio.transforms.MelSpectrogram(
            sample_rate=sample_rate,
            n_fft=1024,
            hop_length=320,
            n_mels=n_mels,
            center=True,
        )(waveform)
        log_mel = torch.log1p(mel).squeeze(0).transpose(0, 1)
    except Exception:
        try:
            import librosa  # type: ignore
        except Exception as exc:
            raise RuntimeError("Mel frontend requires torchaudio or librosa") from exc
        mel_np = librosa.feature.melspectrogram(
            y=waveform.squeeze(0).numpy(),
            sr=sample_rate,
            n_fft=1024,
            hop_length=320,
            n_mels=n_mels,
            power=2.0,
        )
        log_mel = torch.from_numpy(np.log1p(mel_np).astype(np.float32)).transpose(0, 1)
    return _fit_feature_tensor(log_mel, seq_len=seq_len, feat_dim=feat_dim)


def load_video_feature_sequence(path: str | Path, seq_len: int, feat_dim: int) -> Tensor:
    try:
        from decord import VideoReader, cpu  # type: ignore
    except Exception as exc:
        raise RuntimeError("decord is required for raw video frontend") from exc

    reader = VideoReader(str(path), ctx=cpu(0))
    total_frames = len(reader)
    if total_frames <= 0:
        raise RuntimeError(f"Video has no readable frames: {path}")

    if total_frames >= seq_len:
        frame_ids = torch.linspace(0, total_frames - 1, steps=seq_len).round().to(torch.long).tolist()
    else:
        frame_ids = list(range(total_frames))

    batch = reader.get_batch(frame_ids).asnumpy()
    frames = torch.from_numpy(batch).to(torch.float32) / 255.0
    vectors = [_image_to_dense_vector(frame, feat_dim=feat_dim) for frame in frames]
    feature_seq = torch.stack(vectors, dim=0)
    return _fit_feature_tensor(feature_seq, seq_len=seq_len, feat_dim=feat_dim)
