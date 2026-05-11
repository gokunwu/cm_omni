#!/usr/bin/env python3
"""Download open datasets and convert to CM-Omni training JSONL files.

Outputs:
  - stage1_text_{train,val}.jsonl
  - stage2_omni_{train,val}.jsonl
  - stage3_talker_{train,val}.jsonl

This script prioritizes practical, reproducible conversion for initial training.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import random
import shutil
import subprocess
import sys
import urllib.request
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Dict, Iterator


TEXT_KEYS = (
    "text",
    "content",
    "raw_content",
    "article",
    "document",
    "caption",
    "caption_alt_text_description",
    "caption_reference_description",
    "context_page_description",
    "context_section_description",
)


@dataclass
class OutputWriters:
    stage1_train: Any
    stage1_val: Any
    stage2_train: Any
    stage2_val: Any
    stage3_train: Any
    stage3_val: Any


def _import_dataset_tools() -> tuple[Any, Any]:
    try:
        from datasets import Audio, load_dataset  # type: ignore
    except Exception as exc:
        raise RuntimeError(
            "Missing dependency 'datasets'. Install with: pip install datasets"
        ) from exc
    return load_dataset, Audio


def _stable_id(prefix: str, payload: str) -> str:
    digest = hashlib.sha1(payload.encode("utf-8")).hexdigest()[:16]
    return f"{prefix}_{digest}"


def _extract_text(row: Dict[str, Any]) -> str:
    for key in TEXT_KEYS:
        value = row.get(key)
        if isinstance(value, str):
            text = value.strip()
            if text:
                return text
    messages = row.get("messages")
    if isinstance(messages, list):
        chunks: list[str] = []
        for msg in messages:
            if not isinstance(msg, dict):
                continue
            content = msg.get("content")
            if isinstance(content, str) and content.strip():
                chunks.append(content.strip())
            elif isinstance(content, list):
                for item in content:
                    if isinstance(item, dict) and item.get("type") == "text":
                        txt = item.get("text")
                        if isinstance(txt, str) and txt.strip():
                            chunks.append(txt.strip())
        if chunks:
            return " ".join(chunks)
    return ""


def _is_val(sample_id: str, val_ratio: float) -> bool:
    if val_ratio <= 0:
        return False
    bucket = int(hashlib.md5(sample_id.encode("utf-8")).hexdigest()[:8], 16) % 10_000
    return bucket < int(val_ratio * 10_000)


def _write_jsonl_line(fh: Any, row: Dict[str, Any]) -> None:
    fh.write(json.dumps(row, ensure_ascii=False) + "\n")


def _download_file(url: str, target_path: Path, timeout_s: int = 30) -> bool:
    target_path.parent.mkdir(parents=True, exist_ok=True)
    try:
        with urllib.request.urlopen(url, timeout=timeout_s) as resp:
            data = resp.read()
        target_path.write_bytes(data)
        return True
    except Exception:
        return False


def _try_download_video_with_ytdlp(url: str, target_path: Path) -> bool:
    if shutil.which("yt-dlp") is None:
        return False
    target_path.parent.mkdir(parents=True, exist_ok=True)
    cmd = [
        "yt-dlp",
        "--no-playlist",
        "-f",
        "mp4/best[ext=mp4]/best",
        "-o",
        str(target_path),
        url,
    ]
    try:
        subprocess.run(cmd, check=True, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
    except Exception:
        return False
    return target_path.exists()


def _iter_stream_rows(
    load_dataset: Any,
    dataset_name: str,
    split: str,
    subset: str | None,
    max_rows: int,
    trust_remote_code: bool = False,
) -> Iterator[Dict[str, Any]]:
    kwargs: Dict[str, Any] = {"split": split, "streaming": True}
    if subset:
        kwargs["name"] = subset
    if trust_remote_code:
        kwargs["trust_remote_code"] = True
    ds = load_dataset(dataset_name, **kwargs)
    count = 0
    for row in ds:
        if not isinstance(row, dict):
            continue
        yield row
        count += 1
        if count >= max_rows:
            break


def convert_text_sources(
    load_dataset: Any,
    writers: OutputWriters,
    *,
    max_rows_per_source: int,
    val_ratio: float,
) -> int:
    sources = [
        ("HuggingFaceFW/fineweb-edu", None, "train"),
        ("HuggingFaceFW/fineweb", None, "train"),
        ("allenai/dolma", None, "train"),
    ]
    written = 0
    for ds_name, subset, split in sources:
        for row in _iter_stream_rows(
            load_dataset,
            dataset_name=ds_name,
            subset=subset,
            split=split,
            max_rows=max_rows_per_source,
        ):
            text = _extract_text(row)
            if not text:
                continue
            sample_id = _stable_id("text", text[:512])
            record = {"id": sample_id, "source": ds_name, "text": text}
            if _is_val(sample_id, val_ratio):
                _write_jsonl_line(writers.stage1_val, record)
            else:
                _write_jsonl_line(writers.stage1_train, record)
            written += 1
    return written


def convert_wit_to_stage2(
    load_dataset: Any,
    writers: OutputWriters,
    *,
    assets_root: Path,
    max_rows: int,
    val_ratio: float,
    download_images: bool,
) -> int:
    written = 0
    image_dir = assets_root / "images"
    for row in _iter_stream_rows(
        load_dataset,
        dataset_name="wikimedia/wit_base",
        subset=None,
        split="train",
        max_rows=max_rows,
    ):
        text = _extract_text(row)
        image_url = row.get("image_url")
        if not text or not isinstance(image_url, str) or not image_url:
            continue
        sample_id = _stable_id("omni_img", image_url)
        local_rel = f"assets/images/{sample_id}.jpg"
        local_abs = assets_root.parent / local_rel
        ok = True
        if download_images and not local_abs.exists():
            ok = _download_file(image_url, local_abs)
        if not ok:
            continue
        record = {
            "id": sample_id,
            "modality": ["image", "text"],
            "messages": [
                {
                    "role": "user",
                    "content": [
                        {"type": "image", "path": local_rel},
                        {"type": "text", "text": text},
                    ],
                }
            ],
            "text": text,
            "image": local_rel,
            "source": "wikimedia/wit_base",
        }
        if _is_val(sample_id, val_ratio):
            _write_jsonl_line(writers.stage2_val, record)
        else:
            _write_jsonl_line(writers.stage2_train, record)
        written += 1
    return written


def convert_common_voice_to_stage23(
    load_dataset: Any,
    Audio: Any,
    writers: OutputWriters,
    *,
    assets_root: Path,
    max_rows: int,
    val_ratio: float,
    language: str,
) -> int:
    try:
        ds = load_dataset(
            "mozilla-foundation/common_voice_10_0",
            language,
            split="train",
            streaming=False,
        )
        ds = ds.cast_column("audio", Audio(sampling_rate=24_000))
    except Exception as exc:
        print(f"[warn] common voice load failed: {exc!r}", file=sys.stderr)
        return 0

    try:
        import soundfile as sf  # type: ignore
    except Exception as exc:
        print(
            "[warn] missing soundfile for audio export. Install with: pip install soundfile",
            file=sys.stderr,
        )
        print(f"[warn] detail: {exc!r}", file=sys.stderr)
        return 0

    audio_dir = assets_root / "audio"
    audio_dir.mkdir(parents=True, exist_ok=True)
    written = 0
    for idx, row in enumerate(ds):
        if idx >= max_rows:
            break
        if not isinstance(row, dict):
            continue
        text = (row.get("sentence") or "").strip()
        audio = row.get("audio")
        if not text or not isinstance(audio, dict):
            continue
        array = audio.get("array")
        sampling_rate = int(audio.get("sampling_rate") or 24_000)
        if array is None:
            continue
        sample_id = _stable_id("speech", f"{language}:{idx}:{text[:128]}")
        wav_rel = f"assets/audio/{sample_id}.wav"
        wav_abs = assets_root.parent / wav_rel
        sf.write(str(wav_abs), array, samplerate=sampling_rate)

        stage2_record = {
            "id": f"{sample_id}_omni",
            "modality": ["audio", "text"],
            "text": text,
            "audio": wav_rel,
            "source": "mozilla-foundation/common_voice_10_0",
        }
        stage3_record = {
            "id": f"{sample_id}_talker",
            "text": text,
            "audio": wav_rel,
            "source": "mozilla-foundation/common_voice_10_0",
        }
        if _is_val(sample_id, val_ratio):
            _write_jsonl_line(writers.stage2_val, stage2_record)
            _write_jsonl_line(writers.stage3_val, stage3_record)
        else:
            _write_jsonl_line(writers.stage2_train, stage2_record)
            _write_jsonl_line(writers.stage3_train, stage3_record)
        written += 1
    return written


def convert_webvid_to_stage2(
    load_dataset: Any,
    writers: OutputWriters,
    *,
    assets_root: Path,
    max_rows: int,
    val_ratio: float,
    download_videos: bool,
) -> int:
    written = 0
    video_dir = assets_root / "video"
    for row in _iter_stream_rows(
        load_dataset,
        dataset_name="TempoFunk/webvid-10M",
        subset=None,
        split="train",
        max_rows=max_rows,
    ):
        if not isinstance(row, dict):
            continue
        text = _extract_text(row)
        url = row.get("contentUrl") or row.get("video_url") or row.get("url")
        if not text or not isinstance(url, str):
            continue
        sample_id = _stable_id("omni_vid", url)
        rel_path = f"assets/video/{sample_id}.mp4"
        abs_path = assets_root.parent / rel_path
        ok = True
        if download_videos and not abs_path.exists():
            ok = _try_download_video_with_ytdlp(url, abs_path)
        if not ok:
            continue
        record = {
            "id": sample_id,
            "modality": ["video", "text"],
            "text": text,
            "video": rel_path,
            "source": "TempoFunk/webvid-10M",
        }
        if _is_val(sample_id, val_ratio):
            _write_jsonl_line(writers.stage2_val, record)
        else:
            _write_jsonl_line(writers.stage2_train, record)
        written += 1
    return written


def write_manifest(out_root: Path) -> None:
    stage1 = {
        "stage": "text_pretrain",
        "train": [{"path": str((out_root / "stage1_text_train.jsonl").resolve()), "format": "jsonl", "required_fields": ["text"]}],
        "eval": [{"path": str((out_root / "stage1_text_val.jsonl").resolve()), "format": "jsonl", "required_fields": ["text"]}],
    }
    stage2 = {
        "stage": "omni_pretrain",
        "train": [{"path": str((out_root / "stage2_omni_train.jsonl").resolve()), "format": "jsonl", "required_fields": ["text"]}],
        "eval": [{"path": str((out_root / "stage2_omni_val.jsonl").resolve()), "format": "jsonl", "required_fields": ["text"]}],
    }
    stage3 = {
        "stage": "talker",
        "train": [{"path": str((out_root / "stage3_talker_train.jsonl").resolve()), "format": "jsonl", "required_fields": ["text"]}],
        "eval": [{"path": str((out_root / "stage3_talker_val.jsonl").resolve()), "format": "jsonl", "required_fields": ["text"]}],
    }
    (out_root / "manifests").mkdir(parents=True, exist_ok=True)
    for name, obj in (("stage1_manifest.json", stage1), ("stage2_manifest.json", stage2), ("stage3_manifest.json", stage3)):
        (out_root / "manifests" / name).write_text(json.dumps(obj, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description="Download and convert open datasets for CM-Omni training.")
    p.add_argument("--out-root", type=str, default="data/open_omni_converted")
    p.add_argument("--val-ratio", type=float, default=0.01)
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--max-text-per-source", type=int, default=200000)
    p.add_argument("--max-wit", type=int, default=200000)
    p.add_argument("--max-commonvoice", type=int, default=200000)
    p.add_argument("--max-webvid", type=int, default=100000)
    p.add_argument("--commonvoice-lang", type=str, default="en")
    p.add_argument("--download-images", action="store_true")
    p.add_argument("--download-videos", action="store_true")
    p.add_argument(
        "--sources",
        nargs="+",
        default=["text", "wit", "commonvoice"],
        choices=["text", "wit", "commonvoice", "webvid"],
        help="Which sources to convert.",
    )
    return p.parse_args()


def main() -> None:
    args = parse_args()
    random.seed(args.seed)

    out_root = Path(args.out_root).resolve()
    out_root.mkdir(parents=True, exist_ok=True)
    assets_root = out_root / "assets"
    assets_root.mkdir(parents=True, exist_ok=True)

    load_dataset, Audio = _import_dataset_tools()

    writers = OutputWriters(
        stage1_train=(out_root / "stage1_text_train.jsonl").open("w", encoding="utf-8"),
        stage1_val=(out_root / "stage1_text_val.jsonl").open("w", encoding="utf-8"),
        stage2_train=(out_root / "stage2_omni_train.jsonl").open("w", encoding="utf-8"),
        stage2_val=(out_root / "stage2_omni_val.jsonl").open("w", encoding="utf-8"),
        stage3_train=(out_root / "stage3_talker_train.jsonl").open("w", encoding="utf-8"),
        stage3_val=(out_root / "stage3_talker_val.jsonl").open("w", encoding="utf-8"),
    )
    stats: Dict[str, int] = {"text": 0, "wit": 0, "commonvoice": 0, "webvid": 0}
    try:
        if "text" in args.sources:
            stats["text"] = convert_text_sources(
                load_dataset,
                writers,
                max_rows_per_source=max(1, args.max_text_per_source),
                val_ratio=args.val_ratio,
            )
            print(f"[done] text records: {stats['text']}")
        if "wit" in args.sources:
            stats["wit"] = convert_wit_to_stage2(
                load_dataset,
                writers,
                assets_root=assets_root,
                max_rows=max(1, args.max_wit),
                val_ratio=args.val_ratio,
                download_images=bool(args.download_images),
            )
            print(f"[done] wit records: {stats['wit']}")
        if "commonvoice" in args.sources:
            stats["commonvoice"] = convert_common_voice_to_stage23(
                load_dataset,
                Audio,
                writers,
                assets_root=assets_root,
                max_rows=max(1, args.max_commonvoice),
                val_ratio=args.val_ratio,
                language=args.commonvoice_lang,
            )
            print(f"[done] commonvoice records: {stats['commonvoice']}")
        if "webvid" in args.sources:
            stats["webvid"] = convert_webvid_to_stage2(
                load_dataset,
                writers,
                assets_root=assets_root,
                max_rows=max(1, args.max_webvid),
                val_ratio=args.val_ratio,
                download_videos=bool(args.download_videos),
            )
            print(f"[done] webvid records: {stats['webvid']}")
    finally:
        writers.stage1_train.close()
        writers.stage1_val.close()
        writers.stage2_train.close()
        writers.stage2_val.close()
        writers.stage3_train.close()
        writers.stage3_val.close()

    write_manifest(out_root)
    print(f"[ok] output root: {out_root}")
    print(f"[ok] manifests: {(out_root / 'manifests').resolve()}")


if __name__ == "__main__":
    main()
