#!/usr/bin/env python3
"""Validate S3 read chain for WebDataset-style streaming."""

from __future__ import annotations

import argparse

from cm_omni.data.s3_io import expand_urls, has_s3_reader_command, s3_pipe_url


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Validate S3 access chain with configured reader command")
    parser.add_argument("--url", required=True, help="S3 URL (supports brace expansion)")
    parser.add_argument("--max-bytes", type=int, default=64)
    parser.add_argument("--skip-read", action="store_true")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    urls = expand_urls([args.url])
    if not urls:
        raise SystemExit("No URLs after expansion")
    first = urls[0]
    print(f"[s3-validate] expanded_urls={len(urls)} first={first}")

    if first.startswith("s3://") and not has_s3_reader_command():
        raise SystemExit(
            "S3 reader command unavailable. Set CM_OMNI_S3_READER_CMD or install awscli/s3cmd."
        )

    pipe_url = s3_pipe_url(first)
    print(f"[s3-validate] pipe_url={pipe_url}")
    if args.skip_read:
        print("[s3-validate] skip-read enabled, only reader chain/config validated")
        return

    try:
        import webdataset as wds  # type: ignore
    except Exception as exc:
        raise SystemExit(f"webdataset import failed: {exc!r}") from exc

    with wds.gopen(pipe_url, "rb") as stream:
        chunk = stream.read(max(1, args.max_bytes))
    if not chunk:
        raise SystemExit("Read returned zero bytes from stream")
    print(f"[s3-validate] read_bytes={len(chunk)} PASS")


if __name__ == "__main__":
    main()

