"""S3 IO helper tests."""

from __future__ import annotations

from pathlib import Path

import pytest

from cm_omni.data import s3_io
from cm_omni.data.webdataset_loader import build_webdataset


def test_expand_urls_with_braces() -> None:
    urls = s3_io.expand_urls(["s3://bucket/path/{000..002}.tar"])
    assert len(urls) == 3
    assert urls[0].endswith("000.tar")
    assert urls[-1].endswith("002.tar")


def test_s3_pipe_url_uses_env_template(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("CM_OMNI_S3_READER_CMD", "echo {url}")
    pipe = s3_io.s3_pipe_url("s3://bucket/a.tar")
    assert pipe.startswith("pipe:echo ")
    assert "s3://bucket/a.tar" in pipe


def test_download_object_to_temp_with_cat_template(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
) -> None:
    local = tmp_path / "sample.txt"
    local.write_text("hello s3 helper\n", encoding="utf-8")
    monkeypatch.setenv("CM_OMNI_S3_READER_CMD", "cat {url}")
    out = s3_io.download_object_to_temp(local.as_posix(), suffix=".txt")
    try:
        assert out.exists()
        assert out.read_text(encoding="utf-8") == "hello s3 helper\n"
    finally:
        out.unlink(missing_ok=True)


def test_webdataset_builder_strict_s3_without_reader_raises(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.delenv("CM_OMNI_S3_READER_CMD", raising=False)
    if s3_io.resolve_s3_reader_command():
        pytest.skip("Environment already has aws/s3cmd available")
    with pytest.raises(RuntimeError, match="S3 shards detected"):
        _ = build_webdataset(["s3://bucket/train/000.tar"], strict_s3=True)

