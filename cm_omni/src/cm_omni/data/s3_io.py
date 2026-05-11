"""S3 IO helpers for data loading (WebDataset/JSONL/Parquet)."""

from __future__ import annotations

import os
import shlex
import shutil
import subprocess
import tempfile
from pathlib import Path
from typing import List, Sequence

try:  # pragma: no cover - optional during minimal env
    import webdataset as _wds  # type: ignore
except Exception:  # pragma: no cover
    _wds = None


def resolve_s3_reader_command() -> str:
    """Resolve the shell command template used to read S3 object bytes.

    The template may include `{url}` and should emit object bytes to stdout.
    Priority:
    1) `CM_OMNI_S3_READER_CMD`
    2) `aws s3 cp {url} -`
    3) `s3cmd cat {url}`
    """
    env_cmd = os.environ.get("CM_OMNI_S3_READER_CMD", "").strip()
    if env_cmd:
        return env_cmd
    if shutil.which("aws"):
        return "aws s3 cp {url} -"
    if shutil.which("s3cmd"):
        return "s3cmd cat {url}"
    return ""


def has_s3_reader_command() -> bool:
    return bool(resolve_s3_reader_command())


def _render_reader_command(url: str) -> str:
    template = resolve_s3_reader_command()
    if not template:
        raise RuntimeError(
            "No S3 reader command available. Set CM_OMNI_S3_READER_CMD "
            "or install awscli/s3cmd."
        )
    quoted = shlex.quote(url)
    if "{url}" in template:
        return template.format(url=quoted)
    return f"{template} {quoted}"


def s3_pipe_url(url: str) -> str:
    """Convert `s3://...` URL into `pipe:...` URL for WebDataset gopen."""
    if not url.startswith("s3://"):
        return url
    return "pipe:" + _render_reader_command(url)


def expand_urls(urls: Sequence[str]) -> List[str]:
    """Expand brace patterns in URLs (best-effort)."""
    out: List[str] = []
    for raw in urls:
        text = str(raw).strip()
        if not text:
            continue
        if _wds is not None and hasattr(_wds, "shardlists") and hasattr(_wds.shardlists, "expand_urls"):
            expanded = _wds.shardlists.expand_urls(text)
            if isinstance(expanded, list):
                out.extend([str(item) for item in expanded if str(item).strip()])
                continue
        out.append(text)
    return out


def download_object_to_temp(url: str, *, suffix: str = "") -> Path:
    """Download object bytes using configured reader command into a temp file."""
    command = _render_reader_command(url)
    fd, tmp_name = tempfile.mkstemp(prefix="cm_omni_s3_", suffix=suffix)
    os.close(fd)
    target = Path(tmp_name)
    with target.open("wb") as f:
        proc = subprocess.run(command, shell=True, stdout=f, stderr=subprocess.PIPE, check=False)
    if proc.returncode != 0:
        stderr = proc.stderr.decode("utf-8", errors="ignore")
        target.unlink(missing_ok=True)
        raise RuntimeError(f"S3 reader command failed for {url}: rc={proc.returncode}, stderr={stderr.strip()}")
    return target

