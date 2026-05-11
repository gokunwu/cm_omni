"""CLI help checks for training/debug entrypoints."""

from __future__ import annotations

import os
import subprocess
import sys
from typing import Iterable


def _run_help(module: str) -> subprocess.CompletedProcess[str]:
    env = dict(os.environ)
    env.setdefault("HF_HUB_OFFLINE", "1")
    env.setdefault("TRANSFORMERS_OFFLINE", "1")
    env.setdefault("CM_OMNI_ALLOW_MODEL_DOWNLOAD", "0")
    return subprocess.run(
        [sys.executable, "-m", module, "--help"],
        check=False,
        capture_output=True,
        text=True,
        env=env,
        timeout=60,
    )


def test_training_entrypoints_support_help() -> None:
    modules: Iterable[str] = (
        "cm_omni.training.train_text_pretrain",
        "cm_omni.training.train_omni_pretrain",
        "cm_omni.training.train_talker",
    )
    for module in modules:
        result = _run_help(module)
        assert result.returncode == 0, f"help failed for {module}: {result.stderr}"
        assert "usage:" in result.stdout.lower(), f"no usage output for {module}"


def test_debug_and_data_entrypoints_support_help() -> None:
    modules: Iterable[str] = (
        "cm_omni.training.infer_debug",
        "cm_omni.data.train_tokenizer",
    )
    for module in modules:
        result = _run_help(module)
        assert result.returncode == 0, f"help failed for {module}: {result.stderr}"
        assert "usage:" in result.stdout.lower(), f"no usage output for {module}"
