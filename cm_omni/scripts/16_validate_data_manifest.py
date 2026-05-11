#!/usr/bin/env python3
"""Validate stage data manifest file."""

from __future__ import annotations

import argparse
from pathlib import Path

from cm_omni.training.data_manifest import validate_data_manifest


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Validate CM-Omni stage data manifest")
    parser.add_argument("--manifest", required=True, help="manifest yaml path")
    parser.add_argument("--data-root", type=str, default="", help="optional data root for relative paths")
    parser.add_argument("--max-samples", type=int, default=16)
    parser.add_argument("--strict-dependencies", action="store_true")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    errors, warnings, summary = validate_data_manifest(
        manifest_path=args.manifest,
        data_root=args.data_root,
        max_samples=max(1, int(args.max_samples)),
        strict_dependencies=bool(args.strict_dependencies),
    )
    if errors:
        print("[manifest] FAIL")
        print(f"[manifest] summary={summary}")
        for idx, item in enumerate(errors, 1):
            print(f"[manifest][error {idx}] {item}")
        for idx, item in enumerate(warnings, 1):
            print(f"[manifest][warn {idx}] {item}")
        raise SystemExit(1)
    print("[manifest] PASS")
    print(f"[manifest] summary={summary}")
    for idx, item in enumerate(warnings, 1):
        print(f"[manifest][warn {idx}] {item}")


if __name__ == "__main__":
    main()
