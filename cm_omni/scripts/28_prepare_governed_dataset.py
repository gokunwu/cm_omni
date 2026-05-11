#!/usr/bin/env python3
"""One-click prepare clean dataset + manifest via offline governance."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import List

from cm_omni.data_governance.offline import prepare_governed_dataset_bundle


def _parse_required_fields(value: str) -> List[str]:
    items: List[str] = []
    for piece in value.split(","):
        text = piece.strip()
        if text:
            items.append(text)
    return items


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Prepare governed train/eval data bundle")
    parser.add_argument("--stage", required=True, help="stage name, e.g. text_pretrain/omni_pretrain/talker")
    parser.add_argument("--train-input-jsonl", nargs="+", required=True)
    parser.add_argument("--eval-input-jsonl", nargs="+", required=True)
    parser.add_argument("--profile", required=True, help="offline governance profile yaml")
    parser.add_argument("--output-dir", required=True, help="output directory for governed artifacts")
    parser.add_argument("--manifest-output", required=True, help="output manifest yaml path")
    parser.add_argument(
        "--required-fields",
        default="",
        help="comma-separated required fields for manifest entries, e.g. text,audio",
    )
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    required_fields = _parse_required_fields(args.required_fields) if args.required_fields else []
    result = prepare_governed_dataset_bundle(
        stage=args.stage,
        train_inputs=args.train_input_jsonl,
        eval_inputs=args.eval_input_jsonl,
        profile_path=args.profile,
        output_dir=args.output_dir,
        manifest_output_path=args.manifest_output,
        required_fields=required_fields,
    )
    print("[governed-bundle] done")
    print(
        json.dumps(
            {
                "stage": result.stage,
                "output_dir": result.output_dir,
                "manifest_path": result.manifest_path,
                "train_output_records": result.train_output_records,
                "eval_output_records": result.eval_output_records,
                "summary_path": result.summary_path,
            },
            ensure_ascii=False,
            indent=2,
        )
    )
    if not Path(result.manifest_path).exists():
        raise SystemExit("manifest not generated")


if __name__ == "__main__":
    main()

