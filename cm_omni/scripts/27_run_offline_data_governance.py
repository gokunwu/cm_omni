#!/usr/bin/env python3
"""Run decoupled offline data governance pipeline."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

from cm_omni.data_governance.offline import run_offline_data_governance


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Run offline data governance")
    parser.add_argument("--input-jsonl", nargs="+", required=True)
    parser.add_argument("--output-jsonl", required=True)
    parser.add_argument("--profile", required=True)
    parser.add_argument("--rejected-jsonl", default="")
    parser.add_argument("--report-json", default="")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    report = run_offline_data_governance(
        input_paths=args.input_jsonl,
        output_path=args.output_jsonl,
        profile_path=args.profile,
        rejected_output_path=args.rejected_jsonl or None,
        report_path=args.report_json or None,
    )
    print("[offline-governance] done")
    print(json.dumps(report, ensure_ascii=False, indent=2))
    if not Path(args.output_jsonl).exists():
        raise SystemExit("output jsonl not created")


if __name__ == "__main__":
    main()

