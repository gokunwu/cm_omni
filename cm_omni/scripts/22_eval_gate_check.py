#!/usr/bin/env python3
"""Run eval gate against metrics summary."""

from __future__ import annotations

import argparse

from cm_omni.industrial.eval_gate import evaluate_gate_summary_file


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Evaluate metrics summary with gate config")
    parser.add_argument("--summary-json", required=True)
    parser.add_argument("--gate", required=True)
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    ok, failures = evaluate_gate_summary_file(args.summary_json, args.gate)
    if ok:
        print("[eval-gate] PASS")
        return
    print("[eval-gate] FAIL")
    for idx, item in enumerate(failures, 1):
        print(f"[eval-gate][failure {idx}] {item}")
    raise SystemExit(1)


if __name__ == "__main__":
    main()

