#!/usr/bin/env bash
set -euo pipefail

if [[ -d .venv ]]; then
  source .venv/bin/activate
fi

ruff check src tests
mypy src
pytest -q tests
