#!/usr/bin/env bash
set -euo pipefail

# Local development install for macOS CPU workflows.
python3 -m venv .venv
source .venv/bin/activate

python -m pip install --upgrade pip
python -m pip install -e ".[dev]"

echo "Install complete. Activate via: source .venv/bin/activate"
