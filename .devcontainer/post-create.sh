#!/usr/bin/env bash
# python environment for the data track; the android sdk is a separate opt-in step
set -euo pipefail
cd "$(dirname "$0")/.."
python -m pip install --user --upgrade pip pipx
python -m pipx install "poetry>=2.0"
export PATH="$HOME/.local/bin:$PATH"
poetry config virtualenvs.in-project true
poetry check --lock >/dev/null 2>&1 || poetry lock
poetry install --extras "pretrain dev"
echo
echo "python environment ready: poetry run pytest -q"
echo "android sdk (needed only for the app): bash scripts/setup_android_sdk.sh"
echo "it asks you to read and accept the android sdk license first."
