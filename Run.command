#!/bin/bash
# Finder starts Terminal without the usual interactive PATH.
set -eu
cd "$(dirname "$0")"
export PATH="$HOME/.local/bin:/opt/homebrew/bin:/usr/local/bin:$PATH"
if command -v uv >/dev/null 2>&1; then
    exec uv run --python 3.12.8 run.py "$@"
fi
if [ -x .venv/bin/python ]; then
    exec .venv/bin/python run.py "$@"
fi
if command -v python3 >/dev/null 2>&1 && python3 -c 'import numpy, torch, matplotlib' 2>/dev/null; then
    exec python3 run.py "$@"
fi
echo "Install uv or set up Python with requirements.txt as described in README.md."
exit 1
