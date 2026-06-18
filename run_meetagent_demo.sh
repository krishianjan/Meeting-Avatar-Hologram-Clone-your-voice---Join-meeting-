#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")"

# Activate venv
if [ -f ".venv/bin/activate" ]; then
    source .venv/bin/activate
fi

# Route Groq key into the slot the engine reads
export DASHSCOPE_API_KEY="${GROQ_API_KEY:-}"

python src/demo.py --config config/meetagent_demo.yaml
