#!/usr/bin/env bash
# Apple Silicon M1: Homebrew opus lives in /opt/homebrew/lib, not /usr/local/lib
export DYLD_LIBRARY_PATH=/opt/homebrew/lib:$DYLD_LIBRARY_PATH

cd "$(dirname "$0")"
exec uv run src/demo.py --config config/chat_with_openai_compatible_edge_tts.yaml "$@"
