#!/usr/bin/env bash
# Download all model files too large for GitHub (>100MB)
# Run once after cloning: bash scripts/download_models.sh

set -euo pipefail
cd "$(dirname "$0")/.."

echo "Downloading Kokoro TTS model (310MB)..."
curl -L "https://huggingface.co/hexgrad/Kokoro-82M/resolve/main/kokoro-v0_19.onnx" \
     -o kokoro-v0_19.onnx --progress-bar

echo "Downloading Kokoro voices (52MB)..."
curl -L "https://huggingface.co/hexgrad/Kokoro-82M/resolve/main/voices.json" \
     -o voices.json --progress-bar

echo "Downloading LiteAvatar model (176MB)..."
mkdir -p src/handlers/avatar/liteavatar/algo/liteavatar/weights
curl -L "https://huggingface.co/krishianjan/meetagent-weights/resolve/main/model_1.onnx" \
     -o src/handlers/avatar/liteavatar/algo/liteavatar/weights/model_1.onnx --progress-bar

echo "Downloading LiteAvatar INT8 model (45MB)..."
curl -L "https://huggingface.co/krishianjan/meetagent-weights/resolve/main/model_1_int8.onnx" \
     -o src/handlers/avatar/liteavatar/algo/liteavatar/weights/model_1_int8.onnx --progress-bar

echo ""
echo "All models downloaded."
echo "Next: clone your voice with:  python -m meetagent.voice.clone"
