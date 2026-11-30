#!/usr/bin/env bash
set -euo pipefail

ROOT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
VENV_DIR="${VENV_DIR:-$ROOT_DIR/.venv}"
TINYGRAD_REPO="${TINYGRAD_REPO:-https://github.com/frankekn/tinygrad.git}"
TINYGRAD_REF="${TINYGRAD_REF:-inkling2-gb10}"
TINYGRAD_LOCAL_DIR="${TINYGRAD_LOCAL_DIR:-}"

if [[ -d /usr/local/cuda/bin && ":$PATH:" != *":/usr/local/cuda/bin:"* ]]; then
  export PATH="/usr/local/cuda/bin:$PATH"
fi

if ! command -v python3 >/dev/null 2>&1; then
  echo "error: python3 (>= 3.11) is required" >&2
  exit 1
fi

python3 -c 'import sys; assert sys.version_info >= (3, 11), f"Python >= 3.11 required, got {sys.version}"'

if ! command -v nvcc >/dev/null 2>&1; then
  echo "error: nvcc not found on PATH or in /usr/local/cuda/bin (CUDA Toolkit 13.0+ required)" >&2
  exit 1
fi

if ! command -v clang >/dev/null 2>&1; then
  echo "error: clang not found (required for HCQ_RUNTIME_DEV=CPU:CLANG)" >&2
  exit 1
fi

if command -v uv >/dev/null 2>&1; then
  uv venv "$VENV_DIR"
  if [[ -n "$TINYGRAD_LOCAL_DIR" ]]; then
    uv pip install --python "$VENV_DIR/bin/python" numpy jinja2 -e "$TINYGRAD_LOCAL_DIR"
  else
    uv pip install --python "$VENV_DIR/bin/python" numpy jinja2 "tinygrad @ git+${TINYGRAD_REPO}@${TINYGRAD_REF}"
  fi
else
  python3 -m venv "$VENV_DIR"
  "$VENV_DIR/bin/pip" install --upgrade pip
  if [[ -n "$TINYGRAD_LOCAL_DIR" ]]; then
    "$VENV_DIR/bin/pip" install numpy jinja2 -e "$TINYGRAD_LOCAL_DIR"
  else
    "$VENV_DIR/bin/pip" install numpy jinja2 "tinygrad @ git+${TINYGRAD_REPO}@${TINYGRAD_REF}"
  fi
fi

cat <<EOF

Setup complete ($VENV_DIR).

Next steps:
  1. Download official checkpoints (Apache 2.0):
       hf download thinkingmachines/Inkling-2-Mini --local-dir ./models/Inkling-2-Mini
       hf download incoai/Inkling-2-Mini-DFlash2 --local-dir ./models/Inkling-2-Mini-DFlash2

  2. Losslessly repack Inkling-2-Mini into NVFP4 GGUF using llama.cpp:
       python3 /path/to/llama.cpp/convert_hf_to_gguf.py \\
         ./models/Inkling-2-Mini \\
         --outtype auto \\
         --outfile ./models/Inkling-2-Mini-NVFP4.gguf

  3. Start the server (2-way interactive defaults):
       ./serve.sh

  4. Run the smoke test in another terminal:
       python3 scripts/smoke.py
EOF
