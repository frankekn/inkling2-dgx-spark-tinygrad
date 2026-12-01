#!/usr/bin/env bash
set -euo pipefail

ROOT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
LOG_DIR="${LOG_DIR:-$ROOT_DIR/logs}"
LOG_FILE="${LOG_FILE:-$LOG_DIR/server.log}"
PGID_FILE="${PGID_FILE:-$LOG_DIR/server.pgid}"

HOST="${HOST:-127.0.0.1}"
PORT="${PORT:-8890}"
MODEL="${MODEL:-$ROOT_DIR/models/Inkling-2-Mini-NVFP4.gguf}"
MODEL_ALIAS="${MODEL_ALIAS:-Inkling-2-Mini}"
MAX_CONTEXT="${MAX_CONTEXT:-262144}"
MAX_BATCH="${MAX_BATCH:-2}"
KV_CACHE="${KV_CACHE:-fp8}"
PREFIX_CACHE_GB="${PREFIX_CACHE_GB:-12.0}"
CUDA_PREFILL_CHUNK="${CUDA_PREFILL_CHUNK:-8192}"
DFLASH2_DIR="${DFLASH2_DIR-$ROOT_DIR/models/Inkling-2-Mini-DFlash2}"
EAGLE_DIR="${EAGLE_DIR:-}"
LORA_DIR="${LORA_DIR:-}"
TINYGRAD_DIR="${TINYGRAD_DIR:-}"
CUDA_BIN="${CUDA_BIN:-/usr/local/cuda/bin}"
WAIT_SECONDS="${WAIT_SECONDS:-420}"

if [[ -z "${PYTHON_BIN:-}" ]]; then
  if [[ -x "$ROOT_DIR/.venv/bin/python" ]]; then
    PYTHON_BIN="$ROOT_DIR/.venv/bin/python"
  else
    PYTHON_BIN="python3"
  fi
fi

if [[ -d "$CUDA_BIN" && ":$PATH:" != *":$CUDA_BIN:"* ]]; then
  export PATH="$CUDA_BIN:$PATH"
fi

if [[ -n "$TINYGRAD_DIR" ]]; then
  export PYTHONPATH="$TINYGRAD_DIR${PYTHONPATH:+:$PYTHONPATH}"
fi

build_cmd() {
  if [[ ! -f "$MODEL" ]]; then
    echo "error: model file not found: $MODEL" >&2
    echo "Set MODEL=/path/to/Inkling-2-Mini-NVFP4.gguf or convert the HF checkpoint first." >&2
    exit 1
  fi

  SERVER_CMD=(
    "$PYTHON_BIN" -u -m tinygrad.llm.cli
    --host "$HOST"
    --serve "$PORT"
    --model "$MODEL"
    --model_alias "$MODEL_ALIAS"
    --max_context "$MAX_CONTEXT"
    --max_batch "$MAX_BATCH"
    --kv_cache "$KV_CACHE"
    --prefix_cache_gb "$PREFIX_CACHE_GB"
    --warmup
  )

  if [[ -n "$EAGLE_DIR" ]]; then
    if [[ ! -d "$EAGLE_DIR" ]]; then
      echo "error: EAGLE_DIR not found: $EAGLE_DIR" >&2
      exit 1
    fi
    SERVER_CMD+=(--eagle "$EAGLE_DIR")
  elif [[ -n "$DFLASH2_DIR" ]]; then
    if [[ ! -d "$DFLASH2_DIR" ]]; then
      echo "error: DFLASH2_DIR not found: $DFLASH2_DIR (set DFLASH2_DIR='' to disable speculative decoding)" >&2
      exit 1
    fi
    SERVER_CMD+=(--dflash2 "$DFLASH2_DIR")
  fi

  if [[ -n "$LORA_DIR" ]]; then
    if [[ ! -e "$LORA_DIR" ]]; then
      echo "error: LORA_DIR not found: $LORA_DIR" >&2
      exit 1
    fi
    SERVER_CMD+=(--lora "$LORA_DIR")
  fi
}

stop_server() {
  if [[ ! -f "$PGID_FILE" ]]; then
    echo "server is not running (no pgid file at $PGID_FILE)"
    return 0
  fi
  local pgid
  pgid="$(cat "$PGID_FILE")"
  if [[ -n "$pgid" ]]; then
    kill -- "-$pgid" 2>/dev/null || true
    for _ in $(seq 30); do
      kill -0 -- "-$pgid" 2>/dev/null || break
      sleep 0.5
    done
    kill -9 -- "-$pgid" 2>/dev/null || true
  fi
  rm -f "$PGID_FILE"
  echo "server stopped"
}

status_server() {
  local probe_host="$HOST"
  [[ "$probe_host" == "0.0.0.0" || -z "$probe_host" ]] && probe_host="127.0.0.1"
  if [[ -f "$PGID_FILE" ]]; then
    local pgid
    pgid="$(cat "$PGID_FILE")"
    if [[ -n "$pgid" ]] && kill -0 -- "-$pgid" 2>/dev/null; then
      echo "process: running (pgid=$pgid)"
    else
      echo "process: not running (stale pgid=$pgid)"
    fi
  else
    echo "process: no background pgid file"
  fi
  if curl -sf -m 2 "http://${probe_host}:${PORT}/health"; then
    echo
  else
    echo "health: unreachable at http://${probe_host}:${PORT}/health"
    return 1
  fi
}

start_background() {
  shift || true
  build_cmd
  mkdir -p "$LOG_DIR"
  stop_server >/dev/null 2>&1 || true

  local probe_host="$HOST"
  [[ "$probe_host" == "0.0.0.0" || -z "$probe_host" ]] && probe_host="127.0.0.1"

  set -m
  env DEV=CUDA \
      HCQ_RUNTIME_DEV=CPU:CLANG \
      CUDA_PREFILL_CHUNK="$CUDA_PREFILL_CHUNK" \
      "${SERVER_CMD[@]}" "$@" > "$LOG_FILE" 2>&1 < /dev/null &
  local pid=$!
  set +m
  echo "$pid" > "$PGID_FILE"

  for i in $(seq "$WAIT_SECONDS"); do
    if curl -sf -m 2 "http://${probe_host}:${PORT}/health" >/dev/null 2>&1; then
      echo "server ready in ${i}s (pgid=$pid, http://${probe_host}:${PORT}, max_ctx=$MAX_CONTEXT, max_batch=$MAX_BATCH, kv_cache=$KV_CACHE, prefix_cache_gb=$PREFIX_CACHE_GB, chunk=$CUDA_PREFILL_CHUNK)"
      return 0
    fi
    if ! kill -0 "$pid" 2>/dev/null; then
      echo "error: server exited early; tail of $LOG_FILE:" >&2
      tail -n 60 "$LOG_FILE" >&2
      rm -f "$PGID_FILE"
      return 1
    fi
    sleep 1
  done

  echo "error: timed out waiting ${WAIT_SECONDS}s for /health; tail of $LOG_FILE:" >&2
  tail -n 60 "$LOG_FILE" >&2
  stop_server >/dev/null 2>&1 || true
  return 1
}

run_foreground() {
  build_cmd
  exec env DEV=CUDA \
       HCQ_RUNTIME_DEV=CPU:CLANG \
       CUDA_PREFILL_CHUNK="$CUDA_PREFILL_CHUNK" \
       "${SERVER_CMD[@]}" "$@"
}

cmd="${1:-run}"
case "$cmd" in
  run)
    shift || true
    run_foreground "$@"
    ;;
  start)
    start_background "$@"
    ;;
  stop)
    stop_server
    ;;
  status)
    status_server
    ;;
  -h|--help|help)
    cat <<EOF
Usage: ./serve.sh [run|start|stop|status] [extra tinygrad.llm.cli args...]

Commands:
  run     Run the server in the foreground (default)
  start   Start in a dedicated background process group and wait for /health
  stop    Stop the background server process group
  status  Check process group and /health endpoint

Key environment variables:
  MODEL               Path to Inkling-2-Mini-NVFP4.gguf (default: ./models/Inkling-2-Mini-NVFP4.gguf)
  DFLASH2_DIR         Path to Inkling-2-Mini-DFlash2 HF dir (default: ./models/Inkling-2-Mini-DFlash2; "" disables)
  LORA_DIR            Optional PEFT/vLLM LoRA adapter dir or safetensors merged at load time (default: disabled)
  HOST / PORT         Bind address and port (default: 127.0.0.1:8890)
  MAX_CONTEXT         Context window per slot (default: 262144)
  MAX_BATCH           Concurrent slots (default: 2; use 4 for 4-way)
  PREFIX_CACHE_GB     Prefix checkpoint pool in GiB (default: 12.0; use 4.0 for 4-way)
  CUDA_PREFILL_CHUNK  Prefill chunk size (default: 8192)
  KV_CACHE            Full-attention KV precision: fp8 or fp16 (default: fp8)
EOF
    ;;
  *)
    run_foreground "$@"
    ;;
esac
