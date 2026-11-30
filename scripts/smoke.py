#!/usr/bin/env python3
"""Zero-dependency smoke test for the tinygrad Inkling-2-Mini OpenAI server."""
from __future__ import annotations

import argparse
import json
import sys
import time
import urllib.request


def get_json(url: str, timeout: float = 5.0) -> dict:
  with urllib.request.urlopen(url, timeout=timeout) as resp:
    return json.loads(resp.read().decode("utf-8"))


def main() -> int:
  parser = argparse.ArgumentParser(description="Smoke test tinygrad Inkling-2-Mini server")
  parser.add_argument("--base-url", default="http://127.0.0.1:8890", help="Server base URL")
  parser.add_argument("--model", default="Inkling-2-Mini", help="Model id")
  parser.add_argument("--prompt", default="Write a short Python function to compute Fibonacci numbers iteratively.", help="User prompt")
  parser.add_argument("--max-tokens", type=int, default=128, help="Max completion tokens")
  parser.add_argument("--temperature", type=float, default=1.0, help="Sampling temperature")
  args = parser.parse_args()

  base = args.base_url.rstrip("/")

  health = get_json(f"{base}/health")
  print(f"[health] {json.dumps(health)}")
  if health.get("status") != "ok":
    print("error: /health did not return status=ok", file=sys.stderr)
    return 1

  models = get_json(f"{base}/v1/models")
  model_ids = [m.get("id") for m in models.get("data", [])]
  print(f"[models] {model_ids}")
  model_id = args.model if (not model_ids or args.model in model_ids) else model_ids[0]

  payload = {
    "model": model_id,
    "messages": [{"role": "user", "content": args.prompt}],
    "max_tokens": args.max_tokens,
    "temperature": args.temperature,
    "stream": True,
    "stream_options": {"include_usage": True},
  }
  req = urllib.request.Request(
    f"{base}/v1/chat/completions",
    data=json.dumps(payload).encode("utf-8"),
    headers={"Content-Type": "application/json"},
    method="POST",
  )

  t0 = time.perf_counter()
  t_first: float | None = None
  chunks: list[str] = []
  usage: dict | None = None

  with urllib.request.urlopen(req, timeout=120.0) as resp:
    for raw_line in resp:
      line = raw_line.decode("utf-8", errors="replace").strip()
      if not line.startswith("data:"):
        continue
      data = line[5:].strip()
      if data == "[DONE]":
        break
      obj = json.loads(data)
      if obj.get("usage"):
        usage = obj["usage"]
      choices = obj.get("choices") or []
      if not choices:
        continue
      delta = choices[0].get("delta") or {}
      text = delta.get("reasoning_content") or delta.get("content") or ""
      if text:
        if t_first is None:
          t_first = time.perf_counter()
        chunks.append(text)
        sys.stdout.write(text)
        sys.stdout.flush()

  t_end = time.perf_counter()
  print()

  if t_first is None:
    print("error: no output tokens received", file=sys.stderr)
    return 1

  ttft = t_first - t0
  decode_s = max(t_end - t_first, 1e-6)
  comp_tokens = (usage or {}).get("completion_tokens") or len(chunks)
  decode_tps = max(comp_tokens - 1, 1) / decode_s
  print(f"[summary] model={model_id} ttft={ttft:.3f}s total={t_end - t0:.3f}s tokens={comp_tokens} decode={decode_tps:.2f} tok/s")
  return 0


if __name__ == "__main__":
  raise SystemExit(main())
