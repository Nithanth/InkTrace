#!/bin/bash
# InkTrace annotation-VM bootstrap — run on a fresh Ubuntu 22.04/24.04 GPU VM.
# Tested shape: RTX 4090 (24 GB) or larger, ~30 GB disk, ports 22 open.
# After this finishes, the VM serves Ollama on its loopback only — you reach it
# through the SSH tunnel, never a public port.
set -euo pipefail

echo "== installing ollama =="
if ! command -v ollama >/dev/null; then
  curl -fsSL https://ollama.com/install.sh | sh
fi

echo "== waiting for server =="
for i in $(seq 1 20); do
  curl -s --max-time 2 http://127.0.0.1:11434/api/version >/dev/null && break
  sleep 2
done
curl -s http://127.0.0.1:11434/api/version && echo " server up"

MODEL="${1:-${INKTRACE_MODEL:-qwen2.5vl:7b}}"
echo "== pulling ${MODEL} (one time) =="
ollama pull "${MODEL}"

echo "== gpu sanity =="
(nvidia-smi --query-gpu=name,memory.total,memory.used --format=csv 2>/dev/null || echo "no nvidia-smi — CPU fallback will be slow") | head -3

echo "== done. keep this VM running; connect from your Mac with: =="
echo "ssh -L 11434:127.0.0.1:11434 <user>@<vm-ip> -N"
