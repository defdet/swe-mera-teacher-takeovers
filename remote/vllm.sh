#!/bin/bash
# Serve a model with the official vLLM image (OpenAI-compatible, like the organizers' setup).
#   REPO_ROOT/remote/vllm.sh <gpu-list> <model> [extra vllm serve args...]
#   REPO_ROOT/remote/vllm.sh 0,1 Qwen/Qwen3-4B-Instruct-2507 --max-model-len 65536
# GPUs are always explicit: pass the IDs visible on the local machine.
# Detached container "vllm-$USER-<port>"; logs: docker logs -f vllm-$USER-<port>; stop: docker rm -f ...
# Env: PORT (8000), VLLM_IMAGE, HF_CACHE (host dir mounted as the HF cache),
#      TP (tensor-parallel size, default = number of GPUs; with TP < #GPUs also pass --data-parallel-size),
#      VLLM_ENV (space-separated KEY=VALUE pairs passed into the container, e.g. NCCL_PROTO=Simple),
#      VLLM_MOUNTS (space-separated host paths, each mounted read-only at the same path in the container,
#      e.g. a LoRA adapter dir).
# 2080 Ti (Turing): no bf16, so pass --dtype half.
set -euo pipefail
DOCKER="${DOCKER:-docker}"
SWE_ROOT="${SWE_ROOT:-$(cd "$(dirname "$0")/.." && pwd)}"
# Our derived image (remote/build-images.sh vllm TAG): official images fail on our GPUs, see docker/vllm.
VLLM_IMAGE="${VLLM_IMAGE:-swemera/vllm-openai:v0.31.0}"
HF_CACHE="${HF_CACHE:-$SWE_ROOT/hf-cache}"
PORT="${PORT:-8000}"

if [ $# -lt 2 ]; then
    sed -n 2,9p "$0" >&2
    exit 1
fi
gpus="$1"; model="$2"; shift 2
n_gpus=$(awk -F, '{print NF}' <<< "$gpus")
extra_env=()
for kv in ${VLLM_ENV:-}; do extra_env+=(-e "$kv"); done
for m in ${VLLM_MOUNTS:-}; do extra_env+=(-v "$m:$m:ro"); done
mkdir -p "$HF_CACHE" "$SWE_ROOT/vllm-cache"

"$DOCKER" run -d --name "vllm-$USER-$PORT" \
    --gpus "\"device=$gpus\"" --ipc host -p "${VLLM_BIND:-127.0.0.1}:$PORT:8000" \
    --user "$(id -u):$(id -g)" -e HOME=/tmp -e USER="$USER" -e LOGNAME="$USER" \
    -e HF_HOME=/hf -v "$HF_CACHE:/hf" \
    -e VLLM_CACHE_ROOT="/vllm-cache" -e TRITON_CACHE_DIR="/vllm-cache/triton" \
    -v "$SWE_ROOT/vllm-cache:/vllm-cache" \
    -e HF_TOKEN "${extra_env[@]}" \
    "$VLLM_IMAGE" \
    --model "$model" --tensor-parallel-size "${TP:-$n_gpus}" \
    --enable-prefix-caching "$@"
echo "starting: docker logs -f vllm-$USER-$PORT ; then curl localhost:$PORT/v1/models"
