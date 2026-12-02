#!/bin/bash
# Build our images on the current host (images are per-host). Run from anywhere.
#   build-images.sh                  harbor runner only
#   build-images.sh vllm [TAG]       swemera/vllm-openai:TAG (default v0.31.0), pulls the official image
#   build-images.sh vllm-tune [TAG]  swemera/vllm-openai:TAG-tune: the above + env-tunable Triton attention
#   build-images.sh grpo-trainer [FLA_VERSION]   swemera/grpo-trainer:fla<FLA_VERSION> (default 0.6.0): the -tune image + fla-core
#   build-images.sh datagen          swemera/datagen:1: CPU image for datagen/ (python + requests + pytest + git)
#   build-images.sh datagen-e2e      swemera/datagen-e2e:1: orchestrator for datagen stages 5-8 (python + git + docker CLI + Harbor 0.21.0)
set -euo pipefail
DOCKER="${DOCKER:-docker}"
SWE_ROOT="${SWE_ROOT:-$(cd "$(dirname "$0")/.." && pwd)}"

ctx=$(mktemp -d)
trap 'rm -rf "$ctx"' EXIT

case "${1:-runner}" in
    runner)
        cp "$SWE_ROOT/docker/harbor-runner/Dockerfile" "$SWE_ROOT/docker/harbor-runner/requirements.txt" "$ctx/"
        "$DOCKER" build -t swemera/harbor-runner:0.21.0 "$ctx"
        ;;
    vllm)
        tag="${2:-v0.31.0}"
        cp "$SWE_ROOT/docker/vllm/Dockerfile" "$ctx/"
        "$DOCKER" build --build-arg VLLM_TAG="$tag" -t "swemera/vllm-openai:$tag" "$ctx"
        ;;
    vllm-tune)
        tag="${2:-v0.31.0}"
        cp "$SWE_ROOT/docker/vllm-tune/Dockerfile" "$SWE_ROOT/docker/vllm-tune/patch_triton_attn.py" "$ctx/"
        "$DOCKER" build --build-arg VLLM_TAG="$tag" -t "swemera/vllm-openai:$tag-tune" "$ctx"
        ;;
    grpo-trainer)
        fla="${2:-0.6.0}"
        cp "$SWE_ROOT/docker/grpo-trainer/Dockerfile" "$ctx/"
        "$DOCKER" build --build-arg FLA_VERSION="$fla" -t "swemera/grpo-trainer:fla$fla" "$ctx"
        ;;
    datagen)
        cp "$SWE_ROOT/docker/datagen/Dockerfile" "$ctx/"
        "$DOCKER" build -t swemera/datagen:1 "$ctx"
        ;;
    quantization)
        modelopt="${2:-0.48.0}"
        cp "$SWE_ROOT/docker/quantization/Dockerfile" "$ctx/"
        "$DOCKER" build --build-arg MODELOPT_VERSION="$modelopt" -t "swemera/quantization:modelopt$modelopt" "$ctx"
        ;;
    datagen-e2e)
        cp "$SWE_ROOT/docker/datagen-e2e/Dockerfile" "$SWE_ROOT/docker/datagen-e2e/requirements-harbor.txt" "$ctx/"
        "$DOCKER" build -t swemera/datagen-e2e:1 "$ctx"
        ;;
    *)
        sed -n 2,9p "$0" >&2
        exit 1
        ;;
esac
