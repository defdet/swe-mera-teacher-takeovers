#!/bin/bash
# Start the logging LLM proxy (tools/llm_proxy.py) in front of a vLLM server on this host.
#   REPO_ROOT/remote/llm-proxy.sh <listen-port> <upstream>[,<upstream>...]
#   REPO_ROOT/remote/llm-proxy.sh 18001 18000
# <upstream> = <local port> | <URL>, optionally =<weight> and @<max context>; with several, trials are balanced
# over them (sticky per trial, weight = KV cache size) and a trial moves off an upstream it outgrows
# (see tools/llm_proxy.py), e.g. "18020=369852@262144,http://127.0.0.1:18021=250000@200000".
# Env: RECORD_DIR=<dir>  record every chat call (token ids + logprobs) there (recorder; off if unset),
#      GEN_CONFIG=<generation_config.json> for the effective sampling (default: Qwen3.8-27B-FP8's, from hf-cache),
#      LOGPROBS_MODE (processed_logprobs; what the replicas run with, only noted in the records),
#      PROXY_ARGS="..." further llm_proxy.py options (e.g. "--migrate-safety 0.8").
# Agents then use http://localhost:<listen-port>/v1 (host-side) or
# http://host.docker.internal:<listen-port>/v1 (in-container). Logs: $SWE_ROOT/llm-logs/<date>.jsonl
# Detached container "llm-proxy-$USER-<listen-port>"; stop: docker rm -f llm-proxy-$USER-<listen-port>
set -euo pipefail
DOCKER="${DOCKER:-docker}"
SWE_ROOT="${SWE_ROOT:-$(cd "$(dirname "$0")/.." && pwd)}"
IMAGE="${HARBOR_IMAGE:-swemera/harbor-runner:0.21.0}"
LOG_DIR="${LLM_LOG_DIR:-$SWE_ROOT/llm-logs}"

if [ $# -ne 2 ]; then
    sed -n 2,16p "$0" >&2
    exit 1
fi
listen="$1"
upstream_args=()
for u in ${2//,/ }; do
    case "$u" in http*) upstream_args+=(--upstream "$u") ;; *) upstream_args+=(--upstream "http://localhost:$u") ;; esac
done

extra_args=()
if [ -n "${RECORD_DIR:-}" ]; then
    gen_config="${GEN_CONFIG:-$(ls "$SWE_ROOT"/hf-cache/hub/models--Qwen--Qwen3.8-27B-FP8/snapshots/*/generation_config.json 2>/dev/null | head -1)}"
    extra_args+=(--record-dir "$RECORD_DIR" --logprobs-mode "${LOGPROBS_MODE:-processed_logprobs}")
    [ -n "$gen_config" ] && extra_args+=(--generation-config "$gen_config")
fi
# shellcheck disable=SC2206
read -ra proxy_extra <<< "${PROXY_ARGS:-}"
extra_args+=("${proxy_extra[@]}")
if [ -n "${UPSTREAM_AUTH_FILE:-}" ]; then
    auth_file="$(cd "$(dirname "$UPSTREAM_AUTH_FILE")" && pwd)/$(basename "$UPSTREAM_AUTH_FILE")"
    [ -f "$auth_file" ] || { echo "Missing upstream auth file" >&2; exit 2; }
    auth_mount=(-v "$auth_file:/run/secrets/upstream:ro")
    extra_args+=(--upstream-auth-file /run/secrets/upstream)
else auth_mount=(); fi

"$DOCKER" run -d --name "llm-proxy-$USER-$listen" \
    --user "$(id -u):$(id -g)" --network host \
    -v "$SWE_ROOT:$SWE_ROOT" -w "$PWD" "${auth_mount[@]}" \
    "$IMAGE" python "$SWE_ROOT/tools/llm_proxy.py" \
    --host "${PROXY_HOST:-127.0.0.1}" --listen "$listen" "${upstream_args[@]}" --log-dir "$LOG_DIR" "${extra_args[@]}"
