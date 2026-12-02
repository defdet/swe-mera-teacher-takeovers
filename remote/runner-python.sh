#!/bin/bash
# Run python (or any command) in the swemera/harbor-runner container: harbor, openai, aiohttp are installed there,
# and the workdir is mounted, so tests and tools run without installing anything on the host.
#   REPO_ROOT/remote/runner-python.sh harness/tests/test_gated_vclock.py
#   REPO_ROOT/remote/runner-python.sh tools/tests/test_llm_proxy.py
#   REPO_ROOT/remote/runner-python.sh -c 'print(1)'
# A first argument that is a command on its own (bash, sh, ...) runs as given; otherwise it is python's argument.
# Run from inside $SWE_ROOT (the only mounted path). Env: HARBOR_IMAGE, EXTRA_DOCKER_ARGS (e.g. "-e KEY=V").
# PYTHONPATH = harness:tools:grpo. --network host: tests start servers on localhost.
set -euo pipefail
DOCKER="${DOCKER:-docker}"
SWE_ROOT="${SWE_ROOT:-$(cd "$(dirname "$0")/.." && pwd)}"
IMAGE="${HARBOR_IMAGE:-swemera/harbor-runner:0.21.0}"
case "$PWD/" in
    "$SWE_ROOT"/*) ;;
    *) echo "run from inside $SWE_ROOT (it is the only mounted path)" >&2; exit 1 ;;
esac
cmd=(python)
case "${1:-}" in bash|sh|python|python3) cmd=() ;; esac
# shellcheck disable=SC2086
exec "$DOCKER" run --rm --user "$(id -u):$(id -g)" --network host -e HOME=/tmp \
    -v "$SWE_ROOT:$SWE_ROOT" -w "$PWD" ${EXTRA_DOCKER_ARGS:-} \
    -e PYTHONPATH="$SWE_ROOT/harness:$SWE_ROOT/tools:$SWE_ROOT/grpo" -e PYTHONDONTWRITEBYTECODE=1 \
    "$IMAGE" "${cmd[@]}" "$@"
