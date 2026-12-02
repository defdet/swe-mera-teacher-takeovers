#!/bin/bash
# Summarize Harbor job dirs with tools/summarize_run.py, run in the runner container.
#   REPO_ROOT/remote/summarize.sh jobs/<run> [more job dirs] [--jsonl out.jsonl]
# Paths must be inside the workdir; relative paths are resolved from the current directory.
set -euo pipefail
DOCKER="${DOCKER:-docker}"
SWE_ROOT="${SWE_ROOT:-$(cd "$(dirname "$0")/.." && pwd)}"
IMAGE="${HARBOR_IMAGE:-swemera/harbor-runner:0.21.0}"

exec "$DOCKER" run --rm --user "$(id -u):$(id -g)" -v "$SWE_ROOT:$SWE_ROOT" -w "$PWD" \
    "$IMAGE" python "$SWE_ROOT/tools/summarize_run.py" "$@"
