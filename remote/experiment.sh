#!/usr/bin/env bash
set -euo pipefail
if [ "$#" -lt 5 ]; then
    echo "Usage: $0 NAME UPSTREAM PROXY_PORT NOTE HARBOR_RUN_ARGS..."
    exit 2
fi

root="${SWE_ROOT:-$(cd "$(dirname "$0")/.." && pwd)}"
docker="${DOCKER:-docker}"
name=$1; upstream=$2; port=$3; note=$4; shift 4
[[ "$name" =~ ^[A-Za-z0-9._-]+$ && "$port" =~ ^[0-9]+$ ]] || exit 2
export SWE_ROOT="$root" HARNESS_DIR="${HARNESS_DIR:-$root/harness}"
export N_ATTEMPTS="${N_ATTEMPTS:-1}"
base="${EXPERIMENTS_DIR:-$root/runs/experiments}"
mkdir -p "$base"
base="$(cd "$base" && pwd)"
case "$base/" in "$root"/*) ;; *) echo "Output must be inside SWE_ROOT" >&2; exit 2;; esac
run_id="$(date -u +%Y%m%d-%H%M%S)-$name"
dir="$base/$run_id"
mkdir "$dir"
mkdir "$dir/code"
tar -cf - -C "$HARNESS_DIR" --exclude='__pycache__' . | tar -xf - -C "$dir/code"
for file in experiment.sh llm-proxy.sh; do cp "$root/remote/$file" "$dir/code"; done
cp "$root/tools/llm_proxy.py" "$dir/code"
hash="$(cd "$dir/code" && find . -type f -print0 | sort -z | xargs -0 sha256sum | sha256sum | cut -d' ' -f1)"
started="$(date -u -Iseconds)"

api_base="http://127.0.0.1:$port/v1"
args=()
for arg in "$@"; do args+=("${arg//\{API_BASE\}/$api_base}"); done
if [ "${RECORD_DIR:-}" = auto ]; then export RECORD_DIR="$dir/records"; fi
export LLM_LOG_DIR="$dir/llm-logs"

write_meta() {
    python3 - "$dir/meta.json" "$run_id" "$name" "$note" "$started" "$hash" "$1" "$upstream" "$port" "${args[@]}" <<'PY'
import json, os, sys
from datetime import datetime, timezone
from pathlib import Path

path, run, name, note, started, digest, rc, backend, port, *args = sys.argv[1:]
target = Path(path)
meta = {
    "id": run, "name": name, "note": note, "started": started,
    "code_hash": digest, "vllm_port": backend, "proxy_port": int(port),
    "n_attempts": int(os.environ["N_ATTEMPTS"]),
    "record_dir": os.environ.get("RECORD_DIR"), "harbor_args": args,
}
if rc:
    meta["finished"] = datetime.now(timezone.utc).isoformat()
    meta["harbor_rc"] = int(rc)
tmp = target.with_suffix(".tmp")
tmp.write_text(json.dumps(meta, indent=2) + "\n", encoding="utf-8")
tmp.replace(target)
PY
}
write_meta ""

proxy="$("$root/remote/llm-proxy.sh" "$port" "$upstream")"
cleanup() {
    "$docker" logs "$proxy" > "$dir/proxy.log" 2>&1 || true
    "$docker" rm -f "$proxy" >/dev/null 2>&1 || true
}
trap cleanup EXIT
ready=false
for _ in $(seq 30); do
    if curl -fsS "http://127.0.0.1:$port/proxy/stats" >/dev/null 2>&1; then ready=true; break; fi
    sleep 1
done
if ! "$ready"; then echo "Logging proxy did not start. See $dir/proxy.log" >&2; exit 1; fi

echo "experiment $run_id -> $dir"
set +e
"$root/remote/harbor" run --jobs-dir "$dir/jobs" --n-attempts "$N_ATTEMPTS" --yes "${args[@]}" 2>&1 | tee "$dir/harbor.log"
rc=${PIPESTATUS[0]}
set -e
dataset=()
for ((i=1; i<${#args[@]}; i++)); do
    if [ "${args[i-1]}" = --path ]; then dataset=(--tasks-dir "${args[i]}"); fi
done
write_meta "$rc"
"$root/remote/summarize.sh" "$dir/jobs" --jsonl "$dir/summary.jsonl" "${dataset[@]}" > "$dir/summary.md"
cat "$dir/summary.md"
exit "$rc"
