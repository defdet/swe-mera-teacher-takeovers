#!/usr/bin/env bash
# One logged teacher demonstration launch. Repeat only after inspecting scan results.
set -euo pipefail
root="$(cd "$(dirname "$0")/.." && pwd)"
: "${TEACHER_UPSTREAM:?Set TEACHER_UPSTREAM to the OpenAI-compatible API base URL}"
: "${TEACHER_MODEL:?Set TEACHER_MODEL to the provider model name}"
: "${TEACHER_AUTH_FILE:?Set TEACHER_AUTH_FILE to a readable provider key file}"
: "${PROXY_PORT:?Set PROXY_PORT to a free local port}"
run_dir="${1:?run directory}"; task="${2:?task id}"; launch="${3:?launch number}"
[[ "$task" =~ ^[a-z0-9]+-[0-9]+$ && "$launch" =~ ^[0-9]+$ ]] || { echo 'Invalid task id or launch number' >&2; exit 2; }
[[ -r "$TEACHER_AUTH_FILE" && -d "$root/datagen/tasks/$task" ]] || { echo 'Missing key file or task directory' >&2; exit 2; }
run_dir="$(mkdir -p "$run_dir" && cd "$run_dir" && pwd)"
[[ ! -e "$run_dir/datasets/$task" ]] || { echo "Task dataset already exists; use a fresh run directory" >&2; exit 2; }
mkdir -p "$run_dir/experiments" "$run_dir/datasets/$task" "$run_dir/state/launches"
printf '%s\n' "$launch" > "$run_dir/state/launches/$task"
cp -a "$root/datagen/tasks/$task" "$run_dir/datasets/$task/"
export EXPERIMENTS_DIR="$run_dir/experiments" N_ATTEMPTS="${N_ATTEMPTS:-1}"
export UPSTREAM_AUTH_FILE="$TEACHER_AUTH_FILE"
exec "$root/remote/experiment.sh" "$(basename "$run_dir")-$task-l$launch" "$TEACHER_UPSTREAM" "$PROXY_PORT" 'teacher demonstration' \
 --path "$run_dir/datasets/$task" --agent swemera_agents.gated:GatedAgent --model "openai/$TEACHER_MODEL" \
 --ak 'api_base={API_BASE}' --n-concurrent "$N_ATTEMPTS"
