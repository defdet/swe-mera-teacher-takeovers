#!/bin/bash
# One independent DAgger sample per invocation; using the local runner.
# The operator starts a separate authenticated teacher logging proxy first.
# A state directory is a durable launch fence: never automatically rerun a sample.
set -euo pipefail
W="${SWE_ROOT:-$(cd "$(dirname "$0")/.." && pwd)}"
D=${DOCKER:-docker}
[ "$#" -eq 2 ] || { echo 'usage: dagger-collect.sh <round-dir> <sample-id>' >&2; exit 2; }
rd="$(cd "$1" && pwd)"; id=$2
case "$rd/" in "$W"/*) ;; *) echo 'round must be under workdir' >&2; exit 2;; esac
[[ "$id" =~ ^[0-9a-f]{64}$ ]] || { echo 'invalid sample id' >&2; exit 2; }
[ -f "$rd/plan/samples.jsonl" ] || { echo 'missing prepared plan' >&2; exit 2; }
(cd "$W" && "$W/remote/runner-python.sh" "$W/sft/dagger_freshness.py" "$rd/plan" --harness-dir "$rd/harness")
: "${STUDENT_UPSTREAM:?set STUDENT_UPSTREAM}" "${STUDENT_MODEL:?set STUDENT_MODEL}" "${STUDENT_PROXY_PORT:?set STUDENT_PROXY_PORT}"
: "${TEACHER_API_BASE:?set TEACHER_API_BASE}" "${TEACHER_MODEL:?set TEACHER_MODEL}" "${TEACHER_LOG_DIR:?set TEACHER_LOG_DIR}"
[[ "$STUDENT_PROXY_PORT" =~ ^[0-9]+$ ]] || exit 2
[ -d "$TEACHER_LOG_DIR" ] || { echo 'teacher logging directory missing' >&2; exit 2; }
[ -d "$rd/harness/swemera_agents" ] || { echo 'freeze harness under round-dir/harness first' >&2; exit 2; }
# Never allow experiment.sh to remove a container at a port already in use.
if "$D" ps -a --format '{{.Names}}' | grep -Fxq "llm-proxy-$USER-$STUDENT_PROXY_PORT"; then
    echo 'proxy container name already exists; choose an unused port' >&2; exit 2
fi
if ss -ltnH | awk '{print $4}' | grep -Eq "(^|:)$STUDENT_PROXY_PORT$"; then
    echo 'proxy port already listening' >&2; exit 2
fi
mapfile -t sample < <(python3 - "$rd/plan/samples.jsonl" "$id" <<'PY'
import json, sys
rows = [json.loads(x) for x in open(sys.argv[1], encoding='utf-8') if x.strip()]
hits = [x for x in rows if x['sample_id'] == sys.argv[2]]
if len(hits) != 1:
    raise SystemExit('sample missing or repeated')
r = hits[0]
for key in ('task', 'switch_seed', 'switch_min_turn', 'switch_max_turn'):
    print(r[key])
PY
)
[ "${#sample[@]}" -eq 4 ] || { echo 'cannot read sample' >&2; exit 2; }
task=${sample[0]}; [[ "$task" =~ ^[a-z0-9]+-[0-9]+$ ]] || exit 2
# Prepare the task and its dependencies before collection.
[ -d "$W/datagen/tasks/$task" ] || { echo 'task missing' >&2; exit 2; }
mkdir -p "$rd/state" "$rd/experiments" "$rd/datasets"
state="$rd/state/$id"
mkdir "$state" || { echo 'sample already launched or fenced; inspect state before recovery' >&2; exit 2; }
name="dagger-$id"
printf '%s\n' "$name" > "$state/name"
printf '%s\n' "$TEACHER_LOG_DIR" > "$state/teacher_log_dir"
printf '%s\n' "$task" > "$state/task"
mkdir "$rd/datasets/$id"
cp -r "$W/datagen/tasks/$task" "$rd/datasets/$id/"
# The input args and endpoint names are public config only; proxy owns the secret.
EXPERIMENTS_DIR="$rd/experiments" HARNESS_DIR="$rd/harness" N_ATTEMPTS=1 \
    bash "$W/remote/experiment.sh" "$name" "$STUDENT_UPSTREAM" "$STUDENT_PROXY_PORT" \
    "DAgger round $rd sample $id, independent student to teacher live continuation" \
    --path "$rd/datasets/$id" --agent swemera_agents.dagger:DaggerAgent --model "openai/$STUDENT_MODEL" \
    --ak api_base='{API_BASE}' --ak "teacher_api_base=$TEACHER_API_BASE" --ak "teacher_model=$TEACHER_MODEL" \
    --ak "switch_seed=${sample[1]}" --ak "switch_min_turn=${sample[2]}" --ak "switch_max_turn=${sample[3]}" \
    --ak max_steps=2147483647 --ak vclock=true --ak time_budget_s=1800 --ak vclock_real_timeout_s=1800 \
    --n-concurrent 1 --agent-timeout-multiplier "${TIMEOUT_MULT:?set TIMEOUT_MULT}" \
    > "$state/experiment.log" 2>&1 && rc=0 || rc=$?
printf '%s\n' "$rc" > "$state/exit_code"
exit "$rc"
