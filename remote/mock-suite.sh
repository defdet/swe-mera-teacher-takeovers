#!/bin/bash
# Plumbing check of GatedAgent through real Harbor with the scripted mock LLM (tools/mock_llm.py): no GPU, no model.
# Runs go-001's container (CPU) with --disable-verification and checks the final tree of each scenario.
#   remote/mock-suite.sh [port]      (default 18199)
# Scenarios: gated and gated-time with the vclock flag off (behaviour must be the documented one), vclock with the flag
# on at two mock latencies (the budget must bind at the same call count whatever the latency).
# Needs the go-001 task image (pull the FROM image first) and the harbor-runner image. Jobs under jobs/mock-suite-${port}/.
set -uo pipefail
DOCKER="${DOCKER:-docker}"
SWE_ROOT="${SWE_ROOT:-$(cd "$(dirname "$0")/.." && pwd)}"
IMAGE="${HARBOR_IMAGE:-swemera/harbor-runner:0.21.0}"
port="${1:-18199}"
name="swemera-mock-$USER-$port"
cd "$SWE_ROOT/external/SWE-MERA-CHALLENGE" || exit 1
rc=0

run_case() {  # label scenario latency expect-calls harbor-ak-args...
    local label="$1" scenario="$2" latency="$3" calls="$4"; shift 4
    "$DOCKER" run -d --name "$name" --user "$(id -u):$(id -g)" --network host -v "$SWE_ROOT:$SWE_ROOT" "$IMAGE" \
        python "$SWE_ROOT/tools/mock_llm.py" --port "$port" --scenario "$scenario" --latency "$latency" >/dev/null
    for _ in $(seq 20); do curl -sf "localhost:$port/v1/models" >/dev/null && break; sleep 1; done
    local jobs="jobs/mock-suite-${port}/$label"
    [ ! -e "$jobs" ] || { echo "choose a fresh jobs directory"; return 1; }
    "$SWE_ROOT/remote/harbor" run --path tasks --include-task-name go-001 --agent swemera_agents.gated:GatedAgent \
        --model openai/mock --ak "api_base=http://localhost:$port/v1" "$@" --jobs-dir "$jobs" --n-attempts 1 \
        --n-concurrent 1 --disable-verification --yes > "jobs/mock-suite-$label.log" 2>&1
    echo "== $label (harbor rc $?)"
    local extra=()
    [ -n "$calls" ] && extra=(--expect-calls "$calls")
    "$SWE_ROOT/remote/runner-python.sh" "$SWE_ROOT/tools/check_mock.py" "$scenario" "$jobs" "${extra[@]}" || rc=1
    "$DOCKER" rm -f "$name" >/dev/null 2>&1
}

mkdir -p jobs/mock-suite
run_case gated gated 0 ""
run_case gated-time gated-time 0 "" --ak time_budget_s=90
run_case vclock-lat0 vclock 0 9 --ak vclock=true --ak time_budget_s=200
run_case vclock-lat3 vclock 3 9 --ak vclock=true --ak time_budget_s=200
exit $rc
