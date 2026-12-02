#!/bin/bash
# Logged serving benchmark of a running vllm.sh server: decode speed over a concurrency x context
# matrix (vllm bench serve, random prompts, ignore_eos), optionally a torch-profiler trace of decode.
#
#   serving-bench.sh <name> <vllm-port> "<note>"
#
# Env: MATRIX ("B:L ..." pairs, default below), OUT_LEN (256), TOKENIZER (HF id, default: the
# server's model), PROFILE ("B:L": after the matrix, profile ~PROFILE_SECS (4) of pure decode at
# that point; the server must have been started with --profiler-config, see below).
#   vllm.sh ... --profiler-config '{"profiler":"torch","torch_profiler_dir":"/vllm-cache/profiles"}'
#
# runs/experiments/<id>/: meta.json (note, vLLM image+args), results/*.json (one per B:L), summary.md,
# vllm.log, profile/ (traces). One line in runs/experiments/INDEX.md.
set -uo pipefail
DOCKER="${DOCKER:-docker}"
SWE_ROOT="${SWE_ROOT:-$(cd "$(dirname "$0")/.." && pwd)}"
VLLM_IMAGE="${VLLM_IMAGE:-swemera/vllm-openai:v0.31.0}"
HF_CACHE="${HF_CACHE:-$SWE_ROOT/hf-cache}"
MATRIX="${MATRIX-1:2000 2:2000 4:2000 6:2000 8:2000 1:16000 2:16000 4:16000 6:16000 8:16000 1:40000 2:40000 4:40000 6:40000}"
OUT_LEN="${OUT_LEN:-256}"
SEED="${SEED:-$(date +%s)}"  # each run gets its own prompts (seed+i), so TTFT isn't skewed by prefix-cache hits
PROFILE_SECS="${PROFILE_SECS:-4}"

if [ $# -lt 3 ]; then
    sed -n 2,12p "$0" >&2
    exit 1
fi
name="$1"; port="$2"; note="$3"
id="$(date +%Y%m%d-%H%M%S)-bench-$name"
dir="$SWE_ROOT/runs/experiments/$id"
mkdir -p "$dir/results"
started="$(date -Iseconds)"

container="$("$DOCKER" ps --filter "publish=$port" --format '{{.Names}}' | head -1)"
inspect="$("$DOCKER" inspect "$container" \
    --format '{"name":{{json .Name}},"image":{{json .Config.Image}},"args":{{json .Args}},"gpus":{{json .HostConfig.DeviceRequests}},"started":{{json .State.StartedAt}}}')"
models="$(curl -s "localhost:$port/v1/models")"
tokenizer="${TOKENIZER:-$(python3 -c 'import json,sys; print(json.loads(sys.argv[1])["data"][0]["root"])' "$models")}"
M_ID="$id" M_NOTE="$note" M_STARTED="$started" M_VLLM="$inspect" M_MATRIX="$MATRIX" M_OUT_LEN="$OUT_LEN" \
M_TOKENIZER="$tokenizer" M_PROFILE="${PROFILE:-}" M_SEED="$SEED" python3 - "$dir/meta.json" <<'EOF'
import json, os, sys
e = os.environ
json.dump({"id": e["M_ID"], "note": e["M_NOTE"], "started": e["M_STARTED"], "vllm": json.loads(e["M_VLLM"]),
           "matrix": e["M_MATRIX"].split(), "out_len": int(e["M_OUT_LEN"]), "tokenizer": e["M_TOKENIZER"],
           "profile": e["M_PROFILE"], "seed": int(e["M_SEED"])}, open(sys.argv[1], "w"), indent=1)
EOF
echo "bench $id -> $dir ($container, tokenizer $tokenizer)"

run_i=0
bench() {  # bench <B> <L> <result-file>
    run_i=$((run_i + 1))
    "$DOCKER" run --rm --network host --user "$(id -u):$(id -g)" -e HOME=/tmp -e HF_HOME=/hf -e HF_HUB_OFFLINE=1 \
        -v "$HF_CACHE:/hf" -v "$dir:$dir" --entrypoint vllm "$VLLM_IMAGE" bench serve \
        --backend vllm --base-url "http://localhost:$port" --served-model-name local --model "$tokenizer" \
        --dataset-name random --random-input-len "$2" --random-output-len "$OUT_LEN" --random-range-ratio 0 \
        --num-prompts "$1" --max-concurrency "$1" --ignore-eos --percentile-metrics ttft,tpot,itl,e2el \
        --seed "$((SEED + run_i))" \
        --save-result --result-dir "$dir/results" --result-filename "$3" > "$dir/results/${3%.json}.log" 2>&1
}

for point in $MATRIX; do
    b="${point%%:*}"; l="${point##*:}"
    bench "$b" "$l" "b${b}_l${l}.json" || echo "FAILED b=$b l=$l (see results/b${b}_l${l}.log)"
    echo "done b=$b l=$l"
done

if [ -n "${PROFILE:-}" ]; then
    b="${PROFILE%%:*}"; l="${PROFILE##*:}"
    prompt() { curl -s "localhost:$port/metrics" | awk '/^vllm:prompt_tokens_total/ {s+=$2} END {printf "%d", s}'; }
    p0="$(prompt)"
    bench "$b" "$l" "profile_b${b}_l${l}.json" &
    bench_pid=$!
    # Wait until every prompt has been prefilled (the counter adds a request's prompt when its
    # prefill completes), then trace a few seconds of pure decode.
    until [ "$(( $(prompt) - p0 ))" -ge $(( b * l )) ] || ! kill -0 "$bench_pid" 2>/dev/null; do sleep 1; done
    sleep 2
    curl -s -X POST "localhost:$port/start_profile" > /dev/null
    sleep "$PROFILE_SECS"
    curl -s -X POST "localhost:$port/stop_profile" > /dev/null
    wait "$bench_pid"
    mkdir -p "$dir/profile"
    find "$SWE_ROOT/vllm-cache/profiles" -type f -newermt "$started" -exec mv {} "$dir/profile/" \; 2>/dev/null
    echo "profile: $(ls "$dir/profile" | wc -l) files"
fi

"$DOCKER" logs --since "$started" "$container" > "$dir/vllm.log" 2>&1
python3 - "$dir" <<'EOF' | tee "$dir/summary.md"
import glob, json, os, sys
d = sys.argv[1]
print("| B | input | out tok/s (total) | per-stream tok/s | TPOT mean ms | ITL p50 ms | ITL p99 ms | TTFT mean s |")
print("|---|---|---|---|---|---|---|---|")
rows = []
for f in glob.glob(os.path.join(d, "results", "b*_l*.json")):
    r = json.load(open(f))
    b, l = (int(x[1:]) for x in os.path.basename(f)[:-5].split("_"))
    rows.append((b, l, r))
for b, l, r in sorted(rows, key=lambda x: (x[1], x[0])):
    print(f"| {b} | {l} | {r['output_throughput']:.1f} | {1000 / r['mean_tpot_ms']:.1f} | {r['mean_tpot_ms']:.0f} "
          f"| {r['median_itl_ms']:.0f} | {r['p99_itl_ms']:.0f} | {r['mean_ttft_ms'] / 1000:.1f} |")
EOF
index="$SWE_ROOT/runs/experiments/INDEX.md"
[ -f "$index" ] || printf '| id | note | result | code |\n|---|---|---|---|\n' > "$index"
printf '| %s | %s | serving bench, see summary.md | - |\n' "$id" "$note" >> "$index"
