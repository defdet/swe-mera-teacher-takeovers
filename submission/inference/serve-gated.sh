#!/bin/bash
# Opens port 8000 only once every replica can serve. The launcher's replica proxy listens as soon as it starts,
# and its /v1/models goes to the first replica alone, so the evaluator's readiness check can pass while other
# replicas are still loading; conversations routed to those get 502s, and the agent gives up after 5 server
# errors. So the launcher listens on 127.0.0.1:8001, and once its /health (true only while every replica is
# healthy) answers, a one-upstream instance of the same proxy serves 0.0.0.0:8000 in front of it.
set -uo pipefail
internal=8001

PORT=$internal HOST=127.0.0.1 /usr/local/bin/lil-entrypoint "$@" &
serve=$!
gate=
trap 'kill -TERM "$serve" ${gate:+"$gate"} 2>/dev/null' TERM INT

until /opt/venv/bin/python -c "import sys, urllib.request as u; u.build_opener(u.ProxyHandler({})).open(sys.argv[1], timeout=5)" \
        "http://127.0.0.1:$internal/health" 2>/dev/null; do
    if ! kill -0 "$serve" 2>/dev/null; then
        wait "$serve"
        exit $?
    fi
    sleep 5
done

echo "[serve-gated] every replica is healthy; serving on 0.0.0.0:8000" >&2
/opt/venv/bin/python -m runtime.replica_proxy --host 0.0.0.0 --port 8000 --replica=127.0.0.1:$internal &
gate=$!
wait -n "$serve" "$gate"
status=$?
kill -TERM "$serve" "$gate" 2>/dev/null
wait
exit "$status"
