# Local Docker and model endpoints

Use `remote/build-images.sh` to build the runner, mining and serving images. The runner uses the local Docker socket to start Harbor task containers and mount their input and output directories. Run task generation and evaluation on a machine reserved for executing untrusted task code. Keep model service credentials outside task environments.

`remote/experiment.sh` wraps a Harbor run with a dedicated logging proxy. It takes a name, backend URL or port, an unused local proxy port, a note and ordinary Harbor run options. Supply absolute task paths or run from the appropriate dataset directory. `{API_BASE}` expands to the proxy URL. `N_ATTEMPTS` defaults to one. Each run writes its own Harbor logs, trace records, code snapshot and summary. Set `RECORD_DIR=auto` for the token and log-probability recorder on supported vLLM endpoints.

~~~bash
bash remote/experiment.sh smoke 8000 18081 'one qualified task' \
  --path "$PWD/runs/qualified/tasks" --include-task-name python-12345 \
  --agent swemera_agents.gated:GatedAgent --model openai/local \
  --ak 'api_base={API_BASE}' --n-concurrent 1
~~~

`remote/llm-proxy.sh` accepts one or more upstream API bases. The proxy binds to loopback by default. For paid providers, pass the path to a local key file through `UPSTREAM_AUTH_FILE`. The file is mounted read-only into the proxy container. Provider-specific request settings can be supplied through the proxy’s `--body-extra-file` option using `PROXY_ARGS`. The example in `configs/openrouter-ds41flash-deepinfra-fp8.json` pins a teacher provider. Keep the proxy out of the task containers’ network. See `tools/llm_proxy.py --help` for routing, prefix affinity, context limits, recording and safe retry controls.

For a DAgger sample, freeze the harness and plan under the round directory, start a separate teacher proxy, and invoke `remote/dagger-collect.sh ROUND_DIR SAMPLE_ID`. Set `STUDENT_UPSTREAM`, `STUDENT_MODEL`, `STUDENT_PROXY_PORT`, `TEACHER_API_BASE`, `TEACHER_MODEL`, `TEACHER_LOG_DIR` and `TIMEOUT_MULT`. Use a fresh proxy port per active launch. `TEACHER_API_BASE` includes `/v1`; `TEACHER_LOG_DIR` is the teacher proxy’s local log directory. The launcher stages the admitted task from `datagen/tasks` and records a durable launch claim. See [training and conversion](../sft/README.md) for working with the saved traces.

`remote/vllm.sh` starts a local vLLM container with explicitly selected GPUs. `remote/serving-bench.sh` runs a serving benchmark and collects vLLM counters for later comparison. `tools/dagger_vast.py` has optional Vast lease creation, exact-ID teardown, watchdog and manifest-verified transfer. It reads the Vast API key from `VAST_AI_API_KEY` or `VAST_API_KEY` and uses the caller’s SSH setup for a Vast endpoint explicitly passed to transfer. Read `--help` and supply a real offer, an all-in quote, and a supervised watchdog before creating a rental. Unit tests exercise the lease state machine with a mock API.
