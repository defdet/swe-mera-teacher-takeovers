# Evaluation

## Run a frozen cohort

Prepare a directory of Harbor tasks whose unchanged checkout receives reward zero and whose reference fix receives reward one. Keep a text file of task IDs, one per line, and a JSON object that binds each ID to its prepared Docker image tag and ID. For example, an entry has the shape `{"python-12345": {"tag": "study/python-12345:ready", "id": "sha256:<image-id>"}}`. Obtain the full ID with `docker image inspect --format "{{.Id}}" IMAGE`. The task's Dockerfile must reference that tag. Build and qualify the tasks before collecting policy attempts.

~~~bash
python remote/heldout_static.py init \
  --run-dir runs/eval/base --dataset runs/qualified/tasks \
  --tasks runs/qualified/task-ids.txt --images runs/qualified/images.json \
  --harness harness --backend http://127.0.0.1:8000 \
  --model local --policy base --proxy-port 18101

python remote/heldout_static.py run --run-dir runs/eval/base
~~~

The runner copies the task environments and harness, pins their hashes, checks the local image ID, and writes each claim before launching Harbor. An interrupted or unscored claim needs inspection. Use one new run directory for each policy and the same qualified cohort. The provided preset targets Qwen thinking-mode sampling at temperature 1.0, top-p 0.95 and top-k 20 with a 262,144-token context and a 1,800-second virtual agent budget. The archived paper trials differed in whether the backend imposed a per-response limit. Configure the backend separately and record that choice. For an API teacher, use the authenticated logging proxy and run `remote/experiment.sh` with the provider's sampling and the same gated agent and virtual budget.

## Compare runs

`tools/summarize_run.py` classifies Harbor jobs and emits optional JSONL. `tools/trial_timing.py` joins agent events and verifier results and reconstructs the virtual clock and wall-time components. `tools/trial_digest.py` and `tools/review_report.py` inspect individual trial records. Treat generated trajectories, tool logs and verifier outputs as local data.

~~~bash
python evaluation/paired.py runs/eval/base runs/eval/round2
python tools/trial_timing.py runs/timing.jsonl \
  'base=runs/eval/base/experiments/*' 'round2=runs/eval/round2/experiments/*'
~~~

The paired command reports transitions on the intersection of scored tasks and lists missing or unscored tasks for each policy. Use the held-out denominators from your exact cohort when reporting pass@1. The [KV experiment](kv/README.md) replays fixed prefixes, measures token-mean negative log likelihood, checks generated tools and tests the retention of returning prefixes. Use the same task split when comparing precision or speculative decoding settings.
