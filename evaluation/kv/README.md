# KV replay evaluation

These tools sample authentic recorded token sequences, replay them against a configured vLLM-compatible endpoint, and compare local results. No data or model is included. Use authorized training data and keep evaluation tasks disjoint from calibration and training as required by your experiment.

`sample.py` expects UTF-8 JSONL manifests with `task`, `lang`, `record_file`, optional `sample_id`, `repo`, and `group`; stress rows also need `max_seq_tokens`. Each `record_file` is a path relative to the corresponding records directory, containing gzip JSONL calls with `prompt_ids`, `completion_ids`, `http_status`, and `call_idx`. Sampling is deterministic for the input order and seed; the receipt hashes both manifests, every selected record, token IDs, and the output archive. Task identities are unique across splits. Default counts match the original experiment; supply `--counts CAL_BASE CAL_CORRECTION VAL_BASE VAL_CORRECTION STRESS` to change them.

```sh
python evaluation/kv/sample.py --training train.jsonl --training-records records --stress-manifest sft.jsonl --stress-records sft-records --out runs/kv
```

Set `KV_RUN_DIR=runs/kv` and `KV_API_BASE=http://127.0.0.1:8000` (or another authorized endpoint). The server must expose `/metrics`, a `policy` model, and vLLM-compatible completion APIs. Run the same frozen sample for each arm, with identical server and replay settings. Example:

```sh
python evaluation/kv/replay.py val reference
python evaluation/kv/replay.py tools reference
python evaluation/kv/replay.py stress reference --workers 6
python evaluation/kv/replay.py gate reference
python evaluation/kv/replay.py val candidate
python evaluation/kv/replay.py tools candidate
python evaluation/kv/replay.py stress candidate --workers 6
python evaluation/kv/replay.py gate candidate
python evaluation/kv/results.py --reference runs/kv/reference --candidate runs/kv/candidate --tools-stem tools-0-None --stress-stem stress-0-None --output runs/kv/results.json
```

Replay uses exclusive creation for JSONL output: choose a fresh label or preserve and move previous files before repeating a run. Stress runs two turns, with a 15-second pause between them, to measure prefix reuse. Metrics snapshots are cumulative; counter resets fail analysis. Decode throughput uses vLLM generation tokens less the first token per request divided by decode time. MTP acceptance is accepted draft tokens divided by proposed draft tokens, and is null if no draft tokens were recorded. Warm cached-token counts come from response usage, and may be null if the server omits them. Validation reports per-token negative log likelihood; the paired interval bootstraps tasks, not tokens. Check that both arms use the same tokenizer, model and input sample. Results are descriptive and do not make a release decision.

For tool syntax analysis, `check_tools.py MODEL_DIR` reads a JSON object on stdin with `tools` (OpenAI tool definitions) and `rows` (the replay tools JSONL rows). It prints `TOOL_RESULT` followed by a JSON array; extract that array to a file and pass it with `--reference-tools` or `--candidate-tools`. This requires local `transformers`, `jsonschema`, and a compatible vLLM installation and model tokenizer. It parses responses only; it never executes tools. `gate` checks a single bash tool call without dispatching it.

Run the offline smoke test with `python -m unittest discover -s evaluation/kv -p "test_*.py"`.
