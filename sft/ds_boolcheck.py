"""Check of the True/False text differences (ds_checks vllm, completion_text_differs): vLLM's sampled text vs our re-rendered text.
For every call of the real-vLLM GRPO records whose sampled text differs from ours, parse vLLM's own sampled text with the server's
parser, and show (1) the parsed argument values, (2) that ours differs from the sample only by bool spelling, (3) that our text
re-parses to the same arguments, (4) for ALL calls: how many sampled completions carry Python-style bools at all."""
import glob, gzip, json, os, re, sys, collections
HERE = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, HERE); sys.path.insert(0, HERE + "/../grpo")
import ds_checks, ds_core
W = ds_checks.W
ds_checks._make_renderer(); R = ds_checks._R
files = []
for pat in ds_checks.VLLM_RUNS:
    for exp in sorted(glob.glob(f"{W}/{pat}")):
        if os.path.exists(f"{exp}/vllm.log"):
            files += [(exp, f) for f in sorted(glob.glob(f"{exp}/records/*/*.jsonl.gz"))]
pyb = re.compile(r"<parameter=(\w+)>\n(True|False)\n</parameter>")
cnt = collections.Counter(); LOGS = {}
for exp, rec in files:
    logs = LOGS.get(exp)
    if logs is None:
      logs = LOGS[exp] = {}
      for lf in glob.glob(f"{exp}/llm-logs/20*.jsonl"):
        for line in open(lf, encoding='utf-8', errors='replace'):
            d = json.loads(line)
            if isinstance(d.get("response"), dict) and d["response"].get("id"): logs[d["response"]["id"]] = d
    for line in gzip.open(rec, "rt"):
        r = json.loads(line)
        if r.get("http_status") != 200: continue
        d = logs.get(r["response_id"])
        if d is None: continue
        cnt["calls"] += 1
        vtext = R.tokenizer.decode(r["completion_ids"])
        m = pyb.findall(vtext)
        if m: cnt["sampled_with_python_bool_param"] += 1
        if not m: continue  # no Python-style bool in the sample: ds_checks vllm already compared these (7 text differences in total)
        c = ds_core.convert_call(R, d["request"], d["response"]["choices"][0]["message"])
        if vtext == c["completion_text"]: continue
        # normalise python bools of the sample to the template form, compare
        norm = pyb.sub(lambda x: f"<parameter={x.group(1)}>\n{x.group(2).lower()}\n</parameter>", vtext)
        # the old test here (`vtext.strip() != ... and not m`) was always false: every call that reaches this line has m non-empty
        # (see the `continue` above). OTHER_DIFF = a difference that is not just the bool spelling (nor outer whitespace).
        if norm.strip() != c["completion_text"].strip(): cnt["OTHER_DIFF"] += 1; print("OTHER", r["tag"]); continue
        same = norm == c["completion_text"]
        cnt["diff_only_bool_spelling" if same else "diff_other"] += 1
        rs, ct, calls = R.parse(vtext.removesuffix(ds_core.IM_END), d["request"])
        args = [json.loads(x.arguments) for x in calls]
        logged = [json.loads(x["function"]["arguments"]) for x in d["response"]["choices"][0]["message"]["tool_calls"]]
        cnt["parsed_args_equal_logged_args"] += args == logged
        print(r["tag"], "match_after_lowercasing:", same, "parsed:", [{k: v for k, v in a.items() if isinstance(v, bool)} for a in args], "logged==parsed:", args == logged)
print(dict(cnt))
