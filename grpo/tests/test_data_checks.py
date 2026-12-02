"""grpo_data: a 200 record with a failed recorder check masks the whole episode (masked_check_failed); good episodes and
null-reward ones are unaffected.   python3 grpo/tests/test_data_checks.py   (pure python)"""
import gzip
import json
import os
import sys
import tempfile

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from grpo_data import load_step, advantages   # noqa: E402


def rec(ci, prompt, comp, lps, checks=None, status=200):
    r = dict(v=1, tag="t", conversation="solver", role="solver", http_status=status, t_start=float(ci),
             sampling=dict(temperature=1.0, top_p=0.95, top_k=20, min_p=0.0, repetition_penalty=1.0,
                           presence_penalty=0.0, frequency_penalty=0.0), logprobs_mode="raw_logprobs",
             prompt_ids=prompt, completion_ids=comp, completion_logprobs=lps, call_idx=ci)
    if checks is not None:
        r["checks"] = checks
    return r


def write(d, name, recs):
    p = os.path.join(d, "records", name + ".jsonl.gz")
    os.makedirs(os.path.dirname(p), exist_ok=True)
    with gzip.open(p, "wt") as f:
        for r in recs:
            f.write(json.dumps(r) + "\n")


ok_checks = dict(ids_present=True, n_completion_ids_eq_usage=True, n_logprobs_eq_ids=True, n_prompt_ids_eq_usage=True)
with tempfile.TemporaryDirectory() as d:
    P = [1, 2, 3, 4]
    write(d, "good0", [rec(0, P, [5, 6], [-0.1, -0.2], ok_checks)])
    write(d, "good1", [rec(0, P, [7, 8], [-0.3, -0.4])])                                  # no checks key: accepted
    write(d, "badcheck", [rec(0, P, [5, 6], [-0.1, -0.2], ok_checks),
                          rec(1, P + [5, 6, 9], [7, 8], [-0.1, -0.2], dict(ok_checks, n_logprobs_eq_ids=False))])
    write(d, "badcount", [rec(0, P, [5, 6, 7], [-0.1, -0.2], ok_checks)])               # logprobs != ids, checks say ok
    write(d, "failed_call", [rec(0, P, [5, 6], [-0.1, -0.2], ok_checks), rec(1, P, None, None, None, status=500)])
    write(d, "nullrew", [rec(0, P, [5, 6], [-0.1, -0.2], ok_checks)])
    rows = [dict(record_file=f"{n}.jsonl.gz", task="T", group="T", reward=rw) for n, rw in
            (("good0", 1), ("good1", 0), ("badcheck", 1), ("badcount", 0), ("failed_call", 0), ("nullrew", None))]
    rows += [dict(record_file=None, task="T", group="T", reward=None, trial="missing_trial"),   # missing_trial: no record, no reward
             dict(record_file=None, task="T", group="T", reward=1.0, trial="norec"),            # reward but no record file
             dict(task="T", group="T", reward=0.0, trial="nokey"),                              # key absent
             dict(record_file="", task="T", group="T", reward=0.0)]
    with open(os.path.join(d, "rewards.jsonl"), "w") as f:
        for r in rows:
            f.write(json.dumps(r) + "\n")
    eps, st = load_step(d, log=print)
    ids = sorted(e["id"] for e in eps)
    print(st)
    assert st["masked_check_failed"] == 2 and st["masked_null_reward"] == 2, st
    assert st["missing_record_file"] == 3 and st["episodes"] == 10, st
    assert ids == ["failed_call", "good0", "good1"], ids   # a 500 call is dropped per call, not per episode
    assert st["failed_calls"] == 1, st
    kept, skipped = advantages(eps)
    assert sorted(e["id"] for e in kept) == ids and not skipped
    print("OK")
