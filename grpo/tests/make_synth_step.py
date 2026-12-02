"""A small REAL step directory for the trainer's end-to-end checks: recorder-format episodes sampled from a running vLLM
server (T=1.0, top_p=0.95, top_k=20, logprobs of the sampled tokens), random rewards, no adapter_in (zero-B init) unless
--adapter is given.

    make_synth_step.py STEP_DIR PORT [--groups 3] [--g 4] [--ctx 800] [--gen 48] [--calls 2] [--model local]

PORT 0 = offline (no server): the "completion" of a call is the next --gen tokens of the real text and its logprobs are random
(-Exp(1)); for plumbing / parity checks of the trainer only (the importance ratios are meaningless).

Per group: one prompt of real source text (tests/realtext.py; never task tests/solutions); per episode: --calls calls that
chain (call k+1 prompt = prompt k + completion k + 150 more tokens of text). Rewards alternate so every group is mixed.
Writes STEP_DIR/{records/synth/<group>_<i>.jsonl.gz, rewards.jsonl}. The prompt and completion ids are the token ids the
server saw / sampled (prompt as a token-id list, completion via return_tokens_as_token_ids).
"""
import argparse
import gzip
import json
import os
import random
import sys
import time
import urllib.request

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from realtext import real_ids   # noqa: E402


def complete(port, model, prompt, n, T, top_p, top_k, seed):
    body = {"model": model, "prompt": prompt, "max_tokens": n, "temperature": T, "top_p": top_p, "top_k": top_k,
            "logprobs": 0, "return_tokens_as_token_ids": True, "seed": seed}
    req = urllib.request.Request(f"http://127.0.0.1:{port}/v1/completions", data=json.dumps(body).encode(),
                                 headers={"Content-Type": "application/json"})
    t0 = time.time()
    r = json.loads(urllib.request.urlopen(req, timeout=3600).read())
    c = r["choices"][0]
    lp = c["logprobs"]
    ids = [int(t.split(":")[1]) for t in lp["tokens"]]
    return ids, [float(x) for x in lp["token_logprobs"]], c["finish_reason"], r["usage"], t0, time.time()


def fake_complete(text, pos, n, rng):
    ids = text[pos:pos + n]
    lps = [-rng.expovariate(1.0) for _ in ids]
    t = time.time()
    return ids, lps, "length", dict(prompt_tokens=pos, completion_tokens=len(ids)), t, t + 1.0


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("step_dir")
    ap.add_argument("port", type=int)
    ap.add_argument("--groups", type=int, default=3)
    ap.add_argument("--g", type=int, default=4)
    ap.add_argument("--ctx", type=int, default=800)
    ap.add_argument("--gen", type=int, default=48)
    ap.add_argument("--calls", type=int, default=2)
    ap.add_argument("--model", default="local")
    ap.add_argument("--mode", default="raw_logprobs", help="the server's --logprobs-mode")
    a = ap.parse_args()
    sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
    from q38model import resolve_model_dir   # noqa: E402
    md = resolve_model_dir()
    rdir = os.path.join(a.step_dir, "records", "synth")
    os.makedirs(rdir, exist_ok=True)
    rewards = []
    for gi in range(a.groups):
        text = real_ids(md, a.ctx + 400 * a.calls, seed=gi, skip=gi * 5000)
        for e in range(a.g):
            name = f"g{gi}_e{e}"
            prompt = text[:a.ctx]
            recs = []
            for ci in range(a.calls):
                if a.port:
                    ids, lps, fin, usage, t0, t1 = complete(a.port, a.model, prompt, a.gen, 1.0, 0.95, 20, gi * 1000 + e * 10 + ci)
                else:
                    ids, lps, fin, usage, t0, t1 = fake_complete(text, a.ctx + 400 * ci + 150, a.gen, random.Random(gi * 1000 + e * 10 + ci))
                    usage["prompt_tokens"] = len(prompt)
                recs.append(dict(
                    v=1, tag=f"synth/{name}/step-{ci}", trial=name, conversation="solver", role="solver", step=ci,
                    t_start=t0, t_end=t1, latency_s=t1 - t0, http_status=200, model=a.model, served_model=a.model,
                    sampling=dict(temperature=1.0, top_p=0.95, top_k=20, min_p=0.0, repetition_penalty=1.0,
                                  presence_penalty=0.0, frequency_penalty=0.0, max_tokens=a.gen, seed=None, source="client"),
                    logprobs_mode=a.mode, finish_reason=fin, usage=usage, prompt_ids=prompt, completion_ids=ids,
                    completion_logprobs=lps, call_idx=ci,
                    checks=dict(ids_present=True, n_completion_ids_eq_usage=len(ids) == usage["completion_tokens"],
                                n_logprobs_eq_ids=len(lps) == len(ids),
                                n_prompt_ids_eq_usage=len(prompt) == usage["prompt_tokens"])))
                more = text[a.ctx + 400 * ci:a.ctx + 400 * ci + 150]
                prompt = prompt + ids + more
            with gzip.open(os.path.join(rdir, name + ".jsonl.gz"), "wt") as f:
                for r in recs:
                    f.write(json.dumps(r) + "\n")
            rewards.append(dict(record_file=f"synth/{name}.jsonl.gz", task=f"synth{gi}", group=f"synth{gi}",
                                reward=e % 2, t_start=recs[0]["t_start"]))
            print(name, [len(r["prompt_ids"]) for r in recs], [len(r["completion_ids"]) for r in recs], flush=True)
    with open(os.path.join(a.step_dir, "rewards.jsonl"), "w") as f:
        for r in rewards:
            f.write(json.dumps(r) + "\n")
    print(f"wrote {len(rewards)} episodes to {a.step_dir}")


if __name__ == "__main__":
    main()
