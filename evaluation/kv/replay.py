"""Replay fixed token IDs against a vLLM endpoint."""
import argparse
from concurrent.futures import ThreadPoolExecutor
import gzip
import hashlib
import json
import math
import os
from pathlib import Path
import time
from urllib.error import HTTPError
from urllib.request import build_opener, ProxyHandler, Request

E=Path(os.environ.get("KV_RUN_DIR", "runs/kv"))
API=os.environ.get("KV_API_BASE", "http://127.0.0.1:8000").rstrip("/")
CLIENT=build_opener(ProxyHandler({}))


def fetch(path, body=None):
    request=Request(API+path,data=None if body is None else json.dumps(body,separators=(",",":")).encode(),
                    headers={"Content-Type":"application/json"})
    try:
        with CLIENT.open(request,timeout=1200) as response:
            raw=response.read()
    except HTTPError as exc:
        raise RuntimeError(f"HTTP {exc.code}: {exc.read(1000)!r}") from exc
    return raw.decode() if path=="/metrics" else json.loads(raw)


def complete(ids, **opts):
    body=dict(model="policy",prompt=ids,temperature=0,add_special_tokens=False,seed=1234,**opts)
    response=fetch("/v1/completions",body)
    if response["model"]!="policy" or response["usage"]["prompt_tokens"]!=len(ids):
        raise ValueError("policy or token count mismatch")
    return response["choices"][0],response["usage"]


def do_call(row,mode,turn=0):
    start=time.monotonic()
    ids=row["ids"]
    if mode=="stress" and turn==0:
        ids=ids[:-32]
    out=dict(task=row["task"],context=len(ids),mode=mode)
    if mode=="val":
        # Score every recorded assistant token in its original prefix context.
        ch,usage=complete(ids,max_tokens=1,prompt_logprobs=0)
        scores=ch["prompt_logprobs"]
        lower=row["prompt_tokens"]
        if len(scores)!=len(ids):
            raise ValueError("prompt logprob length mismatch")
        nll=[-scores[i][str(ids[i])]["logprob"] for i in range(lower,len(ids))]
        if not all(math.isfinite(x) and x>=-1e-4 for x in nll):
            raise ValueError("invalid assistant log probabilities")
        out.update(nll_sum=sum(nll),labels=len(nll))
    elif mode=="tools":
        # Continue from the original assistant header with ordinary greedy sampling.
        # Preserve raw tool text in the local output directory. The selected parser evaluates it offline.
        ch,usage=complete(ids[:row["prompt_tokens"]],max_tokens=262144-row["prompt_tokens"],
                          skip_special_tokens=False)
        out.update(text=ch["text"],finish=ch["finish_reason"])
    else:
        ch,usage=complete(ids,max_tokens=32,ignore_eos=True)
    out.update(usage=usage,seconds=time.monotonic()-start)
    return out


def main():
    p=argparse.ArgumentParser()
    p.add_argument("mode",choices=("cal","val","tools","stress","gate"))
    p.add_argument("label")
    p.add_argument("--start",type=int,default=0)
    p.add_argument("--end",type=int)
    p.add_argument("--workers",type=int,default=1)
    a=p.parse_args()
    dst=E/a.label
    dst.mkdir(exist_ok=True)
    if a.mode=="gate":
        body={"model":"policy","messages":[{"role":"user","content":"Call the bash tool exactly once with the command pwd. Do not answer in plain text."}],
              "tools":[{"type":"function","function":{"name":"bash","description":"Run a shell command",
              "parameters":{"type":"object","properties":{"command":{"type":"string"}},"required":["command"],"additionalProperties":False}}}],
              "tool_choice":"auto","temperature":0,"max_tokens":256}
        res=fetch("/v1/chat/completions",body)
        (dst/"tool-gate.json").write_text(json.dumps(res))
        ch=res["choices"][0]
        tc,=ch["message"]["tool_calls"]
        assert ch["finish_reason"]=="tool_calls" and tc["function"]["name"]=="bash" and json.loads(tc["function"]["arguments"])=={"command":"pwd"}
        print("pwd tool gate passed",flush=True)
        return
    cache=E/"inputs.jsonl.gz"
    receipt=json.loads((E/"sample.json").read_text())
    assert hashlib.sha256(cache.read_bytes()).hexdigest()==receipt["inputs_sha256"]
    with gzip.open(cache,"rt") as stream:
        rows=[r for r in map(json.loads,stream) if r["split"]==("val" if a.mode=="tools" else a.mode)]
    if a.mode=="val":
        rows.sort(key=lambda r:r["tokens"])
    rows=rows[a.start:a.end]
    stem=f"{a.mode}-{a.start}-{a.end}"
    (dst/(stem+".before")).write_text(fetch("/metrics"))
    rounds=2 if a.mode=="stress" else 1
    with (dst/(stem+".jsonl")).open("x") as f:
        for turn in range(rounds):
            with ThreadPoolExecutor(a.workers) as pool:
                for i,result in enumerate(pool.map(lambda r:do_call(r,a.mode,turn),rows),a.start):
                    result["turn"]=turn
                    f.write(json.dumps(result)+"\n")
                    f.flush()
                    print(i,result["task"],result["context"],round(result["seconds"],2),flush=True)
            if a.mode=="stress" and turn==0:
                (dst/(stem+".between")).write_text(fetch("/metrics"))
                time.sleep(15)
    (dst/(stem+".after")).write_text(fetch("/metrics"))


if __name__=="__main__":
    main()
