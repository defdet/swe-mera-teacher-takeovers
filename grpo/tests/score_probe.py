"""Trainer vs vLLM on a TRAINED adapter (catches LoRA mapping / scale errors that a zero-B adapter cannot).

    python3 score_probe.py PROBE_DIR ADAPTER_DIR OUT.json [GPU]

PROBE_DIR = the rollout agent's grpo/g5/probe_parity/ (records/probe/p*.jsonl.gz + scores.json with vLLM's base_raw /
probe_raw / processed arrays per completion token). Every sequence is scored with this trainer's forward twice, base
(B = 0) and adapter, raw log-softmax and the sampler distribution (T 1, top_k 20, top_p 0.95); the report compares with
vLLM per definition and the per-token adapter effect (probe - base) of trainer vs vLLM (regression slope, correlation).
"""
import gzip
import json
import os
import sys

import torch

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.dirname(HERE))
sys.path.insert(0, HERE)
import q38model as M          # noqa: E402
from peft_io import load_adapter   # noqa: E402


def stats(d):
    d = d.abs().double()
    d = d[~torch.isnan(d)]
    return dict(n=len(d), mean=round(d.mean().item(), 5), p50=round(d.quantile(0.5).item(), 5),
                p99=round(d.quantile(0.99).item(), 5), max=round(d.max().item(), 4))


def reg(x, y):
    """slope of y on x, slope of x on y, correlation, std of x and y."""
    x, y = x.double(), y.double()
    ok = ~(torch.isnan(x) | torch.isnan(y))
    x, y = x[ok] - x[ok].mean(), y[ok] - y[ok].mean()
    c = (x @ y) / (x.norm() * y.norm())
    return dict(slope_y_on_x=round(((x @ y) / (x @ x)).item(), 4), slope_x_on_y=round(((x @ y) / (y @ y)).item(), 4),
                corr=round(c.item(), 4), std_x=round(x.std().item(), 5), std_y=round(y.std().item(), 5))


def main():
    probe_dir, adir, outp = sys.argv[1:4]
    gpu = int(sys.argv[4]) if len(sys.argv) > 4 else 0
    sc = json.load(open(os.path.join(probe_dir, "scores.json")))
    d = M.resolve_model_dir()
    hw = M.HostWeights(d, pin=True)
    params, r, alpha = load_adapter(adir)
    master = M.init_lora(hw, r, M.MLP_MODULES, seed=0)
    zero = {i: {n: [A.clone(), torch.zeros_like(B)] for n, (A, B) in dd.items()} for i, dd in master.items()}
    for i in master:
        for n in master[i]:
            master[i][n][0].copy_(params[i][n][0])
            master[i][n][1].copy_(params[i][n][1])
    scale = alpha / r
    print(f"adapter {adir}: r {r} alpha {alpha} scale {scale}", flush=True)
    wk = M.Worker(hw, f"cuda:{gpu}", master, scale, cfg=M.Cfg(), ckpt="cpu", ckpt_every=8, arena_tokens=2300)
    M.warmup(wk)
    res = []
    for si, s in enumerate(sc["seqs"]):
        rec = [json.loads(l) for l in gzip.open(os.path.join(probe_dir, "records", "probe", f"p{si}.jsonl.gz"), "rt")][0]
        P, C = rec["prompt_ids"], rec["completion_ids"]
        assert len(P) == s["prompt_len"] and len(C) == s["completion_len"]
        ids = torch.tensor(P + C)
        hidx = torch.arange(len(P) - 1, len(P) - 1 + len(C))
        tgt = torch.tensor(C)
        n = len(C)
        samp = (torch.ones(n, device=wk.dev), torch.full((n,), 20, device=wk.dev, dtype=torch.long),
                torch.full((n,), 0.95, device=wk.dev))
        out = {}
        for tag, mst in (("base", zero), ("probe", master)):
            wk.set_params(mst)
            lp_proc, aux = wk.trunk_logprobs(ids, hidx, tgt, samp)       # aux["raw"] = the untruncated log_softmax
            out[tag] = dict(raw=aux["raw"].cpu(), proc=lp_proc.cpu(), outside=aux["outside"].cpu())
        T = lambda k: torch.tensor([float("nan") if x is None else x for x in s[k]], dtype=torch.float64)
        res.append(dict(out=out, v={k: T(k) for k in ("base_raw", "probe_raw", "probe_raw_repeat", "probe_processed_prefill",
                                                       "base_processed_prefill", "probe_sampled_processed_decode")}))
        print(f"seq {si}: scored {len(P)}+{n} tokens", flush=True)
    cat = lambda f: torch.cat([f(x) for x in res])
    tp_raw, tb_raw = cat(lambda x: x["out"]["probe"]["raw"].double()), cat(lambda x: x["out"]["base"]["raw"].double())
    tp_proc, tb_proc = cat(lambda x: x["out"]["probe"]["proc"].double()), cat(lambda x: x["out"]["base"]["proc"].double())
    v = {k: cat(lambda x, k=k: x["v"][k]) for k in res[0]["v"]}
    report = {
        "trainer_probe_raw vs vllm probe_raw": stats(tp_raw - v["probe_raw"]),
        "trainer_base_raw vs vllm base_raw": stats(tb_raw - v["base_raw"]),
        "trainer_probe_processed vs vllm probe_processed_prefill": stats(tp_proc - v["probe_processed_prefill"]),
        "trainer_probe_processed vs vllm decode (recorder)": stats(tp_proc - v["probe_sampled_processed_decode"]),
        "vllm probe_raw vs its repeat (noise floor)": stats(v["probe_raw"] - v["probe_raw_repeat"]),
        "mean signed trainer_probe_raw - vllm probe_raw": round((tp_raw - v["probe_raw"]).mean().item(), 5),
        "adapter effect |probe - base| trainer": stats(tp_raw - tb_raw),
        "adapter effect |probe - base| vllm": stats(v["probe_raw"] - v["base_raw"]),
        "delta regression (x = trainer probe-base, y = vllm probe-base)": reg(tp_raw - tb_raw, v["probe_raw"] - v["base_raw"]),
        "reference: vllm pass vs its repeat (x = repeat-base, y = probe-base)": reg(v["probe_raw_repeat"] - v["base_raw"],
                                                                                      v["probe_raw"] - v["base_raw"]),
        "outside-support tokens (trainer, probe)": int(cat(lambda x: x["out"]["probe"]["outside"].long()).sum()),
    }
    for k, val in report.items():
        print(f"{k}: {val}", flush=True)
    json.dump(report, open(outp, "w"), indent=1)
    wk.close()


if __name__ == "__main__":
    main()
