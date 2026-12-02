"""G3/G4: trainer logprobs (Worker.logprobs, raw log_softmax) vs vLLM prompt_logprobs on real sequences.
  seqs     python3 test_logprob.py seqs  OUT.json 2048,16384,65536,100000      (token ids of real source text)
  vllm     python3 test_logprob.py vllm  IN.json OUT.json PORT [MODEL]          (stdlib; a running vLLM server)
  trainer  python3 test_logprob.py trainer IN.json OUT.pt GPUS [ADAPTER_DIR]    (GPUS = comma list of container-visible
           indices, one thread per sequence; adapter: a PEFT dir, applied with the scale alpha/r from its config)
  cmp      python3 test_logprob.py cmp TRAINER.pt VLLM.json [VLLM2.json]        (buckets by position)
Position j of a sequence = the j-th token; its logprob given tokens [0, j). Buckets over j."""
import json
import os
import sys
import threading
import time

mode = sys.argv[1]
HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.dirname(HERE))
sys.path.insert(0, HERE)
BUCKETS = [(1, 2048), (2048, 16384), (16384, 32768), (32768, 65536), (65536, 131072)]


def vllm_mode(inp, outp, port, model="local"):
    import urllib.request
    seqs, res = json.load(open(inp)), {}
    for name, ids in seqs.items():
        body = {"model": model, "prompt": ids, "max_tokens": 1, "temperature": 0, "prompt_logprobs": 0, "logprobs": 0}
        t = time.time()
        r = json.load(urllib.request.urlopen(urllib.request.Request(
            f"http://127.0.0.1:{port}/v1/completions", data=json.dumps(body).encode(),
            headers={"Content-Type": "application/json"}), timeout=3600))
        pl = r["choices"][0]["prompt_logprobs"]
        lps = [None if d is None else (d.get(str(ids[i])) or {}).get("logprob") for i, d in enumerate(pl)]
        res[name] = lps
        print(name, len(ids), f"{time.time() - t:.1f}s, {sum(x is None for x in lps)} missing", flush=True)
        json.dump(res, open(outp, "w"))


def cmp_mode(tr_path, vl_paths):
    import torch
    tr = torch.load(tr_path)
    vls = [json.load(open(p)) for p in vl_paths]
    print(f"trainer vs vLLM prompt_logprobs ({', '.join(os.path.basename(p) for p in vl_paths)}); |d| = |trainer - vLLM|")
    for name, lp in tr["lp"].items():
        T = len(lp) + 1
        print(f"== {name}: {T} tokens; trainer time {tr['time'][name]:.0f}s, GPU peak {tr['peak'][name]:.2f} GiB")
        for k, vl in enumerate(vls):
            v = torch.tensor([float("nan") if x is None else x for x in vl[name]][1:], dtype=torch.float64)
            d = lp.double() - v
            print(f"  vs {os.path.basename(vl_paths[k])}: NaN in trainer {int(torch.isnan(lp).sum())}, "
                  f"missing in vLLM {int(torch.isnan(v).sum())}")
            for a, b in BUCKETS:
                if a >= T:
                    continue
                s = d[a - 1:min(b, T) - 1].abs()
                s = s[~torch.isnan(s)]
                sg = d[a - 1:min(b, T) - 1]
                print(f"   j in [{a:6d},{min(b, T):6d}): n {len(s):6d} mean|d| {s.mean():.4f} p99 {s.quantile(0.99) if len(s) > 1 else 0:.4f} "
                      f"max {s.max():.3f} | mean signed {sg[~torch.isnan(sg)].mean():+.4f} | mean lp vLLM {v[a - 1:min(b, T) - 1].mean():.3f}")
        if len(vls) == 2:
            v0 = torch.tensor([float("nan") if x is None else x for x in vls[0][name]][1:], dtype=torch.float64)
            v1 = torch.tensor([float("nan") if x is None else x for x in vls[1][name]][1:], dtype=torch.float64)
            print(f"  vLLM {os.path.basename(vl_paths[0])} vs {os.path.basename(vl_paths[1])}: mean|d| {(v0 - v1).abs().mean():.4f}")
    sys.exit(0)


if mode == "vllm":
    vllm_mode(*sys.argv[2:])
    sys.exit(0)
if mode == "cmp":
    cmp_mode(sys.argv[2], sys.argv[3:])

import torch
import q38model as M

if mode == "seqs":
    from realtext import real_ids
    d = M.resolve_model_dir()
    out = {}
    for n, seed in zip((int(x) for x in sys.argv[3].split(",")), range(100, 200)):
        out[f"len{n}"] = real_ids(d, n, seed=seed)
        print(f"len{n}: seed {seed}", flush=True)
    json.dump(out, open(sys.argv[2], "w"))
    sys.exit(0)

assert mode == "trainer"
seqs = json.load(open(sys.argv[2]))
outp = sys.argv[3]
gpus = [int(x) for x in sys.argv[4].split(",")]
adapter = sys.argv[5] if len(sys.argv) > 5 else None
d = M.resolve_model_dir()
hw = M.HostWeights(d, pin=True)
if adapter:
    from safetensors.torch import load_file
    ac = json.load(open(os.path.join(adapter, "adapter_config.json")))
    sd = load_file(os.path.join(adapter, "adapter_model.safetensors"))
    master = M.init_lora(hw, ac["r"], M.MLP_MODULES, seed=0)
    for i in master:
        for n in master[i]:
            p = f"base_model.model.{M.PFX}layers.{i}.mlp.{n}.lora_"
            master[i][n][0].copy_(sd[p + "A.weight"].float())
            master[i][n][1].copy_(sd[p + "B.weight"].float())
    scale = ac["lora_alpha"] / ac["r"]
    print(f"adapter {adapter}: r {ac['r']} alpha {ac['lora_alpha']} scale {scale}", flush=True)
else:
    master, scale = M.init_lora(hw, 16, M.MLP_MODULES, seed=0), 2.0     # B = 0: the base model
cfg = M.Cfg(gdn_seg=int(os.environ.get("GDN_SEG", "8192")))
names = list(seqs)
assert len(gpus) >= 1
workers = {}
for gi, g in enumerate(gpus):
    workers[g] = M.Worker(hw, f"cuda:{g}", master, scale, cfg=M.Cfg(gdn_seg=cfg.gdn_seg), ckpt="cpu")
    t0 = time.time()
    M.warmup(workers[g])
    print(f"gpu {g}: warmup {time.time() - t0:.0f}s", flush=True)
res = {"lp": {}, "time": {}, "peak": {}, "rss_gb": {}}
lock = threading.Lock()
queue = sorted(names, key=lambda n: -len(seqs[n]))     # longest first, each GPU takes the next


def rss():
    for l in open("/proc/self/status"):
        if l.startswith("VmHWM"):
            return int(l.split()[1]) / 2 ** 20


def work(g):
    wk = workers[g]
    while True:
        with lock:
            if not queue:
                return
            name = queue.pop(0)
        ids = torch.tensor(seqs[name])
        T = len(ids)
        torch.cuda.reset_peak_memory_stats(wk.dev)
        t0 = time.time()
        stats = []
        lp = wk.logprobs(ids, torch.arange(T - 1), stats=stats).cpu()
        dt = time.time() - t0
        with lock:
            res["lp"][name], res["time"][name] = lp, dt
            res["peak"][name] = torch.cuda.max_memory_allocated(wk.dev) / 2 ** 30
            res["rss_gb"][name] = rss()
            res.setdefault("hmax", {})[name] = [s[1] for s in stats]
            print(f"gpu {g}: {name} {T} tokens in {dt:.0f}s ({T / dt:.0f} tok/s), GPU peak {res['peak'][name]:.2f} GiB, "
                  f"host VmHWM {rss():.1f} GiB, nonfinite layers {[s[0] for s in stats if not s[2]]}, "
                  f"max|h| {max(s[1] for s in stats):.0f}", flush=True)


ths = [threading.Thread(target=work, args=(g,)) for g in gpus]
[t.start() for t in ths]
[t.join() for t in ths]
torch.save(res, outp)
print("saved", outp)
