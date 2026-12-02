"""G2b: per-layer LoRA-gradient fidelity of the fp16 GPU path vs an fp32 reference, on a real text slice through the
whole 64-layer model.
  python3 grpo/tests/test_prec.py ref  T out.pt   (Q38_DTYPE=float32 Q38_GDN=torch, fp32 everywhere, torch GDN)
  python3 grpo/tests/test_prec.py run  T out.pt   (default fp16 + fla)
  python3 grpo/tests/test_prec.py cmp  ref.pt run.pt
Both modes use the same input ids, a random-B LoRA (r=16, alpha=32, all 64 MLPs) and the loss
sum_j w_j * logprob_j over all positions (signed random weights w, sampler-distribution log-probs T=1/top_k 20/top_p
0.95 like the rollouts). cmp: cosine and relative error of every LoRA tensor's gradient, per layer, plus the logprobs;
the gate is cosine >= 0.99 for every tensor."""
import os
import sys
import time

import torch

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

mode = sys.argv[1]


def cmp(a, b):
    A, Bq = torch.load(a), torch.load(b)
    fail, per_layer = [], {}
    for key in sorted(A["grads"]):
        x, y = A["grads"][key].double().flatten(), Bq["grads"][key].double().flatten()
        nx, ny = x.norm().item(), y.norm().item()
        c = (x @ y / (nx * ny)).item() if nx > 0 and ny > 0 else float("nan")
        e = ((x - y).norm() / max(nx, 1e-30)).item()
        per_layer.setdefault(key[0], []).append((key, c, e, nx, ny))
    print("layer: min cos over its 6 tensors (worst tensor) | max rel err | norm ratio run/ref (worst)")
    cmin_all = 1.0
    for i in sorted(per_layer):
        rows = per_layer[i]
        w = min(rows, key=lambda r: r[1])
        wr = max(rows, key=lambda r: abs(r[4] / r[3] - 1) if r[3] > 0 else 0)
        cmin_all = min(cmin_all, w[1])
        if i % 4 == 3 or w[1] < 0.99 or i < 3:
            print(f"  L{i:02d} cos {w[1]:.5f} ({w[0][1]}.{'AB'[w[0][2]]}) | rel {max(r[2] for r in rows):.2e} | "
                  f"norm ratio {wr[4] / wr[3]:.4f}")
        if not all(r[1] >= 0.99 for r in rows):
            fail.append(i)
    if A.get("gin") and Bq.get("gin"):
        print("gradient wrt layer input (dumped layers): cosine | rel err | share of squared error from the 8 worst tokens | worst tokens")
        for i in sorted(k for k in A["gin"] if A["gin"][k].dim() == 2 and k in Bq["gin"]):
            x, y = A["gin"][i].double(), Bq["gin"][i].double()
            c = ((x * y).sum() / (x.norm() * y.norm())).item()
            e = (x - y).pow(2).sum(-1)
            top = e.topk(8)
            print(f"  L{i:02d} cos {c:.5f} rel {(e.sum().sqrt() / x.norm()).item():.2e} top8 share {(top.values.sum() / e.sum()).item():.2f} "
                  f"tokens {top.indices[:5].tolist()} | token-norm ratio median {(y.norm(dim=-1) / x.norm(dim=-1).clamp_min(1e-30)).median():.3f}")
        nr = [(i, (Bq["gin"][i] / A["gin"][i].clamp_min(1e-30)).median().item()) for i in sorted(A["gin"]) if A["gin"][i].dim() == 1 and i in Bq["gin"]]
        print("  per-token norm ratio run/ref (median) for non-dumped layers:", [(i, round(r, 3)) for i, r in nr][::6])
    d = (A["lp"] - Bq["lp"]).abs()
    print(f"logprobs (sampler dist) |fp16 - fp32 ref|: mean {d.mean():.2e} p99 {d.quantile(0.99):.2e} max {d.max():.2e}; "
          f"raw: mean {(A['raw'] - Bq['raw']).abs().mean():.2e}")
    print(f"loss ref {A['loss']:.6f} run {Bq['loss']:.6f}; min cosine over all {len(A['grads'])} tensors {cmin_all:.5f}; "
          f"layers with cosine < 0.99: {fail}")
    print("max |h| per layer (ref/run), every 8th:", [(i, round(A['hmax'][i], 1), round(Bq['hmax'][i], 1))
                                                       for i in range(0, 64, 8)])
    print("G2b FAILED" if fail else "G2b OK")
    sys.exit(1 if fail else 0)


if mode == "cmp":
    cmp(sys.argv[2], sys.argv[3])

T = int(sys.argv[2])
out = sys.argv[3]
if mode == "ref":
    assert os.environ.get("Q38_DTYPE") == "float32", "ref needs Q38_DTYPE=float32 Q38_GDN=torch"
import q38model as M
from realtext import real_ids

dev = "cuda:0"
d = M.resolve_model_dir()
hw = M.HostWeights(d, pin=True)
master = M.init_lora(hw, 16, M.MLP_MODULES, seed=1)
gen = torch.Generator().manual_seed(2)
for i in master:
    for n in master[i]:
        master[i][n][1].copy_(torch.randn(master[i][n][1].shape, generator=gen) * 0.02)
ids = torch.tensor(real_ids(d, T, seed=0))
n = T - 1
pos = torch.arange(n)
tgt = ids[1:]
w = (torch.randn(n, generator=torch.Generator().manual_seed(3))).to(dev)
samp = (torch.ones(n, device=dev), torch.full((n,), 20, device=dev, dtype=torch.long), torch.full((n,), 0.95, device=dev))
if os.environ.get("SAMP", "1") == "0":
    samp = None      # smooth loss: raw log_softmax (no top-k/top-p support flips)
wk = M.Worker(hw, dev, master, 2.0, cfg=M.Cfg(**{k: int(v) for k, v in (x.split('=') for x in os.environ.get('CFG', '').split(',') if x)}), ckpt="cpu", ckpt_every=int(os.environ.get("K", "1")))
if mode == "run":
    t0 = time.time()
    M.warmup(wk)
    print(f"warmup {time.time() - t0:.0f}s", flush=True)
st = []
h, _, _ = wk.forward(ids, keep=False, stats=st)      # per-layer max |h| and finiteness
print("non-finite layers:", [s[0] for s in st if not s[2]], flush=True)
hmax = [s[1] for s in st]
del h


def loss_fn(lp, c0, c1, raw=None):
    return -(lp * w[c0:c1]).sum() / n


gin = {}
if os.environ.get("GDUMP"):
    wk.gdump = lambda i, g: gin.__setitem__(i, (g.float().cpu() if i % 4 == 0 else g.float().norm(dim=-1).cpu()))
ovf = []
if os.environ.get("OVF"):
    wk.gdump = lambda i, g: ovf.append((i, float(g.float().abs().max()), bool(torch.isfinite(g).all())))
scale = 1.0 if mode == "ref" else float(os.environ.get("SCALE", 2.0 ** 16))
t0 = time.time()
for attempt in range(8):
    for p in wk.params():
        p.grad = None
    ok, lp, loss = wk.train_sample(ids, pos, tgt, loss_fn, scale, samp)
    fin = all(torch.isfinite(p.grad).all() for p in wk.params() if p.grad is not None)
    if ok and fin:
        break
    if ovf:
        bad = [o for o in ovf if not o[2]]
        print(f"  scale {scale}: first layers (backward order) with non-finite input-gradient: {bad[:3]}; "
              f"largest finite |g| per layer (unscaled): {sorted([(round(o[1] / scale, 3), o[0]) for o in ovf if o[2]], reverse=True)[:6]}", flush=True)
        ovf.clear()
    scale /= 4
    print(f"non-finite gradients, retry with loss scale {scale}", flush=True)
print(f"{mode}: T={T} ok={ok} loss {loss:.6f} loss_scale {scale} time {time.time() - t0:.1f}s "
      f"peak GPU {torch.cuda.max_memory_allocated(wk.dev) / 2 ** 30:.2f} GiB", flush=True)
grads = {}
for i in sorted(wk.lora):
    for nme in sorted(wk.lora[i]):
        for j, p in enumerate(wk.lora[i][nme]):
            grads[(i, nme, j)] = (p.grad.double() / scale).float().cpu()
raw = wk.head_aux["raw"].cpu()
torch.save(dict(grads=grads, lp=lp.cpu(), raw=raw, loss=loss, hmax=hmax, ids=ids, scale=scale,
                gin={i: v / scale for i, v in gin.items()}), out)
print("saved", out)
