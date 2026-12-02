"""Per-block loss-scale retries on a REAL fp16 overflow (full 64-layer model, one GPU): for growing loss scales the plain
backward (whole-trunk retry by the caller) vs Worker.block_retry. Prints per scale: ok, time, block retries / lowest factor,
and the LoRA gradient (divided by the scale) against the reference at a safe scale.

    grpo/run.sh blkg 4 --mem 90g -- python3 grpo/tests/test_block_retry_gpu.py [T] [ckpt_every] [scale exponents ...]
"""
import os
import sys
import time

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import torch   # noqa: E402
import q38model as M   # noqa: E402

args = [int(a) for a in sys.argv[1:] if a.lstrip("-").isdigit()]
T = args[0] if args else 4096
K = args[1] if len(args) > 1 else 8
EXPS = args[2:] or [12, 16, 18, 20, 22]
hw = M.HostWeights()
master = M.init_lora(hw, 32, M.MLP_MODULES, seed=1)
gen = torch.Generator().manual_seed(2)
for i in master:
    for nm in master[i]:
        master[i][nm][1].copy_(torch.randn(master[i][nm][1].shape, generator=gen) * 0.01)
ids = torch.randint(1000, 60000, (T,), generator=torch.Generator().manual_seed(3))
hidx = torch.arange(3, T - 1, 2)
tgt = ids[hidx + 1]
wgt = (torch.randn(len(hidx), generator=torch.Generator().manual_seed(4)) * 0.1).cuda()


def loss_fn(lp, c0, c1, raw=None):
    return -(lp * wgt[c0:c1]).sum()


def rel(a, b):
    return ((a.double() - b.double()).norm() / b.double().norm().clamp_min(1e-30)).item()


def run(wk, S):
    for p in wk.params():
        p.grad = None
    t0 = time.time()
    ok, lp, loss = wk.train_tree(ids, None, hidx, tgt, loss_fn, S, None)
    torch.cuda.synchronize()
    dt = time.time() - t0
    gs = [None if p.grad is None else p.grad.float().cpu() / S for p in wk.params()]
    fin = ok and all(g is not None and bool(torch.isfinite(g).all()) for g in gs)
    return fin, dt, gs, dict(wk.block_stats)


plain = M.Worker(hw, "cuda:0", master, 1.0, cfg=M.Cfg(), ckpt_every=K)
M.warmup(plain, 640)
okr, dt, ref, _ = run(plain, 64.0)
assert okr
print(f"reference at scale 64: {dt:.1f}s", flush=True)
res = {}
for e in EXPS:
    S = 2.0 ** e
    ok, dt, gs, _ = run(plain, S)
    res[e] = (ok, dt)
    print(f"plain      scale 2^{e}: ok={ok} {dt:.1f}s" + (f" grad rel {max(rel(a, b) for a, b in zip(gs, ref)):.2e}" if ok else ""),
          flush=True)
plain.close()
del plain
torch.cuda.empty_cache()
blk = M.Worker(hw, "cuda:0", master, 1.0, cfg=M.Cfg(), ckpt_every=K)
blk.block_retry = True
M.warmup(blk, 640)
for e in EXPS:
    S = 2.0 ** e
    blk.min_loss_scale = S / 4 ** 7
    ok, dt, gs, st = run(blk, S)
    print(f"block-retry scale 2^{e}: ok={ok} {dt:.1f}s retries {st.get('retries')} min_factor {st.get('min_factor')} "
          f"blocks {st.get('blocks')}" + (f" grad rel {max(rel(a, b) for a, b in zip(gs, ref)):.2e}" if ok else ""), flush=True)
blk.close()
print("BLOCK GPU DONE")
