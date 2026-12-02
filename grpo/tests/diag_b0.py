"""Diagnostic (not shipped): run-to-run spread of the LoRA gradient norm of ONE trunk of real text, with B = 0 (a fresh adapter,
the first step of a run) and with random B, same Worker called three times on the same inputs.
    grpo/run.sh b0 4 --mem 90g -- python3 grpo/tests/diag_b0.py [T]"""
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import torch   # noqa: E402
import q38model as M   # noqa: E402
from realtext import real_ids   # noqa: E402

T = int(sys.argv[1]) if len(sys.argv) > 1 else 5278
S = float(sys.argv[2]) if len(sys.argv) > 2 else 8192.0   # loss scale: the noise depends on scale x gradient magnitude
hw = M.HostWeights()
ids = torch.tensor(real_ids(M.resolve_model_dir(), T + 8)[:T])
hidx = torch.arange(3, T - 1, 3)
tgt = ids[hidx + 1]
wgt = (torch.randn(len(hidx), generator=torch.Generator().manual_seed(4)) * 2e-4).cuda()   # tiny weights like the real step (loss ~1e-4): scale 8192 is then safe


def loss_fn(lp, c0, c1, raw=None):
    return -(lp * wgt[c0:c1]).sum()


def rel(a, b):
    return ((a.double() - b.double()).norm() / b.double().norm().clamp_min(1e-30)).item()


for name, bscale in (("B=0", 0.0),):
    master = M.init_lora(hw, 32, M.MLP_MODULES, seed=1)
    gen = torch.Generator().manual_seed(2)
    for i in master:
        for nm in master[i]:
            master[i][nm][1].copy_(torch.randn(master[i][nm][1].shape, generator=gen) * bscale)
    wk = M.Worker(hw, "cuda:0", master, 1.0, cfg=M.Cfg(), ckpt_every=8)
    M.warmup(wk, 640)
    runs = []
    for r in range(3):
        for p in wk.params():
            p.grad = None
        ok, lp, loss = wk.train_tree(ids, None, hidx, tgt, loss_fn, S, None)
        gs = [torch.zeros(p.shape) if p.grad is None else p.grad.float().cpu() / S for p in wk.params()]
        runs.append(gs)
        n = torch.sqrt(sum((g.double() ** 2).sum() for g in gs)).item()
        print(f"{name} scale {S:g} run {r}: ok={ok} loss {float(loss):.6f} grad norm {n:.6e} scaled norm {n * S:.3g}", flush=True)
    for r in (1, 2):
        per = [rel(a, b) for a, b in zip(runs[r], runs[0])]
        flat = lambda gs: torch.cat([g.reshape(-1) for g in gs])
        print(f"{name} run {r} vs run 0: per-tensor rel max {max(per):.2e} median {sorted(per)[len(per) // 2]:.2e}, "
              f"global rel {rel(flat(runs[r]), flat(runs[0])):.2e}", flush=True)
    # per-layer-type view: which tensors differ most
    per = sorted(((rel(a, b), i) for i, (a, b) in enumerate(zip(runs[1], runs[0]))), reverse=True)[:3]
    print(f"{name} worst tensors (rel, idx): {[(round(x, 4), i) for x, i in per]}", flush=True)
    wk.close()
    del wk
    torch.cuda.empty_cache()
print("DIAG B0 DONE")
