"""ParGroup on the GPUs vs the single Worker on the full 64-layer model (fp16): same logprobs / LoRA gradients, and the
wall-time of the two. Every visible GPU is a member.

    grpo/run.sh pg 4,5 --mem 120g -- python3 grpo/tests/test_par_gpu.py [T] [ckpt_every] [--skip-single]

Prints t_single, t_group, the efficiency t_single / (n x t_group), the GPU peaks and the host RSS.
"""
import os
import sys
import time

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import torch   # noqa: E402
import q38model as M   # noqa: E402
import q38par as P   # noqa: E402

T = int(sys.argv[1]) if len(sys.argv) > 1 and sys.argv[1].isdigit() else 8192
K = int(sys.argv[2]) if len(sys.argv) > 2 and sys.argv[2].isdigit() else 8
SKIP = "--skip-single" in sys.argv
TWICE = "--single-twice" in sys.argv       # also run the single Worker twice: its own run-to-run noise
n = torch.cuda.device_count()
hw = M.HostWeights()
master = M.init_lora(hw, 32, M.MLP_MODULES, seed=1)
gen = torch.Generator().manual_seed(2)
for i in master:
    for nm in master[i]:
        master[i][nm][1].copy_(torch.randn(master[i][nm][1].shape, generator=gen) * 0.01)
ids = torch.randint(1000, 60000, (T,), generator=torch.Generator().manual_seed(3))
hidx = torch.arange(3, T - 1, 2)
tgt = ids[hidx + 1]
wgt = (torch.randn(len(hidx), generator=torch.Generator().manual_seed(4)) * 0.1)
SCALE = 64.0


def rss():
    for line in open("/proc/self/status"):
        if line.startswith("VmRSS"):
            return int(line.split()[1]) / 2 ** 20


def make_loss(dev):
    w = wgt.to(dev)

    def loss_fn(lp, c0, c1, raw=None):
        return -(lp * w[c0:c1]).sum()
    return loss_fn


def rel(a, b):
    return ((a.double() - b.double()).norm() / b.double().norm().clamp_min(1e-30)).item()


def run(obj, label):
    for p in obj.params():
        p.grad = None
    for i in range(n):
        torch.cuda.reset_peak_memory_stats(i)
    t0 = time.time()
    ok, lp, loss = obj.train_tree(ids, None, hidx, tgt, make_loss(obj.dev), SCALE, None)
    torch.cuda.synchronize()
    dt = time.time() - t0
    pk = [round(torch.cuda.max_memory_allocated(i) / 2 ** 30, 2) for i in range(n)]
    rs = [round(torch.cuda.max_memory_reserved(i) / 2 ** 30, 2) for i in range(n)]
    print(f"{label}: ok={ok} {dt:.1f}s loss {loss:.4f} GPU peaks GiB {pk} reserved {rs} host RSS {rss():.0f} GiB", flush=True)
    return dt, lp.cpu(), [p.grad.float().cpu() for p in obj.params()]


cfg = M.Cfg()
if not SKIP:                    # the single Worker first and freed before the group is built (GPU 0 must not hold both)
    single = M.Worker(hw, "cuda:0", master, 1.0, cfg=M.Cfg(), ckpt_every=K)
    M.warmup(single, 640)
    t1, lp1, g1 = run(single, "single GPU 0")
    if TWICE:
        _, lp1b, g1b = run(single, "single GPU 0 (2nd call)")
        print(f"single call 1 vs call 2: lp rel {rel(lp1b, lp1):.2e}  LoRA grad rel max "
              f"{max(rel(a, b) for a, b in zip(g1b, g1)):.2e}", flush=True)
    single.close()
    del single
    torch.cuda.empty_cache()
grp = P.ParGroup(hw, [f"cuda:{i}" for i in range(n)], master, 1.0, cfg=cfg, ckpt_every=K)
for w in grp.workers:
    M.warmup(w, 640)
segs = grp.segments(T)
print(f"T={T} k={K} n={n} segments {segs}", flush=True)
tn, lpn, gn = run(grp, f"group of {n}")
if not SKIP:
    e_lp = rel(lpn, lp1)
    e_g = max(rel(a, b) for a, b in zip(gn, g1))
    print(f"lp rel {e_lp:.2e}  LoRA grad rel max {e_g:.2e}  group time {tn:.1f}s vs {t1:.1f}s: speedup {t1 / tn:.2f}x, "
          f"efficiency {t1 / tn / len(segs):.2f}", flush=True)
    assert e_lp < 5e-3 and e_g < 5e-2, "mismatch"
tn2, _, gn2 = run(grp, f"group of {n} (2nd call)")
e_gg = max(rel(a, b) for a, b in zip(gn2, gn))
print(f"group call 1 vs call 2 (run-to-run noise of the same computation): LoRA grad rel max {e_gg:.2e}", flush=True)
assert e_gg < 1e-2
grp.close()
print("GPU PAR OK")
