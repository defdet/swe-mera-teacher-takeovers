"""ParGroup (token parallelism, CPU threads) vs the single Worker on the real FP8 layers 0-3 (3 Gated DeltaNet + 1 gated
attention), fp32:
  * logprobs, loss and every LoRA gradient equal for n = 2, 3, 4 members, ckpt_every 1/2/4, tiny gdn_seg / qblock grids
    (so the GDN state chain and the attention dK/dV chain cross segment boundaries many times)
  * trunk_logprobs equal; two calls in a row on one group (no state left behind)
  * an exception in one member (a raised error) propagates and nothing hangs
  * the segment cut is on the sub-segment grid and balanced

    grpo/run.sh par none --mem 40g -- env Q38_DTYPE=float32 NT=4 python3 grpo/tests/test_par_cpu.py [T]
"""
import os
import sys
import time

assert os.environ.get("Q38_DTYPE") == "float32", "set Q38_DTYPE=float32"
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import torch   # noqa: E402
from safetensors import safe_open   # noqa: E402
import q38model as M   # noqa: E402
import q38par as P   # noqa: E402

torch.manual_seed(0)
torch.set_num_threads(int(os.environ.get("NT", "4")))
T = int(sys.argv[1]) if len(sys.argv) > 1 else 448
VS = 4096
d = M.resolve_model_dir()
hw = M.HostWeights(d, layers=[0, 1, 2, 3], pin=False, head=False)
fo = safe_open(os.path.join(d, "outside.safetensors"), framework="pt", device="cpu")
hw.embed = fo.get_slice(f"{M.PFX}embed_tokens.weight")[:VS].float()
hw.lm_head = hw.embed.clone()
master = M.init_lora(hw, 8, M.MLP_MODULES, seed=1)
gen = torch.Generator().manual_seed(2)
for i in master:
    for n in master[i]:
        master[i][n][1].copy_(torch.randn(master[i][n][1].shape, generator=gen) * 0.02)

ids = torch.randint(10, VS, (T,), generator=torch.Generator().manual_seed(3))
hidx = torch.cat([torch.arange(5, T - 1, 3), torch.tensor([T - 2])])      # a sparse set of loss rows, last row included
tgt = ids[hidx + 1]
wgt = torch.randn(len(hidx), generator=torch.Generator().manual_seed(4))


def loss_fn(lp, c0, c1, raw=None):
    return -(lp * wgt[c0:c1]).sum()


def cfg(seg, qb):
    return M.Cfg(gdn_seg=seg, qblock=qb, attn_chunk=128, mlp_chunk=96)


def rel(a, b):
    return ((a.double() - b.double()).norm() / b.double().norm().clamp_min(1e-30)).item()


def grads(obj):
    return [p.grad.clone() for p in obj.params()]


def clear(obj):
    for p in obj.params():
        p.grad = None


ref_cache = {}


def reference(seg, qb, k):
    if (seg, qb, k) not in ref_cache:
        wk = M.Worker(hw, "cpu", master, 2.0, cfg=cfg(seg, qb), ckpt_every=k)
        clear(wk)
        ok, lp, loss = wk.train_tree(ids, None, hidx, tgt, loss_fn, 4.0, None)
        assert ok
        ref_cache[(seg, qb, k)] = (lp, loss, grads(wk))
        lp2, _ = wk.trunk_logprobs(ids, hidx, tgt)
        ref_cache[(seg, qb, k, "lp")] = lp2
    return ref_cache[(seg, qb, k)]


fail = []
CONFIGS = [(2, 64, 64, 1, None), (3, 64, 64, 2, None), (4, 64, 64, 4, None), (3, 128, 64, 2, None),
           (2, 64, 128, 1, None), (4, 32, 32, 2, None), (3, 64, 64, 2, 16), (4, 64, 128, 1, 16)]
ONLY = os.environ.get("PAR_ONLY")        # e.g. PAR_ONLY=6,7: just those configs (the cuts that are off the sub-segment grid)
for ci, (n, seg, qb, k, al) in enumerate(CONFIGS):
    if ONLY and str(ci) not in ONLY.split(","):
        continue
    rlp, rloss, rg = reference(seg, qb, k)
    grp = P.ParGroup(hw, ["cpu"] * n, master, 2.0, cfg=cfg(seg, qb), ckpt_every=k, align=al)
    segs = grp.segments(T)
    A = al or P._lcm(seg, qb)
    assert all(s % A == 0 for s, _ in segs) and segs[0][0] == 0 and segs[-1][1] == T
    assert all(segs[i][1] == segs[i + 1][0] for i in range(len(segs) - 1))
    for rep in range(2):                                           # the second call reuses the buffers / state
        clear(grp)
        t0 = time.time()
        ok, lp, loss = grp.train_tree(ids, None, hidx, tgt, loss_fn, 4.0, None)
        dt = time.time() - t0
        g = grads(grp)
        e_lp = rel(lp, rlp)
        e_g = max(rel(a, b) for a, b in zip(g, rg))
        e_loss = abs(loss - rloss) / max(abs(rloss), 1e-9)
        print(f"n={n} segs={len(segs)} {segs} gdn_seg={seg} qblock={qb} k={k} align={al} rep={rep}: ok={ok} lp rel {e_lp:.1e} "
              f"loss rel {e_loss:.1e} LoRA grad rel max {e_g:.1e} ({dt:.1f}s)", flush=True)
        if not ok or e_lp > 1e-5 or e_g > 2e-4 or e_loss > 1e-5:
            fail.append((n, seg, qb, k, al, rep))
    lp2, _ = grp.trunk_logprobs(ids, hidx, tgt)
    e2 = rel(lp2, ref_cache[(seg, qb, k, "lp")])
    print(f"   trunk_logprobs rel {e2:.1e}", flush=True)
    if e2 > 1e-5:
        fail.append((n, seg, qb, k, al, "trunk_logprobs"))
    grp.close()

# balanced cut: with the quadratic cost the later segments are shorter
grp = P.ParGroup(hw, ["cpu"] * 4, master, 2.0, cfg=cfg(8192, 16384), ckpt_every=1, align=1024)
big = grp.segments(200000)
lens = [e - s for s, e in big]
print("segments for 200000 tokens:", big)
assert len(big) == 4 and lens[0] > lens[1] > lens[2] > lens[3]
costs = [P.COST_A * (e - s) + P.COST_B * (e * e - s * s) for s, e in big]
assert max(costs) / min(costs) < 1.03, costs
assert len(grp.segments(100)) == 2 or len(grp.segments(100)) == 1      # tiny trunks: fewer segments, no empty ones
assert all(e > s for s, e in grp.segments(100))

# an error in one member propagates, nothing hangs
grp = P.ParGroup(hw, ["cpu"] * 3, master, 2.0, cfg=cfg(64, 64), ckpt_every=2, align=64)     # 3 segments at T=448
assert len(grp.segments(T)) == 3
orig = grp.workers[1]._layer


def boom(i, nxt):
    if i == 2:
        raise RuntimeError("injected failure in member 1")
    return orig(i, nxt)


grp.workers[1]._layer = boom
t0 = time.time()
try:
    grp.train_tree(ids, None, hidx, tgt, loss_fn, 4.0, None)
    raise SystemExit("the injected failure was swallowed")
except RuntimeError as e:
    assert "injected failure" in str(e), e
print(f"member failure propagated in {time.time() - t0:.1f}s, no hang")
grp.workers[1]._layer = orig
clear(grp)
rlp, rloss, rg = reference(64, 64, 2)
ok, lp, loss = grp.train_tree(ids, None, hidx, tgt, loss_fn, 4.0, None)       # and the group still works afterwards
assert ok and max(rel(a, b) for a, b in zip(grads(grp), rg)) < 2e-4
print("group usable after a failed call")
print("PARITY FAIL" if fail else "PAR OK", fail)
sys.exit(1 if fail else 0)
