"""Per-block loss-scale retries (Worker.block_retry) on the real FP8 layers 0-3, CPU fp32 (powers of two are exact, so the
retried gradients must equal the undisturbed ones up to the fp32 summation order):
  1. enabled but nothing overflows: identical to the plain backward
  2. an overflow injected into a block while loss_scale x f > LIMIT: that block alone is redone at 1/4 (stats), the result
     equals the undisturbed gradient; 1, 2 and 3 retries, in the top block and in the lowest one
  3. LIMIT below min_loss_scale: the trunk fails (False), the failed block's partial LoRA grads are gone
  4. a non-finite gradient entering the first block (the head): False at once, no block ran
  5. LoRA grads already in .grad (an earlier trunk) are kept and added to
  6. a non-finite LoRA gradient with a finite g is caught too (the LoRA-only overflow path)

    grpo/run.sh blk none --mem 24g -- env Q38_DTYPE=float32 NT=4 python3 grpo/tests/test_block_retry_cpu.py
KS=1,2 restricts the checkpoint intervals (each takes a while on a busy CPU; they are independent).
"""
import os
import sys

assert os.environ.get("Q38_DTYPE") == "float32", "set Q38_DTYPE=float32"
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import torch   # noqa: E402
from safetensors import safe_open   # noqa: E402
import q38model as M   # noqa: E402

torch.manual_seed(0)
torch.set_num_threads(int(os.environ.get("NT", "4")))
T, VS = 160, 4096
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
hidx = torch.arange(2, T - 1, 3)
tgt = ids[hidx + 1]
wgt = torch.randn(len(hidx), generator=torch.Generator().manual_seed(4))
S = 64.0


def loss_fn(lp, c0, c1, raw=None):
    return -(lp * wgt[c0:c1]).sum()


def mk(k, retry):
    wk = M.Worker(hw, "cpu", master, 2.0, cfg=M.Cfg(gdn_seg=32, qblock=64, attn_chunk=64, mlp_chunk=48), ckpt_every=k)
    wk.block_retry = retry
    return wk


def clear(wk):
    for p in wk.params():
        p.grad = None


def grads(wk):
    return [None if p.grad is None else p.grad.clone() for p in wk.params()]


def rel(a, b):
    return ((a.double() - b.double()).norm() / b.double().norm().clamp_min(1e-30)).item()


def maxrel(ga, gb):
    return max(rel(a, b) for a, b in zip(ga, gb))


def inject(wk, bad_layers, limit, kind="g"):
    """After layer i real backward, poison it while the effective scale loss_scale x f exceeds limit."""
    orig = wk._layer

    def layer(i, nxt):
        L = orig(i, nxt)
        if i not in bad_layers:
            return L
        ob, om = L.backward, L.mlp_only_backward

        def poison(G):
            if wk._loss_scale * wk._cur_f > limit:
                if kind == "g":
                    G[0, 0] = float("inf")
                    L._chk(G[:8])
                else:                                   # a LoRA gradient only: g stays finite
                    for p in wk.lora[i]["down_proj"]:
                        p.grad = (p.grad if p.grad is not None else torch.zeros_like(p)) * float("inf")

        def bwd(src, G, rope, bnd=None):
            ob(src, G, rope, bnd)
            poison(G)

        def mlp_only(src, G, rope):
            om(src, G, rope)
            poison(G)
        L.backward, L.mlp_only_backward = bwd, mlp_only
        return L
    wk._layer = layer


fails = []
ref = {}
KS = [int(x) for x in os.environ.get("KS", "1,2,4").split(",")]
for k in KS:
    wk = mk(k, False)
    clear(wk)
    ok, lp, loss = wk.train_tree(ids, None, hidx, tgt, loss_fn, S, None)
    assert ok
    ref[k] = (lp.clone(), grads(wk))
    wk.close()


def check(name, cond):
    print(("ok   " if cond else "FAIL ") + name, flush=True)
    if not cond:
        fails.append(name)


for k in KS:
    # 1. nothing overflows
    wk = mk(k, True)
    wk.min_loss_scale = S / 4 ** 7
    clear(wk)
    ok, lp, loss = wk.train_tree(ids, None, hidx, tgt, loss_fn, S, None)
    check(f"k={k} no overflow: ok, no retries, grads equal ({maxrel(grads(wk), ref[k][1]):.1e})",
          ok and wk.block_stats["retries"] == 0 and maxrel(grads(wk), ref[k][1]) < 1e-6)
    # 2. injected overflows: top block (layer 3) and the lowest (layer 0), 1..3 retries
    for bad, lim, want in (([3], S / 2, 1), ([3], S / 8, 2), ([3], S / 32, 3), ([0], S / 4, 1), ([0, 3], S / 16, 2)):
        wk2 = mk(k, True)
        wk2.min_loss_scale = S / 4 ** 7
        inject(wk2, set(bad), lim)
        clear(wk2)
        ok, lp, loss = wk2.train_tree(ids, None, hidx, tgt, loss_fn, S, None)
        st = wk2.block_stats
        e = maxrel(grads(wk2), ref[k][1]) if ok else float("nan")
        check(f"k={k} overflow in layers {bad} above scale {lim:g}: ok={ok} retries {st['retries']} (want >= {want}) "
              f"min_factor {st['min_factor']:g} blocks {st['blocks']} grad rel {e:.1e}",
              ok and st["retries"] >= want and e < 1e-6 and rel(lp, ref[k][0]) < 1e-6)
        wk2.close()
    # 3. below the floor
    wk3 = mk(k, True)
    wk3.min_loss_scale = S / 4
    inject(wk3, {3}, S / 64)
    clear(wk3)
    ok, lp, loss = wk3.train_tree(ids, None, hidx, tgt, loss_fn, S, None)
    nz = [p for p in wk3.params() if p.grad is not None]
    ok_fin = all(bool(torch.isfinite(p.grad).all()) for p in nz)
    check(f"k={k} floor reached: ok={ok} (want False), retries {wk3.block_stats['retries']}, grads finite {ok_fin}",
          not ok and wk3.block_stats["retries"] == 1 and ok_fin)
    wk3.close()
    # 5. grads from an earlier trunk are kept
    wk5 = mk(k, True)
    wk5.min_loss_scale = S / 4 ** 7
    inject(wk5, {2}, S / 2)
    clear(wk5)
    ok1, _, _ = wk5.train_tree(ids, None, hidx, tgt, loss_fn, S, None)
    ok2, _, _ = wk5.train_tree(ids, None, hidx, tgt, loss_fn, S, None)
    e = max(rel(a, b * 2) for a, b in zip(grads(wk5), ref[k][1]))
    check(f"k={k} two trunks accumulate (second one retried): ok {ok1} {ok2} grad rel vs 2x ref {e:.1e}",
          ok1 and ok2 and e < 1e-6)
    wk5.close()
    # 6. LoRA-only overflow
    wk6 = mk(k, True)
    wk6.min_loss_scale = S / 4 ** 7
    inject(wk6, {3}, S / 2, kind="lora")
    clear(wk6)
    ok, lp, loss = wk6.train_tree(ids, None, hidx, tgt, loss_fn, S, None)
    e = maxrel(grads(wk6), ref[k][1]) if ok else float("nan")
    check(f"k={k} non-finite LoRA grad only: ok={ok} retries {wk6.block_stats['retries']} grad rel {e:.1e}",
          ok and wk6.block_stats["retries"] == 1 and e < 1e-6)
    wk6.close()
    wk.close()

# 4. the head gradient is already non-finite
wk = mk(2, True)
wk.min_loss_scale = S / 4 ** 7


h, saved, rope = wk.forward(ids, keep=True)
g = torch.zeros_like(h)
check("_g_finite: finite stream", wk._g_finite(g))
g[3, 5] = float("inf")
check("_g_finite: inf in the stream", not wk._g_finite(g))
wk._loss_scale = S
clear(wk)
ok = wk.backward(saved, rope, [g])
check(f"non-finite gradient entering the first block: ok={ok} (want False), retries {wk.block_stats['retries']} "
      f"blocks run {len(wk.block_stats['blocks'])}",
      not ok and wk.block_stats["retries"] == 0 and not wk.block_stats["blocks"]
      and all(p.grad is None for p in wk.params()))
wk.release_host()
wk.close()
print("BLOCK RETRY FAIL" if fails else "BLOCK RETRY OK", fails)
sys.exit(1 if fails else 0)
