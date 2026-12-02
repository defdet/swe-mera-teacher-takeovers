"""Worker.train_sample / train_tree on the real FP8 layers 0-3 (3 Gated DeltaNet + 1 gated attention), CPU fp32:
  1. a finite trunk: ok, fwd_finite, finite gradients
  2. a NaN loss, and a NaN logprob (final norm poisoned): ok=False, fwd_finite=False, NO backward ran (grads untouched)
  3. the next finite trunk on the same Worker reproduces test 1 exactly (no state leaked by the skipped backward)
The lm_head is a 4096-row slice (the head only needs the rows of the sampled tokens plus a vocab to normalise over).

    grpo/run.sh ffin none --mem 24g -- env Q38_DTYPE=float32 python3 grpo/tests/test_fwd_finite_cpu.py
"""
import math
import os
import sys

assert os.environ.get("Q38_DTYPE") == "float32", "set Q38_DTYPE=float32"
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import torch   # noqa: E402
from safetensors import safe_open   # noqa: E402
import q38model as M   # noqa: E402

torch.manual_seed(0)
torch.set_num_threads(int(os.environ.get("NT", "8")))
VS = 4096
T = 48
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
wk = M.Worker(hw, "cpu", master, 2.0, cfg=M.Cfg(gdn_seg=16, qblock=32, attn_chunk=16, mlp_chunk=16), ckpt_every=2)

ids = torch.randint(10, VS, (T,), generator=torch.Generator().manual_seed(3))
hidx = torch.arange(T - 1)
tgt = ids[1:]


def good_loss(lp, c0, c1, raw=None):
    return -lp.sum()


def nan_loss(lp, c0, c1, raw=None):
    return -lp.sum() * float("nan")


def grads():
    return [None if p.grad is None else p.grad.clone() for p in wk.params()]


def clear():
    for p in wk.params():
        p.grad = None


def run(fn):
    clear()
    ok, lp, loss = wk.train_tree(ids, None, hidx, tgt, fn, 4.0, None)
    return ok, lp, loss, grads()


ok, lp, loss, g1 = run(good_loss)
assert ok and wk.fwd_finite and math.isfinite(loss) and bool(torch.isfinite(lp).all())
assert all(x is not None and bool(torch.isfinite(x).all()) for x in g1) and any(float(x.abs().max()) > 0 for x in g1)
print("1 finite trunk ok: loss", round(loss, 3), "grad max", max(float(x.abs().max()) for x in g1))

ok, lp, loss, g2 = run(nan_loss)
assert not ok and not wk.fwd_finite and not math.isfinite(loss)
assert all(x is None for x in g2), "a non-finite forward must not run the backward"
print("2a NaN loss: ok=False fwd_finite=False, no gradients")

fn0 = wk.final_norm            # the Worker holds its own copy of the final norm
wk.final_norm = fn0 * float("nan")
ok, lp, loss, g2 = run(good_loss)
wk.final_norm = fn0
assert not ok and not wk.fwd_finite and not bool(torch.isfinite(lp).all())
assert all(x is None for x in g2)
print("2b NaN logprobs: ok=False fwd_finite=False, no gradients")

ok, lp, loss, g3 = run(good_loss)
assert ok and wk.fwd_finite
for a, b in zip(g1, g3):
    assert torch.equal(a, b), "the skipped backward leaked state into the next trunk"
print("3 next finite trunk reproduces test 1 exactly")
wk.close()
print("OK")
