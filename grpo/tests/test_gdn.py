"""G2a: fla chunk_gated_delta_rule forward+backward on this GPU (Turing sm_75, fp16 inputs) vs the fp32 torch reference
(q38model.torch_gdn), at the shapes of the Qwen3.8 GDN layer (16 q/k heads, 48 v heads, head dim 128), inputs drawn
like the real ones (silu-ed conv outputs, g = -exp(A_log) softplus(a + dt_bias), beta = sigmoid(b), fp32 state).
  1. one call over S tokens: o, final state, and the gradients of q, k, v, g, beta, initial state
  2. the same sequence in segments with the state carried forward and its gradient carried backward (what
     GdnLayer.forward/backward do): equals the one-call fla and the fp32 reference
  3. time per 8192-token segment, forward and forward+backward
    python3 grpo/tests/test_gdn.py [S=4096] [seg=1024]            (GPU, default image env)"""
import os
import sys
import time

import torch
import torch.nn.functional as F

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import q38model as M

dev = torch.device("cuda:0")
S = int(sys.argv[1]) if len(sys.argv) > 1 else 4096
SEG = int(sys.argv[2]) if len(sys.argv) > 2 else 1024
NK, NV, D = 16, 48, 128
print(torch.cuda.get_device_name(dev), torch.cuda.get_device_capability(dev), "S", S, "seg", SEG, flush=True)


def make(S, seed):
    g = torch.Generator(device="cpu").manual_seed(seed)

    def r(*s):
        return torch.randn(*s, generator=g)
    conv = r(S, 2 * NK * D + NV * D)
    act = F.silu(conv * 1.5)                                   # post-conv activations, O(1)
    kd = NK * D
    q = act[:, :kd].reshape(1, S, NK, D)
    k = act[:, kd:2 * kd].reshape(1, S, NK, D)
    v = act[:, 2 * kd:].reshape(1, S, NV, D)
    A_log = torch.log(torch.empty(NV).uniform_(0.5, 16, generator=g))
    dt_bias = torch.empty(NV).uniform_(-2, 1, generator=g)
    a = r(S, NV)
    b = r(S, NV) * 2
    gg = (-A_log.exp() * F.softplus(a + dt_bias)).unsqueeze(0)
    beta = torch.sigmoid(b).unsqueeze(0)
    # q, k, v reach the kernel in fp16 (the activation dtype); g and beta stay fp32 as in GdnLayer._seg
    return [x.to(dev).half() if i < 3 else x.to(dev) for i, x in enumerate((q, k, v, gg, beta))]


def cos(a, b):
    a, b = a.double().flatten(), b.double().flatten()
    return (a @ b / (a.norm() * b.norm()).clamp_min(1e-30)).item()


def rel(a, b):
    return ((a.double() - b.double()).norm() / b.double().norm().clamp_min(1e-30)).item()


def run(fn, inputs, S0, do, dS1):
    xs = [x.clone().requires_grad_() for x in inputs]
    s0 = None if S0 is None else S0.clone().requires_grad_()
    o, S1 = fn(*xs, s0)
    torch.autograd.backward([o, S1], [do, dS1])
    return o.detach(), S1.detach(), [x.grad for x in xs], None if s0 is None else s0.grad


q, k, v, g, beta = make(S, 0)
gen = torch.Generator().manual_seed(1)
S0 = (torch.randn(NV, D, D, generator=gen) * 0.05).to(dev)
do = (torch.randn(1, S, NV, D, generator=gen) * 0.1).to(dev)
dS1 = (torch.randn(NV, D, D, generator=gen) * 0.01).to(dev)

# fp32 reference on the GPU (torch chunked implementation, no fla)
ref_fn = lambda q_, k_, v_, g_, b_, s0: M.gdn_core(q_, k_, v_, g_, b_, s0, "torch")
fla_fn = lambda q_, k_, v_, g_, b_, s0: M.gdn_core(q_, k_, v_, g_, b_, s0, "fla")
qf, kf, vf = q.float(), k.float(), v.float()
ro, rS1, rgrads, rdS0 = run(ref_fn, [qf, kf, vf, g, beta], S0, do.float(), dS1)

names = ["q", "k", "v", "g", "beta"]
fail = []


def report(tag, o, S1, grads, dS0, ro, rS1, rgrads, rdS0, tol_cos=0.99):
    print(f"-- {tag}")
    items = [("o", o, ro), ("S1", S1, rS1)] + [(n, a, b) for n, a, b in zip(names, grads, rgrads)] + [("dS0", dS0, rdS0)]
    for n, a, b in items:
        c, e = cos(a, b), rel(a, b)
        fin = bool(torch.isfinite(a).all())
        print(f"   {n:5s} cos {c:.6f}  rel err {e:.2e}  finite {fin}")
        if not fin or c < tol_cos:
            fail.append((tag, n, c))


def check(be):
    global fla_fn
    fla_fn = lambda q_, k_, v_, g_, b_, s0: M.gdn_core(q_, k_, v_, g_, b_, s0, be)
    try:
        fo, fS1, fgrads, fdS0 = run(fla_fn, [q, k, v, g, beta], S0, do, dS1)
    except Exception as ex:
        import traceback
        traceback.print_exc()
        print(f"FLA ({be}) FAILED on this GPU:", repr(ex)[:300])
        sys.exit(2)
    report(f"{be}, one call, vs fp32 torch (fed the same fp16-rounded q,k,v)", fo, fS1, fgrads, fdS0, ro, rS1, rgrads, rdS0)

    # --- segmented, state carried (GdnLayer.forward / backward)
    segs = [(s, min(S, s + SEG)) for s in range(0, S, SEG)]
    with torch.no_grad():
        Sstate, bnd, o_seg = S0, {}, []
        for i, (s, e) in enumerate(segs):
            if i:
                bnd[i] = Sstate
            o_, Sstate = M.gdn_core(q[:, s:e], k[:, s:e], v[:, s:e], g[:, s:e], beta[:, s:e], Sstate, be)
            o_seg.append(o_)
        o_seg = torch.cat(o_seg, 1)
        S1_seg = Sstate
    gq = torch.zeros_like(q)
    gk, gv, gg_, gb = (torch.zeros_like(x) for x in (k, v, g, beta))
    dS = dS1
    for i in range(len(segs) - 1, -1, -1):
        s, e = segs[i]
        xs = [x[:, s:e].clone().requires_grad_() for x in (q, k, v, g, beta)]
        s0 = (S0 if i == 0 else bnd[i]).clone().requires_grad_()
        o_, S1_ = M.gdn_core(*xs, s0, be)
        torch.autograd.backward([o_, S1_], [do[:, s:e], dS])
        for tgt, x in zip((gq, gk, gv, gg_, gb), xs):
            tgt[:, s:e] = x.grad
        dS = s0.grad
    report(f"{be}, {len(segs)} segments with state carry, vs fp32 torch", o_seg, S1_seg, [gq, gk, gv, gg_, gb], dS,
           ro, rS1, rgrads, rdS0)
    print("   segmented vs one-call: o rel", f"{rel(o_seg, fo):.2e}", "grads rel",
          [f"{rel(a, b):.1e}" for a, b in zip([gq, gk, gv, gg_, gb], fgrads)], "dS0", f"{rel(dS, fdS0):.1e}")

    # --- timing at the production segment size
    Sg = 8192
    q8, k8, v8, g8, b8 = make(Sg, 3)
    S08 = torch.zeros(NV, D, D, device=dev)
    for _ in range(2):
        with torch.no_grad():
            M.gdn_core(q8, k8, v8, g8, b8, S08, be)
    torch.cuda.synchronize()
    t0 = time.time()
    for _ in range(5):
        with torch.no_grad():
            M.gdn_core(q8, k8, v8, g8, b8, S08, be)
    torch.cuda.synchronize()
    tf = (time.time() - t0) / 5

    def fb():
        xs = [x.detach().clone().requires_grad_() for x in (q8, k8, v8, g8, b8)]
        s0 = S08.clone().requires_grad_()
        o_, S1_ = M.gdn_core(*xs, s0, be)
        torch.autograd.backward([o_, S1_], [torch.randn_like(o_) * 0.1, torch.randn_like(S1_) * 0.01])
    fb()
    torch.cuda.synchronize()
    torch.cuda.reset_peak_memory_stats(dev)
    base = torch.cuda.memory_allocated(dev)
    t0 = time.time()
    for _ in range(3):
        fb()
    torch.cuda.synchronize()
    tb = (time.time() - t0) / 3
    print(f"{be}: 8192-token segment: forward {tf * 1e3:.0f} ms, forward+backward {tb * 1e3:.0f} ms; peak above "
          f"baseline {(torch.cuda.max_memory_allocated(dev) - base) / 2 ** 30:.2f} GiB")


for be in ("fla16", "fla32"):
    check(be)
print("GDN G2a FAILED:" if fail else "GDN G2a OK", fail)
sys.exit(1 if fail else 0)
