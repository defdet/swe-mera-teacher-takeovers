"""Diagnostic (not shipped): which backward kernel is run-to-run nondeterministic? Attention (mem-efficient SDPA) vs GDN (fla)."""
import os
import sys
import torch
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import q38model as M   # noqa: E402

dev = "cuda:0"
H = M.H
T = int(sys.argv[1]) if len(sys.argv) > 1 else 4096
g = torch.Generator(device=dev).manual_seed(0)


def r(*s, dt=H):
    return torch.randn(*s, generator=g, device=dev, dtype=torch.float32).to(dt)


def rel(a, b):
    return ((a.double() - b.double()).norm() / b.double().norm().clamp_min(1e-30)).item()


# attention: AttnCore backward, 24 q heads, 4 kv heads, d 256
q = r(T, 24, 256).requires_grad_()
k = r(T, 4, 256)
v = r(T, 4, 256)
go = r(T, 24, 256)
outs = []
for i in range(3):
    dk = torch.zeros(T, 4, 256, device=dev); dv = torch.zeros(T, 4, 256, device=dev)
    qq = q.detach().clone().requires_grad_()
    o = M.AttnCore.apply(qq, k, v, 1024, 0, 256 ** -0.5, (dk, dv))
    o.backward(go)
    outs.append((qq.grad.clone(), dk.clone(), dv.clone()))
print("attention bwd run-to-run rel: dq %.2e dk %.2e dv %.2e" % tuple(rel(a, b) for a, b in zip(outs[1], outs[0])), flush=True)

# GDN fla backward
for backend in ("fla", "fla32"):
    res = []
    for i in range(3):
        qg = torch.nn.functional.normalize(r(1, T, 16, 128, dt=torch.float32), dim=-1).to(H).requires_grad_()
        gen = torch.Generator(device=dev).manual_seed(5)
        kg = r(1, T, 16, 128).requires_grad_(); vg = r(1, T, 48, 128).requires_grad_()
        gg = (-torch.rand(1, T, 48, generator=gen, device=dev)).requires_grad_()
        bb = torch.rand(1, T, 48, generator=gen, device=dev).requires_grad_()
        # identical inputs each iteration
        torch.manual_seed(0)
        gq = torch.Generator(device=dev).manual_seed(11)
        qg = (torch.randn(1, T, 16, 128, generator=gq, device=dev)).to(H).requires_grad_()
        kg = (torch.randn(1, T, 16, 128, generator=gq, device=dev)).to(H).requires_grad_()
        vg = (torch.randn(1, T, 48, 128, generator=gq, device=dev)).to(H).requires_grad_()
        gg = (-torch.rand(1, T, 48, generator=gq, device=dev)).requires_grad_()
        bb = torch.rand(1, T, 48, generator=gq, device=dev).requires_grad_()
        gog = torch.randn(1, T, 48, 128, generator=gq, device=dev).to(H)
        o, S1 = M.gdn_core(qg, kg, vg, gg, bb, None, backend)
        gr = torch.autograd.grad(o, [qg, kg, vg, gg, bb], gog)
        res.append([x.clone() for x in gr])
    print(f"gdn {backend} bwd run-to-run rel (q,k,v,g,beta):", " ".join("%.2e" % rel(a, b) for a, b in zip(res[1], res[0])), flush=True)
