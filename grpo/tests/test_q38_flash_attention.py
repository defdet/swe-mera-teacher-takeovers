"""Parity gate for the opt-in Blackwell path; run inside the training image.

    PYTHONPATH=grpo python grpo/tests/test_q38_flash_attention.py --device cuda
    PYTHONPATH=grpo python grpo/tests/test_q38_flash_attention.py --device cpu

CPU exercises chunking and accumulator semantics with a dense reference in
place of Flash; CUDA exercises the actual required Flash backend, without a
silent fallback. GPU validation is required before enabling it for training.
"""
import argparse
import math
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import torch
import q38_flash_attention as flash


def dense(q, k, v, scale):
    group = q.shape[1] // k.shape[1]
    k, v = k.repeat_interleave(group, 1), v.repeat_interleave(group, 1)
    scores = torch.einsum("qhd,khd->hqk", q.float(), k.float()) * scale
    i = torch.arange(len(q), device=q.device)[:, None] + len(k) - len(q)
    j = torch.arange(len(k), device=q.device)[None, :]
    p = scores.masked_fill(j > i, -torch.inf).softmax(-1)
    return torch.einsum("hqk,khd->qhd", p, v.float()).to(q.dtype)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--device", default="cuda", choices=("cpu", "cuda"))
    args = parser.parse_args()
    device = torch.device(args.device)
    if device.type == "cuda" and torch.cuda.get_device_capability(device)[0] != 12:
        raise RuntimeError("requires the assigned sm12x Blackwell GPU")
    if device.type == "cpu":
        flash._call = dense
    dtype = torch.float16 if device.type == "cuda" else torch.float32
    torch.manual_seed(8713)
    for tq, qoff, chunk in [(19, 0, 19), (19, 31, 7), (1, 31, 4), (33, 3, 8)]:
        q = torch.randn(tq, 24, 256, device=device, dtype=dtype)
        k = torch.randn(qoff + tq + 5, 4, 256, device=device, dtype=dtype)
        v = torch.randn_like(k)
        go = torch.randn_like(q)
        scale = 1 / math.sqrt(256)
        qr, kr, vr = [x.detach().float().requires_grad_() for x in (q, k, v)]
        expected = dense(qr, kr[:qoff + tq], vr[:qoff + tq], scale)
        grads = torch.autograd.grad(expected, (qr, kr, vr), go.float())
        out = flash.forward(q, k, v, chunk, qoff, scale)
        dq, dk, dv = flash.backward(q, k, v, go, chunk, qoff, scale)
        tol = 0.012 if device.type == "cuda" else 0.00003
        for name, actual, ref in zip(("out", "dq", "dk", "dv"), (out, dq, dk, dv), (expected, *grads)):
            torch.testing.assert_close(actual.float(), ref.float(), atol=tol, rtol=tol, msg=lambda m: f"{tq=} {qoff=} {name}: {m}")
        ak, av = torch.ones_like(dk), torch.ones_like(dv)
        _, ak_out, av_out = flash.backward(q, k, v, go, chunk, qoff, scale, (ak, av))
        torch.testing.assert_close(ak_out, dk + 1, atol=tol, rtol=tol)
        torch.testing.assert_close(av_out, dv + 1, atol=tol, rtol=tol)
        print(f"PASS {tq=} {qoff=} {chunk=}", flush=True)
    q = torch.randn(33, 24, 256, device=device, dtype=dtype)
    k = torch.randn(33, 4, 256, device=device, dtype=dtype)
    v, go = torch.randn_like(k), torch.randn_like(q)
    qr, kr, vr = [x.float().detach().requires_grad_() for x in (q, k, v)]
    expected = dense(qr, kr, vr, scale)
    grads = torch.autograd.grad(expected, (qr, kr, vr), go.float())
    out, leaves = flash.full_forward_graph(q, k, v, scale)
    actual_grads = torch.autograd.grad(out, leaves, go)
    for name, actual, ref in zip(("full_out", "full_dq", "full_dk", "full_dv"),
                                 (out, *actual_grads), (expected, *grads)):
        torch.testing.assert_close(actual.float(), ref.float(), atol=tol, rtol=tol, msg=lambda m: f"{name}: {m}")
    print("PASS full square forward and saved-state backward", flush=True)


if __name__ == "__main__":
    main()
