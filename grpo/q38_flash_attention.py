"""Bounded-query Flash SDPA for Qwen's causal GQA on Blackwell.

Each call has a query block at absolute offset qoff and keys from position 0.
The lower-right causal bias avoids allocating a [query, key] mask. Restricting
each invocation to one KV group and a bounded query block limits workspace.
PyTorch must provide Flash SDPA with lower-right causal bias and GQA backward;
we deliberately fail if it cannot, rather than silently using quadratic math.
"""
import torch
import torch.nn.functional as F
from torch.nn.attention import SDPBackend, sdpa_kernel
from torch.nn.attention.bias import causal_lower_right


def _validate(q, k, v, chunk, qoff):
    if q.ndim != 3 or k.ndim != 3 or v.shape != k.shape:
        raise ValueError("expected q [T,H,D], k/v [S,Hkv,D]")
    if q.shape[-1] != k.shape[-1] or q.shape[1] % k.shape[1]:
        raise ValueError("incompatible GQA head dimensions")
    if chunk <= 0 or qoff < 0 or qoff + len(q) > len(k):
        raise ValueError("invalid chunk, query offset, or key length")


def _pieces(q, k, chunk, qoff):
    rep = q.shape[1] // k.shape[1]
    for s in range(0, len(q), chunk):
        e = min(s + chunk, len(q))
        for g in range(k.shape[1]):
            yield s, e, g * rep, (g + 1) * rep, g, qoff + e


def _call(q, k, v, scale):
    # The final query is aligned with the final key, i.e. absolute causal
    # positions even when this is a later chunk of a long trajectory.
    qp, kp, vp = (x.transpose(0, 1).unsqueeze(0) for x in (q, k, v))
    # CausalBias's dispatcher may otherwise materialize the entire mask before
    # SDPA notices that its math backend is disabled. Check eligibility first.
    params = torch.backends.cuda.SDPAParams(qp, kp, vp, None, 0.0, False, True)
    if not torch.backends.cuda.can_use_flash_attention(params):
        raise RuntimeError("Flash SDPA cannot handle this GQA shape/dtype on this device")
    with sdpa_kernel(SDPBackend.FLASH_ATTENTION):
        o = F.scaled_dot_product_attention(
            qp, kp, vp, attn_mask=causal_lower_right(len(q), len(k)),
            dropout_p=0.0, scale=scale, enable_gqa=True)
    return o.squeeze(0).transpose(0, 1)


def forward(q, k, v, chunk, qoff, scale):
    _validate(q, k, v, chunk, qoff)
    out = torch.empty_like(q)
    for s, e, h0, h1, g, ke in _pieces(q, k, chunk, qoff):
        out[s:e, h0:h1] = _call(q[s:e, h0:h1], k[:ke, g:g+1], v[:ke, g:g+1], scale)
    return out


def full_forward_graph(q, k, v, scale):
    """Build a single square Flash autograd graph, saving native O/LSE for backward.

    The caller owns the returned leaves and output until backward. No K/V
    repetition or dense mask is constructed. Fail closed on unsupported Flash.
    """
    _validate(q, k, v, len(q), 0)
    if len(q) != len(k):
        raise ValueError("full Flash path requires square causal attention")
    with torch.enable_grad():
        leaves = tuple(x.detach().requires_grad_() for x in (q, k, v))
        out = _call(*leaves, scale)
    return out, leaves


def backward(q, k, v, go, chunk, qoff, scale, acc=None):
    _validate(q, k, v, chunk, qoff)
    if go.shape != q.shape:
        raise ValueError("upstream gradient shape differs from query")
    dq = torch.zeros_like(q)
    if acc is None:
        dk = torch.zeros_like(k, dtype=torch.float32)
        dv = torch.zeros_like(v, dtype=torch.float32)
    else:
        dk, dv = acc
        if dk.dtype != torch.float32 or dv.dtype != torch.float32 or dk.shape[0] < len(k) or dv.shape[0] < len(v):
            raise ValueError("invalid fp32 K/V accumulators")
    with torch.enable_grad():
        for s, e, h0, h1, g, ke in _pieces(q, k, chunk, qoff):
            qp = q[s:e, h0:h1].detach().requires_grad_()
            kp = k[:ke, g:g+1].detach().requires_grad_()
            vp = v[:ke, g:g+1].detach().requires_grad_()
            o = _call(qp, kp, vp, scale)
            dqp, dkp, dvp = torch.autograd.grad(o, (qp, kp, vp), go[s:e, h0:h1])
            dq[s:e, h0:h1].copy_(dqp)
            dk[:ke, g:g+1].add_(dkp)
            dv[:ke, g:g+1].add_(dvp)
    return dq, dk, dv
