"""Qwen3.8-27B-FP8 (text stack) for LoRA policy-gradient training on 11 GB Turing GPUs (2080 Ti).

Plain PyTorch + two Triton pieces (the FP8 block dequant here, and upstream flash-linear-attention's
chunk_gated_delta_rule forward+backward for the 48 Gated DeltaNet layers). No HF modeling code, no peft.
Ported from the Gemma 4 trainer (coding_gemma/hosts/grpo/g4model.py); the design notes are in
docs/grpo-port-plan.md section 4.

Architecture (config.json text_config): 64 layers = 16 x (3 Gated DeltaNet + 1 gated full attention), hidden
5120, SwiGLU MLP 17408, untied embed / lm_head (vocab 248320), zero-centred RMSNorm ((1+w), fp32 inside).
  GDN layer:  x = rms(h); qkv = in_proj_qkv(x); z = in_proj_z(x); b, a = in_proj_b/a(x); causal depthwise conv
              (k=4) + SiLU on qkv; split q,k (16 heads x 128) / v (48 heads x 128); l2norm q,k; beta = sigmoid(b);
              g = -exp(A_log) softplus(a + dt_bias) (fp32); delta-rule recurrence (state [48,128,128] fp32);
              gated RMSNorm (plain w) * silu(z); out_proj.
  Attention:  q_proj -> per head [q (256) | gate (256)]; q/k RMSNorm over the head dim; RoPE on the first 64 dims
              (theta 1e7); GQA 24/4, causal, scale 256^-0.5; output * sigmoid(gate); o_proj.

Weights stay FP8 e4m3 (uint8 bit patterns) with 128x128 block scales in pinned host RAM (`HostWeights`, one flat
buffer per layer) and are streamed one layer at a time to each GPU (`Worker`, one-layer prefetch on a side
stream). Every linear dequantizes on the fly forward and backward (w = fp8 -> fp16 * scale, rounded once: the same
value vLLM's Marlin W8A16 path uses on Turing); nothing dequantized is kept.

Training memory: the residual stream and its gradient are HOST tensors [T, D] (page-locked on CUDA) that every layer
walks in row chunks, so the device holds O(chunk) activations whatever the trunk length (the only O(T) device
tensors are one attention layer's K/V, 4 KB/token, and their fp32 gradients, 8 KB/token). Manual layer-wise
checkpointing: forward saves every k-th layer input in a host arena; backward recomputes a block of k layers at a
time into a host scratch ([k-1, T, D]) and back-props layer by layer. Attention layers run q -> attention -> o_proj
per query block; GDN layers run in token segments (`Cfg.gdn_seg`) with the recurrent state and the conv left context
carried forward and their gradients carried backward. Host bytes per token: (1 + ceil(64/k) + k - 1) x 10 KB
(Worker.host_bytes), plus the recorded GDN boundary states.

Numerics: fp16 matmuls (fp32 accumulate), norms / gates / recurrent state in fp32, residual stream fp16.
Q38_DTYPE=float32 runs everything in fp32 on the CPU (reference / debug mode; the GDN recurrence then uses the torch
chunked implementation instead of fla).
LoRA (MLP gate/up/down only): y = W x + (B (A x)) * alpha/r, fp32 master A/B, fp16 compute, B zero-init.
"""
import contextlib
import glob
import json
import math
import os
import threading
import time

import torch
import torch.nn.functional as F
from torch.nn.attention import SDPBackend, sdpa_kernel

try:
    import triton
    import triton.language as tl
except Exception:  # CPU-only test environments without triton
    triton = tl = None


def _serialize_autotune():
    """Triton's Autotuner keeps per-call state on the (shared) kernel object: self.nargs is set at the start of run()
    and None-d at its end, next to self.cache / best_config. Two GPU threads inside the same autotuned kernel race on
    it ("TypeError: 'NoneType' object is not a mapping" in a first-time autotune: worker, 2026-10-31, a trunk length whose
    fla autotune key was not yet in that host's Triton cache; warmup() only covers its own T). One process-wide
    re-entrant lock around every Autotuner.run (launches are serial under the GIL anyway; only a first-time autotune
    holds the other threads, for as long as it benchmarks). Idempotent."""
    if triton is None:
        return
    lock = threading.RLock()

    def wrap(cls):
        orig = cls.run
        if getattr(orig, "_swemera_locked", False):
            return

        def run(self, *a, **k):
            with lock:
                return orig(self, *a, **k)
        run._swemera_locked = True
        run._swemera_autotune_lock = lock
        run.__wrapped__ = orig      # tests/test_autotune_race.py un-patches with this
        cls.run = run
    from triton.runtime.autotuner import Autotuner
    wrap(Autotuner)
    try:
        from fla.ops.utils.cache import CachedAutotuner   # fla's subclass also touches self.cache before super().run
        wrap(CachedAutotuner)
    except Exception:
        pass


_serialize_autotune()
if triton is not None and os.environ.get("Q38_CANONICAL_FLA") == "1":
    from triton.runtime.autotuner import Autotuner
    from q38_autotune import install as install_canonical_fla
    install_canonical_fla(Autotuner)

H = getattr(torch, os.environ.get("Q38_DTYPE", "float16"))      # activation dtype; float32 = reference mode
R = getattr(torch, os.environ.get("Q38_RESID", os.environ.get("Q38_DTYPE", "float16")))  # residual stream dtype
F16 = torch.float16
PFX = "model.language_model."
MLP_MODULES = ("gate_proj", "up_proj", "down_proj")
BLOCK = 128                                                      # FP8 scale block (128 x 128)
WROUND = os.environ.get("Q38_WROUND", "") == "1"                # fp32 reference mode with fp16-rounded weights
ATTN_FP32 = os.environ.get("Q38_ATTN_FP32", "")                # "", "bwd" or "all": attention in fp32 (diagnostic)
GDN_FP32 = os.environ.get("Q38_GDN_FP32", "1") != "0"        # run fla with fp32 q/k/v (faster and more exact on sm_75)


def resolve_model_dir(path=None):
    """A directory with config.json, or the HF cache snapshot of Qwen/Qwen3.8-27B-FP8 under $HF_HOME / /hf."""
    path = path or os.environ.get("Q38_MODEL_DIR")
    if path and os.path.exists(os.path.join(path, "config.json")):
        return path
    roots = [os.environ.get("HF_HOME"), "/hf", "./hf-cache"]
    for r in roots:
        if r:
            c = sorted(glob.glob(os.path.join(r, "hub", "models--Qwen--Qwen3.8-27B-FP8", "snapshots", "*")))
            if c:
                return c[-1]
    raise FileNotFoundError("Qwen3.8-27B-FP8 not found; set Q38_MODEL_DIR")


class Cfg:
    """Chunk sizes of the memory-bounded loops (tokens)."""

    def __init__(self, attn_chunk=1024, mlp_chunk=2048, qblock=16384, gdn_seg=8192, head_chunk=256):
        self.attn_chunk, self.mlp_chunk, self.qblock = attn_chunk, mlp_chunk, qblock
        self.gdn_seg, self.head_chunk = gdn_seg, head_chunk

    def qb(self, N):
        """Query-block rows for an N-token trunk. A block's activations cost ~160 KB/row while K/V and the fp32 dK/dV grow
        12 KB/token, so beyond 64k tokens the block shrinks like 1/N (131k: 8192, 262k: 4096) and the GPU peak stays flat
        (measured 7.8 GiB allocated / 9.3 reserved at 262k with a fixed 16384, on the 8-layer top block)."""
        q = self.qblock
        # Explicit full-trajectory Flash attempt. If the caller's OOM retry
        # lowers qblock below N, return to the ordinary bounded schedule.
        if os.environ.get("Q38_FLASH_FULL", "0") == "1" and q >= N:
            return N
        if N > 65536:
            q = min(q, max(2048, q * 65536 // N // 1024 * 1024))
        return q


# ----------------------------------------------------------------------------------------------- fp8
if triton is not None:
    @triton.jit
    def _dequant_fp8_kernel(Q, S, W, O, I, NB, BR: tl.constexpr, BC: tl.constexpr):
        """W[r, c] = e4m3(Q[r, c]) * S[r // 128, c // 128] (fp32 product rounded once to fp16). The e4m3 byte is
        decoded with integer ops (no Triton fp8 dtypes, which need sm_89): normal numbers by assembling the fp32
        bit pattern, subnormals (exponent field 0) as mantissa * 2^-9."""
        r = tl.program_id(0) * BR + tl.arange(0, BR)[:, None]
        c = tl.program_id(1) * BC + tl.arange(0, BC)[None, :]
        m = (r < O) & (c < I)
        b = tl.load(Q + r * I + c, mask=m, other=0).to(tl.int32)
        s = tl.load(S + (r // 128) * NB + c // 128, mask=m, other=0.0)
        sign = (b >> 7) & 1
        e = (b >> 3) & 15
        mn = b & 7
        bits = (sign << 31) | ((e + 120) << 23) | (mn << 20)
        vn = bits.to(tl.float32, bitcast=True)
        vs = mn.to(tl.float32) * 0.001953125 * (1.0 - 2.0 * sign.to(tl.float32))
        v = tl.where(e == 0, vs, vn)
        tl.store(W + r * I + c, (v * s).to(tl.float16), mask=m)


def dequant_ref(q, scale, dtype=None):
    """q uint8 [O, I] (e4m3 bit patterns), scale fp32 [O/128, I/128] -> [O, I] in `dtype` (torch's own cast)."""
    O, I = q.shape
    w = q.view(torch.float8_e4m3fn).to(torch.float32).view(O // BLOCK, BLOCK, I // BLOCK, BLOCK)
    w = w * scale.to(torch.float32)[:, None, :, None]
    w = w.reshape(O, I)
    if WROUND and (dtype or H) != torch.float16:
        w = w.to(torch.float16)        # reference mode: the weights vLLM/Marlin actually use (fp16-rounded once)
    return w.to(dtype or H)


def dequant(q, scale):
    """FP8 block-quantized weight -> dense [O, I] in H (Triton on CUDA fp16, torch otherwise)."""
    if q.device.type != "cuda" or H != torch.float16 or triton is None:
        return dequant_ref(q, scale)
    O, I = q.shape
    out = torch.empty(O, I, device=q.device, dtype=torch.float16)
    with torch.cuda.device(q.device):
        _dequant_fp8_kernel[(triton.cdiv(O, 32), triton.cdiv(I, 256))](q, scale, out, O, I, I // BLOCK,
                                                                       BR=32, BC=256)
    return out


class QLinearFn(torch.autograd.Function):
    """y = x @ W^T with W dequantized on the fly; backward re-dequantizes (neither W nor x is saved by us)."""

    @staticmethod
    def forward(ctx, x, q, scale):
        ctx.save_for_backward(q, scale)
        return x @ dequant(q, scale).t()

    @staticmethod
    def backward(ctx, gy):
        q, scale = ctx.saved_tensors
        return gy @ dequant(q, scale), None, None


class QLinear:
    def __init__(self, q, scale, lora=None):
        self.q, self.scale, self.lora = q, scale, lora   # lora: (A[r,in] fp32, B[out,r] fp32, s)

    def __call__(self, x):
        if self.scale is None:
            y = x @ self.q.to(H).t()
        elif torch.is_grad_enabled() and x.requires_grad:
            y = QLinearFn.apply(x, self.q, self.scale)
        else:
            y = x @ dequant(self.q, self.scale).t()
        if self.lora is not None:
            A, B, s = self.lora
            y = y + ((x @ A.to(H).t()) @ B.to(H).t()) * s
        return y


# ----------------------------------------------------------------------------------------------- norms / rope
def _rms_fwd(x, w, eps, out=None):
    x2 = x.reshape(-1, x.shape[-1])
    y = torch.empty(x2.shape, device=x.device, dtype=out or x.dtype)
    r = torch.empty(x2.shape[0], 1, device=x.device, dtype=torch.float32)
    step = max(1, (64 << 20) // (x2.shape[1] * 4))
    for s in range(0, x2.shape[0], step):
        xf = x2[s:s + step].float()
        r[s:s + step] = torch.rsqrt(xf.pow(2).mean(-1, keepdim=True) + eps)
        yf = xf * r[s:s + step]
        y[s:s + step] = (yf * w if w is not None else yf).to(y.dtype)
    return y.view(x.shape), r


class RMSFn(torch.autograd.Function):
    """y = x * rsqrt(mean(x^2)+eps) * w in fp32 per row chunk; saves only x and rstd [N,1] (frozen norm weights;
    for the zero-centred norms w is already 1+w)."""

    @staticmethod
    def forward(ctx, x, w, eps, out):
        y, r = _rms_fwd(x, w, eps, out)
        ctx.save_for_backward(x, r, w if w is not None else r.new_ones(1))
        ctx.has_w = w is not None
        return y

    @staticmethod
    def backward(ctx, gy):
        x, r, w = ctx.saved_tensors
        x2, g2 = x.reshape(-1, x.shape[-1]), gy.reshape(-1, x.shape[-1])
        gx = torch.empty_like(x2)
        step = max(1, (64 << 20) // (x2.shape[1] * 4))
        for s in range(0, x2.shape[0], step):
            xn = x2[s:s + step].float() * r[s:s + step]
            gw = g2[s:s + step].float() * w if ctx.has_w else g2[s:s + step].float()
            gx[s:s + step] = (r[s:s + step] * (gw - xn * (gw * xn).mean(-1, keepdim=True))).to(x.dtype)
        return gx.view(x.shape), None, None, None


def rms(x, w=None, eps=1e-6, out=None):
    """out: output dtype (default x.dtype); the gradient comes back in x.dtype."""
    if torch.is_grad_enabled() and x.requires_grad:
        return RMSFn.apply(x, w, eps, out)
    return _rms_fwd(x, w, eps, out)[0]


class GatedRMSFn(torch.autograd.Function):
    """GDN output norm: y = (x * rsqrt(mean(x^2)+eps)) * w * silu(z), fp32 inside, one rounding (like vLLM's fused
    kernel). x, z [N, 128] in H, w [128] fp32 (plain weight, not 1+w). Saves x, z, rstd; backward recomputes."""

    @staticmethod
    def forward(ctx, x, z, w, eps):
        y = torch.empty_like(x)
        r = torch.empty(x.shape[0], 1, device=x.device, dtype=torch.float32)
        step = max(1, (64 << 20) // (x.shape[1] * 4))
        for s in range(0, x.shape[0], step):
            xf = x[s:s + step].float()
            r[s:s + step] = torch.rsqrt(xf.pow(2).mean(-1, keepdim=True) + eps)
            y[s:s + step] = (xf * r[s:s + step] * w * F.silu(z[s:s + step].float())).to(y.dtype)
        ctx.save_for_backward(x, z, r, w)
        return y

    @staticmethod
    def backward(ctx, gy):
        x, z, r, w = ctx.saved_tensors
        gx, gz = torch.empty_like(x), torch.empty_like(z)
        step = max(1, (64 << 20) // (x.shape[1] * 4))
        for s in range(0, x.shape[0], step):
            xh = x[s:s + step].float() * r[s:s + step]
            zf = z[s:s + step].float()
            g = gy[s:s + step].float()
            sg = torch.sigmoid(zf)
            n = xh * w
            gz[s:s + step] = (g * n * (sg * (1 + zf * (1 - sg)))).to(z.dtype)
            dxh = g * (zf * sg) * w
            gx[s:s + step] = (r[s:s + step] * (dxh - xh * (dxh * xh).mean(-1, keepdim=True))).to(x.dtype)
        return gx, gz, None, None


class SwiGLUFn(torch.autograd.Function):
    """silu(g) * u with fp32 inside and one rounding (vLLM's SiluAndMul). Saves g and u."""

    @staticmethod
    def forward(ctx, g, u):
        ctx.save_for_backward(g, u)
        return (F.silu(g.float()) * u.float()).to(g.dtype)

    @staticmethod
    def backward(ctx, dy):
        g, u = ctx.saved_tensors
        gf, uf, d = g.float(), u.float(), dy.float()
        s = torch.sigmoid(gf)
        return (d * uf * s * (1 + gf * (1 - s))).to(g.dtype), (d * gf * s).to(u.dtype)


def swiglu(g, u):
    if torch.is_grad_enabled() and (g.requires_grad or u.requires_grad):
        return SwiGLUFn.apply(g, u)
    return (F.silu(g.float()) * u.float()).to(g.dtype)


def rope_tables(T, device, rot_dim=64, theta=1e7, offset=0):
    """cos/sin [T, rot_dim] (neox layout: freqs concatenated twice) for positions offset..offset+T-1, fp32 angles
    rounded to H like vLLM's cos_sin_cache."""
    inv = 1.0 / (theta ** (torch.arange(0, rot_dim, 2, dtype=torch.float32) / rot_dim))
    pos = torch.arange(offset, offset + T, dtype=torch.float32)
    fr = torch.outer(pos, inv)
    emb = torch.cat([fr, fr], -1)
    return emb.cos().to(device, H), emb.sin().to(device, H)


def apply_rope(x, cos, sin):
    """x [T, h, d]; rotates the first cos.shape[-1] dims (rotate-half), leaves the rest."""
    rd = cos.shape[-1]
    xr, xp = x[..., :rd], x[..., rd:]
    h = rd // 2
    rot = torch.cat([-xr[..., h:], xr[..., :h]], -1)
    return torch.cat([xr * cos[:, None, :] + rot * sin[:, None, :], xp], -1)


# ----------------------------------------------------------------------------------------------- attention
def _pieces(Tq, Tk, Hq, Hk, chunk, qoff, dev):
    """SDPA calls covering q [Tq] (absolute position qoff+i) x k [0, Tk), all causal. Yields
    (qs, qe, h0, h1, kv_head, ke, mask or None, is_causal). One KV-head group (rep q heads) at a time, so the
    expanded k/v are stride-0 views and never copied."""
    rep = Hq // Hk
    if qoff == 0 and Tq == Tk:
        for g in range(Hk):
            yield 0, Tq, g * rep, (g + 1) * rep, g, Tk, None, True
        return
    for s in range(0, Tq, chunk):
        e = min(Tq, s + chunk)
        ke = qoff + e
        i = torch.arange(qoff + s, qoff + e, device=dev)[:, None]
        j = torch.arange(0, ke, device=dev)[None, :]
        m = j <= i
        for g in range(Hk):
            yield s, e, g * rep, (g + 1) * rep, g, ke, m, False


def _sdpa(qp, kp, vp, m, causal, scale):
    """qp [t,h,d]; kp/vp [tk,1,d] expanded to h heads (stride 0)."""
    tq, h, d = qp.shape
    kk = kp.transpose(0, 1).unsqueeze(0).expand(1, h, kp.shape[0], d)
    vv = vp.transpose(0, 1).unsqueeze(0).expand(1, h, vp.shape[0], d)
    return F.scaled_dot_product_attention(qp.transpose(0, 1).unsqueeze(0), kk, vv, attn_mask=m,
                                          is_causal=causal, scale=scale)[0].transpose(0, 1)


def _sdpa_ctx(x):
    """Memory-efficient SDPA on CUDA (the only fwd+bwd kernel for head_dim 256 on sm_75); torch's default on CPU."""
    return sdpa_kernel([SDPBackend.EFFICIENT_ATTENTION]) if x.is_cuda else contextlib.nullcontext()


def _attn_fwd(q, k, v, chunk, qoff, scale):
    if ATTN_FP32 == "all":
        return _attn_fwd32(q, k, v, chunk, qoff, scale).to(q.dtype)
    out = torch.empty_like(q)
    with _sdpa_ctx(q):
        for s, e, h0, h1, g, ke, m, c in _pieces(q.shape[0], k.shape[0], q.shape[1], k.shape[1], chunk, qoff,
                                                  q.device):
            out[s:e, h0:h1] = _sdpa(q[s:e, h0:h1], k[:ke, g:g + 1], v[:ke, g:g + 1], m, c, scale)
    return out


def _attn_fwd32(q, k, v, chunk, qoff, scale):
    q, k, v = q.float(), k.float(), v.float()
    out = torch.empty_like(q)
    with _sdpa_ctx(q):
        for s, e, h0, h1, g, ke, m, c in _pieces(q.shape[0], k.shape[0], q.shape[1], k.shape[1], chunk, qoff,
                                                  q.device):
            out[s:e, h0:h1] = _sdpa(q[s:e, h0:h1], k[:ke, g:g + 1], v[:ke, g:g + 1], m, c, scale)
    return out


class AttnCore(torch.autograd.Function):
    """Causal GQA attention with O(T) memory: saves q/k/v only; backward recomputes piece by piece (dk/dv fp32).
    acc=(dk_acc, dv_acc) fp32 [>= len(k), 4, 256]: backward then ADDS the k/v gradients into those buffers (rows
    [0, len(k))) and returns None for them, so no full-length gradient is ever allocated per call."""

    @staticmethod
    def forward(ctx, q, k, v, chunk, qoff, scale, acc=None):
        ctx.save_for_backward(q, k, v)
        flash = os.environ.get("Q38_FLASH_ATTN", "0") == "1"
        if flash and (not q.is_cuda or torch.cuda.get_device_capability(q.device)[0] != 12 or ATTN_FP32):
            raise RuntimeError("Q38_FLASH_ATTN requires sm12x CUDA and non-diagnostic attention dtype")
        full = flash and os.environ.get("Q38_FLASH_FULL", "0") == "1" and qoff == 0 and len(q) == len(k)
        ctx.cfg = (chunk, qoff, scale, acc, flash, full)
        if full:
            import q38_flash_attention
            ctx.full_out, ctx.full_leaves = q38_flash_attention.full_forward_graph(q, k, v, scale)
            return ctx.full_out.detach()
        with torch.no_grad():
            if flash:
                import q38_flash_attention
                return q38_flash_attention.forward(q, k, v, chunk, qoff, scale)
            return _attn_fwd(q, k, v, chunk, qoff, scale)

    @staticmethod
    def backward(ctx, go):
        q, k, v = ctx.saved_tensors
        chunk, qoff, scale, acc, flash, full = ctx.cfg
        if full:
            dq, dk, dv = torch.autograd.grad(ctx.full_out, ctx.full_leaves, go)
            if acc is not None:
                acc[0][:len(k)].add_(dk)
                acc[1][:len(v)].add_(dv)
                return dq.to(H), None, None, None, None, None, None
            return dq.to(H), dk.to(H), dv.to(H), None, None, None, None
        if flash:
            import q38_flash_attention
            dq, dk, dv = q38_flash_attention.backward(q, k, v, go, chunk, qoff, scale, acc)
            if acc is not None:
                return dq.to(H), None, None, None, None, None, None
            return dq.to(H), dk.to(H), dv.to(H), None, None, None, None
        if ATTN_FP32 in ("bwd", "all"):
            q, k, v, go = q.float(), k.float(), v.float(), go.float()
        dq = torch.zeros_like(q)
        if acc is None:
            dk = torch.zeros(k.shape, device=k.device, dtype=torch.float32)
            dv = torch.zeros(v.shape, device=v.device, dtype=torch.float32)
        else:
            dk, dv = acc
        with torch.enable_grad(), _sdpa_ctx(q):
            for s, e, h0, h1, g, ke, m, c in _pieces(q.shape[0], k.shape[0], q.shape[1], k.shape[1], chunk, qoff,
                                                      q.device):
                qp = q[s:e, h0:h1].detach().requires_grad_()
                kp = k[:ke, g:g + 1].detach().requires_grad_()
                vp = v[:ke, g:g + 1].detach().requires_grad_()
                o = _sdpa(qp, kp, vp, m, c, scale)
                o.backward(go[s:e, h0:h1])
                dq[s:e, h0:h1] += qp.grad
                dk[:ke, g:g + 1].add_(kp.grad)
                dv[:ke, g:g + 1].add_(vp.grad)
                del o, qp, kp, vp
        if acc is not None:
            return dq.to(H), None, None, None, None, None, None
        return dq.to(H), dk.to(H), dv.to(H), None, None, None, None


# ----------------------------------------------------------------------------------------------- GDN
def l2norm(x, eps=1e-6):
    return x * torch.rsqrt((x * x).sum(-1, keepdim=True) + eps)


def torch_gdn(q, k, v, g, beta, initial_state=None, output_final_state=False, chunk_size=64):
    """Chunked gated delta rule in plain torch (CPU reference, fp32; transformers' torch_chunk_gated_delta_rule
    with the l2norm and the q scale folded in). q, k [B,T,HV,K] (already repeated to the V heads), v [B,T,HV,V],
    g, beta [B,T,HV] fp32. Differentiable in all inputs including initial_state."""
    dt = q.dtype
    B, T, Hh, Kd = k.shape
    Vd = v.shape[-1]
    q, k, v, beta, g = [x.transpose(1, 2).to(torch.float32).contiguous() for x in (q, k, v, beta, g)]
    q, k = l2norm(q), l2norm(k)
    q = q * (Kd ** -0.5)
    pad = (chunk_size - T % chunk_size) % chunk_size
    q, k, v = (F.pad(x, (0, 0, 0, pad)) for x in (q, k, v))
    beta, g = (F.pad(x, (0, pad)) for x in (beta, g))
    nc = (T + pad) // chunk_size
    v_beta, k_beta = v * beta.unsqueeze(-1), k * beta.unsqueeze(-1)
    q, k, k_beta, v_beta = [x.reshape(B, Hh, nc, chunk_size, x.shape[-1]) for x in (q, k, k_beta, v_beta)]
    g = g.reshape(B, Hh, nc, chunk_size)
    upper = torch.ones(chunk_size, chunk_size, dtype=torch.bool, device=q.device).triu(1)
    cum = g.cumsum(-1)
    pw = (cum.unsqueeze(-1) - cum.unsqueeze(-2)).masked_fill(upper, float("-inf")).exp()
    ut = (k_beta @ k.transpose(-1, -2)) * pw
    attn = (q @ k.transpose(-1, -2)) * pw
    ut = ut.masked_fill(torch.ones_like(upper).triu(0), 0.0)   # strictly lower part
    eye = torch.eye(chunk_size, dtype=ut.dtype, device=ut.device)
    new_v = torch.linalg.solve_triangular(ut + eye, v_beta, upper=False, unitriangular=True)
    k_cum = torch.linalg.solve_triangular(ut + eye, k_beta * cum.exp().unsqueeze(-1), upper=False,
                                          unitriangular=True)
    S = (torch.zeros(B, Hh, Kd, Vd, dtype=torch.float32, device=q.device) if initial_state is None
         else initial_state.to(torch.float32))
    q = q * cum.exp().unsqueeze(-1)
    kd = k * (cum[..., -1:] - cum).exp().unsqueeze(-1)
    cdec = cum[..., -1].exp()[..., None, None]
    outs = []
    for i in range(nc):
        vn = new_v[:, :, i] - k_cum[:, :, i] @ S
        outs.append(q[:, :, i] @ S + attn[:, :, i].masked_fill(upper, 0.0) @ vn)
        S = S * cdec[:, :, i] + kd[:, :, i].transpose(-1, -2) @ vn
    o = torch.stack(outs, 2).reshape(B, Hh, nc * chunk_size, Vd)[:, :, :T].transpose(1, 2).to(dt)
    return o, (S if output_final_state else None)


def gdn_core(q, k, v, g, beta, S0, backend):
    """q, k [1,S,16,128], v [1,S,48,128], g, beta [1,S,48] fp32, S0 [48,128,128] fp32 or None ->
    (o [1,S,48,128], S1 [48,128,128] fp32)."""
    if backend.startswith("fla"):
        from fla.ops.gated_delta_rule import chunk_gated_delta_rule
        dt = q.dtype
        if backend == "fla32" or (backend == "fla" and GDN_FP32):
            q, k, v = q.float(), k.float(), v.float()   # fla's fp16 tensor-core path is 2.5x slower on Turing
        o, S1 = chunk_gated_delta_rule(q, k, v, g, beta, scale=q.shape[-1] ** -0.5,
                                       initial_state=None if S0 is None else S0[None],
                                       output_final_state=True, use_qk_l2norm_in_kernel=True)
        return o.to(dt), S1[0]
    rep = v.shape[2] // q.shape[2]
    o, S1 = torch_gdn(q.repeat_interleave(rep, 2), k.repeat_interleave(rep, 2), v, g, beta,
                      None if S0 is None else S0[None], True)
    return o, S1[0]


# ----------------------------------------------------------------------------------------------- layers
def _ld(t, s, e, dev):
    """Rows s:e of a host stream [T, D] as a fresh tensor on dev (async from page-locked memory on the current stream)."""
    x = t[s:e]
    return x.clone() if x.device == dev else x.to(dev, non_blocking=True)


def _st(t, s, e, x):
    """Store x into rows s:e of a host stream (stream-ordered with the loads: same compute stream)."""
    t[s:e].copy_(x, non_blocking=True)


class Layer:
    """One decoder layer bound to the tensors `t` (on one device) and LoRA dict {module: (A, B, scale)}.

    The residual stream and its gradient live in HOST tensors [T, D] ("streams"); every method walks them in row chunks
    (loads rows to the device, computes, stores rows back), so the device only ever holds O(chunk) activations (plus the
    attention K/V of the layer, 4 KB/token, and their gradients in backward). forward(src, dst) may have dst is src."""

    kind = ""
    fin = None     # optional 0-dim bool tensor: every gradient chunk produced is AND-ed into it (finiteness check)

    def __init__(self, idx, t, lora, cfg):
        self.idx, self.t, self.cfg = idx, t, cfg
        self.dev = t["input_layernorm.weight"].device
        self.lin = {}
        for key in self.linears:
            adapter = (lora or {}).get(key.split(".")[-1]) if key.startswith("mlp.") else None
            if f"{key}.input_scale" in t:
                from mixed_primitives import MixedLinear
                algorithm = 'nvfp4' if f"{key}.weight_scale_2" in t else 'fp8'
                w = t[f"{key}.weight"]
                self.lin[key.split(".")[-1]] = MixedLinear(
                    w, t[f"{key}.weight_scale"], t[f"{key}.input_scale"], algorithm,
                    t.get(f"{key}.weight_scale_2"), adapter, rows=w.shape[0], validated=True,
                    decoded=t.get(f"{key}.decoded"))
            else:
                self.lin[key.split(".")[-1]] = QLinear(t[f"{key}.weight"], t.get(f"{key}.weight_scale_inv"), adapter)

    def _chk(self, x):
        if self.fin is not None:
            self.fin &= torch.isfinite(x).all()

    def mlp_branch(self, h):
        x = rms(h, self.t["post_attention_layernorm.weight"], out=H)
        y = swiglu(self.lin["gate_proj"](x), self.lin["up_proj"](x))
        return self.lin["down_proj"](y).to(R)

    def _mlp_add_(self, h):
        mc = self.cfg.mlp_chunk
        for s in range(0, h.shape[0], mc):
            h[s:s + mc] += self.mlp_branch(h[s:s + mc])
        return h

    def _mlp_backward_(self, hm, g):
        """hm: the post-mixer residual (detached), g: its output gradient, updated in place to the gradient at hm."""
        mc = self.cfg.mlp_chunk
        for s in range(0, hm.shape[0], mc):
            xc = hm[s:s + mc].clone().requires_grad_()
            self.mlp_branch(xc).backward(g[s:s + mc])
            g[s:s + mc] += xc.grad
            del xc


class AttnLayer(Layer):
    kind = "full_attention"
    linears = ("self_attn.q_proj", "self_attn.k_proj", "self_attn.v_proj", "self_attn.o_proj",
               "mlp.gate_proj", "mlp.up_proj", "mlp.down_proj")
    NH, NKV, HD = 24, 4, 256

    def _kv(self, x, cos, sin):
        T = x.shape[0]
        k = self.lin["k_proj"](x).view(T, self.NKV, self.HD)
        v = self.lin["v_proj"](x).view(T, self.NKV, self.HD)
        return apply_rope(rms(k, self.t["self_attn.k_norm.weight"]), cos, sin), v

    def _qg(self, x, cos, sin):
        T = x.shape[0]
        qg = self.lin["q_proj"](x).view(T, self.NH, 2 * self.HD)
        q = apply_rope(rms(qg[..., :self.HD], self.t["self_attn.q_norm.weight"]), cos, sin)
        return q, qg[..., self.HD:].reshape(T, -1)

    def _o(self, o, gate):
        return self.lin["o_proj"](o.reshape(o.shape[0], -1) * torch.sigmoid(gate))

    def _qattn(self, x, k, v, cos, sin, qoff, acc=None):
        """o_proj(attention(q(x)) * sigmoid(gate)) for a query block x at absolute position qoff; k/v hold the
        keys [0, qoff + len(x)). acc: fp32 dk/dv accumulators (see AttnCore)."""
        q, gate = self._qg(x, cos, sin)
        o = AttnCore.apply(q, k, v, self.cfg.attn_chunk, qoff, self.HD ** -0.5, acc)
        return self._o(o, gate)

    def _kv_rows(self, hc, cos, sin):
        """k, v of a block of rows of the residual stream (rms inside: no full-length normed copy is ever kept)."""
        return self._kv(rms(hc, self.t["input_layernorm.weight"], out=H), cos, sin)

    def _qattn_h(self, hc, k, v, cos, sin, qoff, acc=None):
        return self._qattn(rms(hc, self.t["input_layernorm.weight"], out=H), k, v, cos, sin, qoff, acc)

    @torch.no_grad()
    def _kv_all(self, src, rope):
        """K, V [N, 4, 256] (H, on the device) of the whole stream, row block by row block."""
        N, cos, sin = src.shape[0], rope[0], rope[1]
        qb = self.cfg.qb(N)
        k = torch.empty(N, self.NKV, self.HD, device=self.dev, dtype=H)
        v = torch.empty(N, self.NKV, self.HD, device=self.dev, dtype=H)
        for s in range(0, N, qb):
            e = min(N, s + qb)
            k[s:e], v[s:e] = self._kv_rows(_ld(src, s, e, self.dev), cos[s:e], sin[s:e])
        return k, v

    @torch.no_grad()
    def forward(self, src, dst, rope, rec=None):
        N = src.shape[0]
        qb = self.cfg.qb(N)
        cos, sin = rope
        k, v = self._kv_all(src, rope)
        for s in range(0, N, qb):
            e = min(N, s + qb)
            hc = _ld(src, s, e, self.dev)
            hc += self._qattn_h(hc, k[:e], v[:e], cos[s:e], sin[s:e], s).to(R)
            self._mlp_add_(hc)
            _st(dst, s, e, hc)
            del hc

    def mlp_only_backward(self, src, G, rope):
        """Backward of the lowest layer that has LoRA: only its MLP matters (nothing below it is trained), so the
        mixer is recomputed without grad and its input gradient is skipped. G is not updated (nothing consumes it)."""
        N = src.shape[0]
        qb = self.cfg.qb(N)
        cos, sin = rope
        k, v = self._kv_all(src, rope)
        for s in range(0, N, qb):
            e = min(N, s + qb)
            with torch.no_grad():
                hm = _ld(src, s, e, self.dev)
                hm += self._qattn_h(hm, k[:e], v[:e], cos[s:e], sin[s:e], s).to(R)
            gs = _ld(G, s, e, self.dev)
            self._mlp_backward_(hm, gs)
            self._chk(gs)
            del hm, gs

    def backward(self, src, G, rope, bnd=None):
        """Recompute this layer from its input stream `src`, back-prop the output gradient stream G, which is updated
        in place to the input gradient. LoRA grads accumulate. Query block by query block (O(qblock) activations on the
        device; besides those only k/v and the fp32 dk/dv accumulators of the layer): forward the block with grad ->
        the MLP backward of its rows (they only need the block's own post-attention residual and its g rows) -> the
        attention backward of the block (AttnCore adds its k/v gradients into the accumulators), whose gradient into the
        rows of h is added to the block's g rows (the residual path is g itself). The k/v projections are
        back-propagated last, row block by row block."""
        N = src.shape[0]
        qb = self.cfg.qb(N)
        cos, sin = rope
        k, v = self._kv_all(src, rope)
        dk = torch.zeros(N, self.NKV, self.HD, device=self.dev, dtype=torch.float32)
        dv = torch.zeros(N, self.NKV, self.HD, device=self.dev, dtype=torch.float32)
        for s in range(0, N, qb):
            e = min(N, s + qb)
            with torch.enable_grad():
                hb = _ld(src, s, e, self.dev).requires_grad_()
                ar = self._qattn_h(hb, k[:e], v[:e], cos[s:e], sin[s:e], s, (dk, dv)).to(R)
                hm = hb.detach() + ar.detach()
            gs = _ld(G, s, e, self.dev)
            self._mlp_backward_(hm, gs)
            del hm
            ar.backward(gs)
            gs += hb.grad
            _st(G, s, e, gs)
            del ar, hb, gs
        del k, v
        for s in range(0, N, qb):
            e = min(N, s + qb)
            with torch.enable_grad():
                hb = _ld(src, s, e, self.dev).requires_grad_()
                kc_, vc_ = self._kv_rows(hb, cos[s:e], sin[s:e])
            torch.autograd.backward([kc_, vc_], [dk[s:e].to(H), dv[s:e].to(H)])
            gs = _ld(G, s, e, self.dev)
            gs += hb.grad
            self._chk(gs)
            _st(G, s, e, gs)
            del kc_, vc_, hb, gs


class GdnLayer(Layer):
    kind = "linear_attention"
    linears = ("linear_attn.in_proj_qkv", "linear_attn.in_proj_z", "linear_attn.out_proj",
               "mlp.gate_proj", "mlp.up_proj", "mlp.down_proj")
    NK, NV, HK, HV, CONV = 16, 48, 128, 128, 4

    def __init__(self, idx, t, lora, cfg, backend=None):
        super().__init__(idx, t, lora, cfg)
        self.C = (2 * self.NK * self.HK) + self.NV * self.HV
        self.backend = backend or os.environ.get("Q38_GDN") or ("fla" if t["linear_attn.conv1d.weight"].device.type == "cuda" else "torch")

    def _seg(self, h, ctx, S0):
        """Mixer + residual for one token segment. h [S,D]; ctx [3,C]: pre-conv qkv of the 3 tokens before the
        segment (zeros at the start); S0: recurrent state entering the segment ([48,128,128] fp32) or None.
        Returns (h + mixer(h), tail [3,C] (the pre-conv qkv of this segment's last 3 tokens), S1)."""
        t, S = self.t, h.shape[0]
        x = rms(h, t["input_layernorm.weight"], out=H)
        qkv = self.lin["in_proj_qkv"](x)
        z = self.lin["in_proj_z"](x)
        b = x @ t["linear_attn.in_proj_b.weight"].t()
        a = x @ t["linear_attn.in_proj_a.weight"].t()
        cat = torch.cat([ctx, qkv], 0)
        tail = cat[-3:].clone()
        if os.environ.get('Q38_GDN_CONV_POINTWISE', '0') == '1':
            if cat.device.type != 'cuda' or torch.cuda.get_device_capability(cat.device)[0] != 12:
                raise RuntimeError('pointwise GDN convolution requires explicitly selected sm12x CUDA')
            weight = t['linear_attn.conv1d.weight']
            if weight.shape != (self.C, 1, 4):
                raise ValueError('unexpected GDN convolution weight shape')
            # Causal depthwise cross-correlation over the carried 3-token
            # prefix. Accumulation is fp32; autograd propagates to the prefix.
            w = weight[:, 0, :].float()
            conv = sum(cat[i:i + S].float() * w[:, i] for i in range(4)).to(cat.dtype)
        else:
            conv = F.conv1d(cat.t().unsqueeze(0), t["linear_attn.conv1d.weight"], groups=self.C)[0].t()
        act = F.silu(conv)
        kd, vd = self.NK * self.HK, self.NV * self.HV
        q = act[:, :kd].reshape(1, S, self.NK, self.HK)
        k = act[:, kd:2 * kd].reshape(1, S, self.NK, self.HK)
        v = act[:, 2 * kd:].reshape(1, S, self.NV, self.HV)
        beta = torch.sigmoid(b.float()).unsqueeze(0)
        g = (-t["linear_attn.A_log"].exp() * F.softplus(a.float() + t["linear_attn.dt_bias"])).unsqueeze(0)
        o, S1 = gdn_core(q, k, v, g, beta, S0, self.backend)
        on = GatedRMSFn.apply(o.reshape(S * self.NV, self.HV), z.reshape(S * self.NV, self.HV),
                              t["linear_attn.norm.weight"], 1e-6)
        out = self.lin["out_proj"](on.reshape(S, vd))
        return h + out.to(R), tail, S1

    def _segments(self, N):
        sg = self.cfg.gdn_seg
        return [(s, min(N, s + sg)) for s in range(0, N, sg)]

    @torch.no_grad()
    def forward(self, src, dst, rope, rec=None):
        """rec: dict to receive the boundary states entering segments 1..n-1 as {(layer, seg): (ctx, state)}
        (CPU copies), which backward() needs."""
        ctx = torch.zeros(3, self.C, device=self.dev, dtype=H)
        S0 = None
        segs = self._segments(src.shape[0])
        for si, (s, e) in enumerate(segs):
            o, ctx, S0 = self._seg(_ld(src, s, e, self.dev), ctx, S0)
            self._mlp_add_(o)
            _st(dst, s, e, o)
            if rec is not None and si + 1 < len(segs):
                rec[(self.idx, si + 1)] = (ctx.cpu(), S0.cpu())
            del o

    def mlp_only_backward(self, src, G, rope):
        """See AttnLayer.mlp_only_backward."""
        ctx, S0 = torch.zeros(3, self.C, device=self.dev, dtype=H), None
        for s, e in self._segments(src.shape[0]):
            with torch.no_grad():
                hm, ctx, S0 = self._seg(_ld(src, s, e, self.dev), ctx, S0)
            gs = _ld(G, s, e, self.dev)
            self._mlp_backward_(hm, gs)
            self._chk(gs)
            del hm, gs

    def backward(self, src, G, rope, bnd=None):
        """Segments in reverse: recompute the segment with grad, back-prop its MLP and mixer, carry the gradients
        of the recurrent state and of the conv left context to the previous segment. G is updated in place."""
        segs = self._segments(src.shape[0])
        gtail = dS = None
        for si in range(len(segs) - 1, -1, -1):
            s, e = segs[si]
            with torch.enable_grad():
                hs = _ld(src, s, e, self.dev).requires_grad_()
                if si == 0:
                    ctx, S0 = torch.zeros(3, self.C, device=self.dev, dtype=H), None
                else:
                    c, st = bnd[(self.idx, si)]
                    ctx = c.to(self.dev).clone().requires_grad_()
                    S0 = st.to(self.dev).clone().requires_grad_()
                h_mid, tail, S1 = self._seg(hs, ctx, S0)
                gs = _ld(G, s, e, self.dev)
                self._mlp_backward_(h_mid.detach(), gs)
                if si == len(segs) - 1:
                    h_mid.backward(gs)
                else:
                    torch.autograd.backward([h_mid, tail, S1], [gs, gtail, dS])
            self._chk(hs.grad)
            _st(G, s, e, hs.grad)
            if si > 0:
                gtail, dS = ctx.grad, S0.grad
            del h_mid, tail, S1, hs, gs


def make_layer(idx, kind, t, lora, cfg):
    return (GdnLayer if kind == "linear_attention" else AttnLayer)(idx, t, lora, cfg)


# ----------------------------------------------------------------------------------------------- weights
def _register(buf, portable=True):
    """Page-lock an exact-size host buffer (torch's pinned caching allocator rounds to powers of two and never
    frees). Portable: visible as pinned to every GPU context of the process (one thread per GPU shares it)."""
    err = torch.cuda.cudart().cudaHostRegister(buf.data_ptr(), buf.numel() * buf.element_size(), 1 if portable else 0)
    assert int(err) == 0, f"cudaHostRegister failed: {err}"


class Shard:
    """The tensors of one layer in one flat host buffer (page-locked when pin), so a layer moves to a GPU in one
    copy and views(base) rebuilds the dict on whichever buffer holds the bytes."""

    ALIGN = 512

    def __init__(self, tensors, pin):
        self.meta, off = {}, 0
        for n, x in tensors.items():
            self.meta[n] = (off, tuple(x.shape), x.dtype, x.numel() * x.element_size())
            off += -(-self.meta[n][3] // self.ALIGN) * self.ALIGN
        self.buf = torch.empty(off, dtype=torch.uint8)
        if pin:
            _register(self.buf)
        for n, x in tensors.items():
            o, sh, dt, nb = self.meta[n]
            self.buf[o:o + nb].view(dt).view(sh).copy_(x)
        self.nbytes = off

    def views(self, base):
        return {n: base[o:o + nb].view(dt).view(sh) for n, (o, sh, dt, nb) in self.meta.items()}


def load_layer(f, i, keys):
    """Layer i of the checkpoint as {name: tensor} ready for Shard: FP8 weights as uint8 bit patterns with fp32 block
    scales, norms as fp32 (zero-centred ones folded to 1+w), small projections / conv in H."""
    p = f"{PFX}layers.{i}."
    t = {}
    for k in keys:
        if not k.startswith(p):
            continue
        n = k[len(p):]
        x = f.get_tensor(k)
        if x.dtype == torch.float8_e4m3fn:
            t[n] = x.view(torch.uint8)
        elif n.endswith("weight_scale_inv"):
            t[n] = x.float()
        elif n in ("input_layernorm.weight", "post_attention_layernorm.weight", "self_attn.q_norm.weight",
                   "self_attn.k_norm.weight"):
            t[n] = 1.0 + x.float()
        elif n in ("linear_attn.A_log", "linear_attn.dt_bias", "linear_attn.norm.weight"):
            t[n] = x.float()
        else:   # in_proj_a/b, conv1d
            t[n] = x.to(H)
    return t


class HostWeights:
    """All decoder layers FP8 in (pinned) host RAM, embed and lm_head as H in host RAM, config."""

    def __init__(self, model_dir=None, layers=None, pin=True, log=print, head=True):
        from safetensors import safe_open
        t0 = time.time()
        d = resolve_model_dir(model_dir)
        self.model_dir = d
        with open(os.path.join(d, "config.json")) as config_file:
            config = json.load(config_file)
        quant = config.get("quantization_config", {}) or {}
        if str(quant.get("quant_algo", "")).upper() == "MIXED_PRECISION":
            if os.environ.get("Q38_EXPERIMENTAL_MIXED") != "1":
                raise ValueError("Mixed checkpoint requires the unvalidated Q38_EXPERIMENTAL_MIXED=1 path")
            self._load_mixed(d, config, layers, pin, log, head)
            return
        if os.environ.get("Q38_EXPERIMENTAL_MIXED") == "1":
            raise ValueError("Mixed training requested but checkpoint is not mixed precision")
        c = config["text_config"]
        self.cfg = c
        self.types = list(c["layer_types"])
        self.layers, nb = {}, 0
        sel = list(layers) if layers is not None else list(range(c["num_hidden_layers"]))
        for i in sel:
            f = safe_open(os.path.join(d, f"layers-{i}.safetensors"), framework="pt", device="cpu")
            sh = Shard(load_layer(f, i, list(f.keys())), pin)
            self.layers[i] = sh
            nb += sh.nbytes
        f = safe_open(os.path.join(d, "outside.safetensors"), framework="pt", device="cpu")
        self.embed = self._pinned(f.get_tensor(f"{PFX}embed_tokens.weight").to(H), pin)
        self.lm_head = self._pinned(f.get_tensor("lm_head.weight").to(H), pin) if head else None
        self.final_norm = 1.0 + f.get_tensor(f"{PFX}norm.weight").float()
        self.eps = c["rms_norm_eps"]
        nb += self.embed.numel() * self.embed.element_size()
        if head:
            nb += self.lm_head.numel() * self.lm_head.element_size()
        log(f"host weights: {len(self.layers)} layers + embed/head {nb / 2 ** 30:.1f} GiB pinned={pin} "
            f"in {time.time() - t0:.0f}s")

    @staticmethod
    def _pinned(x, pin):
        if not pin:
            return x
        buf = torch.empty_like(x)
        _register(buf)
        buf.copy_(x)
        return buf

    def _load_mixed(self, d, config, layers, pin, log, head):
        """Experimental unified export reader; validates all shards before use."""
        import hashlib
        from safetensors import safe_open
        from contextlib import ExitStack
        from pathlib import Path
        root = Path(d)
        manifest = root.parent / 'export-manifest.json'
        def sha(path):
            digest = hashlib.sha256()
            with open(path, 'rb') as f:
                for block in iter(lambda: f.read(4 << 20), b''):
                    digest.update(block)
            return digest.hexdigest()
        if sha(manifest) != 'f91bd67586b5ef40ae2eb889e4977639290d70daae62dbaf768d115d29d320ef':
            raise ValueError('Wrong production export manifest')
        manifest_data = json.loads(manifest.read_text())
        if set(manifest_data['files']) != {str(p.relative_to(root)).replace('\\', '/') for p in root.rglob('*') if p.is_file()}:
            raise ValueError('Production export file inventory changed')
        for name, digest in manifest_data['files'].items():
            if sha(root / name) != digest:
                raise ValueError('Production export hash mismatch: ' + name)
        index = json.loads((root/'model.safetensors.index.json').read_text())['weight_map']
        self.cfg = config['text_config']
        self.types = list(self.cfg['layer_types'])
        self.eps = self.cfg['rms_norm_eps']
        self.layers = {}
        self.is_mixed = True
        cache_limit = int(float(os.environ.get('Q38_MIXED_CPU_CACHE_GIB', '0')) * 2**30)
        if cache_limit < 0:
            raise ValueError('negative mixed CPU cache budget')
        cache_bytes = 0
        metadata = config['quantization_config']['quantized_layers']
        with ExitStack() as stack:
            files = {name: stack.enter_context(safe_open(root/name, framework='pt', device='cpu'))
                     for name in sorted(set(index.values()))}
            def read(key):
                return files[index[key]].get_tensor(key)
            def check_scales(name, row):
                fmt = row.get('quant_algo', '').upper()
                expected = ('weight_scale', 'input_scale', 'weight_scale_2') if fmt == 'NVFP4' else ('weight_scale', 'input_scale')
                if fmt not in ('NVFP4', 'FP8'):
                    raise ValueError('Unknown mixed format: ' + name)
                for suffix in expected:
                    key = name + '.' + suffix
                    scale = read(key).float()
                    if not torch.isfinite(scale).all() or not (scale > 0).all():
                        raise ValueError('Invalid scale: ' + key)
            sel = list(layers) if layers is not None else list(range(self.cfg['num_hidden_layers']))
            for i in sel:
                prefix = f'{PFX}layers.{i}.'
                layer_metadata = {name: row for name, row in metadata.items() if name.startswith(prefix)}
                expected_count = 6 if self.types[i] == 'linear_attention' else 7
                if len(layer_metadata) != expected_count:
                    raise ValueError('Unexpected quantized projection count for layer ' + str(i))
                for name, row in layer_metadata.items():
                    check_scales(name, row)
                tensors = {}
                for key in index:
                    if not key.startswith(prefix):
                        continue
                    name = key[len(prefix):]
                    value = read(key)
                    if name in ('input_layernorm.weight', 'post_attention_layernorm.weight',
                                'self_attn.q_norm.weight', 'self_attn.k_norm.weight'):
                        value = 1.0 + value.float()
                    elif name in ('linear_attn.A_log', 'linear_attn.dt_bias', 'linear_attn.norm.weight'):
                        value = value.float()
                    tensors[name] = value
                # Cache only complete decoder matrices; the budget counts the actual
                # fp16 tensors. The packed copy remains authoritative and available.
                if cache_limit:
                    from mixed_primitives import decode_nvfp4_rows, decode_fp8_rows
                    for name in sorted(layer_metadata):
                        key = name[len(prefix):]
                        w = tensors[key + '.weight']
                        nv = key + '.weight_scale_2' in tensors
                        need = w.shape[0] * w.shape[1] * (2 if nv else 1) * 2
                        if need > cache_limit - cache_bytes:
                            continue
                        if nv:
                            decoded = decode_nvfp4_rows(w, tensors[key + '.weight_scale'],
                                tensors[key + '.weight_scale_2'], 0, w.shape[0], validated=True)
                        else:
                            decoded = decode_fp8_rows(w, tensors[key + '.weight_scale'], 0, w.shape[0], validated=True)
                        tensors[key + '.decoded'] = decoded
                        cache_bytes += need
                self.layers[i] = Shard(tensors, pin)
            self.embed = self._pinned(read(PFX+'embed_tokens.weight').to(H), pin)
            self.final_norm = 1.0 + read(PFX+'norm.weight').float()
            self.lm_head = None
            self.mixed_head = None
            if head:
                check_scales('lm_head', metadata['lm_head'])
                self.mixed_head = Shard({suffix: read('lm_head.'+suffix) for suffix in
                                         ('weight', 'weight_scale', 'weight_scale_2', 'input_scale')}, pin)
        self.mixed_cpu_cache_bytes = cache_bytes
        log(f'experimental mixed export: verified all files; {len(sel)} decoder layers, head={head}; '
            f'decoded CPU cache {cache_bytes / 2**30:.3f} GiB (limit {cache_limit / 2**30:.3f})')


def init_lora(hw, r, targets=MLP_MODULES, seed=0):
    """fp32 LoRA master params (CPU): {layer: {module: [A, B]}}; A kaiming-uniform(a=sqrt5) like PEFT, B = 0."""
    out = {}
    c = hw.cfg
    shapes = {"gate_proj": (c["intermediate_size"], c["hidden_size"]), "up_proj": (c["intermediate_size"], c["hidden_size"]),
              "down_proj": (c["hidden_size"], c["intermediate_size"])}
    for i in hw.layers:
        d = {}
        for name in targets:
            fout, fin = shapes[name]
            g = torch.Generator().manual_seed(seed * 100003 + i * 101 + len(d))
            bound = 1.0 / math.sqrt(fin)
            d[name] = [(torch.rand(r, fin, generator=g) * 2 - 1) * bound, torch.zeros(fout, r)]
        out[i] = d
    return out


# ----------------------------------------------------------------------------------------------- sampler
def sampling_logprob(lg, tgt, temp, top_k, top_p):
    """Log-prob of tgt under vLLM's sampling distribution: logits / temperature, then top-k (keep the k largest),
    then top-p on the tempered top-k probabilities (vLLM keeps token i iff the mass of the tokens above it is < p;
    the largest is always kept), renormalised. lg: fp32 logits [n, V] (grad ok).
    A target outside the trainer's own truncated set (its logit sits at the top-k/top-p boundary and fp16
    numerics moved it out; vLLM did sample it, so vLLM had it inside) is scored with the support extended by
    that one token: finite, continuous, and equal to the in-set formula when it is inside.
    Returns (lp [n] with grad, raw lp [n] = log_softmax(lg) at T=1 untruncated, outside [n] bool,
    entropy [n] of the sampling distribution, no grad)."""
    zt = lg.gather(-1, tgt[:, None])[:, 0]
    raw = zt - torch.logsumexp(lg, -1)
    tk = top_k.clone()
    tk[tk <= 0] = lg.shape[-1]
    kmax = int(tk.max())
    tk_res = lg.topk(kmax, -1)
    vals = tk_res.values / temp[:, None]                     # sorted descending, tempered
    with torch.no_grad():
        colk = torch.arange(kmax, device=lg.device)[None, :] < tk[:, None]
        pr = torch.softmax(vals.masked_fill(~colk, float("-inf")), -1)
        keep = colk & ((torch.cumsum(pr, -1) - pr) < top_p[:, None])
        keep[:, 0] = True
        vmin = vals.masked_fill(~keep, float("inf")).min(-1).values
        pk = torch.softmax(vals.masked_fill(~keep, float("-inf")), -1)
        ent = -(pk * torch.log(pk.clamp_min(1e-30))).sum(-1)
    zT = zt / temp
    if kmax * 8 <= lg.shape[-1]:
        # membership by index: the target counts as inside iff it is one of the kept top-k tokens. A value test
        # (zT >= vmin) calls a target that TIES the k-th logit (fp16 logits tie often) inside although topk kept another
        # token of that value: lse would then miss the target and its gradient would go to the wrong token. Outside
        # tokens get the extended-support formula below, which is what vLLM's value-threshold mask (keeps all ties) has.
        outside = ~((tk_res.indices == tgt[:, None]) & keep).any(-1)
    else:   # top-k disabled (every token is a candidate: the index list would be [n, V] int64): value test
        outside = (zT < vmin).detach()
    outside = outside.detach()
    lse = torch.logsumexp(vals.masked_fill(~keep, float("-inf")), -1)
    lse = torch.where(outside, torch.logaddexp(lse, zT), lse)
    return zT - lse, raw, outside, ent


# ----------------------------------------------------------------------------------------------- worker
class Worker:
    """One GPU (or the CPU) running whole samples: layer weights streamed from HostWeights with a one-layer prefetch
    on a side stream; LoRA params + grads resident; lm_head (2.5 GiB) copied in only for the head phase.

    The residual stream ("R", later reused as its own gradient), the layer-input checkpoints ("arena") and the
    recomputed block inputs of the backward ("scratch") are HOST tensors (exact-size, page-locked on CUDA): the device
    holds O(chunk) activations, so the trunk length is bounded by host memory only (host_bytes())."""

    def __init__(self, hw, dev, lora_master, lora_scale, cfg=None, ckpt="cpu", ckpt_every=1, arena_tokens=0):
        """ckpt_every=k keeps every k-th layer input and recomputes the k-1 layers between in backward (`ckpt` is
        accepted for API compatibility: the checkpoints are always in host memory). arena_tokens: pre-size the host
        buffers for trunks of that many tokens."""
        self.hw, self.dev = hw, torch.device(dev)
        self.cpu = self.dev.type == "cpu"
        self.cfg = cfg or Cfg()
        self.ckpt = "cpu"
        self.ckpt_every = ckpt_every
        self.gstats = None
        self.fwd_finite = True  # train_sample: False if lp / the loss were NaN or inf (no backward was run)
        self.dbg_blocks = 0    # debug: backward stops after this many blocks from the top (0 = all): memory/time probes
        # per-block loss-scale retries (grpo_step --block-retries): a block whose backward overflows fp16 is redone at 1/4 of
        # the scale instead of the whole trunk (forward + all blocks). block_retry reserves the gradient snapshot buffer
        # (one more [T, D] host stream); min_loss_scale (set by the caller per trunk, 0 = off) is the lowest scale x factor a
        # block may reach; block_stats is the last trunk's report {"retries": n, "min_factor": f, "blocks": [(block, tries)]}.
        self.block_retry = False
        self.min_loss_scale = 0.0
        self.block_stats = {}
        self._loss_scale = 1.0
        self.gdump = None      # debug: callback(layer_idx, grad wrt that layer's input = the host stream) during backward
        self._bufs = {}
        self.bnd = {}
        self.copy_stream = None if self.cpu else torch.cuda.Stream(self.dev)
        self.resident_limit = int(float(os.environ.get('Q38_RESIDENT_GIB', '0')) * 2**30)
        if self.resident_limit < 0:
            raise ValueError('negative resident weight budget')
        self.resident_bytes = 0
        self._resident = {}
        self.decoded_limit = int(float(os.environ.get('Q38_GPU_DECODED_CACHE_GIB', '0')) * 2**30)
        if self.decoded_limit < 0:
            raise ValueError('negative GPU decoded cache budget')
        self.decoded_bytes = 0
        self._decoded = {}
        self.visit_decode_limit = int(float(os.environ.get('Q38_VISIT_DECODE_GIB', '0')) * 2**30)
        if self.visit_decode_limit < 0:
            raise ValueError('negative layer-visit decode budget')
        self.gpu_checkpoint_limit = int(float(os.environ.get('Q38_GPU_CHECKPOINT_GIB', '0')) * 2**30)
        if self.gpu_checkpoint_limit < 0 or (self.cpu and self.gpu_checkpoint_limit):
            raise ValueError('GPU checkpoint budget requires a CUDA worker')
        self.gpu_stream_limit = int(float(os.environ.get('Q38_GPU_STREAM_GIB', '0')) * 2**30)
        self.gpu_scratch = os.environ.get('Q38_GPU_SCRATCH', '0') == '1'
        if self.gpu_stream_limit < 0 or (self.cpu and self.gpu_stream_limit) or (self.gpu_scratch and not self.gpu_stream_limit):
            raise ValueError('GPU stream budget requires a CUDA worker; scratch requires a positive stream budget')
        self._fin = torch.ones((), dtype=torch.bool, device=self.dev)
        self.final_norm = hw.final_norm.to(self.dev)
        self.lora = {i: {n: (A.detach().float().to(self.dev).clone().requires_grad_(),
                             B.detach().float().to(self.dev).clone().requires_grad_()) for n, (A, B) in d.items()}
                     for i, d in lora_master.items()}
        self.lora_scale = lora_scale
        self.order = sorted(hw.layers)
        if arena_tokens:
            self.reserve(arena_tokens)

    # ---- host buffers
    def host_bytes(self, T, train=True):
        """Page-locked host bytes one trunk of T tokens takes in this worker (train: R/G + checkpoints + scratch)."""
        D, e = self.hw.cfg["hidden_size"], torch.empty(0, dtype=R).element_size()
        n = 1 + (-(-len(self.order) // self.ckpt_every) + max(self.ckpt_every - 1, 0) + int(self.block_retry) if train else 0)
        return n * T * D * e

    def reserve(self, T):
        """Allocate (and register) the host buffers for a trunk of T tokens now."""
        self._host_view("R", 1, T)
        self._arena_view(T)
        if self.ckpt_every > 1:
            self._host_view("scratch", self.ckpt_every - 1, T)
        if self.block_retry:
            self._host_view("gsnap", 1, T)

    def _host_view(self, name, n, T):
        """[n, T, D] view of an exact-size page-locked host buffer `name` ("R": the residual stream, then its gradient;
        "arena": the layer-input checkpoints; "scratch": the recomputed block inputs of the backward), grown on demand."""
        D = self.hw.cfg["hidden_size"]
        need = n * T * D
        buf = self._bufs.get(name)
        if buf is None or buf.numel() < need:
            if buf is not None:
                self._release(name)
            on_gpu = name == 'arena' and self.gpu_checkpoint_limit > 0
            if on_gpu and need * torch.empty((), dtype=R).element_size() > self.gpu_checkpoint_limit:
                raise ValueError('GPU checkpoint budget exceeded')
            stream_gpu = self.gpu_stream_limit > 0 and (name == 'R' or (name == 'scratch' and self.gpu_scratch))
            if stream_gpu:
                held = sum(b.numel() * b.element_size() for key, b in self._bufs.items()
                           if key in ('R', 'scratch') and b.device.type == 'cuda')
                if held + need * torch.empty((), dtype=R).element_size() > self.gpu_stream_limit:
                    raise ValueError('GPU stream budget exceeded')
                on_gpu = True
            buf = torch.empty(need, dtype=R, device=self.dev if on_gpu else 'cpu')
            if not self.cpu and not on_gpu:
                _register(buf, portable=False)
            self._bufs[name] = buf
        return buf[:need].view(n, T, D)

    def _arena_view(self, T):
        return self._host_view("arena", -(-len(self.order) // self.ckpt_every), T)

    def _release(self, name):
        buf = self._bufs.pop(name, None)
        if buf is not None and not self.cpu and buf.device.type == 'cpu':
            torch.cuda.synchronize(self.dev)
            torch.cuda.cudart().cudaHostUnregister(buf.data_ptr())

    def release_host(self):
        """Free the host buffers (a trunk's R / checkpoints / scratch) and the recorded GDN states."""
        self.bnd = {}
        for name in list(self._bufs):
            self._release(name)

    def close(self):
        """Unregister the host buffers (a freed-but-registered range makes the next cudaHostRegister fail)."""
        self.release_host()
        self._resident.clear()
        self.resident_bytes = 0
        self._decoded.clear()
        self.decoded_bytes = 0

    def __del__(self):
        try:
            self.close()
        except Exception:
            pass

    def _sync(self):
        if not self.cpu:
            torch.cuda.current_stream(self.dev).synchronize()

    @property
    def qblock(self):
        """Attention query block (tokens); the driver halves it after a CUDA OOM and retries (sticky per worker)."""
        return self.cfg.qblock

    @qblock.setter
    def qblock(self, v):
        self.cfg.qblock = v

    def params(self):
        """LoRA leaf tensors in the fixed order: layers ascending, modules sorted by name, then [A, B]."""
        return [p for i in sorted(self.lora) for n in sorted(self.lora[i]) for p in self.lora[i][n]]

    def set_params(self, master):
        with torch.no_grad():
            for i, d in master.items():
                for n, (A, B) in d.items():
                    self.lora[i][n][0].copy_(A)
                    self.lora[i][n][1].copy_(B)

    def _fetch(self, i):
        sh = self.hw.layers[i]
        if self.cpu:
            return sh.views(sh.buf), None
        if i in self._resident:
            return self._resident[i]
        with torch.cuda.stream(self.copy_stream):
            base = sh.buf.to(self.dev, non_blocking=True)
            ev = torch.cuda.Event()
            ev.record(self.copy_stream)
        fetched = (sh, base), ev
        if sh.nbytes <= self.resident_limit - self.resident_bytes:
            self._resident[i] = fetched
            self.resident_bytes += sh.nbytes
        return fetched

    def _layer(self, i, fetched):
        t, ev = fetched
        if not self.cpu:
            cur = torch.cuda.current_stream(self.dev)
            cur.wait_event(ev)
            sh, base = t
            base.record_stream(cur)
            t = sh.views(base)
        if self.decoded_limit and not self.cpu and getattr(self.hw, 'is_mixed', False):
            from mixed_primitives import decode_nvfp4_rows, decode_fp8_rows
            # Leave room for the high-reuse vocabulary head when the configured
            # budget can hold it. Smaller budgets remain useful for projections.
            head = getattr(self.hw, 'mixed_head', None)
            head_need = 0
            if head is not None and ('head', 'weight') not in self._decoded:
                _, shape, _, _ = head.meta['weight']
                head_need = shape[0] * shape[1] * 4
                if head_need > self.decoded_limit:
                    head_need = 0
            for name in sorted(t):
                if not name.endswith('.input_scale'):
                    continue
                key = name[:-len('.input_scale')]
                cache_key = (i, key)
                if key + '.decoded' in t:
                    continue
                if cache_key not in self._decoded:
                    w = t[key + '.weight']
                    nv = key + '.weight_scale_2' in t
                    need = w.shape[0] * w.shape[1] * (2 if nv else 1) * 2
                    if need > self.decoded_limit - self.decoded_bytes - head_need:
                        continue
                    if nv:
                        decoded = decode_nvfp4_rows(w, t[key + '.weight_scale'], t[key + '.weight_scale_2'],
                                                    0, w.shape[0], validated=True)
                    else:
                        decoded = decode_fp8_rows(w, t[key + '.weight_scale'], 0, w.shape[0], validated=True)
                    self._decoded[cache_key] = decoded
                    self.decoded_bytes += need
                t[key + '.decoded'] = self._decoded[cache_key]
        if self.visit_decode_limit and not self.cpu and getattr(self.hw, 'is_mixed', False):
            from mixed_primitives import decode_nvfp4_rows, decode_fp8_rows
            used = 0
            names = [name[:-len('.input_scale')] for name in t if name.endswith('.input_scale')]
            # Prefer MLP projections because their row chunks revisit weights often.
            for key in sorted(names, key=lambda name: (not name.startswith('mlp.'), name)):
                if key + '.decoded' in t:
                    continue
                w = t[key + '.weight']
                nv = key + '.weight_scale_2' in t
                width = w.shape[1] * (2 if nv else 1)
                need = w.shape[0] * width * 2
                if need > self.visit_decode_limit - used:
                    continue
                decoded = torch.empty((w.shape[0], width), dtype=torch.float16, device=self.dev)
                for start in range(0, w.shape[0], 1024):
                    end = min(start + 1024, w.shape[0])
                    if nv:
                        rows = decode_nvfp4_rows(w, t[key + '.weight_scale'], t[key + '.weight_scale_2'],
                                                 start, end, validated=True)
                    else:
                        rows = decode_fp8_rows(w, t[key + '.weight_scale'], start, end, validated=True)
                    decoded[start:end].copy_(rows)
                t[key + '.decoded'] = decoded
                used += need
        lora = {n: (A, B, self.lora_scale) for n, (A, B) in self.lora.get(i, {}).items()}
        L = make_layer(i, self.hw.types[i], t, lora, self.cfg)
        L.fin = self._fin
        return L

    @torch.no_grad()
    def forward(self, ids, keep=True, stats=None):
        """Returns (R [T,D] host stream = the final residual, saved checkpoints {layer: host tensor}, rope). With
        keep, the GDN boundary states of every layer are recorded in self.bnd for backward."""
        ids = torch.as_tensor(ids)
        T = len(ids)
        rope = rope_tables(T, self.dev)
        Rb = self._host_view("R", 1, T)[0]
        for s in range(0, T, 8192):
            Rb[s:s + 8192].copy_(self.hw.embed[ids[s:s + 8192]])
        self.bnd = {}
        saved = {}
        arena = self._arena_view(T) if keep else None
        nxt = self._fetch(self.order[0])
        for n, i in enumerate(self.order):
            L = self._layer(i, nxt)
            if n + 1 < len(self.order):
                nxt = self._fetch(self.order[n + 1])
            if keep and n % self.ckpt_every == 0:
                self._sync()
                buf = arena[n // self.ckpt_every]
                buf.copy_(Rb)
                saved[i] = buf
            L.forward(Rb, Rb, rope, self.bnd if keep else None)
            if stats is not None:
                self._sync()
                mx, fin = 0.0, True
                for s in range(0, T, 65536):
                    c = Rb[s:s + 65536].float()
                    mx, fin = max(mx, c.abs().max().item()), fin and bool(torch.isfinite(c).all())
                stats.append((i, mx, fin))
            del L
        self._sync()
        return Rb, saved, rope

    def head(self, h, pos, tgt, loss_fn=None, loss_scale=1.0, samp=None):
        """h: the host stream [T,D] (the final residual). Logits only at hidden rows `pos` (duplicates allowed), in
        chunks (never T x 248k); tgt = the token predicted at each. samp=None: lp = raw log_softmax (T=1, untruncated);
        loss_fn(lp, s, e) -> scalar. samp=(temperature [n], top_k [n], top_p [n]) per entry: lp = log-prob under the
        sampler's distribution (sampling_logprob); loss_fn(lp, s, e, raw) also gets the raw lp. self.head_aux =
        {"raw", "outside", "entropy"}. With loss_fn, h is overwritten IN PLACE by the gradient wrt the final residual
        times loss_scale (zero except at the loss rows) and returned as g; else g is None.
        Returns (g, logprobs fp32; loss)."""
        dev = self.dev
        pc = torch.as_tensor(pos).cpu()
        tgt = torch.as_tensor(tgt).to(dev)
        lps, raws, outs, ents, tot, gxs = [], [], [], [], 0.0, []
        if getattr(self.hw, 'is_mixed', False):
            from mixed_primitives import MixedLinear, decode_nvfp4_rows
            head_buf = self.hw.mixed_head.buf.to(dev, non_blocking=True)
            head = self.hw.mixed_head.views(head_buf)
            key = ('head', 'weight')
            w = head['weight']
            need = w.shape[0] * w.shape[1] * 4
            if key not in self._decoded and self.decoded_limit and need <= self.decoded_limit - self.decoded_bytes:
                decoded = torch.empty((w.shape[0], w.shape[1] * 2), dtype=torch.float16, device=dev)
                for start in range(0, w.shape[0], 1024):
                    end = min(start + 1024, w.shape[0])
                    decoded[start:end].copy_(decode_nvfp4_rows(w, head['weight_scale'], head['weight_scale_2'],
                                                               start, end, validated=True))
                self._decoded[key] = decoded
                self.decoded_bytes += need
            full_head = os.environ.get('Q38_DENSE_HEAD_FUSED', '0') == '1'
            if full_head and key not in self._decoded:
                raise ValueError('fused dense head requires enough decoded GPU cache for the full head')
            lm_head = MixedLinear(head['weight'], head['weight_scale'], head['input_scale'], 'nvfp4',
                                  head['weight_scale_2'], rows=w.shape[0] if full_head else 1024,
                                  validated=True, decoded=self._decoded.get(key))
        else:
            lm_head = self.hw.lm_head.to(dev, non_blocking=True)
        self._sync()
        for s in range(0, len(pc), self.cfg.head_chunk):
            p = pc[s:s + self.cfg.head_chunk]
            hp = p.to(h.device)
            t = tgt[s:s + self.cfg.head_chunk]
            with torch.set_grad_enabled(loss_fn is not None):
                x = h.index_select(0, hp).to(dev).requires_grad_(loss_fn is not None)
                normalized = rms(x, self.final_norm, self.hw.eps, out=H)
                lg = (lm_head(normalized) if getattr(self.hw, 'is_mixed', False)
                      else normalized @ lm_head.t()).float()
                if samp is None:
                    lp = torch.log_softmax(lg, -1).gather(-1, t[:, None])[:, 0]
                    raw, out, ent = lp, None, None
                else:
                    sl = slice(s, s + len(p))
                    lp, raw, out, ent = sampling_logprob(lg, t, samp[0][sl], samp[1][sl], samp[2][sl])
                del lg
                if loss_fn is not None:
                    loss = loss_fn(lp, s, s + len(p)) if samp is None else loss_fn(lp, s, s + len(p), raw.detach())
                    (loss * loss_scale).backward()
                    gxs.append((hp, x.grad.to(h.device)))
                    tot += float(loss.detach())
            lps.append(lp.detach())
            raws.append(raw.detach())
            if out is not None:
                outs.append(out)
                ents.append(ent)
        del lm_head
        g = None
        if loss_fn is not None:
            h.zero_()
            for p, gx in gxs:
                h.index_add_(0, p, gx)
            g = h
        self.head_aux = {"raw": torch.cat(raws), "outside": torch.cat(outs) if outs else None,
                         "entropy": torch.cat(ents) if ents else None}
        return g, torch.cat(lps), tot

    def backward(self, saved, rope, g):
        """Blocks of ckpt_every layers in reverse: recompute the block's forward (no grad) to get each layer's input,
        back-prop layer by layer. g is the host gradient stream [T,D] (from head()), consumed: updated in place.
        Device residency is independent of k and of T beyond the layer's own K/V (+ fp32 dK/dV): weights of two
        layers (streamed per visit with a one-visit lookahead) and O(chunk) activations. The block's checkpoint is
        the arena entry; the recomputed block inputs go to a host scratch ([k-1, T, D]), so the layer methods only
        ever read host streams (src) and read/write the gradient stream in row chunks.
        Returns False if a non-finite gradient was seen (the caller retries with a smaller loss scale)."""
        if isinstance(g, list):
            g = g.pop()
        if self.block_retry and self.min_loss_scale > 0 and not self.dbg_blocks and self.gdump is None and self.gstats is None:
            return self._backward_blocks(saved, rope, g)
        k = self.ckpt_every
        lowest = min([i for i in self.order if self.lora.get(i)], default=self.order[0])   # nothing below trains
        blocks = [self.order[s:s + k] for s in range(0, len(self.order), k)]
        blocks = [b for b in blocks if b[-1] >= lowest][::-1]
        visits = []     # layer visits in execution order: per block the recompute of blk[:-1], then the backwards
        for bn, blk in enumerate(blocks):
            visits += [("f", i, bn) for i in blk[:-1]]
            visits += [("b", i, bn) for i in reversed(blk) if i >= lowest]
        T = g.shape[0]
        scratch = self._host_view("scratch", k - 1, T) if k > 1 else None
        self._fin.fill_(True)
        nxt = self._fetch(visits[0][1])
        cur_bn, h0 = -1, None
        for n, (kind, i, bn) in enumerate(visits):
            blk = blocks[bn]
            j = blk.index(i)
            if bn != cur_bn:
                if cur_bn >= 0 and not bool(self._fin):
                    return False
                if self.dbg_blocks and bn >= self.dbg_blocks:
                    self._sync()
                    return bool(self._fin)
                cur_bn, h0 = bn, saved.pop(blk[0])               # h0: the block's checkpoint (host)
            L = self._layer(i, nxt)
            if n + 1 < len(visits):
                nxt = self._fetch(visits[n + 1][1])
            x = h0 if j == 0 else scratch[j - 1]                 # the input of blk[j]
            if kind == "f":
                L.forward(x, scratch[j], rope, None)             # -> the input of blk[j + 1]
            else:
                if i == lowest:
                    L.mlp_only_backward(x, g, rope)
                    self._sync()
                    return bool(self._fin)
                L.backward(x, g, rope, self.bnd)
                if self.gdump is not None:
                    self._sync()
                    self.gdump(i, g)
                if self.gstats is not None:   # debug: per-layer gradient profile
                    self._sync()
                    tn = torch.cat([g[s:s + 16384].float().norm(dim=-1) for s in range(0, T, 16384)])
                    self.gstats.append((i, tn.norm().item(), int(tn.argmax()), tn.max().item(), tn[:4].tolist()))
            del L
        self._sync()
        return bool(self._fin)

    # ---- per-block loss-scale retries
    def _walk(self, blk, visits, h0, scratch, rope, g, lowest):
        """Execute `visits` ((kind, layer) of one block: "f" = recompute the layer forward into scratch, "b" = back-prop it
        into g) with a one-visit weight lookahead. The lowest trainable layer only back-props its MLP."""
        if not visits:
            return
        nxt = self._fetch(visits[0][1])
        for n, (kind, i) in enumerate(visits):
            j = blk.index(i)
            L = self._layer(i, nxt)
            if n + 1 < len(visits):
                nxt = self._fetch(visits[n + 1][1])
            x = h0 if j == 0 else scratch[j - 1]
            if kind == "f":
                L.forward(x, scratch[j], rope, None)
            elif i == lowest:
                L.mlp_only_backward(x, g, rope)
            else:
                L.backward(x, g, rope, self.bnd)
            del L

    def _rows(self, fn, *streams, chunk=16384):
        """fn(s, e, [rows s:e of each host stream, on the device]) for every row chunk."""
        T = streams[0].shape[0]
        for s in range(0, T, chunk):
            e = min(T, s + chunk)
            fn(s, e, [_ld(t, s, e, self.dev) for t in streams])

    def _g_finite(self, g):
        ok = torch.ones((), dtype=torch.bool, device=self.dev)

        def chk(s, e, xs):
            nonlocal ok
            ok &= torch.isfinite(xs[0]).all()
        self._rows(chk, g)
        return bool(ok)

    def _backward_blocks(self, saved, rope, g):
        """Worker.backward with per-block retries. The gradient stream g carries loss_scale x f, f = 4^-n after n block
        retries. Before each block's backward g is copied to a host snapshot; if the block overflows (a non-finite gradient
        chunk, or a non-finite LoRA gradient of the block's layers) g is restored from the snapshot, multiplied by 1/4 (an
        exact power of two) and only that block is redone: its LoRA grads (taken in isolation) are discarded, and a block that
        succeeds at factor f contributes grad / f, i.e. in units of the loss_scale the trunk was submitted at. The factor
        stays lowered for the blocks below (their g is /4 as well). A block may be redone while loss_scale x f / 4 >=
        self.min_loss_scale; beyond that (or when the gradient entering the first block is already non-finite) the trunk
        fails and the caller retries it whole. Returns the same as backward; block_stats reports what happened."""
        k = self.ckpt_every
        lowest = min([i for i in self.order if self.lora.get(i)], default=self.order[0])
        blocks = [self.order[s:s + k] for s in range(0, len(self.order), k)]
        blocks = [b for b in blocks if b[-1] >= lowest][::-1]
        T = g.shape[0]
        scratch = self._host_view("scratch", k - 1, T) if k > 1 else None
        snap = self._host_view("gsnap", 1, T)[0]
        stats = self.block_stats = dict(retries=0, min_factor=1.0, blocks=[])
        if not self._g_finite(g):
            return False        # the head's gradient already overflowed: no block scale helps, the trunk is retried
        S0, f = self._loss_scale, 1.0
        self._cur_f = f
        for bn, blk in enumerate(blocks):
            h0 = saved.pop(blk[0])
            bl = [i for i in blk if i >= lowest]
            self._walk(blk, [("f", i) for i in blk[:-1]], h0, scratch, rope, g, lowest)
            params = [p for i in bl for n in sorted(self.lora.get(i, {})) for p in self.lora[i][n]]
            tries = 0
            while True:
                can_retry = S0 * f * 0.25 >= self.min_loss_scale * (1 - 1e-9)
                if can_retry:
                    self._rows(lambda s, e, xs: _st(snap, s, e, xs[0]), g)
                old = [p.grad for p in params]
                for p in params:
                    p.grad = None
                self._fin.fill_(True)
                self._walk(blk, [("b", i) for i in reversed(bl)], h0, scratch, rope, g, lowest)
                self._sync()
                fin = bool(self._fin)
                if fin:
                    gs = [p.grad for p in params if p.grad is not None]
                    fin = not gs or bool(torch.stack([torch.isfinite(x).all() for x in gs]).all())
                if fin:
                    for p, o in zip(params, old):
                        if p.grad is None:
                            p.grad = o
                        else:
                            if f != 1.0:
                                p.grad.mul_(1.0 / f)
                            if o is not None:
                                p.grad.add_(o)
                    break
                for p, o in zip(params, old):
                    p.grad = o
                if not can_retry:
                    return False
                tries += 1
                f *= 0.25
                self._cur_f = f
                self._rows(lambda s, e, xs: _st(g, s, e, xs[0] * 0.25), snap)
                self._sync()
                stats["retries"] += 1
                stats["min_factor"] = f
            stats["blocks"].append((bn, tries))
        self._sync()
        return True

    def logprobs(self, ids, pos, stats=None, samp=None):
        """No-grad logprobs of ids[p+1] at positions pos (trainer side of the trainer/vLLM mismatch metric).
        samp=None: raw log_softmax (what vLLM's prompt_logprobs reports); else the sampling distribution."""
        ids = torch.as_tensor(ids)
        h, _, _ = self.forward(ids, keep=False, stats=stats)
        pos = torch.as_tensor(pos)
        return self.head(h, pos, ids[pos + 1], samp=samp)[1]

    def train_sample(self, ids, pos, tgt, loss_fn, loss_scale, samp=None):
        """Forward + head loss + backward for one trunk; LoRA .grad accumulates (times loss_scale). Loss rows are
        the hidden states at `pos` predicting `tgt`. Returns (ok, detached logprobs at pos, loss)."""
        self.fwd_finite = True
        self._loss_scale, self.block_stats = float(loss_scale), {}
        h, saved, rope = self.forward(torch.as_tensor(ids), keep=True)
        g, lp, loss = self.head(h, torch.as_tensor(pos), torch.as_tensor(tgt), loss_fn, loss_scale, samp)
        del h
        if not (math.isfinite(loss) and bool(torch.isfinite(lp).all())):
            # NaN / inf out of the forward (or the loss): every backward would be non-finite at any loss scale, so do not
            # run it (a retry loop on lower scales would only burn passes). The caller checks `fwd_finite`.
            self.fwd_finite = False
            del g
            self.bnd = {}
            return False, lp, loss
        ok = self.backward(saved, rope, [g])
        del g
        self.bnd = {}
        return ok, lp, loss

    # ---- the sibling's (Gemma) names, trunk only: `tree` must be None or a trivial Tree(L, [])
    def trunk_logprobs(self, ids, hidx, tgt, samp=None):
        """No-grad logprobs of tgt predicted from hidden rows hidx. Returns (lp, aux), aux = self.head_aux =
        {"raw", "outside", "entropy"} (outside/entropy are None when samp is None)."""
        h, _, _ = self.forward(torch.as_tensor(ids), keep=False)
        _, lp, _ = self.head(h, torch.as_tensor(hidx, device=self.dev), torch.as_tensor(tgt, device=self.dev),
                             samp=samp)
        return lp, self.head_aux

    def tree_logprobs(self, ids, tree, hidx, tgt, samp=None):
        assert tree is None or not tree.branches, "v1 trains one trunk per conversation: no tree branches"
        return self.trunk_logprobs(ids, hidx, tgt, samp)

    def train_tree(self, ids, tree, hidx, tgt, loss_fn, loss_scale, samp=None):
        assert tree is None or not tree.branches, "v1 trains one trunk per conversation: no tree branches"
        return self.train_sample(ids, hidx, tgt, loss_fn, loss_scale, samp)


class Tree:
    """Stand-in for the sibling's tree-packing descriptor; only the trivial (single trunk) tree exists here."""

    def __init__(self, L=None, branches=()):
        self.L, self.branches = L, list(branches)


def warmup(wk, T=640, strict=False):
    """Compile/autotune every Triton kernel on wk's device (fla fwd/bwd, FP8 dequant) with one tiny training pass.
    Call it SERIALLY, one worker at a time, before the worker threads start (concurrent first-time autotune on one
    process races), then LoRA grads are cleared. Costs ~1 min on a cold Triton cache, seconds on a warm one."""
    ids = torch.randint(1000, 5000, (T,), generator=torch.Generator().manual_seed(0))
    pos = torch.arange(T - 1)

    def loss_fn(lp, s, e, raw=None):
        return -lp.mean()

    ok, _, _ = wk.train_sample(ids, pos, ids[1:], loss_fn, 1.0, None)
    if strict and not ok:
        raise RuntimeError('partial warmup produced nonfinite values')
    for p in wk.params():
        p.grad = None
    if wk.dev.type == "cuda":
        torch.cuda.synchronize(wk.dev)


def warmup_partial(wk, T=640):
    """Warm representative attention/GDN/head kernels, restoring all worker state."""
    from warmup_policy import partial_layers
    order = wk.order
    selected = partial_layers(order, wk.hw.types)
    had_aux = hasattr(wk, 'head_aux')
    prior_aux = getattr(wk, 'head_aux', None)
    try:
        wk.order = selected
        warmup(wk, T=T, strict=True)
    finally:
        wk.order = order
        for p in wk.params():
            p.grad = None
        wk.release_host()
        wk.fwd_finite = True
        wk.block_stats = {}
        wk._loss_scale = 1.0
        if had_aux:
            wk.head_aux = prior_aux
        elif hasattr(wk, 'head_aux'):
            del wk.head_aux
        if wk.dev.type == 'cuda':
            torch.cuda.synchronize(wk.dev)
