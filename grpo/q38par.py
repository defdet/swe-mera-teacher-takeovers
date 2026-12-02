"""Intra-host token parallelism for one long trunk: a ParGroup of n Workers (one per GPU, one thread each) trains ONE
trunk by cutting its tokens into n contiguous segments (cost-balanced: attention is quadratic) and running the layers as a
wavefront pipeline. Default-off, additive: q38model.py is not touched, ParGroup has the Worker's training interface
(train_tree / train_sample / trunk_logprobs / params / set_params / reserve / release_host / host_bytes / qblock ...).

Dependencies (segment g = rows [s_g, e_g)):
  forward   GDN layer l : segment g needs the conv context + recurrent state at the end of segment g-1 (posted by g-1 when its
                          scan of layer l is done); attention layer l : g needs the K/V of segments < g at layer l. Every
                          segment writes its K/V rows into a permanent per-attention-layer host store right after its K/V
                          projection, so g only waits for that early post. Everything else (norms, MLPs, projections) is local.
  head      on the leader, over the whole final stream (tiny next to the trunk).
  backward  recompute visits (R) need nothing from other segments: GDN uses the incoming state recorded by the forward pass,
            attention reads K/V from the store. Backward visits (B): GDN layer l : g needs (dtail, dS), the gradient of the
            conv context and the state entering segment g+1, posted at the end of g+1's visit; attention layer l : the
            query-block loop is local, then the dK/dV of the keys flow down a chain: g+1 adds its fp32 contributions for
            keys [0, s_{g+1}) into a host accumulator slot, g reads its own keys' sum from it, adds its own contributions
            for keys [0, s_g), and so on (slots form a ring over the attention layers; segment 0 frees a slot).
  LoRA grads every member accumulates its own (it has its own LoRA copy on its GPU); they are summed into the leader's
            .grad at the end, so the group looks like one Worker to the caller.
Segment boundaries are multiples of lcm(gdn_seg, qb(T)), so every member walks the same sub-segment / query-block grid as
a single Worker would: the numerics are those of the single-GPU path up to summation order.
Host memory per token (on top of Worker.host_bytes): the K/V store (n_attn x 4 KB) + the dK/dV ring (slots x 8 KB).
Tested against the single Worker on the real FP8 layers: tests/test_par_cpu.py (CPU threads) and tests/test_par_gpu.py.
"""
import contextlib
import math
import threading
import time

import torch

import q38model as M
from q38model import H, R, _ld, _st, rope_tables

COST_A, COST_B = 7.37e-3, 7.4e-8      # seconds per token / per token^2 of a single-GPU trunk pass (plan.py's fit)
DKV_CHUNK = 4096                       # rows per host<->device transfer in the dK/dV chain
ALIGN = 1024                           # default segment-boundary grid (tokens)


class _Abort(Exception):
    """Raised inside a member thread when the run was aborted (another member failed / saw a non-finite gradient)."""


class _Sync:
    """Posted values keyed by tuples, one condition variable. wait() raises _Abort once abort is set."""

    def __init__(self):
        self.cv = threading.Condition()
        self.d = {}
        self.abort = None

    def post(self, key, val=True):
        with self.cv:
            self.d[key] = val
            self.cv.notify_all()

    def wait(self, key):
        with self.cv:
            while key not in self.d:
                if self.abort:
                    raise _Abort(self.abort)
                self.cv.wait(0.5)
            return self.d[key]

    def set_abort(self, why):
        with self.cv:
            if not self.abort:
                self.abort = why
            self.cv.notify_all()

    def check(self):
        if self.abort:
            raise _Abort(self.abort)


def _dev(dev):
    return torch.cuda.device(dev) if dev.type == "cuda" else contextlib.nullcontext()


def _lcm(a, b):
    return a * b // math.gcd(a, b)


class ParGroup:
    """See the module docstring. devs: list of device strings ("cuda:4", "cuda:5" / "cpu" x n); devs[0] is the leader
    (it runs the head and owns the .grad the caller reads)."""

    def __init__(self, hw, devs, lora_master, lora_scale, cfg=None, ckpt="cpu", ckpt_every=1, arena_tokens=0,
                 cost=(COST_A, COST_B), align=ALIGN):
        """align: segment boundaries are multiples of this many tokens (None: lcm(gdn_seg, qb(T)) = exactly the single
        Worker's sub-segment / query-block grid, bitwise identical logprobs; the default 1024 balances better: the grid of
        16384 would cut a 32k trunk 16k + 16k instead of 19k + 13k, and any alignment is correct, only rounding differs)."""
        self.align = align
        self.hw = hw
        self.cfg = cfg or M.Cfg()
        self.ckpt_every = ckpt_every
        self.cost = cost
        self.workers = [M.Worker(hw, d, lora_master, lora_scale, cfg=self.cfg, ckpt_every=ckpt_every) for d in devs]
        self.leader = self.workers[0]
        self.dev, self.cpu = self.leader.dev, self.leader.cpu
        self.order = self.leader.order
        self.lora, self.lora_scale = self.leader.lora, lora_scale
        self.fwd_finite = True
        self.head_aux = None
        self._bufs = {}
        self.bnd = {}
        self.attn_ix = {i: n for n, i in enumerate(i for i in self.order if hw.types[i] == "full_attention")}
        self.nA = len(self.attn_ix)
        self.slots = min(max(self.nA, 1), -(-len(self.workers) // 4) + 2)
        if arena_tokens:
            self.reserve(arena_tokens)

    # ---- Worker-compatible surface
    @property
    def qblock(self):
        return self.cfg.qblock

    @qblock.setter
    def qblock(self, v):
        self.cfg.qblock = v

    def params(self):
        return self.leader.params()

    def set_params(self, master):
        for w in self.workers:
            w.set_params(master)

    def host_bytes(self, T, train=True):
        """Page-locked host bytes of one trunk: the single Worker's streams + the K/V store + the dK/dV ring."""
        D = self.hw.cfg["hidden_size"]
        e = torch.empty(0, dtype=R).element_size()
        n = 1 + (-(-len(self.order) // self.ckpt_every) + max(self.ckpt_every - 1, 0) if train else 0)
        b = n * T * D * e
        b += self.nA * 2 * T * 4 * 256 * torch.empty(0, dtype=H).element_size()
        if train and len(self.workers) > 1:
            b += self.slots * 2 * T * 4 * 256 * 4
        return b

    @staticmethod
    def extra_bytes_per_token(n_members, n_attn=16, itemsize=2):
        """The group's host bytes per token beyond a single Worker (planner input): the K/V store of every attention layer
        + the dK/dV ring (slots x 8 KB) when there is more than one member."""
        b = n_attn * 2 * 4 * 256 * itemsize
        if n_members > 1:
            b += min(n_attn, -(-n_members // 4) + 2) * 2 * 4 * 256 * 4
        return b

    def _hv(self, name, shape, dtype):
        """Exact-size page-locked host buffer `name` viewed as `shape`, grown on demand (registered portable: every GPU
        context of the process sees it as pinned)."""
        need = 1
        for x in shape:
            need *= x
        buf = self._bufs.get(name)
        if buf is None or buf.numel() < need or buf.dtype != dtype:
            if buf is not None:
                self._release(name)
            buf = torch.empty(need, dtype=dtype)
            if not self.cpu:
                M._register(buf, portable=True)
            self._bufs[name] = buf
        return buf[:need].view(*shape)

    def _release(self, name):
        buf = self._bufs.pop(name, None)
        if buf is not None and not self.cpu:
            for w in self.workers:
                torch.cuda.synchronize(w.dev)
            torch.cuda.cudart().cudaHostUnregister(buf.data_ptr())

    def reserve(self, T):
        D = self.hw.cfg["hidden_size"]
        k = self.ckpt_every
        self._hv("R", (T, D), R)
        self._hv("arena", (-(-len(self.order) // k), T, D), R)
        if k > 1:
            self._hv("scratch", (k - 1, T, D), R)
        if self.nA:
            self._hv("kv", (self.nA, 2, T, 4, 256), H)
        if len(self.workers) > 1 and self.nA:
            self._hv("dkv", (self.slots, 2, T, 4, 256), torch.float32)

    def release_host(self):
        self.bnd = {}
        for name in list(self._bufs):
            self._release(name)
        for w in self.workers:
            w.release_host()

    def close(self):
        self.release_host()

    def __del__(self):
        try:
            self.close()
        except Exception:
            pass

    # ---- segmentation
    def segments(self, T):
        """Contiguous cost-balanced token segments (<= one per worker), boundaries on the sub-segment / query-block grid."""
        a, b = self.cost
        A = self.align or _lcm(self.cfg.gdn_seg, self.cfg.qb(T))
        n = len(self.workers)
        tot = a * T + b * T * T
        cuts = [0]
        for j in range(1, n):
            x = (-a + math.sqrt(a * a + 4 * b * tot * j / n)) / (2 * b)
            c = max(int(round(x / A)) * A, cuts[-1] + A)
            if c >= T:
                break
            cuts.append(c)
        cuts.append(T)
        return list(zip(cuts[:-1], cuts[1:]))

    # ---- running a phase on all members
    def _run(self, fn, m, sy):
        """fn(g) for g in range(m): g >= 1 in threads, 0 in the caller's. The first real exception is re-raised after
        every thread ended (the others are woken through the abort flag)."""
        errs = []

        def body(g):
            try:
                with _dev(self.workers[g].dev):
                    fn(g)
            except _Abort:
                pass
            except BaseException as e:   # noqa: BLE001 - re-raised below
                errs.append(e)
                sy.set_abort("error")
        ths = [threading.Thread(target=body, args=(g,), daemon=True) for g in range(1, m)]
        for t in ths:
            t.start()
        body(0)
        for t in ths:
            t.join()
        if errs:
            raise errs[0]

    # ---- the visits (all work on rows [s, e) of the shared host streams)
    @torch.no_grad()
    def _gdn_fwd(self, run, g, L, src, dst, s, e, keep, post):
        """GDN layer over the segment. Incoming (ctx, state) is waited for (post=True: the F pass) or taken from the
        recorded boundaries (R visits). Returns nothing; posts the outgoing state in the F pass."""
        dev, sg = L.dev, self.cfg.gdn_seg
        if g == 0:
            ctx, S0 = torch.zeros(3, L.C, device=dev, dtype=H), None
        else:
            if post:
                inc = run.sy.wait(("gf", L.idx, g - 1))
                if keep:
                    self.bnd[(L.idx, s)] = inc      # recorded for the backward / recompute visits
            else:
                inc = self.bnd[(L.idx, s)]
            ctx, S0 = inc[0].to(dev), inc[1].to(dev)
        subs = [(a, min(e, a + sg)) for a in range(s, e, sg)]
        for si, (a, b) in enumerate(subs):
            o, ctx, S0 = L._seg(_ld(src, a, b, dev), ctx, S0)
            L._mlp_add_(o)
            _st(dst, a, b, o)
            if keep and si + 1 < len(subs):
                self.bnd[(L.idx, subs[si + 1][0])] = (ctx.cpu(), S0.cpu())
            del o
        if post:
            run.sy.post(("gf", L.idx, g), (ctx.cpu(), S0.cpu()))

    def _kv_keys(self, run, L, wk, e):
        """K/V of keys [0, e) from the store, on the device."""
        a = self.attn_ix[L.idx]
        k = torch.empty(e, 4, 256, device=L.dev, dtype=H)
        v = torch.empty(e, 4, 256, device=L.dev, dtype=H)
        for r in range(0, e, 32768):
            q = min(e, r + 32768)
            k[r:q].copy_(run.kv[a, 0, r:q], non_blocking=True)
            v[r:q].copy_(run.kv[a, 1, r:q], non_blocking=True)
        return k, v

    @torch.no_grad()
    def _attn_fwd(self, run, g, L, wk, src, dst, s, e, first):
        """Attention layer over the segment's query blocks. first: the F pass (compute + store own K/V, wait for the
        earlier segments' K/V); else (recompute) everything is already in the store."""
        dev, N = L.dev, run.T
        qb = self.cfg.qb(N)
        a = self.attn_ix[L.idx]
        cos, sin = run.rope[wk]
        if first:
            k = torch.empty(e, 4, 256, device=dev, dtype=H)
            v = torch.empty(e, 4, 256, device=dev, dtype=H)
            for r in range(s, e, qb):
                q = min(e, r + qb)
                k[r:q], v[r:q] = L._kv_rows(_ld(src, r, q, dev), cos[r:q], sin[r:q])
            run.kv[a, 0, s:e].copy_(k[s:e], non_blocking=True)
            run.kv[a, 1, s:e].copy_(v[s:e], non_blocking=True)
            wk._sync()
            run.sy.post(("kv", a, g))
            for j in range(g):
                run.sy.wait(("kv", a, j))
            for r in range(0, s, 32768):
                q = min(s, r + 32768)
                k[r:q].copy_(run.kv[a, 0, r:q], non_blocking=True)
                v[r:q].copy_(run.kv[a, 1, r:q], non_blocking=True)
        else:
            k, v = self._kv_keys(run, L, wk, e)
        for r in range(s, e, qb):
            q = min(e, r + qb)
            hc = _ld(src, r, q, dev)
            hc += L._qattn_h(hc, k[:q], v[:q], cos[r:q], sin[r:q], r).to(R)
            L._mlp_add_(hc)
            _st(dst, r, q, hc)
            del hc

    def _gdn_bwd(self, run, g, L, src, G, s, e):
        dev, sg = L.dev, self.cfg.gdn_seg
        subs = [(a, min(e, a + sg)) for a in range(s, e, sg)]
        last = g == run.m - 1
        gtail = dS = None
        if not last:
            gt, ds = run.sy.wait(("gb", L.idx, g + 1))
            gtail, dS = gt.to(dev), ds.to(dev)
        for si in range(len(subs) - 1, -1, -1):
            a, b = subs[si]
            with torch.enable_grad():
                hs = _ld(src, a, b, dev).requires_grad_()
                if a == 0:
                    ctx, S0 = torch.zeros(3, L.C, device=dev, dtype=H), None
                else:
                    c, st = self.bnd[(L.idx, a)]
                    ctx = c.to(dev).clone().requires_grad_()
                    S0 = st.to(dev).clone().requires_grad_()
                h_mid, tail, S1 = L._seg(hs, ctx, S0)
                gs = _ld(G, a, b, dev)
                L._mlp_backward_(h_mid.detach(), gs)
                if si == len(subs) - 1 and last:
                    h_mid.backward(gs)
                else:
                    torch.autograd.backward([h_mid, tail, S1], [gs, gtail, dS])
            L._chk(hs.grad)
            _st(G, a, b, hs.grad)
            if a > 0:
                gtail, dS = ctx.grad, S0.grad
            del h_mid, tail, S1, hs, gs
        if g > 0:
            run.sy.post(("gb", L.idx, g), (gtail.cpu(), dS.cpu()))

    def _gdn_mlp_only(self, run, g, L, src, G, s, e):
        dev, sg = L.dev, self.cfg.gdn_seg
        if g == 0:
            ctx, S0 = torch.zeros(3, L.C, device=dev, dtype=H), None
        else:
            inc = self.bnd[(L.idx, s)]
            ctx, S0 = inc[0].to(dev), inc[1].to(dev)
        for a in range(s, e, sg):
            b = min(e, a + sg)
            with torch.no_grad():
                hm, ctx, S0 = L._seg(_ld(src, a, b, dev), ctx, S0)
            gs = _ld(G, a, b, dev)
            L._mlp_backward_(hm, gs)
            L._chk(gs)
            del hm, gs

    def _attn_mlp_only(self, run, g, L, wk, src, G, s, e):
        dev, N = L.dev, run.T
        qb = self.cfg.qb(N)
        cos, sin = run.rope[wk]
        k, v = self._kv_keys(run, L, wk, e)
        for r in range(s, e, qb):
            q = min(e, r + qb)
            with torch.no_grad():
                hm = _ld(src, r, q, dev)
                hm += L._qattn_h(hm, k[:q], v[:q], cos[r:q], sin[r:q], r).to(R)
            gs = _ld(G, r, q, dev)
            L._mlp_backward_(hm, gs)
            L._chk(gs)
            del hm, gs

    def _attn_bwd(self, run, g, L, wk, src, G, s, e):
        dev, N, m = L.dev, run.T, run.m
        qb = self.cfg.qb(N)
        a_ix = self.attn_ix[L.idx]
        cos, sin = run.rope[wk]
        k, v = self._kv_keys(run, L, wk, e)
        dk = torch.zeros(e, 4, 256, device=dev, dtype=torch.float32)
        dv = torch.zeros(e, 4, 256, device=dev, dtype=torch.float32)
        for r in range(s, e, qb):
            q = min(e, r + qb)
            with torch.enable_grad():
                hb = _ld(src, r, q, dev).requires_grad_()
                ar = L._qattn_h(hb, k[:q], v[:q], cos[r:q], sin[r:q], r, (dk, dv)).to(R)
                hm = hb.detach() + ar.detach()
            gs = _ld(G, r, q, dev)
            L._mlp_backward_(hm, gs)
            del hm
            ar.backward(gs)
            gs += hb.grad
            _st(G, r, q, gs)
            del ar, hb, gs
        del k, v
        # ---- the dK/dV chain: own keys' total = own contributions + those of the segments above
        if m > 1:
            slot = a_ix % self.slots
            accK, accV = run.dkv[slot, 0], run.dkv[slot, 1]
            if g == m - 1:
                if a_ix + self.slots < self.nA:
                    run.sy.wait(("free", a_ix + self.slots))    # the previous user of this slot has been consumed
            else:
                run.sy.wait(("dkv", a_ix, g + 1))
            tk = dk[s:e].clone()
            tv = dv[s:e].clone()
            if g < m - 1:
                tk += accK[s:e].to(dev)
                tv += accV[s:e].to(dev)
            if g > 0:
                for r in range(0, s, DKV_CHUNK):
                    q = min(s, r + DKV_CHUNK)
                    ck, cv = dk[r:q].cpu(), dv[r:q].cpu()
                    if g == m - 1:
                        accK[r:q].copy_(ck)
                        accV[r:q].copy_(cv)
                    else:
                        accK[r:q].add_(ck)
                        accV[r:q].add_(cv)
                run.sy.post(("dkv", a_ix, g))
            else:
                run.sy.post(("free", a_ix))
        else:
            tk, tv = dk[s:e], dv[s:e]
        del dk, dv
        for r in range(s, e, qb):
            q = min(e, r + qb)
            with torch.enable_grad():
                hb = _ld(src, r, q, dev).requires_grad_()
                kc, vc = L._kv_rows(hb, cos[r:q], sin[r:q])
            torch.autograd.backward([kc, vc], [tk[r - s:q - s].to(H), tv[r - s:q - s].to(H)])
            gs = _ld(G, r, q, dev)
            gs += hb.grad
            L._chk(gs)
            _st(G, r, q, gs)
            del kc, vc, hb, gs

    # ---- per-member passes
    def _member_fwd(self, run, g):
        wk, (s, e) = self.workers[g], run.segs[g]
        k = self.ckpt_every
        run.rope[wk] = rope_tables(run.T, wk.dev)
        for r in range(s, e, 8192):
            q = min(e, r + 8192)
            run.Rb[r:q].copy_(self.hw.embed[run.ids[r:q]])
        nxt = wk._fetch(self.order[0])
        for n, i in enumerate(self.order):
            run.sy.check()
            L = wk._layer(i, nxt)
            if n + 1 < len(self.order):
                nxt = wk._fetch(self.order[n + 1])
            if run.keep and n % k == 0:
                wk._sync()
                run.arena[n // k][s:e].copy_(run.Rb[s:e])
            if L.kind == "linear_attention":
                self._gdn_fwd(run, g, L, run.Rb, run.Rb, s, e, run.keep, True)
            else:
                self._attn_fwd(run, g, L, wk, run.Rb, run.Rb, s, e, True)
            del L
        wk._sync()

    def _member_bwd(self, run, g):
        wk, (s, e) = self.workers[g], run.segs[g]
        k = self.ckpt_every
        lowest = min([i for i in self.order if wk.lora.get(i)], default=self.order[0])
        blocks = [self.order[x:x + k] for x in range(0, len(self.order), k)]
        blocks = [b for b in blocks if b[-1] >= lowest][::-1]
        visits = []
        for bn, blk in enumerate(blocks):
            visits += [("f", i, bn) for i in blk[:-1]]
            visits += [("b", i, bn) for i in reversed(blk) if i >= lowest]
        wk._fin.fill_(True)
        nxt = wk._fetch(visits[0][1])
        cur_bn, h0 = -1, None
        for n, (kind, i, bn) in enumerate(visits):
            run.sy.check()
            blk = blocks[bn]
            j = blk.index(i)
            if bn != cur_bn:
                if cur_bn >= 0 and not bool(wk._fin):
                    run.sy.set_abort("nonfinite")
                    return
                cur_bn, h0 = bn, run.arena[run.ck_ix[blk[0]]]
            L = wk._layer(i, nxt)
            if n + 1 < len(visits):
                nxt = wk._fetch(visits[n + 1][1])
            x = h0 if j == 0 else run.scratch[j - 1]
            if kind == "f":
                if L.kind == "linear_attention":
                    self._gdn_fwd(run, g, L, x, run.scratch[j], s, e, False, False)
                else:
                    self._attn_fwd(run, g, L, wk, x, run.scratch[j], s, e, False)
            else:
                if i == lowest:
                    if L.kind == "linear_attention":
                        self._gdn_mlp_only(run, g, L, x, run.Rb, s, e)
                    else:
                        self._attn_mlp_only(run, g, L, wk, x, run.Rb, s, e)
                    wk._sync()
                    break
                if L.kind == "linear_attention":
                    self._gdn_bwd(run, g, L, x, run.Rb, s, e)
                else:
                    self._attn_bwd(run, g, L, wk, x, run.Rb, s, e)
            del L
        wk._sync()
        if not bool(wk._fin):
            run.sy.set_abort("nonfinite")

    # ---- the Worker-compatible calls
    def _setup(self, ids, keep, train):
        ids = torch.as_tensor(ids)
        T = len(ids)
        D = self.hw.cfg["hidden_size"]
        k = self.ckpt_every
        run = type("Run", (), {})()
        run.T, run.ids, run.keep, run.sy = T, ids, keep, _Sync()
        run.segs = self.segments(T)
        run.m = len(run.segs)
        run.Rb = self._hv("R", (T, D), R)
        run.arena = self._hv("arena", (-(-len(self.order) // k), T, D), R) if keep else None
        run.ck_ix = {self.order[n]: n // k for n in range(0, len(self.order), k)}
        run.scratch = self._hv("scratch", (k - 1, T, D), R) if (train and k > 1) else None
        run.kv = self._hv("kv", (self.nA, 2, T, 4, 256), H) if self.nA else None
        run.dkv = self._hv("dkv", (self.slots, 2, T, 4, 256), torch.float32) if (train and run.m > 1 and self.nA) else None
        run.rope = {}
        self.bnd = {}
        return run

    def _forward(self, ids, keep):
        run = self._setup(ids, keep, keep)
        self._run(lambda g: self._member_fwd(run, g), run.m, run.sy)
        return run

    def _sum_grads(self, m):
        """Members' LoRA grads -> the leader's .grad (sum); the members' are cleared."""
        lead = self.leader
        for w in self.workers[1:m]:
            for p, q in zip(lead.params(), w.params()):
                if q.grad is not None:
                    d = q.grad.to(lead.dev)
                    p.grad = d if p.grad is None else p.grad + d
                    q.grad = None

    def train_sample(self, ids, pos, tgt, loss_fn, loss_scale, samp=None):
        self.fwd_finite = True
        for w in self.workers[1:]:
            for p in w.params():
                p.grad = None
        run = self._forward(ids, True)
        g, lp, loss = self.leader.head(run.Rb, torch.as_tensor(pos), torch.as_tensor(tgt), loss_fn, loss_scale, samp)
        self.head_aux = self.leader.head_aux
        if not (math.isfinite(loss) and bool(torch.isfinite(lp).all())):
            self.fwd_finite = False
            self.bnd = {}
            return False, lp, loss
        run.sy = _Sync()
        self._run(lambda gg: self._member_bwd(run, gg), run.m, run.sy)
        self._sum_grads(run.m)
        self.bnd = {}
        return run.sy.abort != "nonfinite", lp, loss

    def train_tree(self, ids, tree, hidx, tgt, loss_fn, loss_scale, samp=None):
        assert tree is None or not tree.branches, "v1 trains one trunk per conversation: no tree branches"
        return self.train_sample(ids, hidx, tgt, loss_fn, loss_scale, samp)

    def trunk_logprobs(self, ids, hidx, tgt, samp=None):
        run = self._forward(ids, False)
        _, lp, _ = self.leader.head(run.Rb, torch.as_tensor(hidx, device=self.dev), torch.as_tensor(tgt, device=self.dev),
                                    samp=samp)
        self.head_aux = self.leader.head_aux
        return lp, self.head_aux

    def tree_logprobs(self, ids, tree, hidx, tgt, samp=None):
        assert tree is None or not tree.branches
        return self.trunk_logprobs(ids, hidx, tgt, samp)
