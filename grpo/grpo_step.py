"""Single-process Qwen adapter training on recorded trajectories.

Supports SFT, DPO and GRPO loss modes with local GPU worker threads. The
step directory contains records, rewards and optional adapter and optimizer
inputs; outputs include the trained adapter, optimizer and training log.
Run with --help for options. This publication adaptation has not been
"""
import argparse
import contextlib
import hashlib
import json
import math
import os
import sys
import threading
import time
import traceback
import torch
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from q38model import HostWeights, Worker, Cfg, init_lora, warmup, warmup_partial, MLP_MODULES, R as RESID_DTYPE
from dpo import weights as dpo_weights
from peft_io import save_adapter, load_adapter
from grpo_data import load_step, advantages, lpt, summarize_tokens, bucket_of, NB, BUCKET_NAMES, BUCKET_EDGES
from plan import plan_batch, order_seqs, pool_bytes, rank_pool_bytes, nontrunk_gib, PlanError, host_bytes_per_token, trunk_host_bytes, group_model, choose_group_size, D_MODEL, WEIGHTS_GB, PROC_GB, PER_GPU_GB, HOST_LORA_COPIES
STATUS_W = 128
CPU_LAYERS = os.environ.get('Q38_CPU_LAYERS')
COLS = ('rows', 'used', 'has_v', 'abs_logr', 'logr', 'clipped', 'masked', 'entropy', 'outside', 'gap_raw', 'n_raw', 'tis_capped', 'nll')

def devctx(dev):
    return torch.cuda.device(dev) if dev.type == 'cuda' else contextlib.nullcontext()

def save_atomic(obj, path):
    tmp = path + ".tmp"
    torch.save(obj, tmp)
    os.replace(tmp, path)


def ratio_parts(a, lp, raw, v, rawm, T_, o_lp=None, o_raw=None):
    """Per-row ratio terms for a slice of loss rows. lp may carry grad (everything else is detached).
    -> logr (value of log r, grad through lp), keep (bool: row contributes), iw (TIS weight or None), has (vLLM
    logprob present), lr_v (log mu_theta / mu_vllm, value), tis_capped (bool)."""
    has = ~torch.isnan(v)
    vv = torch.where(has, v, torch.zeros_like(v))
    lpd = lp.detach()
    lr_v = torch.where(rawm, (raw - vv) / T_, lpd - vv)
    lr_v = torch.where(has, lr_v, torch.zeros_like(lr_v))
    if a.loss_mode == 'sampler':
        logr = lp - lpd + lr_v
        keep = has.clone()
        if a.ratio_mask_high > 0:
            keep &= lr_v <= math.log(a.ratio_mask_high)
        if a.ratio_mask_low > 0:
            keep &= lr_v >= math.log(a.ratio_mask_low)
        return (logr, keep, None, has, lr_v, torch.zeros_like(has))
    o = lpd if o_lp is None else o_lp
    orw = raw if o_raw is None else o_raw
    logr = lp - o
    lr_old = torch.where(rawm, (orw - vv) / T_, o - vv)
    lr_old = torch.where(has, lr_old, torch.zeros_like(lr_old))
    if a.tis_cap > 0:
        iw = torch.exp(lr_old).clamp(max=a.tis_cap)
        capped = has & (torch.exp(lr_old) > a.tis_cap)
    else:
        iw, capped = (torch.ones_like(lr_old), torch.zeros_like(has))
    return (logr, torch.ones_like(has), iw, has, lr_v, capped)

def pg_terms(a, logr, adv):
    rho = torch.exp(logr)
    pg = -torch.minimum(rho * adv, rho.clamp(1 - a.eps_low, 1 + a.eps_high) * adv)
    return (rho, pg)

def trunk_tensors(t, dev, a):
    f32 = dict(device=dev, dtype=torch.float32)
    tt = dict(adv=t['adv'], w=t['w'], vlp=torch.tensor(t['vlp'], **f32), rawm=torch.tensor(t['raw_mode'], device=dev), temp=torch.tensor(t['temp'], **f32), bucket=torch.tensor([bucket_of(p + 1) for p in t['hidx']], device=dev, dtype=torch.long))
    tt['samp'] = None if a.no_samp or a.loss_mode in ('sft', 'dpo') else (tt['temp'], torch.tensor(t['topk'], device=dev, dtype=torch.long), torch.tensor(t['topp'], **f32))
    return tt

def tree_stats(a, lp, aux, tt, o_lp, o_raw):
    """[NB, len(COLS)] float64 CPU tensor of per-bucket sums from the successful forward of one trunk."""
    if a.loss_mode in ('sft', 'dpo'):
        with torch.no_grad():
            cols = torch.zeros(len(lp), len(COLS), dtype=torch.float64, device=lp.device)
            cols[:, COLS.index('rows')] = 1.0
            cols[:, COLS.index('nll')] = -lp.detach().double()
            acc = torch.zeros(NB, len(COLS), dtype=torch.float64, device=lp.device)
            acc.index_add_(0, tt['bucket'], cols)
            return acc.cpu()
    with torch.no_grad():
        raw = aux['raw']
        T_ = tt['temp'] if not a.no_samp else torch.ones_like(tt['temp'])
        logr, keep, iw, has, lr_v, capped = ratio_parts(a, lp, raw, tt['vlp'], tt['rawm'], T_, o_lp, o_raw)
        rho, pg = pg_terms(a, logr, tt['adv'])
        clipped = (pg != -(rho * tt['adv'])) & keep
        ent = aux['entropy'] if aux.get('entropy') is not None else torch.zeros_like(lp)
        out = aux['outside'] if aux.get('outside') is not None else torch.zeros_like(has)
        z = torch.zeros_like(lp)
        gap_raw = torch.where(has & tt['rawm'], (raw - tt['vlp'].nan_to_num(0.0)).abs(), z)
        cols = torch.stack([torch.ones_like(lp), (keep & has).float() if a.loss_mode == 'sampler' else keep.float(), has.float(), torch.where(has, logr.abs(), z), torch.where(has, logr, z), clipped.float(), (has & ~keep).float(), ent, out.float(), gap_raw, (has & tt['rawm']).float(), capped.float(), torch.zeros_like(lp)], 1).double()
        acc = torch.zeros(NB, len(COLS), dtype=torch.float64, device=lp.device)
        acc.index_add_(0, tt['bucket'], cols)
        return acc.cpu()
LOSS_SCALE_REL_DEFAULT = 0.0625
LOSS_SCALE_REL_FLOOR = 2.0 ** (-6)
LOSS_SCALE_REL_MAX = 4 * LOSS_SCALE_REL_DEFAULT
LOSS_SCALE_FILE = 'loss_scale.json'

def lr_at(spec, base, step):
    """LR schedule hook: constant | warmup:N | cosine:TOTAL[:MINFRAC] | warmup:N,cosine:TOTAL[:MINFRAC] (steps =
    cumulative optimizer steps, optim_in's included)."""
    f = 1.0
    for part in spec.split(','):
        k, _, v = part.partition(':')
        if k == 'warmup':
            f *= min(1.0, (step + 1) / max(1, int(v)))
        elif k == 'cosine':
            tot, _, mf = v.partition(':')
            mf = float(mf) if mf else 0.0
            f *= mf + (1 - mf) * 0.5 * (1 + math.cos(math.pi * min(1.0, step / max(1, int(tot)))))
        elif k not in ('constant', ''):
            raise ValueError(f'bad --lr-schedule part {part!r}')
    return base * f

def malloc_setup():
    """glibc: every allocation >= 64 KiB is its own mmap (returned to the OS on free) instead of the dynamic threshold that
    grows to 32 MiB after the first big free and then lets the per-minibatch LoRA-sized tensors (0.6-2.2 MB each) fragment the
    heap: the container's non-trunk anon grew 29.8 -> 35.6 -> 38.2 -> 40.2 GiB over two minibatches (real1, 2026-11-11) and
    the second minibatch hit the cap. MALLOC_MMAP_THRESHOLD_=65536 in the environment does the same."""
    try:
        import ctypes
        ctypes.CDLL('libc.so.6').mallopt(-3, 1 << 16)
    except Exception:
        pass

def malloc_release():
    """Hand freed heap pages back to the OS (between minibatches)."""
    import gc
    gc.collect()
    try:
        import ctypes
        ctypes.CDLL('libc.so.6').malloc_trim(0)
    except Exception:
        pass

def main():
    malloc_setup()
    ap = argparse.ArgumentParser()
    ap.add_argument('--step-dir', required=True)
    ap.add_argument('--rank-gpus', default=None, help='GPUs per rank, default: local count')
    ap.add_argument('--rank-mem-gb', default=None, help="host memory budget per rank in GiB (the container --memory), default: this container's cgroup limit")
    ap.add_argument('--epochs', type=int, default=1, help='passes over the batch')
    ap.add_argument('--minibatches', type=int, default=1, help='optimizer steps per pass (groups split evenly)')
    ap.add_argument('--no-served-check', action='store_true', help='tests only: skip the check that adapter_in is the adapter the rollouts were served with')
    ap.add_argument('--r', type=int, default=None, help='LoRA rank for a fresh adapter (no adapter_in); with adapter_in it must match or be omitted (default 32)')
    ap.add_argument('--alpha', type=float, default=None, help='lora_alpha for a fresh adapter; same rule as --r (default 32, scale alpha/r = 1)')
    ap.add_argument('--lr', type=float, default=1e-05)
    ap.add_argument('--lr-schedule', default='constant', help='constant | warmup:N | cosine:TOTAL[:MINFRAC], comma-joined')
    ap.add_argument('--betas', default='0.9,0.98')
    ap.add_argument('--eps', type=float, default=1e-08, help='AdamW epsilon')
    ap.add_argument('--weight-decay', type=float, default=0.0)
    ap.add_argument('--clip-grad', type=float, default=1.0, help='global grad-norm clip (0 = off)')
    ap.add_argument('--loss-mode', default='sampler', choices=['sampler', 'decoupled', 'sft', 'dpo'], help='sft: supervised NLL of the recorded completion tokens (no advantages, raw distribution), see the module docstring')
    ap.add_argument('--dpo-beta', type=float, default=0.1)
    ap.add_argument('--rpo-alpha', type=float, default=1.0)
    ap.add_argument('--dpo-seq', choices=['sum', 'mean'], default='sum')
    ap.add_argument('--eval-only', action='store_true', help='forward only: NLL of every loss token with adapter_in, writes eval_log.json; no optimizer, no adapter_out / optim_out (implies --loss-mode sft)')
    ap.add_argument('--minibatch-assign', default='lpt', choices=['lpt', 'step'], help='how the groups are split into --minibatches: lpt = longest-processing-time on tokens (balanced, deterministic; the GRPO behaviour); step = sft only, the rewards.jsonl lines\' "step" field is the optimizer step (one minibatch per distinct value, in ascending order): the driver\'s own batches')
    ap.add_argument('--eps-low', type=float, default=0.2)
    ap.add_argument('--eps-high', type=float, default=0.28)
    ap.add_argument('--ratio-mask-high', type=float, default=2.0, help='sampler mode: no gradient for tokens with r above this (0 = off)')
    ap.add_argument('--ratio-mask-low', type=float, default=0.0, help='sampler mode: ... and below this (0 = off)')
    ap.add_argument('--tis-cap', type=float, default=2.0, help='decoupled mode: truncated IS cap (0 = off)')
    ap.add_argument('--adv', default='mean', choices=['mean', 'loo'])
    ap.add_argument('--norm', default=None, help='const:N0 (Dr.GRPO; the GRPO default const:32768) or episode (its loss-token count) or tokens (sft default: 1 / the loss tokens of the whole minibatch, all ranks)')
    ap.add_argument('--no-samp', action='store_true', help='debug: raw logprobs (T=1, untruncated) everywhere')
    ap.add_argument('--ckpt-every', type=int, default=0, help='0 = the planner picks k (fastest feasible)')
    ap.add_argument('--mixed-cpu-cache-gib', type=float, default=0, help='budget for shared decoded mixed decoder weights in host RAM')
    ap.add_argument('--resident-gib', type=float, default=0, help='per GPU budget for resident layer shards')
    ap.add_argument('--gpu-decoded-cache-gib', type=float, default=0, help='per GPU budget for decoded mixed projection weights')
    ap.add_argument('--visit-decode-gib', type=float, default=0, help='per GPU budget for decoded mixed projections per layer visit')
    ap.add_argument('--gpu-checkpoint-gib', type=float, default=0, help='per GPU limit for layer-input checkpoints; zero keeps them on the host')
    ap.add_argument('--gpu-stream-gib', type=float, default=0, help='per GPU limit for resident residual and optional scratch')
    ap.add_argument('--gpu-scratch', action='store_true', help='put recomputation scratch in the GPU stream budget')
    ap.add_argument('--token-parallel', type=int, default=1, help="intra-host token parallelism (q38par.ParGroup): N = the MAXIMUM group size. A group of g GPUs trains ONE trunk at a time (wavefront over contiguous token segments). The planner estimates a whole pass for every uniform group size g = 1..N (g <= the smallest rank's GPU count) from the time model and uses the fastest (a larger g only when it is more than 3 percent faster); the size is the same for every trunk of the phase. 1 = off (the default, the proven path). A rank's GPUs form groups of the chosen size; leftover GPUs idle. Every rank must pass the same value")
    ap.add_argument('--token-parallel-fixed', action='store_true', help='use exactly --token-parallel N as the group size (no planner choice; tests / experiments)')
    ap.add_argument('--token-parallel-eff', type=float, default=None, help='override the group time model with a flat efficiency (group speed = g x eff of one GPU). Default: the fitted model of plan.group_model (2080 Ti, g=2 measured at 5k/32k/65k tokens; g>2 is an extrapolation)')
    ap.add_argument('--block-retries', action='store_true', help='per-block loss-scale retries (Worker.block_retry; only for group size 1): a block whose backward overflows is redone at 1/4 of the scale instead of the whole trunk. Costs one more [T, D] fp16 host stream per trunk (10 KB/token). The trunk-level retries remain for what a block cannot fix')
    ap.add_argument('--cfg', default='', help='Cfg overrides, e.g. qblock=8192,gdn_seg=4096')
    ap.add_argument('--loss-scale', type=float, default=0.0, help='initial fp16 loss scale (retries divide by 4; a worker keeps the scale that worked for its next trunk). 0 = auto per minibatch: --loss-scale-rel / (rms over loss rows of |A| x row weight), as a power of two')
    ap.add_argument('--loss-scale-rel', type=float, default=None, help='auto loss scale = this / rms row weight (power of two, rounded down). Default: the working value the previous phase left in optim_in/loss_scale.json, else %g (smoke 2026-10-31 on real trunks: 2^20 = rel 4 overflowed on all four, 22k/74k/74k worked at rel 1, a 34k one only at 0.06, and every failed attempt costs 0.65-0.8 of a pass; a lower scale costs gradient precision: relative L2 error of the LoRA gradient vs rel 1 on an 8k trunk, rel 0.25: 1.3 percent, 0.06: 6 percent, 0.016: 18 percent)' % LOSS_SCALE_REL_DEFAULT)
    ap.add_argument('--loss-scale-rel-floor', type=float, default=LOSS_SCALE_REL_FLOOR, help='lowest working rel a retry may reach (default 2^-6): a trunk that still overflows there is masked (logged loudly, its scale reductions are undone), it does not drag the others down. A persisted rel below the floor is raised to it')
    ap.add_argument('--loss-scale-rel-max', type=float, default=LOSS_SCALE_REL_MAX, help='recovery ceiling: after a minibatch without retries or failures the rank doubles its rel, up to this and never to a rel that overflowed before (rel_bad / 2)')
    ap.add_argument('--weights-gb', type=float, default=WEIGHTS_GB, help='pinned weights + embed/head per rank')
    ap.add_argument('--proc-gb', type=float, default=PROC_GB, help="python / torch / CUDA libs per rank; the LoRA-sized host copies (HOST_LORA_COPIES x 4 bytes x LoRA params: fp32 master, flat grad, a peer's grad, clip/step copies, Adam state) are added on top, so the pool shrinks with the rank")
    ap.add_argument('--per-gpu-gb', type=float, default=PER_GPU_GB, help='CUDA context + staging per active GPU worker')
    ap.add_argument('--gpu-model', default='3.6,12', help="GPU memory model 'base_gib,kb_tok': a trunk of T tokens peaks at base + 2 x 4 bytes x LoRA params (params, grad) + T x kb_tok KB (the attention layer's K/V, fp32 dK/dV and its kernel workspace; independent of k); gpu_max_tokens inverts it for --gpu-budget-gib")
    ap.add_argument('--time-model', default='7,7.37e-3,7.4e-8', help='planner: seconds of one trunk of n tokens at k=8 on one GPU = F + a n + b n^2 (G4 probes)')
    ap.add_argument('--gpu-budget-gib', type=float, default=10.0)
    ap.add_argument('--gpu-max-tokens', type=int, default=0, help='override: fixed per-GPU trunk bound at every k')
    ap.add_argument('--seed', type=int, default=0)
    ap.add_argument('--save-dtype', default='float32')
    ap.add_argument('--no-warmup', action='store_true')
    ap.add_argument('--warmup-mode', choices=('full', 'partial'), default='full', help='partial warms representative GDN/attention/head layers only; experimental')
    ap.add_argument('--debug-stacks-every', type=int, default=0, help='emit all Python stacks periodically and on SIGUSR1 (0 disables)')
    ap.add_argument('--not-for-training', action='store_true', help='smoke/test data (e.g. edited rewards): recorded as not_for_training in train_log.json; the adapter_out of such a phase must not be served for rollouts')
    a = ap.parse_args()
    a.world, a.rank, a.sync, a.sync_timeout = 1, 0, None, 4 * 3600
    if a.debug_stacks_every < 0:
        ap.error('--debug-stacks-every must be nonnegative')
    if a.eval_only:
        a.loss_mode = 'sft'
    if a.norm is None:
        a.norm = 'tokens' if a.loss_mode == 'sft' else 'const:32768'
    if a.loss_mode == 'sft' and a.norm != 'tokens':
        ap.error('--loss-mode sft needs --norm tokens (the token-mean NLL)')
    if a.loss_mode not in ('sft', 'dpo') and (a.norm == 'tokens' or a.minibatch_assign == 'step'):
        ap.error('--norm tokens and --minibatch-assign step are for --loss-mode sft')
    if a.loss_mode == 'dpo' and (a.minibatch_assign != 'step' or a.norm == 'tokens' or a.epochs != 1):
        ap.error('DPO requires --minibatch-assign step, one epoch per phase and no --norm tokens')
    S = a.step_dir
    sync = a.sync or os.path.join(S, 'sync')
    os.makedirs(os.path.join(S, 'logs'), exist_ok=True)
    log = open(os.path.join(S, 'logs', f'train_r{a.rank}.txt'), 'a')

    def say(*x):
        s = ' '.join((str(v) for v in x))
        print(s, flush=True)
        log.write(s + '\n')
        log.flush()
    MEMWATCH.start()
    if a.debug_stacks_every:
        import faulthandler
        import signal
        faulthandler.enable()
        faulthandler.dump_traceback_later(a.debug_stacks_every, repeat=True)
        if hasattr(signal, 'SIGUSR1'):
            faulthandler.register(signal.SIGUSR1, all_threads=True)
        say(f'diagnostic stacks every {a.debug_stacks_every}s and on SIGUSR1')
    try:
        run(a, S, sync, say)
    except BaseException as e:
        say(f'FAILED: {type(e).__name__}: {e}')
        say(traceback.format_exc())
        raise
    finally:
        if a.debug_stacks_every:
            faulthandler.cancel_dump_traceback_later()

def cgroup_limit_gb():
    try:
        v = open('/sys/fs/cgroup/memory.max').read().strip()
        return float(v) / 2 ** 30 if v != 'max' else 1000000000.0
    except Exception:
        return 1000000000.0
GPU_LORA_COPIES = 2

def lora_numel(r, cfg=None):
    """LoRA parameters of the MLP-only adapter (gate/up/down of all 64 layers): 64 x r x 3 x (5120 + 17408)."""
    return 64 * r * 3 * (5120 + 17408)

def make_gpu_tokens(a, nparams):
    """gpu_max_tokens(k): the longest trunk one GPU holds. The memory probe fits peak = base + LoRA copies +
    T x kb_tok KB (K/V and fp32 dK/dV of an attention layer plus the kernel workspace; the checkpoints are on the host,
    so it does not depend on k)."""
    base, kb = (float(x) for x in a.gpu_model.split(','))
    fixed = base + GPU_LORA_COPIES * 4 * nparams / 2 ** 30 + getattr(a, 'resident_gib', 0) + getattr(a, 'gpu_decoded_cache_gib', 0) + getattr(a, 'visit_decode_gib', 0)

    def f(k):
        if a.gpu_max_tokens:
            limit = a.gpu_max_tokens
        else:
            limit = int((a.gpu_budget_gib - fixed) * 2 ** 20 / kb)
        checkpoint_gib = getattr(a, 'gpu_checkpoint_gib', 0)
        resid_bytes = torch.empty((), dtype=RESID_DTYPE).element_size()
        extra = 0
        if checkpoint_gib:
            per_token = math.ceil(64 / k) * D_MODEL * resid_bytes
            limit = min(limit, int(checkpoint_gib * 2 ** 30 / per_token))
            extra += per_token
        stream_gib = getattr(a, 'gpu_stream_gib', 0)
        if stream_gib:
            per_token = (k if getattr(a, 'gpu_scratch', False) else 1) * D_MODEL * resid_bytes
            limit = min(limit, int(stream_gib * 2 ** 30 / per_token))
            extra += per_token
        if extra:
            limit = min(limit, int((a.gpu_budget_gib - fixed) * 2 ** 30 / (kb * 1024 + extra)))
        return limit
    return f

class HostBudget:
    """Bytes of host memory this rank lends to trunks (pinned stream / checkpoints / scratch + GDN states). A GPU worker
    acquires a trunk's bytes before it allocates its buffers and releases them when the trunk is done; it waits for bytes,
    never for a slot. Each request fits the total alone (the planner checked; check_fits re-checks after a shrink), so
    waiting always ends.

    Order. acquire(n, seq): the trunks of a minibatch are served in the PLAN's order (seq = the trunk's position in this
    rank's plan sorted by planned start, plan.order_seqs): a request waits until every lower seq has been acquired or
    skipped, and then for its bytes. The planner's timeline only holds if the runtime starts the trunks it started (real2,
    2026-11-11: GPUs 4 and 5 won the race for the pool at t=0, the planned 43.8k-token trunk on GPU 3 waited 400 s, step
    1291 s against a planned 963 s). Nothing deadlocks: the seqs of one worker increase, a running trunk never waits for
    the pool, and the lowest open seq fits as soon as the running trunks are done. A trunk that will never acquire (its
    worker failed, or the trunk is dropped) must be skip()ped, or every higher seq waits for it. begin_round() resets the
    order before each minibatch.
    acquire(n) without a seq: arrival order (the prepass and the eval pass; a big trunk is not starved by small ones).

    Self-correction. The pool is the planner's model; apply_excess(bytes) shrinks it by what the container's non-trunk
    memory measured above the model (never above the planned pool, never growing back within the process)."""

    def __init__(self, total):
        self.total, self.used, self.peak = (int(total), 0, 0)
        self.initial, self.excess = (self.total, 0)
        self.cv, self.next, self.serving, self.waited = (threading.Condition(), 0, 0, 0.0)
        self.closed, self.oserving = (set(), 0)

    def _too_big(self, n):
        return PlanError(f"a trunk needs {n / 2 ** 30:.1f} GiB of host memory, this rank's pool is {self.total / 2 ** 30:.1f} GiB (planned {self.initial / 2 ** 30:.1f} GiB, shrunk by the measured excess of the memory model {self.excess / 2 ** 30:.1f} GiB)")

    def begin_round(self):
        """A new minibatch: the seqs start again at 0. Nothing may be borrowed or waiting."""
        with self.cv:
            assert self.used == 0, f'begin_round with {self.used} bytes still borrowed'
            self.closed, self.oserving = (set(), 0)

    def _advance(self):
        while self.oserving in self.closed:
            self.oserving += 1

    def acquire(self, n, seq=None):
        if n > self.total:
            raise self._too_big(n)
        t0 = time.time()
        with self.cv:
            if seq is None:
                ticket = self.next
                self.next += 1
                while ticket != self.serving or self.used + n > self.total:
                    self.cv.wait()
                self.serving += 1
            else:
                if seq in self.closed:
                    raise RuntimeError(f'HostBudget seq {seq} was already acquired or skipped (a trunk takes one ticket; an OOM retry keeps the bytes it holds)')
                while seq != self.oserving or self.used + n > self.total:
                    self.cv.wait()
                self.closed.add(seq)
                self._advance()
            self.used += n
            self.peak = max(self.peak, self.used)
            self.waited += time.time() - t0
            self.cv.notify_all()

    def skip(self, seq):
        """This seq will not acquire (idempotent: a seq already acquired or skipped is left alone)."""
        with self.cv:
            if seq not in self.closed:
                self.closed.add(seq)
                self._advance()
                self.cv.notify_all()

    def release(self, n):
        with self.cv:
            self.used -= n
            self.cv.notify_all()

    def apply_excess(self, excess):
        """The measured non-trunk memory was `excess` bytes above the model: the pool is initial - the largest excess seen.
        -> (old total, new total), equal when nothing changed. Between minibatches only (nobody waits for the pool)."""
        with self.cv:
            old = self.total
            self.excess = max(self.excess, int(excess))
            self.total = min(self.total, max(0, self.initial - self.excess))
            self.cv.notify_all()
            return (old, self.total)

    def check_fits(self, needs, what='trunk'):
        """needs: [(name, bytes)]. Fail fast (PlanError with the numbers) when one trunk alone exceeds the pool now."""
        for name, n in needs:
            if n > self.total:
                raise PlanError(f"{what} {name} needs {n / 2 ** 30:.1f} GiB of host memory but this rank's pool is now {self.total / 2 ** 30:.1f} GiB (planned {self.initial / 2 ** 30:.1f} GiB minus {self.excess / 2 ** 30:.1f} GiB the container's non-trunk memory measured above the model): the host memory model under-estimates; raise --rank-mem-gb or drop the trunk")

def nontrunk_excess(window, nontrunk_gib_):
    """Bytes by which the non-trunk host memory measured in a MemWatch window (max of anon minus the HostBudget's lent bytes)
    topped the model; 0 without samples."""
    real = (window or {}).get('anon_minus_budget')
    return 0 if real is None else max(0, int(real - nontrunk_gib_ * 2 ** 30))

def host_check(rank, nontrunk_gib_, budget_peak, real=None):
    """Planner vs reality for this rank so far: the modelled non-trunk bytes + the most the HostBudget lent out, against the
    container's anon peak (cgroup memory.stat). real > planned means the host model under-estimates (a bug: the cap is then
    not what the plan believes); real << planned is slack the planner left unused."""
    planned = round(nontrunk_gib_ + budget_peak / 2 ** 30, 1)
    if real is None:
        real = MEMWATCH.peaks().get('anon_pk')
    if real is None:
        return dict(planned=planned, real=None, msg=f'host check rank {rank}: planned peak {planned} GiB; no cgroup stats')
    flag = '' if real <= planned + 0.5 else '  <-- REAL ABOVE PLANNED: the host model under-estimates'
    return dict(planned=planned, real=real, msg=f"host check rank {rank}: planned peak {planned} GiB (non-trunk {nontrunk_gib_:.1f} + budget peak {budget_peak / 2 ** 30:.1f}), real anon peak {real} GiB ({('+' if real >= planned else '')}{real - planned:.1f}){flag}")

def shrink_qblock(wk, N):
    """After a CUDA OOM on an N-token trunk: halve the worker's qblock (sticks for its later trunks, which are no smaller),
    but only while it helps: Cfg.qb(N) bottoms out at 2048 for long trunks, another halving would change nothing.
    -> True when the qblock was lowered (retry the trunk), False when the OOM has to propagate."""
    q_old, qb_old = (wk.qblock, wk.cfg.qb(N))
    if q_old <= 2048:
        return False
    wk.qblock = q_old // 2
    if wk.cfg.qb(N) >= qb_old:
        wk.qblock = q_old
        return False
    return True

def run(a, S, sync, say):
    t_start = time.time()
    if a.no_warmup and a.warmup_mode != 'full':
        raise ValueError('--no-warmup is incompatible with --warmup-mode partial')
    if not (math.isfinite(a.mixed_cpu_cache_gib) and a.mixed_cpu_cache_gib >= 0 and math.isfinite(a.resident_gib) and (a.resident_gib >= 0) and math.isfinite(a.gpu_decoded_cache_gib) and (a.gpu_decoded_cache_gib >= 0) and math.isfinite(a.visit_decode_gib) and (a.visit_decode_gib >= 0) and math.isfinite(a.gpu_stream_gib) and (a.gpu_stream_gib >= 0) and math.isfinite(a.gpu_checkpoint_gib) and (a.gpu_checkpoint_gib >= 0)):
        raise ValueError('weight cache budgets must be finite and nonnegative')
    os.environ['Q38_MIXED_CPU_CACHE_GIB'] = str(a.mixed_cpu_cache_gib)
    os.environ['Q38_RESIDENT_GIB'] = str(a.resident_gib)
    os.environ['Q38_GPU_DECODED_CACHE_GIB'] = str(a.gpu_decoded_cache_gib)
    os.environ['Q38_VISIT_DECODE_GIB'] = str(a.visit_decode_gib)
    os.environ['Q38_GPU_CHECKPOINT_GIB'] = str(a.gpu_checkpoint_gib)
    os.environ['Q38_GPU_STREAM_GIB'] = str(a.gpu_stream_gib)
    os.environ['Q38_GPU_SCRATCH'] = '1' if a.gpu_scratch else '0'
    if (a.gpu_checkpoint_gib or a.gpu_stream_gib) and a.token_parallel != 1:
        raise ValueError('GPU checkpoints/streams currently require token parallelism 1')
    if a.gpu_scratch and (not a.gpu_stream_gib):
        raise ValueError('GPU scratch requires a positive stream budget')
    me = a.rank
    cpu_mode = bool(CPU_LAYERS)
    eps, dstats = load_step(S, log=say)
    dpo = a.loss_mode == 'dpo'
    sft = a.loss_mode in ('sft', 'dpo')
    if sft:
        for e in eps:
            e['adv'] = 1.0
        kept, skipped = (list(eps), {})
    else:
        kept, skipped = advantages(eps, a.adv)
    say(f"rank {me}/{a.world}: episodes {dstats['episodes']} loaded {len(eps)} kept {len(kept)}; groups skipped {len(skipped)}: {skipped}; data {json.dumps(dstats)}")
    ngpu = int(os.environ.get('Q38_CPU_WORKERS', '1')) if cpu_mode else torch.cuda.device_count()
    if ngpu < 1:
        raise RuntimeError('No visible CUDA devices. Select GPUs or configure the CPU diagnostic mode.')
    rank_gpus = [int(x) for x in a.rank_gpus.split(',')] if a.rank_gpus else [ngpu] * a.world
    assert len(rank_gpus) == a.world and rank_gpus[me] == ngpu, (rank_gpus, ngpu)
    tp_max = max(1, a.token_parallel)
    if a.token_parallel_fixed:
        assert min(rank_gpus) >= tp_max, f'--token-parallel {tp_max} needs at least {tp_max} GPUs on every rank: {rank_gpus}'
        tp_cands = [tp_max]
    else:
        tp_cands = [g_ for g_ in range(1, tp_max + 1) if g_ <= min(rank_gpus)]
        if tp_cands[-1] < tp_max:
            say(f'--token-parallel {tp_max}: the smallest rank has {min(rank_gpus)} GPUs, group sizes up to {tp_cands[-1]} are considered')
    tp = tp_cands[0]
    rank_groups = [x // tp for x in rank_gpus]
    ngroups = rank_groups[me]
    rank_mem = [float(x) for x in a.rank_mem_gb.split(',')] if a.rank_mem_gb else [cgroup_limit_gb()] * a.world
    assert len(rank_mem) == a.world, rank_mem
    groups = {}
    for e in kept:
        groups.setdefault(e['group'], []).append(e)
    gl = [dict(id=g, eps=v, tok=sum((t['N'] for e in v for t in e['trunks']))) for g, v in sorted(groups.items())]
    M = max(1, min(a.minibatches, len(gl))) if gl else 1
    if a.eval_only:
        mbs = [gl]
    elif a.minibatch_assign == 'step':
        st_ = [e['meta'].get('step') for e in kept]
        if not all((isinstance(x, int) and (not isinstance(x, bool)) for x in st_)):
            raise ValueError('--minibatch-assign step: every rewards.jsonl line needs an integer "step"')
        by_step = {}
        for e in kept:
            by_step.setdefault(e['meta']['step'], []).append(dict(id=e['id'], eps=[e], tok=sum((t['N'] for t in e['trunks']))))
        mbs = [by_step[k_] for k_ in sorted(by_step)]
        say(f"minibatches from the rewards lines' step field: {[(k_, len(by_step[k_])) for k_ in sorted(by_step)]}")
    else:
        mbs, _ = lpt(gl, M, lambda g: g['tok'])
    mb_trunks = []
    for mb in mbs:
        n_ep = sum((len(g['eps']) for g in mb))
        mb_loss_tok = sum((len(t['tgt']) for g in mb for e in g['eps'] for t in e['trunks']))
        trunks = []
        for g in mb:
            for e in g['eps']:
                n_tok = sum((len(t['tgt']) for t in e['trunks']))
                if a.norm == 'tokens':
                    norm, n_ep = (float(max(1, mb_loss_tok)), 1)
                else:
                    norm = float(max(1, n_tok)) if a.norm == 'episode' else float(a.norm.split(':')[1])
                for ti, t in enumerate(e['trunks']):
                    t.update(adv=e['adv'], w=1.0 / (norm * n_ep), ep=e['id'], group=e['group'], id=f"{e['id']}#{ti}")
                    trunks.append(t)
        mb_trunks.append(trunks)
    tok_summary = summarize_tokens(kept)

    def row_rms(trunks):
        rows = sum((len(t['tgt']) for t in trunks))
        s2 = sum((len(t['tgt']) * (t['adv'] * t['w']) ** 2 for t in trunks))
        return math.sqrt(s2 / max(rows, 1))
    mb_rms = [row_rms(ts) for ts in mb_trunks]
    rel_src, rel0, bad0 = ('flag', a.loss_scale_rel, None)
    if rel0 is None:
        cf = os.path.join(S, 'optim_in', LOSS_SCALE_FILE)
        try:
            d_ = json.load(open(cf))
            rel0, rel_src = (float(d_['rel_ok']), 'optim_in/' + LOSS_SCALE_FILE)
            assert rel0 > 0
            if d_.get('rel_bad'):
                bad0 = float(d_['rel_bad'])
                assert bad0 > 0
        except (OSError, KeyError, ValueError, TypeError, AssertionError):
            rel0, rel_src, bad0 = (LOSS_SCALE_REL_DEFAULT, 'default', None)
        if rel0 < a.loss_scale_rel_floor * (1 - 1e-09):
            say(f"!!! LOSS SCALE: the persisted rel {rel0:g} ({rel_src}) is below the floor {a.loss_scale_rel_floor:g}; starting at the floor (an old run's ratchet-down must not carry over)")
            rel0 = a.loss_scale_rel_floor
    rel_floor = min(a.loss_scale_rel_floor, rel0)
    rel_max = max(a.loss_scale_rel_max, rel0)
    rel_cur, bad_cur = (rel0, bad0)

    def scale_for(mbi, rel):
        if a.loss_scale:
            return a.loss_scale
        return 2.0 ** math.floor(math.log2(rel / mb_rms[mbi]) + 1e-09) if mb_rms[mbi] > 0 else 2.0 ** 14
    mb_scales = [scale_for(i, rel0) for i in range(len(mb_trunks))]
    rel_hist = []
    bad_hist = []
    say(f"initial fp16 loss scale per minibatch: {mb_scales} (rel {rel0:g} from {rel_src}; floor {rel_floor:g}, recovery ceiling {rel_max:g}, lowest overflowed rel {(bad0 if bad0 else 'none')})")
    ain = os.path.join(S, 'adapter_in')
    if sft:
        f_ = os.path.join(ain, 'adapter_model.safetensors')
        served = dict(sha256=sha256_file(f_) if os.path.exists(f_) else None, source='sft/eval-only: no rollout policy')
    else:
        served = check_served(S, ain, say) if not a.no_served_check else 'check skipped (--no-served-check)'
    layers = [int(x) for x in CPU_LAYERS.split(',')] if cpu_mode else None
    hw = HostWeights(log=say, layers=layers, pin=not cpu_mode)
    if os.path.exists(os.path.join(ain, 'adapter_config.json')):
        master, r, alpha = load_adapter(ain)
        for name, given, have in (('r', a.r, r), ('alpha', a.alpha, alpha)):
            if given is not None and given != have:
                raise ValueError(f"--{name} {given} != adapter_in's {have}: the served adapter's config decides the LoRA scale; drop the flag or regenerate adapter_in")
        say(f'adapter_in: r={r} alpha={alpha} scale={alpha / r:g}')
    else:
        r, alpha = (a.r or 32, a.alpha or 32.0)
        master = init_lora(hw, r, MLP_MODULES, seed=a.seed)
        say(f'no adapter_in: fresh zero-B LoRA r={r} alpha={alpha} seed={a.seed}')
    lora_cfg = dict(r=r, alpha=alpha, scale=alpha / r, targets=sorted({n for d in master.values() for n in d}))
    master = {i: {n: master[i][n] for n in sorted(master[i])} for i in sorted(master)}
    keys = [(i, n, j) for i in master for n in master[i] for j in (0, 1)]
    flat = [master[i][n][j].float().contiguous().requires_grad_() for i, n, j in keys]
    for (i, n, j), p in zip(keys, flat):
        master[i][n][j] = p
    betas = tuple((float(x) for x in a.betas.split(',')))
    opt = torch.optim.AdamW(flat, lr=a.lr, betas=betas, weight_decay=a.weight_decay, eps=a.eps)
    oin = os.path.join(S, 'optim_in', 'optimizer.pt')
    n_steps_prev = 0
    if me == 0 and os.path.exists(oin) and (not a.eval_only):
        sd = torch.load(oin)
        assert sd.get('keys') in (None, [list(k) for k in keys]), 'optim_in param order differs from the adapter'
        opt.load_state_dict(sd['opt'] if 'opt' in sd else sd)
        for gr in opt.param_groups:
            diff = {k_: (gr[k_], v) for k_, v in (('betas', betas), ('eps', a.eps), ('weight_decay', a.weight_decay)) if gr[k_] != v}
            if diff:
                say(f'optim_in had different optimizer hyperparameters (saved -> flags, the flags are used): {diff}')
                gr.update(betas=betas, eps=a.eps, weight_decay=a.weight_decay)
                break
        n_steps_prev = sd.get('n_steps', 0)
        say(f'optim_in loaded (step {n_steps_prev})')
        del sd
    if not kept and a.eval_only:
        write_eval_log(S, dict(status='no_data', args=vars(a), world=a.world, data=dstats, adapter_in=served, episodes=0, loss_tokens=0, nll=None, wall_s=round(time.time() - t_start, 1)))
        say('no episodes: eval_log.json written without numbers')
        return
    if not kept:
        save_outputs(S, master, keys, opt, r, alpha, a, n_steps_prev, 0, dict(status='no_data', not_for_training=bool(a.not_for_training), args=vars(a), world=a.world, data=dstats, groups_used=0, loss_scale=dict(start_rel=rel0, source=rel_src, rel_ok=rel0, rel_bad=bad0, retries=0), groups_skipped=len(skipped), skipped=skipped, optimizer_steps=0, history=[], wall_s=round(time.time() - t_start, 1), final=None))
        say('no mixed groups: adapter_out = adapter_in, no optimizer step')
        return
    nparams = sum((p.numel() for p in flat))
    if not cpu_mode and nparams != lora_numel(r):
        raise ValueError(f'adapter has {nparams} parameters, an MLP-only r={r} LoRA of all 64 layers has {lora_numel(r)}: wrong layers or modules in adapter_in')
    proc_gb = a.proc_gb + HOST_LORA_COPIES * 4 * nparams / 2 ** 30
    cfg_over = {kv.split('=')[0]: int(kv.split('=')[1]) for kv in a.cfg.split(',') if kv}
    weights_gb = a.weights_gb + a.mixed_cpu_cache_gib
    pools = [rank_pool_bytes(rank_mem[x], rank_gpus[x], nparams, weights_gb=weights_gb, proc_gb=a.proc_gb, per_gpu_gb=a.per_gpu_gb) for x in range(a.world)]
    nontrunk = [nontrunk_gib(rank_gpus[x], nparams, weights_gb=weights_gb, proc_gb=a.proc_gb, per_gpu_gb=a.per_gpu_gb) for x in range(a.world)]
    say(f'LoRA {nparams / 1000000.0:.1f}M params ({4 * nparams / 2 ** 30:.2f} GiB fp32); host model per rank: weights {weights_gb} (including decoded cache budget) + process {proc_gb:.1f} + {a.per_gpu_gb} per GPU; pool GiB {[round(x / 2 ** 30, 1) for x in pools]}')
    time_model = tuple((float(x) for x in a.time_model.split(',')))
    block_extra = D_MODEL * 2 if a.block_retries else 0

    def plan_for(g_):
        """The plan for uniform groups of g_ GPUs: a group trains a trunk in the fitted group time (plan.group_model) and holds
        the K/V store + dK/dV ring on the host besides the single-worker buffers; g_ = 1 is the plain path."""
        rg = [x // g_ for x in rank_gpus]
        rk = [dict(ngpu=rg[x], pool_bytes=pools[x]) for x in range(a.world)]
        if g_ > 1:
            from q38par import ParGroup
            ex = ParGroup.extra_bytes_per_token(g_)
        else:
            ex = block_extra
        pl = plan_batch(mb_trunks, rk, make_gpu_tokens(a, nparams), model=group_model(time_model, g_, a.token_parallel_eff), k_fixed=a.ckpt_every, gdn_seg=cfg_over.get('gdn_seg', 8192), extra_per_token=ex)
        return (rg, rk, pl, ex)
    plans, perr = ({}, {})
    for g_ in tp_cands:
        try:
            plans[g_] = plan_for(g_)
        except PlanError as e:
            perr[g_] = e
    if not plans:
        e = perr[tp_cands[0]]
        longest = max((t for mb in mb_trunks for t in mb), key=lambda t: t['N'])
        raise PlanError(f"{e}. Longest trunk {longest['id']}: {longest['N']} tokens. Pool per rank GiB {[round(x / 2 ** 30, 1) for x in pools]}") from e
    tp = choose_group_size({g_: plans[g_][2]['makespan'] for g_ in plans})
    rank_groups, ranks, plan, extra_hb = plans[tp]
    ngroups = rank_groups[me]
    if len(tp_cands) > 1 or tp > 1:
        say(f"token parallelism: estimated seconds per pass by group size {dict(((g_, round(plans[g_][2]['makespan'])) for g_ in sorted(plans)))}{('; not plannable: ' + str({g_: str(e)[:80] for g_, e in perr.items()}) if perr else '')} -> group size {tp}")
    if tp > 1 and any((x % tp for x in rank_gpus)):
        say(f'token parallelism {tp}: GPUs per rank {rank_gpus} -> groups {rank_groups}; the leftover GPUs idle')
    if a.block_retries and tp > 1:
        say('--block-retries applies to group size 1 only: ignored for this phase')
    k = plan['k']
    off = sum(rank_groups[:me])
    mine = [slots[off:off + ngroups] for slots in plan['slots']]
    seqs = [order_seqs(st[off:off + ngroups]) for st in plan['starts']]
    hb = host_bytes_per_token(k, cfg_over.get('gdn_seg', 8192)) + extra_hb
    budget = HostBudget(ranks[me]['pool_bytes'])
    MEMWATCH.used = lambda: budget.used
    say(f'vm.max_map_count {MEMWATCH.max_map_count()}, mappings now {MEMWATCH.maps_now()}')
    if os.environ.get('MEMSERIES', '1') != '0' and MEMWATCH.series is None:
        MEMWATCH.series = open(os.path.join(S, f'memseries_r{a.rank}.jsonl'), 'a')
    say(f"plan: ckpt_every={k}, estimated seconds per pass for each k {plan['per_k']} (chosen {round(plan['makespan'])} s, minibatches {[round(x) for x in plan['mb_s']]}); host bytes {hb / 1024:.0f} KB/token; simulated host peak per rank {[round(x, 1) for x in plan['host_peak_gib']]} GiB of pools {[round(x['pool_bytes'] / 2 ** 30, 1) for x in ranks]}")
    for m in range(len(mine)):
        say(f"minibatch {m}: trunk tokens per GPU, rank {me}: {[sum((t['N'] for t in w)) for w in mine[m]]}; all ranks {[sum((sum((t['N'] for t in w)) for w in plan['slots'][m][sum(rank_groups[:x]):sum(rank_groups[:x + 1])])) for x in range(a.world)]}")
    active = [g for g in range(ngroups) if any((mine[m][g] for m in range(len(mine))))]
    workers = [None] * ngroups
    dev0 = 'cpu'
    for g in active:
        if tp > 1:
            from q38par import ParGroup
            devs = ['cpu'] * tp if cpu_mode else [f'cuda:{g * tp + i}' for i in range(tp)]
            workers[g] = ParGroup(hw, devs, master, alpha / r, cfg=Cfg(**cfg_over), ckpt='cpu', ckpt_every=k)
        else:
            dev = 'cpu' if cpu_mode else f'cuda:{g}'
            workers[g] = Worker(hw, dev, master, alpha / r, cfg=Cfg(**cfg_over), ckpt='cpu', ckpt_every=k)
            workers[g].block_retry = bool(a.block_retries)
    if not cpu_mode and (not a.no_warmup):
        for g in active:
            t0 = time.time()
            for w_ in workers[g].workers if tp > 1 else [workers[g]]:
                one_start = time.time()
                say(f'warmup start group {g} device {w_.dev} mode {a.warmup_mode}')
                with devctx(w_.dev):
                    (warmup_partial if a.warmup_mode == 'partial' else warmup)(w_)
                say(f'warmup end group {g} device {w_.dev}: {time.time() - one_start:.1f}s')
            say(f"warmup {('group' if tp > 1 else 'gpu')} {g}: {time.time() - t0:.0f}s")
    say(f"{len(active)} active {('token-parallel groups of ' + str(tp) + ' GPUs' if tp > 1 else 'GPU workers')} of {ngroups}, ckpt_every={k}, LoRA r={r} alpha={alpha} ({sum((p.numel() for p in flat)) / 1000000.0:.1f}M params); setup {time.time() - t_start:.0f}s, host mem {rss_gib()}")
    if a.eval_only:
        run_eval(a, S, sync, say, dict(me=me, mine=mine[0], workers=workers, active=active, budget=budget, kept=kept, nontrunk=nontrunk[me], dstats=dstats, served=served, lora=lora_cfg, k=k, t_start=t_start))
        for wk in workers:
            if wk is not None:
                wk.close()
        return
    total_steps = a.epochs * len(mine)
    old = {}
    hist = []
    step = 0

    def prepass(wk, ts):
        with devctx(wk.dev):
            for t in sorted(ts, key=lambda t: -t['N']):
                need = int(wk.host_bytes(t['N'], train=False))
                budget.acquire(need)
                try:
                    tt = trunk_tensors(t, wk.dev, a)
                    lp, aux = wk.trunk_logprobs(t['ids'], t['hidx'], t['tgt'], tt['samp'])
                    old[t['id']] = (lp.cpu(), aux['raw'].cpu())
                finally:
                    wk.release_host()
                    budget.release(need)
    if a.loss_mode == 'decoupled' and total_steps > 1 and (len(mine) > 1):
        t0 = time.time()
        ths = [threading.Thread(target=prepass, args=(workers[g], [t for m in mine for t in m[g]])) for g in active]
        [x.start() for x in ths]
        [x.join() for x in ths]
        say(f'prepass (old logprobs, no grad) {time.time() - t0:.0f}s, host mem {rss_gib()}')
    MEMWATCH.say = say
    for epoch in range(a.epochs):
        for mbi, ws in enumerate(mine):
            t0 = time.time()
            malloc_release()
            win = MEMWATCH.take_window()
            if step > 0:
                ex = nontrunk_excess(win, nontrunk[me])
                tot0, tot1 = budget.apply_excess(ex)
                say(f"host model check before minibatch {mbi}: non-trunk peak {win.get('anon_minus_budget', 0) / 2 ** 30:.1f} GiB measured vs {nontrunk[me]:.1f} modelled" + (f'; EXCESS {ex / 2 ** 30:.2f} GiB: the pool shrinks {tot0 / 2 ** 30:.1f} -> {tot1 / 2 ** 30:.1f} GiB' if tot1 < tot0 else ''))
            budget.begin_round()
            budget.check_fits([(t['id'], trunk_host_bytes(t, hb)) for g in active for t in mine[mbi][g]])
            maps0 = MEMWATCH.maps_now()
            MEMWATCH.event('mb_start', mb=step, maps=maps0, pool=budget.total)
            budget.peak, budget.waited = (budget.used, 0.0)
            stats = {k_: 0.0 for k_ in ('tok', 'loss', 'retries', 'fail', 'seq_tok', 'oom_retries', 'nonfinite', 'floor_hits', 'block_retries')}
            bsum = torch.zeros(NB, len(COLS), dtype=torch.float64)
            trunk_log = []
            gpu_time = {}
            gpu_peak = {}
            lock = threading.Lock()
            res = {}
            errs = {}
            dpo_metrics = None
            if dpo:
                scored, pre_errors = ({}, {})

                def dpo_prepass(g, wk, ts):
                    try:
                        with devctx(wk.dev):
                            for t in ts:
                                need = int(wk.host_bytes(t['N'], train=False))
                                budget.acquire(need)
                                try:
                                    while True:
                                        try:
                                            lp, _ = wk.trunk_logprobs(t['ids'], t['hidx'], t['tgt'], None)
                                            break
                                        except torch.OutOfMemoryError:
                                            if not shrink_qblock(wk, t['N']):
                                                raise
                                            torch.cuda.empty_cache()
                                    if not bool(torch.isfinite(lp).all()):
                                        raise ValueError(f"nonfinite DPO prepass: {t['id']}")
                                    scored[t['id']] = float(lp.double().sum())
                                finally:
                                    wk.release_host()
                                    budget.release(need)
                    except BaseException as exc:
                        pre_errors[g] = exc
                ths = [threading.Thread(target=dpo_prepass, args=(g, workers[g], ws[g])) for g in active if ws[g]]
                [x.start() for x in ths]
                [x.join() for x in ths]
                if pre_errors:
                    raise RuntimeError(f'DPO prepass failed: {pre_errors}')
                expected = {t['id'] for t in mb_trunks[mbi]}
                if set(scored) != expected:
                    raise ValueError('DPO prepass has missing or extra trunks')
                by_ep = {e['id']: e for e in kept}
                epi = {}
                for t in mb_trunks[mbi]:
                    e = by_ep[t['ep']]
                    meta = e['meta']
                    v = epi.setdefault(e['id'], dict(id=e['id'], group=e['group'], reward=e['reward'], ref_lp=meta['ref_lp'], rows=0, lp=0.0))
                    v['lp'] += scored[t['id']]
                    v['rows'] += len(t['tgt'])
                for eid, v in epi.items():
                    if v['rows'] != by_ep[eid]['meta']['loss_tokens']:
                        raise ValueError(f'DPO loss-token mismatch: {eid}')
                if n_steps_prev + step == 0 and max((abs(a.dpo_beta * (v['lp'] - v['ref_lp'])) for v in epi.values())) > 0.05:
                    raise ValueError('DPO initial policy/reference numerical gate failed')
                weights, dpo_metrics = dpo_weights(list(epi.values()), a.dpo_beta, a.rpo_alpha, a.dpo_seq)
                for t in mb_trunks[mbi]:
                    t['w'] = weights[t['ep']]
                mb_rms[mbi] = row_rms(mb_trunks[mbi])
            rel_mb = rel_cur
            rel_track = mb_rms[mbi] > 0 and (not a.loss_scale)
            wrel_mb = {}
            bad_mb = {}

            def work(g, wk, ts, sq):
                nonlocal bsum
                acc = [torch.zeros(p.shape, dtype=torch.float32) for p in wk.params()]
                scale = scale0 = scale_for(mbi, rel_mb)
                min_ratio = 2.0 ** math.ceil(math.log2(rel_floor / rel_mb) - 1e-09) if rel_track else 0.0
                bad = None
                tw = time.time()
                gpu = wk.dev.type == 'cuda'
                peak = 0.0
                with devctx(wk.dev):
                    for t, sq_ in zip(ts, sq):
                        need = trunk_host_bytes(t, hb)
                        budget.acquire(need, sq_)
                        try:
                            assert wk.host_bytes(t['N']) <= need, (wk.host_bytes(t['N']), need)
                            wk.reserve(t['N'])
                            tt = trunk_tensors(t, wk.dev, a)
                            have_old = t['id'] in old
                            o_lp = old[t['id']][0].to(wk.dev) if have_old else None
                            o_raw = old[t['id']][1].to(wk.dev) if have_old else None

                            def loss_fn(lp, c0, c1, raw=None):
                                if sft:
                                    return -lp.sum() * tt['w']
                                raw = lp.detach() if raw is None else raw
                                T_ = tt['temp'][c0:c1] if not a.no_samp else torch.ones_like(raw)
                                logr, keep, iw, _, _, _ = ratio_parts(a, lp, raw, tt['vlp'][c0:c1], tt['rawm'][c0:c1], T_, None if o_lp is None else o_lp[c0:c1], None if o_raw is None else o_raw[c0:c1])
                                _, pg = pg_terms(a, logr, tt['adv'])
                                if iw is not None:
                                    pg = pg * iw
                                return (pg * keep.float()).sum() * tt['w']
                            ok, status, scale_t0, tbad = (False, 'failed', scale, None)
                            last_sc = scale
                            tt0 = time.time()
                            for attempt in range(8):
                                last_sc = scale
                                for p in wk.params():
                                    p.grad = None
                                if gpu:
                                    torch.cuda.reset_peak_memory_stats(wk.dev)
                                if getattr(wk, 'block_retry', False):
                                    wk.min_loss_scale = scale0 * min_ratio if rel_track else scale / 4 ** 7
                                try:
                                    ok, lp, loss = wk.train_tree(t['ids'], None, t['hidx'], t['tgt'], loss_fn, scale, tt['samp'])
                                except torch.OutOfMemoryError:
                                    if not shrink_qblock(wk, t['N']):
                                        raise
                                    for p in wk.params():
                                        p.grad = None
                                    torch.cuda.empty_cache()
                                    say(f"worker {g}: CUDA OOM on a {t['N']}-token trunk, qblock -> {wk.qblock}")
                                    with lock:
                                        stats['oom_retries'] += 1
                                    ok = False
                                    continue
                                if not wk.fwd_finite:
                                    ok, status = (False, 'nonfinite_forward')
                                    break
                                gs = [p.grad for p in wk.params() if p.grad is not None]
                                ok = ok and bool(torch.stack([torch.isfinite(x).all() for x in gs]).all())
                                if ok:
                                    status = 'ok'
                                    break
                                if rel_track:
                                    r_ = rel_mb * scale / scale0
                                    tbad = r_ if tbad is None else min(tbad, r_)
                                    if scale <= scale0 * min_ratio * (1 + 1e-09):
                                        status = 'floor'
                                        break
                                    scale = max(scale / 4, scale0 * min_ratio)
                                else:
                                    scale /= 4
                                with lock:
                                    stats['retries'] += 1
                            if status != 'ok':
                                at = last_sc
                                scale = scale_t0
                                with lock:
                                    stats['fail'] += 1
                                    if status == 'nonfinite_forward':
                                        stats['nonfinite'] += 1
                                    elif status == 'floor':
                                        stats['floor_hits'] += 1
                                    trunk_log.append(dict(id=t['id'], gpu=g, N=t['N'], rows=len(t['tgt']), status=status, s=round(time.time() - tt0, 2), attempts_scale=at))
                                why = {'nonfinite_forward': 'the forward pass produced NaN/inf (lp or loss); not retried', 'floor': f'still overflowing at the rel floor {rel_floor:g} (loss scale {at:g})', 'failed': f'no attempt succeeded (last loss scale {at:g}, CUDA OOM or overflow)'}[status]
                                say(f"!!! worker {g}: trunk {t['id']} ({t['N']} tokens) MASKED, it adds nothing to the gradient: {why}; loss scale back to {scale:g}")
                                continue
                            bst = getattr(wk, 'block_stats', None) or {}
                            brt = int(bst.get('retries', 0))
                            if brt and rel_track:
                                r_ = rel_mb * scale / scale0
                                tbad = r_ if tbad is None else min(tbad, r_)
                            if tbad is not None:
                                bad = tbad if bad is None else min(bad, tbad)
                            gn2 = 0.0
                            for x, p in zip(acc, wk.params()):
                                if p.grad is not None:
                                    gc = p.grad.cpu()
                                    gn2 += float(torch.linalg.vector_norm(gc.float())) ** 2
                                    x.add_(gc, alpha=1.0 / scale)
                                p.grad = None
                            gn_sc = math.sqrt(gn2)
                            scale_sub = scale
                            if brt:
                                scale = scale_sub * bst['min_factor']
                                with lock:
                                    stats['retries'] += brt
                                    stats['block_retries'] += brt
                            if a.loss_mode == 'decoupled' and (not have_old):
                                old[t['id']] = (lp.cpu(), wk.head_aux['raw'].cpu())
                            bs = tree_stats(a, lp, wk.head_aux, tt, o_lp, o_raw)
                            dt = time.time() - tt0
                            pk = torch.cuda.max_memory_allocated(wk.dev) / 2 ** 30 if gpu else 0.0
                            peak = max(peak, pk)
                            say(f"mb {mbi} worker {g}: {t['N']}-token trunk {t['id']} done in {dt:.0f}s ({t['N'] / max(dt, 1e-09):.0f} tok/s), loss scale {scale_sub:g}, scaled grad norm {gn_sc:.3g}" + (f", {brt} block retries (lowest scale {scale:g}, blocks {[b for b in bst['blocks'] if b[1]]})" if brt else '') + f', GPU peak {pk:.2f} GiB, host mem {rss_gib()}')
                            with lock:
                                bsum += bs
                                stats['tok'] += len(t['tgt'])
                                stats['seq_tok'] += t['N']
                                stats['loss'] += loss
                                trunk_log.append(dict(id=t['id'], gpu=g, N=t['N'], rows=len(t['tgt']), s=round(dt, 2), peak_gib=round(pk, 2), attempts_scale=scale, gn_scaled=round(gn_sc, 4), scale_sub=scale_sub))
                                if sft:
                                    trunk_log[-1]['nll_sum'] = round(float(bs[:, COLS.index('nll')].sum()), 3)
                        finally:
                            wk.release_host()
                            budget.release(need)
                if gpu:
                    torch.cuda.synchronize(wk.dev)
                if rel_track:
                    wrel_mb[g] = rel_mb * scale / scale0
                    if bad is not None:
                        bad_mb[g] = bad
                gpu_time[g] = time.time() - tw
                gpu_peak[g] = peak
                res[g] = acc

            def work_safe(g, wk, ts, sq):
                try:
                    work(g, wk, ts, sq)
                except BaseException as e:
                    errs[g] = e
                    say(f'worker {g} error: {traceback.format_exc()}')
                finally:
                    for sq_ in sq:
                        budget.skip(sq_)
            ths = [threading.Thread(target=work_safe, args=(g, workers[g], ws[g], seqs[mbi][g])) for g in active if ws[g]]
            [x.start() for x in ths]
            [x.join() for x in ths]
            for g, e in errs.items():
                raise RuntimeError(f'worker {g} failed') from e
            t_fb = time.time() - t0
            grad = torch.zeros(sum((p.numel() for p in flat)))
            for acc in res.values():
                grad += torch.cat([x.flatten().cpu() for x in acc])
            rel_start, rel_low = (rel_mb, min(wrel_mb.values(), default=None))
            if rel_track and wrel_mb:
                if bad_mb:
                    bad_cur = min([bad_cur] * (bad_cur is not None) + list(bad_mb.values()))
                if stats['retries'] > 0:
                    rel_cur = rel_low
                    say(f"loss scale: {int(stats['retries'])} retries in this minibatch: rank {me} continues at rel {rel_cur:g} (started at {rel_start:g}; lowest rel that overflowed before a trunk worked: {('none' if bad_cur is None else format(bad_cur, 'g'))})")
                elif stats['fail'] == 0:
                    cap = rel_max if bad_cur is None else min(rel_max, max(rel_cur, bad_cur / 2))
                    new = max(rel_cur, min(rel_cur * 2, cap))
                    if new > rel_cur:
                        say(f'loss scale: no retries or failures in this minibatch: rank {me} raises rel {rel_cur:g} -> {new:g} (ceiling {cap:g})')
                    rel_cur = new
            hchk = host_check(me, nontrunk[me], budget.peak)
            say(hchk['msg'])
            maps1 = MEMWATCH.maps_now()
            MEMWATCH.event('mb_end', mb=step, maps=maps1, maps_max=MEMWATCH.maps_pk, pool=budget.total)
            rstats = dict(stats, rank=me, fwd_bwd_s=round(t_fb, 1), gpu_s={g: round(x, 1) for g, x in gpu_time.items()}, gpu_peak_gib={g: round(x, 2) for g, x in gpu_peak.items()}, rss_gib=rss_gib(), host_budget_peak_gib=round(budget.peak / 2 ** 30, 1), host_wait_s=round(budget.waited, 1), host_plan_peak_gib=hchk['planned'], host_real_anon_pk_gib=hchk['real'], host_pool_gib=round(budget.total / 2 ** 30, 2), maps_start=maps0, maps_end=maps1, maps_max=MEMWATCH.maps_pk, rel_start=rel_start if rel_track else None, rel_low=rel_low, rel_ok=rel_cur if rel_track else None, rel_bad=bad_cur, buckets=bsum.tolist(), trunks=trunk_log)
            t1 = time.time()
            all_stats = [rstats]
            o_ = 0
            for p in flat:
                p.grad = grad[o_:o_ + p.numel()].view_as(p)
                o_ += p.numel()
            gn = torch.nn.utils.clip_grad_norm_(flat, a.clip_grad if a.clip_grad > 0 else float('inf')).item()
            lr_now = lr_at(a.lr_schedule, a.lr, n_steps_prev + step)
            for gr in opt.param_groups:
                gr['lr'] = lr_now
            if dpo and any((s_['fail'] for s_ in all_stats)):
                raise RuntimeError('DPO step skipped: at least one trunk failed; no optimizer update')
            opt.step()
            opt.zero_grad(set_to_none=True)
            newp = torch.cat([p.detach().flatten() for p in flat])
            t_sync = time.time() - t1
            for wk in workers:
                if wk is not None:
                    wk.set_params(master)
            rel_hist.append(min([s_['rel_ok'] for s_ in all_stats if s_.get('rel_ok')], default=None))
            bad_hist.append(min([s_['rel_bad'] for s_ in all_stats if s_.get('rel_bad')], default=None))
            agg = {k_: sum((s_[k_] for s_ in all_stats)) for k_ in stats}
            rel_lows = [s_['rel_low'] for s_ in all_stats if s_.get('rel_low')]
            B = torch.tensor([s_['buckets'] for s_ in all_stats], dtype=torch.float64).sum(0)
            tot = B.sum(0)
            c = {n: i for i, n in enumerate(COLS)}

            def frac(num, den):
                return round(float(num / den), 5) if den > 0 else None
            if sft:
                buckets = {BUCKET_NAMES[b]: dict(rows=int(B[b, c['rows']]), nll=frac(B[b, c['nll']], B[b, c['rows']])) for b in range(NB) if B[b, c['rows']] > 0}
            else:
                buckets = {BUCKET_NAMES[b]: dict(rows=int(B[b, c['rows']]), mean_abs_logr=frac(B[b, c['abs_logr']], B[b, c['has_v']]), mean_logr=frac(B[b, c['logr']], B[b, c['has_v']]), clip_frac=frac(B[b, c['clipped']], B[b, c['used']]), masked_frac=frac(B[b, c['masked']], B[b, c['has_v']]), entropy=frac(B[b, c['entropy']], B[b, c['rows']]), outside=int(B[b, c['outside']])) for b in range(NB) if B[b, c['rows']] > 0}
            h = dict(step=step, epoch=epoch, minibatch=mbi, loss=agg['loss'], grad_norm=gn, lr=lr_now, grad_clipped=bool(a.clip_grad > 0 and gn > a.clip_grad), clip_frac=frac(tot[c['clipped']], tot[c['used']]), masked_frac=frac(tot[c['masked']], tot[c['has_v']]), tis_cap_frac=frac(tot[c['tis_capped']], tot[c['has_v']]), mean_abs_logr=frac(tot[c['abs_logr']], tot[c['has_v']]), gap_raw_mean_abs=frac(tot[c['gap_raw']], tot[c['n_raw']]), entropy=frac(tot[c['entropy']], tot[c['rows']]), outside_support_tokens=int(tot[c['outside']]), loss_rows=int(tot[c['rows']]), rows_with_vllm_logprob=int(tot[c['has_v']]), seq_tokens=int(agg['seq_tok']), loss_scale_retries=int(agg['retries']), block_retries=int(agg['block_retries']), oom_retries=int(agg['oom_retries']), failed_trunks=int(agg['fail']), nonfinite_trunks=int(agg['nonfinite']), rel_floor_hits=int(agg['floor_hits']), loss_scale_rel=dict(start=min([s_['rel_start'] for s_ in all_stats if s_.get('rel_start')], default=None), lowest_used=min(rel_lows, default=None), next=rel_hist[-1], bad=bad_hist[-1]), buckets=buckets, sync_s=round(t_sync, 1), step_wall_s=round(time.time() - t0, 1), per_rank=[{k_: s_[k_] for k_ in ('rank', 'fwd_bwd_s', 'gpu_s', 'gpu_peak_gib', 'rss_gib', 'seq_tok', 'host_budget_peak_gib', 'host_wait_s', 'host_plan_peak_gib', 'host_real_anon_pk_gib', 'host_pool_gib', 'maps_start', 'maps_end', 'maps_max')} for s_ in all_stats], trunks=[x for s_ in all_stats for x in s_['trunks']], lora_B_norm=sum((master[i][n][1].detach().float().pow(2).sum().item() for i in master for n in master[i])) ** 0.5)
            if sft:
                h.update(nll=frac(tot[c['nll']], tot[c['rows']]), loss_tokens=int(tot[c['rows']]), trunk_tokens=int(agg['seq_tok']), global_step=n_steps_prev + step + 1, tok_s=round(agg['seq_tok'] / max(h['step_wall_s'], 1e-09), 1))
                for k_ in ('clip_frac', 'masked_frac', 'tis_cap_frac', 'mean_abs_logr', 'gap_raw_mean_abs', 'entropy', 'outside_support_tokens', 'rows_with_vllm_logprob'):
                    h[k_] = None
            if dpo:
                h.update(dpo_metrics)
            hist.append(h)
            say(json.dumps({k_: v for k_, v in h.items() if k_ != 'trunks'}))
            step += 1
    tl = dict(status='ok', not_for_training=bool(a.not_for_training), args=vars(a), world=a.world, rank_gpus=rank_gpus, served_adapter=served, lora=lora_cfg, data=dstats, tokens=tok_summary, plan=dict(k=k, per_k=plan['per_k'], est_s=round(plan['makespan']), host_peak_gib=plan['host_peak_gib'], host_bytes_per_token=hb), groups_used=len(gl), groups_skipped=len(skipped), skipped=skipped, episodes_used=[(e['id'], e['group'], e['reward'], round(e['adv'], 4)) for e in kept], loss_scale=dict(start_rel=rel0, source=rel_src, rel_ok=next((x for x in reversed(rel_hist) if x), rel0), rel_bad=min([x for x in bad_hist if x], default=bad0), rel_lowest_used=min([h_['loss_scale_rel']['lowest_used'] for h_ in hist if h_['loss_scale_rel']['lowest_used']], default=None), rel_floor=rel_floor, rel_max=rel_max, retries=sum((h_['loss_scale_retries'] for h_ in hist)), failed_trunks=sum((h_['failed_trunks'] for h_ in hist)), nonfinite_trunks=sum((h_['nonfinite_trunks'] for h_ in hist)), floor_hits=sum((h_['rel_floor_hits'] for h_ in hist))), optimizer_steps=step, optimizer_steps_total=n_steps_prev + step, ckpt_every=k, history=hist, wall_s=round(time.time() - t_start, 1), final=hist[-1] if hist else None)
    n = save_outputs(S, master, keys, opt, r, alpha, a, n_steps_prev, step, tl)
    say(f'saved adapter_out ({n} tensors), optim_out, train_log.json; total {time.time() - t_start:.0f}s')
    for wk in workers:
        if wk is not None:
            wk.close()

def write_json_atomic(path, obj, **kw):
    """json to path.tmp, then os.replace: a reader (another rank over shared storage, the next phase) never sees half a file."""
    with open(path + '.tmp', 'w') as f:
        json.dump(obj, f, **kw)
    os.replace(path + '.tmp', path)

def write_eval_log(S, obj):
    write_json_atomic(os.path.join(S, 'eval_log.json'), obj, indent=1)

def run_eval(a, S, sync, say, ctx):
    """--eval-only: forward-only NLL of every loss token (raw distribution) with the loaded adapter, planned and
    memory-budgeted like a training pass (the single minibatch of the plan). Every rank scores its trunks; rank 0 gathers
    them locally and writes eval_log.json. An episode with a trunk that failed (non-finite
    logprobs) is reported as incomplete and left out of every aggregate."""
    me, mine, workers, active, budget, kept = (ctx['me'], ctx['mine'], ctx['workers'], ctx['active'], ctx['budget'], ctx['kept'])
    t0 = time.time()
    MEMWATCH.take_window()
    out, errs, lock = ([], {}, threading.Lock())
    peaks = {}

    def work(g, wk, ts):
        gpu = wk.dev.type == 'cuda'
        with devctx(wk.dev):
            for t in ts:
                need = int(wk.host_bytes(t['N'], train=False))
                budget.acquire(need)
                try:
                    tt = trunk_tensors(t, wk.dev, a)
                    tt0 = time.time()
                    if gpu:
                        torch.cuda.reset_peak_memory_stats(wk.dev)
                    while True:
                        try:
                            lp, _ = wk.trunk_logprobs(t['ids'], t['hidx'], t['tgt'], None)
                            break
                        except torch.OutOfMemoryError:
                            if not shrink_qblock(wk, t['N']):
                                raise
                            torch.cuda.empty_cache()
                            say(f"eval worker {g}: CUDA OOM on a {t['N']}-token trunk, qblock -> {wk.qblock}")
                    lp = lp.float()
                    ok = bool(torch.isfinite(lp).all())
                    bn = torch.zeros(NB, dtype=torch.float64, device=lp.device)
                    br = torch.zeros(NB, dtype=torch.float64, device=lp.device)
                    bn.index_add_(0, tt['bucket'], (-lp).double())
                    br.index_add_(0, tt['bucket'], torch.ones_like(lp, dtype=torch.float64))
                    dt = time.time() - tt0
                    pk = torch.cuda.max_memory_allocated(wk.dev) / 2 ** 30 if gpu else 0.0
                    e = dict(id=t['id'], ep=t['ep'], N=t['N'], rows=len(t['tgt']), ok=ok, nll_sum=float((-lp).double().sum()), bucket_nll=bn.cpu().tolist(), bucket_rows=br.cpu().tolist(), s=round(dt, 2), peak_gib=round(pk, 2), gpu=g)
                    with lock:
                        out.append(e)
                        peaks[g] = max(peaks.get(g, 0.0), pk)
                    say(f"eval worker {g}: {t['N']}-token trunk {t['id']} {len(t['tgt'])} rows nll {e['nll_sum'] / max(1, len(t['tgt'])):.4f}/token in {dt:.0f}s ({t['N'] / max(dt, 1e-09):.0f} tok/s){('' if ok else ' NON-FINITE')}, GPU peak {pk:.2f} GiB, host mem {rss_gib()}")
                finally:
                    wk.release_host()
                    budget.release(need)
        if gpu:
            torch.cuda.synchronize(wk.dev)

    def work_safe(g, wk, ts):
        try:
            work(g, wk, ts)
        except BaseException as e:
            errs[g] = e
            say(f'eval worker {g} error: {traceback.format_exc()}')
    ths = [threading.Thread(target=work_safe, args=(g, workers[g], mine[g])) for g in active if mine[g]]
    [x.start() for x in ths]
    [x.join() for x in ths]
    for g, e in errs.items():
        raise RuntimeError(f'eval worker {g} failed') from e
    win = MEMWATCH.take_window().get('anon')
    hchk = host_check(me, ctx['nontrunk'], budget.peak, None if win is None else round(win / 2 ** 30, 1))
    say(hchk['msg'])
    part = dict(trunks=out, rank=me, peaks={str(g): round(x, 2) for g, x in peaks.items()}, rss_gib=rss_gib(), host_budget_peak_gib=round(budget.peak / 2 ** 30, 1), host_plan_peak_gib=hchk['planned'], host_real_anon_pk_gib=hchk['real'], wall_s=round(time.time() - t0, 1))
    parts = [part]
    trunks = [t for p_ in parts for t in p_['trunks']]
    meta = {e['id']: e for e in kept}
    eps = {}
    for t in trunks:
        d = eps.setdefault(t['ep'], dict(id=t['ep'], nll_sum=0.0, tokens=0, trunk_tokens=0, trunks=0, ok=True))
        d['nll_sum'] += t['nll_sum']
        d['tokens'] += t['rows']
        d['trunk_tokens'] += t['N']
        d['trunks'] += 1
        d['ok'] &= t['ok']
    expect = {e['id']: len(e['trunks']) for e in kept}
    for eid, d in eps.items():
        m = meta[eid]['meta']
        d.update(task=meta[eid]['task'], lang=m.get('lang'), repo=m.get('repo'))
        d['ok'] = d['ok'] and d['trunks'] == expect[eid]
        d['nll'] = round(d['nll_sum'] / max(1, d['tokens']), 5)
        d['nll_sum'] = round(d['nll_sum'], 3)
    good = [d for d in eps.values() if d['ok']]
    tok = sum((d['tokens'] for d in good))

    def agg(ds):
        n = sum((d['tokens'] for d in ds))
        return dict(episodes=len(ds), tokens=n, nll=round(sum((d['nll_sum'] for d in ds)) / n, 5) if n else None)
    by_lang = {}
    for d in good:
        by_lang.setdefault(d.get('lang') or '?', []).append(d)
    bn, br = (torch.zeros(NB, dtype=torch.float64), torch.zeros(NB, dtype=torch.float64))
    for t in trunks:
        if eps[t['ep']]['ok']:
            bn += torch.tensor(t['bucket_nll'], dtype=torch.float64)
            br += torch.tensor(t['bucket_rows'], dtype=torch.float64)
    wall = time.time() - ctx['t_start']
    ev_s = time.time() - t0
    log_ = dict(status='ok', args=vars(a), world=a.world, adapter_in=ctx['served'], lora=ctx['lora'], data=ctx['dstats'], episodes=len(good), episodes_incomplete=[d['id'] for d in eps.values() if not d['ok']], trunks=len(trunks), loss_tokens=tok, trunk_tokens=sum((t['N'] for t in trunks)), nll=round(sum((d['nll_sum'] for d in good)) / tok, 5) if tok else None, nll_sum=round(sum((d['nll_sum'] for d in good)), 3), nll_episode_mean=round(sum((d['nll'] for d in good)) / len(good), 5) if good else None, by_lang={k_: agg(v) for k_, v in sorted(by_lang.items())}, by_bucket={BUCKET_NAMES[b]: dict(rows=int(br[b]), nll=round(float(bn[b] / br[b]), 5)) for b in range(NB) if br[b] > 0}, per_episode=sorted(eps.values(), key=lambda d: d['id']), eval_s=round(ev_s, 1), wall_s=round(wall, 1), tok_s=round(sum((t['N'] for t in trunks)) / max(ev_s, 1e-09), 1), ckpt_every=ctx['k'], per_rank=[dict(rank=p_['rank'], gpu_peak_gib=p_['peaks'], rss_gib=p_['rss_gib'], host_budget_peak_gib=p_['host_budget_peak_gib'], host_plan_peak_gib=p_.get('host_plan_peak_gib'), host_real_anon_pk_gib=p_.get('host_real_anon_pk_gib'), wall_s=p_['wall_s']) for p_ in parts], trunk_log=[{k_: v for k_, v in t.items() if not k_.startswith('bucket')} for t in trunks])
    write_eval_log(S, log_)
    say(f"eval: {len(good)} episodes, {tok} loss tokens, nll {log_['nll']} per token (episode mean {log_['nll_episode_mean']}), {ev_s:.0f}s ({log_['tok_s']} trunk tok/s); wrote eval_log.json")

def sha256_file(path):
    h = hashlib.sha256()
    with open(path, 'rb') as f:
        for b in iter(lambda: f.read(1 << 24), b''):
            h.update(b)
    return h.hexdigest()

def check_served(S, ain, say):
    """adapter_in must be the adapter the rollouts were served with (it is the policy the recorded logprobs belong
    to). The served sha256 of adapter_model.safetensors comes from STEP_DIR/served_adapter.json {"sha256"} or from the
    loop's STEP_DIR/phases.json up_in.adapter_sha256 (whose per-replica sanity checks must all be sha_ok).
    Raises if neither exists or the hash differs."""
    want, src = (None, None)
    p = os.path.join(S, 'served_adapter.json')
    if os.path.exists(p):
        want, src = (json.load(open(p))['sha256'], 'served_adapter.json')
    else:
        ph = os.path.join(S, 'phases.json')
        up = json.load(open(ph)).get('up_in') or {} if os.path.exists(ph) else {}
        if up.get('adapter_sha256'):
            bad = [c.get('group') for c in up.get('sanity') or [] if not c.get('sha_ok', False)]
            if bad:
                raise RuntimeError(f'phases.json up_in: replicas not serving adapter_in (sha mismatch): {bad}')
            want, src = (up['adapter_sha256'], 'phases.json up_in')
    f = os.path.join(ain, 'adapter_model.safetensors')
    if not os.path.exists(f) and (want is None or (src == 'served_adapter.json' and (not want))):
        say('no adapter_in and no served adapter hash: rollouts were served by the base policy; fresh zero-B adapter')
        return dict(sha256=None, source='base policy')
    if want is None:
        raise RuntimeError('no served-adapter hash in STEP_DIR (served_adapter.json {"sha256"} or phases.json up_in.adapter_sha256): cannot verify that adapter_in is the rollout policy')
    if not os.path.exists(f):
        raise RuntimeError(f'rollouts were served with adapter {want[:12]} ({src}) but STEP_DIR has no adapter_in/')
    got = sha256_file(f)
    if got != want:
        raise RuntimeError(f'adapter_in sha256 {got[:12]} != served {want[:12]} ({src})')
    say(f'adapter_in = served adapter (sha256 {got[:12]}, from {src})')
    return dict(sha256=got, source=src)

def persist_loss_scale(oout, ls, steps_total):
    """optim_out/loss_scale.json = {rel_ok, rel_bad, source, steps_total}: rel_ok is the loss scale (relative to the rms row
    weight) the NEXT minibatch would start at, so the next phase (loop.py hard-links optim_out/ to its optim_in/) begins where
    this one left off; only this trainer reads it (at its start, as optim_in/loss_scale.json). Written atomically. Without a
    rel_ok (never in practice: rel0 is positive) a file an earlier run of this phase left behind would be stale: removed."""
    f = os.path.join(oout, LOSS_SCALE_FILE)
    if ls and ls.get('rel_ok'):
        write_json_atomic(f, dict(rel_ok=ls['rel_ok'], rel_bad=ls.get('rel_bad'), source=ls.get('source'), steps_total=steps_total))
        return True
    if os.path.exists(f):
        os.remove(f)
    return False

def save_outputs(S, master, keys, opt, r, alpha, a, n_prev, n_steps, tl):
    aout, oout = (os.path.join(S, 'adapter_out'), os.path.join(S, 'optim_out'))
    n = save_adapter(master, aout, r, alpha, getattr(torch, a.save_dtype), base_model=os.environ.get('Q38_MODEL_DIR', 'Qwen/Qwen3.8-27B-FP8'))
    os.makedirs(oout, exist_ok=True)
    save_atomic(dict(opt=opt.state_dict(), keys=[list(k_) for k_ in keys], n_steps=n_prev + n_steps, lr=a.lr), os.path.join(oout, 'optimizer.pt'))
    tl['optimizer_steps_total'] = n_prev + n_steps
    persist_loss_scale(oout, tl.get('loss_scale'), n_prev + n_steps)
    with open(os.path.join(S, 'train_log.json.tmp'), 'w') as f:
        json.dump(tl, f, indent=1)
    os.replace(os.path.join(S, 'train_log.json.tmp'), os.path.join(S, 'train_log.json'))
    return n

def rss_gib():
    try:
        s = open('/proc/self/status').read()
        d = dict(rss=round(int(s.split('VmRSS:')[1].split()[0]) / 2 ** 20, 1), hwm=round(int(s.split('VmHWM:')[1].split()[0]) / 2 ** 20, 1))
    except Exception:
        return None
    d.update(MEMWATCH.peaks())
    return d

class MemWatch:
    """Container cgroup (v2) memory sampled every 2 s: running max of memory.current (what --memory limits) and
    of memory.stat anon / file / shmem (kernel 5.15 has no memory.peak)."""

    def __init__(self, every=2.0, jump_gib=1.5):
        self.every, self.lock, self.pk = (every, threading.Lock(), {})
        self.jump, self.say = (jump_gib * 2 ** 30, None)
        self.used = None
        self.series = None
        self.wlock = threading.Lock()
        self.series_errors = 0
        self.win = {}
        self.maps_every, self.maps_pk, self.maps_n = (5, 0, 0)

    @staticmethod
    def count_maps():
        """Lines of /proc/self/maps = the process's memory mappings (each allocation above the 64 KiB mmap threshold is one);
        the kernel refuses new ones at vm.max_map_count. None when unreadable."""
        try:
            with open('/proc/self/maps', 'rb') as f:
                return sum((1 for _ in f))
        except OSError:
            return None

    @staticmethod
    def max_map_count():
        try:
            return int(open('/proc/sys/vm/max_map_count').read())
        except (OSError, ValueError):
            return None

    def write_series(self, rec):
        """One memseries line. A failing write (shared storage hiccup, closed file) must not kill the sampler thread (the pool's
        self-correction reads its windows) nor the trainer's main thread (event()): counted, warned once, skipped."""
        if self.series is not None:
            try:
                with self.wlock:
                    self.series.write(json.dumps(rec) + chr(10))
                    self.series.flush()
            except (OSError, ValueError) as e:
                self.series_errors += 1
                if self.series_errors == 1:
                    print(f'WARNING: memseries write failed ({type(e).__name__}: {e}); further failures are counted, not printed', file=sys.stderr, flush=True)

    def event(self, ev, **kw):
        """One memseries line {t, ev, ...} (no anon/used keys: readers of the samples skip it)."""
        self.write_series(dict(t=round(time.time(), 1), ev=ev, **kw))

    def maps_now(self):
        """Count the mappings now and fold it into the running max (and the series, as an event line)."""
        n = self.count_maps()
        if n is not None:
            with self.lock:
                self.maps_pk = max(self.maps_pk, n)
        return n

    @staticmethod
    def sample():
        try:
            d = {'cg': int(open('/sys/fs/cgroup/memory.current').read())}
            for line in open('/sys/fs/cgroup/memory.stat'):
                k, v = line.split()
                if k in ('anon', 'file', 'shmem'):
                    d[k] = int(v)
            return d
        except Exception:
            return {}

    def start(self):

        def run():
            while True:
                d = self.sample()
                u = self.used() if self.used is not None else None
                if u is not None and 'anon' in d:
                    d['anon_minus_budget'] = d['anon'] - u
                self.maps_n += 1
                maps = self.maps_now() if self.maps_n % self.maps_every == 1 else None
                if maps is not None:
                    d_extra = dict(maps=maps)
                else:
                    d_extra = {}
                self.write_series(dict(t=round(time.time(), 1), used=u, **d, **d_extra))
                with self.lock:
                    prev = self.pk.get('cg', 0)
                    for k, v in d.items():
                        if k == 'anon_minus_budget':
                            self.pk['anon_minus_budget_min'] = min(self.pk.get('anon_minus_budget_min', v), v)
                        self.pk[k] = max(self.pk.get(k, 0), v)
                        self.win[k] = max(self.win.get(k, 0), v)
                if self.say is not None and d.get('cg', 0) > prev + self.jump:
                    me = threading.get_ident()
                    st = ''.join((f'\n  -- thread {tid}:\n' + ''.join(traceback.format_stack(f)[-6:]) for tid, f in sys._current_frames().items() if tid != me))
                    self.say(f"host mem jump {prev / 2 ** 30:.1f} -> {d['cg'] / 2 ** 30:.1f} GiB { {k: round(v / 2 ** 30, 1) for k, v in d.items()}}; stacks:{st}")
                time.sleep(self.every)
        threading.Thread(target=run, daemon=True).start()

    def peaks(self):
        with self.lock:
            return {f'{k}_pk': round(v / 2 ** 30, 1) for k, v in self.pk.items()}

    def take_window(self):
        """The running max of every sampled value (bytes) since the previous call, and a fresh window."""
        with self.lock:
            w, self.win = (self.win, {})
            return w
MEMWATCH = MemWatch()
if __name__ == '__main__':
    main()
