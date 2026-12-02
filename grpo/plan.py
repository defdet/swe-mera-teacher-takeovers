"""Capacity-aware assignment of trunks to GPUs (pure python; every rank computes the same plan from the same data).

Host RAM is what bounds the trunk length: the residual stream, its layer-input checkpoints and the recomputed block
inputs live in page-locked host memory (Worker.host_bytes), the GDN boundary states in ordinary host memory, so one
trunk of T tokens takes T x host_bytes_per_token(k) on its host while it trains, and nothing before or after. The GPU
holds O(chunk) activations plus the attention layer's K/V and fp32 dK/dV (a measured per-token slope, gpu_max_tokens).

Hosts differ a lot (worker 126 GB vs worker 251 GB), and a host cannot run all its GPUs on 100k-token trunks at once, so the
plan is a list schedule with a byte budget per host: trunks are placed longest first on the GPU where they would
FINISH first, a trunk starting only when its GPU is free and its host has the bytes (earliest start from the
reservation timeline of the host). The runtime does the same with a byte budget (grpo_step.HostBudget): a GPU worker
waits for bytes, never for a slot, and serves the trunks of a rank in this plan's order (order_seqs: by planned start). A trunk that does not fit one host's pool alone, or one GPU, raises PlanError with the
numbers (the phase stops; nothing is dropped or truncated).

plan_batch() runs this for the candidate checkpoint intervals k and returns the k with the smallest estimated makespan
(sum over minibatches of the last finish time).
"""
import math

D_MODEL = 5120
N_LAYERS = 64
GDN_BND_BYTES_8192 = 18_800      # GDN boundary states (S0 fp32 + conv context, 48 layers) per token at gdn_seg 8192


class PlanError(RuntimeError):
    pass


def units(k):
    """Host [T, D] fp16 buffers one trunk holds: R/G (1) + checkpoints (ceil(64/k)) + parked recompute inputs (k-1)."""
    return 1 + math.ceil(N_LAYERS / k) + max(k - 1, 0)


def host_bytes_per_token(k, gdn_seg=8192):
    """Host bytes per trunk token while it trains at checkpoint interval k (matches Worker.host_bytes + the GDN
    boundary states recorded by the forward)."""
    return units(k) * D_MODEL * 2 + GDN_BND_BYTES_8192 * 8192 // gdn_seg


TIME_MODEL = (7.0, 7.37e-3, 7.4e-8)   # F, a, b at k=8, fit to the G4 probes (see trunk_seconds)


# Token-parallel group of g GPUs (q38par.ParGroup), measured at g = 2 on 2080 Ti against the single Worker:
#   5278 tokens 31 s (single 45 s), 32768 tokens 179 s (333 s), 65536 tokens 434 s (~810 s by the single model).
# The fixed cost F (streaming the layer weights) is paid by every member and does not shrink; the token-proportional part
# divides by g and carries a wavefront fill/drain overhead delta(N) = (g - 1) x (GROUP_D0 + GROUP_D1 / N) (fit: D0 0.065,
# D1 550 reproduce the three points within 2%). Still a quadratic in N, so the planner's (F, a, b) form is kept. For g > 2
# this is an extrapolation (simulated efficiencies 0.83-0.99); the g = 2 fit is the measured one.
GROUP_D0, GROUP_D1 = 0.065, 550.0


def group_model(model, g, flat_eff=None):
    """(F, a, b) time model of a token-parallel group of g GPUs from the single-GPU model. flat_eff overrides the fitted
    overhead with a flat efficiency (speed = g x flat_eff of one GPU, everything divided, as before)."""
    F, a, b = model
    if g <= 1:
        return (F, a, b)
    if flat_eff:
        return (F / (g * flat_eff), a / (g * flat_eff), b / (g * flat_eff))
    k = g - 1
    return (F + a * k * GROUP_D1 / g, (a * (1 + k * GROUP_D0) + b * k * GROUP_D1) / g, b * (1 + k * GROUP_D0) / g)


def choose_group_size(makespans, margin=0.97):
    """{group size: estimated makespan of its plan} -> the size to use: the smallest, and each larger one only when its
    estimate is more than 3% faster than the best so far (a bigger group uses more host memory per trunk and its fitted
    time model is the less certain one)."""
    tp = min(makespans)
    for g in sorted(makespans):
        if makespans[g] < makespans[tp] * margin:
            tp = g
    return tp


HEAD_ROW_BYTES = D_MODEL * 2      # Worker.head stashes one fp16 [D] gradient row per loss row on the (pageable) host


def trunk_host_bytes(t, per_token):
    """Host bytes a trunk {"N", "tgt"?} holds while it trains: N x per_token (R/G, checkpoints, scratch, GDN states) plus
    the head's per-loss-row gradient stash (len(t["tgt"]) rows when the trunk has them)."""
    return int(t["N"] * per_token) + len(t.get("tgt") or ()) * HEAD_ROW_BYTES


def trunk_seconds(n, k, model=TIME_MODEL):
    """Estimated fwd+bwd seconds of an n-token trunk on one 2080 Ti: F + a n + b n^2 at k=8 (F: fixed cost, a: MLP/GDN/
    LoRA per token, b: attention), fit to the single-pass 8-layer top-block times x 8 (12k 107 s ... 262k 6900 s) and
    confirmed on the full model at 32k (330 s) and 131k (2245 s), all within 2%. One loss-scale retry adds a partial
    pass (the probe's 16k "outlier" of 261 s was two passes of 131 s). Checkpoint interval k scales it by the layer
    visits per layer, 1 (fwd) + 3 (recompute + bwd) + (k-1)/k, relative to k=8."""
    F, a, b = model
    return (F + a * n + b * n * n) * (4.0 + (k - 1) / k) / (4.0 + 7 / 8)


def pool_bytes(host_gb, ngpu, weights_gb, proc_gb, per_gpu_gb):
    """Host memory left for the trunk buffers of one rank."""
    return max(0.0, host_gb - weights_gb - proc_gb - per_gpu_gb * ngpu) * 2 ** 30


# Host memory a rank holds besides the trunks' buffers, measured in the container's cgroup (memory.stat anon) on worker with 8 GPU
# workers, 2026-11-10/11 (the HostBudget's lent bytes subtracted from anon at every 2 s sample; TOTAL non-trunk GiB, the
# weights included): 28.5 when the weights are loaded, 30.2 after setup. With the allocator fix (grpo_step.malloc_setup:
# mmap threshold 64 KiB, malloc_trim per minibatch) the worst point of three consecutive minibatches (sft/smoke/mem4) was 33.5,
# 36.4, 36.7 GiB (accumulators of the GPU workers + the optimizer step's copies). Without it glibc's heap fragmented: 35.6, 38.2,
# then 40.2 GiB in the second minibatch of sft/smoke/real1, which hit its 80 GiB cap. The model below gives 40.1 at 8 GPUs
# (+3.4 over the fixed measurement; sft/runs/real2 measured 34.4 and 35.1 GiB in two minibatches); the older 4.0 + 0.75 per GPU
# (+ the same copies) assumed 45.7 GiB. grpo_step shrinks the pool when a minibatch measures MORE than this model.
WEIGHTS_GB = 27.4        # pinned FP8 layers + embed/head
PROC_GB = 2.5            # python / torch / CUDA libs per rank
PER_GPU_GB = 0.25        # CUDA context + staging per active GPU worker
HOST_LORA_COPIES = 8     # rank 0: master, flat grad, peer grad being added, p.grad, clip, Adam exp_avg + exp_avg_sq, newp
#                          (+ one per GPU worker on every rank: its per-phase gradient accumulator, fp32 on the host)


def nontrunk_gib(ngpu, nparams, weights_gb=WEIGHTS_GB, proc_gb=PROC_GB, per_gpu_gb=PER_GPU_GB):
    """Modelled host GiB of one rank besides the trunk buffers (weights + process + LoRA-sized copies + GPU contexts)."""
    lora = 4 * nparams / 2 ** 30
    return weights_gb + proc_gb + HOST_LORA_COPIES * lora + ngpu * lora + per_gpu_gb * ngpu


def rank_pool_bytes(host_gb, ngpu, nparams, **kw):
    """The pool (bytes) for trunk buffers of one rank under host_gb GiB of host memory the rank may really use. host_gb is the
    caller's number and the model assumes no host: it must be the smallest of the container cap, MemAvailable minus a margin
    and, where one exists, the headroom of any parent cgroup shared with other containers (worker and worker: docker_limit.slice,
    100 GiB for every container of every user; worker has none). Model = nontrunk_gib(...) (measured worker, 8 GPUs: 36.7 GiB
    worst point over 3 minibatches; modelled 40.1) + trunk buffers N x host_bytes_per_token (+ group
    extras): with 8 concurrent trunks anon minus the bytes the budget had lent stayed between 29.5 and 36.7 GiB."""
    return max(0.0, host_gb - nontrunk_gib(ngpu, nparams, **kw)) * 2 ** 30


def _earliest(usage, pool, need, dur, t0):
    """Earliest start >= t0 at which `need` bytes are free for `dur` seconds on a host whose reservations are
    usage = [(start, end, bytes)] (None if need > pool)."""
    if need > pool:
        return None
    for t in sorted({t0} | {e for _, e, _ in usage if e > t0}):
        pts = [t] + [s for s, _, _ in usage if t < s < t + dur]
        if all(sum(b for s, e, b in usage if s <= p < e) + need <= pool for p in pts):
            return t
    return t0   # unreachable: after the last end nothing is reserved


def _try_greedy(minibatches, ranks, k, gpu_max_tokens, model, gdn_seg, extra=0, headroom=False):
    """-> ((slots[mb][g] = [trunk] longest first, makespan, per-minibatch ends, host peak per rank [GiB],
    starts[mb][g] = [planned start second of each trunk of slots[mb][g]]), None) or (None, reason)."""
    gpu_rank = [r for r, rk in enumerate(ranks) for _ in range(rk["ngpu"])]
    G = len(gpu_rank)
    b = host_bytes_per_token(k, gdn_seg) + extra
    gmax = gpu_max_tokens(k)
    slots, ends, peaks, starts = [], [], [0.0] * len(ranks), []
    for mb in minibatches:
        free = [0.0] * G
        placed = [0] * len(ranks)       # bytes already given to each host in this minibatch (tie-break: spread the hosts)
        usage = [[] for _ in ranks]
        sl = [[] for _ in range(G)]
        st = [[] for _ in range(G)]
        for t in sorted(mb, key=lambda t: (-t["N"], str(t["id"]))):
            n, tid = t["N"], str(t["id"])
            if n > gmax:
                return None, f"trunk {tid} has {n} tokens, a GPU holds {gmax} at k={k}"
            need, dur = trunk_host_bytes(t, b), trunk_seconds(n, k, model)
            best = None
            for g in range(G):
                r = gpu_rank[g]
                s = _earliest(usage[r], ranks[r]["pool_bytes"], need, dur, free[g])
                if s is None:
                    continue
                tie = (-(ranks[r]["pool_bytes"] - sum(bb for begin, end, bb in usage[r]
                                                       if begin <= s < end) - need) if headroom else
                       placed[r] / max(ranks[r]["pool_bytes"], 1))
                key = (s + dur, s, tie, g)
                if best is None or key < best[0]:
                    best = (key, g, s)
            if best is None:
                return None, (f"trunk {tid} ({n} tokens) needs {need / 2 ** 30:.1f} GiB of host memory at k={k}; pool "
                              f"per rank {[round(rk['pool_bytes'] / 2 ** 30, 1) for rk in ranks]} GiB")
            _, g, s = best
            usage[gpu_rank[g]].append((s, s + dur, need))
            placed[gpu_rank[g]] += need
            free[g] = s + dur
            sl[g].append(t)
            st[g].append(s)
        for r in range(len(ranks)):
            for s, _, _ in usage[r]:
                peaks[r] = max(peaks[r], sum(bb for s2, e2, bb in usage[r] if s2 <= s < e2) / 2 ** 30)
        slots.append(sl)
        starts.append(st)
        ends.append(max(free))
    return (slots, sum(ends), ends, peaks, starts), None


def _try(minibatches, ranks, k, gpu_max_tokens, model, gdn_seg, extra=0):
    """Compare two complete schedules per minibatch; retain the faster predicted schedule.

    The headroom tie-break keeps simultaneous large trunks on hosts that can hold them,
    while the original schedule remains a fallback when that choice hurts makespan.
    Both candidates use the same byte reservations and runtime ordering.
    """
    slots, ends, peaks, starts = [], [], [0.0] * len(ranks), []
    for mb in minibatches:
        original, why = _try_greedy([mb], ranks, k, gpu_max_tokens, model, gdn_seg, extra)
        if original is None:
            return None, why
        alternate, _ = _try_greedy([mb], ranks, k, gpu_max_tokens, model, gdn_seg, extra, headroom=True)
        chosen = alternate if alternate is not None and alternate[1] < original[1] else original
        slots.extend(chosen[0])
        ends.extend(chosen[2])
        peaks = [max(a, b) for a, b in zip(peaks, chosen[3])]
        starts.extend(chosen[4])
    return (slots, sum(ends), ends, peaks, starts), None


def order_seqs(starts):
    """starts[g] = [planned start of each trunk of GPU slot g] (one rank's slots of one minibatch, from plan_batch()["starts"])
    -> seqs[g][i]: the position (0, 1, 2, ...) of that trunk among all of the rank's trunks sorted by (planned start, slot).
    grpo_step.HostBudget serves a rank's trunks in this order; a slot's own seqs increase because its starts do."""
    order = sorted((s, g, i) for g, ss in enumerate(starts) for i, s in enumerate(ss))
    seqs = [[None] * len(ss) for ss in starts]
    for n, (_, g, i) in enumerate(order):
        seqs[g][i] = n
    return seqs


def plan_batch(minibatches, ranks, gpu_max_tokens, k_options=(8, 4, 16), model=TIME_MODEL, k_fixed=0, gdn_seg=8192,
               extra_per_token=0):
    """minibatches: list of lists of trunks ({"id", "N"}); ranks: [{"ngpu", "pool_bytes"}]; gpu_max_tokens: k -> int.
    -> dict(k, slots (per minibatch, per global GPU slot, a list of trunks, longest first), starts (the same shape: each
    trunk's planned start second; the runtime's HostBudget serves the trunks of a rank in this order), makespan (estimated seconds
    for one pass over the minibatches), mb_s (per minibatch), host_peak_gib (per rank), per_k {k: makespan or reason}).
    extra_per_token: host bytes per token on top of host_bytes_per_token (token-parallel groups: K/V store + dK/dV ring)."""
    best, report = None, {}
    for k in ([k_fixed] if k_fixed else k_options):
        res, why = _try(minibatches, ranks, k, gpu_max_tokens, model, gdn_seg, extra_per_token)
        if res is None:
            report[k] = why
            continue
        slots, ms, ends, peaks, starts = res
        report[k] = round(ms)
        if best is None or ms < best["makespan"] * 0.97:   # k=8 (least host memory) unless another k is >3% faster
            best = dict(k=k, slots=slots, starts=starts, makespan=ms, mb_s=ends, host_peak_gib=peaks)
    if best is None:
        raise PlanError("no checkpoint interval k fits the longest trunk: " + "; ".join(f"k={k}: {v}" for k, v in
                                                                                    report.items()))
    best["per_k"] = report
    return best


if __name__ == "__main__":   # synthetic check: python3 plan.py
    import random
    random.seed(0)
    ranks = [dict(ngpu=8, pool_bytes=pool_bytes(126, 8, 27.4, 6, 0.75)),
             dict(ngpu=8, pool_bytes=pool_bytes(188, 8, 27.4, 6, 0.75)),
             dict(ngpu=6, pool_bytes=pool_bytes(251, 6, 27.4, 6, 0.75))]
    trunks = [dict(id=i, N=min(262144, int(random.lognormvariate(11.4, 0.45)))) for i in range(48)]
    mbs = [trunks[:24], trunks[24:]]
    p = plan_batch(mbs, ranks, lambda k: 262144)
    print("k", p["k"], "per_k", p["per_k"], "est. makespan s", round(p["makespan"]), "mb s", [round(x) for x in p["mb_s"]],
          "host peak GiB per rank", [round(x) for x in p["host_peak_gib"]], "max trunk", max(t["N"] for t in trunks),
          "total tokens", sum(t["N"] for t in trunks))
    for m, s in enumerate(p["slots"]):
        print("mb", m, "trunk tokens per gpu", [sum(t["N"] for t in w) for w in s])
    bound = sum(trunk_seconds(t["N"], 8) for t in trunks) / 22 / 2
    print("balanced bound per minibatch (22 GPUs, no memory limit, no trunk granularity) s", round(bound))
    try:
        plan_batch([[dict(id="x", N=262144)]], [dict(ngpu=8, pool_bytes=pool_bytes(60, 8, 27.4, 6, 0.75))], lambda k: 262144)
    except PlanError as e:
        print("PlanError ok:", str(e)[:200])
