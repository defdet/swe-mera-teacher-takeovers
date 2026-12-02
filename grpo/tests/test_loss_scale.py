"""grpo_step loss-scale control, driven with a scripted fake Worker (no model, no GPU; torch on CPU).

    grpo/run.sh ls none --mem 8g -- python3 grpo/tests/test_loss_scale.py

Eight trunks (4 groups x 2 episodes, equal length, so every minibatch has 4 episodes and the start scale at rel 2^-4 is exactly
2^14), 2 minibatches x 2 epochs = 4 optimizer steps, 2 CPU workers. The fake worker returns a scripted outcome per trunk (the
trunk is identified by its first token) and per loss scale: ok / overflow (inf grads) / NaN forward / CUDA OOM.
Checks: retries and the floor, a failed trunk's scale reductions are undone and kept out of the rel, a NaN forward is masked
without retries, recovery doubling with the rel_bad guard, the persisted loss_scale.json (+ a below-floor one is raised),
masked trunks add nothing to the gradient, the qblock halving stops when it changes nothing.
"""
import gzip
import json
import math
import os
import shutil
import sys
import tempfile
import threading

os.environ["Q38_CPU_LAYERS"] = "0"
os.environ["Q38_CPU_WORKERS"] = "2"
os.environ.setdefault("Q38_DTYPE", "float32")
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import torch   # noqa: E402
import grpo_step as G   # noqa: E402
from q38model import Cfg   # noqa: E402

SCALE0 = 2.0 ** 14          # pow2floor(0.0625 / rms row weight): rms = 0.5 / (32768 x 4 episodes) = 2^-18
LOCK = threading.Lock()


class StubWeights:
    def __init__(self, log=None, layers=None, pin=False):
        self.cfg = {"hidden_size": 8, "intermediate_size": 16}
        self.layers = list(layers or [0])


class Behavior:
    """kind(tag, scale) -> "ok" | "overflow" | "nan" | "oom"; every call is logged in `calls` as (tag, scale)."""

    def __init__(self, fn):
        self.fn, self.calls = fn, []

    def __call__(self, tag, scale):
        with LOCK:
            self.calls.append((tag, scale))
            return self.fn(tag, scale)


BEH = None
QB_FLOOR = 0


class FakeCfg(Cfg):
    def qb(self, N):   # long trunks bottom out (Cfg.qb's 2048 floor beyond 64k tokens), here at QB_FLOOR
        return max(self.qblock, QB_FLOOR)


class FakeWorker:
    def __init__(self, hw, dev, master, lora_scale, cfg=None, ckpt="cpu", ckpt_every=1):
        self.dev, self.cfg, self.ckpt_every = torch.device("cpu"), cfg, ckpt_every
        self.fwd_finite = True
        self._p = [p.detach().clone().requires_grad_() for i in sorted(master) for n in sorted(master[i]) for p in master[i][n]]
        self.head_aux = None

    qblock = property(lambda s: s.cfg.qblock, lambda s, v: setattr(s.cfg, "qblock", v))

    def params(self):
        return self._p

    def set_params(self, master):
        flat = [p for i in sorted(master) for n in sorted(master[i]) for p in master[i][n]]
        with torch.no_grad():
            for a, b in zip(self._p, flat):
                a.copy_(b)

    def host_bytes(self, T, train=True):
        return T * 1000

    def reserve(self, T):
        pass

    def release_host(self):
        pass

    def close(self):
        pass

    def train_tree(self, ids, tree, hidx, tgt, loss_fn, scale, samp=None):
        n = len(hidx)
        self.block_stats = {}
        MINS.append(getattr(self, "min_loss_scale", None))
        kind = BEH(int(ids[0]), scale)
        if kind == "oom":
            raise torch.OutOfMemoryError("fake CUDA OOM")
        lp = torch.full((n,), -1.0)
        self.head_aux = dict(raw=lp.clone(), outside=torch.zeros(n, dtype=torch.bool), entropy=torch.zeros(n))
        self.fwd_finite = kind != "nan"
        if kind == "nan":
            return False, torch.full((n,), float("nan")), float("nan")
        loss_fn(lp.clone().requires_grad_(), 0, n, lp)          # the real loss closure must still work
        if kind == "block":     # per-block retries inside the trunk: ok, the blocks finally worked at scale / 4
            self.block_stats = dict(retries=1, min_factor=0.25, blocks=[(0, 1)])
        for p in self._p:
            p.grad = torch.full_like(p, float("inf") if kind == "overflow" else scale * 1e-6)
        return kind in ("ok", "block"), lp, 0.1


GROUPS = []
MINS = []


class FakeGroup:
    """Stands in for q38par.ParGroup (--token-parallel): tp fake members, the leader's surface."""
    extra_bytes_per_token = staticmethod(lambda n, **k: 5000)

    def __init__(self, hw, devs, master, lora_scale, cfg=None, ckpt="cpu", ckpt_every=1):
        GROUPS.append(list(devs))
        self.workers = [FakeWorker(hw, d, master, lora_scale, cfg, ckpt, ckpt_every) for d in devs]

    def __getattr__(self, name):
        return getattr(self.workers[0], name)

    qblock = property(lambda s: s.workers[0].cfg.qblock, lambda s, v: setattr(s.workers[0].cfg, "qblock", v))


G.HostWeights, G.Worker, G.Cfg = StubWeights, FakeWorker, FakeCfg
import q38par   # noqa: E402
q38par.ParGroup = FakeGroup
G.MEMWATCH.start = lambda: None


def write_step(d):
    os.makedirs(os.path.join(d, "records"), exist_ok=True)
    rows = []
    for tag in range(1, 9):                          # tag = first prompt token: the fake identifies the trunk by it
        g, e = divmod(tag - 1, 2)
        prompt = [tag] + [10 + (tag * 7 + j) % 50 for j in range(15)]
        comp = [60 + tag, 61 + tag, 62 + tag, 63 + tag]
        rec = dict(v=1, tag="t", conversation="solver", role="solver", http_status=200, t_start=0.0,
                   sampling=dict(temperature=1.0, top_p=0.95, top_k=20, min_p=0.0, repetition_penalty=1.0,
                                 presence_penalty=0.0, frequency_penalty=0.0), logprobs_mode="raw_logprobs",
                   prompt_ids=prompt, completion_ids=comp, completion_logprobs=[-0.5] * len(comp), call_idx=0)
        name = f"e{tag}.jsonl.gz"
        with gzip.open(os.path.join(d, "records", name), "wt") as f:
            f.write(json.dumps(rec) + "\n")
        rows.append(dict(record_file=name, task=f"T{g}", group=f"T{g}", reward=float(e)))
    with open(os.path.join(d, "rewards.jsonl"), "w") as f:
        for r in rows:
            f.write(json.dumps(r) + "\n")


def run_phase(fn, rel_file=None, extra=(), expect_error=False):
    """-> (train_log, loss_scale.json, behavior, step_dir contents are deleted afterwards)."""
    global BEH
    BEH = Behavior(fn)
    d = tempfile.mkdtemp(prefix="lsc_")
    try:
        write_step(d)
        if rel_file is not None:
            os.makedirs(os.path.join(d, "optim_in"))
            json.dump(rel_file, open(os.path.join(d, "optim_in", G.LOSS_SCALE_FILE), "w"))
        sys.argv = ["grpo_step.py", "--step-dir", d, "--no-served-check", "--r", "4", "--alpha", "4",
                    "--rank-mem-gb", "8", "--weights-gb", "0", "--proc-gb", "0", "--per-gpu-gb", "0",
                    "--minibatches", "2", "--epochs", "2", "--lr", "1e-3", "--clip-grad", "0"] + list(extra)
        err = None
        try:
            G.main()
        except BaseException as e:   # noqa: BLE001
            err = e
        if expect_error:
            assert err is not None, "the phase should have failed"
            return None, None, BEH, err
        assert err is None, repr(err)
        tl = json.load(open(os.path.join(d, "train_log.json")))
        ls = json.load(open(os.path.join(d, "optim_out", G.LOSS_SCALE_FILE)))
        return tl, ls, BEH, None
    finally:
        shutil.rmtree(d, ignore_errors=True)


def rels(tl):
    return [(h["loss_scale_rel"]["start"], h["loss_scale_rel"]["next"], h["loss_scale_rel"]["bad"]) for h in tl["history"]]


def close(a, b):
    return abs(a - b) <= 1e-9 * max(1.0, abs(b)) if a is not None else False


NUMEL = 288    # gate/up/down of layer 0 at r=4, hidden 8, intermediate 16: (32 + 64) x 3
GN_ONE_TRUNK = math.sqrt(NUMEL) * 1e-6     # grad norm contributed per successful trunk (1e-6 per element)


def main():
    # 1. clean: no retries, rel doubles every minibatch up to the ceiling 0.25; nothing overflowed
    tl, ls, beh, _ = run_phase(lambda tag, s: "ok")
    r = rels(tl)
    print("clean", r, ls)
    assert [x[0] for x in r] == [0.0625, 0.125, 0.25, 0.25], r
    assert [x[1] for x in r] == [0.125, 0.25, 0.25, 0.25], r
    assert all(x[2] is None for x in r) and ls["rel_ok"] == 0.25 and ls["rel_bad"] is None, ls
    assert tl["loss_scale"]["retries"] == 0 and tl["loss_scale"]["failed_trunks"] == 0
    for h in tl["history"]:   # 4 trunks per minibatch x 1e-6 per element
        assert abs(h["grad_norm"] - 4 * GN_ONE_TRUNK) < 1e-3 * 4 * GN_ONE_TRUNK, h["grad_norm"]
    assert beh.calls[0][1] == SCALE0, beh.calls[0]
    trunks = [t for h in tl["history"] for t in h["trunks"]]
    assert len(trunks) == 16, len(trunks)
    for t in trunks:   # the diagnostic "scaled grad norm" = grad norm in units of the submitted scale (1e-6 per element x scale)
        assert abs(t["gn_scaled"] - math.sqrt(NUMEL) * t["scale_sub"] * 1e-6) < 1e-3 * t["gn_scaled"] + 1e-9, t

    # 2. everything overflows above scale 4096 (rel 2^-6): one retry per worker at the start rel 2^-4; the working rel
    #    2^-6 is recovered upwards only to bad / 2 (= 2^-5), where a probe overflows once more and lands on the floor.
    tl, ls, beh, _ = run_phase(lambda tag, s: "ok" if s <= 4096 else "overflow")
    r = rels(tl)
    print("overflow>4096", r, ls)
    assert r[0][:1] == (0.0625,) and close(r[0][1], 2.0 ** -6) and close(r[0][2], 0.0625), r
    assert close(r[1][0], 2.0 ** -6) and close(r[1][1], 2.0 ** -5), r          # clean minibatch: doubles to bad / 2
    assert close(r[2][0], 2.0 ** -5) and close(r[2][1], 2.0 ** -6) and close(r[2][2], 2.0 ** -5), r   # probe overflows: floor
    assert close(r[3][0], 2.0 ** -6) and close(r[3][1], 2.0 ** -6), r          # bad / 2 = 2^-6 now: no more probing
    assert close(ls["rel_ok"], 2.0 ** -6) and close(ls["rel_bad"], 2.0 ** -5), ls
    assert tl["loss_scale"]["failed_trunks"] == 0 and tl["loss_scale"]["retries"] >= 2
    assert min(s for _, s in beh.calls) == 4096, "no attempt below the floor scale"
    for h in tl["history"]:   # every trunk still counted once
        assert abs(h["grad_norm"] - 4 * GN_ONE_TRUNK) < 1e-3 * 4 * GN_ONE_TRUNK, h["grad_norm"]

    # 3. trunk 3 overflows at every scale: it is masked at the floor, the scale it tried is undone, the other trunks of its
    #    worker run at the start scale again, and the rel is not dragged down
    #    (groups T0..T3 = tags 1-2, 3-4, 5-6, 7-8; lpt puts T0+T2 in minibatch 0 and T1+T3 in minibatch 1, so trunk 3 is
    #    in minibatch 1: it runs at the doubled start rel 0.125 (scale 2^15) in epoch 0 and 0.25 (2^16) in epoch 1)
    tl, ls, beh, _ = run_phase(lambda tag, s: "overflow" if tag == 3 else "ok")
    r = rels(tl)
    print("trunk 3 always overflows", r, ls)
    assert tl["loss_scale"]["failed_trunks"] == 2 and tl["loss_scale"]["floor_hits"] == 2, tl["loss_scale"]  # 2 epochs
    c3 = [s for t, s in beh.calls if t == 3]
    assert c3 == [2.0 ** 15, 2.0 ** 13, 2.0 ** 12, 2.0 ** 16, 2.0 ** 14, 2.0 ** 12], c3     # /4, then onto the floor (2^-6)
    assert [x[0] for x in r] == [0.0625, 0.125, 0.125, 0.25], r
    assert [x[1] for x in r] == [0.125, 0.125, 0.25, 0.25], r           # failures: no doubling, and no drag down either
    assert {s for t, s in beh.calls if t in (4, 7, 8)} == {2.0 ** 15, 2.0 ** 16}, \
        "the other trunks of minibatch 1 must run at the start scale: the failed trunk's reductions are undone"
    h0 = [h for h in tl["history"] if h["failed_trunks"]][0]
    assert abs(h0["grad_norm"] - 3 * GN_ONE_TRUNK) < 1e-3 * 3 * GN_ONE_TRUNK, h0["grad_norm"]   # the masked trunk adds nothing
    assert any(t.get("status") == "floor" for t in h0["trunks"]), h0["trunks"]
    assert ls["rel_bad"] is None and close(ls["rel_ok"], 0.25), ls      # a trunk that fails everywhere says nothing about the rel

    # 4. NaN forward on trunk 5: masked on the first call, never retried, scale untouched, no doubling that minibatch
    tl, ls, beh, _ = run_phase(lambda tag, s: "nan" if tag == 5 else "ok")
    r = rels(tl)
    print("trunk 5 NaN forward", r, ls)
    assert len([1 for t, s in beh.calls if t == 5]) == 2, beh.calls      # one call per epoch, no retries
    assert tl["loss_scale"]["nonfinite_trunks"] == 2 and tl["loss_scale"]["retries"] == 0, tl["loss_scale"]
    nf = [h for h in tl["history"] if h["nonfinite_trunks"]]
    assert len(nf) == 2 and all(close(h["loss_scale_rel"]["start"], h["loss_scale_rel"]["next"]) for h in nf), r
    assert all(abs(h["grad_norm"] - 3 * GN_ONE_TRUNK) < 1e-3 * 3 * GN_ONE_TRUNK for h in nf), [h["grad_norm"] for h in nf]

    # 5. a persisted rel below the floor (an old ratchet) is raised; rel_bad from the file caps the recovery at bad / 2
    tl, ls, beh, _ = run_phase(lambda tag, s: "ok", rel_file=dict(rel_ok=2.0 ** -12, rel_bad=0.125))
    r = rels(tl)
    print("persisted 2^-12, bad 0.125", r, ls)
    assert close(r[0][0], 2.0 ** -6), r
    assert [round(x[1], 6) for x in r] == [0.03125, 0.0625, 0.0625, 0.0625], r
    assert close(ls["rel_ok"], 0.0625) and close(ls["rel_bad"], 0.125), ls
    assert tl["loss_scale"]["source"] == "optim_in/loss_scale.json"

    # 6. --loss-scale fixed: no rel tracking, no persisted rel change, old retry behaviour (8 attempts, /4 each)
    tl, ls, beh, _ = run_phase(lambda tag, s: "overflow" if tag == 1 else "ok", extra=["--loss-scale", "1024"])
    print("fixed scale", [h["loss_scale_rel"] for h in tl["history"]][:1], ls)
    assert [s for t, s in beh.calls if t == 1][:3] == [1024, 256, 64], beh.calls
    assert tl["loss_scale"]["failed_trunks"] == 2

    # 7. CUDA OOM on trunk 2 at an effective query block that cannot shrink: stop instead of halving to no effect
    global QB_FLOOR
    QB_FLOOR = 4096
    try:
        _, _, beh, err = run_phase(lambda tag, s: "oom" if tag == 2 else "ok", expect_error=True)
    finally:
        QB_FLOOR = 0
    n2 = len([1 for t, s in beh.calls if t == 2])
    print("oom at the floor:", n2, "calls of trunk 2;", type(err).__name__, err)
    assert n2 == 3, n2          # qblock 16384 -> 8192 -> 4096, the third OOM would need 2048 = same effective qb: raise

    # 8. --token-parallel 2 with 2 CPU workers = one group of 2 members: every trunk goes through the group, the plan is made
    #    in groups; a group size larger than the rank's GPUs is refused
    tl, ls, beh, _ = run_phase(lambda tag, s: "ok", extra=["--token-parallel", "2", "--token-parallel-fixed"])
    print("token parallel 2:", GROUPS, len(beh.calls), "calls")
    assert GROUPS == [["cpu", "cpu"]], GROUPS
    assert len(beh.calls) == 16 and len(tl["history"]) == 4 and tl["args"]["token_parallel"] == 2
    assert tl["loss_scale"]["failed_trunks"] == 0
    _, _, _, err = run_phase(lambda tag, s: "ok", extra=["--token-parallel", "3", "--token-parallel-fixed"], expect_error=True)
    assert "needs at least 3 GPUs" in str(err), repr(err)

    # 9. --token-parallel 2 without -fixed: the planner chooses; these tiny trunks are faster on 2 single workers than on one
    #    group of 2 (the fixed cost is not divided), so no group is built. 3 is capped at the 2 GPUs of the rank.
    n0 = len(GROUPS)
    tl, ls, beh, _ = run_phase(lambda tag, s: "ok", extra=["--token-parallel", "3"])
    assert len(GROUPS) == n0 and len(beh.calls) == 16 and tl["loss_scale"]["failed_trunks"] == 0, (GROUPS, len(beh.calls))
    print("auto group size: tiny trunks -> plain workers")

    # 10. --block-retries: trunks overflow above scale 4096 but succeed through block retries (scale / 4 inside the trunk):
    #    min_loss_scale is the rel-floor scale 4096, the grads are in units of the submitted scale (norm unchanged), the later
    #    trunks of the worker start at the lowered scale, the retries are counted
    del MINS[:]
    tl, ls, beh, _ = run_phase(lambda tag, s: "block" if s > 4096 else "ok", extra=["--block-retries"])
    r = rels(tl)
    print("block retries", r, ls, "min_loss_scale seen", sorted(set(MINS)))
    assert set(MINS) == {4096.0}, set(MINS)
    assert all(m == 4096.0 for m in MINS)
    assert tl["history"][0]["block_retries"] >= 1 and tl["loss_scale"]["failed_trunks"] == 0
    assert tl["loss_scale"]["retries"] >= tl["history"][0]["block_retries"]
    for h in tl["history"]:
        assert abs(h["grad_norm"] - 4 * GN_ONE_TRUNK) < 1e-3 * 4 * GN_ONE_TRUNK, h["grad_norm"]
    assert close(r[0][1], 2.0 ** -6) and close(r[0][2], 0.0625), r      # the next start rel dropped to the working rel, bad = 0.0625
    print("OK")


if __name__ == "__main__":
    main()
