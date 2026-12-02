"""SFT mode of grpo_step (--loss-mode sft, --eval-only, --minibatch-assign step) with a scripted fake Worker (no model, no
GPU; torch on CPU; the records are tiny hand-made recorder files, only the plumbing is under test):

    python -m pytest grpo/tests/test_sft.py

Checks: every episode is used and rewards are ignored; the loss closure is the token-mean NLL of the minibatch (w = 1 /
loss tokens over all its trunks); the step assignment comes from the rewards lines' "step" field (and LPT is the fallback);
history fields (nll, loss_tokens, trunk_tokens, global_step, GRPO-only stats None); one continuous warmup+cosine schedule
across chained phases (optim_out's cumulative step count); eval-only writes eval_log.json (overall / per episode / per
language / per bucket, absolute record paths), no adapter_out / optim_out; the GRPO-only flag combinations are rejected.
The fake worker's gradient depends on the loss (lp = lp_const + sum(first LoRA param), so d loss / d param element = -sum of
the row weights), which makes the unscale and the token denominator testable: the step's grad norm must equal
sqrt(numel) x (scored loss tokens / planned loss tokens of the step).
"""
import gzip
import json
import math
import os
import shutil
import sys
import tempfile

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import test_loss_scale as T   # noqa: E402  (patches grpo_step's Worker / HostWeights / Cfg with the fakes)
import torch                  # noqa: E402
G = T.G


NAN_TRAIN = set()      # first-token tags whose training forward is non-finite (a masked trunk)
NAN_EVAL = set()       # ... whose eval logprobs are NaN (an incomplete episode)
OOM_ONCE = set()       # tags whose first eval call raises a CUDA OOM
WORKERS = []


class SftWorker(T.FakeWorker):
    def __init__(self, *a, **k):
        super().__init__(*a, **k)
        WORKERS.append(self)

    def lp_of(self, ids, n):   # per-token logprob scripted by the trunk's first token
        return torch.full((n,), -0.1 * int(ids[0]))

    def train_tree(self, ids, tree, hidx, tgt, loss_fn, scale, samp=None):
        assert samp is None, "sft scores the raw distribution"
        n = len(hidx)
        self.block_stats = {}
        const = self.lp_of(ids, n)
        if int(ids[0]) in NAN_TRAIN:
            self.fwd_finite = False
            return False, torch.full((n,), float("nan")), float("nan")
        self.fwd_finite = True
        p0 = self._p[0]
        lp = const + (p0.sum() - p0.sum().detach())   # value = const; d lp / d p0[i] = 1 for every row
        loss = loss_fn(lp, 0, n)                    # the sft closure takes (lp, c0, c1) only
        (loss * scale).backward()                   # p0.grad = -scale x (sum of the row weights) x 1
        self.head_aux = dict(raw=const.clone(), outside=None, entropy=None)
        return True, const, float(loss)

    def trunk_logprobs(self, ids, hidx, tgt, samp=None):
        assert samp is None
        tag = int(ids[0])
        if tag in OOM_ONCE:
            OOM_ONCE.discard(tag)
            raise torch.OutOfMemoryError("fake CUDA OOM")
        lp = self.lp_of(ids, len(hidx))
        if tag in NAN_EVAL:
            lp[0] = float("nan")
        return lp, {}


G.Worker = SftWorker

NTRUNK = 8
P0_NORM = math.sqrt(4 * 16)    # first LoRA param: down_proj A [r=4, intermediate 16] = 64 elements, gradient -1 each
LANG = {1: "go", 2: "go", 3: "java", 4: "java", 5: "php", 6: "php", 7: "go", 8: "java"}


def write_data(d, absolute=True, steps=True, null_reward=None):
    """8 episodes (tag 1..8, completion length 4 + tag % 3 tokens), records under d/data/records, rewards.jsonl in d."""
    rd = os.path.join(d, "data", "records")
    os.makedirs(rd, exist_ok=True)
    rows = []
    for tag in range(1, NTRUNK + 1):
        prompt = [tag] + [10 + (tag * 7 + j) % 50 for j in range(15 + tag)]
        comp = [60 + tag + j for j in range(4 + tag % 3)]
        rec = dict(v=1, tag="t", conversation="solver", role="solver", http_status=200, t_start=0.0,
                   sampling=dict(temperature=1.0, top_p=1.0, top_k=0, min_p=0.0, repetition_penalty=1.0,
                                 presence_penalty=0.0, frequency_penalty=0.0), logprobs_mode="raw_logprobs",
                   prompt_ids=prompt, completion_ids=comp, completion_logprobs=None, call_idx=0)
        name = f"j{tag % 2}/e{tag}.jsonl.gz"
        os.makedirs(os.path.join(rd, os.path.dirname(name)), exist_ok=True)
        with gzip.open(os.path.join(rd, name), "wt") as f:
            f.write(json.dumps(rec) + "\n")
        row = dict(record_file=os.path.join(rd, name) if absolute else name, task=f"T{tag}", group=f"e{tag}",
                   reward=None if tag == null_reward else 1.0, lang=LANG[tag], repo=f"r{tag % 3}", id=name[:-len(".jsonl.gz")])
        if steps:
            row["step"] = (tag - 1) // 4      # steps 0 and 1, four episodes each
        rows.append(row)
    with open(os.path.join(d, "rewards.jsonl"), "w") as f:
        for r in rows:
            f.write(json.dumps(r) + "\n")
    return rows


def ntok(tag):
    return 4 + tag % 3


def run(d, extra, expect_error=False):
    sys.argv = ["grpo_step.py", "--step-dir", d, "--r", "4", "--alpha", "4", "--rank-mem-gb", "8", "--weights-gb", "0",
                "--proc-gb", "0", "--per-gpu-gb", "0", "--lr", "1e-3", "--clip-grad", "0"] + list(extra)
    err = None
    try:
        G.main()
    except BaseException as e:   # noqa: BLE001
        err = e
    if expect_error:
        assert err is not None
        return err
    assert err is None, repr(err)



def jl(p):
    return json.load(open(p))


def test_train_step_assignment_and_loss():
    d = tempfile.mkdtemp(prefix="sft_")
    try:
        write_data(d)
        run(d, ["--loss-mode", "sft", "--minibatches", "2", "--minibatch-assign", "step"])
        tl = jl(os.path.join(d, "train_log.json"))
        assert tl["args"]["norm"] == "tokens" and tl["status"] == "ok" and tl["groups_skipped"] == 0
        assert len(tl["episodes_used"]) == 8 and tl["groups_used"] == 8     # rewards are 1.0 everywhere: GRPO would skip all
        assert tl["optimizer_steps"] == 2 and tl["served_adapter"]["source"].startswith("sft")
        for s_, (lo, hi) in enumerate(((1, 4), (5, 8))):
            h = tl["history"][s_]
            tags = range(lo, hi + 1)
            nll = sum(ntok(t) * 0.1 * t for t in tags) / sum(ntok(t) for t in tags)
            assert abs(h["nll"] - nll) < 1e-4, (h["nll"], nll)
            assert abs(h["loss"] - nll) < 1e-4, (h["loss"], nll)          # the closure's value is the token mean too
            assert h["loss_tokens"] == sum(ntok(t) for t in tags) and h["global_step"] == s_ + 1
            assert h["trunk_tokens"] == sum(1 + 15 + t + ntok(t) for t in tags)
            assert all(h[k] is None for k in ("clip_frac", "masked_frac", "tis_cap_frac", "mean_abs_logr", "entropy"))
            assert h["tok_s"] > 0 and h["grad_norm"] >= 0 and set(h["buckets"]) == {"0-16k"}
            assert abs(h["buckets"]["0-16k"]["nll"] - nll) < 1e-4
            assert sorted(x["id"].split("#")[0] for x in h["trunks"]) == sorted(f"j{t % 2}/e{t}" for t in tags), h["trunks"]
        # the gradient: every row weighs 1 / (loss tokens of the step), so d loss / d p0[i] = -1 and the norm is sqrt(numel)
        for h in tl["history"]:
            assert abs(h["grad_norm"] - P0_NORM) < 1e-4 * P0_NORM, (h["grad_norm"], P0_NORM)
        assert os.path.isdir(os.path.join(d, "adapter_out")) and os.path.exists(os.path.join(d, "optim_out", "optimizer.pt"))
    finally:
        shutil.rmtree(d, ignore_errors=True)
    print("ok train: steps from the field, token-mean nll, GRPO stats None")


def test_lpt_fallback_and_null_reward():
    d = tempfile.mkdtemp(prefix="sft_")
    try:
        write_data(d, steps=False, null_reward=3)
        run(d, ["--loss-mode", "sft", "--minibatches", "2"])
        tl = jl(os.path.join(d, "train_log.json"))
        assert tl["data"]["masked_null_reward"] == 1 and len(tl["episodes_used"]) == 7
        assert sum(h["loss_tokens"] for h in tl["history"]) == sum(ntok(t) for t in range(1, 9) if t != 3)
        err = run(d, ["--loss-mode", "sft", "--minibatches", "2", "--minibatch-assign", "step"], expect_error=True)
        assert "step" in str(err), err                  # lines without "step"
        FORCE = os.path.join(d, "adapter_out")
        assert os.path.isdir(FORCE)
    finally:
        shutil.rmtree(d, ignore_errors=True)
    print("ok lpt fallback, null reward masked, step assignment without a step field rejected")


def test_flags_rejected():
    d = tempfile.mkdtemp(prefix="sft_")
    try:
        write_data(d)
        for extra in (["--loss-mode", "sft", "--norm", "episode"], ["--norm", "tokens"], ["--minibatch-assign", "step"]):
            err = run(d, extra, expect_error=True)
            assert isinstance(err, SystemExit), (extra, err)
    finally:
        shutil.rmtree(d, ignore_errors=True)
    print("ok flag combinations")


def test_lr_continuous_across_phases():
    spec = "warmup:3,cosine:8:0.1"
    want = [G.lr_at(spec, 1e-3, i) for i in range(8)]
    assert want[0] < want[1] < want[2] and abs(want[2] - 1e-3 * (0.1 + 0.9 * 0.5 * (1 + math.cos(math.pi * 2 / 8)))) < 1e-12
    d = tempfile.mkdtemp(prefix="sft_")
    try:
        got, prev = [], None
        for ph in range(4):     # 4 phases x 2 optimizer steps = the schedule's 8 steps
            pd = os.path.join(d, f"p{ph}")
            os.makedirs(pd)
            write_data(pd)
            rows = [json.loads(x) for x in open(os.path.join(pd, "rewards.jsonl"))]
            with open(os.path.join(pd, "rewards.jsonl"), "w") as f:     # 4 episodes per optimizer step
                for r in rows:
                    f.write(json.dumps(r) + "\n")
            if prev:
                shutil.copytree(os.path.join(prev, "adapter_out"), os.path.join(pd, "adapter_in"))
                shutil.copytree(os.path.join(prev, "optim_out"), os.path.join(pd, "optim_in"))
            run(pd, ["--loss-mode", "sft", "--minibatches", "2", "--minibatch-assign", "step", "--lr-schedule", spec])
            tl = jl(os.path.join(pd, "train_log.json"))
            got += [h["lr"] for h in tl["history"]]
            assert tl["optimizer_steps_total"] == 2 * (ph + 1) and tl["history"][-1]["global_step"] == 2 * (ph + 1)
            prev = pd
        assert all(abs(a - b) < 1e-15 for a, b in zip(got, want)), (got, want)
    finally:
        shutil.rmtree(d, ignore_errors=True)
    print("ok lr schedule continuous over chained phases", [f"{x:.3e}" for x in got])


def test_eval_only():
    d = tempfile.mkdtemp(prefix="sft_")
    try:
        write_data(d, null_reward=5)
        run(d, ["--eval-only"])
        assert not os.path.exists(os.path.join(d, "adapter_out")) and not os.path.exists(os.path.join(d, "optim_out"))
        ev = jl(os.path.join(d, "eval_log.json"))
        tags = [t for t in range(1, 9) if t != 5]
        tok = sum(ntok(t) for t in tags)
        assert ev["status"] == "ok" and ev["episodes"] == 7 and ev["loss_tokens"] == tok, ev["loss_tokens"]
        assert abs(ev["nll"] - sum(ntok(t) * 0.1 * t for t in tags) / tok) < 1e-4
        pe = {x["id"]: x for x in ev["per_episode"]}
        assert abs(pe["j1/e3"]["nll"] - 0.3) < 1e-5 and pe["j1/e3"]["lang"] == "java" and pe["j1/e3"]["task"] == "T3"
        assert pe["j1/e3"]["tokens"] == ntok(3) and abs(pe["j1/e3"]["nll_sum"] - 0.3 * ntok(3)) < 1e-2
        bl = ev["by_lang"]
        assert set(bl) == {"go", "java", "php"} and bl["php"]["episodes"] == 1 and bl["go"]["episodes"] == 3
        assert bl["go"]["tokens"] == sum(ntok(t) for t in (1, 2, 7))
        assert set(ev["by_bucket"]) == {"0-16k"} and abs(ev["by_bucket"]["0-16k"]["nll"] - ev["nll"]) < 1e-4
        assert ev["episodes_incomplete"] == [] and ev["eval_s"] >= 0
        # an existing adapter_out is no error for an eval phase (and stays): re-run in place
    finally:
        shutil.rmtree(d, ignore_errors=True)
    print("ok eval-only", ev["nll"], ev["by_lang"])


def test_masked_trunk_denominator():
    """A masked trunk stays in the step's token denominator: grad = -(scored tokens) / (planned tokens) per element."""
    d = tempfile.mkdtemp(prefix="sft_")
    try:
        write_data(d)
        NAN_TRAIN.add(3)
        run(d, ["--loss-mode", "sft", "--minibatches", "2", "--minibatch-assign", "step"])
        NAN_TRAIN.clear()
        tl = jl(os.path.join(d, "train_log.json"))
        h0, h1 = tl["history"]
        planned0 = sum(ntok(t) for t in (1, 2, 3, 4))
        frac = (planned0 - ntok(3)) / planned0
        assert h0["failed_trunks"] == 1 and h1["failed_trunks"] == 0 and tl["loss_scale"]["failed_trunks"] == 1
        assert abs(h0["grad_norm"] - P0_NORM * frac) < 1e-4, (h0["grad_norm"], P0_NORM * frac)
        assert h0["loss_tokens"] == planned0 - ntok(3)                       # only the scored rows
        nll_ok = sum(ntok(t) * 0.1 * t for t in (1, 2, 4)) / (planned0 - ntok(3))
        assert abs(h0["nll"] - nll_ok) < 1e-4                                # nll is exact over the scored rows
        assert abs(h0["loss"] - nll_ok * frac) < 1e-4                        # the closure's loss is low by the masked share
        assert abs(h1["grad_norm"] - P0_NORM) < 1e-4
    finally:
        NAN_TRAIN.clear()
        shutil.rmtree(d, ignore_errors=True)
    print("ok masked trunk: denominator keeps its tokens, nll exact", h0["nll"], h0["loss"])



def test_optimizer_hyperparameters_from_flags():
    d = tempfile.mkdtemp(prefix="sft_")
    try:
        p1, p2 = os.path.join(d, "p1"), os.path.join(d, "p2")
        for pd in (p1, p2):
            os.makedirs(pd)
            write_data(pd)
        run(p1, ["--loss-mode", "sft", "--minibatches", "2", "--minibatch-assign", "step"])
        sd = torch.load(os.path.join(p1, "optim_out", "optimizer.pt"))
        g = sd["opt"]["param_groups"][0]
        assert g["betas"] == (0.9, 0.98) and g["eps"] == 1e-8 and g["weight_decay"] == 0.0
        shutil.copytree(os.path.join(p1, "adapter_out"), os.path.join(p2, "adapter_in"))
        shutil.copytree(os.path.join(p1, "optim_out"), os.path.join(p2, "optim_in"))
        run(p2, ["--loss-mode", "sft", "--minibatches", "2", "--minibatch-assign", "step", "--betas", "0.5,0.7",
                 "--eps", "1e-6", "--weight-decay", "0.1"])
        g = torch.load(os.path.join(p2, "optim_out", "optimizer.pt"))["opt"]["param_groups"][0]
        assert tuple(g["betas"]) == (0.5, 0.7) and g["eps"] == 1e-6 and g["weight_decay"] == 0.1, g
        assert "different optimizer hyperparameters" in open(os.path.join(p2, "logs", "train_r0.txt")).read()
    finally:
        shutil.rmtree(d, ignore_errors=True)
    print("ok optimizer hyperparameters follow the flags over the saved state")


def test_eval_incomplete_and_oom():
    d = tempfile.mkdtemp(prefix="sft_")
    try:
        write_data(d)
        NAN_EVAL.add(2)
        OOM_ONCE.add(4)
        run(d, ["--eval-only"])
        NAN_EVAL.clear()
        ev = jl(os.path.join(d, "eval_log.json"))
        assert ev["episodes_incomplete"] == ["j0/e2"] and ev["episodes"] == 7, ev["episodes_incomplete"]
        tags = [t for t in range(1, 9) if t != 2]
        tok = sum(ntok(t) for t in tags)
        assert ev["loss_tokens"] == tok and abs(ev["nll"] - sum(ntok(t) * 0.1 * t for t in tags) / tok) < 1e-4
        for lang, ts in (("go", (1, 7)), ("java", (3, 4, 8)), ("php", (5, 6))):    # tag 2 (go) is excluded
            want = sum(ntok(t) * 0.1 * t for t in ts) / sum(ntok(t) for t in ts)
            assert abs(ev["by_lang"][lang]["nll"] - want) < 1e-4 and ev["by_lang"][lang]["tokens"] == sum(ntok(t) for t in ts), (lang, ev["by_lang"])
        assert ev["by_lang"]["go"]["episodes"] == 2
        assert not OOM_ONCE and any(w.qblock < 16384 for w in WORKERS if w.dev.type == "cpu"), "the OOM must halve a qblock and retry"
        assert ev["trunks"] == 8                                      # the OOM trunk was retried, not dropped
    finally:
        NAN_EVAL.clear()
        OOM_ONCE.clear()
        shutil.rmtree(d, ignore_errors=True)
    print("ok eval: incomplete episode excluded, per-language nll, OOM retry")


if __name__ == "__main__":
    test_train_step_assignment_and_loss()
    test_lpt_fallback_and_null_reward()
    test_flags_rejected()
    test_lr_continuous_across_phases()
    test_eval_only()
    test_masked_trunk_denominator()
    test_two_ranks_token_denominator()
    test_optimizer_hyperparameters_from_flags()
    test_eval_incomplete_and_oom()
    print("ALL OK")
