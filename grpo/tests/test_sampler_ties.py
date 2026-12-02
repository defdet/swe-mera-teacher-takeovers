"""sampling_logprob: the target's membership in the top-k set is decided by INDEX, so a target that ties the k-th logit with
another token topk kept is scored with the support extended by the target (gradient on the right token), not as "inside".

    grpo/run.sh st none --mem 4g -- python3 grpo/tests/test_sampler_ties.py        (CPU torch only)
"""
import math
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import torch   # noqa: E402
from q38model import sampling_logprob   # noqa: E402

V = 256


def one(lg_row, tgt, temp=1.0, top_k=5, top_p=1.0):
    lg = lg_row[None].clone().requires_grad_()
    lp, raw, outside, ent = sampling_logprob(lg, torch.tensor([tgt]), torch.tensor([temp]), torch.tensor([top_k]),
                                             torch.tensor([top_p]))
    lp.sum().backward()
    return lg, lp[0], outside[0], lg.grad[0]


def main():
    base = torch.full((V,), -3.0)
    base[1], base[2], base[3], base[4] = 9.0, 8.0, 7.0, 6.0
    ties = [10, 11, 12]
    base[ties] = 2.0                                    # three-way tie at the k=5 boundary (4 distinct + 1 of the ties)
    kept_tie = int(base.topk(5).indices[4])
    other = [t for t in ties if t != kept_tie][0]
    print("topk kept tie token", kept_tie, "target (tied, not kept)", other)
    # target = the tie topk kept: inside, the plain formula over the 5 kept tokens
    lg, lp, out, g = one(base, kept_tie)
    lse5 = torch.logsumexp(base[torch.tensor([1, 2, 3, 4, kept_tie])], 0)
    assert not bool(out) and abs(float(lp) - (2.0 - float(lse5))) < 1e-6, (out, lp)
    # target = a tied token topk did NOT keep: outside (by index), support = the 5 kept + the target
    lg, lp, out, g = one(base, other)
    lse6 = torch.logsumexp(base[torch.tensor([1, 2, 3, 4, kept_tie, other])], 0)
    assert bool(out), "a target outside the kept index set is flagged"
    assert abs(float(lp) - (2.0 - float(lse6))) < 1e-6, (float(lp), 2.0 - float(lse6))
    p_t = math.exp(float(lp))
    assert abs(float(g[other]) - (1 - p_t)) < 1e-6, (float(g[other]), 1 - p_t)     # the gradient lands on the target token
    assert abs(float(g[kept_tie]) + p_t) < 1e-6, float(g[kept_tie])               # the tied token topk kept shares the mass
    assert abs(float(g.sum())) < 1e-5                                                 # log-softmax gradient sums to zero
    # a clearly outside target (far below the boundary) is flagged too
    lg, lp, out, g = one(base, 30)
    assert bool(out) and math.isfinite(float(lp))
    # a clearly inside target
    lg, lp, out, g = one(base, 2)
    assert not bool(out)
    # top_p cutting inside the top-k set: a kept-by-k, cut-by-p target is outside
    lg, lp, out, g = one(base, 4, top_k=5, top_p=0.5)
    assert bool(out), "token 4 is in the top-5 but cut by top-p 0.5"
    # top_k disabled (every token a candidate): value test, still runs and is finite
    lg, lp, out, g = one(base, 10, top_k=0, top_p=1.0)
    assert not bool(out) and math.isfinite(float(lp))
    # batch with mixed rows (different k, temperature, top-p): agrees with a row-by-row evaluation
    torch.manual_seed(0)
    lg = (torch.randn(6, V) * 2).half().float()          # fp16-rounded: ties happen
    tgt = torch.randint(0, V, (6,))
    k = torch.tensor([5, 3, 20, 8, 5, 8])
    t = torch.tensor([1.0, 0.7, 1.0, 1.3, 1.0, 0.9])
    p = torch.tensor([0.95, 1.0, 0.9, 1.0, 0.5, 0.95])
    lpb, _, outb, _ = sampling_logprob(lg, tgt, t, k, p)
    for i in range(6):
        lpi, _, outi, _ = sampling_logprob(lg[i:i + 1], tgt[i:i + 1], t[i:i + 1], k[i:i + 1], p[i:i + 1])
        assert abs(float(lpb[i]) - float(lpi[0])) < 1e-5 and bool(outb[i]) == bool(outi[0]), i
    print("OK")


if __name__ == "__main__":
    main()
