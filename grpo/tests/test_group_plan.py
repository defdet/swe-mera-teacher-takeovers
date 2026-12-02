"""CPU-only: the planner's token-parallel group model (plan.group_model) and the group-size choice.
    python3 grpo/tests/test_group_plan.py"""
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from plan import (TIME_MODEL, group_model, trunk_seconds, plan_batch, pool_bytes, choose_group_size, host_bytes_per_token,   # noqa: E402
                  PlanError)

# measured on 2080 Ti: (tokens, single Worker s, group of 2 s)
MEASURED = [(5278, 45.0, 31.0), (32768, 333.0, 179.0), (65536, None, 434.5)]


def test_model():
    assert group_model(TIME_MODEL, 1) == TIME_MODEL
    for n, single, grp in MEASURED:
        g2 = trunk_seconds(n, 8, group_model(TIME_MODEL, 2))
        print(f"N={n}: single model {trunk_seconds(n, 8):.0f} s (measured {single}), group of 2 model {g2:.0f} s (measured {grp})")
        assert abs(g2 / grp - 1) < 0.05, (n, g2, grp)
        if single:
            assert abs(trunk_seconds(n, 8) / single - 1) < 0.08   # the single model is 7 % high at 5k (48 s vs 45 s)
    # efficiency (single time / (g x group time)) grows with the length and stays below 1
    eff = lambda n, g: trunk_seconds(n, 8) / (g * trunk_seconds(n, 8, group_model(TIME_MODEL, g)))
    for g in (2, 3, 4, 6):
        es = [eff(n, g) for n in (2000, 5000, 20000, 65536, 131072)]
        print(f"g={g} efficiency by length {[round(e, 2) for e in es]}")
        assert all(0.2 < e < 1.0 for e in es) and es == sorted(es), es
    # monotone in g: a larger group is never slower per trunk at the lengths of a real trunk
    for n in (20000, 65536, 131072):
        ts = [trunk_seconds(n, 8, group_model(TIME_MODEL, g)) for g in (1, 2, 3, 4)]
        assert ts == sorted(ts, reverse=True), (n, ts)
    # flat override: speed = g x eff of one GPU
    f = group_model(TIME_MODEL, 2, 0.9)
    assert abs(trunk_seconds(30000, 8, f) * 1.8 / trunk_seconds(30000, 8) - 1) < 1e-9


def test_choice():
    assert choose_group_size({1: 100.0}) == 1
    assert choose_group_size({1: 100.0, 2: 98.0}) == 1            # < 3 % faster: stay small
    assert choose_group_size({1: 100.0, 2: 90.0}) == 2
    assert choose_group_size({1: 100.0, 2: 60.0, 3: 59.0}) == 2    # the third GPU buys 1.7 %
    assert choose_group_size({1: 100.0, 2: 60.0, 3: 50.0}) == 3
    assert choose_group_size({2: 60.0, 3: 59.0}) == 2


def plans(trunks_per_mb, ngpu, gs=(1, 2, 3, 4), pool_gb=200):
    from q38par import ParGroup
    out = {}
    for g in gs:
        rk = [dict(ngpu=ngpu // g, pool_bytes=pool_gb * 2 ** 30)]
        ex = ParGroup.extra_bytes_per_token(g) if g > 1 else 0
        try:
            out[g] = plan_batch(trunks_per_mb, rk, lambda k: 262144, model=group_model(TIME_MODEL, g), k_fixed=8,
                                extra_per_token=ex)["makespan"]
        except PlanError:
            pass
    return out


def test_selection():
    # one 100k trunk and a few short ones on 8 GPUs: the long trunk alone bounds the makespan, groups cut it
    mb = [[dict(id=0, N=100000)] + [dict(id=i, N=6000) for i in range(1, 6)]]
    ms = plans(mb, 8)
    print("one 100k trunk + 5 x 6k on 8 GPUs:", {g: round(m) for g, m in ms.items()}, "->", choose_group_size(ms))
    assert choose_group_size(ms) >= 2
    # eight equal short trunks on 8 GPUs: one trunk per GPU is already balanced, groups only add fixed costs
    mb = [[dict(id=i, N=5000) for i in range(8)]]
    ms = plans(mb, 8)
    print("8 x 5k on 8 GPUs:", {g: round(m) for g, m in ms.items()}, "->", choose_group_size(ms))
    assert choose_group_size(ms) == 1
    # many trunks, enough to fill the GPUs: plain workers
    mb = [[dict(id=i, N=20000 + 1000 * i) for i in range(32)]]
    ms = plans(mb, 8)
    print("32 x ~20-50k on 8 GPUs:", {g: round(m) for g, m in ms.items()}, "->", choose_group_size(ms))
    assert choose_group_size(ms) == 1


if __name__ == "__main__":
    test_model()
    test_choice()
    test_selection()
    print("GROUP PLAN OK")
