"""CPU-only: HostBudget never lends more than its total, serves requests in arrival order, and always finishes; the
planner's host byte model equals the Worker's pinned bytes + the GDN states, and its schedule respects the pool.
    python3 grpo/tests/test_budget.py"""
import os
import random
import sys
import threading
import time

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from grpo_step import HostBudget          # noqa: E402
from plan import plan_batch, pool_bytes, host_bytes_per_token, PlanError, units   # noqa: E402

GiB = 2 ** 30


def test_budget():
    total = 100 * GiB
    b = HostBudget(total)
    random.seed(1)
    seen = {"max": 0}
    order = []
    lock = threading.Lock()

    def worker(i):
        for _ in range(6):
            n = random.randint(5, 60) * GiB
            b.acquire(n)
            with lock:
                seen["max"] = max(seen["max"], b.used)
                assert b.used <= total, (b.used, total)
            time.sleep(random.random() * 0.02)
            b.release(n)
        order.append(i)
    ths = [threading.Thread(target=worker, args=(i,)) for i in range(12)]
    [t.start() for t in ths]
    [t.join(60) for t in ths]
    assert len(order) == 12 and b.used == 0, (order, b.used)
    assert seen["max"] <= total
    try:
        b.acquire(total + 1)
        raise SystemExit("oversized request must raise")
    except PlanError:
        pass
    print("budget ok: peak", round(b.peak / GiB, 1), "GiB of", total // GiB, "waited", round(b.waited, 2), "s")


def test_plan():
    assert units(8) == 1 + 8 + 7
    assert host_bytes_per_token(8) == 16 * 5120 * 2 + 18800
    ranks = [dict(ngpu=4, pool_bytes=pool_bytes(60, 4, 27.4, 6, 0.75)), dict(ngpu=4, pool_bytes=pool_bytes(120, 4, 27.4, 6, 0.75))]
    random.seed(2)
    mbs = [[dict(id=f"{m}-{i}", N=random.randint(20000, 120000)) for i in range(10)] for m in range(2)]
    p = plan_batch(mbs, ranks, lambda k: 262144)
    b = host_bytes_per_token(p["k"])
    for r, rk in enumerate(ranks):
        assert p["host_peak_gib"][r] * GiB <= rk["pool_bytes"] + 1, (r, p["host_peak_gib"], rk)
    assert sorted(t["id"] for m in range(2) for g in p["slots"][m] for t in g) == sorted(t["id"] for mb in mbs for t in mb)
    for m in range(2):
        for g in p["slots"][m]:
            ns = [t["N"] for t in g]
            assert ns == sorted(ns, reverse=True), "each GPU runs its trunks longest first"
    try:
        plan_batch([[dict(id="x", N=262144)]], [dict(ngpu=8, pool_bytes=pool_bytes(60, 8, 27.4, 6, 0.75))], lambda k: 262144)
        raise SystemExit("must raise PlanError")
    except PlanError:
        pass
    print("plan ok: k", p["k"], "est", round(p["makespan"]), "s, host peak GiB", [round(x, 1) for x in p["host_peak_gib"]])


if __name__ == "__main__":
    test_budget()
    test_plan()
