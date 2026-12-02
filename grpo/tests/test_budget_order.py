"""CPU-only: HostBudget serves a minibatch's trunks in the plan's order (seq) and always finishes (skipped / failed trunks
advance the order, an OOM retry keeps its ticket, no seq = arrival order); it shrinks its pool by the measured excess of the
memory model and fails fast when a trunk no longer fits; the real2 replay predicts the plan order faster than arrival order.
    python3 grpo/tests/test_budget_order.py"""
import itertools
import os
import random
import sys
import threading
import time

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.dirname(HERE))
sys.path.insert(0, HERE)
from grpo_step import HostBudget, nontrunk_excess, MemWatch   # noqa: E402
from plan import PlanError, order_seqs                        # noqa: E402
from budget_sim import simulate                               # noqa: E402

GiB = 2 ** 30


def run_threads(b, workers, hold=0.0, fail=None, join=30):
    """workers[w] = [(need, seq)]: one thread per worker takes its trunks in order (acquire, hold, release). fail = (w, i):
    that worker raises after acquiring its i-th trunk (the trainer's work_safe skips the seqs it never reached).
    -> (acquire order of the seqs, still-alive threads)."""
    got, lock = [], threading.Lock()

    def work(w):
        try:
            for i, (n, sq) in enumerate(workers[w]):
                b.acquire(n, sq)
                with lock:
                    got.append(sq)
                try:
                    time.sleep(hold)
                    if fail == (w, i):
                        raise RuntimeError("trunk failed")
                finally:
                    b.release(n)
        except RuntimeError:
            pass
        finally:
            for _, sq in workers[w]:
                b.skip(sq)
    ths = [threading.Thread(target=work, args=(w,), daemon=True) for w in range(len(workers))]
    [t.start() for t in ths]
    [t.join(join) for t in ths]
    return got, [t for t in ths if t.is_alive()]


def test_order_seqs():
    assert order_seqs([[0.0, 573.0], [0.0], [0.0, 472.0], []]) == [[0, 4], [1], [2, 3], []]    # (start, slot) order
    assert order_seqs([[5.0], [5.0], [1.0, 6.0]]) == [[1], [2], [0, 3]]    # ties by slot
    print("order_seqs ok")


def test_plan_order():
    """Whatever the threads' start order and the durations: the seqs are acquired in order, never above the total."""
    total = 100 * GiB
    random.seed(3)
    for rep in range(20):
        nw = random.randint(2, 8)
        starts = [sorted(random.sample(range(0, 1000), random.randint(0, 4))) for _ in range(nw)]
        sq = order_seqs(starts)
        workers = [[(random.randint(5, 100) * GiB, s) for s in sq[w]] for w in range(nw)]
        b = HostBudget(total)
        got, alive = run_threads(b, workers, hold=0.002)
        assert not alive, f"deadlock (rep {rep})"
        assert got == list(range(sum(len(x) for x in workers))), got
        assert b.used == 0 and b.peak <= total
    # reversed thread start: the worker holding seq 0 starts last, everyone else must wait for it
    b = HostBudget(100 * GiB)
    order = []

    def take(sq):
        b.acquire(30 * GiB, sq)
        order.append(sq)
        b.release(30 * GiB)
    ths = []
    for sq in (3, 2, 1, 0):
        ths.append(threading.Thread(target=take, args=(sq,)))
        ths[-1].start()
        time.sleep(0.05)
    [t.join(10) for t in ths]
    assert order == [0, 1, 2, 3], order
    print("plan order ok")


def test_skip_and_failure():
    total = 100 * GiB
    # a seq that is never acquired and never skipped blocks the higher ones (that is what skip() is for)
    b = HostBudget(total)
    t = threading.Thread(target=lambda: b.acquire(GiB, 1), daemon=True)
    t.start()
    t.join(0.3)
    assert t.is_alive(), "seq 1 must wait for seq 0"
    b.skip(0)                       # the trunk that never comes
    t.join(10)
    assert not t.is_alive() and b.used == GiB
    b.skip(0)
    b.skip(1)                       # idempotent, acquired seqs are left alone
    assert b.oserving == 2
    # a worker that fails after its first trunk: its later seqs are skipped, the others finish
    workers = [[(10 * GiB, 0), (10 * GiB, 2), (10 * GiB, 5)], [(10 * GiB, 1), (10 * GiB, 3)], [(10 * GiB, 4)]]
    b = HostBudget(total)
    got, alive = run_threads(b, workers, hold=0.01, fail=(0, 0))
    assert not alive and got == [0, 1, 3, 4], (got, alive)
    # a skip placed before the waiter arrives
    b = HostBudget(total)
    b.skip(0)
    b.acquire(GiB, 1)
    print("skip / failure ok")


def test_retry_keeps_ticket():
    """The trainer's OOM retry loop runs inside one acquire: a second acquire of the same seq is a bug and is refused."""
    b = HostBudget(100 * GiB)
    b.acquire(10 * GiB, 0)
    try:
        b.acquire(10 * GiB, 0)
        raise SystemExit("a second acquire of a seq must raise")
    except RuntimeError:
        pass
    b.release(10 * GiB)
    b.begin_round()
    b.acquire(10 * GiB, 0)          # the next minibatch starts at 0 again
    b.release(10 * GiB)
    print("retry ticket ok")


def test_no_seq_is_fifo():
    """acquire(n) without a seq keeps the arrival order (prepass / eval)."""
    b = HostBudget(100 * GiB)
    b.acquire(90 * GiB)
    order = []

    def take(n, tag):
        b.acquire(n)
        order.append(tag)
        b.release(n)
    big = threading.Thread(target=take, args=(50 * GiB, "big"))
    big.start()
    time.sleep(0.1)
    small = threading.Thread(target=take, args=(5 * GiB, "small"))
    small.start()
    time.sleep(0.1)
    assert order == [], "the small one must not jump the queue while the big one waits"
    b.release(90 * GiB)
    big.join(10)
    small.join(10)
    assert order == ["big", "small"], order
    print("fifo ok")


def test_shrink():
    b = HostBudget(40 * GiB)
    assert b.apply_excess(0) == (40 * GiB, 40 * GiB)
    assert b.apply_excess(int(1.5 * GiB)) == (40 * GiB, int(38.5 * GiB))
    old, new = b.apply_excess(int(0.5 * GiB))          # a smaller excess later never grows the pool back
    assert old == new == int(38.5 * GiB), (old, new)
    assert b.apply_excess(3 * GiB)[1] == 37 * GiB and b.total == 37 * GiB
    assert b.initial == 40 * GiB
    b.apply_excess(10 ** 6 * GiB)
    assert b.total == 0 and b.initial == 40 * GiB      # never negative
    # excess measured from a MemWatch window: only what tops the model counts
    assert nontrunk_excess({"anon_minus_budget": 36.7 * GiB}, 40.1) == 0
    assert nontrunk_excess({"anon_minus_budget": 41.0 * GiB}, 40.1) == int(41.0 * GiB - 40.1 * GiB)
    assert nontrunk_excess({}, 40.1) == 0 and nontrunk_excess(None, 40.1) == 0
    mw = MemWatch()
    mw.win = {"anon": 5, "cg": 7}
    assert mw.take_window() == {"anon": 5, "cg": 7} and mw.take_window() == {}
    print("shrink ok")


def test_fail_fast():
    b = HostBudget(40 * GiB)
    needs = [("a", 30 * GiB), ("b", 12 * GiB)]
    b.check_fits(needs)
    b.apply_excess(3 * GiB)                             # 37 GiB: still fits
    b.check_fits(needs)
    b.apply_excess(29 * GiB)                            # 11 GiB: "b" (12 GiB) alone no longer fits
    try:
        b.check_fits(needs)
        raise SystemExit("check_fits must raise")
    except PlanError as e:
        m = str(e)
        assert "a needs 30.0" in m and "pool is now 11.0 GiB" in m and "planned 40.0" in m and "29.0 GiB" in m, m
    # acquire itself never hangs on a trunk that cannot fit: it raises at once
    t0 = time.time()
    for seq in (0, None):
        try:
            b.acquire(12 * GiB, seq)
            raise SystemExit("acquire must raise")
        except PlanError as e:
            assert "pool is 11.0 GiB" in str(e)
    assert time.time() - t0 < 5
    print("fail fast ok")


def test_sim_follows_seqs():
    """budget_sim's plan rule starts the trunks in seq order (the class's rule, as test_plan_order shows)."""
    random.seed(5)
    pool = 100 * GiB
    for rep in range(30):
        nw = random.randint(2, 6)
        starts = [sorted(random.sample(range(0, 500), random.randint(1, 4))) for _ in range(nw)]
        sq = order_seqs(starts)
        ws = [[(random.randint(5, 100) * GiB, random.randint(1, 50) / 10, s) for s in sq[w]] for w in range(nw)]
        r = simulate(ws, pool, "plan")
        st = sorted((r["start"][w][i], ws[w][i][2]) for w in range(nw) for i in range(len(ws[w])))
        assert [s for _, s in st] == sorted(s for _, s in st), "starts must follow the seqs"
    print("sim ok")


def test_real2_replay():
    """sft/runs/real2 (real data, tests/data/real2_trunks.json): the planner reproduces the logged plan (963 + 1254 s) and the
    plan-order rule beats the arrival order's bad cases and the real step times."""
    from replay_real2 import load, workers_of
    d, pool, mbs, s_of, plan = load()
    assert [round(x) for x in plan["mb_s"]] == [963, 1254], plan["mb_s"]
    tot_new = tot_real = 0.0
    for m in range(len(mbs)):
        ws = [w for w in workers_of(plan, m, mbs, s_of) if w]
        new = simulate(ws, pool, "plan")["makespan"]
        olds = [simulate(ws, pool, "fifo", arrival_order=p)["makespan"] for p in itertools.permutations(range(len(ws)))]
        assert new <= min(olds) + 1e-6 and new < max(olds) - 100, (m, new, min(olds), max(olds))
        tot_new += new
        tot_real += d["minibatches"][m]["step_wall_s"]
    assert tot_new < tot_real - 100, (tot_new, tot_real)    # 2289 s vs the real 2600 s
    print("real2 replay ok")


if __name__ == "__main__":
    test_order_seqs()
    test_plan_order()
    test_skip_and_failure()
    test_retry_keeps_ticket()
    test_no_seq_is_fifo()
    test_shrink()
    test_fail_fast()
    test_sim_follows_seqs()
    test_real2_replay()
