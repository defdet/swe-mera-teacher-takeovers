"""Discrete-event model of the trainer's HostBudget (grpo_step.HostBudget): GPU workers run their trunks in order; a trunk
takes `need` bytes of the pool when it starts and gives them back after `dur` seconds. Two service rules:
  "fifo"  acquire(n): requests are served in arrival order (the old rule; ties between requests of the same instant
          fall in `arrival_order`, a permutation of the worker indexes: thread scheduling decides in reality);
  "plan"  acquire(n, seq): requests are served in the order of the seqs (plan.order_seqs), the new rule.
Used by test_budget.py and replay_real2.py. Pure python."""


def simulate(workers, pool, rule, arrival_order=None):
    """workers[w] = [(need, dur, seq), ...] in the worker's own order. -> dict(makespan, finish[w], wait[w], start[w][i])."""
    W = len(workers)
    arrival_order = list(arrival_order if arrival_order is not None else range(W))
    nxt = [0] * W                      # index of the worker's next trunk
    end = [None] * W                   # end time of the worker's running trunk
    held = [0] * W
    finish = [0.0] * W
    wait = [0.0] * W
    start = [[None] * len(ws) for ws in workers]
    req_at = [0.0] * W                 # when the worker asked for its next trunk
    fifo = []                          # waiting workers in arrival order
    waiting = set()
    used, t = 0, 0.0
    todo = {sq for ws in workers for (_, _, sq) in ws}
    for n in [n for ws in workers for (n, _, _) in ws]:
        assert n <= pool, "a trunk must fit the pool alone"

    def ask(w):
        if nxt[w] < len(workers[w]):
            waiting.add(w)
            req_at[w] = t
            fifo.append(w)
        else:
            finish[w] = t

    def grant():
        nonlocal used
        while True:
            if rule == "fifo":
                cand = fifo[0] if fifo else None
            else:
                cand = None
                if todo:
                    low = min(todo)
                    for w in waiting:
                        if workers[w][nxt[w]][2] == low:
                            cand = w
            if cand is None:
                return
            need, dur, sq = workers[cand][nxt[cand]]
            if used + need > pool:
                return
            used += need
            held[cand] = need
            waiting.discard(cand)
            if rule == "fifo":
                fifo.pop(0)
            todo.discard(sq)
            wait[cand] += t - req_at[cand]
            start[cand][nxt[cand]] = t
            end[cand] = t + dur
            nxt[cand] += 1

    for w in arrival_order:
        ask(w)
    grant()
    while any(e is not None for e in end):
        t = min(e for e in end if e is not None)
        done = [w for w in arrival_order if end[w] is not None and end[w] <= t]
        for w in done:
            used -= held[w]
            held[w], end[w] = 0, None
        for w in done:
            ask(w)
        grant()
        assert waiting == set() or any(e is not None for e in end) or used == 0, "deadlock"
    assert not waiting and not todo, ("never served", waiting, todo)
    return dict(makespan=max(finish), finish=finish, wait=wait, start=start)
