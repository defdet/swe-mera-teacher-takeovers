"""Mutation check of the host-budget fixes: copies the grpo/ dir, applies one mutation at a time and runs the tests that must
catch it (a mutant that passes them all is reported NOT CAUGHT, exit 1).
    python3 grpo/tests/run_mutants.py [mutant name ...]     (run it from anywhere; it works on a temp copy)"""
import os
import shutil
import subprocess
import sys
import tempfile

HERE = os.path.dirname(os.path.abspath(__file__))
GRPO = os.path.dirname(HERE)
T_ORDER, T_TRAINER, T_SFT = "test_budget_order.py", "test_trainer_budget.py", "test_sft.py"

# name: (file, old, new, tests that must fail)
MUTANTS = {
    "M1 acquire ignores seq (arrival order)": ("grpo_step.py", "            if seq is None:\n                ticket", "            if True:\n                ticket", [T_ORDER]),
    "M1 skip does nothing": ("grpo_step.py", "            if seq not in self.closed:\n                self.closed.add(seq)\n                self._advance()\n                self.cv.notify_all()",
                             "            pass", [T_ORDER, T_TRAINER]),
    "M1 acquire does not advance past closed seqs": ("grpo_step.py", "                self.closed.add(seq)\n                self._advance()\n            self.used += n", "                self.closed.add(seq)\n            self.used += n", [T_ORDER]),
    "M1 a second acquire of one seq is allowed": ("grpo_step.py", "                if seq in self.closed:\n                    raise RuntimeError", "                if False:\n                    raise RuntimeError", [T_ORDER]),
    "M1 trainer acquires without seq": ("grpo_step.py", "budget.acquire(need, sq_)", "budget.acquire(need)", [T_TRAINER]),
    "M1 trainer never skips a dead worker's seqs": ("grpo_step.py", "                        budget.skip(sq_)", "                        pass", [T_TRAINER]),
    "M1 trainer does not restart the seqs per minibatch": ("grpo_step.py", "            budget.begin_round()\n", "", [T_TRAINER, T_SFT]),
    "M1 order by slot instead of planned start": ("plan.py", "order = sorted((s, g, i) for g, ss in enumerate(starts) for i, s in enumerate(ss))",
                                                   "order = sorted((g, s, i) for g, ss in enumerate(starts) for i, s in enumerate(ss))", [T_ORDER]),
    "M2 apply_excess never shrinks": ("grpo_step.py", "            self.total = min(self.total, max(0, self.initial - self.excess))", "            pass", [T_ORDER, T_TRAINER]),
    "M2 shrink forgets the largest excess (can grow back)": ("grpo_step.py", "            self.excess = max(self.excess, int(excess))\n            self.total = min(self.total,",
                                                              "            self.excess = int(excess)\n            self.total = (", [T_ORDER]),
    "M2 no fail-fast check": ("grpo_step.py", "            budget.check_fits([(t[\"id\"], trunk_host_bytes(t, hb)) for g in active for t in mine[mbi][g]])\n", "", [T_TRAINER]),
    "M2 excess is not measured (always 0)": ("grpo_step.py", "                ex = nontrunk_excess(win, nontrunk[me])", "                ex = 0", [T_TRAINER]),
    "L1 loss_scale.json: stale file kept": ("grpo_step.py", "    if os.path.exists(f):\n        os.remove(f)\n    return False", "    return False", [T_TRAINER]),
    "L1/L3 write_json_atomic writes in place": ("grpo_step.py", "    with open(path + \".tmp\", \"w\") as f:\n        json.dump(obj, f, **kw)\n    os.replace(path + \".tmp\", path)",
                                                 "    with open(path, \"w\") as f:\n        json.dump(obj, f, **kw)", [T_TRAINER]),
    "L2 eval has no host check": ("grpo_step.py", "    hchk = host_check(me, ctx[\"nontrunk\"], budget.peak, None if win is None else round(win / 2 ** 30, 1))\n    say(hchk[\"msg\"])\n",
                                  "    hchk = dict(planned=None, real=None)\n", [T_TRAINER]),
    "L3 eval_r<R>.json written in place": ("grpo_step.py", "        write_json_atomic(os.path.join(sync, f\"eval_r{me}.json\"), part)",
                                           "        json.dump(part, open(os.path.join(sync, f\"eval_r{me}.json\"), \"w\"))", [T_TRAINER]),
    "LOW-3 write_series lets OSError out": ("grpo_step.py", "except (OSError, ValueError) as e:", "except KeyError as e:", [T_TRAINER]),
    "L7 no mapping count in the memseries": ("grpo_step.py", "            MEMWATCH.event(\"mb_start\", mb=step, maps=maps0, pool=budget.total)\n", "", [T_TRAINER]),
}


def main():
    want = sys.argv[1:]
    tmp = tempfile.mkdtemp(prefix="mutants_")
    bad = []
    try:
        for name, (f, old, new, tests) in MUTANTS.items():
            if want and not any(w in name for w in want):
                continue
            d = os.path.join(tmp, "m")
            shutil.rmtree(d, ignore_errors=True)
            shutil.copytree(GRPO, os.path.join(d, "grpo"), ignore=shutil.ignore_patterns("__pycache__"))
            shutil.copytree(os.path.join(os.path.dirname(GRPO), "configs"), os.path.join(d, "configs"))
            p = os.path.join(d, "grpo", f)
            src = open(p).read()
            assert src.count(old) == 1, f"mutation anchor for '{name}' not found exactly once ({src.count(old)})"
            open(p, "w").write(src.replace(old, new))
            res = []
            for t in tests:
                try:
                    r = subprocess.run([sys.executable, os.path.join(d, "grpo", "tests", t)], cwd=d, capture_output=True, text=True, timeout=240)
                    res.append((t, r.returncode != 0))
                except subprocess.TimeoutExpired:
                    res.append((t, True))      # a hang is a catch (the budget's deadlock)
            caught = any(c for _, c in res)
            print(("CAUGHT    " if caught else "NOT CAUGHT") + f"  {name}  {res}", flush=True)
            if not caught:
                bad.append(name)
    finally:
        shutil.rmtree(tmp, ignore_errors=True)
    sys.exit(1 if bad else 0)


if __name__ == "__main__":
    main()
