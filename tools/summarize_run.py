"""Summarize Harbor job directories: one row per trial, plus aggregates.

    python summarize_run.py JOB_DIR [JOB_DIR ...] [--tasks-dir DIR] [--jsonl OUT]

JOB_DIR is a timestamped Harbor job dir (jobs/<run>/<timestamp>) or a jobs/<run> dir (all its
timestamped jobs are included). Per trial it reports reward, an outcome category, fail_to_pass and
pass_to_pass results (verifier's parsed junit vs the task's tests/config.json), agent exit reason,
steps, tokens, phase durations, and the patch's size and files.

p2p_not_run counts pass_to_pass tests absent from the test report (the parser's "ignored"): the
test binary died before reaching them, e.g. a Go panic or stack overflow aborts the whole package.

`gold_files` = how many files touched by the gold patch the agent's patch also touched. It is for
post-hoc failure analysis only: never feed it (or anything else from solution/ or tests/) to an
agent or into training data.
"""

import argparse
import datetime
import json
import pathlib
import re
import sys

DEFAULT_TASKS_DIR = pathlib.Path(__file__).resolve().parent.parent / "SWE-MERA-CHALLENGE" / "tasks"
DIFF_FILE_RE = re.compile(r"^diff --git a/(\S+) b/", re.MULTILINE)


def load_json(path: pathlib.Path):
    try:
        return json.loads(path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError):
        return None


def seconds(phase: dict | None) -> float | None:
    if not phase or not phase.get("started_at") or not phase.get("finished_at"):
        return None
    parse = lambda s: datetime.datetime.fromisoformat(s.replace("Z", "+00:00"))
    return round((parse(phase["finished_at"]) - parse(phase["started_at"])).total_seconds(), 1)


def patch_stats(patch: str) -> dict:
    files = DIFF_FILE_RE.findall(patch)
    added = sum(1 for l in patch.splitlines() if l.startswith("+") and not l.startswith("+++"))
    removed = sum(1 for l in patch.splitlines() if l.startswith("-") and not l.startswith("---"))
    return {"patch_bytes": len(patch.encode()), "files": files, "lines": f"+{added}/-{removed}"}


def exit_reason(trial: pathlib.Path, result: dict) -> str | None:
    metadata = (result.get("agent_result") or {}).get("metadata") or {}
    if metadata.get("exit_reason"):
        return metadata["exit_reason"]
    events = trial / "agent" / "events.jsonl"
    if events.exists():
        for line in reversed(events.read_text(encoding="utf-8").splitlines()):
            event = json.loads(line)
            if event.get("event") == "end":
                return event.get("reason")
    return None


def agent_steps(trial: pathlib.Path) -> int | None:
    trajectory = load_json(trial / "agent" / "trajectory.json")
    if not trajectory:
        return None
    return sum(1 for s in trajectory.get("steps", []) if s.get("source") == "agent")


def summarize_trial(trial: pathlib.Path, tasks_dir: pathlib.Path) -> dict:
    result = load_json(trial / "result.json") or {}
    task = (result.get("task_name") or trial.name.split("__")[0]).split("/")[-1]
    reward = ((result.get("verifier_result") or {}).get("rewards") or {}).get("reward")
    exception = (result.get("exception_info") or {}).get("exception_type")
    agent_result = result.get("agent_result") or {}
    patch_path = trial / "artifacts" / "logs" / "artifacts" / "model_patch.diff"
    patch = patch_path.read_text(encoding="utf-8", errors="replace") if patch_path.exists() else ""
    stats = patch_stats(patch)

    report = load_json(trial / "verifier" / "report.json") or {}
    parsed = load_json(trial / "verifier" / "parse_result.json") or {}
    config = load_json(tasks_dir / task / "tests" / "config.json") or {}
    passed = set(parsed.get("passed_tests") or [])
    failed = set(parsed.get("failed_tests") or [])
    f2p, p2p = config.get("fail_to_pass") or [], config.get("pass_to_pass") or []
    f2p_passed = sum(1 for t in f2p if t in passed)
    # Tests missing from the report never ran (the parser calls them "ignored"), e.g. because a
    # panic / stack overflow killed the test binary. They count as failures for the reward.
    p2p_failed = sum(1 for t in p2p if t in failed) if parsed else None
    p2p_not_run = sum(1 for t in p2p if t not in passed and t not in failed) if parsed else None
    p2p_broken = (p2p_failed or 0) + (p2p_not_run or 0)

    gold_path = tasks_dir / task / "solution" / "fix.patch"
    gold_files = set(DIFF_FILE_RE.findall(gold_path.read_text(encoding="utf-8", errors="replace"))) \
        if gold_path.exists() else set()

    if reward == 1:
        outcome = "solved"
    elif exception:
        outcome = f"exception:{exception}"
    elif not patch.strip():
        outcome = "no_patch"
    elif report and not report.get("test_patch_applied", True):
        outcome = "test_patch_conflict"
    elif report.get("command_build_rc") not in (None, 0):
        outcome = "build_failed"
    elif not parsed:
        outcome = "no_test_results"
    elif p2p_not_run and p2p_not_run > len(p2p) // 10:
        outcome = "test_run_aborted"
    elif f2p_passed < len(f2p):
        outcome = "target_tests_fail" + ("+regressions" if p2p_broken else "")
    elif p2p_broken:
        outcome = "regressions"
    else:
        outcome = "unknown"

    return {
        "job": trial.parent.name, "trial": trial.name, "task": task, "reward": reward, "outcome": outcome,
        "f2p": f"{f2p_passed}/{len(f2p)}", "p2p_failed": p2p_failed, "p2p_not_run": p2p_not_run,
        "exit": exit_reason(trial, result), "steps": agent_steps(trial),
        "tok_in": agent_result.get("n_input_tokens"), "tok_out": agent_result.get("n_output_tokens"),
        "t_agent": seconds(result.get("agent_execution")), "t_verify": seconds(result.get("verifier")),
        "t_setup": seconds(result.get("agent_setup")), **stats,
        "gold_files": f"{len(gold_files & set(stats['files']))}/{len(gold_files)}",
    }


def job_dirs(path: pathlib.Path) -> list[pathlib.Path]:
    if (path / "config.json").exists() and (path / "lock.json").exists():
        return [path]
    return sorted(p for p in path.iterdir() if p.is_dir() and (p / "config.json").exists())


def fmt(value) -> str:
    return "" if value is None else str(value)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("jobs", nargs="+", type=pathlib.Path)
    parser.add_argument("--tasks-dir", type=pathlib.Path, default=DEFAULT_TASKS_DIR)
    parser.add_argument("--jsonl", type=pathlib.Path, help="also write one JSON object per trial here")
    args = parser.parse_args()

    rows = []
    for path in args.jobs:
        for job in job_dirs(path):
            for trial in sorted(p for p in job.iterdir() if p.is_dir() and "__" in p.name):
                rows.append(summarize_trial(trial, args.tasks_dir))
    if not rows:
        sys.exit("no trials found")

    columns = ["task", "reward", "outcome", "f2p", "p2p_failed", "p2p_not_run", "exit", "steps", "tok_in", "tok_out",
               "t_agent", "t_verify", "patch_bytes", "lines", "gold_files"]
    print("| " + " | ".join(columns) + " |")
    print("|" + "---|" * len(columns))
    for row in rows:
        print("| " + " | ".join(fmt(row[c]) for c in columns) + " |")

    rewards = [r["reward"] or 0 for r in rows]
    outcomes, exits = {}, {}
    for r in rows:
        outcomes[r["outcome"]] = outcomes.get(r["outcome"], 0) + 1
        exits[fmt(r["exit"])] = exits.get(fmt(r["exit"]), 0) + 1
    agent_times = [r["t_agent"] for r in rows if r["t_agent"] is not None]
    print(f"\ntrials: {len(rows)}  pass@1: {sum(rewards) / len(rows):.3f}  ({int(sum(rewards))} solved)")
    print("outcomes:", dict(sorted(outcomes.items(), key=lambda kv: -kv[1])))
    print("agent exits:", dict(sorted(exits.items(), key=lambda kv: -kv[1])))
    if agent_times:
        print(f"agent time: mean {sum(agent_times) / len(agent_times):.0f}s, max {max(agent_times):.0f}s")

    if args.jsonl:
        with args.jsonl.open("w", encoding="utf-8") as f:
            for row in rows:
                f.write(json.dumps(row, ensure_ascii=False) + "\n")


if __name__ == "__main__":
    main()
