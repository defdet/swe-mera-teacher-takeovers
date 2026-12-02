"""Prepare regrade tasks and aggregate three verifier results.

prepare --run RUN --candidates candidates.jsonl --out NEW_DIR
collect --run RUN --prepared DIR --experiments EXPERIMENTS_DIR --out regrade.jsonl

Run the prepared tasks through logged oracle experiments after building each
task's env image. Each prepared name identifies one patch and one repetition.
This program does not launch jobs or remove images.
"""
from __future__ import annotations

import argparse
import collections
import hashlib
import json
import pathlib
import re
import shutil
import sys

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parent.parent))
from datagen.verifier.parse import _ident  # same identifier boundary as the verifier


def rows(path):
    return [json.loads(s) for s in path.read_text(encoding="utf-8").splitlines() if s.strip()]


def write_rows(path, data):
    path.write_text("".join(json.dumps(r, ensure_ascii=False) + "\n" for r in data), encoding="utf-8")


def key(r):
    return tuple(r[k] for k in ("experiment", "job", "trial"))


def original(run, row):
    return run / "experiments" / row["experiment"] / "jobs" / row["job"] / row["trial"]


def prepare(run, candidates, out):
    candidates = rows(candidates)
    keys = [key(r) for r in candidates]
    if len(keys) != len(set(keys)):
        raise ValueError("duplicate candidate")
    out.mkdir(parents=True, exist_ok=False)
    mapping = []
    for row in candidates:
        source = run / "datasets" / row["task"] / row["task"]
        patch = original(run, row) / "artifacts/logs/artifacts/model_patch.diff"
        patch_bytes = patch.read_bytes()
        if not patch_bytes.strip():
            raise ValueError(f"empty patch: {patch}")
        # A hash avoids assumptions about trial-name length or permitted characters.
        ident = hashlib.sha256(json.dumps(key(row), ensure_ascii=False).encode()).hexdigest()[:20]
        for rep in (1, 2):
            name = f"{row['task']}-{ident}-r{rep}"
            dest = out / "tasks" / name
            shutil.copytree(source, dest)
            (dest / "solution/fix.patch").write_bytes(patch_bytes)
            toml = dest / "task.toml"
            text = toml.read_text(encoding="utf-8")
            text, n = re.subn(r'(?m)^(name[ \t]*=[ \t]*)"swemera/' + re.escape(row["task"]) + r'"[ \t]*$',
                              lambda m: m[1] + json.dumps("swemera/" + name), text)
            if n != 1:
                raise ValueError(f"expected one task name in {toml}, found {n}")
            toml.write_text(text, encoding="utf-8")
            mapping.append({"name": name, "rep": rep, "candidate": row,
                            "patch_sha256": hashlib.sha256(patch_bytes).hexdigest()})
    if len({r["name"] for r in mapping}) != len(mapping):
        raise ValueError("prepared task name collision")
    write_rows(out / "mapping.jsonl", mapping)


def failing_tests(graded, passed):
    """Equivalent to any(_matches(expected, p) for p in passed), without a quadratic scan."""
    passed = set(passed)
    ancestors = {p[:i] for p in passed for i, c in enumerate(p) if not _ident(c)}
    return {e for e in graded if e not in passed and e not in ancestors
            and not any(e[:i] in passed for i, c in enumerate(e) if not _ident(c))}


def grade(trial, task_dir):
    """Missing parse output is unknown, even if the reward file says zero."""
    config = json.loads((task_dir / "tests/config.json").read_text(encoding="utf-8"))
    parsed = json.loads((trial / "verifier/parse_result.json").read_text(encoding="utf-8"))
    reward = float((trial / "verifier/reward.txt").read_text(encoding="utf-8").strip())
    if reward not in (0, 1) or not isinstance(parsed, dict):
        raise ValueError(f"invalid verifier output: {trial}")
    graded = set()
    for field in ("fail_to_pass", "pass_to_pass"):
        value = config.get(field)
        if not isinstance(value, list) or any(not isinstance(x, str) for x in value):
            raise ValueError(f"invalid {field}: {task_dir}")
        graded.update(value)
    if not graded:
        raise ValueError(f"no graded tests: {task_dir}")
    lists = {}
    for field in ("passed_tests", "failed_tests", "ignored_tests", "skipped_tests"):
        value = parsed.get(field, [])
        if not isinstance(value, list) or any(not isinstance(x, str) for x in value):
            raise ValueError(f"invalid {field}: {trial}")
        lists[field] = set(value)
    # The verifier considers an expected id passed if *any* boundary-matching
    # testcase passed, even when another matching testcase failed or skipped.
    bad = failing_tests(graded, lists["passed_tests"])
    if reward == 1 and bad:
        raise ValueError(f"reward 1 with failing graded tests: {trial}")
    if reward == 0 and not bad:
        raise ValueError(f"reward 0 without failing graded tests: {trial}")
    return {"reward": int(reward), "failing": sorted(bad), "trial_path": str(trial)}


def collect(run, prepared, experiments, out):
    mapping = rows(prepared / "mapping.jsonl")
    names = {m["name"] for m in mapping}
    if len(names) != len(mapping):
        raise ValueError("duplicate prepared names")
    found = collections.defaultdict(list)
    for result in experiments.glob("*/jobs/*/*/result.json"):
        result_data = json.loads(result.read_text(encoding="utf-8"))
        name = (result_data.get("task_name") or result.parent.name.split("__")[0]).split("/")[-1]
        if name in names:
            found[name].append(result.parent)
    grouped = collections.defaultdict(dict)
    for m in mapping:
        if len(found[m["name"]]) != 1:
            raise ValueError(f"expected one result for {m['name']}, found {len(found[m['name']])}")
        k = key(m["candidate"])
        if m["rep"] in grouped[k]:
            raise ValueError(f"duplicate repetition: {k}")
        grouped[k][m["rep"]] = (m, found[m["name"]][0])
    results = []
    for k, reps in sorted(grouped.items()):
        if set(reps) != {1, 2}:
            raise ValueError(f"expected two repetitions: {k}")
        row = reps[1][0]["candidate"]
        task_dir = run / "datasets" / row["task"] / row["task"]
        grades = []
        for trial in [original(run, row)] + [reps[i][1] for i in (1, 2)]:
            try:
                grades.append(grade(trial, task_dir))
            except (OSError, ValueError, json.JSONDecodeError) as exc:
                report_path = trial / "verifier/report.json"
                try:
                    report = json.loads(report_path.read_text(encoding="utf-8"))
                    build_rc = report.get("command_build_rc")
                except (OSError, ValueError, AttributeError):
                    build_rc = None
                grades.append({"reward": None, "failing": None, "trial_path": str(trial),
                               "error": str(exc), "command_build_rc": build_rc,
                               "evidence": "build_failed_unresolved" if build_rc not in (None, 0)
                                           else "verifier_output_unresolved"})
        if grades[0]["reward"] is not None and grades[0]["reward"] != row["reward"]:
            raise ValueError(f"original reward differs from manifest: {k}")
        unresolved = any(g["reward"] is None for g in grades)
        stable = None if unresolved else all(g["reward"] == row["reward"] for g in grades)
        if stable and row["reward"] == 0:
            stable = all(g["failing"] == grades[0]["failing"] for g in grades)
        results.append({**row, "grades": grades, "stable": stable,
                        "regrade_status": "unresolved" if unresolved else ("stable" if stable else "unstable")})
    bad_tasks = {r["task"] for r in results if r["reward"] == 1 and r["stable"] is False}
    unresolved_tasks = {r["task"] for r in results if r["reward"] == 1 and r["stable"] is None}
    for r in results:
        r["task_stable"] = (False if r["task"] in bad_tasks else
                            None if r["task"] in unresolved_tasks else True)
        r["keep_regrade"] = bool(r["stable"] and r["task_stable"])
    if out.exists():
        raise FileExistsError(out)
    write_rows(out, results)


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    sub = ap.add_subparsers(dest="command", required=True)
    p = sub.add_parser("prepare")
    p.add_argument("--run", type=pathlib.Path, required=True)
    p.add_argument("--candidates", type=pathlib.Path, required=True)
    p.add_argument("--out", type=pathlib.Path, required=True)
    p = sub.add_parser("collect")
    p.add_argument("--run", type=pathlib.Path, required=True)
    p.add_argument("--prepared", type=pathlib.Path, required=True)
    p.add_argument("--experiments", type=pathlib.Path, required=True)
    p.add_argument("--out", type=pathlib.Path, required=True)
    a = ap.parse_args()
    if a.command == "prepare":
        prepare(a.run, a.candidates, a.out)
    else:
        collect(a.run, a.prepared, a.experiments, a.out)


if __name__ == "__main__":
    main()
