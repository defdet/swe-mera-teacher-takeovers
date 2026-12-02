"""Create private reviewer dossiers and merge human-supplied verdicts.

No dossier content is training data. Verdict JSONL rows must identify the
experiment, job and trial, and contain verdict, confidence and evidence.
"""
import argparse
import collections
import json
import pathlib
import sys

HERE = pathlib.Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent / "datagen"))
from distill_pool import cut, f2p_keys, fit_patch, issue_text  # noqa: E402
from dpo_regrade import key, original, rows, write_rows  # noqa: E402


def read(path):
    return path.read_text(encoding="utf-8", errors="replace")


def require_resolved(data):
    unresolved = [key(r) for r in data if r.get("regrade_status") not in {"stable", "unstable"}]
    if unresolved:
        raise ValueError(f"unresolved regrades require explicit handling before review: {unresolved}")


def excerpts(log, tests):
    lines = log.splitlines()
    result = []
    for test in tests:
        names, _ = f2p_keys([test])
        indices = [i for i, line in enumerate(lines) if test in line or any(n in line for n in names)]
        if not indices:
            result.append(f"{test}: no matching log line")
        else:
            i = indices[-1]
            result.append(f"{test}:\n" + "\n".join(lines[max(0, i-8):i+16]))
    return "\n\n".join(result)


def dossiers(run, regrade, out):
    data = rows(regrade)
    require_resolved(data)
    if len({key(r) for r in data}) != len(data):
        raise ValueError("duplicate regrade row")
    chosen = collections.defaultdict(list)
    for r in data:
        if r["reward"] == 1 and r["keep_regrade"]:
            chosen[r["task"]].append(r)
    out.mkdir(parents=True, exist_ok=False)
    index = []
    for r in data:
        if r["reward"] != 0 or not r["keep_regrade"] or not chosen[r["task"]]:
            continue
        task = run / "datasets" / r["task"] / r["task"]
        trial = original(run, r)
        patch_path = lambda x: original(run, x) / "artifacts/logs/artifacts/model_patch.diff"
        ref = min(chosen[r["task"]], key=lambda x: (patch_path(x).stat().st_size, key(x)))
        failing = r["grades"][0]["failing"]
        config = json.loads(read(task / "tests/config.json"))
        keys = f2p_keys(failing)
        log_path = trial / "verifier/command_test.log"
        log = read(log_path) if log_path.exists() else "[test log unavailable]"
        build_path = trial / "verifier/command_build.log"
        build = read(build_path)[-12000:] if build_path.exists() else "[build log unavailable]"
        gates = sorted((trial / "agent").glob("gate_*.json"), key=lambda p: int(p.stem.split("_")[-1]))
        gate = read(gates[-1]) if gates else "[no gate record]"
        messages_path = trial / "agent/messages.json"
        messages = json.loads(read(messages_path)) if messages_path.exists() else []
        last = next((m for m in reversed(messages) if m.get("role") == "assistant"), None)
        parts = [f"# {r['task']} / {r['trial']}", f"Language: {r['lang']}\nRepository: {r['repo']}",
                 "## Issue\n" + issue_text(read(task / "instruction.md")),
                 "## Rejected patch\n" + fit_patch(read(patch_path(r)), 40000, keys),
                 "## Reference patch: passed every graded test in the same image\n" + fit_patch(read(patch_path(ref)), 40000, keys),
                 "## Stable failing graded tests\n" + json.dumps({k: sorted(set(config[k]) & set(failing))
                     for k in ("fail_to_pass", "pass_to_pass")}, ensure_ascii=False, indent=2),
                 "## Test output excerpts\n" + cut(excerpts(log, failing), 30000),
                 "## Test log tail\n" + log[-12000:], "## Build log tail\n" + build,
                 "## Failing test patch hunks (review only)\n" + fit_patch(read(task / "tests/test.patch"), 40000, keys),
                 "## Last gate\n" + cut(gate, 12000),
                 "## Last assistant message\n" + cut(json.dumps(last, ensure_ascii=False, indent=2), 12000)]
        filename = f"{len(index):05d}.md"
        (out / filename).write_text("\n\n".join(parts) + "\n", encoding="utf-8")
        index.append({"file": filename, "experiment": r["experiment"], "job": r["job"], "trial": r["trial"],
                      "task": r["task"], "reference": list(key(ref))})
    write_rows(out / "index.jsonl", index)


def final(regrade, verdict_paths, out):
    data = rows(regrade)
    require_resolved(data)
    expected = {key(r) for r in data if r["reward"] == 0 and r["keep_regrade"]}
    verdicts = {}
    for path in verdict_paths:
        for v in rows(path):
            k = key(v)
            if k not in expected:
                raise ValueError(f"unexpected verdict {k}")
            if v.get("verdict") not in {"policy_error", "underspecified", "infra_or_flaky", "unclear"}:
                raise ValueError(f"invalid verdict {k}")
            if v.get("confidence") not in {"high", "medium", "low"} or not str(v.get("evidence") or "").strip():
                raise ValueError(f"missing confidence or evidence {k}")
            verdicts[k] = v
    if set(verdicts) != expected:
        raise ValueError(f"missing verdicts: {sorted(expected - set(verdicts))}")
    result = []
    for r in data:
        if r["reward"] != 0:
            continue
        v = verdicts.get(key(r))
        keep = bool(r["keep_regrade"] and v and v["verdict"] == "policy_error" and v["confidence"] in {"high", "medium"})
        result.append({**r, "review": v, "kept": keep})
    if out.exists():
        raise FileExistsError(out)
    write_rows(out, result)


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    sub = ap.add_subparsers(dest="command", required=True)
    p = sub.add_parser("dossiers")
    p.add_argument("--run", type=pathlib.Path, required=True)
    p.add_argument("--regrade", type=pathlib.Path, required=True)
    p.add_argument("--out", type=pathlib.Path, required=True)
    p = sub.add_parser("final")
    p.add_argument("--regrade", type=pathlib.Path, required=True)
    p.add_argument("--verdicts", type=pathlib.Path, nargs="+", required=True)
    p.add_argument("--out", type=pathlib.Path, required=True)
    a = ap.parse_args()
    if a.command == "dossiers":
        dossiers(a.run, a.regrade, a.out)
    else:
        final(a.regrade, a.verdicts, a.out)


if __name__ == "__main__":
    main()
