"""Make per-source-task datasets for the CPU regrade runner.

Run inside the runner image. Each dataset contains copies so Harbor receives
ordinary task directories and the run is isolated from later edits.
"""
import argparse
import collections
import hashlib
import json
import pathlib
import re
import shutil


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("prepared", type=pathlib.Path)
    parser.add_argument("out", type=pathlib.Path)
    args = parser.parse_args()
    prepared = args.prepared.resolve(strict=True)
    mapping = [json.loads(line) for line in (prepared / "mapping.jsonl").read_text(encoding="utf-8").splitlines() if line.strip()]
    if not mapping:
        raise ValueError("empty mapping")
    groups = collections.defaultdict(list)
    names = set()
    reps = collections.defaultdict(set)
    candidates = {}
    for row in mapping:
        task, name, rep = row["candidate"]["task"], row["name"], row["rep"]
        if not re.fullmatch(r"[a-z]+-[0-9]+", task) or not re.fullmatch(re.escape(task) + r"-[0-9a-f]{20}-r[12]", name):
            raise ValueError(f"invalid task or prepared name: {task} {name}")
        identity = tuple(row["candidate"][k] for k in ("experiment", "job", "trial"))
        candidate = (row["candidate"], row["patch_sha256"])
        if identity in candidates and candidates[identity] != candidate:
            raise ValueError(f"candidate differs across repetitions: {identity}")
        candidates[identity] = candidate
        if name in names or rep not in (1, 2) or rep in reps[identity] or not name.endswith(f"-r{rep}"):
            raise ValueError(f"duplicate or invalid repetition: {name}")
        names.add(name)
        reps[identity].add(rep)
        source = prepared / "tasks" / name
        if not source.is_dir() or hashlib.sha256((source / "solution/fix.patch").read_bytes()).hexdigest() != row["patch_sha256"]:
            raise ValueError(f"missing task or changed patch: {name}")
        dockerfile = (source / "environment/Dockerfile").read_text(encoding="utf-8")
        if not re.search(rf"(?m)^FROM\s+(?:--platform=\S+\s+)?swemera-dg/{re.escape(task)}:env\s*$", dockerfile):
            raise ValueError(f"unexpected environment image: {name}")
        groups[task].append(source)
    if any(value != {1, 2} for value in reps.values()):
        raise ValueError("each candidate must have two repetitions")
    args.out.mkdir(parents=True, exist_ok=False)
    for task, sources in sorted(groups.items()):
        directory = args.out / "datasets" / task
        directory.mkdir(parents=True)
        for source in sources:
            shutil.copytree(source, directory / source.name)
    (args.out / "tasks.txt").write_text("".join(task + "\n" for task in sorted(groups)), encoding="utf-8")


if __name__ == "__main__":
    main()
