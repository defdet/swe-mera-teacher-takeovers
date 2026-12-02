"""Compare one scored result per task from two held-out run directories."""
import argparse
import json
from pathlib import Path


def scored(run: Path) -> tuple[set[str], dict[str, int]]:
    tasks = set(json.loads((run / "config.json").read_text(encoding="utf-8"))["tasks"])
    scores = {}
    for task in tasks:
        path = run / "state" / f"{task}.json"
        if not path.is_file():
            continue
        result = json.loads(path.read_text(encoding="utf-8"))
        if result["task"] != task:
            raise ValueError(f"Task mismatch in {path}")
        if result["status"] == "scored":
            reward = result["reward"]
            if type(reward) not in (int, float) or reward not in (0, 1):
                raise ValueError(f"Invalid reward in {path}")
            scores[task] = int(reward)
    return tasks, scores


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("baseline", type=Path)
    parser.add_argument("candidate", type=Path)
    args = parser.parse_args()
    baseline_tasks, baseline = scored(args.baseline)
    candidate_tasks, candidate = scored(args.candidate)
    if baseline_tasks != candidate_tasks:
        parser.error("the runs must use the same planned cohort")
    paired = sorted(baseline.keys() & candidate.keys())
    print(json.dumps({
        "planned": len(baseline_tasks),
        "paired": len(paired),
        "baseline_solved": sum(baseline[task] for task in paired),
        "candidate_solved": sum(candidate[task] for task in paired),
        "gained": [task for task in paired if candidate[task] > baseline[task]],
        "lost": [task for task in paired if candidate[task] < baseline[task]],
        "baseline_unscored": sorted(baseline_tasks - baseline.keys()),
        "candidate_unscored": sorted(candidate_tasks - candidate.keys()),
    }, indent=2))


if __name__ == "__main__":
    main()
