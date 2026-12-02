"""Build one local SFT optimizer phase from a converted episode manifest."""
import argparse
import json
from pathlib import Path
import random
import shutil


SUFFIX = ".jsonl.gz"


def prepare(data: Path, output: Path, batch_size: int, seed: int, adapter: Path | None) -> int:
    if (data / "INCOMPLETE").exists():
        raise ValueError("The source conversion is incomplete")
    records = (data / "records").resolve()
    rows = [json.loads(line) for line in (data / "train.jsonl").read_text(encoding="utf-8").splitlines()
            if line.strip()]
    if not rows or len({row["record_file"] for row in rows}) != len(rows):
        raise ValueError("Training manifest must contain unique records")
    random.Random(seed).shuffle(rows)
    rewards = []
    for i, row in enumerate(rows):
        relative = row["record_file"]
        source = (records / relative).resolve()
        if not relative.endswith(SUFFIX) or not source.is_relative_to(records) or not source.is_file():
            raise ValueError(f"Invalid training record {relative}")
        episode = relative.removesuffix(SUFFIX)
        rewards.append({
            "record_file": str(source),
            "id": episode,
            "group": episode,
            "reward": 1.0,
            "task": row.get("task"),
            "lang": row.get("lang"),
            "repo": row.get("repo"),
            "step": i // batch_size,
        })
    if adapter is not None and not all((adapter / name).is_file() for name in (
        "adapter_config.json", "adapter_model.safetensors",
    )):
        raise ValueError("Adapter must contain the PEFT config and weights")
    output.mkdir(parents=True, exist_ok=False)
    if adapter is not None:
        shutil.copytree(adapter, output / "adapter_in")
    (output / "rewards.jsonl").write_text(
        "".join(json.dumps(row) + "\n" for row in rewards), encoding="utf-8",
    )
    return rewards[-1]["step"] + 1


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--batch-size", type=int, default=16)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--adapter-in", type=Path)
    args = parser.parse_args()
    if args.batch_size < 1:
        parser.error("--batch-size must be positive")
    steps = prepare(args.data, args.out, args.batch_size, args.seed, args.adapter_in)
    print(f"Prepared {steps} optimizer steps in {args.out}")


if __name__ == "__main__":
    main()
