"""Generate assistant-token targets from real training prefixes with the frozen policy."""
import argparse
import ast
from collections import Counter, defaultdict
import concurrent.futures
import gzip
import hashlib
from itertools import islice
import json
from pathlib import Path
from urllib.request import Request, urlopen


def system_prompt(path):
    tree = ast.parse(path.read_text(encoding="utf-8"))
    prompt = next(ast.literal_eval(node.value) for node in tree.body if isinstance(node, ast.Assign)
                  and any(isinstance(t, ast.Name) and t.id == "SYSTEM_PROMPT" for t in node.targets))
    if hashlib.sha256(prompt.encode()).hexdigest() != "67ace3c48eb6d4f8dca865ed980b8e8c5fef58a26c991ace0574abdf4e553b8e":
        raise ValueError("Training prompt does not match the approved ODS prompt")
    return prompt.strip()


def replace_system(tokens, tokenizer, prompt):
    start, end = "<|im_start|>system\n", "<|im_end|>"
    end_idx = tokens.index(tokenizer.convert_tokens_to_ids(end))
    system_ids = tokens[:end_idx + 1]
    block = tokenizer.decode(system_ids, clean_up_tokenization_spaces=False)
    separator = "</IMPORTANT>\n\n"
    if (not block.startswith(start) or block.count(separator) != 1 or not block.endswith(end)
            or tokenizer.encode(block, add_special_tokens=False) != system_ids):
        raise ValueError("Unrecognized system and tool header in training record")
    header = block.split(separator, 1)[0]
    return tokenizer.encode(header + separator + prompt + end, add_special_tokens=False) + tokens[end_idx + 1:]


def candidates(data, tokenizer, prompt, max_prompt):
    rows = [json.loads(line) for line in (data / "train.jsonl").read_text().splitlines()]
    for row in sorted(rows, key=lambda x: (x["trunk_tokens"], x["task"], x["record_file"])):
        if row["reward"] != 1:
            continue
        with gzip.open(data / "records" / row["record_file"], "rt", encoding="utf-8") as record:
            for turn, line in enumerate(islice(record, 2)):
                tokens = json.loads(line)["prompt_ids"]
                if len(tokens) > max_prompt:
                    continue
                tokens = replace_system(tokens, tokenizer, prompt)
                if len(tokens) <= max_prompt:
                    yield row, turn, tokens


def pilot_spans(inputs, episodes):
    selected, seen = [], set()
    for row, turn, tokens in inputs:
        if row["task"] in seen or row["split_key"] in seen or (len(selected) < 2 and turn != len(selected)):
            continue
        selected.append(("train", (row, turn, tokens)))
        seen.update((row["task"], row["split_key"]))
        if len(selected) == episodes:
            return selected
    raise ValueError("Insufficient distinct training prefixes for the pilot")


def balanced_spans(inputs):
    per_language = defaultdict(lambda: defaultdict(dict))
    for row, turn, tokens in inputs:
        per_language[row["lang"]][row["task"]].setdefault(turn, (row, turn, tokens))
    pool = {}
    for lang, by_task in per_language.items():
        ordered = sorted(by_task, key=lambda task: hashlib.sha256(task.encode()).digest())
        pool[lang] = [by_task[task].get(i % 2) or next(iter(by_task[task].values()))
                      for i, task in enumerate(ordered)]
    val, reserved = [], set()
    for lang, rows in sorted(pool.items()):
        counts = Counter(row["split_key"] for row, _, _ in rows)
        eligible = [item for item in rows if item[0]["split_key"] not in reserved]
        if eligible:
            sample = min(eligible, key=lambda item: counts[item[0]["split_key"]])
            reserved.add(sample[0]["split_key"])
            val.append(("val", sample))
    train = []
    for _, rows in sorted(pool.items()):
        chosen = [item for item in rows if item[0]["split_key"] not in reserved][:4]
        train.extend(("train", item) for item in chosen)
    if not train or not val:
        raise ValueError("Insufficient repository-disjoint training or validation spans")
    return train + val


def generate(split, span, endpoint, max_new_tokens, eos):
    row, turn, tokens = span
    seed = int(hashlib.sha256(f"{row['record_file']}:{turn}".encode()).hexdigest()[:8], 16)
    body = dict(model="policy", prompt=tokens, add_special_tokens=False,
                temperature=1.0, top_k=20, top_p=0.95, seed=seed, return_token_ids=True,
                max_tokens=max_new_tokens, stop_token_ids=eos)
    req = Request(f"{endpoint}/v1/completions", data=json.dumps(body).encode(),
                  headers={"Content-Type": "application/json"})
    with urlopen(req, timeout=360) as response:
        reply = json.load(response)
    choice, = reply["choices"]
    output = choice["token_ids"]
    if (reply["model"] != "policy" or choice["prompt_token_ids"] != tokens
            or not 4 <= len(output) <= max_new_tokens):
        raise ValueError(f"Unexpected response identity or token boundaries for {row['task']}")
    return dict(id=f"{row['task']}-turn{turn}", split=split, record_file=row["record_file"], lang=row["lang"],
                split_key=row["split_key"], turn=turn, finish_reason=choice["finish_reason"], seed=seed,
                input_ids=tokens + output, loss_start=len(tokens))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("data", "base", "harness", "output"):
        parser.add_argument("--" + name, type=Path, required=True)
    parser.add_argument("--endpoint", default="http://127.0.0.1:19375")
    parser.add_argument("--episodes", type=int, default=2)
    parser.add_argument("--balanced", action="store_true", help="up to four training and one validation task per language")
    parser.add_argument("--max-prompt", type=int, default=4096)
    parser.add_argument("--max-new-tokens", type=int, default=128)
    args = parser.parse_args()

    from transformers import AutoTokenizer

    tokenizer = AutoTokenizer.from_pretrained(args.base, local_files_only=True)
    prompt = system_prompt(args.harness)
    eos = json.loads((args.base / "generation_config.json").read_text())["eos_token_id"]
    inputs = candidates(args.data, tokenizer, prompt, args.max_prompt)
    selected = balanced_spans(inputs) if args.balanced else pilot_spans(inputs, args.episodes)
    print(json.dumps({"split_counts": dict(Counter(f"{split}/{row['lang']}" for split, (row, _, _) in selected)),
                      "longest_prefix": max(len(span[2]) for _, span in selected)}), flush=True)
    if args.output.exists():
        raise FileExistsError(args.output)
    pending = args.output.with_suffix(".pending")
    with (concurrent.futures.ThreadPoolExecutor(max_workers=4) as workers,
          pending.open("x", encoding="utf-8", newline="\n") as stream):
        futures = [workers.submit(generate, split, span, args.endpoint, args.max_new_tokens, eos)
                   for split, span in selected]
        for job in futures:
            result = job.result()
            stream.write(json.dumps(result, separators=(",", ":")) + "\n")
            stream.flush()
            print(json.dumps({k: v for k, v in result.items() if k != "input_ids"}
                             | {"tokens": len(result["input_ids"])}), flush=True)
    pending.rename(args.output)


if __name__ == "__main__":
    main()
