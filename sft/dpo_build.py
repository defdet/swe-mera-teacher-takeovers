"""Build DPO records from completed regrades and reviewed labels.

Run in the existing trainer image on CPU. Inputs are the frozen selection,
regrade, verdicts, and the SFT data version used for the split. This does not
run regrades or reviews. Output is a new directory; failed builds are left for
diagnosis and must not be used for training.
"""
from __future__ import annotations

import argparse
import collections
import concurrent.futures
import hashlib
import json
import multiprocessing as mp
import os
import pathlib

import dpo_select
import ds_identity
import ds_records
import ds_singlechain
import ds_split


def read(path):
    return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line.strip()]


def key(row):
    return tuple(row[k] for k in ("experiment", "job", "trial"))


def indexed(rows, name):
    result = {key(row): row for row in rows}
    if len(result) != len(rows):
        raise ValueError(f"duplicate {name} trial")
    return result


def write_rows(path, rows):
    path.write_text("".join(json.dumps(row, ensure_ascii=False) + "\n" for row in rows), encoding="utf-8")


def load_sft_lineage(w, sft):
    info = json.loads((sft / "convert.json").read_text(encoding="utf-8"))
    if info.get("singlechain") is not True or not isinstance(info.get("source"), str):
        raise ValueError("SFT version must be a singlechain-derived dataset with a source")
    source = (w / info["source"]).resolve()
    report = json.loads((sft / "report.json").read_text(encoding="utf-8"))
    if report.get("converter_version") != ds_records.CONVERTER_VERSION:
        raise ValueError("SFT report converter version mismatch")
    single = report.get("singlechain") or {}
    if pathlib.Path(single.get("source", "")).resolve() != source:
        raise ValueError("SFT report source differs from convert.json")
    prev = ds_records.load_previous(source)
    # singlechain preserves the source trial diagnostics verbatim.
    if (sft / "trials.jsonl").read_bytes() != (source / "trials.jsonl").read_bytes():
        raise ValueError("SFT trial diagnostics differ from source")
    return prev, single


def check_record(path, meta):
    # Check the same trunk construction and completion positions used by the trainer.
    import sys
    sys.path.insert(0, str(pathlib.Path(__file__).resolve().parent.parent / "grpo"))
    import grpo_data
    calls, info = grpo_data.load_episode(str(path), None)
    if info["check_failed"] or info["failed_calls"] or info["requeue_dropped"]:
        raise ValueError(f"trainer cannot load {path}: {info}")
    trunks = [grpo_data.build_trunk(ch) for ch in grpo_data.chains(calls)]
    actual = (sum(len(t["tgt"]) for t in trunks), sum(t["N"] for t in trunks),
              max(t["N"] for t in trunks), len(calls))
    expected = tuple(meta[k] for k in ("loss_tokens", "trunk_tokens", "max_seq_tokens", "calls"))
    if actual != expected:
        raise ValueError(f"trainer statistics mismatch for {path}: {actual} != {expected}")


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--workdir", type=pathlib.Path, default=pathlib.Path("."))
    ap.add_argument("--run", type=pathlib.Path, required=True)
    ap.add_argument("--regrade", type=pathlib.Path, required=True)
    ap.add_argument("--verdicts", type=pathlib.Path, required=True, help="final.jsonl from dpo_verify.py")
    ap.add_argument("--sft", type=pathlib.Path, required=True, help="SFT data version")
    ap.add_argument("--out", type=pathlib.Path, required=True)
    ap.add_argument("--identity", default=ds_identity.IDENTITY_FILE)
    ap.add_argument("--workers", type=int, default=12)
    a = ap.parse_args()
    if a.workers < 1:
        ap.error("--workers must be positive")
    w = a.workdir.resolve()
    run, sft, out = (w / p for p in (a.run, a.sft, a.out))
    ident = ds_identity.IdentityMap.load(w / a.identity)
    selected, _, _, funnel = dpo_select.select(read(run / "manifest.jsonl"), ds_split.load_repo_map(w),
                                                ds_records.grpo_roles(w), ds_identity.ExclusionIndex(w, ident))
    candidates = indexed(selected, "candidate")
    grades = indexed(read(a.regrade), "regrade")
    verdicts = indexed(read(a.verdicts), "verdict")
    if set(grades) != set(candidates):
        raise ValueError("regrade does not exactly cover the current selected candidates")
    rejects = {k for k, r in candidates.items() if r["reward"] == 0}
    if set(verdicts) != rejects:
        raise ValueError("final verdicts do not exactly cover rejected candidates")
    for k, c in candidates.items():
        g = grades[k]
        if any(g.get(x) != c.get(x) for x in ("task", "reward", "repo", "lang")):
            raise ValueError(f"regrade differs from selection: {k}")
        if g.get("regrade_status") == "unresolved" or g.get("stable") is None or g.get("task_stable") is None:
            raise ValueError(f"unresolved regrade: {k}")
        if k in rejects:
            v = verdicts[k]
            if any(v.get(x) != g.get(x) for x in ("task", "reward", "stable", "task_stable", "keep_regrade", "grades")):
                raise ValueError(f"verdict differs from regrade: {k}")
            review = v.get("review") or {}
            expected = bool(g["keep_regrade"] and review.get("verdict") == "policy_error" and
                            review.get("confidence") in {"high", "medium"} and review.get("evidence"))
            if v.get("kept") is not expected:
                raise ValueError(f"invalid final verdict: {k}")
    prev, lineage = load_sft_lineage(w, sft)
    sft_all = read(sft / "all.jsonl")
    sft_by_record = {x["record_file"]: x for x in sft_all}
    if len(sft_by_record) != len(sft_all):
        raise ValueError("duplicate SFT records")
    split = json.loads((sft / "split.json").read_text(encoding="utf-8"))
    if split.get("identity", {}).get("sha256") != hashlib.sha256((w / a.identity).read_bytes()).hexdigest():
        raise ValueError("SFT split identity map differs from the current selection identity map")
    val_units = set(split["val_units"])
    eligible = [r for k, r in candidates.items() if grades[k]["keep_regrade"] and
                (r["reward"] == 1 or verdicts[k]["kept"])]
    by_task = collections.defaultdict(list)
    for row in eligible:
        by_task[row["task"]].append(row)
    eligible = [r for rows in by_task.values() if {r["reward"] for r in rows} == {0, 1} for r in rows]
    out.mkdir(parents=True, exist_ok=False)
    (out / "INCOMPLETE").write_text("Build in progress or failed; do not train.\n", encoding="utf-8")
    # Chosen records must be present in the pinned SFT version, including its conversion checks.
    chosen, todo, converted = [], [], []
    for row in eligible:
        if row["reward"] == 1:
            old = prev.get(key(row))
            if old is None or old["status"] != "ok":
                continue  # same conversion drops as SFT
            if old["record_file"] not in sft_by_record:
                if old["record_file"] in {d["record_file"] for d in lineage["dropped"]}:
                    continue
                raise ValueError(f"SFT trial missing from all.jsonl: {key(row)}")
            chosen.append((row, sft_by_record[old["record_file"]]))
        else:
            todo.append({"exp_dir": str(run / "experiments" / row["experiment"]), "experiment": row["experiment"],
                         "job": row["job"], "trial": row["trial"], "out_dir": str(out / "raw")})
    names = [f'{r["job"]}/{r["trial"]}.jsonl.gz' for r in eligible]
    if len(names) != len(set(names)):
        raise ValueError("record path collision across candidates")
    if todo:
        ds_records.make_renderer()
        groups = collections.defaultdict(list)
        for t in todo:
            groups[t["exp_dir"]].append(t)
        with concurrent.futures.ProcessPoolExecutor(max_workers=a.workers, mp_context=mp.get_context("fork"),
                                                    initializer=ds_records.worker_init) as pool:
            futures = [pool.submit(ds_records._convert_group, group) for group in groups.values()]
            for future in concurrent.futures.as_completed(futures):
                converted.extend(future.result())
    if set(indexed(converted, "converted")) != {key(t) for t in todo}:
        raise ValueError("conversion did not return exactly the requested trials")
    errors = [r for r in converted if r["status"] == "error"]
    if errors:
        write_rows(out / "conversion_errors.jsonl", errors)
        raise ValueError(f"{len(errors)} converter errors; see conversion_errors.jsonl")
    ds_records.apply_round_trip_policy(out / "raw", converted)
    write_rows(out / "raw_conversion.jsonl", converted)
    canonical_drops, rewritten_turns, rewritten_episodes = [], 0, 0
    if any(x["status"] == "ok" for x in converted):
        from transformers import AutoTokenizer
        os.environ["TOKENIZERS_PARALLELISM"] = "false"
        ds_singlechain._TOK = AutoTokenizer.from_pretrained(ds_singlechain.MODEL_DIR)
        tok = ds_singlechain._TOK
        if tok.convert_tokens_to_ids("<|im_start|>") != ds_singlechain.IM_START or tok.convert_tokens_to_ids("</think>") != ds_singlechain.THINK_CLOSE:
            raise ValueError("unexpected tokenizer special token IDs")
        with concurrent.futures.ProcessPoolExecutor(max_workers=a.workers, mp_context=mp.get_context("fork")) as pool:
            jobs = [(out / "raw", out, x) for x in converted if x["status"] == "ok"]
            results = list(pool.map(ds_singlechain.convert_one, jobs, chunksize=4))
        converted_by_record = {x["record_file"]: x for x in converted if x["status"] == "ok"}
        for result in results:
            rewritten_turns += result.get("rewritten", 0)
            rewritten_episodes += int(result.get("rewritten", 0) > 0)
            ep = converted_by_record[result["ep"]["record_file"]]
            if result["status"] == "dropped":
                canonical_drops.append({"record_file": ep["record_file"], "reason": result["reason"]})
                ep.update(status="dropped", reason="singlechain", detail=result["reason"])
            else:
                ep.update(result["ep"])
    write_rows(out / "singlechain_drops.jsonl", canonical_drops)
    eligible_by_key = indexed(eligible, "eligible")
    records = [(r, old) for r, old in chosen] + [(eligible_by_key[key(x)], x) for x in converted if x["status"] == "ok"]
    by_task = collections.defaultdict(list)
    for r, x in records:
        by_task[r["task"]].append((r, x))
    episodes, tasks = [], []
    for task, group in sorted(by_task.items()):
        if {r["reward"] for r, _ in group} != {0, 1}:
            for r, x in group:
                if r["reward"] == 0:
                    (out / "records" / x["record_file"]).unlink()
            continue
        chosen_meta = [sft_by_record[x["record_file"]] for r, x in group if r["reward"] == 1]
        units = {x["split_key"] for x in chosen_meta}
        if len(units) != 1 or any(x["repo"] != group[0][0]["repo"] for x in chosen_meta):
            raise ValueError(f"inconsistent SFT split or repo for {task}")
        unit = next(iter(units))
        for r, x in group:
            dest = out / "records" / x["record_file"]
            if r["reward"] == 1:
                dest.parent.mkdir(parents=True, exist_ok=True)
                os.link(sft / "records" / x["record_file"], dest)
            check_record(dest, x)
            episodes.append(dict(record_file=str(dest.resolve()), task=task, group=task, reward=r["reward"],
                                 role="chosen" if r["reward"] == 1 else "rejected", lang=r["lang"], repo=r["repo"],
                                 split_key=unit, loss_tokens=x["loss_tokens"], trunk_tokens=x["trunk_tokens"],
                                 max_seq_tokens=x["max_seq_tokens"], calls=x["calls"], verify=list(key(r))))
        k = sum(r["reward"] == 1 for r, _ in group)
        m = len(group) - k
        tasks.append(dict(task=task, chosen=k, rejected=m, pairs=k * m, split="val" if unit in val_units else "train"))
    train = [e for e in episodes if e["split_key"] not in val_units]
    val = [e for e in episodes if e["split_key"] in val_units]
    if not train or not val:
        raise ValueError("DPO requires nonempty train and val task groups")
    mini = read(sft / "val_mini.jsonl")
    if not mini or any(x["split_key"] not in val_units for x in mini):
        raise ValueError("invalid SFT val_mini split")
    mini = [{**x, "record_file": str((sft / "records" / x["record_file"]).resolve())} for x in mini]
    if any(not pathlib.Path(x["record_file"]).is_file() for x in mini):
        raise ValueError("missing SFT val_mini record")
    for name, data in (("all", episodes), ("train", train), ("val", val), ("val_mini", mini), ("tasks", tasks)):
        write_rows(out / (name + ".jsonl"), data)
    write_rows(out / "conversion.jsonl", converted)
    (out / "split.json").write_text(json.dumps(split, indent=1), encoding="utf-8")
    report = dict(selection=funnel, eligible=len(eligible), chosen_sft_ok=len(chosen),
                  rejected_conversion=dict(collections.Counter(x["status"] for x in converted)),
                  rejected_singlechain_drops=len(canonical_drops), rejected_rewritten_episodes=rewritten_episodes,
                  rejected_rewritten_turns=rewritten_turns,
                  tasks=len(tasks), pairs=sum(x["pairs"] for x in tasks), train=len(train), val=len(val),
                  sft_val_mini=len(mini), sft=str(sft), run=str(run))
    (out / "report.json").write_text(json.dumps(report, indent=1), encoding="utf-8")
    (out / "INCOMPLETE").unlink()
    print(json.dumps(report, indent=1))


if __name__ == "__main__":
    main()
