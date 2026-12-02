"""report.md of a converted version: counts, token statistics, check results, decoded excerpts of real records.

    python3 sft/ds_report.py <version dir> [--vllm-check <json>] [--chain-check <json>]

Reads report.json (written by ds_records.py), all.jsonl and a few record files; writes report.md and adds "excerpts" and
the checks to report.json. Needs only the tokenizer (no vLLM).
"""
from __future__ import annotations

import argparse
import gzip
import json
import pathlib
import sys

HERE = pathlib.Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import ds_records  # noqa: E402  (side_stats; importing it does not import vLLM)
from vllm_render import MODEL_DIR  # noqa: E402  (importing the module does not import vLLM)

IM_END_ID = 248046


def read(path):
    return [json.loads(x) for x in gzip.open(path, "rt")]


def excerpts(data: pathlib.Path, eps: list[dict], tok, src: pathlib.Path | None = None) -> dict:
    dec = lambda ids: tok.decode(ids, skip_special_tokens=False)
    out = {}
    first = read(data / "records" / eps[0]["record_file"])
    out["system_head"] = {"episode": eps[0]["record_file"], "text": dec(first[0]["prompt_ids"])[:1500]}
    k = min(3, len(first) - 2)
    boundary = len(first[k]["prompt_ids"]) + len(first[k]["completion_ids"])
    nxt = first[k + 1]["prompt_ids"]
    out["turn_boundary"] = {"episode": eps[0]["record_file"], "call": k,
                            "text": dec(nxt[boundary - 40:boundary]) + "\n=====[ end of call %d's completion; the next prompt continues ]=====\n" % k
                            + dec(nxt[boundary:boundary + 60])}
    n_empty = 0
    for e in eps[:80]:
        for r in read(data / "records" / e["record_file"]):
            c = r["completion_ids"]
            text = None
            # an empty-think turn: faithful records' completions start "\n</think>"; single-chain ones carry the flag
            # (their prompt ends "<think>\n\n</think>" and the completion starts with the token 271 = "\n\n")
            if n_empty < 3 and (r.get("empty_think_rewritten") or tok.decode(c[:3]).startswith("\n</think>")):
                key = "empty_think" if n_empty == 0 else f"empty_think_{n_empty + 1}"
                n_empty += 1
                out[key] = {"episode": e["record_file"], "call": r["call_idx"], "rewritten": bool(r.get("empty_think_rewritten")),
                            "prompt_tail_ids": r["prompt_ids"][-4:], "completion_head_ids": c[:4],
                            "prompt_tail": dec(r["prompt_ids"][-12:]), "completion": dec(c)[:500]}
                if src is not None:  # the same call in the faithful source version
                    o = next(x for x in read(src / "records" / e["record_file"]) if x["call_idx"] == r["call_idx"])
                    out[key]["original_prompt_tail_ids"] = o["prompt_ids"][-4:]
                    out[key]["original_completion_head_ids"] = o["completion_ids"][:4]
            if "parallel_tool_call" not in out:
                text = text or dec(c)
                if text.count("<tool_call>") >= 2:
                    out["parallel_tool_call"] = {"episode": e["record_file"], "call": r["call_idx"], "completion": text[-900:]}
        if n_empty >= 3 and "parallel_tool_call" in out:
            break
    last = first[-1]
    out["final_turn"] = {"episode": eps[0]["record_file"], "call": last["call_idx"], "last_ids": last["completion_ids"][-8:],
                         "text": dec(last["completion_ids"][-60:])}
    return out


def quant(xs, q):
    xs = sorted(xs)
    return xs[min(len(xs) - 1, int(q * len(xs)))] if xs else None


def stats(xs):
    return {"n": len(xs), "median": quant(xs, .5), "p90": quant(xs, .9), "p95": quant(xs, .95), "p99": quant(xs, .99),
            "max": max(xs) if xs else None, "sum": sum(xs)}


def length_tables(eps):
    """Per language and overall: max_seq_tokens (longest sequence of an episode = what must fit 262144), trunk_tokens
    (sum over the episode's chains = what the trainer processes), loss_tokens, calls."""
    out = {}
    for key in ("max_seq_tokens", "trunk_tokens", "loss_tokens", "calls"):
        out[key] = {"all": stats([e[key] for e in eps]),
                    **{l: stats([e[key] for e in eps if e["lang"] == l]) for l in sorted({e["lang"] for e in eps})}}
    return out


def md_table(rows, header):
    return "\n".join(["| " + " | ".join(header) + " |", "|" + "---|" * len(header)] + ["| " + " | ".join(str(c) for c in r) + " |" for r in rows])


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("data")
    ap.add_argument("--vllm-check")
    ap.add_argument("--chain-check")
    ap.add_argument("--quirks", help="ds_quirks.py output")
    ap.add_argument("--exclusion-check", help="ds_exclusion_check.py output")
    a = ap.parse_args()
    data = pathlib.Path(a.data)
    rep = json.loads((data / "report.json").read_text())
    eps = [json.loads(x) for x in (data / "all.jsonl").read_text().splitlines()]
    from transformers import AutoTokenizer
    tok = AutoTokenizer.from_pretrained(MODEL_DIR)
    sets = {n: [json.loads(x) for x in (data / f"{n}.jsonl").read_text().splitlines()] for n in ("all", "train", "val", "val_mini")}
    rep["sides"] = {n: ds_records.side_stats(rows) for n, rows in sets.items()}  # recomputed from the episode files
    rep["per_language"] = {l: {n: ds_records.side_stats([e for e in rows if e["lang"] == l]) for n, rows in sets.items()}
                           for l in sorted({e["lang"] for e in eps})}
    rep.pop("trunk_tokens_by_language", None)  # legacy keys of an earlier report.json (they summed chains): see "lengths"
    rep.pop("calls_per_episode", None)
    rep["lengths"] = length_tables(eps)
    src = pathlib.Path(rep["singlechain"]["source"]) if "singlechain" in rep else None
    rep["excerpts"] = excerpts(data, eps, tok, src)
    if a.vllm_check:
        rep["check_vllm_records"] = json.loads(pathlib.Path(a.vllm_check).read_text())
    if a.quirks:
        rep["quirks"] = json.loads(pathlib.Path(a.quirks).read_text())
    if a.exclusion_check:
        rep["check_exclusion"] = json.loads(pathlib.Path(a.exclusion_check).read_text())
    if a.chain_check:
        rep["check_chain"] = json.loads(pathlib.Path(a.chain_check).read_text())
    (data / "report.json").write_text(json.dumps(rep, indent=1))

    L = [f"# {data.name}", "", f"converter {rep['converter_version']}, {rep['secs']} s", "", "## Filter funnel", ""]
    for k, v in rep["stages"].items():
        L.append(f"- {k}: {json.dumps(v)}")
    L += ["", "## Sides", "", md_table([[k, v["repos"], v.get("split_units"), v["tasks"], v["episodes"], v["trunk_tokens"], v["max_seq_tokens"], v["loss_tokens"]] for k, v in rep["sides"].items()],
                                       ["side", "repos", "split units (fork networks)", "tasks", "episodes", "trunk tokens (sum over chains)", "sum of longest sequences", "loss tokens"]), "", "## Per language (repos / tasks / episodes)", ""]
    rows = []
    for l, d in rep["per_language"].items():
        rows.append([l] + [f"{d[s]['repos']} / {d[s]['tasks']} / {d[s]['episodes']}" for s in ("all", "train", "val", "val_mini")])
    L.append(md_table(rows, ["lang", "all", "train", "val", "val_mini"]))
    L += ["", "## Lengths (Qwen tokens)", "",
          "max_seq_tokens = longest sequence of an episode (last prompt + completion of its longest chain; must be <= 262144); "
          "trunk_tokens = sum over the episode's chains (what the trainer processes)", ""]
    hdr = ["lang", "n", "median", "p90", "p95", "p99", "max", "sum"]
    for key in ("max_seq_tokens", "trunk_tokens", "loss_tokens", "calls"):
        L += [f"### {key}", "", md_table([[k, v["n"], v["median"], v["p90"], v["p95"], v["p99"], v["max"], v["sum"]]
                                         for k, v in rep["lengths"][key].items()], hdr), ""]
    L += [f"Qwen / source (DeepSeek) last-prompt tokens: {json.dumps(rep['qwen_over_source_prompt_tokens'])}", "",
          f"total calls {rep['total_calls']}, empty-think turns {rep['empty_think_turns']}, parallel tool-call turns {rep['parallel_tool_call_turns']}",
          "", "## Round trip (vLLM qwen3 + qwen3_coder parsers)", "", "```", json.dumps(rep["round_trip"], indent=1), "```"]
    for key, title in (("check_vllm_records", "Checks 1 and 2: ids vs real vLLM records"), ("check_chain", "Check 4: grpo_data.load_step"),
                       ("check_exclusion", "Check 7: independent exclusion / split check (ds_exclusion_check.py)")):
        if key in rep:
            L += ["", f"## {title}", "", "```", json.dumps({k: v for k, v in rep[key].items() if k != "examples"}, indent=1), "```"]
            for e in rep[key].get("examples", [])[:16]:
                L.append(f"- {e['kind']} {e['tag']} first_diff {e['first_diff']} (len ours {e['len_ours']}, vllm {e['len_vllm']}): "
                         f"ours {e['ours']!r} | vllm {e['vllm']!r}")
    if "quirks" in rep:
        q = rep["quirks"]
        L += ["", f"## Awkward cases in the data ({q['trials']} trials; occurrences / trials with)", "",
              md_table([[k, v, q["trials_with"].get(k, 0)] for k, v in q["occurrences"].items()], ["case", "occurrences", "trials"])]
    if "singlechain" in rep:
        L += ["", "## Single-chain rewrite of empty-think turns", "", "```", json.dumps(rep["singlechain"], indent=1), "```"]
    L += ["", "## Excerpts (decoded, special tokens visible)", ""]
    for k, v in rep["excerpts"].items():
        body = "\n".join(f"{kk}: {vv}" for kk, vv in v.items() if kk not in ("text", "completion", "prompt_tail"))
        text = v.get("text") or v.get("completion")
        L += [f"### {k}", "", body, "", "```", (v.get("prompt_tail", "") + ("\n----\n" if "prompt_tail" in v else "") + (text or "")), "```", ""]
    (data / "report.md").write_text("\n".join(L))
    print("wrote", data / "report.md")


if __name__ == "__main__":
    main()
