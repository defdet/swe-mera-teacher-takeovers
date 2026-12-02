r"""Single-chain version of a converted version: every empty-think turn is rewritten to the canonical token split.

    python3 sft/ds_singlechain.py --src sft/data/<version> --out sft/data/<version2> [--workers 12]

The problem (sft/DATA.md, "Empty-think turns"): a turn with empty thinking is generated after the generation prompt
"<think>\n" as "\n</think>\n\n...", i.e.

    prompt     [..., 248068, 198]                 <think> \n
    completion [198, 248069, 271, ...]            \n </think> \n\n ...

but when the next request carries the turn back, the template writes "<think>\n\n</think>\n\n..." and the tokenizer merges the
two newlines into ONE token:

    next prompt [..., 248068, 271, 248069, 271, ...]

The last prompt token of the call (198) is gone from the next prompt, so grpo_data.chains starts a new chain, i.e. a new trunk
with the whole history in front of it, after every such turn (2.04x the tokens of a single chain on ds-full1-20261110a).

The fix (user decision 2026-11-10): rewrite the call's record to the split the next prompt already contains,

    prompt'     = prompt[:-1] + [271, 248069]     (<think> \n\n </think>, now part of the context)
    completion' = completion[2:]                  (starts with 271 = "\n\n", unchanged through <|im_end|>)

so only the two tokens "\n" "</think>" lose their loss; the content and the tool calls of the turn keep theirs. Nothing is
guessed: every rewritten call is verified (a) against the next call's prompt token for token, (b) by an independent
tokenizer round trip of the turn (decode the original ids, encode again, compare with the rewritten ones); a trial in which
any call does not fit exactly, or that is not one chain afterwards, is dropped and counted. Trials without an empty-think
turn are hard-linked unchanged. Split, val sets and episode order are those of the source.
"""
from __future__ import annotations

import argparse
import collections
import gzip
import json
import multiprocessing as mp
import os
import pathlib
import sys

HERE = pathlib.Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import ds_core  # noqa: E402
import ds_records  # noqa: E402  (chain_structure, chain_break_causes, side statistics)
from vllm_render import MODEL_DIR  # noqa: E402  (importing it does not import vLLM)

NEWLINE, DOUBLE_NEWLINE, THINK_CLOSE, IM_START = 198, 271, 248069, 248045
_TOK = None


class Unfit(Exception):
    pass


def is_empty_think(rec: dict) -> bool:
    """The completion starts "\\n</think>": the model emitted no thinking."""
    return rec["completion_ids"][:2] == [NEWLINE, THINK_CLOSE]


def rewrite_call(rec: dict, next_prompt: list[int] | None) -> dict:
    """-> the rewritten record; raises Unfit unless it is exactly the canonical split."""
    P, C = rec["prompt_ids"], rec["completion_ids"]
    if P[-2:] != [248068, NEWLINE] or len(C) < 3 or C[2] != DOUBLE_NEWLINE:
        raise Unfit(f"call {rec['call_idx']}: unexpected token pattern prompt tail {P[-2:]} completion head {C[:4]}")
    P2, C2 = P[:-1] + [DOUBLE_NEWLINE, THINK_CLOSE], C[2:]
    # (a) the next prompt (the template's canonical render of this turn) holds exactly prompt' + completion'
    if next_prompt is not None and next_prompt[:len(P2) + len(C2)] != P2 + C2:
        raise Unfit(f"call {rec['call_idx']}: rewritten prompt+completion is not a prefix of the next prompt")
    # (b) independent of the log: the turn's own text tokenizes (canonically) to the rewritten ids
    s = len(P) - 1 - P[::-1].index(IM_START)  # start of this assistant turn (<|im_start|>)
    text = _TOK.decode(P[s:] + C, skip_special_tokens=False)
    if _TOK.encode(text, add_special_tokens=False) != P2[s:] + C2:
        raise Unfit(f"call {rec['call_idx']}: tokenizer round trip of the turn differs from the rewritten ids")
    return {**rec, "prompt_ids": P2, "completion_ids": C2, "empty_think_rewritten": True}


def convert_one(job):
    src, out, ep = job
    path = src / "records" / ep["record_file"]
    recs = [json.loads(x) for x in gzip.open(path, "rt")]
    dst = out / "records" / ep["record_file"]
    if not any(is_empty_think(r) for r in recs):
        dst.parent.mkdir(parents=True, exist_ok=True)
        os.link(path, dst)
        return {"status": "ok", "ep": {**ep, "chains": 1, "max_seq_tokens": ep["trunk_tokens"]}, "rewritten": 0, "loss_before": ep["loss_tokens"],
                "tokens_before": ep["trunk_tokens"], "trunk_before": ep["trunk_tokens"], "pattern": {}}
    new, n = [], 0
    try:
        for i, r in enumerate(recs):
            if is_empty_think(r):
                new.append(rewrite_call(r, recs[i + 1]["prompt_ids"] if i + 1 < len(recs) else None))
                n += 1
            else:
                new.append(r)
        if len(ds_records.chain_structure(new)) != 1 or ds_records.chain_break_causes(new):
            raise Unfit("not a single chain after the rewrite")
    except Unfit as e:
        return {"status": "dropped", "reason": str(e)[:300], "ep": ep}
    dst.parent.mkdir(parents=True, exist_ok=True)
    ds_core.write_records_gz(dst, new)
    last = new[-1]
    loss = sum(len(r["completion_ids"]) for r in new)
    assert loss == ep["loss_tokens"] - 2 * n, (ep["record_file"], loss, ep["loss_tokens"], n)  # exactly two tokens per turn
    trunk = len(last["prompt_ids"]) + len(last["completion_ids"])
    return {"status": "ok", "rewritten": n, "loss_before": ep["loss_tokens"], "trunk_before": ep["trunk_tokens"],
            "tokens_before": ep["max_seq_tokens"],
            "ep": {**ep, "loss_tokens": loss, "trunk_tokens": trunk, "max_seq_tokens": trunk, "chains": 1}}


def main():
    global _TOK
    ap = argparse.ArgumentParser()
    ap.add_argument("--src", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--workers", type=int, default=12)
    a = ap.parse_args()
    src, out = pathlib.Path(a.src), pathlib.Path(a.out)
    out.mkdir(parents=True)
    os.environ["TOKENIZERS_PARALLELISM"] = "false"
    from transformers import AutoTokenizer
    _TOK = AutoTokenizer.from_pretrained(MODEL_DIR)
    assert _TOK.convert_tokens_to_ids("<|im_start|>") == IM_START and _TOK.convert_tokens_to_ids("</think>") == THINK_CLOSE
    eps = [json.loads(x) for x in (src / "all.jsonl").read_text().splitlines()]
    from concurrent.futures import ProcessPoolExecutor
    with ProcessPoolExecutor(max_workers=a.workers, mp_context=mp.get_context("fork")) as pool:  # a dead worker raises, no hang
        res = list(pool.map(convert_one, [(src, out, e) for e in eps], chunksize=4))
    assert len(res) == len(eps), (len(res), len(eps))
    new = {r["ep"]["record_file"]: r["ep"] for r in res if r["status"] == "ok"}
    dropped = [{"record_file": r["ep"]["record_file"], "reason": r["reason"]} for r in res if r["status"] == "dropped"]
    for name in ("all", "train", "val", "val_mini"):
        rows = [new[e["record_file"]] for e in (json.loads(x) for x in (src / f"{name}.jsonl").read_text().splitlines()) if e["record_file"] in new]
        (out / f"{name}.jsonl").write_text("".join(json.dumps(r) + "\n" for r in rows))
    (out / "split.json").write_text((src / "split.json").read_text())
    for name in ("exclusions.jsonl", "exclusion_registry.json", "trials.jsonl"):  # per-trial / registry-wide diagnostics of the source
        if (src / name).exists():
            os.link(src / name, out / name)
    ok = [r for r in res if r["status"] == "ok"]
    info = {"source": str(src), "episodes_in": len(eps), "episodes_out": len(new), "dropped": dropped,
            "episodes_with_rewrite": sum(1 for r in ok if r["rewritten"]), "rewritten_turns": sum(r["rewritten"] for r in ok),
            "loss_tokens_before": sum(r["loss_before"] for r in ok), "loss_tokens_after": sum(e["loss_tokens"] for e in new.values()),
            "trunk_tokens_sum_before": sum(r["trunk_before"] for r in ok), "trunk_tokens_after": sum(e["trunk_tokens"] for e in new.values()),
            "max_seq_tokens_before": sum(r["tokens_before"] for r in ok)}
    rep = json.loads((src / "report.json").read_text())
    eps_out = [new[e["record_file"]] for e in (json.loads(x) for x in (out / "all.jsonl").read_text().splitlines())]
    sets = {n: [json.loads(x) for x in (out / f"{n}.jsonl").read_text().splitlines()] for n in ("all", "train", "val", "val_mini")}
    rep["sides"] = {n: ds_records.side_stats(rows) for n, rows in sets.items()}
    rep["per_language"] = {l: {n: ds_records.side_stats([e for e in rows if e["lang"] == l]) for n, rows in sets.items()}
                           for l in sorted({e["lang"] for e in eps_out})}
    rep["singlechain"] = info
    rep["total_calls"] = sum(e["calls"] for e in eps_out)
    (out / "report.json").write_text(json.dumps(rep, indent=1))
    (out / "convert.json").write_text(json.dumps({"source": a.src, "singlechain": True}, indent=1))
    print(json.dumps(info, indent=1))


if __name__ == "__main__":
    main()
