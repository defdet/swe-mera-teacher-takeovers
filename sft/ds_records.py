"""Convert logged agent trials (DeepSeek teacher, proxy logs in OpenAI chat format) into Qwen3.8-27B token-id records
for the SFT trainer (grpo/grpo_data recorder format), filter them, split them by repo.

    python3 sft/ds_records.py --run distill/full1-20261107 --out sft/data/<version> [--workers 12] [--limit N]

Run it in the grpo-trainer image on CPU (see sft/DATA.md). Everything vLLM-specific goes through sft/vllm_render.py
(vLLM 0.31's own request preprocessing); the per-call logic is in sft/ds_core.py, the split in sft/ds_split.py.

Output <out>/: records/<job>/<trial>.jsonl.gz, trials.jsonl (every manifest-selected trial with its fate), all.jsonl,
train.jsonl, val.jsonl, val_mini.jsonl, split.json, report.json (+ report.md written by ds_report.py).
"""
from __future__ import annotations

import argparse
import collections
import gzip
import hashlib
import json
import multiprocessing as mp
import os
import threading
import pathlib
import re
import sys
import time

HERE = pathlib.Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
sys.path.insert(0, str(HERE.parent / "grpo"))

import ds_core  # noqa: E402
import ds_identity  # noqa: E402
import ds_split  # noqa: E402
from ds_core import Dropped  # noqa: E402

CONVERTER_VERSION = "ds_records-2"  # 2: round trip on decode(completion_ids), vLLM refusals only as drops, identity-based exclusion + split
MAX_SEQ = 262144  # max_position_embeddings of Qwen3.8-27B and our serving --max-model-len
CONTROL_IDS = {248044, 248045, 248046}  # <|endoftext|> (eos), <|im_start|>, <|im_end|> (eos); asserted against the tokenizer
SAMPLING = {"temperature": 1.0, "top_p": 1.0, "top_k": 0}
# The per-record `checks` are constant True BY DESIGN: the recorder format of grpo/records.py has them (the GRPO loop uses them to
# skip a call whose usage counters disagree with its ids); a converted teacher call has no sampler and no usage to disagree with.
# The SFT loss (grpo_step.py --loss-mode sft) reads neither `checks` nor `sampling` nor logprobs. The real checks are in ds_checks.py.
CHECKS = {"ids_present": True, "n_completion_ids_eq_usage": True, "n_logprobs_eq_ids": True, "n_prompt_ids_eq_usage": True}

# Loop flag (documented in DATA.md): a trial is dropped when the model ...
LOOP_IDENTICAL_CALLS = 6      # ... issued this many identical consecutive tool calls (same name + arguments), over all steps
LOOP_TAIL_UNIT_MAX = 40       # ... or a reasoning/content text ends with a short unit (1..40 chars) repeated
LOOP_TAIL_MIN_REPEATS = 30    # ... at least 30 times
LOOP_TAIL_MIN_CHARS = 120     # ... covering at least 120 chars (and the unit is not blank)
_TAIL_RE = re.compile(r"(.{1,%d}?)\1{%d,}\Z" % (LOOP_TAIL_UNIT_MAX, LOOP_TAIL_MIN_REPEATS - 1), re.S)


def loop_flag(messages: list[dict]) -> str | None:
    """-> a reason string if the final conversation (all assistant turns) looks like a degenerate loop, else None."""
    run, last, longest = 0, None, 0
    for m in messages:
        if m.get("role") != "assistant":
            continue
        for key in ("reasoning", "content"):
            tail = (m.get(key) or "")[-600:].rstrip("\n")
            hit = _TAIL_RE.search(tail)
            if hit and hit.group(1).strip() and len(hit.group(0)) >= LOOP_TAIL_MIN_CHARS:
                return f"repeated tail in {key}: {hit.group(1)[:40]!r} x{len(hit.group(0)) // len(hit.group(1))}"
        sig = json.dumps([(c["function"]["name"], c["function"]["arguments"]) for c in m.get("tool_calls") or []])
        if m.get("tool_calls") and sig == last:
            run += 1
        else:
            run = 1 if m.get("tool_calls") else 0
        last = sig if m.get("tool_calls") else None
        longest = max(longest, run)
        if run >= LOOP_IDENTICAL_CALLS:
            return f"{run} identical consecutive tool calls"
    return None


# ---------------------------------------------------------------------------------------------------------------------
# round trip: completion text -> vLLM parsers -> the answer we logged
# ---------------------------------------------------------------------------------------------------------------------

def _norm_args(arguments) -> object:
    try:
        return json.loads(arguments) if isinstance(arguments, str) else arguments
    except ValueError:
        return arguments


def round_trip(renderer, request: dict, text: str, assistant: dict, ids: list[int]) -> tuple[list[str], dict]:
    """The check is on the IDS, because the ids are what is trained: decode(completion_ids) is parsed with the server's qwen3
    reasoning parser and qwen3_coder tool parser and must give back the reasoning, content and tool calls we logged (up to the
    template's trim). The tokenizer has an NFC normalizer, so a non-NFC teacher string comes back normalized from the ids and
    fails here, where a check on the text alone would pass.
    -> (mismatch kinds, {kind: [expected, recovered]} short reprs of the first mismatch). Kinds: ids_text (decode(ids) is not the
    rendered text), ids_end (decode(ids) does not end with <|im_end|>), reasoning, content, tool_count, tool_name, tool_args,
    parser_exception:<Type>."""
    bad, detail = [], {}

    def note(kind, want, got):
        bad.append(kind)
        detail.setdefault(kind, [repr(want)[:200], repr(got)[:200]])

    decoded = renderer.tokenizer.decode(ids, skip_special_tokens=False, clean_up_tokenization_spaces=False)
    if decoded != text:
        i = next((i for i in range(min(len(decoded), len(text))) if decoded[i] != text[i]), min(len(decoded), len(text)))
        note("ids_text", text[max(0, i - 20):i + 20], decoded[max(0, i - 20):i + 20])
    if not decoded.endswith(ds_core.IM_END):
        note("ids_end", decoded[-40:], ds_core.IM_END)
        return bad, detail
    body = decoded[:-len(ds_core.IM_END)]
    try:
        reasoning, content, calls = renderer.parse(body, ds_core.request_for_render(request), token_ids=ids[:-1])
    except Exception as e:  # a parser crash is a failure to recover
        return bad + [f"parser_exception:{type(e).__name__}"], detail
    if (reasoning or "").strip() != (assistant.get("reasoning") or "").strip():
        note("reasoning", assistant.get("reasoning"), reasoning)
    if (content or "").strip() != (assistant.get("content") or "").strip():
        note("content", assistant.get("content"), content)
    want = assistant.get("tool_calls") or []
    got = calls or []
    if len(want) != len(got):
        note("tool_count", [w["function"]["name"] for w in want], [g.name for g in got])
    else:
        for w, g in zip(want, got):
            if w["function"]["name"] != g.name:
                note("tool_name", w["function"]["name"], g.name)
            elif _norm_args(w["function"]["arguments"]) != _norm_args(g.arguments):
                note("tool_args", _norm_args(w["function"]["arguments"]), _norm_args(g.arguments))
    return bad, detail


# ---------------------------------------------------------------------------------------------------------------------
# one trial
# ---------------------------------------------------------------------------------------------------------------------

_R = None
_LOG_CACHE: dict = {}


def make_renderer():
    """Built once in the parent (about 85 s); the forked workers share its memory."""
    global _R
    os.environ["TOKENIZERS_PARALLELISM"] = "false"
    import vllm_render
    _R = vllm_render.Renderer()
    ids = {t: _R.tokenizer.convert_tokens_to_ids(t) for t in ("<|endoftext|>", "<|im_start|>", "<|im_end|>")}
    assert set(ids.values()) == CONTROL_IDS and ids["<|im_end|>"] == ds_core.IM_END_ID, ids


def worker_init():
    import asyncio
    _R.loop = asyncio.new_event_loop()  # a forked child must not share the parent's event loop


def chain_structure(recs: list[dict]) -> list[list[dict]]:
    """Exactly grpo/grpo_data.chains: a call extends the latest chain whose last prompt is a prefix of its prompt."""
    out: list[list[dict]] = []
    for c in recs:
        for ch in reversed(out):
            p = ch[-1]["prompt_ids"]
            if len(p) <= len(c["prompt_ids"]) and c["prompt_ids"][:len(p)] == p:
                ch.append(c)
                break
        else:
            out.append([c])
    return out


def chain_break_causes(recs: list[dict]) -> collections.Counter:
    r"""Why call k+1's prompt is not call k's prompt + completion. The only expected cause is an empty-think turn: the
    generation prompt ends "<think>\n" (..., 248068, 198) and the model's turn starts "\n</think>"; when the turn is
    re-rendered into the next prompt the template writes "<think>\n\n</think>", which the tokenizer merges into ONE
    "\n\n" token (271), so the last token of call k's prompt (198) is no longer there. See sft/DATA.md."""
    causes = collections.Counter()
    for a, b in zip(recs, recs[1:]):
        whole = a["prompt_ids"] + a["completion_ids"]
        if b["prompt_ids"][:len(whole)] == whole:
            continue
        i = next((i for i in range(min(len(whole), len(b["prompt_ids"]))) if whole[i] != b["prompt_ids"][i]), None)
        lp = len(a["prompt_ids"])
        merged = (i == lp - 1 and a["prompt_ids"][-1] == 198 and a["completion_ids"][0] == 198 and b["prompt_ids"][i] == 271
                  and b["prompt_ids"][:i] == whole[:i] and b["prompt_ids"][i + 1:len(whole) - 1] == whole[i + 2:])
        if merged:
            causes["empty_think_newline_merge"] += 1
        else:
            causes["other"] += 1
    return causes


def convert_trial(task: dict) -> dict:
    """task: {exp_dir, job, trial, experiment, out_dir}. -> result row (status ok|dropped, reason, counts)."""
    t0 = time.time()
    row = {"experiment": task["experiment"], "job": task["job"], "trial": task["trial"]}
    key = f"{task['job']}/{task['trial']}"
    try:
        calls = ds_core.read_trial_calls(pathlib.Path(task["exp_dir"]), task["job"], task["trial"], _LOG_CACHE)
        if not calls:
            raise Dropped("no_calls")
        problems = ds_core.check_chain(calls)
        if problems:
            raise Dropped("chain_inconsistent", "; ".join(problems[:3]))
        # the conversation the agent ended with: last request + last answer
        last_assistant = ds_core.agent_assistant_message(calls[-1]["message"])
        flag = loop_flag(calls[-1]["request"]["messages"] + [last_assistant])
        if flag:
            raise Dropped("loop", flag)
        recs, rt_kinds, rt_detail = [], collections.Counter(), []
        for i, c in enumerate(calls):
            conv = ds_core.convert_call(_R, c["request"], c["message"])
            if conv["completion_ids"][-1] != ds_core.IM_END_ID:
                raise Dropped("completion_end", f"call {i}: last id {conv['completion_ids'][-1]}")
            if CONTROL_IDS & set(conv["completion_ids"][:-1]):
                # literal "<|endoftext|>" / "<|im_start|>" / "<|im_end|>" in the teacher's text tokenizes to the special
                # token that ends generation: training on it would teach the student to stop (or open a turn) mid-answer
                raise Dropped("control_token_in_completion", f"call {i}")
            kinds, detail = round_trip(_R, c["request"], conv["completion_text"], ds_core.agent_assistant_message(c["message"]),
                                       conv["completion_ids"])
            for k in kinds:
                rt_kinds[k] += 1
            if kinds and len(rt_detail) < 3:
                rt_detail.append({"call": i, "kinds": kinds, "detail": detail})
            recs.append({
                "v": 1, "tag": c["tag"], "trial": key, "conversation": "solver", "role": "solver", "call_idx": i,
                "step": int(c["tag"].rsplit("-", 1)[1]), "http_status": 200,
                "prompt_ids": conv["prompt_ids"], "completion_ids": conv["completion_ids"], "completion_logprobs": None,
                "checks": dict(CHECKS), "sampling": dict(SAMPLING), "logprobs_mode": "raw_logprobs",
                "experiment": task["experiment"], "source_prompt_tokens": c["usage"].get("prompt_tokens"),
                "source_completion_tokens": c["usage"].get("completion_tokens"),
            })
        row["round_trip"] = dict(rt_kinds)
        row["round_trip_detail"] = rt_detail
        row["calls"] = len(recs)
        last = recs[-1]
        row["loss_tokens"] = sum(len(r["completion_ids"]) for r in recs)
        row["prompt_tokens_sum"] = sum(len(r["prompt_ids"]) for r in recs)
        row["source_last_prompt_tokens"] = last["source_prompt_tokens"]
        row["prompt_tokens_last_qwen"] = len(last["prompt_ids"])
        row["empty_think_turns"] = sum(1 for c in calls if not (c["message"].get("reasoning_content") or c["message"].get("reasoning")))
        row["parallel_turns"] = sum(1 for c in calls if len(c["message"].get("tool_calls") or []) > 1)
        chains = chain_structure(recs)  # the trainer's chains (grpo/grpo_data.chains)
        row["chains"] = len(chains)
        row["max_seq_tokens"] = max(len(ch[-1]["prompt_ids"]) + len(ch[-1]["completion_ids"]) for ch in chains)
        row["trunk_tokens"] = sum(len(ch[-1]["prompt_ids"]) + len(ch[-1]["completion_ids"]) for ch in chains)
        if row["max_seq_tokens"] > MAX_SEQ:
            raise Dropped("too_long", f"{row['max_seq_tokens']} tokens")
        causes = chain_break_causes(recs)
        row["chain_breaks"] = dict(causes)
        if set(causes) - {"empty_think_newline_merge"}:
            raise Dropped("unexplained_chain_break", json.dumps(dict(causes)))
        out = pathlib.Path(task["out_dir"]) / "records" / (key + ".jsonl.gz")
        out.parent.mkdir(parents=True, exist_ok=True)
        ds_core.write_records_gz(out, recs)
        row["record_file"] = key + ".jsonl.gz"
        row["status"] = "ok"
    except Dropped as d:
        row.update(status="dropped", reason=d.reason, detail=d.detail)
    except Exception as e:  # a bug or an unexpected log: surface it, do not silently count it as data
        import traceback
        row.update(status="error", reason=type(e).__name__, detail=traceback.format_exc()[-1500:])
    row["secs"] = round(time.time() - t0, 1)
    return row


# ---------------------------------------------------------------------------------------------------------------------
# selection
# ---------------------------------------------------------------------------------------------------------------------

def select_trials(run: pathlib.Path) -> tuple[list[dict], dict]:
    rows = [json.loads(x) for x in (run / "manifest.jsonl").read_text().splitlines() if x.strip()]
    funnel = collections.OrderedDict(manifest_rows=len(rows))
    conds = [("class_valid", lambda r: r.get("class") == "valid"), ("reward_1", lambda r: r.get("reward") == 1),
             ("trace_problems_empty", lambda r: r.get("trace_problems") == []),
             ("exit_submitted", lambda r: r.get("exit") == "submitted")]
    for name, fn in conds:
        rows = [r for r in rows if fn(r)]
        funnel[name] = len(rows)
    seen = set()
    for r in rows:  # a trial must appear once
        k = (r["experiment"], r["job"], r["trial"])
        assert k not in seen, f"duplicate manifest row {k}"
        seen.add(k)
    return rows, funnel


def grpo_roles(workdir: pathlib.Path) -> dict:
    """The GRPO loop's own task roles (grpo/split.py, same registry and config): only `train` tasks may be trained on."""
    import split as gsplit
    cfg = gsplit.load_config(workdir / "configs/grpo-split.json")
    reg_rows = gsplit.latest_rows(workdir / "datagen/tasks/REGISTRY.jsonl")
    eval_ids = set(gsplit.eval_set(reg_rows, cfg))
    held = gsplit.heldout_repos(reg_rows, cfg)
    roles = {r["task_id"]: gsplit.role(r, cfg, eval_ids, held) for r in reg_rows}
    return {"roles": roles, "heldout_tasks": set(cfg["_heldout_tasks"]), "eval_ids": eval_ids}


# strongest evidence first: the funnel counts a trial once, under the first kind that matched
KIND_ORDER = ["instance_id", "instance_canonical", "instance_forkroot", "instance_dockerhub_slug", "instance_name_only",
              "repo_id", "repo_canonical", "repo_forkroot"]


def strongest(hits: list[dict]) -> dict:
    return min(hits, key=lambda h: KIND_ORDER.index(h["kind"]))


class MemMonitor(threading.Thread):
    """Samples the container's cgroup (anon + current memory) so that the peak RAM of a run is measured, not guessed."""

    def __init__(self):
        super().__init__(daemon=True)
        self.peak_anon = self.peak_current = 0
        self._stop_evt = threading.Event()

    @staticmethod
    def _read():
        anon = cur = None
        try:
            for line in open("/sys/fs/cgroup/memory.stat"):
                if line.startswith("anon "):
                    anon = int(line.split()[1])
            cur = int(open("/sys/fs/cgroup/memory.current").read())
        except OSError:
            pass
        return anon, cur

    def run(self):
        while not self._stop_evt.wait(3):
            anon, cur = self._read()
            self.peak_anon = max(self.peak_anon, anon or 0)
            self.peak_current = max(self.peak_current, cur or 0)

    def summary(self) -> dict:
        try:
            kernel_peak = int(open("/sys/fs/cgroup/memory.peak").read())
        except OSError:
            kernel_peak = None
        g = 1 << 30
        return {"peak_anon_gib": round(self.peak_anon / g, 2), "peak_current_gib": round(self.peak_current / g, 2),
                "kernel_memory_peak_gib": round(kernel_peak / g, 2) if kernel_peak else None}


def apply_round_trip_policy(out: pathlib.Path, results: list[dict]) -> collections.Counter:
    """Decide every trial's final fate BEFORE trials.jsonl is written (it used to be written first, so the round-trip drops were
    still `ok` in it). A trial that fails the round trip is `dropped`, reason `round_trip`, detail = the failing kinds, and its
    record file is removed from this version (records/ then holds exactly the episodes)."""
    reasons = collections.Counter()
    for r in results:
        if r["status"] == "dropped":
            reasons[f"convert: {r['reason']}"] += 1
            continue
        assert r["status"] == "ok", r
        bad = {k for k in r["round_trip"] if k in ROUND_TRIP_DROP_KINDS or k.startswith("parser_exception")}
        if bad:
            reasons["round trip: " + "+".join(sorted(bad))] += 1
            r["status"], r["reason"], r["detail"] = "dropped", "round_trip", "+".join(sorted(bad))
            os.remove(out / "records" / r.pop("record_file"))
    return reasons


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--workdir", default=".")
    ap.add_argument("--run", default="distill/full1-20261107")
    ap.add_argument("--out", required=True, help="output version dir, e.g. sft/data/ds-full1-20261110c-faithful")
    ap.add_argument("--identity", default=ds_identity.IDENTITY_FILE, help="repo identity map (ds_identity.py build), relative to the workdir")
    ap.add_argument("--workers", type=int, default=12)
    ap.add_argument("--limit", type=int, default=0, help="debug: only the first N selected trials")
    ap.add_argument("--only-trials", default="", help="debug: comma-separated trial ids (e.g. the longest ones, to measure peak RAM)")
    ap.add_argument("--reuse", default="", help="previous version dir: hard-link its record files for trials it holds")
    a = ap.parse_args()
    W = pathlib.Path(a.workdir)
    run = W / a.run
    out = W / a.out
    if (out / "all.jsonl").exists():
        sys.exit(f"{out} exists: choose a new version name")
    out.mkdir(parents=True, exist_ok=True)
    t0 = time.time()
    mem = MemMonitor()
    mem.start()

    rows, funnel = select_trials(run)
    reg = ds_split.load_repo_map(W)
    gr = grpo_roles(W)
    ident_path = W / a.identity
    ident = ds_identity.IdentityMap.load(ident_path)
    ident_info = {"file": a.identity, "sha256": hashlib.sha256(ident_path.read_bytes()).hexdigest(), "built": ident.built,
                  "names": len(ident.repos)}
    held_cfg = ds_identity.load_json(W / "configs/heldout-v1.json")
    index = ds_identity.ExclusionIndex(W, ident)
    cand = ds_split.candidate_repos(W)  # cross-check of the registry's repo against the mined candidates (by instance id)
    repo_check = collections.Counter()
    keep, dropped, excluded_rows = [], collections.Counter(), []
    for r in rows:
        info = reg.get(r["task"])
        if info is None:
            dropped["task_not_in_registry"] += 1
            excluded_rows.append({"experiment": r["experiment"], "job": r["job"], "trial": r["trial"], "task": r["task"],
                                  "reasons": ["task_not_in_registry"]})
            continue
        iid = (info["instance_id"] or "").lower()
        pr = ds_identity.pr_of(iid)
        assert pr is not None, f"task {r['task']}: instance id {iid!r} has no PR number"
        repo_check["registry_vs_candidates_" + ("missing" if iid not in cand else "same" if cand[iid] == info["repo"] else "DIFFERENT")] += 1
        role = gr["roles"].get(r["task"], "unknown")
        hits = index.match(info["repo"], pr)
        reasons = []
        if hits:
            h = strongest(hits)
            reasons.append(f"{h['section']}: {h['kind']}")
        if r["task"] in gr["heldout_tasks"]:
            reasons.append("heldout-v1 task")
        if role != "train":
            reasons.append(f"grpo split role {role} (eval task, heldout/eval/ruby repo)")
        if reasons:
            dropped[reasons[0]] += 1
            excluded_rows.append({"experiment": r["experiment"], "job": r["job"], "trial": r["trial"], "task": r["task"], "repo": info["repo"],
                                  "instance_id": iid, "role": role, "reasons": reasons, "hits": hits})
        else:
            keep.append({**r, "repo": info["repo"], "instance_id": iid})
    funnel["excluded"] = dict(dropped)
    funnel["after_exclusions"] = len(keep)
    funnel["repo_crosscheck"] = dict(repo_check)
    (out / "exclusions.jsonl").write_text("".join(json.dumps(x) + "\n" for x in excluded_rows))
    # every task of the registry, any role, not just the SFT trials
    selected_per_task = collections.Counter(r["task"] for r in rows)
    held_ids = {t["task_id"] for t in ds_identity.heldout_entries(held_cfg)}
    reg_hits = []
    for t, info in sorted(reg.items()):
        pr = ds_identity.pr_of(info["instance_id"] or "")
        hits = index.match(info["repo"], pr) if pr is not None else []
        if hits:
            reg_hits.append({"task": t, "language": info["language"], "repo": info["repo"], "instance_id": info["instance_id"],
                             "role": gr["roles"].get(t, "unknown"), "selected_trials": selected_per_task.get(t, 0), "hits": hits})
    origins = ds_identity.load_json(ident_path).get("origins", {})
    (out / "exclusion_registry.json").write_text(json.dumps({
        "identity": ident_info, "registry_tasks": len(reg), "tasks_with_hits": len(reg_hits),
        "heldout_v1_tasks_or_alternates_hit_by_a_non_heldout_section": [
            h["task"] for h in reg_hits if h["task"] in held_ids and any(x["section"] != "heldout-v1" for x in h["hits"])],
        "unresolved_names": {n: origins.get(n, []) for n in sorted(n for n, v in ident.repos.items() if v["status"] != "ok")},
        "hits": reg_hits}, indent=1))
    keep.sort(key=lambda r: (r["experiment"], r["job"], r["trial"]))
    if a.limit:
        keep = keep[:a.limit]
        funnel["limit"] = a.limit
    if a.only_trials:
        want_ids = set(a.only_trials.split(","))
        keep = [r for r in keep if r["trial"] in want_ids]
        funnel["only_trials"] = len(keep)
    print(json.dumps(funnel), flush=True)

    # --- convert: tasks grouped by experiment so a worker parses an experiment's proxy log once
    prev = load_previous(W / a.reuse) if a.reuse else {}
    reused, todo = [], []
    for r in keep:
        old = prev.get((r["experiment"], r["job"], r["trial"]))
        if old is not None:
            reused.append(old)
        else:
            todo.append(r)
    if reused:
        link_reused(reused, W / a.reuse, out)
    print(f"reused {len(reused)} trials from {a.reuse or '-'}, converting {len(todo)}", flush=True)
    tasks = [{"exp_dir": str(run / "experiments" / r["experiment"]), "experiment": r["experiment"], "job": r["job"],
              "trial": r["trial"], "out_dir": str(out)} for r in todo]
    by_exp = collections.defaultdict(list)
    for t in tasks:
        by_exp[t["exp_dir"]].append(t)
    meta = {r["trial"]: r for r in keep}
    assert len(meta) == len(keep), "trial ids are not unique"
    results = list(reused)
    if todo:
        make_renderer()
        print("renderer built, memory:", json.dumps(mem.summary()), flush=True)
        from concurrent.futures import ProcessPoolExecutor, as_completed
        from concurrent.futures.process import BrokenProcessPool
        # ProcessPoolExecutor, not multiprocessing.Pool: a worker that dies (OOM kill) breaks the pool and the pending futures
        # raise BrokenProcessPool, where Pool.imap_unordered waits for the lost task forever.
        got = []
        try:
            with ProcessPoolExecutor(max_workers=a.workers, mp_context=mp.get_context("fork"), initializer=worker_init) as pool:
                futs = {pool.submit(_convert_group, grp): exp for exp, grp in by_exp.items()}
                for n, fut in enumerate(as_completed(futs), 1):
                    grp = fut.result()
                    got += grp
                    results += grp
                    if n % 10 == 0 or n == len(by_exp):
                        ok = sum(1 for x in results if x["status"] == "ok")
                        print(f"[{time.time() - t0:7.0f}s] experiments {n}/{len(by_exp)} trials {len(results)}/{len(keep)} ok {ok} "
                              f"mem {json.dumps(mem.summary())}", flush=True)
        except BrokenProcessPool as e:
            sys.exit(f"a converter worker died (OOM kill?): {e}; {len(got)}/{len(todo)} trials had finished; memory {mem.summary()}")
        # every submitted trial returned exactly one result
        want = sorted((t["experiment"], t["job"], t["trial"]) for t in tasks)
        have = sorted((x["experiment"], x["job"], x["trial"]) for x in got)
        assert have == want, (f"results do not match the submitted trials: {len(have)} vs {len(want)}, "
                              f"missing {sorted(set(want) - set(have))[:3]}, extra {sorted(set(have) - set(want))[:3]}")
    assert len(results) == len(keep) and {x["trial"] for x in results} == set(meta), "trial results != selected trials"
    results.sort(key=lambda r: (r["experiment"], r["job"], r["trial"]))
    errors = [r for r in results if r["status"] == "error"]
    if errors:  # a bug or an unexpected log: the build stops (trials.jsonl is still written for diagnosis)
        (out / "trials.jsonl").write_text("".join(json.dumps({**r, "task": meta[r["trial"]]["task"]}) + "\n" for r in results))
        sys.exit(f"{len(errors)} trials raised unexpected errors (see trials.jsonl), e.g. {errors[0]['detail'][-600:]}")
    reasons = apply_round_trip_policy(out, results)
    with (out / "trials.jsonl").open("w") as f:
        for r in results:
            m = meta[r["trial"]]
            f.write(json.dumps({**r, "task": m["task"], "lang": m["lang"], "repo": m["repo"]}) + "\n")
    (out / "convert.json").write_text(json.dumps({"converter_version": CONVERTER_VERSION, "funnel": funnel, "reuse": a.reuse,
                                                  "identity": ident_info, "memory": mem.summary()}, indent=1))
    finalize(out, W, results, reasons, meta, funnel, t0, a, ident, ident_info)
    print("memory:", json.dumps(mem.summary()), flush=True)


# ---------------------------------------------------------------------------------------------------------------------
# round-trip policy, split, files
# ---------------------------------------------------------------------------------------------------------------------

# A trial is kept only if every call of it parses back (vLLM's qwen3 reasoning parser + qwen3_coder tool parser, as the
# server runs them, on decode(completion_ids)) into the reasoning, content and tool calls (name + argument values) we logged, up
# to the template's trim. A call that does not would teach the student text that the serving stack reads differently from what
# the environment executed; a chain cannot skip one call, so the whole trial goes. Reasons and rates: report.json.
ROUND_TRIP_DROP_KINDS = {"ids_text", "ids_end", "reasoning", "content", "tool_count", "tool_name", "tool_args"}


def finalize(out, W, results, reasons, meta, funnel, t0, a, ident, ident_info):
    stages = collections.OrderedDict(funnel)
    ok = [r for r in results if r["status"] == "ok"]
    stages["dropped_after_exclusions"] = dict(reasons)
    stages["episodes"] = len(ok)

    eps = []
    for r in ok:
        m = meta[r["trial"]]
        eps.append({"record_file": r["record_file"], "task": m["task"], "group": r["trial"], "reward": 1.0, "lang": m["lang"],
                    "repo": m["repo"], "trunk_tokens": r["trunk_tokens"], "loss_tokens": r["loss_tokens"], "calls": r["calls"],
                    # extras (the trainer ignores them): chains = trunks the trainer builds, max_seq_tokens = longest of them,
                    # split_key = the unit the split decided on (fork-network root)
                    "chains": r["chains"], "max_seq_tokens": r["max_seq_tokens"], "empty_think_turns": r["empty_think_turns"],
                    "split_key": ident.split_key(m["repo"])})
    eps.sort(key=lambda e: e["record_file"])
    key_lang = {}
    for e in eps:
        assert key_lang.setdefault(e["split_key"], e["lang"]) == e["lang"], f"split unit {e['split_key']} in two languages"
    val_keys, split_info = ds_split.split_repos(key_lang)
    train = [e for e in eps if e["split_key"] not in val_keys]
    val = [e for e in eps if e["split_key"] in val_keys]
    mini = ds_split.pick_val_mini(val)
    assert not ({e["split_key"] for e in train} & {e["split_key"] for e in val}), "split unit on both sides"
    for name, rows in (("all", eps), ("train", train), ("val", val), ("val_mini", mini)):
        (out / f"{name}.jsonl").write_text("".join(json.dumps(e) + "\n" for e in rows))
    members = collections.defaultdict(set)
    for e in eps:
        members[e["split_key"]].add(e["repo"])
    split = {"rule": ds_split.RULE, "salt": ds_split.SALT, "val_permille": ds_split.VAL_PERMILLE,
             "min_repos_for_val": ds_split.MIN_REPOS_FOR_VAL, "identity": ident_info, "val_units": sorted(val_keys), **split_info,
             "units_with_several_repo_names": {k: sorted(v) for k, v in sorted(members.items()) if len(v) > 1},
             "val_mini": [e["group"] for e in mini]}
    (out / "split.json").write_text(json.dumps(split, indent=1))
    # The converter's exclusion filter and split are verified by code that shares nothing with them (sft/ds_exclusion_check.py:
    # own parsing of the exclusion file, own matching, re-reads the identity map from disk).
    import ds_exclusion_check
    problems = ds_exclusion_check.verify(W, W / a.identity, eps, {"train": train, "val": val})
    assert not problems, "independent exclusion / split check failed: " + json.dumps(problems[:5])
    report = build_report(out, eps, train, val, mini, ok, results, stages, split, t0, a)
    report["identity"] = ident_info
    (out / "report.json").write_text(json.dumps(report, indent=1))
    print(json.dumps({k: report[k] for k in ("stages", "sides")}, indent=1), flush=True)


def _quant(xs, q):
    xs = sorted(xs)
    return xs[min(len(xs) - 1, int(q * len(xs)))] if xs else None


def side_stats(rows: list[dict]) -> dict:
    """trunk_tokens = what the trainer processes (sum over chains); max_seq_tokens = sum of the episodes' longest sequences."""
    return {"repos": len({e["repo"] for e in rows}), "split_units": len({e.get("split_key", e["repo"]) for e in rows}), "tasks": len({e["task"] for e in rows}), "episodes": len(rows),
            "trunk_tokens": sum(e["trunk_tokens"] for e in rows), "max_seq_tokens": sum(e["max_seq_tokens"] for e in rows),
            "loss_tokens": sum(e["loss_tokens"] for e in rows)}


def build_report(out, eps, train, val, mini, ok, results, stages, split, t0, a):
    side = side_stats
    sides = {"all": side(eps), "train": side(train), "val": side(val), "val_mini": side(mini)}
    langs = sorted({e["lang"] for e in eps})  # length statistics per language: ds_report.py (from all.jsonl)
    per_lang = {l: {n: side([e for e in rows if e["lang"] == l]) for n, rows in
                    (("all", eps), ("train", train), ("val", val), ("val_mini", mini))} for l in langs}
    ratios = [r["prompt_tokens_last_qwen"] / r["source_last_prompt_tokens"] for r in ok
              if r.get("source_last_prompt_tokens") and r.get("prompt_tokens_last_qwen")]
    rt_calls = collections.Counter()
    rt_trials = collections.Counter()
    for r in results:
        for k, n in (r.get("round_trip") or {}).items():
            rt_calls[k] += n
            rt_trials[k] += 1
    return {"converter_version": CONVERTER_VERSION, "args": vars(a), "secs": round(time.time() - t0), "stages": stages, "sides": sides,
            "per_language": per_lang,
            "qwen_over_source_prompt_tokens": {"n": len(ratios), "median": _quant(ratios, .5), "p10": _quant(ratios, .1),
                                               "p90": _quant(ratios, .9), "mean": sum(ratios) / max(1, len(ratios))},
            "round_trip": {"calls_with_mismatch_by_kind": dict(rt_calls), "trials_with_mismatch_by_kind": dict(rt_trials),
                           "trials_converted": len(results), "dropped_kinds": sorted(ROUND_TRIP_DROP_KINDS)},
            "empty_think_turns": sum(r.get("empty_think_turns", 0) for r in ok),
            "parallel_tool_call_turns": sum(r.get("parallel_turns", 0) for r in ok),
            "total_calls": sum(e["calls"] for e in eps)}


def load_previous(prev_dir: pathlib.Path) -> dict:
    """Rows of an earlier version of the same converter (same CONVERTER_VERSION) by (experiment, job, trial): a finished
    trial's logs never change, so its outcome (record file or drop reason) is reused. Errors are never reused."""
    info = json.loads((prev_dir / "convert.json").read_text())
    if info.get("converter_version") != CONVERTER_VERSION:
        sys.exit(f"{prev_dir}: converter {info.get('converter_version')} != {CONVERTER_VERSION}, cannot reuse")
    rows = [json.loads(x) for x in (prev_dir / "trials.jsonl").read_text().splitlines()]
    return {(r["experiment"], r["job"], r["trial"]): r for r in rows if r["status"] in ("ok", "dropped")}


def link_reused(rows: list[dict], prev_dir: pathlib.Path, out: pathlib.Path) -> None:
    for r in rows:
        if r["status"] == "ok" or r.get("record_file"):
            dst = out / "records" / r["record_file"]
            dst.parent.mkdir(parents=True, exist_ok=True)
            os.link(prev_dir / "records" / r["record_file"], dst)  # hard link: same bytes, no second copy on the filesystem


def _convert_group(group: list[dict]) -> list[dict]:
    return [convert_trial(t) for t in group]


if __name__ == "__main__":
    main()
