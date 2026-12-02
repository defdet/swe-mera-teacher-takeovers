"""GRPO step data: recorder records + rewards.jsonl -> episodes -> trunks (v1: one trunk per conversation).

Input (a STEP_DIR, see grpo/train_phase.sh for the contract):
  records/<job>/<trial>.jsonl.gz   tools/llm_proxy.py recorder output (one gzip member per LLM call; grpo/records.py)
  rewards.jsonl                    {"record_file": "<path relative to records/, or absolute>", "task": T, "group": G,
                                    "reward": 0|1|null, "t_start"?: float, "id"?: str (episode id when record_file is absolute),
                                    "step"?: int, "lang"?: str, "repo"?: str}

Masks applied here (nothing is dropped silently: every mask has a counter in the returned stats):
  * reward null (infra failure)   -> the whole episode is dropped (not a group member either);
  * recorder checks failed        -> a 200 record whose `checks` has a false entry (ids missing, counts differing from
                                     usage, logprobs not one per id) could misalign tokens and logprobs: the whole
                                     episode is masked like a null reward and counted as masked_check_failed;
  * re-queued attempts            -> with "t_start" given, records that started earlier are dropped;
  * failed calls                  -> http_status != 200, or no prompt / completion ids;
  * drifted completions           -> see "Trunk" below.

Conversations: the recorder tags every call with its conversation (solver, each reviewer, ...). Within a
conversation, calls form chains in call order: a call joins the most recent chain whose last prompt is a token-level
prefix of the call's prompt (the harness only appends), else it starts a new chain.

Trunk (one per chain): ids = last prompt + last completion. For every call k of the chain with prompt P_k and
completion C_k, the completion sits at trunk offsets [|P_k|, |P_k| + |C_k|) iff the trunk continues P_k with C_k.
m_k = longest common prefix of trunk[|P_k|:] and C_k; completion tokens j < m_k are scored on the trunk (same token,
same position, identical context, so the trunk logprob is the logprob that vLLM sampled that token under). Tokens
j >= m_k (the harness re-rendered the assistant turn differently: retokenisation drift) have a different context in
the trunk and are dropped from the loss rows (counted as drift_tokens); they stay in the trunk as context. The last
call always matches completely. A trunk position is scored at most once (dup_positions counts the repeats).
Prompt tokens and tool/user text are context only: a loss row exists only for a sampled completion token.
"""
import json
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from records import read_file   # noqa: E402

# position buckets of the per-bucket mismatch / clip statistics (token index in the trunk)
BUCKET_EDGES = (16384, 32768, 65536, 131072)
BUCKET_NAMES = ("0-16k", "16-32k", "32-64k", "64-128k", ">128k")
NB = len(BUCKET_NAMES)


def bucket_of(pos):
    for b, e in enumerate(BUCKET_EDGES):
        if pos < e:
            return b
    return NB - 1


def _lcp(a, b):
    n = min(len(a), len(b))
    i = 0
    while i < n and a[i] == b[i]:
        i += 1
    return i


def _is_prefix(a, b):
    return len(a) <= len(b) and b[:len(a)] == a


def load_episode(path, t_start=None):
    """-> (calls, info). calls: [{conv, role, prompt, completion, vlp, samp, mode, call_idx}] in call order."""
    recs = read_file(path)
    info = {"records": len(recs), "requeue_dropped": 0, "failed_calls": 0, "check_failed": 0}
    if t_start is not None:
        keep = [r for r in recs if r.get("t_start", 0) >= t_start - 1e-3]
        info["requeue_dropped"] = len(recs) - len(keep)
        recs = keep
    calls = []
    for r in recs:
        comp, prompt = r.get("completion_ids"), r.get("prompt_ids")
        if r.get("http_status") == 200:
            # the recorder's own consistency checks (tools/llm_proxy.py: ids_present, n_completion_ids_eq_usage,
            # n_logprobs_eq_ids, n_prompt_ids_eq_usage); a failed one means ids and logprobs may be misaligned, so the
            # whole episode is unusable (load_step masks it). The logprob/id count is also checked here directly.
            ck, lp_ = r.get("checks"), r.get("completion_logprobs")
            if (isinstance(ck, dict) and not all(ck.values())) or (comp and lp_ and len(lp_) != len(comp)):
                info["check_failed"] += 1
                continue
        if r.get("http_status") != 200 or not comp or not prompt:
            info["failed_calls"] += 1
            continue
        eff = r.get("sampling") or {}
        if (eff.get("min_p") or 0) > 0 or (eff.get("repetition_penalty") or 1.0) != 1.0 \
                or eff.get("presence_penalty") or eff.get("frequency_penalty"):
            raise ValueError(f"{path}: call {r.get('call_idx')} has sampling the trainer cannot reproduce "
                             f"(min_p / penalties): {eff}")
        tk = eff.get("top_k")
        samp = (float(eff["temperature"]) if eff.get("temperature") is not None else 1.0,
                int(tk) if tk is not None and tk > 0 else 0,
                float(eff["top_p"]) if eff.get("top_p") is not None else 1.0)
        lp = r.get("completion_logprobs")
        vlp = [float("nan") if x is None else float(x) for x in lp] if lp and len(lp) == len(comp) \
            else [float("nan")] * len(comp)
        calls.append(dict(conv=r.get("conversation") or r.get("tag") or "?", role=r.get("role"), prompt=prompt,
                          completion=comp, vlp=vlp, samp=samp, mode=r.get("logprobs_mode") or "raw_logprobs",
                          call_idx=r.get("call_idx", len(calls))))
    return calls, info


def chains(calls):
    """Group calls into chains (see module docstring)."""
    out = []
    for c in calls:
        for ch in reversed(out):
            if ch[-1]["conv"] == c["conv"] and _is_prefix(ch[-1]["prompt"], c["prompt"]):
                ch.append(c)
                break
        else:
            out.append([c])
    return out


def build_trunk(chain):
    """-> dict: ids, N, rows (hidx, tgt, vlp, temp, topk, topp, raw_mode, call, pos) and counters."""
    last = chain[-1]
    ids = list(last["prompt"]) + list(last["completion"])
    N = len(ids)
    claimed = bytearray(N)
    E = {k: [] for k in ("hidx", "tgt", "vlp", "temp", "topk", "topp", "raw_mode", "call")}
    drift = dup = 0
    for c in chain:
        lp_ = len(c["prompt"])
        m = _lcp(ids[lp_:], c["completion"])
        drift += len(c["completion"]) - m
        for j in range(m):
            a = lp_ + j
            if claimed[a]:
                dup += 1
                continue
            claimed[a] = 1
            E["hidx"].append(a - 1)
            E["tgt"].append(ids[a])
            E["vlp"].append(c["vlp"][j])
            E["temp"].append(c["samp"][0])
            E["topk"].append(c["samp"][1])
            E["topp"].append(c["samp"][2])
            E["raw_mode"].append(c["mode"] != "processed_logprobs")
            E["call"].append(c["call_idx"])
    per_call = sum(len(c["prompt"]) + len(c["completion"]) for c in chain)
    return dict(ids=ids, N=N, per_call_tokens=per_call, drift_tokens=drift, dup_positions=dup,
                calls=[c["call_idx"] for c in chain], conv=last["conv"], **E)


def load_step(step_dir, log=print):
    """-> (episodes, stats). Episode: {id, task, group, reward, trunks: [trunk], info}; reward None episodes are
    counted and skipped."""
    eps = []
    st = {"episodes": 0, "masked_null_reward": 0, "masked_check_failed": 0, "missing_record_file": 0, "requeue_dropped_calls": 0,
          "failed_calls": 0, "trunks": 0, "chains_beyond_one_per_conv": 0, "drift_tokens": 0, "dup_positions": 0,
          "loss_tokens": 0, "completion_tokens": 0}
    with open(os.path.join(step_dir, "rewards.jsonl")) as f:
        lines = [json.loads(x) for x in f if x.strip()]
    for x in lines:
        st["episodes"] += 1
        rf = x.get("record_file")      # None for a missing_trial / a trial that wrote no record file
        task = x.get("task")
        if x.get("reward") is None:    # first: such rows usually have no record file either
            st["masked_null_reward"] += 1
            continue
        if not rf or not isinstance(rf, str):
            st["missing_record_file"] += 1
            log(f"  episode {x.get('trial') or x.get('id') or task}: no record file ({rf!r}): episode skipped")
            continue
        path = rf if os.path.isabs(rf) else os.path.join(step_dir, "records", rf)
        eid = rf[:-len(".jsonl.gz")] if rf.endswith(".jsonl.gz") else rf
        if os.path.isabs(rf) and x.get("id"):    # absolute record paths (sft/loop.py): the line names its episode
            eid = str(x["id"])
        if not os.path.exists(path):
            st["missing_record_file"] += 1
            log(f"  missing record file {path}: episode skipped")
            continue
        calls, info = load_episode(path, x.get("t_start"))
        st["requeue_dropped_calls"] += info["requeue_dropped"]
        st["failed_calls"] += info["failed_calls"]
        if info["check_failed"]:
            st["masked_check_failed"] += 1
            log(f"  {eid}: {info['check_failed']} record(s) failed the recorder's checks: episode masked")
            continue
        chs = chains(calls)
        trunks = [build_trunk(ch) for ch in chs]
        st["chains_beyond_one_per_conv"] += len(chs) - len({ch[0]["conv"] for ch in chs})
        for t in trunks:
            st["trunks"] += 1
            st["drift_tokens"] += t["drift_tokens"]
            st["dup_positions"] += t["dup_positions"]
            st["loss_tokens"] += len(t["tgt"])
        st["completion_tokens"] += sum(len(c["completion"]) for c in calls)
        info.update(calls=len(calls), chains=len(chs))
        eps.append(dict(id=eid, task=task, group=x.get("group") or task, reward=float(x["reward"]),
                        trunks=[t for t in trunks if t["tgt"]], info=info,
                        # optional rewards.jsonl fields the SFT driver (sft/loop.py) sets: its optimizer-step index, the
                        # task's language and repo (per-language eval stats); GRPO ignores them
                        meta={k: x[k] for k in ("step", "lang", "repo", "ref_lp", "loss_tokens") if k in x}))
    return eps, st


def advantages(eps, mode="mean"):
    """Group advantages, no std normalisation; only groups with >= 2 valid members and mixed rewards are kept.
    mode "mean": reward - group mean (= (G-1)/G x LOO); "loo": reward - mean of the others.
    -> (kept episodes with e["adv"], {group: reason} for skipped groups)."""
    groups = {}
    for e in eps:
        groups.setdefault(e["group"], []).append(e)
    kept, skipped = [], {}
    for gname, g in sorted(groups.items()):
        r = [e["reward"] for e in g]
        if len(g) < 2:
            skipped[gname] = "singleton"
            continue
        if max(r) == min(r):
            skipped[gname] = f"all {r[0]:g}"
            continue
        for e in g:
            e["adv"] = e["reward"] - (sum(r) - e["reward"]) / (len(r) - 1) if mode == "loo" \
                else e["reward"] - sum(r) / len(r)
            kept.append(e)
    return kept, skipped


def lpt(items, n_bins, size):
    """Longest-processing-time assignment -> (bins (lists of items), loads); deterministic."""
    bins, load = [[] for _ in range(n_bins)], [0] * n_bins
    for it in sorted(items, key=lambda x: (-size(x), str(x.get("id", "")) if isinstance(x, dict) else "")):
        b = min(range(n_bins), key=lambda i: (load[i], i))
        bins[b].append(it)
        load[b] += size(it)
    return bins, load


def summarize_tokens(eps):
    tr = [t for e in eps for t in e["trunks"]]
    return dict(trunk_tokens=sum(t["N"] for t in tr), per_call_tokens=sum(t["per_call_tokens"] for t in tr),
                loss_tokens=sum(len(t["tgt"]) for t in tr), trunks=len(tr), episodes=len(eps),
                max_trunk=max([t["N"] for t in tr] or [0]),
                mean_trunk_tokens_per_episode=round(sum(t["N"] for t in tr) / max(1, len(eps))))


if __name__ == "__main__":
    eps, st = load_step(sys.argv[1])
    print(json.dumps(st))
    for e in eps:
        print(e["id"], e["reward"], [(t["N"], len(t["tgt"]), t["drift_tokens"], t["dup_positions"]) for t in e["trunks"]],
              e["info"])
    print(json.dumps(summarize_tokens(eps)))
