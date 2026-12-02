"""Trajectory-level DPO/RPO weights. All inputs and sums are Python float64."""
import math
import statistics


def weights(episodes, beta, alpha, seq="sum"):
    """Return detached -dL/dS per episode and diagnostic metrics for complete task groups.

    Each item has id, group, reward, lp, ref_lp and rows; lp and ref_lp are sums.
    """
    if not math.isfinite(beta) or beta <= 0 or not math.isfinite(alpha) or alpha < 0:
        raise ValueError("DPO beta must be positive and RPO alpha nonnegative")
    if seq not in ("sum", "mean") or not episodes:
        raise ValueError("invalid DPO sequence mode or empty batch")
    groups, out = {}, {}
    for e in episodes:
        if e["id"] in out or e["reward"] not in (0, 1) or e["rows"] <= 0:
            raise ValueError(f"invalid DPO episode: {e['id']}")
        if not all(math.isfinite(float(e[k])) for k in ("lp", "ref_lp")):
            raise ValueError(f"nonfinite log probability: {e['id']}")
        groups.setdefault(e["group"], []).append(e)
        out[e["id"]] = 0.0
    G = len(groups)
    margins, probs, pair_weights, dpo_loss = [], [], [], 0.0
    rpo = 0.0
    weighted_acc = 0.0
    for group, eps in groups.items():
        chosen = [e for e in eps if e["reward"] == 1]
        rejected = [e for e in eps if e["reward"] == 0]
        if not chosen or not rejected:
            raise ValueError(f"DPO task {group} has no chosen or rejected trajectory")
        pair_w = 1.0 / (G * len(chosen) * len(rejected))
        for w in chosen:
            out[w["id"]] += alpha / (G * len(chosen) * w["rows"])
            rpo += -w["lp"] / w["rows"] / (G * len(chosen))
            for l in rejected:
                dw, dl = w["lp"] - w["ref_lp"], l["lp"] - l["ref_lp"]
                if seq == "mean":
                    dw, dl = dw / w["rows"], dl / l["rows"]
                m = beta * (dw - dl)
                p = math.exp(-max(m, 0.0)) / (math.exp(-max(m, 0.0)) + math.exp(min(m, 0.0)))
                dpo_loss += pair_w * (max(-m, 0.0) + math.log1p(math.exp(-abs(m))))
                weighted_acc += pair_w * (m > 0)
                out[w["id"]] += beta * pair_w * p / (w["rows"] if seq == "mean" else 1)
                out[l["id"]] -= beta * pair_w * p / (l["rows"] if seq == "mean" else 1)
                margins.append(m)
                probs.append(p)
                pair_weights.append(pair_w)
    def avg(key, reward):
        groups_values = [[key(e) for e in es if e["reward"] == reward] for es in groups.values()]
        return sum(sum(v) / len(v) for v in groups_values) / G
    metrics = dict(dpo_loss=dpo_loss, rpo_nll=rpo, pair_acc=weighted_acc,
                   margin_mean=sum(m * w for m, w in zip(margins, pair_weights)), margin_median=statistics.median(margins),
                   margin_min=min(margins), sigmoid_neg_margin=sum(p * w for p, w in zip(probs, pair_weights)),
                   chosen_delta=avg(lambda e: e["lp"] - e["ref_lp"], 1),
                   chosen_delta_per_token=avg(lambda e: (e["lp"] - e["ref_lp"]) / e["rows"], 1),
                   rejected_delta=avg(lambda e: e["lp"] - e["ref_lp"], 0),
                   chosen_nll=avg(lambda e: -e["lp"] / e["rows"], 1),
                   rejected_nll=avg(lambda e: -e["lp"] / e["rows"], 0),
                   chosen_ref_nll=avg(lambda e: -e["ref_lp"] / e["rows"], 1),
                   rejected_ref_nll=avg(lambda e: -e["ref_lp"] / e["rows"], 0),
                   chosen_rows=avg(lambda e: e["rows"], 1), rejected_rows=avg(lambda e: e["rows"], 0))
    return out, metrics
