"""Reader for the llm_proxy recorder output: DIR/<job>/<trial>.jsonl.gz, one gzip member per call (see the
`--record-dir` docs in tools/llm_proxy.py for the fields). Torn tails (a record cut by a crash) are skipped.

    from records import load_trial, iter_trials
    for key, recs in iter_trials("experiments/<id>/records"): ...     # recs sorted by call_idx
"""

import gzip
import json
from pathlib import Path


def read_file(path: Path) -> list[dict]:
    out: list[dict] = []
    try:
        with gzip.open(path, "rt", encoding="utf-8") as f:
            for line in f:
                if line.strip():
                    try:
                        out.append(json.loads(line))
                    except ValueError:
                        break  # torn last record
    except (EOFError, OSError):
        pass  # truncated gzip member at the tail: keep what was read
    out.sort(key=lambda r: r.get("call_idx", 0))
    return out


def load_trial(path) -> list[dict]:
    return read_file(Path(path))


def iter_trials(root):
    """(job/trial key, records) for every <root>/<job>/<trial>.jsonl.gz."""
    root = Path(root)
    for f in sorted(root.rglob("*.jsonl.gz")):
        yield str(f.relative_to(root)).removesuffix(".jsonl.gz"), read_file(f)


def conversations(recs: list[dict]) -> dict[str, list[dict]]:
    """Successful calls grouped by conversation key (solver, each reviewer, ...), in call order."""
    out: dict[str, list[dict]] = {}
    for r in recs:
        if r.get("http_status") == 200 and r.get("prompt_ids") is not None:
            out.setdefault(r.get("conversation") or r.get("tag") or "?", []).append(r)
    return out
