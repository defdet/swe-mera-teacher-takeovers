"""Check the outcome of a mock scenario run through real Harbor (see remote/mock-suite.sh).

    python tools/check_mock.py <scenario> <jobs dir> [--expect-calls N]

Looks at the single trial under <jobs dir>: the final patch (files and the content that matters) and agent/events.jsonl
(gate and llm_call events), against the "Expected final tree" documented in tools/mock_llm.py. Prints the facts it found
and exits 1 on a mismatch.
"""

import argparse
import json
import re
import sys
from pathlib import Path


def patch_files(patch: str) -> dict[str, str]:
    """{path: added text} of a unified diff (new files and appended lines; enough for the mock trees)."""
    out: dict[str, str] = {}
    cur = None
    for line in patch.splitlines():
        m = re.match(r"diff --git a/(\S+) b/(\S+)", line)
        if m:
            cur = m.group(2)
            out[cur] = ""
        elif cur and line.startswith("+") and not line.startswith("+++"):
            out[cur] += line[1:] + "\n"
    return out


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("scenario", choices=["gated", "gated-time", "vclock"])
    ap.add_argument("jobs", type=Path)
    ap.add_argument("--expect-calls", type=int, default=None, help="vclock: number of llm_call events expected")
    a = ap.parse_args()
    patches = sorted(a.jobs.rglob("model_patch.diff"))
    events = sorted(a.jobs.rglob("events.jsonl"))
    if len(patches) != 1 or len(events) != 1:
        raise SystemExit(f"expected one trial, found patches={patches} events={events}")
    files = patch_files(patches[0].read_text())
    ev = [json.loads(x) for x in events[0].read_text().splitlines() if x.strip()]
    kinds: dict[str, int] = {}
    for e in ev:
        kinds[e.get("event") or e.get("type") or "?"] = kinds.get(e.get("event") or e.get("type") or "?", 0) + 1
    print("patch files:", sorted(files))
    print("events:", kinds)
    bad = []
    if a.scenario == "gated":
        if sorted(files) != ["lib_mock.txt", "template_mock.txt"]:
            bad.append(f"final tree is {sorted(files)}, expected lib_mock.txt + template_mock.txt only")
        elif files["lib_mock.txt"].strip() != "func a() {\n\tx := 2\n}":
            bad.append(f"lib_mock.txt is {files['lib_mock.txt']!r}")
        gates = [e for e in ev if (e.get("event") or e.get("type")) == "gate"]
        print("gate events:", len(gates))
        if len(gates) != 4:
            bad.append(f"{len(gates)} gate events, expected 4")
    else:
        if sorted(files) != ["fix_mock.txt"]:
            bad.append(f"final tree is {sorted(files)}, expected fix_mock.txt only")
    if a.scenario == "vclock":
        calls = [e for e in ev if (e.get("event") or e.get("type")) == "llm_call"]
        virt = [e for e in ev if (e.get("event") or e.get("type")) == "llm_deadline_virtual"]
        print("llm_call events:", len(calls), "llm_deadline_virtual:", len(virt))
        if a.expect_calls is not None and len(calls) != a.expect_calls:
            bad.append(f"{len(calls)} llm calls, expected {a.expect_calls}")
    for b in bad:
        print("MISMATCH:", b)
    print(f"{a.scenario}: {'FAILED' if bad else 'OK'}")
    sys.exit(1 if bad else 0)


if __name__ == "__main__":
    main()
