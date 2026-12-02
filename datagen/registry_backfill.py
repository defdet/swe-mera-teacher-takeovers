"""One-off: add validation.e2e.f2p_mode = "strict" to registry rows written before the relaxed fallback existed
(go-00001, go-00002 were produced with the strict rule only).  Appends superseding rows; idempotent."""
import time

import jsonl
from pathlib import Path

REG = Path(__file__).resolve().parent / "tasks" / "REGISTRY.jsonl"
last = {}
for r in jsonl.read(REG):
    last[r["task_id"]] = r
for t, r in sorted(last.items()):
    e = (r.get("validation") or {}).get("e2e")
    if r.get("status") in ("validated", "judge_failed") and isinstance(e, dict) and "f2p_mode" not in e:
        v = {**r["validation"], "e2e": {**e, "f2p_mode": "strict"}}
        jsonl.append(REG, {**r, "validation": v, "note": "f2p_mode backfilled (strict: emitted before the relaxed fallback existed)",
                           "ts": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())})
        print("backfilled", t)
