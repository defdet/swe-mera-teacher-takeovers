import json
import sys
import threading
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
import jsonl  # noqa: E402


def test_concurrent_appends_keep_every_record(tmp_path):
    p = tmp_path / "x.jsonl"

    def w(i):
        for j in range(25):
            jsonl.append(p, {"i": i, "j": j, "pad": "x" * 200})

    ts = [threading.Thread(target=w, args=(i,)) for i in range(8)]
    [t.start() for t in ts]
    [t.join() for t in ts]
    rows = jsonl.read(p)
    assert len(rows) == 200 and len({(r["i"], r["j"]) for r in rows}) == 200
    assert not (tmp_path / "x.jsonl.lock").exists()


def test_read_skips_nuls_and_torn_lines(tmp_path):
    p = tmp_path / "y.jsonl"
    p.write_bytes(b'{"a": 1}\n' + b"\x00" * 50 + b'\n{"a": 2}\n{"a": 3\n{"a": 4}\n')
    assert [r["a"] for r in jsonl.read(p)] == [1, 2, 4]
    assert jsonl.read(tmp_path / "missing.jsonl") == []


def test_stale_lock_is_stolen(tmp_path):
    p = tmp_path / "z.jsonl"
    lock = tmp_path / "z.jsonl.lock"
    lock.mkdir()
    import os
    os.utime(lock, (1, 1))
    jsonl.append(p, {"ok": True})
    assert json.loads(p.read_text())["ok"] is True


def test_append_if_checks_under_the_lock(tmp_path):
    p = tmp_path / "z.jsonl"
    jsonl.append(p, {"id": 1, "v": "a"})
    seen = []
    assert jsonl.append_if(p, {"id": 1, "v": "b"}, lambda recs: recs[-1]["v"] == "a", before=lambda: seen.append("before"))
    assert not jsonl.append_if(p, {"id": 1, "v": "c"}, lambda recs: recs[-1]["v"] == "a", before=lambda: seen.append("never"))
    assert [r["v"] for r in jsonl.read(p)] == ["a", "b"] and seen == ["before"]
    assert not (tmp_path / "z.jsonl.lock").exists()
