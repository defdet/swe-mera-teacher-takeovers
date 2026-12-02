"""Mock test of datagen/judge.py: a stub OpenAI-compatible server returns scripted judge JSON, then scoring, the
global bottom-quartile filter, difficulty mapping and registry updates are checked on a fake tasks tree."""
import json
import sys
import threading
import time
from http.server import BaseHTTPRequestHandler, HTTPServer, ThreadingHTTPServer
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
import judge  # noqa: E402

TOML = '''schema_version = "1.4"

[task]
name = "swemera/python-0000{n}"
description = "SWE Mera Challenge task python-0000{n} (python, medium): resolve the issue in /testbed so the hidden tests pass."
keywords = ["python", "issue-resolving", "swe-mera", "medium"]

[metadata]
task_id = "python-0000{n}"
difficulty = "medium"
difficulty_score = 0.5
category = "software-development"
language = "python"
kind = "demo"

[environment]
cpus = 2
'''

INSTR = "<task>\nx\n<issue_description>\n# Title {n}\n\nbody text {n}\n</issue_description>\n</task>\n"


def judge_json(tc, te, cx, co, fenced=False, think=False):
    d = {c: {"score": s, "confidence": 0.8, "reasoning": "r"} for c, s in
         (("task_correctness", tc), ("test_correctness", te), ("complexity", cx), ("test_completeness", co))}
    t = json.dumps(d, indent=2)
    if fenced:
        t = "```json\n" + t + "\n```"
    if think:
        t = "<think>hmm { not json }</think>\n" + t
    return t


class Stub(BaseHTTPRequestHandler):
    replies = {}   # "Title N" -> list of reply strings (popped per call)
    seen = []
    models = ["m", "local"]   # ids listed by GET /v1/models
    down = False              # True: POST drops the connection, GET /v1/models answers 503

    def do_GET(self):
        if Stub.down:
            self.send_response(503)
            self.send_header("Content-Length", "0")
            self.end_headers()
            return
        out = json.dumps({"object": "list", "data": [{"id": m} for m in Stub.models]}).encode()
        self.send_response(200)
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(out)))
        self.end_headers()
        self.wfile.write(out)

    def do_POST(self):
        body = json.loads(self.rfile.read(int(self.headers["Content-Length"])))
        if Stub.down:
            self.connection.close()   # the server went away while the request was in flight
            return
        prompt = body["messages"][0]["content"]
        Stub.seen.append(body)
        key = next(k for k in Stub.replies if k in prompt)
        q = Stub.replies[key]
        text = q.pop(0) if len(q) > 1 else q[0]
        out = json.dumps({"model": "local", "usage": {"prompt_tokens": 1, "completion_tokens": 1}, "choices": [{"message": {"role": "assistant", "content": text}}]}).encode()
        self.send_response(200)
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(out)))
        self.end_headers()
        self.wfile.write(out)

    def log_message(self, *a):
        pass


@pytest.fixture
def env(tmp_path, monkeypatch):
    monkeypatch.setattr(judge, "TASKS", tmp_path / "tasks")
    monkeypatch.setattr(judge, "REGISTRY", tmp_path / "tasks" / "REGISTRY.jsonl")
    monkeypatch.setattr(judge, "SCORES", tmp_path / "judge" / "scores.jsonl")
    monkeypatch.setattr(judge, "DOWN_MARK", tmp_path / "judge" / "ENDPOINT_DOWN")
    monkeypatch.setattr(judge, "POLL_S", 0.1)
    srv = ThreadingHTTPServer(("127.0.0.1", 0), Stub)
    threading.Thread(target=srv.serve_forever, daemon=True).start()
    Stub.replies, Stub.seen, Stub.models, Stub.down = {}, [], ["m", "local"], False
    yield tmp_path, f"http://127.0.0.1:{srv.server_port}/v1"
    srv.shutdown()


def make_tasks(root, n):
    for i in range(1, n + 1):
        d = root / "tasks" / f"python-0000{i}"
        (d / "solution").mkdir(parents=True)
        (d / "tests").mkdir()
        (d / "task.toml").write_text(TOML.format(n=i))
        (d / "instruction.md").write_text(INSTR.format(n=i))
        (d / "solution" / "fix.patch").write_text(f"--- a/x\n+++ b/x\n@@\n+fix {i}\n")
        (d / "tests" / "test.patch").write_text(f"--- a/t\n+++ b/t\n@@\n+test {i}\n")
        judge.append(judge.REGISTRY, {"task_id": f"python-0000{i}", "language": "python" if i % 2 else "go", "repo": "o/r",
                                      "instance_id": f"o__r-{i}", "merged_at": "2025-01-01T00:00:00Z", "status": "validated",
                                      "path": str(d), "judge": None})


def test_outage_is_waited_out_and_not_counted_as_a_failure(env):
    # GRPO takes the servers down for training: calls in flight are retried after the endpoint lists the model again
    root, url = env
    make_tasks(root, 3)
    for i in (1, 2, 3):
        Stub.replies[f"Title {i}\n"] = [judge_json(8, 8, 5, 8)]
    Stub.down = True
    seen_marker = []

    def recover():
        time.sleep(0.8)
        seen_marker.append(judge.DOWN_MARK.exists())
        Stub.down = False

    threading.Thread(target=recover).start()
    ns = type("A", (), {"endpoint": url, "model": "m", "workers": 4, "limit": 0})()
    judge.cmd_score(ns)
    sc = judge.read_scores()
    assert len(sc) == 3 and all(r["scores"] for r in sc.values())
    assert not any(r.get("scores") is None for r in judge.jsonl.read(judge.SCORES)), "an outage must not be recorded as a judge failure"
    assert seen_marker == [True] and not judge.DOWN_MARK.exists()


def test_model_missing_from_models_counts_as_down(env):
    root, url = env
    assert judge.endpoint_ok(url, "m") and not judge.endpoint_ok(url, "other")
    Stub.down = True
    assert not judge.endpoint_ok(url, "m")


def test_failures_with_the_endpoint_up_still_count(env):
    root, url = env
    make_tasks(root, 1)
    Stub.replies["Title 1\n"] = ["garbage"]
    tid, ok = judge.score_one("python-00001", url, "m", "EMPTY", retries=1)
    assert not ok and len(Stub.seen) == 2
    assert judge.jsonl.read(judge.SCORES)[-1]["scores"] is None and not judge.DOWN_MARK.exists()


def test_missing_closing_brace_is_repaired_and_flagged():
    good = judge_json(7, 8, 3, 4)
    info = {}
    r = judge.parse_response(good[:good.rstrip().rfind("}")].rstrip(), info)     # php-00009: the outer object is never closed
    assert r["task_correctness"]["score"] == 7 and r["test_completeness"]["score"] == 4 and info == {"repaired_json": True}
    info = {}
    judge.parse_response(good, info)
    assert info == {}
    with pytest.raises(ValueError):
        judge.parse_response(good[:good.find('"test_completeness"')] + "}")       # a missing criterion is still an error


def test_parse_variants():
    for kw in ({}, {"fenced": True}, {"think": True}, {"fenced": True, "think": True}):
        r = judge.parse_response(judge_json(7, 8, 3, 4, **kw))
        assert r["task_correctness"]["score"] == 7 and r["complexity"]["score"] == 3
    with pytest.raises(ValueError):
        judge.parse_response(judge_json(11, 8, 3, 4))
    with pytest.raises(Exception):
        judge.parse_response("no json at all")


def test_prompt_is_papers_and_filled(env):
    root, _ = env
    make_tasks(root, 1)
    p = judge.build_prompt(root / "tasks" / "python-00001")
    assert p.startswith("Conduct a comprehensive evaluation of the programming task solution\nbased on four criteria.\nTASK:\n# Title 1")
    assert "SOLUTION:\n--- a/x" in p and "TESTS:\n--- a/t" in p
    assert "1. TASK CORRECTNESS: Does the solution (patch) correctly solve the described problem?" in p
    assert '"score": <a score from 1 to 10>' in p and "{problem_statement}" not in p


def test_end_to_end(env):
    root, url = env
    n = 8
    make_tasks(root, n)
    # task 1's first reply is garbage (retry succeeds); task 2 is fenced; the rest are plain
    tc = [9, 9, 8, 8, 7, 7, 2, 1]
    for i in range(1, n + 1):
        Stub.replies[f"Title {i}\n"] = [judge_json(tc[i - 1], 8, 5, 8, fenced=i == 2)]
    Stub.replies["Title 1\n"] = ["garbage", judge_json(tc[0], 8, 5, 8)]
    Stub.replies["Title 3\n"] = [judge_json(tc[2], 8, 2, 8)]      # complexity 2 -> easy
    Stub.replies["Title 4\n"] = [judge_json(tc[3], 8, 9, 8)]      # complexity 9 -> hard
    ns = type("A", (), {"endpoint": url, "model": "m", "workers": 4, "limit": 0})()
    judge.cmd_score(ns)
    sc = judge.read_scores()
    assert len(sc) == n
    r = next(iter(sc.values()))
    assert r["endpoint"] == url and r["settings"]["chat_template_kwargs"] == {"enable_thinking": False} and r["served_model"] == "local"
    ns.workers = judge.MAX_WORKERS + 1
    with pytest.raises(SystemExit):
        judge.cmd_score(ns)
    ns.workers = 4
    assert all(b["temperature"] == 0 and b["chat_template_kwargs"] == {"enable_thinking": False} for b in Stub.seen)
    judge.cmd_score(ns)  # idempotent: nothing left to score
    assert len(judge.read_scores()) == n and len(Stub.seen) == n + 1

    d = judge.decide(judge.latest_registry(), sc)
    assert d["thresholds"]["task_correctness"] == 7          # sorted [1,2,7,7,8,8,9,9], index 2
    assert sorted(t for t, v in d["tasks"].items() if v["drop"]) == ["python-00007", "python-00008"]
    assert d["tasks"]["python-00003"]["difficulty"] == ("easy", 0.2)
    assert d["tasks"]["python-00004"]["difficulty"] == ("hard", 0.9)
    assert d["tasks"]["python-00001"]["difficulty"] == ("medium", 0.5)

    judge.cmd_decide(type("A", (), {"apply": True})())
    reg = judge.latest_registry()
    assert reg["python-00007"]["status"] == "judge_failed" and reg["python-00001"]["status"] == "validated"
    assert reg["python-00004"]["judge"]["scores"]["complexity"] == 9
    toml = (root / "tasks" / "python-00004" / "task.toml").read_text()
    assert 'difficulty = "hard"' in toml and "difficulty_score = 0.9" in toml and "(python, hard)" in toml and '"swe-mera", "hard"]' in toml
    # append-only: the registry kept the original rows, the latest row per task wins
    lines = [json.loads(l) for l in open(judge.REGISTRY)]
    assert len(lines) == n + len(d["tasks"]) and lines[0]["judge"] is None
    judge.cmd_decide(type("A", (), {"apply": True})())     # second run changes nothing
    assert len(open(judge.REGISTRY).read().splitlines()) == len(lines)
    # a different n_judged alone (more tasks judged later) does not rewrite the row
    for t, r in judge.latest_registry().items():
        judge.append(judge.REGISTRY, {**r, "judge": {**r["judge"], "n_judged": 99}})
    n_rows = len(open(judge.REGISTRY).read().splitlines())
    judge.cmd_decide(type("A", (), {"apply": True})())
    assert len(open(judge.REGISTRY).read().splitlines()) == n_rows
    judge.cmd_report(None)


def test_difficulty_bounds():
    assert judge.difficulty(2) == ("easy", 0.2) and judge.difficulty(3) == ("medium", 0.3)
    assert judge.difficulty(6) == ("medium", 0.6) and judge.difficulty(7) == ("hard", 0.7)


def test_decide_only_touches_validated_or_judge_failed_rows(env):
    root, url = env
    make_tasks(root, 4)
    for i in range(1, 5):
        Stub.replies[f"Title {i}\n"] = [judge_json(9 if i != 4 else 1, 8, 5, 8)]
    ns = type("A", (), {"endpoint": url, "model": "m", "workers": 2, "limit": 0})()
    judge.cmd_score(ns)
    # task 4 (bad scores) and task 2 (good scores) were re-gated and failed afterwards: their latest rows are gate_failed
    for t in ("python-00002", "python-00004"):
        judge.append(judge.REGISTRY, {**judge.latest_registry()[t], "status": "gate_failed", "ts": "2026-11-01T00:00:00Z"})
    rows = judge.latest_registry()
    d = judge.decide(rows, judge.read_scores())
    assert sorted(d["tasks"]) == ["python-00001", "python-00003"]
    judge.cmd_decide(type("A", (), {"apply": True})())
    reg = judge.latest_registry()
    assert reg["python-00002"]["status"] == "gate_failed" and reg["python-00004"]["status"] == "gate_failed"
    assert reg["python-00002"].get("judge") is None and reg["python-00001"]["status"] == "validated" and reg["python-00001"]["judge"]["passed"]


def test_decide_apply_skips_a_row_that_changed_since_the_snapshot(env, monkeypatch):
    root, url = env
    make_tasks(root, 2)
    for i in (1, 2):
        Stub.replies[f"Title {i}\n"] = [judge_json(9, 8, 5, 8)]
    judge.cmd_score(type("A", (), {"endpoint": url, "model": "m", "workers": 2, "limit": 0})())
    real = judge.latest_registry

    def racing():
        rows = real()
        # a regate lands between the snapshot and the append
        judge.append(judge.REGISTRY, {**rows["python-00001"], "status": "gate_failed", "ts": "2026-11-01T00:00:00Z"})
        return rows
    monkeypatch.setattr(judge, "latest_registry", racing)
    judge.cmd_decide(type("A", (), {"apply": True})())
    monkeypatch.setattr(judge, "latest_registry", real)
    reg = real()
    assert reg["python-00001"]["status"] == "gate_failed"          # the stale decision did not overwrite the newer row
    assert reg["python-00002"]["status"] == "validated" and reg["python-00002"]["judge"]["passed"]


def _seed_decided(root, url, tcs):
    """make_tasks + score + decide (global thresholds) for len(tcs) tasks with the given task_correctness scores."""
    make_tasks(root, len(tcs))
    for i, tc in enumerate(tcs, 1):
        Stub.replies[f"Title {i}\n"] = [judge_json(tc, 8, 5, 8)]
    judge.cmd_score(type("A", (), {"endpoint": url, "model": "m", "workers": 4, "limit": 0})())
    judge.cmd_decide(type("A", (), {"apply": True})())


def _add_new_tasks(root, url, first, tcs):
    """New tasks first..first+len-1 with low scores (they would drag the global q25 down) and scored."""
    for i, tc in enumerate(tcs, first):
        d = root / "tasks" / f"python-0000{i}"
        (d / "solution").mkdir(parents=True)
        (d / "tests").mkdir()
        (d / "task.toml").write_text(TOML.format(n=i))
        (d / "instruction.md").write_text(INSTR.format(n=i))
        (d / "solution" / "fix.patch").write_text(f"+fix {i}\n")
        (d / "tests" / "test.patch").write_text(f"+test {i}\n")
        judge.append(judge.REGISTRY, {"task_id": f"python-0000{i}", "language": "cpp", "repo": "o/r", "instance_id": f"o__r-{i}",
                                      "merged_at": "2025-01-01T00:00:00Z", "status": "validated", "path": str(d), "judge": None})
        Stub.replies[f"Title {i}\n"] = [judge_json(tc, 8, 5, 8)]
    judge.cmd_score(type("A", (), {"endpoint": url, "model": "m", "workers": 4, "limit": 0})())


def _dec(**kw):
    return type("A", (), {"apply": True, **kw})()


def test_freeze_keeps_old_rows_and_decides_new_tasks_by_stored_thresholds(env):
    root, url = env
    _seed_decided(root, url, [9, 9, 8, 8, 7, 7, 2, 1])            # q25 = 7: tasks 7, 8 dropped
    old = judge.latest_registry()
    assert old["python-00005"]["judge"]["thresholds"]["task_correctness"] == 7
    _add_new_tasks(root, url, 9, [1, 1, 1, 1, 1, 1, 8, 9])          # global q25 would fall to 1: task 7/8 flip to kept
    assert judge.decide(judge.latest_registry(), judge.read_scores())["thresholds"]["task_correctness"] < 7
    n_rows = len(open(judge.REGISTRY).read().splitlines())
    judge.cmd_decide(_dec(freeze=True))
    reg = judge.latest_registry()
    for t, r in old.items():
        assert reg[t] == r                                          # old rows untouched (no new row)
    assert len(open(judge.REGISTRY).read().splitlines()) == n_rows + 8
    for i in range(9, 15):
        r = reg[f"python-0000{i}"]
        assert r["status"] == "judge_failed" and r["judge"]["dropped_on"] == ["task_correctness"]
    for i in (15, 16):
        assert reg[f"python-0000{i}"]["status"] == "validated" and reg[f"python-0000{i}"]["judge"]["passed"]
    j = reg["python-00009"]["judge"]
    assert j["thresholds"] == old["python-00005"]["judge"]["thresholds"] and j["thresholds_frozen"] is True
    judge.cmd_decide(_dec(freeze=True))                              # idempotent
    assert len(open(judge.REGISTRY).read().splitlines()) == n_rows + 8
    judge.cmd_report(_dec(freeze=True))


def test_freeze_refuses_when_stored_thresholds_disagree(env, capsys):
    root, url = env
    _seed_decided(root, url, [9, 9, 8, 8, 7, 7, 2, 1])
    r = judge.latest_registry()["python-00001"]
    judge.append(judge.REGISTRY, {**r, "judge": {**r["judge"], "thresholds": {**r["judge"]["thresholds"], "task_correctness": 3}}})
    n_rows = len(open(judge.REGISTRY).read().splitlines())
    for fn, a in ((judge.cmd_decide, _dec(freeze=True)), (judge.cmd_report, _dec(freeze=True))):
        with pytest.raises(SystemExit) as e:
            fn(a)
        assert e.value.code not in (0, None)
    err = capsys.readouterr().err
    assert "1 rows" in err and "7 rows" in err
    assert len(open(judge.REGISTRY).read().splitlines()) == n_rows


def test_freeze_without_stored_thresholds_exits(env):
    root, url = env
    make_tasks(root, 3)
    for i in (1, 2, 3):
        Stub.replies[f"Title {i}\n"] = [judge_json(8, 8, 5, 8)]
    judge.cmd_score(type("A", (), {"endpoint": url, "model": "m", "workers": 4, "limit": 0})())
    n_rows = len(open(judge.REGISTRY).read().splitlines())
    with pytest.raises(SystemExit) as e:
        judge.cmd_decide(_dec(freeze=True))
    assert e.value.code not in (0, None)
    assert len(open(judge.REGISTRY).read().splitlines()) == n_rows


def test_freeze_safety_check_blocks_a_changing_old_task(env, capsys):
    root, url = env
    _seed_decided(root, url, [9, 9, 8, 8, 7, 7, 2, 1])
    r = judge.latest_registry()["python-00001"]                     # corrupt one stored decision: it claims to be dropped
    judge.append(judge.REGISTRY, {**r, "judge": {**r["judge"], "dropped_on": ["test_correctness"], "passed": False}})
    n_rows = len(open(judge.REGISTRY).read().splitlines())
    with pytest.raises(SystemExit) as e:
        judge.cmd_decide(_dec(freeze=True))
    assert e.value.code not in (0, None) and "python-00001" in capsys.readouterr().err
    assert len(open(judge.REGISTRY).read().splitlines()) == n_rows


def test_without_freeze_new_tasks_shift_old_decisions(env):
    root, url = env
    _seed_decided(root, url, [9, 9, 8, 8, 7, 7, 2, 1])
    _add_new_tasks(root, url, 9, [1, 1, 1, 1, 1, 1, 8, 9])
    judge.cmd_decide(_dec())
    reg = judge.latest_registry()
    assert reg["python-00007"]["status"] == "validated" and "thresholds_frozen" not in reg["python-00007"]["judge"]


def test_max_workers_env(env, monkeypatch):
    root, url = env
    make_tasks(root, 1)
    Stub.replies["Title 1\n"] = [judge_json(8, 8, 5, 8)]
    monkeypatch.delenv("JUDGE_MAX_WORKERS", raising=False)
    assert judge.max_workers() == 4
    ns = type("A", (), {"endpoint": url, "model": "m", "workers": 6, "limit": 0})()
    with pytest.raises(SystemExit):
        judge.cmd_score(ns)
    monkeypatch.setenv("JUDGE_MAX_WORKERS", "8")
    assert judge.max_workers() == 8
    judge.cmd_score(ns)
    assert len(judge.read_scores()) == 1
