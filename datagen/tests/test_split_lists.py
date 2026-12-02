import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "verifier"))
import pipeline  # noqa: E402

P, F = "passed", "failed"


def test_strict_when_tests_are_new():
    b = [("a", P), ("t_old", P)]
    a = [("a", P), ("t_old", P), ("t_new", F)]
    g = [("a", P), ("t_old", P), ("t_new", P)]
    f2p, p2p, mode = pipeline.split_lists(b, a, g)
    assert (f2p, p2p, mode) == (["t_new"], ["a", "t_old"], "strict")


def test_relaxed_for_modified_tests():
    b = [("a", P), ("t_mod", P)]
    a = [("a", P), ("t_mod", F)]
    g = [("a", P), ("t_mod", P)]
    f2p, p2p, mode = pipeline.split_lists(b, a, g)
    assert (f2p, p2p, mode) == (["t_mod"], ["a"], "relaxed")


def test_nothing_when_tests_do_not_discriminate():
    b = [("a", P), ("t", P)]
    g = [("a", P), ("t", P)]
    assert pipeline.split_lists(b, b, g)[0] == []


def _junit(path, cases):
    body = "".join('<testcase classname="S" name="%s">%s</testcase>' % (n, "<failure/>" if s == F else "") for n, s in cases)
    path.write_text('<testsuites><testsuite>%s</testsuite></testsuites>' % body)


def _e2e_dir(tmp_path, b, a, g):
    for name, cases in (("before", b), ("after", a), ("gold", g), ("gold2", g)):
        _junit(tmp_path / (name + "_junit.xml"), cases)
    return tmp_path


def test_f2p_masked_by_a_passing_test_with_a_longer_name_is_dropped(tmp_path):
    # scala-00003: the verifier counts "... nested directories containing file" (passed) as a match for the f2p
    # "... nested directories" (failed), so the nop run scored 1
    nested, longer = "should create a zip with nested directories", "should create a zip with nested directories containing file"
    b = [("keep", P), (longer, P)]
    a = [("keep", P), (longer, P), (nested, F), ("other_new", F)]
    g = [("keep", P), (longer, P), (nested, P), ("other_new", P)]
    f2p, p2p, stats = pipeline.analyse(_e2e_dir(tmp_path, b, a, g))
    assert f2p == ["S::other_new"] and stats["f2p_ambiguous"] == 1 and stats["f2p"] == 1
    assert "S::" + nested not in p2p


def test_only_masked_f2p_is_a_filter_failure(tmp_path):
    import pytest
    nested, longer = "should create a zip with nested directories", "should create a zip with nested directories containing file"
    b = [("keep", P), (longer, P)]
    a = [("keep", P), (longer, P), (nested, F)]
    g = [("keep", P), (longer, P), (nested, P)]
    with pytest.raises(pipeline.Fail) as e:
        pipeline.analyse(_e2e_dir(tmp_path, b, a, g))
    assert "verifier name matching" in str(e.value)


def _fake_docker(results, after_error):
    """pipeline.docker stand-in for _e2e: `docker cp <container>:/results/<f> <dst>` copies from `results` ({name: text}), everything
    else succeeds.  The after step leaves `after_error` as after_error.txt and no after_junit.xml."""
    def docker(*args, timeout=None, log=None):
        if args[0] == "cp" and ":/results/" in str(args[1]):
            name = str(args[1]).split(":/results/")[1]
            if name in results:
                Path(args[2]).write_text(results[name])
                return 0, ""
            return 1, "no such file"
        return 0, ""
    return docker


def test_test_patch_that_breaks_the_build_gives_an_empty_after_and_a_strict_f2p(tmp_path, monkeypatch):
    import pytest
    ok = lambda cases: '<testsuites><testsuite>%s</testsuite></testsuites>' % "".join(
        '<testcase classname="S" name="%s">%s</testcase>' % (n, "<failure/>" if s == F else "") for n, s in cases)
    res = {"before_junit.xml": ok([("keep", P), ("old", P)]), "gold_junit.xml": ok([("keep", P), ("old", P), ("new", P)]),
           "after_error.txt": "repo-build failed\n"}
    monkeypatch.setattr(pipeline, "docker", _fake_docker(res, None))
    monkeypatch.setattr(pipeline, "event", lambda *a, **k: None)
    got = pipeline._e2e("img", tmp_path / "o", "t\n", "g\n", "k", None, timeout=5)
    assert set(got) == {"before", "after", "gold", "gold2"}
    f2p, p2p, stats = pipeline.analyse(tmp_path / "o")
    assert f2p == ["S::new"] and sorted(p2p) == ["S::keep", "S::old"]
    assert stats["after_failed"] == "repo-build failed" and stats["after"] == 0 and stats["f2p_mode"] == "strict"
    # a base that does not run at all is an environment problem, not a broken test patch
    res2 = {"gold_junit.xml": res["gold_junit.xml"], "after_error.txt": "repo-build failed\n"}
    monkeypatch.setattr(pipeline, "docker", _fake_docker(res2, None))
    with pytest.raises(pipeline.Fail) as e:
        pipeline._e2e("img", tmp_path / "o2", "t\n", "g\n", "k", None, timeout=5)
    assert e.value.stage == "e2e_before"
    # another after_error (the test patch does not apply) still fails
    res3 = {**res, "after_error.txt": "apply-patch tests failed\n"}
    monkeypatch.setattr(pipeline, "docker", _fake_docker(res3, None))
    with pytest.raises(pipeline.Fail) as e:
        pipeline._e2e("img", tmp_path / "o3", "t\n", "g\n", "k", None, timeout=5)
    assert e.value.stage == "e2e_after"


def test_no_relaxed_fallback_when_the_after_run_is_empty(tmp_path):
    # strict f2p empty (the new tests also exist and pass before): with a broken-build after run nothing may be relaxed
    b = [("keep", P), ("t", P)]
    g = [("keep", P), ("t", P)]
    assert pipeline.split_lists(b, [], g, relaxed=False) == ([], ["keep", "t"], "strict")
    assert pipeline.split_lists(b, [], g)[2] == "relaxed"      # the default still relaxes (an after run that did execute)


def test_build_is_retried_when_a_cached_parent_vanished_under_it(tmp_path, monkeypatch):
    import contextlib
    import pytest
    calls = []
    outs = iter([(1, "Step 12/16 : RUN x\nunknown parent image ID sha256:abc\n"), (0, "ok")])

    def docker(*args, timeout=None, log=None):
        if args[0] == "build":
            calls.append(args)
            return next(outs)
        return 0, ""
    monkeypatch.setattr(pipeline, "docker", docker)
    monkeypatch.setattr(pipeline, "event", lambda *a, **k: None)
    monkeypatch.setattr(pipeline, "cpu_slot", lambda w: contextlib.nullcontext())
    pipeline.build_env(tmp_path, "tag", tmp_path / "build.log")
    assert len(calls) == 2
    # any other failure is final after one attempt
    calls.clear()
    outs = iter([(1, "The command returned a non-zero code: 1")])
    with pytest.raises(pipeline.Fail) as e:
        pipeline.build_env(tmp_path, "tag", tmp_path / "build.log")
    assert len(calls) == 1 and e.value.stage == "build"


def test_reserved_disk_counts_tasks_that_have_not_built_yet(tmp_path, monkeypatch):
    ev = tmp_path / "events.jsonl"
    monkeypatch.setattr(pipeline, "EVENTS", ev)
    monkeypatch.setattr(pipeline, "HOST", "h1")
    t = "2026-10-31T20:00:00Z"
    now = 1793476800 + 60     # 2026-10-31T20:01:00Z
    rows = [
        dict(key="a", lang="go", stage="start", status="ok", host="h1", ts=t),                     # building: 5
        dict(key="b", lang="rust", stage="start", status="ok", host="h1", ts=t),                   # building rust: 14
        dict(key="c", lang="java", stage="start", status="ok", host="h1", ts=t),
        dict(key="c", lang="java", stage="build", status="ok", host="h1", ts=t),                   # built: 1
        dict(key="d", lang="go", stage="start", status="ok", host="h1", ts=t),
        dict(key="d", lang="go", stage="e2e_before", status="fail", host="h1", ts=t),              # failed: free again
        dict(key="e", lang="go", stage="start", status="ok", host="h2", ts=t),                     # another host
        dict(key="f", lang="go", stage="start", status="ok", host="h1", ts="2026-10-31T10:00:00Z"),  # stale: a killed pool
        dict(key="g", lang="go", stage="start", status="ok", host="h1", ts=t),
        dict(key="g", lang="go", stage="done", status="ok", host="h1", ts=t),
        dict(key="-", lang="-", stage="disk_wait", status="ok", host="h1", ts=t),
    ]
    for r in rows:
        pipeline.jsonl.append(ev, r)
    assert pipeline.reserved_gb(now_ts=now) == 5 + 14 + 1
    assert pipeline.reserved_gb("h2", now_ts=now) == 5
    # a retried key that starts again is in flight again
    pipeline.jsonl.append(ev, dict(key="d", lang="go", stage="start", status="ok", host="h1", ts=t))
    assert pipeline.reserved_gb(now_ts=now) == 5 + 14 + 1 + 5


def test_new_test_that_passes_on_the_test_patch_alone_becomes_a_pass_to_pass(tmp_path):
    b = [("keep", P)]
    a = [("keep", P), ("new_pass", P), ("new_fail", F)]
    g = [("keep", P), ("new_pass", P), ("new_fail", P)]
    f2p, p2p, stats = pipeline.analyse(_e2e_dir(tmp_path, b, a, g))
    assert f2p == ["S::new_fail"] and sorted(p2p) == ["S::keep", "S::new_pass"]
    assert stats["p2p_new_passing"] == 1 and stats["f2p_ambiguous"] == 0 and stats["p2p"] == 2 and stats["f2p"] == 1


def test_e2e_starts_from_an_empty_directory(tmp_path, monkeypatch):
    # a previous attempt's report must not stand in for a step whose docker cp finds nothing
    import pytest
    out = tmp_path / "o"
    out.mkdir()
    (out / "before_junit.xml").write_text("<testsuites><testsuite><testcase classname='S' name='stale'/></testsuite></testsuites>")
    monkeypatch.setattr(pipeline, "docker", _fake_docker({}, None))
    monkeypatch.setattr(pipeline, "event", lambda *a, **k: None)
    with pytest.raises(pipeline.Fail) as e:
        pipeline._e2e("img", out, "t\n", "g\n", "k", None, timeout=5)
    assert e.value.stage == "e2e_before" and not (out / "before_junit.xml").exists()


def test_regate_keeps_a_judge_decision_made_while_the_gate_ran(tmp_path, monkeypatch):
    import json
    reg = tmp_path / "REGISTRY.jsonl"
    prev = {"task_id": "t-1", "status": "validated", "judge": {"passed": True}, "validation": {"e2e": {"f2p_mode": "strict"}}}
    reg.write_text(json.dumps(prev) + "\n")
    tasks = tmp_path / "tasks"
    (tasks / "t-1" / "tests").mkdir(parents=True)
    parse = tmp_path / "verifier"
    parse.mkdir()
    (parse / "parse.py").write_text("# parse")
    monkeypatch.setattr(pipeline, "REGISTRY", reg)
    monkeypatch.setattr(pipeline, "TASKS", tasks)
    monkeypatch.setattr(pipeline, "DG", tmp_path)
    monkeypatch.setattr(pipeline, "LOGS", tmp_path / "logs")
    monkeypatch.setattr(pipeline, "docker", lambda *a, **k: (0, ""))
    monkeypatch.setattr(pipeline, "jit", lambda *a, **k: 0)

    def gate(tid, log):  # the judge fails the task while the gate is running
        with reg.open("a") as f:
            f.write(json.dumps({**prev, "status": "judge_failed", "judge": {"passed": False}}) + "\n")
        return True, {"oracle": 1.0, "nop": 0.0}

    monkeypatch.setattr(pipeline, "gate", gate)
    assert pipeline.regate("t-1", "why") == 0
    last = [json.loads(x) for x in reg.read_text().splitlines()][-1]
    assert last["status"] == "judge_failed" and last["judge"] == {"passed": False}
    assert last["validation"]["gate"] == {"oracle": 1.0, "nop": 0.0} and last["note"] == "why"
    assert last["validation"]["e2e"] == {"f2p_mode": "strict"}

    monkeypatch.setattr(pipeline, "gate", lambda tid, log: (False, {"oracle": 0.0, "nop": 0.0}))
    assert pipeline.regate("t-1", "again") == 1
    assert [json.loads(x) for x in reg.read_text().splitlines()][-1]["status"] == "gate_failed"


def test_harbor_run_without_a_reward_is_repeated(tmp_path, monkeypatch):
    monkeypatch.setattr(pipeline, "GATE", tmp_path / "gate")
    monkeypatch.setattr(pipeline, "HARBOR_INFRA_PAUSE_S", 0)
    calls, rewards = [], [None, None, 1.0]
    monkeypatch.setattr(pipeline, "run", lambda cmd, **k: calls.append(cmd) or (0, ""))
    monkeypatch.setattr(pipeline, "harbor_reward", lambda jobs: rewards.pop(0))
    assert pipeline._harbor("t-1", "oracle", tmp_path / "l.log")[0] == 1.0 and len(calls) == 3
    # a reward of 0 is a verdict, not an infrastructure error; and the tries are bounded
    calls.clear()
    rewards[:] = [0.0]
    assert pipeline._harbor("t-1", "nop", tmp_path / "l.log")[0] == 0.0 and len(calls) == 1
    calls.clear()
    monkeypatch.setattr(pipeline, "harbor_reward", lambda jobs: None)
    assert pipeline._harbor("t-1", "nop", tmp_path / "l.log")[0] is None and len(calls) == pipeline.HARBOR_INFRA_TRIES


def test_env_test_script_is_run_by_sh_like_the_verifier(tmp_path, monkeypatch):
    # the Harbor verifier runs command_test with subprocess shell=True (/bin/sh, no `set -e`); the E2E must not be more permissive
    import langs
    monkeypatch.setattr(pipeline, "DG", Path(__file__).resolve().parent.parent)
    plan = langs.Plan("ruby", "img", "true", "echo hi", "rspec")
    pipeline.write_ctx(tmp_path, plan, "HEAD")
    text = (tmp_path / "task" / "test.sh").read_text()
    assert text.startswith("#!/bin/sh\n") and "set -e" not in text and "bash" not in text and "echo hi" in text
