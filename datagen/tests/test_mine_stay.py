"""mine.py run --stay: after the last rung the run keeps serving boost passes until SIGTERM (ctx.stop) instead of exiting."""
import argparse
import os
import sys
import threading
import time

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import mine  # noqa: E402

REAL_SLEEP = time.sleep


class FakeCtx:
    """Every rung is finished at once (all languages at target or exhausted), as on a rerun after the searches are done."""
    def __init__(self, cfg):
        self.cfg = cfg
        self.stop = threading.Event()
        self.rung = 0
        self.targets = [100, 300, 1000, 2000]
        self.langs = {}
        self.no_search = True
        FakeCtx.last = self

    def rung_finished(self):
        return True


def _cfg(tmp_path, stay, boost_cap=20):
    return argparse.Namespace(data_dir=str(tmp_path), merged_after="", merged_before="", pushed_since="", min_stars=0, min_forks=0,
                              cap=3, workers=1, polluted="rescue", no_search=True, reextract=False, boost_cap=boost_cap, stay=stay)


def _run(monkeypatch, cfg):
    monkeypatch.setattr(mine, "Ctx", FakeCtx)
    monkeypatch.setattr(mine, "setup_logging", lambda cfg, name: None)
    for fn in ("worker", "progress", "boost_refresher", "lang_searcher", "reextract"):
        monkeypatch.setattr(mine, fn, lambda *a, **k: None)
    monkeypatch.setattr(mine.signal, "signal", lambda *a: None)       # pytest runs us off the main thread
    monkeypatch.setattr(mine.time, "sleep", lambda s: REAL_SLEEP(min(s, 0.01)))
    t = threading.Thread(target=mine.cmd_run, args=(cfg,), daemon=True)
    t.start()
    return t


def test_run_without_stay_exits_after_the_last_rung(tmp_path, monkeypatch):
    t = _run(monkeypatch, _cfg(tmp_path, stay=False))
    t.join(5)
    assert not t.is_alive()
    assert FakeCtx.last.rung == 3


def test_run_with_stay_keeps_running_until_stop(tmp_path, monkeypatch):
    t = _run(monkeypatch, _cfg(tmp_path, stay=True))
    t.join(1.0)
    assert t.is_alive(), "--stay must not exit when the last rung is finished"
    assert FakeCtx.last.rung == 3
    FakeCtx.last.stop.set()                                           # what the SIGTERM handler does
    t.join(5)
    assert not t.is_alive()


def test_stay_without_boost_exits_like_before(tmp_path, monkeypatch):
    # nothing to serve without boost passes: --stay with --boost-cap 0 ends as a plain run
    t = _run(monkeypatch, _cfg(tmp_path, stay=True, boost_cap=0))
    t.join(5)
    assert not t.is_alive()


def test_stay_is_a_run_option_and_off_by_default():
    assert mine.build_parser().parse_args(["run", "--stay", "--languages", "scala"]).stay is True
    assert mine.build_parser().parse_args(["run", "--languages", "scala"]).stay is False
