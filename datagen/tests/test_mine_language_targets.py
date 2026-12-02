"""Per-language target overrides preserve rung and queue scheduling."""
import os
import sys

import pytest

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import mine  # noqa: E402


def context(tmp_path, extra=()):
    cfg = mine.build_parser().parse_args([
        "run", "--data-dir", str(tmp_path), "--languages", "python,c",
        "--created-to", "2025-05-31", "--boost-cap", "0", *extra,
    ])
    return mine.Ctx(cfg, need_api=False)


def test_override_advances_rungs_and_schedules_existing_queue(tmp_path):
    ctx = context(tmp_path, ["--targets", "1000,4000", "--language-targets", "python=4000,c=2500"])
    py, c = ctx.langs["python"], ctx.langs["c"]
    py.cand_ids.update(str(i) for i in range(2000))
    py._enqueue({"nameWithOwner": "owner/repo"})
    assert ctx.target(py) == 1000
    assert ctx.next_task() is None
    ctx.rung = 1
    assert ctx.target(py) == 4000
    assert ctx.target(c) == 2500
    assert ctx.next_task()[1]["nameWithOwner"] == "owner/repo"


def test_default_caps_are_unchanged(tmp_path):
    ctx = context(tmp_path, ["--targets", "4000"])
    assert ctx.target(ctx.langs["python"]) == mine.rules.LANGS["python"][1]
    assert ctx.target(ctx.langs["c"]) == mine.rules.LANGS["c"][1]


@pytest.mark.parametrize("value", ["python=0", "python=-1", "python=1.5", "python=", "python", "ruby=10", "bogus=10", "python=1,python=2", "python=1,"])
def test_invalid_overrides_rejected(tmp_path, value):
    with pytest.raises(SystemExit, match="invalid --language-targets"):
        context(tmp_path, ["--language-targets", value])
