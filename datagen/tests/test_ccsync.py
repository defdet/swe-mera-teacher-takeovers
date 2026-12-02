"""Tests for datagen/ccsync.py (tmp dirs only)."""
import json
import os
import subprocess
import sys
from pathlib import Path

import pytest

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent))
import ccsync as S  # noqa: E402


def can_symlink(tmp_path):
    try:
        os.symlink("x", tmp_path / "_probe")
        os.unlink(tmp_path / "_probe")
        return True
    except (OSError, NotImplementedError):
        return False


def w(p, text="x", mtime=None):
    p.parent.mkdir(parents=True, exist_ok=True)
    p.write_text(text)
    if mtime is not None:
        os.utime(p, ns=(mtime, mtime))
    return p


@pytest.fixture
def dirs(tmp_path):
    s, d = tmp_path / "src", tmp_path / "dst"
    s.mkdir()
    return s, d


def test_first_sync_copies_everything_but_git(dirs):
    s, d = dirs
    w(s / "a.c", "int a;", 1_000_000_000_000_000_000)
    w(s / "sub" / "deep" / "b.h", "b")
    (s / "empty").mkdir()
    w(s / ".git" / "HEAD", "ref")
    w(s / "sub" / ".git" / "keep", "nested .git is copied")      # only SRC/.git is skipped
    assert S.sync(str(s), str(d)) == (3, 0, 0)
    assert (d / "a.c").read_text() == "int a;"
    assert (d / "sub" / "deep" / "b.h").read_text() == "b"
    assert (d / "empty").is_dir()
    assert not (d / ".git").exists()
    assert (d / "sub" / ".git" / "keep").exists()
    assert (d / "a.c").stat().st_mtime_ns == 1_000_000_000_000_000_000        # mtime preserved
    m = json.loads((d / ".swemera-sync.json").read_text())
    assert "a.c" in m["paths"] and "sub/deep/b.h" in m["paths"] and "empty" in m["paths"]
    assert ".git/HEAD" not in m["paths"] and ".git" not in m["paths"]


def test_counts_and_incremental(dirs, capsys):
    s, d = dirs
    w(s / "a", "1")
    w(s / "b", "22")
    assert S.sync(str(s), str(d)) == (2, 0, 0)
    assert S.sync(str(s), str(d)) == (0, 0, 2)
    w(s / "a", "changed!")
    w(s / "c", "3")
    assert S.sync(str(s), str(d)) == (2, 0, 1)
    assert S.main(["ccsync", str(s), str(d)]) == 0
    assert capsys.readouterr().out.strip() == "ccsync: 0 copied, 0 deleted, 3 unchanged"


def test_same_size_different_mtime_is_copied(dirs):
    s, d = dirs
    w(s / "f", "aaaa", 1_000_000_000_000_000_000)
    S.sync(str(s), str(d))
    w(s / "f", "bbbb", 1_100_000_000_000_000_000)                # same size, newer mtime
    assert S.sync(str(s), str(d)) == (1, 0, 0)
    assert (d / "f").read_text() == "bbbb"
    assert (d / "f").stat().st_mtime_ns == 1_100_000_000_000_000_000


@pytest.mark.skipif(os.name == "nt", reason="POSIX modes")
def test_mode_change_is_copied(dirs):
    s, d = dirs
    w(s / "run.sh", "#!/bin/sh")
    S.sync(str(s), str(d))
    os.chmod(s / "run.sh", 0o755)
    assert S.sync(str(s), str(d)) == (1, 0, 0)
    assert os.stat(d / "run.sh").st_mode & 0o777 == 0o755


def test_deletion_via_manifest_and_generated_files_kept(dirs):
    s, d = dirs
    w(s / "src" / "x.c")
    w(s / "src" / "y.c")
    w(s / "old" / "z.c")
    w(s / "keep.c")
    S.sync(str(s), str(d))
    w(d / "configure", "generated")                              # build output / generated: not from SRC
    w(d / "Makefile", "generated")
    w(d / "src" / "x.o", "obj")                                  # build output next to a source file
    w(d / "old" / "built.o", "obj")                              # build output inside a dir that disappears
    (s / "src" / "y.c").unlink()
    (s / "old" / "z.c").unlink()
    (s / "old").rmdir()
    c, dl, u = S.sync(str(s), str(d))
    assert (c, dl) == (0, 2)                                     # y.c and z.c; "old" still holds built.o
    assert not (d / "src" / "y.c").exists() and not (d / "old" / "z.c").exists()
    assert (d / "src" / "x.c").exists() and (d / "keep.c").exists()
    assert (d / "configure").read_text() == "generated" and (d / "Makefile").exists()
    assert (d / "src" / "x.o").exists() and (d / "old" / "built.o").exists()
    # an emptied directory goes away
    (s / "src" / "x.c").unlink()
    (s / "src").rmdir()
    (d / "src" / "x.o").unlink()
    S.sync(str(s), str(d))
    assert not (d / "src").exists()


def test_file_never_in_manifest_is_not_deleted(dirs):
    s, d = dirs
    w(s / "a")
    w(d / "foreign", "mine")
    S.sync(str(s), str(d))
    S.sync(str(s), str(d))
    assert (d / "foreign").read_text() == "mine"


def test_generated_file_overwritten_by_src_file_of_same_name(dirs):
    s, d = dirs
    w(d / "configure", "stale generated")
    w(s / "configure", "committed")
    S.sync(str(s), str(d))
    assert (d / "configure").read_text() == "committed"


def test_type_changes(dirs):
    s, d = dirs
    w(s / "p" / "inner.txt")
    w(s / "q")
    S.sync(str(s), str(d))
    # dir -> file, file -> dir
    (s / "p" / "inner.txt").unlink()
    (s / "p").rmdir()
    w(s / "p", "now a file")
    os.unlink(s / "q")
    w(s / "q" / "child", "now a dir")
    S.sync(str(s), str(d))
    assert (d / "p").is_file() and (d / "p").read_text() == "now a file"
    assert (d / "q").is_dir() and (d / "q" / "child").read_text() == "now a dir"
    assert not (d / "p").is_dir()


def test_symlinks(dirs, tmp_path):
    if not can_symlink(tmp_path):
        pytest.skip("symlinks not permitted on this OS")
    s, d = dirs
    w(s / "real.txt", "r")
    os.symlink("real.txt", s / "link")
    os.symlink("missing-target", s / "dangling")
    os.symlink("sub", s / "dirlink")
    w(s / "sub" / "f")
    S.sync(str(s), str(d))
    assert os.path.islink(d / "link") and os.readlink(d / "link") == "real.txt"
    assert os.path.islink(d / "dangling") and os.readlink(d / "dangling") == "missing-target"
    assert os.path.islink(d / "dirlink")                         # not followed: copied as a link
    assert S.sync(str(s), str(d)) == (0, 0, 5)
    # retarget, then symlink -> regular file, file -> symlink
    os.unlink(s / "link")
    os.symlink("sub/f", s / "link")
    os.unlink(s / "dangling")
    w(s / "dangling", "file now")
    os.unlink(s / "real.txt")
    os.symlink("sub/f", s / "real.txt")
    S.sync(str(s), str(d))
    assert os.readlink(d / "link") == "sub/f"
    assert not os.path.islink(d / "dangling") and (d / "dangling").read_text() == "file now"
    assert os.path.islink(d / "real.txt")
    # removing a link from SRC removes it from DST
    os.unlink(s / "link")
    c, dl, u = S.sync(str(s), str(d))
    assert dl == 1 and not os.path.lexists(d / "link")


def test_corrupt_manifest_is_ignored(dirs):
    s, d = dirs
    w(s / "a")
    d.mkdir()
    (d / ".swemera-sync.json").write_text("{not json")
    w(d / "other", "x")
    assert S.sync(str(s), str(d)) == (1, 0, 0)
    assert (d / "other").exists()
    (d / ".swemera-sync.json").write_text('{"paths": ["../escape", "/abs", 5, "a"]}')
    S.sync(str(s), str(d))
    assert (d / "a").exists()


def test_src_manifest_name_is_not_copied(dirs):
    s, d = dirs
    w(s / ".swemera-sync.json", "from src")
    w(s / "a")
    S.sync(str(s), str(d))
    assert json.loads((d / ".swemera-sync.json").read_text())["paths"] == ["a"]


def test_cli(dirs):
    s, d = dirs
    w(s / "a")
    script = HERE.parent / "ccsync.py"
    r = subprocess.run([sys.executable, str(script), str(s), str(d)], capture_output=True, text=True)
    assert r.returncode == 0 and r.stdout.strip() == "ccsync: 1 copied, 0 deleted, 0 unchanged"
    r = subprocess.run([sys.executable, str(script), str(s)], capture_output=True, text=True)
    assert r.returncode == 2
    r = subprocess.run([sys.executable, str(script), str(s / "nope"), str(d)], capture_output=True, text=True)
    assert r.returncode == 2
    r = subprocess.run([sys.executable, str(script), str(s), str(s / "inside")], capture_output=True, text=True)
    assert r.returncode == 2 and not (s / "inside").exists()


def test_unreadable_entry_does_not_abort(dirs, monkeypatch):
    s, d = dirs
    w(s / "a")
    w(s / "b")
    real = S.shutil.copy2

    def flaky(src, dst, **kw):
        if src.endswith("a"):
            raise PermissionError("denied")
        return real(src, dst, **kw)

    monkeypatch.setattr(S.shutil, "copy2", flaky)
    c, dl, u = S.sync(str(s), str(d))
    assert (d / "b").exists() and c == 1
