#!/usr/bin/env python3
"""Mirror SRC into DST for an in-tree build that must not touch SRC (stdlib only, python >= 3.10).

    python3 /opt/swemera/ccsync.py SRC DST

DST becomes a mirror of SRC (without ``SRC/.git``).  A file is copied when it is new or its (size, mtime_ns, mode)
differ from SRC's (``shutil.copy2``, so mtimes carry over and ``make`` sees the same timestamps as in SRC); symlinks
are recreated as symlinks; a file<->directory<->symlink type change is followed.  ``DST/.swemera-sync.json`` lists the
paths that came from SRC: a path in the previous manifest that is gone from SRC is deleted from DST (a directory only
when it is empty); every other path in DST (build outputs, generated ``configure`` / ``Makefile``) is never touched.
Prints ``ccsync: N copied, M deleted, K unchanged`` and exits 0 (2 on a usage error).  Unreadable files are reported on
stderr and skipped.
"""
from __future__ import annotations

import json
import os
import shutil
import stat
import sys

MANIFEST = ".swemera-sync.json"


def _warn(msg: str) -> None:
    print("ccsync: " + msg, file=sys.stderr)


def _lstat(p: str):
    try:
        return os.lstat(p)
    except OSError:
        return None


def _remove(p: str) -> None:
    """Remove whatever is at p (file, symlink or whole directory tree)."""
    st = _lstat(p)
    if st is None:
        return
    if stat.S_ISDIR(st.st_mode):
        shutil.rmtree(p, ignore_errors=True)
        if os.path.lexists(p):
            _chmod_rmtree(p)
    else:
        try:
            os.unlink(p)
        except PermissionError:
            os.chmod(p, 0o600)
            os.unlink(p)


def _chmod_rmtree(p: str) -> None:
    for dp, dns, fns in os.walk(p):
        for n in dns + fns:
            try:
                os.chmod(os.path.join(dp, n), 0o700, follow_symlinks=False)
            except (OSError, NotImplementedError):
                pass
    shutil.rmtree(p, ignore_errors=True)


def scan(src: str) -> list[tuple[str, str]]:
    """[(relative posix path, kind)] top-down; kind is 'd', 'f' or 'l'.  SRC/.git and special files are skipped."""
    out: list[tuple[str, str]] = []
    stack = [""]
    while stack:
        rel = stack.pop()
        try:
            with os.scandir(os.path.join(src, rel) if rel else src) as it:
                entries = sorted(it, key=lambda e: e.name)
        except OSError as e:
            _warn(f"{rel or '.'}: {e}")
            continue
        subdirs = []
        for e in entries:
            r = f"{rel}/{e.name}" if rel else e.name
            if not rel and e.name in (".git", MANIFEST):
                continue
            try:
                if e.is_symlink():
                    out.append((r, "l"))
                elif e.is_dir(follow_symlinks=False):
                    out.append((r, "d"))
                    subdirs.append(r)
                elif e.is_file(follow_symlinks=False):
                    out.append((r, "f"))
            except OSError as ex:
                _warn(f"{r}: {ex}")
        stack.extend(reversed(subdirs))
    return out


def _load_manifest(dst: str) -> list[str]:
    try:
        with open(os.path.join(dst, MANIFEST), encoding="utf-8") as f:
            data = json.load(f)
        paths = data.get("paths", []) if isinstance(data, dict) else []
        return [p for p in paths if isinstance(p, str)]
    except (OSError, ValueError):
        return []


def _save_manifest(dst: str, paths: list[str]) -> None:
    tmp = os.path.join(dst, MANIFEST + ".tmp")
    with open(tmp, "w", encoding="utf-8") as f:
        json.dump({"version": 1, "paths": paths}, f)
    os.replace(tmp, os.path.join(dst, MANIFEST))


def _same_file(s, d) -> bool:
    return (stat.S_ISREG(d.st_mode) and s.st_size == d.st_size and s.st_mtime_ns == d.st_mtime_ns
            and s.st_mode == d.st_mode)


def sync(src: str, dst: str) -> tuple[int, int, int]:
    src, dst = os.path.abspath(src), os.path.abspath(dst)
    os.makedirs(dst, exist_ok=True)
    prev = _load_manifest(dst)
    copied = deleted = unchanged = 0
    entries = scan(src)
    current = {r for r, _ in entries}
    done: list[str] = []
    for rel, kind in entries:
        s_path = os.path.join(src, *rel.split("/"))
        d_path = os.path.join(dst, *rel.split("/"))
        try:
            d = _lstat(d_path)
            if kind == "d":
                if d is not None and not stat.S_ISDIR(d.st_mode):
                    _remove(d_path)
                    d = None
                if d is None:
                    os.mkdir(d_path)
                done.append(rel)
            elif kind == "l":
                target = os.readlink(s_path)
                if d is not None and stat.S_ISLNK(d.st_mode) and os.readlink(d_path) == target:
                    unchanged += 1
                else:
                    if d is not None:
                        _remove(d_path)
                    os.symlink(target, d_path)
                    copied += 1
                done.append(rel)
            else:
                s = os.lstat(s_path)
                if d is not None and _same_file(s, d):
                    unchanged += 1
                else:
                    if d is not None and not stat.S_ISREG(d.st_mode):
                        _remove(d_path)
                    try:
                        shutil.copy2(s_path, d_path, follow_symlinks=False)
                    except PermissionError:
                        if os.path.lexists(d_path):          # a read-only file left by an earlier copy
                            os.chmod(d_path, 0o600)
                            os.unlink(d_path)
                            shutil.copy2(s_path, d_path, follow_symlinks=False)
                        else:
                            raise
                    copied += 1
                done.append(rel)
        except OSError as e:
            _warn(f"{rel}: {e}")
    gone = [p for p in prev if p not in current]
    for rel in sorted(set(gone), key=lambda p: (-p.count("/"), p)):
        if rel.startswith("/") or ".." in rel.split("/"):
            continue
        d_path = os.path.join(dst, *rel.split("/"))
        d = _lstat(d_path)
        if d is None:
            continue
        try:
            if stat.S_ISDIR(d.st_mode):
                os.rmdir(d_path)                             # only when empty: build outputs may live inside
            else:
                os.unlink(d_path)
            deleted += 1
        except OSError:
            pass
    _save_manifest(dst, done)
    return copied, deleted, unchanged


def main(argv: list[str]) -> int:
    if len(argv) != 3:
        print("usage: ccsync.py SRC DST", file=sys.stderr)
        return 2
    src, dst = argv[1], argv[2]
    if not os.path.isdir(src):
        print(f"ccsync: SRC {src} is not a directory", file=sys.stderr)
        return 2
    a, b = os.path.realpath(src), os.path.realpath(dst)
    if a == b or b.startswith(a + os.sep) or a.startswith(b + os.sep):
        print("ccsync: SRC and DST must not contain each other", file=sys.stderr)
        return 2
    try:
        c, d, u = sync(src, dst)
    except OSError as e:
        print(f"ccsync: {e}", file=sys.stderr)
        return 2
    print(f"ccsync: {c} copied, {d} deleted, {u} unchanged")
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv))
