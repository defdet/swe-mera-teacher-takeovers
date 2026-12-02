"""Append and read concurrent JSONL records with a per-file writer lock.

The lock keeps write operations ordered. Readers tolerate partial or invalid records.
"""
from __future__ import annotations

import json
import os
import random
import time
from contextlib import contextmanager
from pathlib import Path

STALE_LOCK_S = 30


@contextmanager
def locked(path, timeout: float = 120.0):
    """The mkdir lock of `path` (the one append takes), held for the body."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    lock = path.with_name(path.name + ".lock")
    deadline = time.time() + timeout
    while True:
        try:
            os.mkdir(lock)
            break
        except (FileExistsError, PermissionError):  # Windows: mkdir of a directory whose rmdir is still pending
            try:
                if time.time() - lock.stat().st_mtime > STALE_LOCK_S:
                    os.rmdir(lock)
                    continue
            except OSError:
                pass
            if time.time() > deadline:
                raise TimeoutError(f"lock {lock} held for {timeout}s")
            time.sleep(random.uniform(0.01, 0.12))
    try:
        yield
    finally:
        try:
            os.rmdir(lock)
        except OSError:
            pass


def _write(path: Path, obj: dict) -> None:
    line = json.dumps(obj, ensure_ascii=False) + "\n"
    try:
        data = line.encode()
    except UnicodeEncodeError:
        # a lone surrogate in a string (a name cut out of a log with surrogateescape): written as \udXXX escapes, which stay valid JSON in a valid UTF-8 file and
        # read back as the same string; records without one are byte-identical to before
        data = (json.dumps(obj, ensure_ascii=True) + "\n").encode()
    fd = os.open(str(path), os.O_WRONLY | os.O_APPEND | os.O_CREAT, 0o644)
    try:
        os.write(fd, data)
        os.fsync(fd)
    finally:
        os.close(fd)


def append(path, obj: dict, timeout: float = 120.0) -> None:
    with locked(path, timeout):
        _write(Path(path), obj)


def append_if(path, obj: dict, check, before=None, timeout: float = 120.0) -> bool:
    """Append `obj` only when check(records) is true for the records read under the lock (a writer that appended between the
    caller's read and now is seen); `before()` runs under the lock right before the write.  -> whether it was appended."""
    with locked(path, timeout):
        if not check(read(path)):
            return False
        if before:
            before()
        _write(Path(path), obj)
        return True


def read(path) -> list:
    """All parseable records; NUL runs and torn lines are skipped."""
    path = Path(path)
    if not path.exists():
        return []
    out = []
    for raw in path.read_bytes().replace(b"\x00", b"").splitlines():
        raw = raw.strip()
        if not raw:
            continue
        try:
            out.append(json.loads(raw.decode("utf-8")))
        except ValueError:
            pass
    return out
