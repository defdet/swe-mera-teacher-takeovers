#!/usr/bin/env python3
"""ccdeps: resolve the system packages a failed C/C++ build is missing (apt package names for the base image's distro).

Host side (imported by pipeline.py in the swemera/datagen-e2e image, python 3.12, stdlib only).

    ccdeps.DISTRO = {"c": "jammy", "cpp": "bookworm"}
    ccdeps.resolve(log_text, lang, testbed_dir, have) -> Repair(apt, cmake, reasons)
    ccdeps.manifest_packages(testbed_dir, lang)       -> list[str]
    ccdeps.prelude(apt, cmake)                        -> Dockerfile lines ("" when both are empty)
    ccdeps.analyze(...)  like resolve, but also returns the signals it could not map (for the smoke check)
    ccdeps.declared_packages(testbed_dir, lang, subdir="", index=None, have=()) -> (packages, reasons, unresolved)
                         static scan of the build files for REQUIRED dependencies, before the first build (see "declared dependencies")

Index (built once, read-only afterwards): `python3 ccdeps.py build-index --distro jammy|bookworm --out DIR` (network; ~6 min
for jammy, 10 s for bookworm) writes DIR/<distro>.sqlite from the distro's Contents-amd64.gz + Packages.gz.  Next to it live
two things copied out of the base image with a throwaway container (not done by build-index):
  DIR/<distro>-cmake-modules/   <- `docker run --rm -v DIR:/out IMAGE sh -c 'cp -r /usr/share/cmake-*/Modules /out/<distro>-cmake-modules'`
  DIR/<distro>-installed.txt    <- `dpkg-query -W -f '${Package}\n'` inside IMAGE (one package name per line)
The index location is $CCDEPS_INDEX or <this dir>/aptindex or $SWE_ROOT/datagen/aptindex or
<project root>/datagen/aptindex.

resolve() is deterministic and conservative: only packages that exist in the distro, never one that is installed in the
base image or already requested (`have`), headers that exist in the checkout are skipped (missing submodule/generated).
"""
import argparse
import bisect
import gzip
import json
import os
import posixpath
import re
import sqlite3
import stat
import sys
import threading
import time
import urllib.request
from collections import namedtuple
from pathlib import Path

DISTRO = {"c": "jammy", "cpp": "bookworm"}
CMAKE_LATEST = "3.31.6"
CMAKE_4 = "4.0.3"
MAX_NEW = 15
DEFAULT_SWE_ROOT = str(Path(__file__).resolve().parent.parent)

# drop: packages of the plan to remove (a parallel boost replaces the default libboost-*; packages whose apt install failed and are not wanted again);
# retry: wanted packages that `swemera: apt failed` in the log says did not install (a network blip): the caller adds them to the plan again.
# conflict: packages the prelude reported as `swemera: apt conflict` (apt cannot install them next to what the image has): dropped, never retried and
# never proposed again (a retry would fail the same way every round).
# cc: the C/C++ compiler to switch to ("clang-16": the image gets that clang as CC/CXX, see prelude), "" = keep the image's.
READ_MAX = 2 << 20   # bytes read from one file of the checkout (build files; _MAX_FILE below is the same bound for what gets scanned)


def read_text_bounded(path, root=None, limit=READ_MAX):
    """Text of the regular file `path` (at most `limit` bytes).  With `root`, a path that resolves outside it (a symlink out of the checkout) is
    refused.  OSError when refused: callers treat it like an unreadable file.  A link to /dev/zero used to be read until memory ran out."""
    try:
        if root is not None:
            rp, rr = os.path.realpath(path), os.path.realpath(root)
            if os.path.commonpath([rp, rr]) != rr:
                raise OSError("outside the checkout: " + str(path))
        with open(path, "rb") as f:
            if not stat.S_ISREG(os.fstat(f.fileno()).st_mode):
                raise OSError("not a regular file: " + str(path))
            return re.sub(r"\r\n?", "\n", f.read(limit).decode("utf-8", "replace"))    # (what read_text's universal newlines gave)
    except ValueError as e:     # commonpath: different drives
        raise OSError(str(e)) from e


Repair = namedtuple("Repair", "apt cmake reasons drop retry cc conflict", defaults=((), (), "", ()))

# ----------------------------------------------------------------------------------------------------------------------
# index building
# ----------------------------------------------------------------------------------------------------------------------

DISTROS = {
    "jammy": dict(
        mirror="http://archive.ubuntu.com/ubuntu",
        suites=["jammy", "jammy-updates", "jammy-security"],
        comps=["main", "restricted", "universe", "multiverse"],
        contents=lambda m, s, c: f"{m}/dists/{s}/Contents-amd64.gz",  # one file for all components
        contents_comps=[None],
    ),
    "bookworm": dict(
        mirror="http://deb.debian.org/debian",
        suites=["bookworm", "bookworm-updates"],
        comps=["main"],
        contents=lambda m, s, c: f"{m}/dists/{s}/{c}/Contents-amd64.gz",
        contents_comps=["main"],
    ),
}

SCHEMA = """
CREATE TABLE IF NOT EXISTS files(kind TEXT, base TEXT, lb TEXT, path TEXT, pkg TEXT);
CREATE TABLE IF NOT EXISTS pkgs(name TEXT PRIMARY KEY, version TEXT, source TEXT, section TEXT, depends TEXT);
CREATE TABLE IF NOT EXISTS provides(virt TEXT, pkg TEXT);
CREATE TABLE IF NOT EXISTS meta(key TEXT PRIMARY KEY, value TEXT);
"""
INDEXES = """
CREATE INDEX IF NOT EXISTS ix_files ON files(kind, lb);
CREATE INDEX IF NOT EXISTS ix_prov ON provides(virt);
"""

_LIBDIRS = {"usr/lib/x86_64-linux-gnu", "usr/lib", "lib/x86_64-linux-gnu", "lib", "usr/lib64", "lib64"}
_LLVMLIB = re.compile(r"^usr/lib/llvm-\d+/lib$")
_BINDIRS = {"usr/bin", "usr/sbin", "bin", "sbin"}
_LLVMBIN = re.compile(r"^usr/lib/llvm-\d+/bin$")
_PYPKG = "usr/lib/python3/dist-packages/"
_ARCHINC = re.compile(r"^usr/lib/(?:x86_64-linux-gnu|llvm-\d+)(?:/[^/]+)*?/include/(.+)$")


def classify(path):
    """Contents path -> (kind, base, stored_path) or None for paths that do not matter."""
    d, _, b = path.rpartition("/")
    if not b:
        return None
    if path.startswith("usr/include/"):
        rel = path[len("usr/include/"):]
        if rel.startswith("c++/") or rel.startswith("x86_64-linux-gnu/c++/"):
            return None
        if rel.startswith("x86_64-linux-gnu/"):
            rel = rel[len("x86_64-linux-gnu/"):]
        return ("inc", b, rel)
    m = _ARCHINC.match(path)
    if m:  # multi-arch / versioned include trees: openmpi/include/mpi.h, wx/include/gtk3-unicode-3.2/wx/setup.h, glib-2.0/include/glibconfig.h
        return ("inc", b, m.group(1))
    if path.startswith(_PYPKG):
        top = path[len(_PYPKG):].split("/")[0]
        if top.endswith((".dist-info", ".egg-info", ".pth", ".pyc")) or top == "__pycache__":
            return None
        top = top.split(".")[0]
        return ("py", top, top) if top else None
    if b.startswith("lib") and (b.endswith(".so") or b.endswith(".a")) and (d in _LIBDIRS or _LLVMLIB.match(d)):
        return ("lib", b, path)
    if d.endswith("/pkgconfig") and b.endswith(".pc") and path.startswith(("usr/", "lib/")):
        return ("pc", b[:-3], path)
    if (b.endswith("Config.cmake") or b.endswith("-config.cmake")) and path.startswith(("usr/", "lib/")):
        return ("cfg", b, path)
    if b.startswith("Find") and b.endswith(".cmake") and path.startswith("usr/"):
        return ("find", b, path)
    if path.startswith("usr/share/aclocal/") and b.endswith(".m4") and d == "usr/share/aclocal":
        return ("m4", b, path)
    if d in _BINDIRS or _LLVMBIN.match(d):
        return ("bin", b, path)
    if "/pgxs/src/test/" in path and b in ("pg_regress", "pg_isolation_regress"):   # PostgreSQL extension test drivers (postgresql-server-dev-NN)
        return ("bin", b, path)
    if path.startswith(("usr/share/", "usr/lib/")) and (b == "Makefile" or b.endswith((".mk", ".xsl", ".dtd", ".cmake"))):
        return ("sys", b, path)   # includable build/support files named by absolute path (/usr/share/selinux/devel/Makefile); Syspath lookups
    return None


def create_schema(conn):
    conn.executescript(SCHEMA)


def ingest_contents(conn, lines):
    """Add rows from `Contents-amd64` text lines ('path   section/pkg,section/pkg')."""
    rows = set()
    for line in lines:
        if isinstance(line, bytes):
            line = line.decode("utf-8", "replace")
        parts = line.rstrip("\n").rsplit(None, 1)
        if len(parts) != 2:
            continue
        c = classify(parts[0])
        if not c:
            continue
        kind, base, p = c
        for pk in parts[1].split(","):
            pk = pk.rsplit("/", 1)[-1].strip()
            if pk:
                rows.add((kind, base, base.lower(), p, pk))
        if len(rows) > 200000:
            conn.executemany("INSERT INTO files VALUES(?,?,?,?,?)", rows)
            rows = set()
    conn.executemany("INSERT INTO files VALUES(?,?,?,?,?)", rows)


def ingest_packages(conn, text):
    """Add rows from a `Packages` file (decoded text); a later call for the same package name overwrites (updates win)."""
    for stanza in text.split("\n\n"):
        f = {}
        key = None
        for ln in stanza.split("\n"):
            if ln[:1] in " \t":
                if key in ("Depends", "Provides") and key in f:
                    f[key] += " " + ln.strip()
                continue
            k, _, v = ln.partition(":")
            key = k
            if k in ("Package", "Version", "Source", "Section", "Depends", "Provides"):
                f[k] = v.strip()
        name = f.get("Package")
        if not name:
            continue
        dep = f.get("Depends", "") if name.endswith("-dev") else ""
        conn.execute("INSERT OR REPLACE INTO pkgs VALUES(?,?,?,?,?)",
                     (name, f.get("Version", ""), f.get("Source", name).split(" ")[0], f.get("Section", ""), dep))
        for pv in f.get("Provides", "").split(","):
            pv = re.sub(r"\s*\(.*?\)", "", pv).strip()
            if pv:
                conn.execute("INSERT INTO provides VALUES(?,?)", (pv, name))


def _open_url(url, tries=4):
    last = None
    for i in range(tries):
        try:
            return urllib.request.urlopen(urllib.request.Request(url, headers={"User-Agent": "ccdeps/1"}), timeout=120)
        except urllib.error.HTTPError as e:
            if e.code == 404:
                raise
            last = e
        except Exception as e:  # noqa: BLE001
            last = e
        time.sleep(3 * (i + 1))
    raise last


def build_index(distro, out_dir, log=print):
    cfg = DISTROS[distro]
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    tmp = out_dir / f"{distro}.sqlite.new"
    if tmp.exists():
        tmp.unlink()
    conn = sqlite3.connect(tmp)
    conn.execute("PRAGMA journal_mode=OFF")
    conn.execute("PRAGMA synchronous=OFF")
    create_schema(conn)
    t0 = time.time()
    for suite in cfg["suites"]:
        for comp in cfg["contents_comps"]:
            url = cfg["contents"](cfg["mirror"], suite, comp)
            try:
                with _open_url(url) as r, gzip.GzipFile(fileobj=r) as gz:
                    ingest_contents(conn, gz)
                log(f"contents {url} ok ({time.time() - t0:.0f}s)")
            except urllib.error.HTTPError as e:
                log(f"contents {url} skipped: HTTP {e.code}")
    # packages: oldest suite first so that updates overwrite
    for suite in cfg["suites"]:
        for comp in cfg["comps"]:
            url = f"{cfg['mirror']}/dists/{suite}/{comp}/binary-amd64/Packages.gz"
            try:
                with _open_url(url) as r:
                    data = gzip.decompress(r.read()).decode("utf-8", "replace")
                ingest_packages(conn, data)
                log(f"packages {url} ok ({time.time() - t0:.0f}s)")
            except urllib.error.HTTPError as e:
                log(f"packages {url} skipped: HTTP {e.code}")
    conn.executescript(INDEXES)
    # contents may list packages that Packages does not (other arch/udeb): drop file rows without a package
    conn.execute("DELETE FROM files WHERE pkg NOT IN (SELECT name FROM pkgs)")
    conn.execute("INSERT OR REPLACE INTO meta VALUES('date', ?)", (time.strftime("%Y-%m-%d"),))
    conn.execute("INSERT OR REPLACE INTO meta VALUES('distro', ?)", (distro,))
    conn.commit()
    n = conn.execute("SELECT count(*) FROM files").fetchone()[0]
    conn.execute("VACUUM")
    conn.close()
    os.replace(tmp, out_dir / f"{distro}.sqlite")
    log(f"index {distro}: {n} file rows, {(out_dir / (distro + '.sqlite')).stat().st_size / 1e6:.0f} MB, {time.time() - t0:.0f}s")


# ----------------------------------------------------------------------------------------------------------------------
# index access
# ----------------------------------------------------------------------------------------------------------------------

def index_dir():
    for c in (os.environ.get("CCDEPS_INDEX"), str(Path(__file__).resolve().parent / "aptindex"),
              os.path.join(os.environ.get("SWE_ROOT", DEFAULT_SWE_ROOT), "datagen", "aptindex"),
              os.path.join(DEFAULT_SWE_ROOT, "datagen", "aptindex")):
        if c and (Path(c)).is_dir():
            return Path(c)
    return None


class Index:
    """Read-only view of <dir>/<distro>.sqlite (+ installed list, cmake module dir); one connection per thread."""

    def __init__(self, path, installed=(), modules_dir=None):
        self.path = str(path)
        self.installed = set(installed)
        self.modules_dir = Path(modules_dir) if modules_dir else None
        self._tl = threading.local()
        self._pkg_cache = {}

    @classmethod
    def open(cls, distro, directory=None):
        d = Path(directory) if directory else index_dir()
        if d is None or not (d / f"{distro}.sqlite").is_file():
            return None
        inst = set()
        f = d / f"{distro}-installed.txt"
        if f.is_file():
            inst = {x.strip() for x in f.read_text().split() if x.strip()}
        return cls(d / f"{distro}.sqlite", inst, d / f"{distro}-cmake-modules")

    def _conn(self):
        c = getattr(self._tl, "c", None)
        if c is None:
            uri = "file:" + self.path.replace("\\", "/").replace("?", "%3f") + "?mode=ro"
            try:
                c = sqlite3.connect(uri, uri=True, check_same_thread=False)
            except sqlite3.OperationalError:
                c = sqlite3.connect(self.path, check_same_thread=False)
            self._tl.c = c
        return c

    def files(self, kind, name):
        """rows (path, pkg) of `kind` whose lowercase basename is `name` (lowercased here)."""
        return self._conn().execute("SELECT path, pkg FROM files WHERE kind=? AND lb=?", (kind, name.lower())).fetchall()

    def has_pkg(self, name):
        r = self._pkg_cache.get(name)
        if r is None:
            r = self._conn().execute("SELECT 1 FROM pkgs WHERE name=?", (name,)).fetchone() is not None
            self._pkg_cache[name] = r
        return r

    def provides(self, virt):
        return [r[0] for r in self._conn().execute("SELECT pkg FROM provides WHERE virt=?", (virt,))]

    def version(self, name):
        r = self._conn().execute("SELECT version FROM pkgs WHERE name=?", (name,)).fetchone()
        return r[0] if r else ""

    def depends(self, name):
        r = self._conn().execute("SELECT depends FROM pkgs WHERE name=?", (name,)).fetchone()
        return r[0] if r else ""

    def like_pkgs(self, pattern):
        return [r[0] for r in self._conn().execute("SELECT name FROM pkgs WHERE name LIKE ?", (pattern,))]


# ----------------------------------------------------------------------------------------------------------------------
# package choice
# ----------------------------------------------------------------------------------------------------------------------

_BAN = re.compile(r"(-dbg|-dbgsym|-cross|-doc|-examples)$|^(gccgo|docker\.io$|podman-docker$|docker-compose$)|^(nvidia-|cuda|texlive-full|libreoffice|ubuntu-|linux-|lib32|libx32)|-cross-|^(lib)?(wine|newlib)|^(gcc-|g\+\+-|binutils-)?mingw|^(gcc|g\+\+)-\d+-.*(arm|aarch|riscv|mips|ppc|s390|alpha|hppa|sh4|sparc|m68k|x86-64-linux-gnux32|i686)")
_VER = re.compile(r"\d+\.\d+|-\d+(-|$)")


def banned(p):
    return bool(_BAN.search(p))


# alternatives that exclude each other: the usual choice wins ties (heimdal-dev conflicts with libkrb5-dev, ...)
PREFERRED = {"libkrb5-dev", "libssl-dev", "libcurl4-openssl-dev", "libmariadb-dev", "libpcre3-dev", "default-jdk-headless",
             "libopenmpi-dev", "libjpeg-dev", "libblas-dev", "liblapack-dev", "libncurses-dev", "libgl-dev", "libglib2.0-dev",
             "libsqlite3-dev", "libreadline-dev", "libtbb-dev", "libhdf5-dev", "libfreetype-dev", "libjack-jackd2-dev"}


# Providers of the same thing that cannot be installed together (`apt-get install -s libiodbc2-dev unixodbc-dev` -> "held broken packages" in
# rewive/swe-mera-c:v3, 2026-11-10; the same for the other groups), the usual one first.  Ctx.add keeps one of a group: the earlier in this order.
EXCLUSIVE = (("unixodbc-dev", "libiodbc2-dev"),
             ("libcurl4-openssl-dev", "libcurl4-gnutls-dev", "libcurl4-nss-dev"),
             ("libkrb5-dev", "heimdal-dev"),
             ("libmariadb-dev", "libmysqlclient-dev"),
             ("libjack-jackd2-dev", "libjack-dev"))


def exclusive_group(pkg):
    """the tuple of mutually exclusive alternatives that `pkg` belongs to, or None"""
    for g in EXCLUSIVE:
        if pkg in g:
            return g
    return None


def _pref_key(name, want_dev):
    return (0 if (not want_dev or name.endswith("-dev")) else 1, 0 if name in PREFERRED else 1,
            1 if _VER.search(name) else 0, len(name), name)


def _promote(ix, name):
    """libboost-system1.74-dev -> libboost-system-dev when that meta package exists and depends on it."""
    for cand in {re.sub(r"-?\d+(?:\.\d+)+|-\d+(?=-|$)", "", name),
                 re.sub(r"(\d+)(?:\.\d+)+", r"\1", name)}:
        if cand != name and ix.has_pkg(cand) and re.search(r"(?:^|[ ,|])" + re.escape(name) + r"(?:[ (,|]|$)", ix.depends(cand)):
            return cand
    return name


_llvm_cache = {}


def llvm_major(ix):
    """major version of the distro's default LLVM (what `llvm-dev` depends on), '' when unknown"""
    k = id(ix)
    if k not in _llvm_cache:
        m = re.search(r"llvm-(\d+)-dev", ix.depends("llvm-dev") or "")
        _llvm_cache[k] = m.group(1) if m else ""
    return _llvm_cache[k]


class Ctx:
    def __init__(self, ix, lang, testbed, have):
        self.ix, self.lang = ix, lang
        self.testbed = testbed
        self.have = set(have or ())
        self.apt = []          # new packages in discovery order
        self.reasons = []
        self.unresolved = []   # (signal text)
        self.cmake = ""
        self.cc = ""           # a compiler switch (clang-NN) this log asks for
        self.ld = []           # link-library markers ("ld:unwind", see LINK_LIBS) this log asks for: they travel in the plan's apt tuple, next to the packages
        self.need = ""
        self._tb = None
        self._mods = None
        self.extra = {}            # basename(lowercase) -> [paths] of files the test / gold patch adds: not in the checkout (the base commit), but not missing
        self.exact_headers = False  # header(): accept only an exact path or a single package (E2E repair: the headers of the patches are unknown)

    # -- checkout inspection ------------------------------------------------------------------------------------
    def tb_index(self):
        """basename(lowercase) -> [relative paths] of the checkout (cached)."""
        if self._tb is None:
            self._tb = {}
            if self.testbed and os.path.isdir(self.testbed):
                for root, dirs, files in os.walk(self.testbed):
                    dirs[:] = [d for d in dirs if d != ".git"]
                    rel = os.path.relpath(root, self.testbed).replace("\\", "/")
                    for f in files:
                        self._tb.setdefault(f.lower(), []).append(f if rel == "." else rel + "/" + f)
        return self._tb

    def tb_has(self, relpath):
        rel = relpath.lower()
        base = rel.rsplit("/", 1)[-1]
        for p in list(self.tb_index().get(base, ())) + list(self.extra.get(base, ())):
            if p.lower().endswith(rel):
                return True
        return False

    def set_extra_files(self, paths):
        self.extra = {}
        for p in paths or ():
            p = str(p).replace("\\", "/")
            self.extra.setdefault(p.rsplit("/", 1)[-1].lower(), []).append(p)

    def find_module(self, name):
        """text of Find<name>.cmake from the checkout or the image's module dir, or None"""
        fn = f"Find{name}.cmake".lower()
        for p in self.tb_index().get(fn, ())[:3]:
            try:
                return read_text_bounded(Path(self.testbed) / p, self.testbed)
            except OSError:
                pass
        md = self.ix.modules_dir
        if md and md.is_dir():
            if self._mods is None:
                self._mods = {f.name.lower(): f for f in md.glob("Find*.cmake")}
            f = self._mods.get(fn)
            if f:
                return f.read_text(errors="replace")
        return None

    # -- adding --------------------------------------------------------------------------------------------------
    def satisfied(self, pk):
        return bool(pk & self.ix.installed or pk & self.have or pk & set(self.apt))

    def choose(self, pkgs, want_dev=True):
        """pick one package out of those providing a needed file -> ('add', pkg) / ('present', None) / ('none', None)"""
        pk = {p for p in pkgs if not banned(p)}
        if self.need:  # loose lookups (bare dependency names) only accept packages that carry the name
            pk = {p for p in pk if self.need in p.lower()}
        if not pk:
            return "none", None
        if self.satisfied(pk):
            old = pk & (self.ix.installed | self.have)
            if old:
                self.unresolved.append("already-present:" + ",".join(sorted(old))[:100])
            return "present", None
        major = llvm_major(self.ix)

        def key(p):
            promoted = _promote(self.ix, p)
            k = _pref_key(p, want_dev)
            llvm = 0 if (not major or not re.match(r"^(lib)?(llvm|clang|mlir|lld|liblld|libmlir)", p)
                         or re.search(rf"(?<!\d){major}(?!\d)", p)) else 1
            # unversioned names and versioned ones that have a default-version meta package come first
            return (k[0], k[1], llvm, 0 if (promoted != p or not _VER.search(p)) else 1) + k[2:]
        return "add", _promote(self.ix, sorted(pk, key=key)[0])

    def add(self, pkg, why):
        if pkg in self.apt or pkg in self.have or pkg in self.ix.installed:
            return False
        if not self.ix.has_pkg(pkg) or banned(pkg):
            return False
        grp = exclusive_group(pkg)
        if grp:
            mine = [a for a in self.apt if a in grp and a != pkg]
            if any(h in grp for h in self.have) or any(grp.index(a) < grp.index(pkg) for a in mine):
                # a package of the plan, or a more usual alternative found earlier, wins: asking for both fails the install (psqlodbc: unixodbc-dev + libiodbc2-dev)
                self.reasons.append(f"{why} -> {pkg} skipped: excludes {', '.join(a for a in list(self.have & set(grp)) + mine)}")
                return False
            for a in mine:      # the usual alternative asked for later replaces the unusual one
                self.apt.remove(a)
                self.reasons.append(f"{a} replaced by {pkg}: they exclude each other")
        self.apt.append(pkg)
        self.reasons.append(f"{why} -> {pkg}")
        return True

    def add_named(self, names, why):
        """curated package names: add those that exist in this distro; True when something was added/present"""
        ok = False
        for n in names:
            if n in self.ix.installed or n in self.have or n in self.apt:
                if n not in self.apt:
                    self.unresolved.append(f"already-present:{n} ({why[:50]})")
                ok = True
            elif self.add(n, why):
                ok = True
        return ok

    # -- lookups ------------------------------------------------------------------------------------------------
    def by_file(self, kind, name, why, want_dev=True, accept=None, loose_ok=True):
        rows = self.ix.files(kind, name)
        if accept:
            rows = [r for r in rows if accept(r[0])]
        if not rows:
            return False
        st, p = self.choose([r[1] for r in rows], want_dev)
        if st == "present":
            return True
        if st == "add":
            return self.add(p, why)
        return False

    def header(self, h, why):
        """map an #include path to a package; returns True if resolved (added or already present)"""
        h = h.strip().lstrip("./")
        if not h or self.tb_has(h):
            return False
        rows = self.ix.files("inc", h.rsplit("/", 1)[-1])
        exact = [r for r in rows if r[0] == h]
        sfx = [r for r in rows if r[0].endswith("/" + h)]
        for tier in (exact, sfx):
            if tier:
                pk = {r[1] for r in tier}
                if len(pk) > 6 or (self.exact_headers and tier is sfx and len(pk) > 1):
                    return False
                st, p = self.choose(pk)
                if st == "present":
                    return True
                if st == "add":
                    return self.add(p, f"{why} (header {h})")
        return False

    def library(self, name, why):
        """-lfoo / find_library NAMES foo"""
        name = re.sub(r"\.(so|a)(\.[\d.]*)?$", "", name)
        base = name if name.startswith("lib") else "lib" + name
        for ext in (".so", ".a"):
            rows = self.ix.files("lib", base + ext)
            if rows:
                st, p = self.choose([r[1] for r in rows])
                if st == "present":
                    return True
                if st == "add":
                    return self.add(p, f"{why} (library {base}{ext})")
        return False

    def pc(self, name, why):
        name = name.strip()
        rows = self.ix.files("pc", name)
        if not rows and name.endswith(".pc"):
            rows = self.ix.files("pc", name[:-3])
        if not rows:
            return False
        st, p = self.choose([r[1] for r in rows])
        if st == "present":
            return True
        if st == "add":
            return self.add(p, f"{why} (pkg-config {name}.pc)")
        return False

    def program(self, name, why):
        name = name.strip()
        if not name or "/" in name:
            return False
        if name in ("erl", "erlc", "escript", "erl_call"):   # erlang-base lacks inets, ssl, public_key, ... (esqlite: `{undef,[{inets,start,[],[]}`): the full OTP metapackage
            return self.add_named(["erlang"], f"{why} (program {name}: erlang-base is not enough for the OTP applications)")
        rows = self.ix.files("bin", name)
        if name in PGXS_PROGRAMS and (not rows or name == "pg_config"):   # pg_config is shipped by libpq-dev too, but an extension needs the server headers and PGXS: the newest
            # postgresql-server-dev-NN (it depends on libpq-dev); the others are missing from an index built before the pgxs rule of classify()
            vers = sorted((int(m.group(1)) for m in (re.match(r"^postgresql-server-dev-(\d+)$", n) for n in self.ix.like_pkgs("postgresql-server-dev-%")) if m))
            rows = [("", f"postgresql-server-dev-{vers[-1]}")] if vers else rows
        if not rows:
            return False
        st, p = self.choose([r[1] for r in rows], want_dev=False)
        if st == "present":
            return True
        if st == "add":
            return self.add(p, f"{why} (program {name})")
        return False

    def syspath(self, path, why):
        """absolute system path named by an error (/usr/share/selinux/devel/Makefile) -> the package that ships it (Contents path, exact match)"""
        p = path.strip().lstrip("/")
        if not p or p.startswith(("usr/include/", "opt/", "testbed/", "tmp/", "home/")):
            return False
        base = p.rsplit("/", 1)[-1]
        for kind in ("sys", "bin"):
            rows = [r for r in self.ix.files(kind, base) if r[0] == p]
            if rows:
                st, pk = self.choose([r[1] for r in rows], want_dev=False)
                if st == "present":
                    return True
                if st == "add":
                    return self.add(pk, f"{why} (file /{p})")
                return False
        for rx, names in PATH_PKGS:   # paths the index does not hold (built before the sys rule of classify())
            m = re.match(rx, p)
            if m:
                return self.add_named([n.format(*m.groups()) for n in names], f"{why} (file /{p})")
        return False

    def cfg(self, filename, pkgname, why):
        """CMake config file `filename` for find_package(pkgname) in a directory CMake searches"""
        pn = pkgname.lower()

        def ok(path):
            rel = path.split("/", 1)[1] if "/" in path else path
            m = re.match(r"^(?:lib/x86_64-linux-gnu|lib64|lib|share)/(?:cmake/)?([^/]+)/(?:(?:cmake|CMake)/)?[^/]+$", rel) \
                or re.match(r"^([^/]+)/(?:cmake|CMake)/[^/]+$", rel)
            return bool(m) and m.group(1).lower().startswith(pn[:max(3, len(pn))].lower()) if pn else bool(m)

        rows = self.ix.files("cfg", filename)
        tier = [r for r in rows if ok(r[0])]
        if not tier:
            return False
        st, p = self.choose([r[1] for r in tier])
        if st == "present":
            return True
        if st == "add":
            return self.add(p, f"{why} (config {filename})")
        return False

    def guess(self, name, why):
        """last resort: libNAME-dev / NAME-dev that exist"""
        n = re.sub(r"[^a-z0-9.+-]", "", name.lower().replace("_", "-"))
        if not n or len(n) < 2:
            return False
        cands = [f"lib{n}-dev", f"{n}-dev"] if not n.startswith("lib") else [f"{n}-dev", f"{n[3:]}-dev"]
        for c in cands:
            if self.ix.has_pkg(c):
                if c in self.ix.installed or c in self.have:
                    return True
                return self.add(c, f"{why} (name guess)")
        return False

    def generic(self, name, why):
        """try every kind of file for a bare dependency name"""
        n = name.strip()
        if not n:
            return False
        low = n.lower()
        for fn in (lambda: self.pc(low, why), lambda: self.pc("lib" + low, why),
                   lambda: self.pc(low.replace("_", "-"), why),
                   lambda: self.cfg(f"{n}Config.cmake", n, why), lambda: self.cfg(f"{low}-config.cmake", n, why),
                   lambda: self._need(low, self.library, low, why), lambda: self._need(low, self.header, f"{low}.h", why),
                   lambda: self.program(low, why), lambda: self.guess(low, why)):
            if fn():
                return True
        return False

    def clang_major(self):
        """the newest clang-NN of the distro (0 = none).  Installing it and pointing CC/CXX at it is the toolchain switch of last resort: Debian 12
        has gcc 12 but clang 13-16 and 19, Ubuntu 22.04 gcc 9-12 and clang 11-15."""
        vers = [int(m.group(1)) for n in self.ix.like_pkgs("clang-%") for m in [re.match(r"^clang-(\d+)$", n)] if m]
        return max(vers) if vers else 0

    def clang(self, why, libcxx=False):
        """switch the build to the distro's newest clang (+ libc++ when the project asks for -stdlib=libc++); False when already switched or
        when the distro has none.  The switch is recorded in self.cc (-> Plan.cc -> `ENV CC=clang-NN CXX=clang++-NN` in the prelude)."""
        if any(h.startswith("cc:") for h in self.have):
            return False
        n = self.clang_major()
        if not n or not self.ix.has_pkg(f"clang-{n}"):
            return False
        self.cc = f"clang-{n}"
        self.add(self.cc, why)
        if libcxx:
            for p in (f"libc++-{n}-dev", f"libc++abi-{n}-dev"):
                self.add(p, why)
        return True

    def pymodule(self, top, why):
        """Python module `top` (import name) -> the package that ships it (Contents), else python3-<name>; True when added or present"""
        rows = self.ix.files("py", top)
        ok = False
        if rows:
            st, p = self.choose([r[1] for r in rows], want_dev=False)
            ok = st == "present" or (st == "add" and self.add(p, why))
        if not ok:
            n = "python3-" + top.lower().replace("_", "-")
            ok = self.ix.has_pkg(n) and (self.add(n, why) or n in self.ix.installed or n in self.have)
        return ok

    def named_thing(self, name, why):
        """a bare name a configure error blames (`FUSE`, `S-Lang`, `pg_config`): curated list, then the exact files of that name (pkg-config module,
        library, program), with and without hyphens; no name guessing"""
        low = name.lower()
        for c in dict.fromkeys((low, low.replace("-", ""), low.replace("-", "_"))):
            if CURATED.get(c) and self.add_named(CURATED[c], why):
                return True
            if self.pc(c, why) or self.pc("lib" + c, why) or self._need(c, self.library, c, why) or self.program(c, why):
                return True
        return False

    def perl_module(self, mod, why):
        """Perl module IPC::Run -> libipc-run-perl"""
        n = "lib" + re.sub(r"[^a-z0-9]+", "-", mod.lower()).strip("-") + "-perl"
        return self.add_named([n], why) if self.ix.has_pkg(n) else False

    def _need(self, low, fn, arg, why):
        self.need = re.sub(r"^lib", "", low)
        try:
            return fn(arg, why)
        finally:
            self.need = ""


# ----------------------------------------------------------------------------------------------------------------------
# curated knowledge
# ----------------------------------------------------------------------------------------------------------------------

# FPHSA / find_package name (lowercase) -> packages (those missing in the distro are ignored)
CURATED = {
    "bison": ["bison"], "flex": ["flex"], "perl": ["perl"], "gperf": ["gperf"], "swig": ["swig"], "nasm": ["nasm"],
    "yasm": ["yasm"], "m4": ["m4"], "git": ["git"], "patch": ["patch"], "ccache": ["ccache"], "ninja": ["ninja-build"],
    "doxygen": ["doxygen"], "sphinx": ["python3-sphinx"], "valgrind": ["valgrind"], "cppcheck": ["cppcheck"],
    "clangformat": ["clang-format"], "clang-format": ["clang-format"], "clangtidy": ["clang-tidy"],
    "gtest": ["libgtest-dev"], "googletest": ["libgtest-dev", "libgmock-dev"], "gmock": ["libgmock-dev"],
    "benchmark": ["libbenchmark-dev"], "catch2": ["catch2"], "doctest": ["doctest-dev"], "cmocka": ["libcmocka-dev"],
    "check": ["check"], "cunit": ["libcunit1-dev"], "criterion": [],
    "lua": ["liblua5.4-dev"], "tbb": ["libtbb-dev"], "hdf5": ["libhdf5-dev"], "pkgconfig": ["pkg-config"],
    "threads": [], "openmp": [], "cuda": [], "cudatoolkit": [], "hip": [], "vulkan": ["libvulkan-dev"],
    "opengl": ["libgl-dev", "libglu1-mesa-dev", "libegl-dev"], "glut": ["freeglut3-dev"], "glew": ["libglew-dev"],
    "glfw3": ["libglfw3-dev"], "glfw": ["libglfw3-dev"], "sdl2": ["libsdl2-dev"], "sdl": ["libsdl2-dev"],
    "java": ["default-jdk-headless"], "jni": ["default-jdk-headless"],
    "llvm": ["llvm-dev"], "clang": ["libclang-dev", "clang"], "mlir": ["libmlir-dev", "mlir-tools"],
    "lld": ["lld", "liblld-dev"], "polly": [],
    "mpi": ["libopenmpi-dev", "openmpi-bin"], "mpi_c": ["libopenmpi-dev", "openmpi-bin"],
    "mpi_cxx": ["libopenmpi-dev", "openmpi-bin"], "blas": ["libblas-dev"], "lapack": ["liblapack-dev"],
    "lapacke": ["liblapacke-dev"], "fftw": ["libfftw3-dev"], "fftw3": ["libfftw3-dev"], "gsl": ["libgsl-dev"],
    "openssl": ["libssl-dev"], "ssl": ["libssl-dev"], "libssl": ["libssl-dev"], "crypto": ["libssl-dev"],
    "zlib": ["zlib1g-dev"], "bzip2": ["libbz2-dev"], "lzma": ["liblzma-dev"], "zstd": ["libzstd-dev"],
    "lz4": ["liblz4-dev"], "snappy": ["libsnappy-dev"], "brotli": ["libbrotli-dev"],
    "curl": ["libcurl4-openssl-dev"], "libcurl": ["libcurl4-openssl-dev"], "libevent": ["libevent-dev"],
    "libuv": ["libuv1-dev"], "libzmq": ["libzmq3-dev"], "zeromq": ["libzmq3-dev"], "cppzmq": ["cppzmq-dev"],
    "protobuf": ["libprotobuf-dev", "protobuf-compiler"], "grpc": ["libgrpc++-dev", "protobuf-compiler-grpc", "libprotobuf-dev", "protobuf-compiler"],
    "cholmod": ["libsuitesparse-dev"], "umfpack": ["libsuitesparse-dev"], "klu": ["libsuitesparse-dev"],
    "spqr": ["libsuitesparse-dev"], "amd": ["libsuitesparse-dev"], "colamd": ["libsuitesparse-dev"],
    "camd": ["libsuitesparse-dev"], "ccolamd": ["libsuitesparse-dev"], "cxsparse": ["libsuitesparse-dev"],
    "ldl": ["libsuitesparse-dev"], "btf": ["libsuitesparse-dev"], "suitesparse": ["libsuitesparse-dev"],
    "suitesparse_config": ["libsuitesparse-dev"], "suitesparseconfig": ["libsuitesparse-dev"], "mpfr": ["libmpfr-dev"],
    "gmp": ["libgmp-dev"], "mpreal": ["libmpfrc++-dev", "libmpfr-dev"], "eigen3": ["libeigen3-dev"], "eigen": ["libeigen3-dev"],
    "glm": ["libglm-dev"], "png": ["libpng-dev"], "jpeg": ["libjpeg-dev"], "tiff": ["libtiff-dev"],
    "freetype": ["libfreetype-dev"], "harfbuzz": ["libharfbuzz-dev"], "fontconfig": ["libfontconfig-dev"],
    "libxml2": ["libxml2-dev"], "libxslt": ["libxslt1-dev"], "expat": ["libexpat1-dev"], "yaml": ["libyaml-dev"],
    "yaml-cpp": ["libyaml-cpp-dev"], "sqlite3": ["libsqlite3-dev"], "sqlite": ["libsqlite3-dev"],
    "pcre": ["libpcre3-dev"], "pcre2": ["libpcre2-dev"], "icu": ["libicu-dev"], "readline": ["libreadline-dev"],
    "curses": ["libncurses-dev"], "ncurses": ["libncurses-dev"], "ncursesw": ["libncurses-dev"],
    "intl": [], "iconv": [], "libiconv": [], "gettext": ["gettext"], "uuid": ["uuid-dev"], "pam": ["libpam0g-dev"],
    "alsa": ["libasound2-dev"], "pulseaudio": ["libpulse-dev"], "pulse": ["libpulse-dev"], "jack": ["libjack-jackd2-dev"],
    "libusb": ["libusb-1.0-0-dev"], "usb": ["libusb-1.0-0-dev"], "udev": ["libudev-dev"], "dbus": ["libdbus-1-dev"],
    "glib": ["libglib2.0-dev"], "glib2": ["libglib2.0-dev"], "gtk3": ["libgtk-3-dev"], "gtk2": ["libgtk2.0-dev"],
    "wxwidgets": ["libwxgtk3.2-dev", "libwxgtk3.0-gtk3-dev", "wx-common"], "wx": ["libwxgtk3.2-dev", "libwxgtk3.0-gtk3-dev"],
    "libwebsockets": ["libwebsockets-dev"], "gnutls": ["libgnutls28-dev"], "kerberos": ["libkrb5-dev"],
    "krb5": ["libkrb5-dev"], "gssapi": ["libkrb5-dev"], "mysql": ["libmysqlclient-dev"], "mysqlclient": ["libmysqlclient-dev"],
    "postgresql": ["libpq-dev"], "libpq": ["libpq-dev"], "ffmpeg": ["libavcodec-dev", "libavformat-dev", "libavutil-dev", "libswscale-dev", "libswresample-dev"],
    "opencv": ["libopencv-dev"], "tinyxml2": ["libtinyxml2-dev"], "fmt": ["libfmt-dev"], "spdlog": ["libspdlog-dev"],
    "nlohmann_json": ["nlohmann-json3-dev"], "nlohmann-json": ["nlohmann-json3-dev"], "jsoncpp": ["libjsoncpp-dev"],
    "cjson": ["libcjson-dev"], "pugixml": ["libpugixml-dev"], "absl": ["libabsl-dev"], "abseil": ["libabsl-dev"],
    "re2": ["libre2-dev"], "gflags": ["libgflags-dev"], "glog": ["libgoogle-glog-dev"], "libunwind": ["libunwind-dev"],
    "cares": ["libc-ares-dev"], "c-ares": ["libc-ares-dev"], "libcares": ["libc-ares-dev"], "nghttp2": ["libnghttp2-dev"],
    "libnghttp3": [], "msgpack": ["libmsgpack-dev"], "msgpackc": ["libmsgpack-dev"], "msgpack-c": ["libmsgpack-dev"],
    "msgpackc-cxx": ["libmsgpack-dev"], "xxhash": ["libxxhash-dev"], "s2": [], "h3": [], "kytea": [], "opus": ["libopus-dev"],
    "ogg": ["libogg-dev"], "vorbis": ["libvorbis-dev"], "flac": ["libflac-dev"], "sndfile": ["libsndfile1-dev"],
    "portaudio": ["portaudio19-dev"], "openal": ["libopenal-dev"], "libcap": ["libcap-dev"], "libseccomp": ["libseccomp-dev"],
    "libffi": ["libffi-dev"], "libedit": ["libedit-dev"], "tcmalloc": ["libgoogle-perftools-dev"],
    "gperftools": ["libgoogle-perftools-dev"], "libprofiler": ["libgoogle-perftools-dev"], "libtcmalloc": ["libgoogle-perftools-dev"],
    "jemalloc": ["libjemalloc-dev"], "boost": None, "x11": None, "python": None, "python3": None, "python2": None,
    "pythoninterp": None, "pythonlibs": None, "pythonlibsnew": None, "qt5": None, "qt6": None, "qt4": None, "qt": None,
    "ecm": ["extra-cmake-modules"], "extra-cmake-modules": ["extra-cmake-modules"],
    "antlr": ["libantlr4-runtime-dev", "antlr4"], "antlr4": ["libantlr4-runtime-dev", "antlr4"], "antlr4-runtime": ["libantlr4-runtime-dev"],
    "googlehash": ["libsparsehash-dev"], "sparsehash": ["libsparsehash-dev"], "ogre": ["libogre-1.12-dev", "libogre-dev"],
    "libpq++": ["libpqxx-dev"], "libpqxx": ["libpqxx-dev"], "arrow": [], "tabixpp": [], "freeimage": ["libfreeimage-dev"],
    "vtk": ["libvtk9-dev", "libvtk7-dev"], "pcl": ["libpcl-dev"], "ceres": ["libceres-dev"], "assimp": ["libassimp-dev"],
    "bullet": ["libbullet-dev"], "box2d": ["libbox2d-dev"], "tinyobjloader": ["libtinyobjloader-dev"], "ftxui": ["libftxui-dev"],
    "zlib-ng": [], "lttng-ust": ["liblttng-ust-dev"], "systemd": ["libsystemd-dev"], "libsystemd": ["libsystemd-dev"],
    "wayland": ["libwayland-dev"], "egl": ["libegl-dev"], "gles2": ["libgles-dev"], "xkbcommon": ["libxkbcommon-dev"],
    "libgcrypt": ["libgcrypt20-dev"], "gcrypt": ["libgcrypt20-dev"], "sodium": ["libsodium-dev"], "libsodium": ["libsodium-dev"],
    "argp": [], "cap": ["libcap-dev"], "elf": ["libelf-dev"], "libelf": ["libelf-dev"], "dw": ["libdw-dev"], "libdw": ["libdw-dev"],
    "numa": ["libnuma-dev"], "libnuma": ["libnuma-dev"], "rdkafka": ["librdkafka-dev"], "hiredis": ["libhiredis-dev"],
    "libmicrohttpd": ["libmicrohttpd-dev"], "openjpeg": ["libopenjp2-7-dev"], "webp": ["libwebp-dev"], "libwebp": ["libwebp-dev"],
    "giflib": ["libgif-dev"], "gif": ["libgif-dev"], "cairo": ["libcairo2-dev"], "pango": ["libpango1.0-dev"],
    "poppler": ["libpoppler-dev", "libpoppler-cpp-dev"], "gdal": ["libgdal-dev"], "geos": ["libgeos-dev"], "proj": ["libproj-dev"],
    "netcdf": ["libnetcdf-dev"], "yamlcpp": ["libyaml-cpp-dev"], "libyaml": ["libyaml-dev"],
}

X11_COMPS = {"x11": "libx11-dev", "xext": "libxext-dev", "xrandr": "libxrandr-dev", "xinerama": "libxinerama-dev",
             "xcursor": "libxcursor-dev", "xi": "libxi-dev", "xrender": "libxrender-dev", "xft": "libxft-dev",
             "xxf86vm": "libxxf86vm-dev", "xkbcommon": "libxkbcommon-dev", "xt": "libxt-dev", "xmu": "libxmu-dev",
             "xpm": "libxpm-dev", "xfixes": "libxfixes-dev", "xdamage": "libxdamage-dev", "xcomposite": "libxcomposite-dev",
             "xtst": "libxtst-dev", "xss": "libxss-dev", "xshape": "libxext-dev", "xkb": "libx11-dev", "xaw": "libxaw7-dev",
             "xau": "libxau-dev", "xdmcp": "libxdmcp-dev", "xrandr": "libxrandr-dev", "xv": "libxv-dev", "xcb": "libxcb1-dev",
             "xkblib": "libx11-dev", "xdmcp": "libxdmcp-dev", "ice": "libice-dev", "sm": "libsm-dev", "xmuu": "libxmu-dev"}

OPENGL_COMPS = {"gl": "libgl-dev", "glu": "libglu1-mesa-dev", "egl": "libegl-dev", "glx": "libglx-dev", "gles2": "libgles-dev",
                "gles3": "libgles-dev", "opengl": "libopengl-dev", "glut": "freeglut3-dev"}

# test drivers of PostgreSQL extension builds (pgxs): the newest postgresql-server-dev-NN
PGXS_PROGRAMS = {"pg_regress", "pg_isolation_regress", "pg_config"}
# absolute paths -> packages, for index files that predate the sys rule of classify() ({0} = regex group 1)
PATH_PKGS = [(r"usr/share/selinux/devel/", ["selinux-policy-dev"]),
             (r"usr/lib/postgresql/(\d+)/lib/pgxs/", ["postgresql-server-dev-{0}"]),
             (r"usr/share/(?:xml|sgml)/docbook/stylesheet/docbook-xsl", ["docbook-xsl"])]

# `Could not find a package configuration file provided by "X"` / dependency names that are not file lookups
CFG_ALIAS = {"ecm": "extra-cmake-modules"}

# autoconf macros -> aclocal file (lowercase) that defines them
M4_MACROS = {
    "AM_GNU_GETTEXT": "gettext.m4", "AM_GNU_GETTEXT_VERSION": "gettext.m4", "AM_ICONV": "iconv.m4", "AM_NLS": "nls.m4",
    "AM_PO_SUBDIRS": "po.m4", "PKG_CHECK_MODULES": "pkg.m4", "PKG_PROG_PKG_CONFIG": "pkg.m4", "PKG_CHECK_VAR": "pkg.m4",
    "PKG_CHECK_EXISTS": "pkg.m4", "PKG_INSTALLDIR": "pkg.m4", "GTK_DOC_CHECK": "gtk-doc.m4", "LT_INIT": "libtool.m4",
    "LT_PREREQ": "ltoptions.m4", "AC_PROG_LIBTOOL": "libtool.m4", "AC_LIBTOOL_DLOPEN": "libtool.m4", "AM_PATH_PYTHON": None,
    "AM_PATH_GLIB_2_0": "glib-2.0.m4", "AM_PATH_GTK_2_0": "gtk-2.0.m4", "AM_PATH_GTK_3_0": "gtk-3.0.m4", "AM_PATH_SDL": "sdl.m4",
    "AM_PATH_SDL2": "sdl2.m4", "AM_PATH_XML2": "libxml.m4", "AM_PATH_LIBGCRYPT": "libgcrypt.m4", "AM_PATH_GPG_ERROR": "gpg-error.m4",
    "AC_LIB_LINKFLAGS": "lib-link.m4", "AM_LANGINFO_CODESET": "lib-ld.m4", "GOBJECT_INTROSPECTION_CHECK": "introspection.m4",
    "GOBJECT_INTROSPECTION_REQUIRE": "introspection.m4", "GLIB_GSETTINGS": "gsettings.m4", "YELP_HELP_INIT": "yelp.m4",
    "IT_PROG_INTLTOOL": "intltool.m4", "AC_PROG_INTLTOOL": "intltool.m4", "GETTEXT_PACKAGE": "gettext.m4",
    "AM_GLIB_GNU_GETTEXT": "glib-gettext.m4", "GNOME_COMPILE_WARNINGS": None, "AC_CHECK_PROG": None,
    "SYSTEMD_ENABLE": None, "APR_FIND_APR": None, "PHP_ADD_INCLUDE": None, "CHECK_ARGS": None,
}


# ----------------------------------------------------------------------------------------------------------------------
# log parsing
# ----------------------------------------------------------------------------------------------------------------------

_ATTEMPT = re.compile(r"^=== swemera build_env attempt.*$", re.M)
_ANSI = re.compile(r"\x1b\[[0-9;]*[A-Za-z]")
_SKIP_VERS = re.compile(r"\s*(?:\(?[<>=!~]+\s*[\w.:~+-]+\)?|\bv?\d[\w.]*)$")


def last_attempt(text):
    ms = list(_ATTEMPT.finditer(text))
    return text[ms[-1].end():] if ms else text


def cmake_errors(text):
    """flattened messages of 'CMake Error' blocks (message lines are indented by two spaces)"""
    out = []
    lines = text.split("\n")
    i = 0
    while i < len(lines):
        if lines[i].startswith("CMake Error"):
            j = i + 1
            buf = []
            while j < len(lines) and (lines[j].startswith("  ") or (not lines[j].strip() and j + 1 < len(lines) and lines[j + 1].startswith("  "))):
                buf.append(lines[j].strip())
                j += 1
            out.append((lines[i], " ".join(b for b in buf if b)))
            i = j
        else:
            i += 1
    return out


def strip_version(s):
    s = s.strip()[:200].strip("'\"")    # a package name / version: bounded, the split below is quadratic on a long run of blanks
    s = re.split(r"(?<!\s)\s*(?:[<>=!~]+|\bor\b)", s)[0].strip()
    return s


# ----------------------------------------------------------------------------------------------------------------------
# CMake Find-module analysis
# ----------------------------------------------------------------------------------------------------------------------

_KW = {"NAMES", "PATHS", "HINTS", "PATH_SUFFIXES", "DOC", "REQUIRED", "QUIET", "NO_DEFAULT_PATH", "NO_CMAKE_PATH",
       "NO_CMAKE_ENVIRONMENT_PATH", "NO_SYSTEM_ENVIRONMENT_PATH", "NO_CMAKE_SYSTEM_PATH", "NO_PACKAGE_ROOT_PATH",
       "CMAKE_FIND_ROOT_PATH_BOTH", "ONLY_CMAKE_FIND_ROOT_PATH", "NO_CMAKE_FIND_ROOT_PATH", "NAMES_PER_DIR", "ENV",
       "PATH_SUFFIX", "VALIDATOR", "REGISTRY_VIEW", "IMPORTED_TARGET", "GLOBAL", "NO_CMAKE_INSTALL_PREFIX"}
_FIND_CMD = re.compile(r"\b(find_path|find_library|find_file|find_program|pkg_check_modules|pkg_search_module|pkg_check_modules)\s*\(([^()]*(?:\([^()]*\)[^()]*)*)\)", re.I)


def _stem(var):
    v = var.upper()
    v = re.sub(r"(_LIBRARY_RELEASE|_LIBRARY_DEBUG|_LIBRARIES|_LIBRARY|_LIBS|_LIB|_INCLUDE_DIRS|_INCLUDE_DIR|_INCLUDE_PATH|_INCLUDES|_INCLUDE|_EXECUTABLE|_PROGRAM|_DIRS|_DIR|_PATH|_ROOT)$", "", v)
    return v


def parse_module(text):
    """-> list of dict(cmd, var, names, suffixes) for the find_* / pkg_check_modules calls of a Find module"""
    text = re.sub(r"#\[(=*)\[.*?\]\1\]", "", text, flags=re.S)
    text = "\n".join(ln.split("#", 1)[0] if '"' not in ln else ln for ln in text.split("\n"))
    out = []
    for m in _FIND_CMD.finditer(text):
        cmd = m.group(1).lower()
        toks = []
        for t in re.findall(r'"[^"]*"|[^\s"]+', m.group(2)):
            toks.append(t.strip('"'))
        if not toks:
            continue
        if cmd.startswith("pkg_"):
            mods = [t for t in toks[1:] if t.upper() not in _KW and t.upper() not in ("REQUIRED", "QUIET", "IMPORTED_TARGET", "GLOBAL", "NO_CMAKE_PATH", "NO_CMAKE_ENVIRONMENT_PATH") and "$" not in t]
            mods = [strip_version(x) for x in mods]
            out.append(dict(cmd=cmd, var=toks[0], names=[x for x in mods if x and re.match(r"^[\w.+-]+$", x)], suffixes=[]))
            continue
        var = toks[0]
        names, suffixes, mode = [], [], None
        for t in toks[1:]:
            u = t.upper()
            if u in ("NAMES", "NAMES_PER_DIR"):
                mode = "n" if u == "NAMES" else mode
                continue
            if u in ("PATH_SUFFIXES", "PATH_SUFFIX"):
                mode = "s"
                continue
            if u in _KW:
                mode = "x"
                continue
            if mode is None:
                mode = "n"  # positional names right after the variable
            if "$" in t:
                continue
            for part in t.split(";"):
                if mode == "n" and part:
                    names.append(part)
                elif mode == "s" and part:
                    suffixes.append(part.strip("/"))
        out.append(dict(cmd=cmd, var=var, names=names, suffixes=suffixes))
    return out


def resolve_module(cx, modname, missing_vars, why):
    """resolve the files a Find<modname>.cmake looks for; returns True if it could name something"""
    text = cx.find_module(modname)
    if text is None:
        return False
    cmds = parse_module(text)
    if not cmds:
        return False
    stems = {_stem(v) for v in missing_vars if v}
    sel = [c for c in cmds if _stem(c["var"]) in stems or any(s and (s in _stem(c["var"]) or _stem(c["var"]) in s) and len(_stem(c["var"])) > 2 for s in stems)]
    if not sel:
        sel = cmds
    done = False
    for c in sel:
        kind = c["cmd"]
        got = False
        if kind.startswith("pkg_"):
            for n in c["names"]:
                if cx.pc(n, why):
                    got = True
                    break
        elif kind in ("find_path", "find_file"):
            for n in c["names"]:
                cands = [n] + [f"{s}/{n}" for s in c["suffixes"]]
                if any(cx.header(x, why) for x in cands):
                    got = True
                    break
        elif kind == "find_library":
            for n in c["names"]:
                if cx.library(n, why):
                    got = True
                    break
        elif kind == "find_program":
            for n in c["names"]:
                if cx.program(n, why):
                    got = True
                    break
        done = done or got
    return done


# ----------------------------------------------------------------------------------------------------------------------
# per-signal handlers
# ----------------------------------------------------------------------------------------------------------------------

def _boost(cx, why, comps, vars_):
    names = []
    for c in comps:
        c = c.lower()
        c = re.sub(r"^boost[_-]", "", c)
        c = re.sub(r"^boost_(.*)_library.*$", r"\1", c)
        if c in ("include_dir", "includedir", "boost_include_dir", "headers", "boost", "dir", "version", "boost_dir"):
            continue
        names.append(c)
    ok = cx.add_named(["libboost-dev"], why)
    for c in names:
        if not re.match(r"^[a-z0-9_]+$", c):
            continue
        n = "libboost-" + c.replace("_", "-") + "-dev"
        if cx.ix.has_pkg(n):
            ok = cx.add_named([n], why + f" (component {c})") or ok
    return ok


def _qt(cx, why, major, comps):
    pre = f"Qt{major}"
    base = {"5": "qtbase5-dev", "6": "qt6-base-dev", "4": "libqt4-dev"}[major]
    ok = cx.add_named([base], why)
    for c in comps:
        c = re.sub(r"_DIR$|^Qt\d?::?", "", c)
        if not c or c.lower() in ("qt5", "qt6", "qt"):
            continue
        if c.startswith(pre):
            c = c[len(pre):]
        if not re.match(r"^[A-Za-z0-9]+$", c):
            continue
        n = pre + c
        ok = cx.cfg(f"{n}Config.cmake", n, why) or ok
        if cx.ix.has_pkg(f"qt{major}-{c.lower()}-dev"):
            pass
    return ok


def _python(cx, why, comps, vars_):
    ok = False
    joined = " ".join(list(comps) + list(vars_)).lower()
    if "numpy" in joined:
        ok = cx.add_named(["python3-numpy"], why) or ok
    if re.search(r"include|development|librar|libs|embed", joined) or not joined:
        ok = cx.add_named(["python3-dev"], why) or ok
    if "interpreter" in joined or "executable" in joined or not ok:
        ok = cx.add_named(["python3"], why) or ok
    return ok


def _x11(cx, why, comps, vars_):
    ok = False
    toks = [t for t in list(comps) + list(vars_)]
    found = False
    for t in toks:
        t = re.sub(r"^X11_", "", t)
        t = re.sub(r"(_LIB|_LIBRARY|_INCLUDE_PATH|_INCLUDE_DIR|_FOUND|_LIBRARIES)$", "", t)
        t = re.sub(r"^X11_", "", t)
        k = t.lower()
        pkgn = X11_COMPS.get(k)
        if not pkgn and re.match(r"^x[a-z0-9]+$", k) and cx.ix.has_pkg(f"lib{k}-dev"):
            pkgn = f"lib{k}-dev"
        if pkgn:
            found = True
            ok = cx.add_named([pkgn], why + f" ({t})") or ok
    if not found:
        ok = cx.add_named(["libx11-dev"], why)
    return ok


def _opengl(cx, why, comps, vars_):
    toks = [t.lower() for t in list(comps) + list(vars_)]
    sel = set()
    for t in toks:
        for k, v in OPENGL_COMPS.items():
            if re.search(r"(^|[_\W])" + k + r"($|[_\W])", t):
                sel.add(v)
    if "glu" in " ".join(toks) and "libglu1-mesa-dev" not in sel:
        sel.add("libglu1-mesa-dev")
    if not sel:
        sel = {"libgl-dev"}
    return cx.add_named(sorted(sel), why)


def _boost_versions(ix):
    out = []
    for n in ix.like_pkgs("libboost1.%-all-dev"):
        m = re.match(r"^libboost(1\.\d+)-all-dev$", n)
        if m:
            out.append((_vkey(m.group(1)), m.group(1), n))
    return sorted(out)


def _boost_newer(cx, req, why_msg):
    """FindBoost says the distro's boost is too old: use a parallel libboost1.NN-all-dev when the distro has one >= req"""
    for vk, v, n in _boost_versions(cx.ix):
        if vk >= _vkey(req)[:2]:
            return cx.add_named([n], f"Boost >= {req} required")
    return False


def handle_module(cx, name, missing, why, extra_text=""):
    """a `find_package(NAME)` failure with a list of missing variables/components"""
    low = name.lower()
    vars_ = [m for m in missing if m]
    if any(re.match(r"^(Java|JAVA|JNI)_", v) for v in vars_) and low not in ("java", "jni"):
        cx.add_named(["default-jdk-headless"], why + " (needs Java)")
    if low == "boost":
        return _boost(cx, why, vars_ + re.findall(r"\bboost_([a-z0-9_]+)", extra_text), vars_)
    if low in ("qt5", "qt6", "qt4", "qt"):
        major = low[-1] if low[-1].isdigit() else "5"
        return _qt(cx, why, major, vars_)
    if low in ("python", "python3", "python2", "pythoninterp", "pythonlibs", "pythonlibsnew") or re.match(r"^python3?[._]", low):
        return _python(cx, why, vars_, vars_)
    if low == "x11":
        return _x11(cx, why, vars_, vars_)
    if low == "opengl":
        return _opengl(cx, why, vars_, vars_)
    if low == "doxygen":
        names = ["doxygen"] + (["graphviz"] if any("dot" in v.lower() for v in vars_) else [])
        return cx.add_named(names, why)
    m = re.match(r"^(qt[56])(\w+)$", low)
    if m:
        return _qt(cx, why, m.group(1)[-1], [name[3:]])
    if low.startswith("boost_") or low.startswith("boost-"):
        return _boost(cx, why, [low], [])
    if low == "mlir":
        n = llvm_major(cx.ix)
        return cx.add_named([f"libmlir-{n}-dev", f"mlir-{n}-tools"] if n else ["libmlir-dev"], why)
    if low == "mpi" or low.startswith("mpi_"):
        return cx.add_named(CURATED["mpi"], why)
    cur = CURATED.get(low)
    if cur is not None:
        if cur:
            return cx.add_named(cur, why)
        cx.unresolved.append(f"no apt package for {name}")
        return False
    # generic: the find module's own find_path/find_library/pkg_check_modules calls
    if resolve_module(cx, name, vars_, why):
        return True
    return cx.generic(name, why)


UNKNOWN_CMD = {"catch_discover_tests": ["catch2"], "doctest_discover_tests": ["doctest-dev"], "pybind11_add_module": ["pybind11-dev"],
               "pkg_check_modules": ["pkg-config"], "pkg_search_module": ["pkg-config"], "pkg_get_variable": ["pkg-config"],
               "swig_add_library": ["swig"], "swig_add_module": ["swig"], "gtest_add_tests": ["libgtest-dev"], "cuda_add_library": []}
UNKNOWN_CMD_PREFIX = [("ecm_", ["extra-cmake-modules"]), ("qt5_", ["qtbase5-dev"]), ("qt6_", ["qt6-base-dev"]), ("qt_add_", ["qt6-base-dev"]),
                      ("kde_", ["extra-cmake-modules"]), ("boost_", [])]

STOP_NAMES = {"the", "a", "an", "any", "required", "compiler", "version", "package", "file", "to", "source", "sources", "with",
              "nvcc", "cuda", "git", "target", "module", "path", "directory", "dir", "include", "library", "libraries", "executable",
              "program", "config", "configuration", "variable", "option", "your", "this", "such", "valid", "suitable", "supported",
              "rustup", "usable", "working", "matching", "appropriate", "location", "in", "for", "at", "of", "and", "or", "not", "is", "are"}


# the variables of CMake's `... set to NOTFOUND` error: the suffix says what the project looked for (header, library, program)
_NF_SUFFIX = re.compile(r"(?:_INCLUDE_DIRS|_INCLUDE_DIR|_INCLUDE_PATH|_INCLUDES|_INCLUDE|_INC_DIR|_LIBRARY_RELEASE|_LIBRARY_DEBUG|_LIBRARIES|_LIBRARY|"
                        r"_LIBS|_LIB|_EXECUTABLE|_PROGRAM)$", re.I)
# stems that name no package: project/CMake-internal variables
_NF_SKIP = {"CMAKE", "BUILD", "SOURCE", "BINARY", "INSTALL", "PROJECT", "OUTPUT", "TEST", "TESTS", "PACKAGE", "GENERATED", "CURRENT", "THIS",
            "LOCAL", "EXTRA", "EXTERNAL", "SYSTEM", "TARGET", "DEFAULT", "CUSTOM", "USER", "PATH", "EXE", "BIN", "DOC", "DOCS", "SRC", "DEPS"}


def notfound_stems(text):
    """-> [(STEM, [variables])] from CMake's `The following variables are used in this project, but they are set to NOTFOUND.` lists.  Only
    variables that look like an include dir / library / program count (`FOO_INCLUDE_DIR`, `FOO_LIBRARY`, `FOO_EXECUTABLE`), grouped by FOO."""
    out = {}
    lines = text.split("\n")
    for i, ln in enumerate(lines):
        if "but they are set to NOTFOUND" not in ln:
            continue
        for ln2 in lines[i + 1:i + 80]:
            if not ln2.strip():
                break
            if ln2[0] in " \t" or ln2.startswith(("Please set", "CMake ", "--")):   # `used as include directory ...`, `linked by target ...`
                continue
            name = re.sub(r"(?<!\s)\s*\(ADVANCED\)$", "", ln2.strip()).rsplit("/", 1)[-1]
            m = _NF_SUFFIX.search(name)
            if not re.match(r"^[A-Za-z][A-Za-z0-9_]*$", name):
                continue
            if not m:   # a bare library variable: LIBHOGWEED, LIBGTEST (find_library(LIBHOGWEED hogweed))
                if re.match(r"^LIB[A-Z0-9]+$", name) and name not in _NF_SKIP:
                    out.setdefault(name, []).append(name)
                continue
            stem = name[:m.start()].upper()
            if len(stem) < 2 or stem in _NF_SKIP or stem.startswith("CMAKE_"):
                continue
            if name not in out.setdefault(stem, []):
                out[stem].append(name)
    return list(out.items())


# A configure that succeeds but leaves the tests out because a package is missing (gauxc: "GauXC Tests were ENABLED but HDF5 was not FOUND.  Skipping Tests"):
# one log line that has a test word, says the tests are skipped / disabled / not built, and names what was not found.
_TEST_WORD = re.compile(r"(?i)\b(?:tests?|testing|unit[- ]tests?)\b")
_TEST_SKIPPED = re.compile(r"(?i)\bskipp(?:ed|ing)\b|\bdisabl(?:ed|ing)\b|\bnot (?:be )?(?:built|enabled|run|compiled)\b|\bwill not\b|\bwon't\b")
_NAME_WORD = re.compile(r"[A-Za-z][\w+.-]*")
_WORD_PUNCT = "'\"`.,;:()[]"
_FIND_PHRASES = (("could", "not", "find"), ("cannot", "find"), ("unable", "to", "find"), ("failed", "to", "find"), ("missing",))
# the cache variables a FPHSA "(missing: GTEST_LIBRARY GTEST_INCLUDE_DIR)" lists are paths of the package, not packages
_VAR_SUFFIXES = ("_LIBRARY", "_LIBRARIES", "_EXECUTABLE", "_PROGRAM", "_INCLUDE_DIR", "_INCLUDE_DIRS", "_INCLUDE_PATH", "_INCLUDES", "_DIR", "_PATH", "_ROOT")


def _is_cache_var(n):
    return re.fullmatch(r"[A-Z0-9_]+", n) is not None and n.endswith(_VAR_SUFFIXES)
# words after "no" that are not a package ("no need to", "no such file", "no longer found")
_NO_NOT_NAME = {"need", "such", "longer", "more", "other", "further", "tests", "test", "testing", "effect", "way", "matter", "support", "reason", "problem",
                "errors", "error", "warnings", "match", "matches", "files", "file", "version", "versions", "the", "a", "any", "one", "all"}


def _not_found_names(line):
    """Names a log line says were not found, from its words (no regex over the free text, so nothing can backtrack): `X [was|is|were|could|has] not [be] [been] found`
    and `could not find|cannot find|unable to find|failed to find|missing [the|a] [library|package] X`."""
    raw = line.split()
    words = [w.strip(_WORD_PUNCT).lower() for w in raw]
    out = []

    def name(i):
        m = _NAME_WORD.match(raw[i].strip(_WORD_PUNCT)) if 0 <= i < len(raw) else None
        return m.group(0) if m else None
    for i, w in enumerate(words):
        if w == "not":
            j = i + 1
            if j < len(words) and words[j] == "be":
                j += 1
            if j < len(words) and words[j] == "been":
                j += 1
            if j < len(words) and words[j] == "found":
                k = i - 1
                if k >= 0 and words[k] in ("was", "is", "were", "could", "has"):
                    k -= 1
                if k >= 2 and words[k - 1] == "by" and words[k - 2] == "required":
                    pass        # pkg-config's "Package 'X', required by 'virtual:world', not found": X is taken at the word "package" below
                else:
                    n = name(k)
                    if n:
                        out.append(n)
        elif w == "package" and i + 3 < len(words) and words[i + 2] == "required" and words[i + 3] == "by":
            n = name(i + 1)
            if n:
                out.append(n)
        elif w == "no":
            # "no CUnit found", "no GTest, skipping tests", "(no GTest)", "no cmocka found,": the word after "no" ends in punctuation or is followed by "found"
            j = i + 1
            if j + 1 < len(words) and words[j] in ("library", "package"):
                j += 1
            n = name(j)
            if n and n.lower() not in _NO_NOT_NAME and (
                    (j + 1 < len(words) and words[j + 1] == "found") or raw[j][-1] in ",;)" or raw[i].startswith("(") or j + 1 == len(words)):
                out.append(n)
        for ph in _FIND_PHRASES:
            if tuple(words[i:i + len(ph)]) == ph:
                j = i + len(ph)
                if j < len(words) and words[j] in ("the", "a"):
                    j += 1
                if j < len(words) and words[j] in ("library", "package"):
                    j += 1
                n = name(j)
                if n and not (ph == ("missing",) and _is_cache_var(n)):
                    out.append(n)
    return out
_NOT_A_PACKAGE = STOP_NAMES | {"tests", "test", "testing", "it", "them", "they", "found", "dependency", "dependencies", "packages", "framework", "headers",
                               "all", "some", "one", "many", "no", "enabled", "installed", "unit", "optional", "was", "were", "has", "could"}


def test_skip_packages(line):
    """the package names a configure-log line blames for skipping the tests, [] when the line is not such a message"""
    if len(line) > 600 or not _TEST_WORD.search(line) or not _TEST_SKIPPED.search(line):
        return []
    # a check gated on a tool that is not about running the project's tests (valgrind / memcheck, clang-format, lint, tidy, coverage, docs ...): no repair
    # switches such a suite on.  The words are langs._NON_TEST's, applied to the package name and to the two words in front of "tests" ("memcheck tests",
    # "format check test"), not to the whole line (a hint like "see docs/" or "(install cmocka)" says nothing); doctest is a test framework, not DOC.
    try:
        from langs import _NON_TEST
    except ImportError:
        _NON_TEST = None

    def non_test(text):
        return bool(_NON_TEST and _NON_TEST.search(re.sub(r"[^A-Za-z0-9]+", "_", re.sub(r"(?i)doctest", "dt", text)).upper()))
    words = re.findall(r"[\w-]+", line)
    for i, w in enumerate(words):
        if w.lower() in ("test", "tests", "testing") and non_test("_".join(words[max(0, i - 2):i])):
            return []
    out = []
    for n in _not_found_names(line):
        n = n.strip(".")
        if len(n) > 2 and n.lower() not in _NOT_A_PACKAGE and n not in out and not non_test(n):
            out.append(n)
    return out


_CFG_PY = re.compile(r"(?i)python(?: ?\d)? modules? [`'\"]?([A-Za-z_][\w.]*)[`'\"]? (?:is |was )?(?:not (?:available|found|installed|present)|missing)")
_CFG_LEAD = re.compile(r"(?i)(?:no |missing |can'?t find |cannot find |could ?n[o']t find |unable to find |failed to find )(?:the |a |an )?(?:(?:development )?(?:files? |headers? |libraries |library |package |program |tool |executable )(?:for |of )?)?[`'\"]?([A-Za-z][\w+.-]*)")
_CFG_NF = re.compile(r"(?i)\bnot (?:be )?(?:found|available|installed|present|detected)\b|\bmissing\b")
_CFG_FILLER = frozenset("development devel dev library libraries header headers file files package program tool executable support is was were could".split())
_CFG_NOT_NAMES = {"acceptable", "suitable", "usable", "working", "valid", "your", "such", "enough", "sufficient", "any", "some", "this", "that", "these", "those",
                  "libraries", "library", "headers", "header", "development", "devel", "c", "c++", "cxx", "c99", "c11", "compiler", "cpp", "preprocessor", "make", "program",
                  "tool", "tools", "usable", "version", "path", "support", "files", "file"}


def cfg_error_names(line):
    """-> [(kind, name)] a free-text `configure: error:` line blames, from its first words only: ('pymodule', 'pexpect') for `Python module pexpect is not
    available`; ('thing', 'S-Lang') for `S-Lang >= 2.0.0 library not found`; ('thing', 'FUSE') for `Can't find FUSE`; ('thing', 'pg_config') for
    `could not find pg_config, set PG_CONFIG or PATH`.  [] when the line names nothing it recognises (the resolvers then see the other signals)."""
    line = line.strip()[:300]
    m = _CFG_PY.match(line)
    if m:
        return [("pymodule", m.group(1).split(".")[0])]
    m = _CFG_LEAD.match(line)
    if m and line[m.end():m.end() + 1] != "/":      # (`unable to locate required header sys/x.h` is the header handler's, not a name)
        n = m.group(1).strip(".")
        if len(n) > 1 and n.lower() not in STOP_NAMES and n.lower() not in _CFG_NOT_NAMES and not re.search(r"\.(?:h|hh|hpp|hxx|c|cc|cpp)$", n):
            return [("thing", n)]
    # `NAME [>= 2.0.0] [library|headers|...] not found`: the name is the first word, nothing but versions and such filler words stands before the verdict
    # (words, not a regex over the free text: nothing backtracks)
    m = _CFG_NF.search(line)
    if m:
        words = line[:m.start()].split()
        if words and all(w.lower() in _CFG_FILLER or re.fullmatch(r"[<>=!]+|[\d.]+(?:[,;])?", w) for w in words[1:]):
            n = words[0].strip("`'\".,:;()[]")
            if re.fullmatch(r"[A-Za-z][\w+.-]*", n) and len(n) > 1 and n.lower() not in STOP_NAMES and n.lower() not in _CFG_NOT_NAMES:
                return [("thing", n)]
    return []


# libunwind's exported names: `_U<arch>_*` (generic) and `_UL<arch>_*` (local unwinding), the unw_* functions the macros of <libunwind.h> map to.
# The architecture names are libunwind's own (`_Unwind_Resume` of libgcc must not match, hence the list).
UNWIND_ARCHS = "x86_64|x86(?!_64)|aarch64|arm|ppc64|ppc32|mips|s390x|riscv|loongarch64|hppa|ia64|sh|tilegx"
# `_U<arch>_*` other than getcontext (which libunwind.so itself defines) is the generic API of the target library: libunwind-<arch>.so (measured in the cpp image:
# a shared library built without UNW_LOCAL_ONLY needs -lunwind -lunwind-x86_64, with it -lunwind alone)
UNWIND_GENERIC = r"undefined reference to [`']_U(" + UNWIND_ARCHS + r")_(?!getcontext\b)\w+"
UNWIND_UNDEF = (r"undefined reference to [`']_UL?(?:" + UNWIND_ARCHS + r")_\w+"
                r"|undefined reference to [`']unw_(?:init_local|init_remote|step|get_reg|set_reg|get_proc_name|get_proc_info|getcontext|backtrace|resume|is_signal_frame)\b")
LINK_LIBS = {"unwind": "-lunwind"}      # marker "ld:<name>" -> the switch the image's LDFLAGS carries


def link_switch(name):
    """the linker switch of the marker `ld:<name>`: LINK_LIBS, or -lunwind-<arch> for `unwind-<arch>`; "" for a name that is neither"""
    m = re.fullmatch(r"unwind-(" + UNWIND_ARCHS + ")", name)
    return LINK_LIBS.get(name) or (f"-l{name}" if m else "")


def run_signals(cx, text):
    ix = cx.ix
    seen = set()

    def once(key):
        if key in seen:
            return False
        seen.add(key)
        return True

    # ---- CMake: FPHSA ----
    for head, msg in cmake_errors(text):
        for m in re.finditer(r"Could NOT find ([\w+.-]+?)(?::|\s|$)(?:\s*\(missing:\s*([^)]*)\))?", msg):
            name = m.group(1)
            if not once(("fphsa", name)):
                continue
            if "unsuitable version" in msg or "Found unsuitable" in msg:
                mv = re.search(r'required is at\s+least "?(\d+\.\d+(?:\.\d+)?)', msg)
                if name.lower() == "boost" and mv and _boost_newer(cx, mv.group(1), msg):
                    continue
                cx.unresolved.append(f"version:{name} (unsuitable version installed)")
                continue
            missing = (m.group(2) or "").split()
            missing = [x for x in missing if x not in ("(found", "version")]
            why = f"Could NOT find {name}" + (f" (missing: {' '.join(missing[:4])})" if missing else "")
            if not handle_module(cx, name, missing, why, msg):
                cx.unresolved.append(f"cmake-module:{name}")
        m = re.search(r"Could not find the following Boost libraries:\s*(.*?)(?: No Boost libraries were found| Some \(but not all\)|$)", msg)
        if m and once(("boostlibs", m.group(1))):
            comps = re.findall(r"boost_([a-z0-9_]+)", m.group(1))
            if not _boost(cx, "Could not find Boost libraries " + " ".join(comps), comps, []):
                cx.unresolved.append("cmake-module:Boost")
        m = re.search(r'provided by "([\w+.-]+)" with any of the following names:\s*(.*?)\s*Add the installation prefix', msg)
        if m:
            pkgname = m.group(1)
            names = m.group(2).split()
            if once(("cfg", pkgname)):
                why = f'No CMake config for "{pkgname}"'
                alias = CFG_ALIAS.get(pkgname.lower())
                cur = CURATED.get(pkgname.lower())
                ok = False
                if alias and cx.add_named([alias], why):
                    ok = True
                elif cur and cx.add_named(cur, why):
                    ok = True
                for n in names:
                    if ok:
                        break
                    ok = cx.cfg(n, pkgname, why)
                if not ok:
                    # Find module of the same name (from a package), curated table, or name guess
                    ok = handle_module(cx, pkgname, [], why)
                if not ok:
                    cx.unresolved.append(f"cmake-config:{pkgname}")
        elif re.search(r"Could not find a package configuration file", msg):
            m2 = re.search(r'provided by "([\w+.-]+)"', msg)
            if m2 and once(("cfg", m2.group(1))):
                if not handle_module(cx, m2.group(1), [], f'No CMake config for "{m2.group(1)}"'):
                    cx.unresolved.append(f"cmake-config:{m2.group(1)}")
        # Qt's own component failure: `Failed to find Qt component "Svg".` (Qt6Config.cmake found, Qt6SvgConfig.cmake not)
        qtm = re.search(r'Qt(\d)Config\.cmake|package "Qt(\d)"|Qt(\d)_FOUND', msg)
        for m in re.finditer(r'Failed to find Qt component "(\w+)"', msg):
            major = next((g for g in qtm.groups() if g), "") if qtm else ""
            if major in ("4", "5", "6") and once(("qtc", major, m.group(1))):
                if not _qt(cx, f'Failed to find Qt component "{m.group(1)}"', major, [m.group(1)]):
                    cx.unresolved.append(f"qt-component:Qt{major}{m.group(1)}")
        for m in re.finditer(r"""['"`]([\w.+-]+)['"`] (?:executable )?(?:could not be found|was not found|not found)""", msg):
            n = m.group(1)
            if n.lower() not in STOP_NAMES and once(("prog", n)) and not cx.program(n, f"cmake: '{n}' not found"):
                cx.unresolved.append(f"program:{n}")
        # custom messages
        m = re.search(r"(?:Could not find|Failed to find|Unable to find|Cannot find|Missing|not found:?) (?:required )?(?:the )?(?:library |package |program |executable )?[`'\"]?([\w+.-]+)[`'\"]?", msg)
        mc = re.search(r"No CMAKE_(\w+?)_COMPILER could be found", msg)
        if mc:
            lang = mc.group(1)
            pk = {"Fortran": ["gfortran"], "ASM_NASM": ["nasm"], "CUDA": [], "Swift": [], "Java": ["default-jdk-headless"]}.get(lang)
            if pk and once(("compiler", lang)):
                cx.add_named(pk, f"No CMAKE_{lang}_COMPILER")
            elif once(("compiler", lang)):
                cx.unresolved.append(f"compiler:{lang}")
        elif m and not re.search(r"Could NOT find|configuration file|^No SOURCES|^Cannot find source", msg):
            name = m.group(1)
            if name.endswith((".h", ".hpp", ".hh", ".hxx")):
                if once(("hdr", name)) and not cx.header(name, f"cmake: could not find {name}"):
                    if not cx.tb_has(name):
                        cx.unresolved.append(f"header:{name}")
            elif name.lower().strip(".") not in STOP_NAMES and len(name.strip(".")) > 2 and once(("custom", name)):
                name = name.strip(".")
                if not cx.generic(name, f"cmake: could not find {name}"):
                    cx.unresolved.append(f"cmake-custom:{name}")

    errs = cmake_errors(text)
    custom = [msg for _, msg in errs if not re.search(r"Could NOT find|configuration file|Could not find the following Boost", msg)
              and re.search(r"not found|could not find|cannot find|missing|required|unable to find|failed to find", msg, re.I)]
    if custom:  # a project-written fatal message: the soft `-- Could NOT find X (missing: ...)` probes before it are the cause
        cmsg = " ".join(custom).lower()
        for m in re.finditer(r"^-- Could NOT find ([\w+.-]+?)(?::|\s|$)(?:\s*\(missing:\s*([^)]*)\))?", text, re.M):
            name = m.group(1)
            if name.lower().replace("lib", "").replace("_", "") not in cmsg.replace("_", "").replace("-", ""):
                continue
            if once(("fphsa", name)):
                missing = (m.group(2) or "").split()
                why = f"Could NOT find {name} (project error: {custom[0][:40]})"
                if not handle_module(cx, name, missing, why):
                    cx.unresolved.append(f"cmake-module:{name}")

    # ---- tests skipped for a missing package: the configure went on without them ----
    for line in text.split("\n"):
        if line.startswith("CMake Error"):
            continue
        for name in test_skip_packages(line):
            if once(("testskip", name.lower())):
                handle_module(cx, name, [], f"tests skipped, {name} not found")

    # ---- CMake version ----
    for m in re.finditer(r"CMake (\d+\.\d+(?:\.\d+)?)(?: or higher)? is required\.?\s*(?:You are running version (\d+\.\d+(?:\.\d+)?))?", text):
        req, run = m.group(1), m.group(2)
        if _vkey(req) > _vkey(CMAKE_LATEST) and _vkey(req) >= (4, 0):
            cx.cmake = CMAKE_4
        elif not run or _vkey(run) < _vkey(req):
            if _vkey(req) <= _vkey(CMAKE_LATEST):
                cx.cmake = cx.cmake or CMAKE_LATEST
        if cx.cmake:
            cx.reasons.append(f"CMake {req} required, running {run or '?'} -> cmake {cx.cmake}")
    if not cx.cmake:
        for m in re.finditer(r"(?:requires|required|need[s]?|at least|minimum)\s+CMake\s*(?:version\s*)?(?:>=?\s*)?(\d+\.\d+(?:\.\d+)?)|CMake\s*(?:>=|version)\s*(\d+\.\d+(?:\.\d+)?)\s*(?:or higher|required|is required)", text):
            req = m.group(1) or m.group(2)
            if _vkey(req) > (3, 25, 1) and _vkey(req) <= _vkey(CMAKE_LATEST) and re.search(r"You are running version (?:3\.(?:2[0-5]|1\d|[0-9])\b)", text):
                cx.cmake = CMAKE_LATEST
                cx.reasons.append(f"CMake {req} required -> cmake {cx.cmake}")
                break

    # ---- hints written into messages ----
    for m in re.finditer(r'Unknown CMake command "(\w+)"', text):
        cmd = m.group(1).lower()
        pk = UNKNOWN_CMD.get(cmd) or next((v for k, v in UNKNOWN_CMD_PREFIX if cmd.startswith(k)), None)
        if pk and once(("cmd", cmd)):
            cx.add_named(pk, f'Unknown CMake command "{cmd}"')
    for _, msg in errs:
        for m in re.finditer(r"(?:install|installing|apt(?:-get)? install|need)\s+(?:the\s+)?(?:package\s+)?['\"`]?((?:lib)?[a-z0-9][a-z0-9.+-]*-dev)\b", msg):
            n = m.group(1)
            if once(("hint", n)) and cx.ix.has_pkg(n):
                cx.add_named([n], f"message asks to install {n}")

    # ---- CMake: a found package whose own dependency is missing ----
    # `Qt6Quick could not be found because dependency Qt6OpenGL could not be found.` (a warning; the error names the outer package)
    flat = re.sub(r"\s+", " ", text)
    for m in re.finditer(r"(?<![\w+.:-])[\w+.:-]+ could not be found because dependenc(?:y|ies) ([\w+.: ,-]{1,400}?) could not be found", flat):
        for dep in re.split(r"[\s,]+", m.group(1)):
            dep = dep.strip(".,:")
            if dep and dep.lower() not in STOP_NAMES and once(("cmakedep", dep)):
                if not handle_module(cx, dep, [], f"dependency {dep} of a CMake package could not be found"):
                    cx.unresolved.append(f"cmake-dependency:{dep}")

    # ---- CMake: `The following variables are used in this project, but they are set to NOTFOUND` ----
    for stem, vars_ in notfound_stems(text):
        if once(("notfound", stem)):
            why = f"CMake variable {vars_[0]} is NOTFOUND"
            low, done = stem.lower(), False
            for v in vars_:   # what the project looked for first (a header named after the stem, a library, a program): mlx wants lapack.h (liblapacke-dev)
                if v == stem and v.startswith("LIB"):
                    done = cx.library(low[3:], why) or done
                elif re.search(r"_INC", v, re.I):
                    done = cx._need(low, cx.header, low + ".h", why) or done
                elif re.search(r"_LIB", v, re.I):
                    done = cx._need(low, cx.library, low, why) or done
                else:
                    done = cx.program(low, why) or done
            if not done and not handle_module(cx, stem, vars_, why):
                cx.unresolved.append(f"cmake-notfound:{stem}")

    # ---- pkg-config ----
    req_err = bool(re.search(r"A required package was not found|None of the required .{0,200}found|Package requirements \(", text))
    for m in re.finditer(r"No package '([^']+)' found|Package '([^']+)', required by '[^']*', not found|Package ([\w.+-]+) was not found in the pkg-config search path|Package requirements \(([^)]*)\) were not met", text):
        ls = text.rfind("\n", 0, m.start()) + 1
        if text[ls:ls + 2] == "--" and not req_err:  # CMake's soft pkg_check_modules probe of an optional dependency
            continue
        names = []
        if m.group(1):
            names = [m.group(1)]
        elif m.group(2):
            names = [m.group(2)]
        elif m.group(3):
            names = [m.group(3)]
        elif m.group(4):
            names = re.split(r"\s*[,\s]\s*(?![<>=!]|\d)", m.group(4))
        for n in names:
            n = strip_version(n)
            if n and re.match(r"^[\w.+-]+$", n) and once(("pc", n)):
                if not cx.pc(n, f"pkg-config: No package '{n}' found"):
                    if not cx.generic(n, f"pkg-config: No package '{n}' found"):
                        cx.unresolved.append(f"pkgconfig:{n}")
    for m in re.finditer(r"Dependency\s+[\"']?([\w.+-]+)[\"']?\s+not found|Run-time dependency ([\w.+-]+)(?: \([^)]*\))? found: NO|Dependency lookup for ([\w.+-]+) with method", text):
        n = next(g for g in m.groups() if g)
        if once(("meson", n)):
            low = n.lower()
            why = f"meson dependency {n} not found"
            if low in CURATED and CURATED[low]:
                cx.add_named(CURATED[low], why)
            elif not (cx.pc(n, why) or cx.generic(n, why)):
                cx.unresolved.append(f"meson-dep:{n}")
    for m in re.finditer(r"Program[s]? ['\"]?([\w.+-]+)['\"]?(?: \([^)]*\))? (not found|found: NO)|Program\(s\) \[(.*?)\] not found", text):
        names = [m.group(1)] if m.group(1) else re.findall(r"'([\w.+-]+)'", m.group(3) or "")
        for n in names:
            # `Program x found: NO` is also printed for optional programs (bluechi: clang-tidy, go-md2man): it counts only when an ERROR line names it
            if m.group(2) == "found: NO" and not re.search(r"ERROR:[^\n]*" + re.escape(n), text):
                continue
            if once(("prog", n)):
                if not cx.program(n, f"Program '{n}' not found"):
                    cx.unresolved.append(f"program:{n}")
    for m in re.finditer(r"(?:^|[\s:'\"(])([\w.+-]+): (?:command )?not found|\b(?:sh|bash): (?:line \d+: )?([\w.+-]+): command not found|\b(?:make|cc|c\+\+|ld)(?:\[\d+\])?: ([\w.+-]+): (?:No such file or directory|[Cc]ommand not found)|\benv: ['\"`]?([\w.+-]+)['\"`]?: No such file or directory", text, re.M):
        n = next((g for g in m.groups() if g), None)
        if n and n not in ("bash", "sh", "make") and once(("prog", n)):
            if not cx.program(n, f"{n}: command not found"):
                if n not in ("which",):
                    cx.unresolved.append(f"program:{n}")
    for m in re.finditer(r"Could not find (?:a )?(?:program|executable) ['\"]?([\w.+-]+)|(?<![\w.+-])(\w[\w.+-]*) requested but executable not found|Failed to find (llvm-config\S*)", text):
        n = next(g for g in m.groups() if g)
        if once(("prog", n)) and not cx.program(n, f"cmake: could not find program {n}"):
            cx.unresolved.append(f"program:{n}")
    for m in re.finditer(r"""['"`]([\w.+-]+)['"`] (?:executable )?(?:could not be found|was not found)|\b[Tt]he ([\w.+-]+) (?:executable|program|binary) (?:was |could )?not (?:be )?found""", text):
        n = m.group(1) or m.group(2)
        if n in ("rustc", "cargo"):
            if once(("rust",)):
                cx.add_named(["rustc", "cargo"], f"{n} not found")   # corrosion: `The rustc executable was not found`
        elif n.lower() not in STOP_NAMES and once(("prog", n)) and not cx.program(n, f"'{n}' not found"):
            cx.unresolved.append(f"program:{n}")
    # symbols of libunwind's own API left undefined at link (pdal: `libpdalcpp.so: undefined reference to `_ULx86_64_step''`): the library is installed (round 1 added libunwind-dev,
    # `Found LIBUNWIND`) but the project's shared library does not carry it as a dependency, so every executable that links that library fails.  The package
    # comes with the link switch (LINK_LIBS): the link line gets -lunwind through the image's LDFLAGS (see prelude)
    if re.search(UNWIND_UNDEF, text) and once(("unwind",)):
        cx.add_named(["libunwind-dev"], "undefined libunwind symbols at link")
        if "ld:unwind" not in cx.have and "ld:unwind" not in cx.ld:
            cx.ld.append("ld:unwind")
            cx.reasons.append("undefined libunwind symbols at link -> -lunwind in LDFLAGS")
        for arch in sorted(set(re.findall(UNWIND_GENERIC, text))):
            if "ld:unwind-" + arch not in cx.have and "ld:unwind-" + arch not in cx.ld:
                cx.ld.append("ld:unwind-" + arch)
                cx.reasons.append(f"undefined libunwind generic symbols at link -> -lunwind-{arch} in LDFLAGS")
    # no ndbm implementation (heimdal: `checking for ndbm.h... no`, then `undefined reference to `__roken_dbm_store'` at link): gdbm's compat layer and Berkeley DB
    if re.search(r"undefined reference to [`'](?:__\w+?_)?dbm_(?:open|close|fetch|store|delete|firstkey|nextkey)\b", text) and once(("dbm",)):
        cx.add_named(["libgdbm-compat-dev", "libdb-dev"], "undefined dbm_* symbols: no ndbm implementation was found")
    # an Erlang VM that boots without an OTP application the script uses (erlang-base ships kernel, stdlib, compiler, ...): `{undef,[{inets,start,[],[]},`
    if re.search(r"\{undef,\[\{(?:inets|ssl|crypto|public_key|mnesia|xmerl|ssh|snmp|eunit|common_test|tools|asn1|syntax_tools|os_mon|parsetools|erl_interface|runtime_tools)\b|"
                 r"undefined function (?:inets|ssl|public_key|mnesia|xmerl|ssh|snmp|eunit|common_test|asn1)\b|application could not be started: .{0,60}\b(?:inets|ssl|crypto|public_key)\b", text) and once(("otp",)):
        cx.add_named(["erlang"], "an OTP application is missing from erlang-base")
    if re.search(r"(?:rustc|cargo): (?:command )?not found|Could not find (?:rustc|cargo)\b", text) and once(("rust",)):
        cx.add_named(["rustc", "cargo"], "rustc/cargo not found")
    if re.search(r'environment variable "?JAVA_HOME"? must be set|JAVA_HOME (?:is )?(?:not set|unset|undefined|is not defined)|(?:set|define) (?:the )?JAVA_HOME', text) and once(("java_home",)):
        if not cx.add_named(["default-jdk-headless"], "JAVA_HOME must be set to a JDK"):
            cx.unresolved.append("java-home")
    # an absolute system path an error names: `make: /usr/share/selinux/devel/Makefile: No such file or directory`, `No rule to make target '/usr/...'`
    for m in re.finditer(r"""(?<![\w/.+-])(/(?:usr|lib|etc|bin|sbin)/[\w./+-]+?):? No such file or directory|[Nn]o rule to make target ['"`](/(?:usr|lib|etc)/[^'"`\s]+)""", text):
        pth = m.group(1) or m.group(2)
        if once(("path", pth)) and not cx.syspath(pth, f"{pth}: no such file"):
            cx.unresolved.append(f"path:{pth}")
    for m in re.finditer(r"checking for ([\w.+-]+)\.\.\. no\b", text):
        pass  # handled only when followed by configure: error (below)
    if "configure: error" in text:
        errtxt = " ".join(re.findall(r"configure: error: ([^\n]*)", text)).lower()
        for m in re.finditer(r"checking for ([\w.+-]+)(?: *[<>=]+ *[\d.]+)?\.\.\. (?:no|not found)", text):   # `checking for fuse >= 2.6... no`
            n = m.group(1)
            if re.match(r"^[a-z][a-z0-9_+.-]*$", n) and n in errtxt and once(("cfgprog", n)):
                why = f"configure: checking for {n}... no"
                # a tool first (`checking for pg_config... no`), else a library / pkg-config module the error names (squashfuse: `Can't find FUSE`)
                if not cx.program(n, why):
                    cx.pc(n, why) or cx.pc("lib" + n, why) or cx._need(n, cx.library, n, why)
        for line in re.findall(r"configure: error: ([^\n]*)", text):   # `unable to locate required header crack.h`, `cannot find foo/bar.h`
            for h in re.findall(r"(?<![\w/.+-])((?:[\w+-]+/)*[\w+-]+\.(?:h|hh|hpp|hxx))(?![\w/])", line):
                if once(("hdr", h)) and not cx.header(h, f"configure: error: {h}"):
                    if not cx.tb_has(h):
                        cx.unresolved.append(f"header:{h}")
        for m in re.finditer(r"configure: error: (?:[Ll]ibrary|[Ll]ib|[Hh]eaders? (?:for )?)?[`'\"]?(?:lib)?([\w.+-]+?)[`'\"]?(?: development)?(?: library| headers?| development files?| configuration)? (?:was |is )?not found", text):
            n = m.group(1)
            if len(n) > 1 and once(("cfgerr", n)):
                if not (CURATED.get(n.lower()) and cx.add_named(CURATED[n.lower()], f"configure: {n} not found")) and not cx.generic(n, f"configure: {n} not found"):
                    cx.unresolved.append(f"configure:{n}")

        # `configure: error: net-snmp not found, specify with --with-netsnmp`: the option names the library (libnetsnmp.so -> libsnmp-dev)
        for line in re.findall(r"configure: error: ([^\n]{0,400})", text):
            if not re.search(r"not found|missing|cannot find|could not find|no usable|not installed", line, re.I):
                continue
            for o in re.findall(r"(?<![\w-])--with(?:out)?-([A-Za-z][\w+]{1,30})(?![\w+-])", line):
                lo = o.lower()
                if once(("withopt", lo)) and not (cx.library(lo, f"configure asks for --with-{o}") or cx.pc(lo, f"configure asks for --with-{o}")
                                                  or cx.pc("lib" + lo, f"configure asks for --with-{o}")):
                    cx.unresolved.append(f"configure-with:{o}")

        # free-text configure errors that name the missing thing in their first words: `Python module pexpect is not available`,
        # `S-Lang >= 2.0.0 library not found`, `Can't find FUSE`, `could not find pg_config, set PG_CONFIG or PATH`
        for line in re.findall(r"configure: error: ([^\n]{0,400})", text):
            for kind, n in cfg_error_names(line):
                if not once(("cfgname", kind, n.lower())):
                    continue
                why = f"configure: error: {line.strip()[:60]}"
                if kind == "pymodule":
                    if not cx.pymodule(n, why):
                        cx.unresolved.append(f"pymodule:{n}")
                else:
                    cx.named_thing(n, why)      # (no `unresolved` entry: the specific handlers above name what they could not map)

    # ---- headers ----
    for m in re.finditer(r"fatal error: ([^\s:]+): No such file or directory|(?<![^\s:])[^\s:]+:\d+:\d+: fatal error: '([^']+)' file not found|Cannot open include file: '([^']+)'|fatal error: ([^\s:]+): file not found", text):
        h = next(g for g in m.groups() if g)
        if once(("hdr", h)):
            if not cx.header(h, f"fatal error: {h}: No such file"):
                if not cx.tb_has(h):
                    cx.unresolved.append(f"header:{h}")
    for m in re.finditer(r"(?:C|C\+\+) header ['\"]([^'\"]+)['\"] not found", text):
        h = m.group(1)
        if once(("hdr", h)) and not cx.header(h, f"meson header {h}"):
            if not cx.tb_has(h):
                cx.unresolved.append(f"header:{h}")

    # ---- link ----
    for m in re.finditer(r"cannot find -l([\w.+-]+)", text):
        n = m.group(1)
        if once(("lib", n)) and not cx.library(n, f"cannot find -l{n}"):
            if not cx.generic(n, f"cannot find -l{n}"):
                cx.unresolved.append(f"library:{n}")

    # ---- autoreconf ----
    for m in re.finditer(r"possibly undefined macro: (\w+)|macro [`'](\w+)' not found in library|error: (?:Autoconf|aclocal) macro (\w+)", text):
        mac = next(g for g in m.groups() if g)
        if not once(("m4", mac)):
            continue
        why = f"possibly undefined macro {mac}"
        if mac in M4_MACROS:
            f = M4_MACROS[mac]
            if f and cx.by_file("m4", f, why, want_dev=False):
                continue
            if f is None:
                continue
        elif mac.startswith(("AX_", "AC_", "AM_")):
            f = mac.lower() + ".m4"
            if cx.by_file("m4", f, why, want_dev=False):
                continue
        cx.unresolved.append(f"m4:{mac}")

    # ---- triage 2026-11-09: generic signals ----
    # meson: `ERROR: Unknown compiler(s): [['cython'], ['cython3']]` (an added language: cython, nasm, yasm, vala, ...): the first name an apt package ships
    for m in re.finditer(r"Unknown compiler\(s\): \[((?:\[[^\]\n]{0,200}\],? ?){1,8})\]", text):
        names = re.findall(r"'([\w.+-]{1,40})'", m.group(1))
        if names and once(("unkcomp", tuple(names))):
            if not any(cx.program(n, f"meson: unknown compiler {n}") for n in names):
                cx.unresolved.append("compiler:" + names[0])
    # a CMake `find_program(FOO_EXECUTABLE foo)` that came back NOTFOUND and is then run: `Error running 'CPPCHECK_EXECUTABLE-NOTFOUND'`
    for m in re.finditer(r"(?:Error running|Failed to execute|Cannot run|cannot execute|Could not run) '?([A-Z][A-Z0-9_]{1,40})-NOTFOUND\b|(?<![\w-])([A-Z][A-Z0-9_]{1,40})-NOTFOUND: (?:command )?not found", text):
        var = m.group(1) or m.group(2)
        stem = re.sub(r"_(?:EXECUTABLE|EXE|PROGRAM|BIN|CMD|COMMAND|PATH|TOOL)$", "", var)
        if once(("nfprog", var)):
            low = stem.lower().replace("_", "-")
            if not any(cx.program(n, f"{var} is NOTFOUND") for n in (low, low.rsplit("-cli", 1)[0], low.split("-")[0])):
                cx.unresolved.append(f"program:{var}")
    # CMake: `Imported target "Qt::GuiPrivate" includes non-existent path "/usr/include/x86_64-linux-gnu/qt6/QtGui/6.2.4"` (the *-private-dev package)
    for m in re.finditer(r'includes non-existent path\s{1,16}"[^"\s]{0,200}?/qt([56])/Qt\w{1,30}/\d+\.\d+\.\d+(?:/Qt\w{1,30})?"', text):
        pk = {"5": "qtbase5-private-dev", "6": "qt6-base-private-dev"}[m.group(1)]
        if once(("qtpriv", pk)) and not cx.add_named([pk], f"Qt{m.group(1)} private headers directory missing"):
            cx.unresolved.append(f"qt-private:{m.group(1)}")
    # Perl: `Can't locate IPC/Run.pm in @INC`, `-- Not running TAP tests: IPC::Run Perl module not found.`
    for m in re.finditer(r"Can't locate ([A-Za-z][\w/]{0,60})\.pm in @INC|(?<![\w:])([A-Z]\w{0,30}(?:::\w{1,30}){1,5}) (?:Perl )?module (?:was )?not found|Perl module ([A-Z]\w{0,30}(?:::\w{1,30}){1,5}) (?:was )?not found", text):
        mod = (m.group(1) or "").replace("/", "::") or m.group(2) or m.group(3)
        if mod and once(("perl", mod)) and not cx.perl_module(mod, f"Perl module {mod} not found"):
            cx.unresolved.append(f"perl:{mod}")
    # a project-written CMake message that names the dependency first: `uuid dependency not found`, `libfoo library not found`
    for _, msg in errs:
        for m in re.finditer(r"(?<![\w.+-])([A-Za-z][\w+.-]{1,40}) (?:dependency|dependencies|library|package|headers?|development files?) (?:was |is |are )?(?:not found|missing|could not be found)", msg[:4000]):
            n = m.group(1).strip(".")
            if n.lower() not in STOP_NAMES and len(n) > 2 and once(("custom2", n.lower())):
                if not cx.generic(n, f"cmake: {n} dependency not found"):
                    cx.unresolved.append(f"cmake-custom:{n}")
    # toolchain: the project hard-codes clang's C++ library (`c++: error: unrecognized command-line option '-stdlib=libc++'`)
    if re.search(r"(?:c\+\+|g\+\+|gcc|cc): error: unrecognized command[- ]line option [`'‘]-stdlib=libc\+\+", text) and once(("clang-libcxx",)):
        if not cx.clang("the build passes -stdlib=libc++ to gcc", libcxx=True):
            cx.unresolved.append("toolchain:clang")

    # ---- python ----
    for m in re.finditer(r"No module named ['\"]?([\w.]+)", text):
        top = m.group(1).split(".")[0]
        if not once(("py", top)):
            continue
        if not cx.pymodule(top, f"No module named {top}"):
            cx.unresolved.append(f"pymodule:{top}")
    # pytest was started with xdist options (`-n auto`, `--dist`) and the plugin is missing: `pytest: error: unrecognized arguments: -n auto`
    if re.search(r"unrecognized arguments:[^\n]{0,60}(?<![\w-])(?:-n|--dist|--numprocesses)(?![\w-])", text) and once(("xdist",)):
        cx.add_named(["python3-pytest-xdist"], "pytest got -n / --dist without pytest-xdist")


def _vkey(v):
    return tuple(int(x) for x in re.findall(r"\d+", v)[:3])


# ----------------------------------------------------------------------------------------------------------------------
# public API
# ----------------------------------------------------------------------------------------------------------------------

_index_cache = {}
_index_lock = threading.Lock()


INDEX_RETRY_S = 300   # a missing index (None) is looked for again after this long: a temporary read failure or an index installed while the pool runs must heal


def get_index(lang_or_distro):
    distro = DISTRO.get(lang_or_distro, lang_or_distro)
    with _index_lock:
        hit = _index_cache.get(distro)
        if hit is None or (hit[0] is None and time.time() - hit[1] >= INDEX_RETRY_S):
            hit = _index_cache[distro] = (Index.open(distro), time.time())
        return hit[0]


MAX_LOG_LINE = 4000   # chars; a longer log line (a minified blob, a command line with hundreds of -D flags) is cut to its first and last half


def cap_long_lines(text, limit=None):
    """Cut every line over `limit` chars to its head and tail: the patterns below are linear on real lines, but a pathological one (an 8k-char
    token) cost seconds per pattern in `re`, which holds the GIL of the whole worker pool.  A line that long carries no dependency signal in its middle."""
    limit = limit or MAX_LOG_LINE
    if len(text) <= limit:
        return text
    h = limit // 2
    return re.sub(r"[^\n]{%d,}" % (limit + 1), lambda m: m.group(0)[:h] + " ... " + m.group(0)[-h:], text)


def analyze(log_text, lang, testbed_dir, have=(), index=None, extra_files=None, exact_headers=False, toolchain=True, refused=()):
    """-> (Repair, unresolved signals).  extra_files: paths the test / gold patch adds (a header named by the error may be one of them: never
    mapped to a package); exact_headers: a header is only mapped by its exact path or when a single package ships a path ending in it;
    toolchain=False: no compiler switch for compile errors that no package explains (the after run, see below); refused: packages that
    apt could not install next to the image's own in an earlier round (never proposed again)"""
    text = cap_long_lines(_ANSI.sub("", last_attempt(log_text or "")))
    ix = index if index is not None else get_index(lang)
    if ix is None:  # no index: only the CMake version signal can be answered
        cx = Ctx(_NullIndex(), lang, testbed_dir, have)
        cx.set_extra_files(extra_files)
        run_signals(cx, text)
        return Repair([], cx.cmake, ["ccdeps: no index"] + [x for x in cx.reasons if x.startswith("CMake")]), cx.unresolved
    have = set(have or ())
    failed = apt_failed(text) & have                 # the prelude could not fetch these (a network blip): they do not count as present
    clash = apt_conflicts(text) & have               # ... or could not install them next to the image's packages: never retried
    refused = set(refused or ()) | clash
    cx = Ctx(ix, lang, testbed_dir, have - failed - clash)
    cx.set_extra_files(extra_files)
    cx.exact_headers = bool(exact_headers)
    # a compiler whose package only failed to download is the same switch again: the retry keeps it (the marker stays, the package is asked for)
    for h in sorted(have):
        if h.startswith("cc:") and h[3:] in failed:
            cx.cc = h[3:]
            if h[3:] not in cx.apt:
                cx.apt.append(h[3:])
    run_signals(cx, text)
    if toolchain:
        _toolchain_fallback(cx, text)
    _boost_fixup(cx)
    if refused & set(cx.apt):
        cx.reasons.append("apt cannot install next to the image's packages (not asked again): " + ", ".join(sorted(refused & set(cx.apt))))
        cx.apt[:] = [a for a in cx.apt if a not in refused]
        if cx.cc and cx.cc in refused:
            cx.cc = ""
    apt = cx.apt[:MAX_NEW] + [m for m in cx.ld if m not in have]       # (markers are no packages: outside the cap)
    if len(cx.apt) > MAX_NEW:
        cx.reasons.append(f"ccdeps: {len(cx.apt) - MAX_NEW} more packages dropped (cap {MAX_NEW})")
    retry = sorted(failed & set(apt))
    drop = set(boost_conflicts(have, apt)) | ((failed | clash) - set(apt))
    if failed:
        cx.reasons.append("apt failed in the previous build: " + ", ".join(sorted(failed))
                          + (" (retried: " + ", ".join(retry) + ")" if retry else "") + (" (dropped)" if failed - set(apt) else ""))
    if clash:
        cx.reasons.append("apt conflict in the previous build (dropped, not retried): " + ", ".join(sorted(clash)))
    return Repair(apt, cx.cmake, cx.reasons, sorted(drop), retry, cx.cc, sorted(refused)), cx.unresolved


_APT_FAILED = re.compile(r"(?:^|\s)swemera: apt failed ([a-z0-9][a-z0-9+.:~-]*)\s*$", re.M)


def apt_failed(text):
    """the packages the prelude's per-package fallback reported as `swemera: apt failed <pkg>` in a build log"""
    return set(_APT_FAILED.findall(text or ""))


_APT_CONFLICT = re.compile(r"(?:^|\s)swemera: apt conflict ([a-z0-9][a-z0-9+.:~-]*)\s*$", re.M)


def apt_conflicts(text):
    """the packages the prelude's per-package fallback reported as `swemera: apt conflict <pkg>`: apt refused them for a reason other than the
    network (a removal the image's packages forbid, no installation candidate, unmet dependencies).  Retrying cannot help."""
    return set(_APT_CONFLICT.findall(text or ""))


# what a failed download looks like in apt's output (the same words select `apt failed` over `apt conflict` in the prelude's shell)
APT_NET_ERR = (r"Could not resolve|Temporary failure resolving|Could not connect|Connection (timed out|failed|refused|reset)|Failed to fetch|"
               r"Some index files failed to download|Unable to connect|Hash Sum mismatch|Cannot initiate the connection|Network is unreachable|"
               r"Err:[0-9]+ ")
_APT_NET = re.compile(APT_NET_ERR)
# what an `apt-get update` line says when the index is incomplete: an error, a failed fetch, files that failed to download, or a key failure of the
# distro's own archive (debian.org / ubuntu.com).  Any other `W:` line (duplicate source, third-party GPG) does not make the index incomplete.
APT_INDEX_ERR = r"^(Err:|E:|W: Failed to fetch|W: Some index files failed to download)|^[WE]: GPG error: https?://[^ ]*(debian\.org|ubuntu\.com)"
_APT_RUN_FAILED = re.compile(r"(?m)^[^\n]*apt-get update -qq && \(DEBIAN_FRONTEND[^\n]*(?:returned a non-zero code|did not complete successfully)")


def apt_unavailable(log_text):
    """True when the build died in the prelude's apt RUN step and apt's own output shows that it could not reach the mirrors (the index update
    failed, or every package failed to download): an infrastructure failure, not something a repair round can fix"""
    text = last_attempt(_ANSI.sub("", log_text or ""))
    m = _APT_RUN_FAILED.search(text)
    if not m:
        return False
    # only the failing step's own output counts: an `Err:` that an earlier step's `apt-get update` printed (the purge step of a replacing package; it
    # succeeded) says nothing about this one.  BuildKit prefixes every line of a step with its `#<id> `; the legacy builder starts it with `Step n/m : `.
    before = text[:m.start()]
    bk = re.match(r"#(\d+) ", m.group(0))
    if bk:
        before = "\n".join(ln for ln in before.splitlines() if ln.startswith("#" + bk.group(1) + " "))
    else:
        steps = list(re.finditer(r"(?m)^Step \d+/\d+ : ", before))
        if steps:
            before = before[steps[-1].start():]
    # (the builders echo the step's own command, which spells out the words of APT_NET_ERR in its grep: not apt's output)
    seen = "\n".join(ln for ln in before.splitlines() if "apt-get update -qq && (DEBIAN_FRONTEND" not in ln)
    return bool(_APT_NET.search(seen))


def boost_conflicts(have, new):
    """packages of `have` that a parallel boost in `new` (libboostX.Y-all-dev) replaces: every other libboost* package (apt would otherwise remove
    or refuse one of the two sets)"""
    keep = {n for n in new if re.match(r"^libboost1\.\d+-all-dev$", n)}
    if not keep:
        return []
    return sorted(h for h in (have or ()) if h.startswith("libboost") and h not in keep)


_GCC_FAIL = re.compile(r"(?m)^FAILED: [^\n]{0,300}\.(?:o|obj)\b|^make(?:\[\d+\])?: \*\*\* \[[^\n]{0,200}\.o\]")
_COMPILE_ERR = re.compile(r"(?m)^[^\s:][^\n:]{0,300}:\d+:\d+: (?:error: (?![^\n]{0,200}(?:No such file or directory|file not found))|internal compiler error)")
# signal kinds that name a missing thing: a compiler switch does not help with those
_MISSING_KINDS = ("header:", "library:", "cmake-", "pkgconfig:", "program:", "configure", "meson-dep:", "pymodule:", "m4:", "path:")


def _toolchain_fallback(cx, text):
    """Last resort when no other signal found anything: the log shows a C/C++ compile error (not a missing file) and the compiler is still the
    image's gcc -> the distro's newest clang.  gcc 12 (Debian 12) lacks C++23 `static operator()` and miscompiles some fold-expressions in
    requires-clauses ("mismatched argument pack lengths"); clang 16/19 handles both.  One switch per task: Ctx.clang() refuses when a `cc:` marker is in `have`."""
    # (a link marker is a finding too: undefined libunwind symbols explain the failure, and the marker has to be tried before the compiler is blamed)
    if cx.apt or cx.cmake or cx.cc or cx.ld or not (_GCC_FAIL.search(text) and _COMPILE_ERR.search(text)):
        return
    if any(u.startswith(_MISSING_KINDS) for u in cx.unresolved):
        return
    cx.clang("C/C++ compile errors that no package explains")


def _boost_fixup(cx):
    """a parallel boost (libboost1.81-dev or -all-dev) conflicts with the default one's libboost-*-dev: ask for its -all-dev
    instead of mixing versions"""
    par = None
    for n in cx.apt:
        m = re.match(r"^libboost(1\.\d+)(?:-all)?-dev$", n)
        if m and cx.ix.has_pkg(f"libboost{m.group(1)}-all-dev"):
            par = m.group(1)
    if not par:
        return
    keep = [n for n in cx.apt if not n.startswith("libboost") or n == f"libboost{par}-all-dev"]
    keep.append(f"libboost{par}-all-dev") if f"libboost{par}-all-dev" not in keep else None
    cx.apt[:] = keep
    cx.reasons.append(f"boost {par}: using libboost{par}-all-dev for every boost package")


def resolve(log_text, lang, testbed_dir, have=(), extra_files=None, exact_headers=False, toolchain=True, refused=()):
    """Repair(apt=[new packages], cmake="3.31.6"|"4.0.3"|"", reasons=[...], drop=[plan packages to remove], retry=[packages to install again])
    for a failed C/C++ build log"""
    return analyze(log_text, lang, testbed_dir, have, extra_files=extra_files, exact_headers=exact_headers, toolchain=toolchain, refused=refused)[0]


# lines of a test run's output that say a tool or module the tests call is missing
_TESTRUN_LINE = re.compile(r"No module named|ModuleNotFoundError|: (?:command )?not found\s*$|^(?:make|sh|bash)(?:\[\d+\])?: (?:line \d+: |\d+: )?[\w.+-]{1,60}: (?:command not found|No such file or directory)|"
                           r"Can't locate [\w/]{1,60}\.pm in @INC|Perl module [\w:]{1,60} (?:was )?not found|pytest: error: unrecognized arguments:|"
                           # a test target that does not compile or link for a missing library (cowsql: `make check` dies on `fatal error: uv.h: No such file or directory`)
                           r"fatal error: [^\s:]{1,120}: No such file or directory|cannot find -l[\w.+-]{1,60}|No package '[^']{1,80}' found", re.M)


def testrun_text(log_text):
    """only the lines of a test run's log that report a missing tool / module (the rest is build output and test noise)"""
    return "\n".join(ln for ln in _ANSI.sub("", log_text or "").splitlines() if len(ln) < 2000 and (_TESTRUN_LINE.search(ln) or test_skip_packages(ln)))


def resolve_tests(log_text, lang, testbed_dir, have=(), refused=(), extra_files=None, exact_headers=False):
    """Repair for the output of a test run (eval-before / eval-gold) whose tests did not run or failed for a missing tool: `No module named 'pytest'`
    (python3-pytest), `ModuleNotFoundError: dbusmock`, `godot: not found`, `Can't locate IPC/Run.pm`.  Only those lines are read."""
    return analyze(testrun_text(log_text), lang, testbed_dir, have, refused=refused, extra_files=extra_files, exact_headers=exact_headers)[0]


class _NullIndex:
    installed = frozenset()
    modules_dir = None

    def files(self, *a):
        return []

    def has_pkg(self, n):
        return False

    def provides(self, v):
        return []

    def depends(self, n):
        return ""

    def like_pkgs(self, p):
        return []


# ---- manifests ----

VCPKG_MAP = {
    "fmt": ["libfmt-dev"], "spdlog": ["libspdlog-dev"], "gtest": ["libgtest-dev", "libgmock-dev"], "catch2": ["catch2"],
    "doctest": ["doctest-dev"], "nlohmann-json": ["nlohmann-json3-dev"], "nlohmann_json": ["nlohmann-json3-dev"],
    "boost": ["libboost-all-dev"], "openssl": ["libssl-dev"], "zlib": ["zlib1g-dev"], "curl": ["libcurl4-openssl-dev"],
    "libcurl": ["libcurl4-openssl-dev"], "sqlite3": ["libsqlite3-dev"], "eigen3": ["libeigen3-dev"], "eigen": ["libeigen3-dev"],
    "glm": ["libglm-dev"], "sdl2": ["libsdl2-dev"], "sdl2-image": ["libsdl2-image-dev"], "sdl2-ttf": ["libsdl2-ttf-dev"],
    "sdl2-mixer": ["libsdl2-mixer-dev"], "glfw3": ["libglfw3-dev"], "glfw": ["libglfw3-dev"], "cli11": ["libcli11-dev"],
    "benchmark": ["libbenchmark-dev"], "abseil": ["libabsl-dev"], "protobuf": ["libprotobuf-dev", "protobuf-compiler"],
    "grpc": ["libgrpc++-dev", "protobuf-compiler-grpc", "libprotobuf-dev", "protobuf-compiler"], "yaml-cpp": ["libyaml-cpp-dev"],
    "tinyxml2": ["libtinyxml2-dev"], "pugixml": ["libpugixml-dev"], "range-v3": ["librange-v3-dev"], "ms-gsl": ["libmsgsl-dev"],
    "magic-enum": ["libmagic-enum-dev"], "tl-expected": ["libtl-expected-dev"], "cxxopts": ["libcxxopts-dev"], "zstd": ["libzstd-dev"],
    "lz4": ["liblz4-dev"], "libpng": ["libpng-dev"], "libjpeg-turbo": ["libjpeg-dev"], "freetype": ["libfreetype-dev"],
    "harfbuzz": ["libharfbuzz-dev"], "opencv": ["libopencv-dev"], "opencv4": ["libopencv-dev"], "qtbase": ["qtbase5-dev"],
    "qt5-base": ["qtbase5-dev"], "qt": ["qtbase5-dev"], "qt5": ["qtbase5-dev"], "qt6-base": ["qt6-base-dev"], "qt6": ["qt6-base-dev"],
    "gflags": ["libgflags-dev"], "glog": ["libgoogle-glog-dev"], "libuv": ["libuv1-dev"], "libevent": ["libevent-dev"],
    "jsoncpp": ["libjsoncpp-dev"], "rapidjson": ["rapidjson-dev"], "libxml2": ["libxml2-dev"], "expat": ["libexpat1-dev"],
    "bzip2": ["libbz2-dev"], "liblzma": ["liblzma-dev"], "xz": ["liblzma-dev"], "pcre2": ["libpcre2-dev"], "icu": ["libicu-dev"],
    "tbb": ["libtbb-dev"], "gmp": ["libgmp-dev"], "mpfr": ["libmpfr-dev"], "fftw3": ["libfftw3-dev"], "hdf5": ["libhdf5-dev"],
    "lua": ["liblua5.4-dev"], "ffmpeg": ["libavcodec-dev", "libavformat-dev", "libavutil-dev", "libswscale-dev"],
    "libpq": ["libpq-dev"], "libzip": ["libzip-dev"], "libarchive": ["libarchive-dev"], "re2": ["libre2-dev"],
    "gsl": ["libgsl-dev"], "x11": ["libx11-dev"], "vulkan": ["libvulkan-dev"], "vulkan-headers": ["libvulkan-dev"],
    "libusb": ["libusb-1.0-0-dev"], "libffi": ["libffi-dev"], "readline": ["libreadline-dev"], "ncurses": ["libncurses-dev"],
    "cjson": ["libcjson-dev"], "mimalloc": ["libmimalloc-dev"], "jemalloc": ["libjemalloc-dev"], "snappy": ["libsnappy-dev"],
    "brotli": ["libbrotli-dev"], "libwebsockets": ["libwebsockets-dev"], "mbedtls": ["libmbedtls-dev"], "libsodium": ["libsodium-dev"],
    "sodium": ["libsodium-dev"], "yaml": ["libyaml-dev"], "libyaml": ["libyaml-dev"], "zeromq": ["libzmq3-dev"], "cppzmq": ["cppzmq-dev"],
    "libgit2": ["libgit2-dev"], "hiredis": ["libhiredis-dev"], "libmicrohttpd": ["libmicrohttpd-dev"],
}
_SKIP_PLATFORM = re.compile(r"(?<!!)\b(windows|osx|uwp|android|ios|mingw|wasm|emscripten)\b")


def _manifest_names(testbed_dir):
    names = []
    root = Path(testbed_dir)
    f = root / "vcpkg.json"
    if f.is_file():
        try:
            d = json.loads(read_text_bounded(f, root))
            for dep in d.get("dependencies", []):
                if isinstance(dep, str):
                    names.append(dep)
                elif isinstance(dep, dict) and dep.get("name") and not dep.get("host"):
                    plat = dep.get("platform", "")
                    if plat and _SKIP_PLATFORM.search(plat):
                        continue
                    names.append(dep["name"])
        except (ValueError, OSError):
            pass
    f = root / "conanfile.txt"
    if f.is_file():
        try:
            sec = None
            for ln in read_text_bounded(f, root).splitlines():
                ln = ln.strip()
                if ln.startswith("["):
                    sec = ln.strip("[]").lower()
                elif sec == "requires" and ln and not ln.startswith("#"):
                    names.append(ln.split("/")[0])
        except OSError:
            pass
    f = root / "conanfile.py"
    if f.is_file():
        try:
            t = read_text_bounded(f, root)
            for m in re.finditer(r"""self\.(?:requires|test_requires)\(\s*["']([\w.+-]+)/""", t):
                names.append(m.group(1))
            for m in re.finditer(r"^[ \t]*requires[ \t]*=\s*(.+?)(?:\n\s*\n|\n\s*\w+\s*=|\Z)", t, re.M | re.S):
                names += re.findall(r"""["']([\w.+-]+)/[^"']*["']""", m.group(1))
        except OSError:
            pass
    return names


def manifest_packages(testbed_dir, lang, index=None):
    """apt packages for the dependencies declared in vcpkg.json / conanfile.txt / conanfile.py (only packages that exist)"""
    ix = index if index is not None else get_index(lang)
    if ix is None or not testbed_dir:
        return []
    out = []
    for n in _manifest_names(testbed_dir):
        low = n.lower()
        cands = list(VCPKG_MAP.get(low, ()))
        if not cands:
            m = re.match(r"^boost[-_](.+)$", low)
            if m:
                comp = m.group(1).replace("_", "-")
                cands = [f"libboost-{comp}-dev"] if ix.has_pkg(f"libboost-{comp}-dev") else ["libboost-dev"]
            else:
                for c in (f"lib{low}-dev", f"{low}-dev", f"lib{low.replace('_', '-')}-dev"):
                    if ix.has_pkg(c):
                        cands = [c]
                        break
        for c in cands:
            if ix.has_pkg(c) and not banned(c) and c not in ix.installed and c not in out:
                out.append(c)
    return sorted(out)[:MAX_NEW * 2]


# ---- declared dependencies (static scan of the checkout, before the first build) ----
#
# declared_packages() reads the build files of the checkout and returns the packages for every REQUIRED dependency they name, so
# that one docker build installs what configure/CMake would otherwise demand one failed build at a time.
#
# Scanned (the project dir, or testbed/<subdir> for a sub-project):
#   CMakeLists.txt, *.cmake   find_package/find_dependency(X ... REQUIRED ...) (COMPONENTS, versions, multi-line), pkg_check_modules /
#                             pkg_search_module (REQUIRED), find_program/find_library/find_path/find_file (REQUIRED)
#   meson.build               dependency('x'), find_program('x') and cc.find_library('x') unless `required: false` or
#                             `required: get_option(...)`
#   configure.ac, configure.in  PKG_CHECK_MODULES (no 4th argument, or one that calls AC_MSG_ERROR), AC_CHECK_LIB / AC_SEARCH_LIBS /
#                             AC_CHECK_HEADER(S) / AC_PATH_PROG(S) / AC_CHECK_PROG(S) / AC_PATH_TOOL / AC_CHECK_TOOL(S) whose
#                             not-found action calls AC_MSG_ERROR (or AC_MSG_FAILURE), AC_PATH_PROG followed by `test -z "$VAR"` +
#                             AC_MSG_ERROR, and the AX_* / known aclocal macros used but not defined in the checkout
# Policy:
#   * Everything that is REQUIRED somewhere is wanted, except inside `if(option)` blocks of CMake options that the plan leaves OFF: options that
#     default OFF and are not test switches (the plan turns those ON), and documentation / man page switches whatever their default (the plan
#     passes -D<name>=OFF for them): those blocks are skipped, so doxygen & co. are not installed for a documentation build that never runs.
#     Blocks guarded by a platform test that cannot be Linux (if(WIN32), if(APPLE), if(MSVC), if(NOT UNIX), CMAKE_SYSTEM_NAME STREQUAL
#     "Windows", ...) are skipped too; their else() branch is kept.
#   * Directories that look like vendored copies of other projects (third_party, external, vendor, deps, contrib, subprojects, git
#     submodule paths, ...) are scanned only when the project reaches them (add_subdirectory / include / subdir / AC_CONFIG_SUBDIRS).
#   * find_package names that the checkout itself provides (project() names, FetchContent_Declare names, a *Config.cmake(.in)) are skipped.
#   * Versions are not pinned.  Only Boost is checked: a declared minimum above the distro's boost picks the parallel libboost1.NN-all-dev.
#   * Names go through the resolvers the log signals use (CURATED / Find*.cmake / config file / .pc / header / library / program lookups);
#     banned packages, already installed packages and `have` are never returned.  Not handled: if(HOST_SYSTEM) in meson/autoconf, option
#     defaults, cmake_minimum_required (the build log still repairs a too-old CMake).

DECLARED_WARN = 40
# macros that fail configure by default (or are always followed by a check) when their library is missing, whether the checkout ships the
# macro file or not -> the -dev packages
MACRO_LIBS = {"AX_WITH_CURSES": ["libncurses-dev"], "AX_CHECK_ZLIB": ["zlib1g-dev"], "AX_CHECK_OPENSSL": ["libssl-dev"],
              "AX_BOOST_BASE": ["libboost-dev"], "AX_PYTHON_DEVEL": ["python3-dev"]}
MACRO_EXTRA = {"LT_INIT": ["libtool-bin"], "AC_PROG_LIBTOOL": ["libtool-bin"], "AM_PROG_LIBTOOL": ["libtool-bin"]}   # /usr/bin/libtool (autogen.sh calls it)
_NOISE = {"threads", "openmp", "intl", "iconv", "libiconv", "cuda", "cudatoolkit", "cudalibs", "hip", "polly", "pthread", "dl", "m", "rt",
          "c", "stdc++", "gcc", "gcc_s", "winpthread", "ctest", "cpack", "testing", "dart", "msvc", "xcode", "android",
          "metal", "coreaudio", "corefoundation", "foundation", "appkit", "iokit", "security", "cocoa", "opencl_apple"}
_VENDOR_DIRS = {"third_party", "third-party", "thirdparty", "3rdparty", "3rd_party", "3rd-party", "external", "externals", "extern",
                "vendor", "vendored", "vendors", "deps", "contrib", "submodules", "subprojects", "_deps"}
_SKIP_DIRS = {".git", "node_modules", "__pycache__", "_build", ".hg", ".svn"}
_MAX_FILE = 2 << 20
_NONLINUX = {"WIN32", "MSVC", "APPLE", "ANDROID", "EMSCRIPTEN", "IOS", "MINGW", "CYGWIN", "MSYS", "WINDOWS_STORE", "WINDOWS_PHONE",
             "XCODE", "BORLAND", "WATCOM", "MSVC_IDE", "MSVC60", "MSVC70", "MSVC71", "MSVC80", "MSVC90", "MSVC10", "MSVC11", "MSVC12",
             "MSVC14", "OSX", "UWP", "WASM"}
_LINUXISH = {"UNIX", "LINUX", "CMAKE_COMPILER_IS_GNUCXX", "CMAKE_COMPILER_IS_GNUCC"}
_FP_FLAGS = {"EXACT", "QUIET", "MODULE", "CONFIG", "NO_MODULE", "GLOBAL", "NO_POLICY_SCOPE", "BYPASS_PROVIDER", "NO_DEFAULT_PATH",
             "NO_PACKAGE_ROOT_PATH", "NO_CMAKE_PATH", "NO_CMAKE_ENVIRONMENT_PATH", "NO_SYSTEM_ENVIRONMENT_PATH",
             "NO_CMAKE_PACKAGE_REGISTRY", "NO_CMAKE_BUILDS_PATH", "NO_CMAKE_SYSTEM_PATH", "NO_CMAKE_INSTALL_PREFIX",
             "NO_CMAKE_SYSTEM_PACKAGE_REGISTRY", "CMAKE_FIND_ROOT_PATH_BOTH", "ONLY_CMAKE_FIND_ROOT_PATH", "NO_CMAKE_FIND_ROOT_PATH"}
_FP_ARGKW = {"NAMES", "CONFIGS", "HINTS", "PATHS", "PATH_SUFFIXES", "OPTIONAL_COMPONENTS", "REGISTRY_VIEW"}
_FIND_KW = {"NAMES", "NAMES_PER_DIR", "PATHS", "HINTS", "PATH_SUFFIXES", "PATH_SUFFIX", "DOC", "REQUIRED", "QUIET", "VALIDATOR",
            "REGISTRY_VIEW", "ENV", "NO_CACHE", "CMAKE_FIND_ROOT_PATH_BOTH", "ONLY_CMAKE_FIND_ROOT_PATH", "NO_CMAKE_FIND_ROOT_PATH",
            "NO_DEFAULT_PATH", "NO_CMAKE_PATH", "NO_CMAKE_ENVIRONMENT_PATH", "NO_SYSTEM_ENVIRONMENT_PATH", "NO_CMAKE_SYSTEM_PATH",
            "NO_PACKAGE_ROOT_PATH", "NO_CMAKE_INSTALL_PREFIX"}
_PKG_KW = {"REQUIRED", "QUIET", "IMPORTED_TARGET", "GLOBAL", "NO_CMAKE_PATH", "NO_CMAKE_ENVIRONMENT_PATH"}
_IDENT = re.compile(r"[A-Za-z_][A-Za-z0-9_]*")


def _newline_starts(text):
    return [0] + [m.end() for m in re.finditer("\n", text)]


def _line_of(starts, pos):
    return bisect.bisect_right(starts, pos)


def _cmake_args(text, i):
    """tokens of a CMake command's arguments from just after '(' -> (tokens, index after the closing ')').  Quoted and bracket arguments
    come back unquoted; nested parentheses are kept as '(' / ')' tokens."""
    n = len(text)
    toks, depth = [], 1
    while i < n:
        c = text[i]
        if c in " \t\r\n":
            i += 1
        elif c == "#":
            m = re.match(r"#\[(=*)\[", text[i:i + 40])
            if m:
                j = text.find("]" + m.group(1) + "]", i)
                i = n if j < 0 else j + len(m.group(1)) + 2
            else:
                j = text.find("\n", i)
                i = n if j < 0 else j
        elif c == "(":
            depth += 1
            toks.append("(")
            i += 1
        elif c == ")":
            depth -= 1
            i += 1
            if depth == 0:
                return toks, i
            toks.append(")")
        elif c == '"':
            j = i + 1
            while j < n and text[j] != '"':
                j += 2 if text[j] == "\\" else 1
            toks.append(text[i + 1:j])
            i = j + 1
        elif c == "[" and re.match(r"\[=*\[", text[i:i + 40]):
            m = re.match(r"\[(=*)\[", text[i:i + 40])
            close = "]" + m.group(1) + "]"
            j = text.find(close, i)
            j = n if j < 0 else j
            toks.append(text[i + len(m.group(0)):j])
            i = j + len(close)
        else:
            j, inq = i, False
            while j < n:
                ch = text[j]
                if inq:
                    if ch == "\\":
                        j += 1
                    elif ch == '"':
                        inq = False
                elif ch == '"':
                    inq = True
                elif ch in " \t\r\n()#":
                    break
                j += 1
            toks.append(text[i:j].replace('"', ""))
            i = max(j, i + 1)
    return toks, n


def cmake_commands(text):
    """-> [(line, name_lower, [arg tokens])] of every command call in a CMake file (comments skipped)"""
    out, i, n = [], 0, len(text)
    starts = _newline_starts(text)
    while i < n:
        c = text[i]
        if c == "#":
            m = re.match(r"#\[(=*)\[", text[i:i + 40])
            if m:
                j = text.find("]" + m.group(1) + "]", i)
                i = n if j < 0 else j + len(m.group(1)) + 2
            else:
                j = text.find("\n", i)
                i = n if j < 0 else j
            continue
        if c == '"':   # a stray quoted string at command level: skip it whole
            j = i + 1
            while j < n and text[j] != '"':
                j += 2 if text[j] == "\\" else 1
            i = j + 1
            continue
        m = _IDENT.match(text, i)
        if not m:
            i += 1
            continue
        j = m.end()
        k = j
        while k < n and text[k] in " \t":
            k += 1
        if k < n and text[k] == "(":
            args, end = _cmake_args(text, k + 1)
            out.append((_line_of(starts, i), m.group(0).lower(), args))
            i = end
        else:
            i = j
    return out


def _plat(tokens, off=frozenset()):
    """'no' when a CMake if() condition cannot hold on Linux (or names an option that defaults OFF), 'yes' when it does,
    '?' otherwise (flat conditions only)"""
    t = [x.strip() for x in tokens if x.strip()]
    if not t or "(" in t or ")" in t:
        return "?"
    terms, ops, i = [], [], 0
    while i < len(t):
        neg = False
        while i < len(t) and t[i].upper() == "NOT":
            neg = not neg
            i += 1
        if i >= len(t):
            return "?"
        v = "?"
        au = re.sub(r"^\$\{(.*)\}$", r"\1", t[i]).upper()
        if i + 2 < len(t) and t[i + 1].upper() in ("STREQUAL", "EQUAL") and au in ("CMAKE_SYSTEM_NAME", "CMAKE_HOST_SYSTEM_NAME"):
            val = t[i + 2].strip('"').lower()
            v = "yes" if val == "linux" else "no" if val in ("windows", "darwin", "android", "ios", "freebsd", "emscripten") else "?"
            i += 3
        else:
            if au in _NONLINUX or t[i] in off:
                v = "no"
            elif au in _LINUXISH:
                v = "yes"
            i += 1
        if neg and v != "?":
            v = "no" if v == "yes" else "yes"
        terms.append(v)
        if i < len(t):
            if t[i].upper() not in ("AND", "OR"):
                return "?"
            ops.append(t[i].upper())
            i += 1
    if not ops:
        return terms[0]
    if len(set(ops)) > 1:
        return "?"
    if ops[0] == "AND":
        return "no" if "no" in terms else "yes" if all(x == "yes" for x in terms) else "?"
    return "yes" if "yes" in terms else "no" if all(x == "no" for x in terms) else "?"


def _live_cmake_commands(cmds, off=frozenset()):
    """drop the commands inside if() branches that cannot be Linux or are guarded by an option that defaults OFF (the else() branch of such
    an if is kept); the if/else/endif commands themselves stay (the look-ahead of _cmake_items reads them)"""
    out, stack = [], []   # stack entries: [inactive, yes_seen]
    for line, name, args in cmds:
        if name == "if":
            if not any(s[0] for s in stack):
                out.append((line, name, args))
            p = _plat(args, off)
            stack.append([p == "no", p == "yes"])
        elif name in ("elseif", "else", "endif") and stack:
            if name == "elseif":
                p = _plat(args, off)
                stack[-1] = [p == "no" or stack[-1][1], stack[-1][1] or p == "yes"]
            elif name == "else":
                stack[-1] = [stack[-1][1], stack[-1][1]]
            else:
                stack.pop()
            if not any(s[0] for s in stack[:-1] if name != "endif") and not any(s[0] for s in stack if name == "endif"):
                out.append((line, name, args))
        elif not any(s[0] for s in stack):
            out.append((line, name, args))
    return out


_OFF = {"OFF", "FALSE", "NO", "N", "0", ""}
_ON = {"ON", "TRUE", "YES", "Y", "1"}
_TESTISH = re.compile(r"TEST|CHECK")      # (only when langs.py is missing; otherwise langs._is_test_switch decides)


def _off_options(all_cmds, doc_scope=None, forced_off=()):
    """options that default OFF, are never set ON by a set() and are not test switches by langs._is_test_switch (the plan turns those ON; CPPCHECK,
    ABI_CHECK, BENCH... switches are not), plus `forced_off` (the example / demo / benchmark switches langs._cmake_example_options turns OFF whatever
    their default), plus the documentation / man page switches whatever their default: the plan passes -D<name>=OFF for those (langs._cmake_doc_options), but only
    for options in the files langs._cmake_files reads (CMakeLists.txt and the first .cmake files of cmake/, CMake/, tests/, test/ of the project
    root).  doc_scope: one flag per entry of all_cmds, True when the plan reads that file (None = all of them); a doc switch in any other file is
    treated like every other option, so the configure step it guards still counts as live"""
    try:
        from langs import _is_doc_switch, _is_test_switch
    except ImportError:    # no langs.py next to this file: only the default-OFF options
        def _is_doc_switch(n):
            return False

        def _is_test_switch(n):
            return bool(_TESTISH.search(n.upper()))
    off, on, doc = set(), set(), set()
    for i, cmds in enumerate(all_cmds):
        scoped = doc_scope is None or doc_scope[i]
        for _, name, args in cmds:
            if scoped and name in ("option", "cmake_dependent_option") and args and re.match(r"^[A-Za-z0-9_]+$", args[0]) and _is_doc_switch(args[0]):
                doc.add(args[0])
            if (name == "option" or name.endswith("_option") or name == "xoption") and name != "cmake_dependent_option" and args and "$" not in args[0]:
                val = args[2].upper() if len(args) > 2 else ""
                if val in _OFF:
                    off.add(args[0])
            elif name == "set" and len(args) > 1 and args[1].upper() in _ON:
                on.add(args[0])
            elif name == "cmake_dependent_option" and args:
                on.add(args[0])
    return {o for o in off - on if not _is_test_switch(o)} | doc | set(forced_off)


def _fatal_follows(cmds, i, names):
    """the CMake idiom of a REQUIRED lookup: `if(NOT VAR)` (or VAR_FOUND) within the next few commands, then message(FATAL_ERROR ...)"""
    lows = {n.lower() for n in names}
    for j in range(i + 1, min(i + 7, len(cmds))):
        _, nm, a = cmds[j]
        if nm in ("find_program", "find_library", "find_path", "find_package", "pkg_check_modules"):
            continue
        if nm != "if":
            if nm in ("set", "message", "mark_as_advanced", "include") or nm == "endif":
                continue
            return False
        flat = [x for x in a if x not in "()"]
        if len(flat) == 2 and flat[0].upper() == "NOT" and flat[1].lower() in lows:
            for k in range(j + 1, min(j + 6, len(cmds))):
                _, n2, a2 = cmds[k]
                if n2 == "message" and a2 and a2[0].upper() in ("FATAL_ERROR", "SEND_ERROR"):
                    return True
                if n2 == "endif":
                    break
            return False
        if len(flat) == 3 and flat[1].upper() in ("STREQUAL", "MATCHES") and flat[0].lower() in lows and "NOTFOUND" in flat[2].upper():
            return True
    return False


def _pc_modules(toks):
    """module names of a pkg_check_modules call's tokens (versions and operators dropped)"""
    names = []
    skip = False
    for t in toks:
        for w in t.split():
            if w.upper() in _PKG_KW:
                continue
            if skip:
                skip = False
                continue
            if re.match(r"^(?:[<>=!]=?|=)$", w):
                skip = True
                continue
            if "$" in w:
                continue
            w = strip_version(w.strip("[]"))
            if w and re.match(r"^[\w.+-]+$", w) and not re.match(r"^\d[\d.]*$", w):
                names.append(w)
    return names


def _find_names(args):
    """positional / NAMES arguments of find_program|find_library|find_path|find_file -> (var, names, suffixes, required)"""
    if not args:
        return "", [], [], False
    var, names, suffixes, mode, req = args[0], [], [], None, False
    for t in args[1:]:
        u = t.upper()
        if u == "REQUIRED":
            req = True
            mode = "x"
        elif u in ("NAMES", "NAMES_PER_DIR"):
            mode = "n" if u == "NAMES" else mode
        elif u in ("PATH_SUFFIXES", "PATH_SUFFIX"):
            mode = "s"
        elif u in _FIND_KW:
            mode = "x"
        elif t in ("(", ")"):
            continue
        else:
            if mode is None:
                mode = "n"
            if "$" in t:
                continue
            for part in t.split(";"):
                if mode == "n" and part:
                    names.append(part)
                elif mode == "s" and part:
                    suffixes.append(part.strip("/"))
    return var, names, suffixes, req


def _find_package(args):
    """-> (name, components, version, required)"""
    if not args:
        return "", [], "", False
    name, comps, ver, req, mode = args[0], [], "", False, None
    for t in args[1:]:
        u = t.upper()
        if u == "REQUIRED":
            req, mode = True, "c"
        elif u == "COMPONENTS":
            mode = "c"
        elif u in _FP_ARGKW:
            mode = "x"
        elif u in _FP_FLAGS:
            mode = None
        elif t in ("(", ")"):
            continue
        elif mode == "c":
            comps += [c for c in t.split(";") if c and "$" not in c]
        elif mode is None and not ver and re.match(r"^\d+(\.\d+)*", t):
            ver = re.match(r"^\d+(\.\d+)*", t).group(0)
    return name, comps, ver, req


_DEV_HINT = re.compile(r"(?<![\w.+-])((?:lib)?[a-z0-9][a-z0-9.+-]*-dev)\b")


def _dev_hints(text):
    return [m.group(1) for m in _DEV_HINT.finditer(text) if not m.group(1).startswith("-")]


def _cmake_items(rel, cmds, provided):
    """items of one CMake file; `cmds` = cmake_commands() already filtered by _live_cmake_commands"""
    items = []

    def add(kind, names, line, **kw):
        if names:
            items.append(dict(kind=kind, names=names, where=f"{rel}:{line}", **kw))

    for i, (line, name, args) in enumerate(cmds):
        if name in ("find_package", "find_dependency"):
            pkg, comps, ver, req = _find_package(args)
            if pkg and "$" not in pkg:
                req = req or name == "find_dependency" or _fatal_follows(cmds, i, [pkg + "_FOUND", pkg.upper() + "_FOUND"])
                if req and _norm(pkg) not in provided:
                    add("find_package", [pkg], line, comps=comps, version=ver, all=True, call=f"find_package({pkg})")
        elif name in ("pkg_check_modules", "pkg_search_module"):
            toks = args[1:]
            if any(t.upper() == "REQUIRED" for t in toks) or (args and _fatal_follows(cmds, i, [args[0] + "_FOUND"])):
                add("pc", _pc_modules(toks), line, all=name == "pkg_check_modules", call=f"{name}({args[0]} ...)")
        elif name in ("find_program", "find_library", "find_path", "find_file"):
            var, names, suffixes, req = _find_names(args)
            if not (req or (var and _fatal_follows(cmds, i, [var]))):
                continue
            if name == "find_program":
                add("program", names, line, all=False, call=f"find_program({var})")
            elif name == "find_library":
                add("library", names, line, all=False, call=f"find_library({var})")
            else:
                add("header", [n for h in names for n in [h] + [f"{s}/{h}" for s in suffixes]], line, all=False, call=f"{name}({var})")
        elif name == "message" and args and args[0].upper() in ("FATAL_ERROR", "SEND_ERROR"):
            hs = [h for h in _dev_hints(" ".join(args[1:]))]
            add("hint", hs, line, all=True, call="message(FATAL_ERROR)")
    return items


def _norm(n):
    return re.sub(r"[^a-z0-9]", "", n.lower())


# ---- meson ----

def _meson_strip(text):
    """the file without # comments (string literals kept)"""
    out, i, n = [], 0, len(text)
    while i < n:
        c = text[i]
        if text.startswith("'''", i):
            j = text.find("'''", i + 3)
            j = n if j < 0 else j + 3
            out.append(text[i:j])
            i = j
        elif c == "'":
            j = i + 1
            while j < n and text[j] not in "'\n":
                j += 2 if text[j] == "\\" else 1
            out.append(text[i:j + 1])
            i = j + 1
        elif c == "#":
            j = text.find("\n", i)
            i = n if j < 0 else j
        else:
            out.append(c)
            i += 1
    return "".join(out)


def _split_args(text, i, quotes="'"):
    """arguments (top-level comma split, stripped) from just after an opening bracket -> (list, index after the closing one)"""
    n = len(text)
    depth, cur, args = 1, [], []
    while i < n:
        c = text[i]
        if c in quotes:
            if text.startswith("'''", i):
                j = text.find("'''", i + 3)
                j = n if j < 0 else j + 3
            else:
                j = i + 1
                while j < n and text[j] != c:
                    j += 2 if text[j] == "\\" else 1
                j += 1
            cur.append(text[i:j])
            i = j
            continue
        if c in "([{":
            depth += 1
        elif c in ")]}":
            depth -= 1
            if depth == 0:
                args.append("".join(cur).strip())
                return ([] if args == [""] else args), i + 1
        if c == "," and depth == 1:
            args.append("".join(cur).strip())
            cur = []
        else:
            cur.append(c)
        i += 1
    args.append("".join(cur).strip())
    return args, n


def _meson_items(rel, text):
    text = _meson_strip(text)
    starts = _newline_starts(text)
    items = []
    for m in re.finditer(r"(?<![\w.])(dependency|find_program)\s*\(|\.\s*(find_library)\s*\(", text):
        fn = m.group(1) or m.group(2)
        args, _ = _split_args(text, m.end())
        pos = [a[1:-1] for a in args if re.match(r"^'[^'\n]*'$", a) and a[1:-1]]
        kw = {}
        for a in args:
            km = re.match(r"^(\w+)\s*:\s*(.*)$", a, re.S)
            if km:
                kw[km.group(1)] = km.group(2).strip()
        req = kw.get("required", "true")
        if req == "false" or req.startswith(("get_option", "disabler")):
            continue
        if kw.get("method", "").strip("'") == "extraframework":
            continue
        line = _line_of(starts, m.start())
        names = [p for p in pos if "$" not in p]
        if not names:
            continue
        if fn == "dependency":
            items.append(dict(kind="meson", names=names[:1], alt=names[1:], comps=re.findall(r"'([^']+)'", kw.get("modules", "")),
                              where=f"{rel}:{line}", all=False, call=f"dependency('{names[0]}')"))
        elif fn == "find_program":
            items.append(dict(kind="program", names=names, where=f"{rel}:{line}", all=False, call=f"find_program('{names[0]}')"))
        else:
            items.append(dict(kind="library", names=names[:1], where=f"{rel}:{line}", all=False, call=f"find_library('{names[0]}')"))
    return items


# ---- autotools ----

_AC_MACROS = ("PKG_CHECK_MODULES_STATIC|PKG_CHECK_MODULES|AC_CHECK_LIB|AC_SEARCH_LIBS|AC_CHECK_HEADERS|AC_CHECK_HEADER|AC_PATH_PROGS|"
              "AC_PATH_PROG|AC_PATH_TOOL|AC_CHECK_PROGS|AC_CHECK_PROG|AC_CHECK_TOOLS|AC_CHECK_TOOL|AC_CONFIG_SUBDIRS")
_AC_CALL = re.compile(r"(?<![\w])(" + _AC_MACROS + r")\b\s*\(")
_AC_ERR = re.compile(r"AC_MSG_ERROR|AC_MSG_FAILURE")


def _ac_unquote(a):
    a = a.strip()
    while len(a) >= 2 and a[0] == "[" and a[-1] == "]":
        a = a[1:-1].strip()
    return a


def _ac_clean(text):
    text = re.sub(r"(?m)\bdnl\b.*$", "", text)
    return re.sub(r"(?m)^[ \t]*#.*$", "", text)


def _autoconf_scan(rel, text, defined, _via=""):
    """items of one text (a configure.ac or one macro body), without following the macros it invokes"""
    text = _ac_clean(text)
    starts = _newline_starts(text)
    items = []
    for m in _AC_CALL.finditer(text):
        mac = m.group(1)
        args, end = _split_args(text, m.end(), quotes="")
        a = [_ac_unquote(x) for x in args]
        where = f"{rel}:{_line_of(starts, m.start())}{_via}"

        def arg(k):
            return a[k] if k < len(a) else ""

        if mac.startswith("PKG_CHECK_MODULES"):
            if arg(3) == "" or _AC_ERR.search(arg(3)):
                mods = _pc_modules([arg(1)])
                if mods:
                    items.append(dict(kind="pc", names=mods, where=where, all=True, call=f"{mac}({arg(0)})"))
        elif mac == "AC_CHECK_LIB":
            if _AC_ERR.search(arg(3)) and re.match(r"^[\w.+-]+$", arg(0)):
                items.append(dict(kind="library", names=[arg(0)], where=where, all=False, call=f"{mac}({arg(0)})"))
        elif mac == "AC_SEARCH_LIBS":
            if _AC_ERR.search(arg(3)):
                libs = [x for x in arg(1).split() if re.match(r"^[\w.+-]+$", x)]
                items.append(dict(kind="library", names=libs, where=where, all=False, call=f"{mac}({arg(0)})"))
        elif mac in ("AC_CHECK_HEADER", "AC_CHECK_HEADERS"):
            if _AC_ERR.search(arg(2)):
                hs = [x for x in arg(0).split() if "$" not in x and re.match(r"^[\w./+-]+$", x)]
                items.append(dict(kind="header", names=hs, where=where, all=True, call=f"{mac}({arg(0)[:40]})"))
        elif mac == "AC_CONFIG_SUBDIRS":
            items.append(dict(kind="reach", names=[x for x in arg(0).split() if x], where=where))
        else:   # the program macros
            nf = arg(3) if mac == "AC_CHECK_PROG" else arg(2)
            ok = bool(_AC_ERR.search(nf))
            if not ok and mac in ("AC_PATH_PROG", "AC_PATH_PROGS", "AC_CHECK_PROG", "AC_CHECK_PROGS") and arg(0):
                after = text[end:end + 400]
                ok = bool(re.match(r"(?s)[\s;]*(?:if|AS_IF|test)[^\n]{0,60}(?:-z|-n|x)\s*[\"']?(?:x)?\$\{?" + re.escape(arg(0)) + r"\b", after)
                          and _AC_ERR.search(after))
            progs = [x for x in arg(1).split() if "$" not in x and re.match(r"^[\w.+-]+$", x)]
            if ok and progs:
                items.append(dict(kind="program", names=progs, where=where, all=False, call=f"{mac}({arg(0)})"))
    # "please install libfoo-dev" in an error message
    for m in re.finditer(r"AC_MSG_(?:ERROR|FAILURE)\s*\(", text):
        args, _ = _split_args(text, m.end(), quotes="")
        hs = _dev_hints(args[0] if args else "")
        if hs:
            items.append(dict(kind="hint", names=hs, where=f"{rel}:{_line_of(starts, m.start())}{_via}", all=True, call="AC_MSG_ERROR"))
    macro_re = r"(?<![" + r"\w])(AX_[A-Z0-9_]+|" + "|".join([k for k, v in M4_MACROS.items() if v] + list(MACRO_EXTRA)) + r")" + r"\b"
    for mm in re.finditer(macro_re, text):
        if mm.group(1) not in defined:
            items.append(dict(kind="macro", names=[mm.group(1)], where=f"{rel}:{_line_of(starts, mm.start())}{_via}", all=True, call=mm.group(1)))
    for mm in re.finditer(r"(?<![" + chr(92) + "w])(" + "|".join(MACRO_LIBS) + ")" + chr(92) + "b", text):
        items.append(dict(kind="macrolib", names=[mm.group(1)], where=f"{rel}:{_line_of(starts, mm.start())}{_via}", all=True, call=mm.group(1)))
    return items


AC_MACRO_HOPS = 3   # how many macro calls deep the bodies of the project's own macros are followed (as before the memoization)


def _autoconf_items(rel, text, defined, bodies=None, _depth=0, _via=""):
    """items of a configure.ac; the bodies of the project's own macros (aclocal/*.m4, m4/*.m4) that it invokes are scanned too, up to AC_MACRO_HOPS
    calls deep.  Each body is scanned once (a gnulib-like tree of hundreds of macros with several calls each took seconds when every call chain
    was scanned again) and a later item with the same (kind, names) as an earlier one is dropped: _resolve_declared would skip it anyway."""
    items = _autoconf_scan(rel, text, defined, _via)
    if not bodies:
        return items
    seen = {(i["kind"], tuple(n.lower() for n in i["names"])) for i in items}
    frontier, visited = [(text, _via)], set()
    for _ in range(max(0, AC_MACRO_HOPS - _depth)):
        nxt = []
        for t, via in frontier:
            called = set(re.findall(r"\w+", _ac_clean(t)))
            for name, body in bodies.items():
                if name in called and name not in visited:
                    visited.add(name)
                    chain = f"{via} via {name}"
                    for i in _autoconf_scan(rel, body, defined, chain):
                        key = (i["kind"], tuple(n.lower() for n in i["names"]))
                        if i["kind"] != "reach" and key not in seen:
                            seen.add(key)
                            items.append(i)
                    nxt.append((body, chain))
        frontier = nxt
    return items


def _macro_bodies(files):
    """AC_DEFUN([NAME], [body]) of the checkout's own macro files -> {NAME: body}"""
    out = {}
    for p in files:
        try:
            t = _ac_clean(read_text_bounded(p))
        except OSError:
            continue
        for m in re.finditer(r"AC_DEFUN\s*\(", t):
            args, _ = _split_args(t, m.end(), quotes="")
            if len(args) >= 2:
                name = _ac_unquote(args[0])
                if re.match(r"^[A-Za-z_]\w*$", name) and name not in out:
                    out[name] = ",".join(args[1:])
    return out


def _defined_macros(files):
    out = set()
    for p in files:
        try:
            t = read_text_bounded(p)
        except OSError:
            continue
        out.update(re.findall(r"(?:AC_DEFUN|AU_DEFUN|m4_define|AC_DEFUN_ONCE)\s*\(\s*\[?\s*(\w+)", t))
    return out


# ---- scanning the checkout ----

def _git_submodule_paths(top):
    try:
        return {p.strip().strip("/") for p in re.findall(r"(?m)^[ \t]*path[ \t]*=[ \t]*(.+)$", read_text_bounded(Path(top) / ".gitmodules", top))}
    except OSError:
        return set()


def _ref(call_dir, root_rel, arg):
    """a directory/file reference of add_subdirectory/include/subdir/AC_CONFIG_SUBDIRS -> ("exact"|"suffix", path relative to the checkout)"""
    a = arg.strip().strip("\"'")
    m = re.match(r"^\$\{(\w+)\}[/\\]*(.*)$", a)
    if m:
        var, rest = m.group(1), m.group(2)
        base = (call_dir if var in ("CMAKE_CURRENT_SOURCE_DIR", "CMAKE_CURRENT_LIST_DIR") else
                root_rel if var in ("CMAKE_SOURCE_DIR", "PROJECT_SOURCE_DIR", "CMAKE_HOME_DIRECTORY") else None)
        if base is not None and "$" not in rest:
            return "exact", posixpath.normpath(posixpath.join(base, rest)) if (base or rest) else "."
        rest = "/".join(s for s in re.split(r"[/\\]+", rest) if s and "$" not in s and s not in (".", ".."))
        return "suffix", rest
    if "$" in a:
        return "suffix", "/".join(s for s in re.split(r"[/\\]+", a) if s and "$" not in s and s not in (".", ".."))
    return "exact", posixpath.normpath(posixpath.join(call_dir, a.replace("\\", "/")))


def _scan_files(root, top):
    root, top = Path(root), Path(top)
    cand = {"cmake": [], "meson": [], "ac": [], "m4": []}
    for dp, dns, fns in os.walk(root):
        dns[:] = sorted(d for d in dns if d not in _SKIP_DIRS and not d.startswith("cmake-build") and not os.path.islink(os.path.join(dp, d)))
        for f in sorted(fns):
            lf = f.lower()
            kind = ("cmake" if f == "CMakeLists.txt" or lf.endswith(".cmake") else "meson" if f == "meson.build"
                    else "ac" if f in ("configure.ac", "configure.in") else "m4" if lf.endswith(".m4") else None)
            if kind:
                p = Path(dp) / f
                try:
                    if p.is_symlink():    # a link is followed only when it stays inside the checkout and ends at a regular file
                        read_text_bounded(p, root, 1)
                    if p.stat().st_size <= _MAX_FILE:
                        cand[kind].append(p)
                except OSError:
                    pass
    return cand


def declared_items(testbed_dir, subdir=""):
    """-> (items, vendored dirs that were not scanned): the REQUIRED dependencies the build files of the checkout declare"""
    top = Path(testbed_dir)
    root = top / subdir if subdir else top
    if not root.is_dir():
        return [], []
    root_rel = subdir.strip("/") if subdir else "."
    cand = _scan_files(root, top)
    subm = _git_submodule_paths(top)

    def rel(p):
        r = str(Path(p).relative_to(top)).replace("\\", "/")
        return r

    def reldir(p):
        d = posixpath.dirname(rel(p))
        return d or "."

    def vendored(p):
        d = reldir(p)
        inner = d[len(root_rel):].strip("/") if root_rel != "." and d.startswith(root_rel) else ("" if d == "." else d)
        if any(s.lower() in _VENDOR_DIRS for s in inner.split("/") if s):
            return True
        return any(d == s or d.startswith(s + "/") for s in subm if not (root_rel != "." and (root_rel == s or root_rel.startswith(s + "/"))))

    texts = {}

    def text_of(p):
        if p not in texts:
            try:
                texts[p] = read_text_bounded(p)
            except OSError:
                texts[p] = ""
        return texts[p]

    raw_cmds = {p: cmake_commands(text_of(p)) for p in cand["cmake"]}
    allfiles = cand["cmake"] + cand["meson"] + cand["ac"]
    live = [p for p in allfiles if not vendored(p)]
    try:     # the files whose doc options the plan switches OFF (langs._cmake_files of the project root); no langs.py: none
        from langs import _cmake_files
        plan_files = {os.path.normcase(os.path.normpath(os.path.join(str(root), r))) for r in _cmake_files(str(root))}
    except ImportError:
        plan_files = set()
    in_plan = [p for p in live if p in raw_cmds]
    try:     # the example / demo / benchmark switches the plan turns OFF (the same decision as the plan's: tests that need them keep them ON)
        from langs import _cmake_example_options
        forced = _cmake_example_options(str(root), str(top))
    except ImportError:
        forced = []
    off = _off_options([raw_cmds[p] for p in in_plan], [os.path.normcase(os.path.normpath(str(p))) in plan_files for p in in_plan], forced)
    cm_cmds = {p: _live_cmake_commands(c, off) for p, c in raw_cmds.items()}
    provided = set()      # find_package names the checkout provides itself (normalized: FastFloat = fast_float)
    for p in live:
        if p in cm_cmds:
            for _, name, args in cm_cmds[p]:
                if name in ("project", "fetchcontent_declare", "externalproject_add") and args:
                    provided.add(_norm(args[0]))
    for dp, _, fns in os.walk(root):
        for f in fns:
            m = re.match(r"^(.+?)-?config\.cmake(?:\.in)?$", f, re.I)
            if m and not vendored(Path(dp) / f):
                provided.add(_norm(m.group(1)))
    defined = _defined_macros(cand["m4"] + cand["ac"])
    bodies = _macro_bodies(cand["m4"] + cand["ac"])

    exact, suffix = set(), set()    # references made by scanned files
    items, scanned = [], set()

    def add_ref(call_dir, arg, is_cmake_include=False):
        k, path = _ref(call_dir, root_rel, arg)
        if not path:
            return
        (exact if k == "exact" else suffix).add(path[:-6] if is_cmake_include and path.endswith(".cmake") else path)

    def reaches(p):
        d = reldir(p)
        keys = {d}
        if p.suffix == ".cmake":
            keys.add(rel(p)[:-6])
        return bool(keys & exact) or any(k == s or k.endswith("/" + s) for k in keys for s in suffix)

    def scan(p):
        r, d = rel(p), reldir(p)
        if p.name == "meson.build":
            its = _meson_items(r, text_of(p))
            for m in re.finditer(r"(?<![\w.])subdir\s*\(\s*'([^']+)'", _meson_strip(text_of(p))):
                add_ref(d, m.group(1))
        elif p.name in ("configure.ac", "configure.in"):
            its = _autoconf_items(r, text_of(p), defined, bodies)
            for it in its:
                if it["kind"] == "reach":
                    for x in it["names"]:
                        add_ref(d, x)
            its = [i for i in its if i["kind"] != "reach"]
        else:
            cmds = cm_cmds[p]
            for _, name, args in cmds:
                if name == "add_subdirectory" and args:
                    add_ref(d, args[0])
                elif name == "include" and args:
                    add_ref(d, args[0], True)
            its = _cmake_items(r, cmds, provided)
        items.extend(its)

    pending = list(live)
    while True:
        while pending:
            p = pending.pop()
            if p not in scanned:
                scanned.add(p)
                scan(p)
        pending = [p for p in allfiles if p not in scanned and reaches(p)]
        if not pending:
            break
    skipped = sorted({reldir(p) for p in allfiles if p not in scanned})
    items.sort(key=lambda it: (it["where"].partition(":")[0], int(re.search(r":(\d+)", it["where"]).group(1))))
    return items, skipped


def _distro_boost(ix):
    try:
        v = ix.version("libboost-dev")
    except AttributeError:
        v = ""
    m = re.match(r"^(\d+)\.(\d+)", v or "")
    return (int(m.group(1)), int(m.group(2))) if m else None


def _resolve_declared(cx, it, seen):
    """resolve one scanned item; -> list of names that could not be mapped"""
    kind, names = it["kind"], it["names"]
    why0 = f"declared {it['where']} {it.get('call', '')}".strip()
    key = (kind, tuple(n.lower() for n in names))
    if key in seen:
        return []
    seen.add(key)
    ix = cx.ix
    if kind == "find_package":
        name = names[0]
        low = name.lower()
        if low in _NOISE:
            return []
        ver, comps = it.get("version"), it.get("comps") or []
        special = low in ("boost", "x11", "opengl", "doxygen", "mpi") or low.startswith(("qt", "python"))
        before = len(cx.unresolved)
        ok = handle_module(cx, name, comps if special else [], why0)
        if low == "boost" and ver:
            dist = _distro_boost(ix)
            if dist and _vkey(ver)[:2] > dist:
                tail = "parallel libboost1.NN-all-dev" if _boost_newer(cx, ver, why0) else "no newer libboost1.NN-all-dev in the distro"
                cx.reasons.append(f"Boost {ver} required, distro has {dist[0]}.{dist[1]} -> {tail} ({it['where']})")
        if ok:
            return []
        noapt = any(u.startswith("no apt package for") for u in cx.unresolved[before:])
        del cx.unresolved[before:]
        return [f"find_package:{name} ({'no apt package; ' if noapt else ''}{it['where']})"]
    if kind == "pc":
        bad = []
        for n in names:
            why = f"{why0} {n}"
            if cx.pc(n, why) or cx.pc("lib" + n, why) or cx.generic(n, why):
                if not it["all"]:
                    return []
                continue
            bad.append(f"pkgconfig:{n} ({it['where']})")
        return bad
    if kind == "meson":
        n, low = names[0], names[0].lower()
        if low in _NOISE:
            return []
        special = low in ("boost", "x11", "opengl") or low.startswith(("qt", "python"))
        before = len(cx.unresolved)
        ok = False
        if special or CURATED.get(low):
            ok = handle_module(cx, n, it.get("comps") or [] if special else [], why0)
        ok = ok or cx.pc(n, why0) or handle_module(cx, n, [], why0)
        for alt in it.get("alt", []):
            ok = ok or cx.pc(alt, why0) or handle_module(cx, alt, [], why0)
        if ok:
            return []
        del cx.unresolved[before:]
        return [f"meson-dep:{n} ({it['where']})"]
    if kind == "program":
        if any(cx.tb_has(n) for n in names):   # a script of the checkout itself (wrapper.py)
            return []
        if any(n in ix.installed or n in cx.have for n in names) or any(cx.program(n, why0) for n in names):
            return []
        return [f"program:{names[0]} ({it['where']})"]
    if kind == "library":
        for n in names:
            if re.sub(r"^lib|\.(so|a)$", "", n).lower() in _NOISE or cx.library(n, why0) or cx.pc(re.sub(r"^lib", "", n), why0):
                return []
        return [f"library:{names[0]} ({it['where']})"]
    if kind == "header":
        names = [h for h in names if not h.startswith(("linux/", "asm/", "asm-generic/", "sys/"))]   # linux-libc-dev / libc6-dev (installed, banned names)
        if it["all"]:
            return [f"header:{h} ({it['where']})" for h in names if not cx.tb_has(h) and not cx.header(h, why0)]
        if not names or any(cx.tb_has(h) for h in names) or any(cx.header(h, why0) for h in names):
            return []
        return [f"header:{names[0]} ({it['where']})"]
    if kind == "macrolib":
        cx.add_named(MACRO_LIBS[names[0]], why0)
        return []
    if kind == "hint":    # "please install libfoo-dev" in an error message of the build files
        for n in names:
            if cx.ix.has_pkg(n):
                cx.add_named([n], why0)
        return []
    if kind == "macro":
        mac = names[0]
        f = M4_MACROS.get(mac) or (mac.lower() + ".m4" if mac.startswith("AX_") else None)
        if f:
            cx.by_file("m4", f, why0, want_dev=False)
        cx.add_named(MACRO_EXTRA.get(mac, ()), why0)
    return []


def declared_packages(testbed_dir, lang, subdir="", index=None, have=()):
    """Packages for the REQUIRED dependencies the checkout's build files declare -> (packages, reasons, unresolved).
    `have` = packages already requested (manifest packages): never returned again.  No index: ([], ["ccdeps: no index"], [])."""
    if not testbed_dir:
        return [], [], []
    ix = index if index is not None else get_index(lang)
    if ix is None:
        return [], ["ccdeps: no index"], []
    items, skipped = declared_items(testbed_dir, subdir)
    cx = Ctx(ix, lang, str(testbed_dir), have)
    seen, unresolved = set(), []
    for it in items:
        try:
            unresolved += _resolve_declared(cx, it, seen)
        except Exception as e:  # noqa: BLE001  (a malformed build file must not stop the build)
            unresolved.append(f"error:{it.get('call', it['kind'])} {type(e).__name__} ({it['where']})")
    _boost_fixup(cx)
    unresolved += [u for u in cx.unresolved if not u.startswith(("already-present:", "no apt package for"))]
    reasons = list(cx.reasons)
    if len(cx.apt) > DECLARED_WARN:
        reasons.insert(0, f"ccdeps: {len(cx.apt)} declared packages (> {DECLARED_WARN}): check for an over-broad scan")
    if skipped:
        reasons.append("declared: not scanned (vendored, not reached): " + ", ".join(skipped[:8]) + (" ..." if len(skipped) > 8 else ""))
    return list(cx.apt), reasons, list(dict.fromkeys(unresolved))


# Where the prelude's task-specific layers start; pipeline._drop_failed_build_layers finds them in a legacy-builder log by these prefixes.
PRELUDE_APT_RUN = "RUN apt-get update -qq && (DEBIAN_FRONTEND=noninteractive apt-get install "
PRELUDE_CMAKE_RUN = "RUN curl -fsSL https://github.com/Kitware/CMake/releases/download/"


# Base-image packages that a requested package replaces (apt would have to remove them, which --no-remove forbids) may only be the ones of these name
# prefixes: libboost1.81-all-dev next to the image's libboost 1.74 set needs 68 removals (the -dev set plus libboost-mpi-python1.74.0),
# libcurl4-gnutls-dev (and libhts-dev, which depends on it) replaces libcurl4-openssl-dev; measured with `apt-get install -s` in
# rewive/swe-mera-{c,cpp}:v3, 2026-11-09 / 2026-11-10.  The prelude's per-package fallback asks apt which packages a package removes (a simulation) and
# installs it with exactly those removals in the same transaction (`pkg r1- r2-`) when every one of them is of this family and none was requested itself;
# any other removal keeps --no-remove and the install fails as `apt conflict`, as before.
APT_REPLACEABLE = ("libboost", "libcurl4")


# gcc: the library goes onto every link line AFTER the objects and the driver's own libs, behind --as-needed, through the `*libgcc:` section of gcc's default specs
# file.  Only an object that references libunwind gets it as DT_NEEDED: the pdal-shaped shared library that calls unw_step, and whoever links it; a plain C++
# program keeps libgcc_s as its unwinder (measured in rewive/swe-mera-cpp:v3: CMake Ninja/Makefiles and autotools, `LD_DEBUG=bindings`; an LDFLAGS entry before
# the objects made libunwind.so.8 the first DT_NEEDED of every binary and libstdc++'s `_Unwind_RaiseException` bound to it).  Plain Makefiles that set LDFLAGS
# are not in the way, nor is -static (nor -m32: the multilib search has no 32-bit libunwind, `cannot find -lunwind`).
# The file installed as `<libgcc dir>/specs` REPLACES gcc's built-in specs (they are read only when no such file exists), so it must be the whole of
# `gcc -dumpspecs` with only the `*libgcc:` body extended: a file holding the one section loses LINK_EH_SPEC (`--eh-frame-hdr`) and LINK_BUILDID_SPEC, and
# every C++ throw of the image ends in std::terminate (review18 BLOCKER; a file given with `-specs=` is read after the built-ins and hides that).  The
# installed file is checked without any -specs=: a C++ throw/catch (when g++ exists) must run and its ELF must hold GNU_EH_FRAME and a build id, a C program
# must run, and a program that references libunwind (header + unw_* calls, no -lunwind on the command line) must link and run.  Any failure removes the file
# (the build then fails as before the repair).  A gcc without a `*libgcc:` section, or an image that has a specs file already, gets none.
# The RUN line is one `if` list: it works the same under /bin/sh with or without `set -e`.
UNWIND_SPECS_RUN = (
    "RUN if d=$(dirname \"$(gcc -print-libgcc-file-name)\") && [ ! -e \"$d/specs\" ] && w=/tmp/swemera-unw-chk && mkdir -p \"$w\" && "
    "gcc -dumpspecs | awk -v add='%{!static:%{!static-pie:%{!m32:--push-state --as-needed @SW@ --pop-state}}}' "
    "'/^[*]libgcc:$/{print;f=1;next} f==1&&$0!=\"\"{if(n++)print l;l=$0;next} f==1{print l \" \" add;f=2} {print} END{if(f==1)print l \" \" add}' > \"$w/specs\" && "
    "grep -qF -- '--as-needed @SW@ --pop-state' \"$w/specs\" && "
    "new=1 && cp \"$w/specs\" \"$d/specs\" && "
    "printf '%s\\n' 'int main(void){return 0;}' > \"$w/c.c\" && gcc \"$w/c.c\" -o \"$w/c\" && \"$w/c\" && "
    "{ ! command -v g++ >/dev/null 2>&1 || { "
    "printf '%s\\n' '#include <stdexcept>' '#include <cstdio>' "
    "'int main(){ try { throw std::runtime_error(\"caught-ok\"); } catch (const std::exception &e) { std::puts(e.what()); } return 0; }' > \"$w/t.cpp\" && "
    "g++ \"$w/t.cpp\" -o \"$w/t\" && \"$w/t\" > \"$w/t.out\" && [ \"$(cat \"$w/t.out\")\" = caught-ok ] && "
    "readelf -lW \"$w/t\" | grep -q GNU_EH_FRAME && readelf -n \"$w/t\" | grep -q 'Build ID'; }; } && "
    "@UCHK@"
    "; then echo 'swemera: libunwind specs installed'; "
    "else if [ -n \"${new:-}\" ]; then rm -f \"$d/specs\"; fi; echo 'swemera: libunwind specs NOT installed'; fi; rm -rf /tmp/swemera-unw-chk"
)
# a program that references libunwind, linked without -lunwind on the command line (only when the switches name -lunwind itself)
UNWIND_REF_CHECK = (
    "{ printf '%s\\n' '#define UNW_LOCAL_ONLY' '#include <libunwind.h>' "
    "'int main(void){ unw_context_t c; unw_cursor_t k; if (unw_getcontext(&c)) return 1; return unw_init_local(&k, &c) < 0; }' > \"$w/u.c\" && "
    "gcc \"$w/u.c\" -o \"$w/u\" && \"$w/u\"; }"
)


def prelude(apt, cmake, cc=""):
    """Dockerfile lines for the repaired dependencies, inserted after `USER root`.  cc = "clang-NN": the build compiles with that clang."""
    ld = sorted({a[3:] for a in (apt or ()) if a.startswith("ld:") and link_switch(a[3:])})
    apt = sorted({a for a in (apt or ()) if a and not a.startswith("ld:")})
    lines = []
    if apt:
        p = " ".join(apt)
        # --no-remove: a conflicting package fails instead of silently removing one the image (or an earlier package) needs.  The per-package
        # fallback names a failure for resolve: `swemera: apt failed <pkg>` when apt's output shows a download problem (a network blip: worth
        # a retry) and `swemera: apt conflict <pkg>` otherwise (never retried); the step fails when no package at all installed
        o = "-y -qq --no-install-recommends --no-remove -o Acquire::Retries=3"
        # "Unable to locate package" is a conflict only when the index is complete: the step's own `apt-get update` may have exited 0 after a partial
        # failure (a mirror missing from the index), which would make every package on it look nonexistent.  The index is refreshed once, here; an update
        # that reports a real index failure (APT_INDEX_ERR) makes the package `apt failed` (retried), a clean one gives the package one more try (with the removals
        # simulated again: the first simulation ran against the stale index); other
        # warnings (a duplicate sources entry, a third-party key) are normal on some images and are ignored.
        # The per-package loop installs with $nr (--no-remove).  When the package needs a replaceable one to go (see APT_REPLACEABLE), $nr is empty and the removals
        # are spelled out in the same transaction (`pkg r1- r2-`): a failed install then changes nothing, where a purge before it left the image without
        # boost 1.74 / libcurl4 and the step still succeeded.  (--no-remove refuses explicit removals too, measured in swe-mera-{c,cpp}:v3.)
        i = "DEBIAN_FRONTEND=noninteractive apt-get install -y -qq --no-install-recommends $nr -o Acquire::Retries=3 "
        fam = "|".join(f"{x}*" for x in APT_REPLACEABLE)
        purge = ('rem=$(DEBIAN_FRONTEND=noninteractive apt-get install -s -y --no-install-recommends "$p" 2>/dev/null | awk \'/^Remv/ {print $2}\'); safe=1; nr=--no-remove; xs=; '
                 f'for r in $rem; do case "$r" in {fam}) case " {p} " in *" $r "*) safe=0;; esac;; *) safe=0;; esac; done; '
                 'if [ -n "$rem" ] && [ $safe = 1 ]; then nr=; for r in $rem; do xs="$xs $r-"; done; fi; ')
        lines.append(PRELUDE_APT_RUN + f"{o} {p} || {{ ok=0; for p in {p}; do net=; {purge}out=$({i}"
                     '"$p"$xs 2>&1) && ok=1 || { echo "$out" | tail -n 5; '
                     "if echo \"$out\" | grep -q 'Unable to locate package'; then "
                     '[ -n "${fr+x}" ] || { fr=$(apt-get update -qq 2>&1); fc=$?; }; '
                     "if [ $fc -ne 0 ] || echo \"$fr\" | grep -qE '" + APT_INDEX_ERR + "'; then net=1; "
                     f'else {purge}out=$({i}"$p"$xs 2>&1) && {{ ok=1; continue; }}; fi; fi; '
                     f"if [ -n \"$net\" ] || echo \"$out\" | grep -qE '{APT_NET_ERR}'; then echo \"swemera: apt failed $p\"; else echo \"swemera: apt conflict $p\"; fi; }}; "
                     'done; [ $ok = 1 ]; }) && rm -rf /var/lib/apt/lists/*')
    if ld:
        sw = " ".join(link_switch(x) for x in ld)
        if re.match(r"^clang-\d+$", cc or ""):
            # clang ignores gcc's specs: its link line gets the switch through LDFLAGS (CMake's first configure, autotools and make read it; a Makefile that sets
            # `LDFLAGS =` itself ignores it).  It comes before the objects, where the distro's default --as-needed would drop the library, so it is switched off around
            # it, and -lgcc_s goes first: the first DT_NEEDED decides which library libstdc++'s `_Unwind_RaiseException` binds to (libunwind.so.8 exports it too),
            # and the project's other binaries must keep libgcc's unwinder
            lines.append('ENV LDFLAGS="${LDFLAGS:+$LDFLAGS }-Wl,--no-as-needed -lgcc_s ' + sw + ' -Wl,--as-needed"')
        else:
            uchk = UNWIND_REF_CHECK if "-lunwind" in sw.split() else "true"
            lines.append(UNWIND_SPECS_RUN.replace("@UCHK@", uchk).replace("@SW@", sw))
    if {"default-jdk-headless", "default-jdk"} & set(apt):   # /usr/lib/jvm/default-java comes from default-jre-headless, a dependency of both (jammy and bookworm)
        lines.append("ENV JAVA_HOME=/usr/lib/jvm/default-java")
    if cc and re.match(r"^clang-\d+$", cc):   # CMake, meson, autotools and make all read CC / CXX from the environment (image ENV: tests, gate and the agent see it too)
        lines.append(f"ENV CC={cc} CXX=clang++-{cc[6:]}")
    if cmake:
        lines.append(f"{PRELUDE_CMAKE_RUN}v{cmake}/cmake-{cmake}-linux-x86_64.tar.gz"
                     " | tar -xz --strip-components=1 -C /usr/local && cmake --version")
    return "\n".join(lines) + ("\n" if lines else "")


# ----------------------------------------------------------------------------------------------------------------------

def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    sub = ap.add_subparsers(dest="cmd", required=True)
    b = sub.add_parser("build-index", help="download Contents/Packages and write <out>/<distro>.sqlite")
    b.add_argument("--distro", required=True, choices=sorted(DISTROS))
    b.add_argument("--out", required=True)
    d = sub.add_parser("declared", help="declared REQUIRED dependencies of a checkout: declared DIR --lang c|cpp [--subdir S]")
    d.add_argument("dir")
    d.add_argument("--lang", required=True, choices=["c", "cpp"])
    d.add_argument("--subdir", default="")
    r = sub.add_parser("resolve", help="resolve a build log: resolve LOG --lang c|cpp [--testbed DIR]")
    r.add_argument("log")
    r.add_argument("--lang", required=True, choices=["c", "cpp"])
    r.add_argument("--testbed", default="")
    a = ap.parse_args(argv)
    if a.cmd == "build-index":
        build_index(a.distro, a.out)
    elif a.cmd == "declared":
        pk, why, unres = declared_packages(a.dir, a.lang, a.subdir)
        print(json.dumps({"apt": pk, "reasons": why, "unresolved": unres}, indent=1))
    else:
        rep, unres = analyze(Path(a.log).read_text(errors="replace"), a.lang, a.testbed)
        print(json.dumps({"apt": rep.apt, "cmake": rep.cmake, "reasons": rep.reasons, "unresolved": unres}, indent=1))


if __name__ == "__main__":
    main()
