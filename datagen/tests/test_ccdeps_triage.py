"""Generic resolver signals found by the 2026-11-09 triage of the C/C++ pilot (86 failed candidates), against a small synthetic apt index.
Each log excerpt is the shape of a real failure (the repository only shows in the test name's comment)."""
import sqlite3
import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
import ccdeps  # noqa: E402

CONTENTS = """\
usr/lib/x86_64-linux-gnu/libnetsnmp.so          libdevel/libsnmp-dev
usr/lib/x86_64-linux-gnu/pkgconfig/libzen.pc    libdevel/libzen-dev
usr/lib/x86_64-linux-gnu/libzen.so              libdevel/libzen-dev
usr/lib/x86_64-linux-gnu/pkgconfig/uuid.pc      libdevel/uuid-dev
usr/bin/cython3                                 python/cython3
usr/bin/cppcheck                                devel/cppcheck
usr/lib/python3/dist-packages/pytest/__init__.py  python/python3-pytest
usr/lib/python3/dist-packages/dbusmock/__init__.py  python/python3-dbusmock
"""

PACKAGES = "".join(f"Package: {p}\nVersion: 1\n\n" for p in (
    "libsnmp-dev", "libzen-dev", "uuid-dev", "cython3", "cppcheck", "python3-pytest", "python3-dbusmock", "python3-pytest-xdist",
    "qt6-base-private-dev", "qtbase5-private-dev", "libipc-run-perl", "libtap-parser-sourcehandler-pgtap-perl",
    "clang-14", "clang-16", "clang-19", "clang-format-19", "clang-tidy", "libc++-19-dev", "libc++abi-19-dev", "libc++-16-dev",
    "libstdc++-12-dev"))


@pytest.fixture(scope="module")
def ix(tmp_path_factory):
    d = tmp_path_factory.mktemp("aptindex")
    conn = sqlite3.connect(d / "bookworm.sqlite")
    ccdeps.create_schema(conn)
    ccdeps.ingest_contents(conn, CONTENTS.splitlines())
    ccdeps.ingest_packages(conn, PACKAGES)
    conn.executescript(ccdeps.INDEXES)
    conn.commit()
    conn.close()
    (d / "bookworm-installed.txt").write_text("libstdc++-12-dev\n")
    (d / "bookworm-cmake-modules").mkdir()
    return ccdeps.Index.open("bookworm", d)


def run(ix, log, have=()):
    return ccdeps.analyze(log, "cpp", None, have, index=ix)


def test_configure_with_option_names_the_library(ix):
    """389-ds-base: `configure: error: net-snmp not found, specify with --with-netsnmp.` -> libnetsnmp.so"""
    rep, unres = run(ix, "checking for net-snmp-config... no\nconfigure: error: net-snmp not found, specify with --with-netsnmp.\n")
    assert rep.apt == ["libsnmp-dev"], (rep, unres)
    # already installed: nothing new
    assert run(ix, "configure: error: net-snmp not found, specify with --with-netsnmp.\n", have={"libsnmp-dev"})[0].apt == []
    # an unknown option name is reported, nothing guessed; an error that does not say "missing" is not read
    rep, unres = run(ix, "configure: error: zzz not found, specify with --with-zzz\n")
    assert rep.apt == [] and "configure-with:zzz" in unres
    assert run(ix, "configure: error: option --with-netsnmp is deprecated\n")[0].apt == []


def test_configure_configuration_is_not_found(ix):
    """dvrescue: `configure: error: libzen configuration is not found`"""
    assert run(ix, "checking for libzen-config... no\nconfigure: error: libzen configuration is not found\n")[0].apt == ["libzen-dev"]


def test_meson_unknown_compiler_is_a_program(ix):
    """dwave-optimization: Cython as a meson language; the apt package ships cython3 only"""
    log = ("meson.build:1:0: ERROR: Unknown compiler(s): [['cython'], ['cython3']]\nThe following exception(s) were encountered:\n"
           "Running `cython -V` gave \"[Errno 2] No such file or directory: 'cython'\"\n")
    rep, unres = run(ix, log)
    assert rep.apt == ["cython3"], (rep, unres)
    rep, unres = run(ix, "ERROR: Unknown compiler(s): [['zzcc']]\n")
    assert rep.apt == [] and unres == ["compiler:zzcc"]


def test_cmake_notfound_program_that_is_run(ix):
    """opencpn: CMAKE_CXX_CPPCHECK = find_program(CPPCHECK_EXECUTABLE) result NOTFOUND, then `Error running 'CPPCHECK_EXECUTABLE-NOTFOUND'`"""
    log = ("FAILED: CMakeFiles/opencpn.dir/src/AboutFrame.cpp.o\n/usr/bin/cmake -E __run_co_compile --cppcheck=CPPCHECK_EXECUTABLE-NOTFOUND --source=/testbed/src/A.cpp\n"
           "Error running 'CPPCHECK_EXECUTABLE-NOTFOUND': \n")
    rep, unres = run(ix, log)
    assert rep.apt == ["cppcheck"], (rep, unres)
    # a status line that merely prints the variable is no failure
    assert run(ix, "-- Lapack include LAPACK_INCLUDE_DIRS-NOTFOUND\n")[0].apt == []


def test_qt_private_headers_directory(ix):
    """chiaki-ng: `Imported target "Qt::GuiPrivate" includes non-existent path ".../qt6/QtGui/6.2.4"`"""
    log = ('CMake Error in gui/CMakeLists.txt:\n  Imported target "Qt::GuiPrivate" includes non-existent path\n\n'
           '    "/usr/include/x86_64-linux-gnu/qt6/QtGui/6.2.4"\n\n  in its INTERFACE_INCLUDE_DIRECTORIES.  Possible reasons include:\n')
    assert run(ix, log)[0].apt == ["qt6-base-private-dev"]
    log5 = log.replace("qt6", "qt5").replace("6.2.4", "5.15.8").replace("Qt::GuiPrivate", "Qt5::GuiPrivate")
    assert run(ix, log5)[0].apt == ["qtbase5-private-dev"]
    # another missing path is not a Qt private directory
    assert run(ix, log.replace("/qt6/QtGui/6.2.4", "/foo/include"))[0].apt == []


def test_perl_modules(ix):
    """timescaledb: `-- Not running TAP tests: IPC::Run Perl module not found.`; a perl script: `Can't locate IPC/Run.pm in @INC`"""
    assert run(ix, "-- Not running TAP tests: IPC::Run Perl module not found.\n")[0].apt == ["libipc-run-perl"]
    assert run(ix, "Can't locate IPC/Run.pm in @INC (you may need to install the IPC::Run module) (@INC contains: /etc/perl)\n")[0].apt == ["libipc-run-perl"]
    rep, unres = run(ix, "Perl module Zz::Qq not found\n")
    assert rep.apt == [] and unres == ["perl:Zz::Qq"]


def test_cmake_message_that_names_the_dependency_first(ix):
    """bmx: `CMake Error at deps/libMXF/cmake/ext_uuid.cmake:15 (message):\\n  uuid dependency not found`"""
    log = ("CMake Error at deps/libMXF/cmake/ext_uuid.cmake:15 (message):\n  uuid dependency not found\nCall Stack (most recent call first):\n"
           "  deps/libMXF/CMakeLists.txt:77 (include)\n\n\n-- Configuring incomplete, errors occurred!\n")
    assert run(ix, log)[0].apt == ["uuid-dev"]
    # a sentence that merely contains the words is not an error message
    assert run(ix, "-- the uuid dependency not found (optional)\n")[0].apt == []


def test_stdlib_libcxx_switches_to_clang_with_libcxx(ix):
    """neural-amp-modeler-core: `c++: error: unrecognized command-line option '-stdlib=libc++'`"""
    log = "FAILED: tools/CMakeFiles/loadmodel.dir/loadmodel.cpp.o\n/usr/bin/c++ -stdlib=libc++ -std=c++20 -c x.cpp\nc++: error: unrecognized command-line option '-stdlib=libc++'\n"
    rep, unres = run(ix, log)
    assert rep.cc == "clang-19" and set(rep.apt) == {"clang-19", "libc++-19-dev", "libc++abi-19-dev"}, (rep, unres)
    assert any("clang-19" in r for r in rep.reasons)
    # switched already (the pipeline passes the marker): nothing more
    rep, unres = run(ix, log, have={"cc:clang-19", "clang-19"})
    assert rep.cc == "" and rep.apt == [] and unres == ["toolchain:clang"]


GCC_FAIL = ("[2/290] Building CXX object test/CMakeFiles/a.dir/a.cpp.o\nFAILED: test/CMakeFiles/a.dir/a.cpp.o \n/usr/bin/c++ -std=c++20 -c a.cpp\n"
            "/testbed/include/tuple.hpp:354:31: error: mismatched argument pack lengths while expanding 'equality_comparable_with<Ts, Us>'\n"
            "ninja: build stopped: subcommand failed.\n")


def test_compile_error_nothing_explains_falls_back_to_clang_once(ix):
    """cpp-baremetal-senders-and-receivers, functional (fn): gcc 12 rejects code clang 16+ accepts"""
    rep, unres = run(ix, GCC_FAIL)
    assert rep.cc == "clang-19" and rep.apt == ["clang-19"], (rep, unres)
    assert run(ix, GCC_FAIL, have={"cc:clang-19"})[0].cc == ""            # one switch per task
    assert run(ix, GCC_FAIL.replace("error: mismatched argument pack lengths", "internal compiler error: Segmentation fault"))[0].cc == "clang-19"


def test_no_clang_fallback_when_something_else_is_the_cause(ix):
    # a missing header (even one no package ships) is not a compiler problem
    miss = "FAILED: a.o\n/usr/bin/c++ -c a.cpp\n/testbed/a.cpp:3:10: fatal error: nosuch/zz.h: No such file or directory\n"
    rep, unres = run(ix, miss)
    assert rep.cc == "" and rep.apt == []
    # the error log of a link failure only
    assert run(ix, "FAILED: prog\n/usr/bin/ld: cannot find -lzzzz\ncollect2: error: ld returned 1 exit status\n")[0].cc == ""
    # a package was found for the same log: that is the repair, no compiler switch
    both = GCC_FAIL + "configure: error: libzen configuration is not found\n"
    rep, _ = run(ix, both)
    assert rep.apt == ["libzen-dev"] and rep.cc == ""
    # no compile command failed (only warnings)
    assert run(ix, "/testbed/a.cpp:3:10: warning: unused variable\n")[0].cc == ""


def test_prelude_sets_the_compiler_and_is_unchanged_without_it():
    base = ccdeps.prelude(["libfoo-dev"], "")
    assert ccdeps.prelude(["libfoo-dev"], "", "") == base and "ENV CC=" not in base
    text = ccdeps.prelude(["clang-19", "libfoo-dev"], "", "clang-19")
    assert "ENV CC=clang-19 CXX=clang++-19\n" in text and text.index("apt-get install") < text.index("ENV CC=")
    assert "ENV CC" not in ccdeps.prelude(["clang-19"], "", "gcc; rm -rf /")        # only clang-NN is accepted


def test_test_run_repair_reads_only_the_missing_tool_lines(ix):
    """pgbouncer: `/usr/bin/python3: No module named pytest` in `make check`; polkit: dbusmock imported by every meson test"""
    noise = "-- Could NOT find Doxygen (missing: DOXYGEN_EXECUTABLE)\nerror: 'x' was not declared in this scope\n[ RUN ] a\n"
    log = noise + "PYTHONIOENCODING=utf8 python3 -m pytest\n/usr/bin/python3: No module named pytest\nmake: *** [Makefile:158: check] Error 1\n"
    rep, unres = ccdeps.analyze(ccdeps.testrun_text(log), "cpp", None, (), index=ix)
    assert rep.apt == ["python3-pytest"], (rep, unres)
    assert ccdeps.testrun_text(log).count("\n") == 0                                  # one line kept
    polkit = "Traceback (most recent call last):\n  File \"t.py\", line 1, in <module>\nModuleNotFoundError: No module named 'dbusmock'\n"
    assert ccdeps.analyze(ccdeps.testrun_text(polkit), "cpp", None, (), index=ix)[0].apt == ["python3-dbusmock"]
    xd = "pytest: error: unrecognized arguments: -n auto\n  inifile: None\n"
    assert ccdeps.analyze(ccdeps.testrun_text(xd), "cpp", None, (), index=ix)[0].apt == ["python3-pytest-xdist"]
    assert ccdeps.analyze("pytest: error: unrecognized arguments: --foo\n", "cpp", None, (), index=ix)[0].apt == []
    # a compile error in the test output does not trigger the compiler fallback
    assert ccdeps.analyze(ccdeps.testrun_text(GCC_FAIL), "cpp", None, (), index=ix)[0].cc == ""
    assert ccdeps.testrun_text("") == "" and ccdeps.testrun_text(None) == ""


# ---- the after run (the test patch alone) never switches the compiler (Opus review 2026-11-09, defect 1)
AFTER_NO_MEMBER = ("[12/80] Building CXX object tests/CMakeFiles/unit.dir/test_parser.cpp.o\n"
                   "FAILED: tests/CMakeFiles/unit.dir/test_parser.cpp.o\n/usr/bin/c++ -std=c++17 -c /testbed/tests/test_parser.cpp\n"
                   "/testbed/tests/test_parser.cpp:42:15: error: 'class Parser' has no member named 'parse_strict'\n"
                   "ninja: build stopped: subcommand failed.\n")
AFTER_UNDECLARED = ("FAILED: tests/CMakeFiles/unit.dir/test_ring.cpp.o\n/usr/bin/c++ -std=c++20 -c /testbed/tests/test_ring.cpp\n"
                    "/testbed/tests/test_ring.cpp:17:9: error: 'RingBuffer' was not declared in this scope\n"
                    "/testbed/tests/test_ring.cpp:20:5: error: no matching function for call to 'push(int)'\n"
                    "make[2]: *** [tests/CMakeFiles/unit.dir/build.make:76: tests/CMakeFiles/unit.dir/test_ring.cpp.o] Error 1\n")


def test_after_run_compile_errors_do_not_switch_the_compiler(ix):
    """The test patch uses an API that only the gold patch adds: the after run fails to compile, which says nothing about the toolchain.
    With the toolchain fallback on (build / gold repairs) the same logs do pick clang-19: that is the regression this guards."""
    for log in (AFTER_NO_MEMBER, AFTER_UNDECLARED):
        assert ccdeps.analyze(log, "cpp", None, (), index=ix)[0].cc == "clang-19"        # (the build-time behaviour, unchanged)
        rep, unres = ccdeps.analyze(log, "cpp", None, (), index=ix, extra_files=["tests/test_parser.cpp"], exact_headers=True, toolchain=False)
        assert rep.cc == "" and rep.apt == [] and rep.cmake == "", (rep, unres)


def test_after_run_still_resolves_what_the_test_patch_really_needs(ix):
    """a library the new test links (ld: cannot find -lzen) is a dependency whatever else the log says"""
    log = AFTER_NO_MEMBER + "/usr/bin/ld: cannot find -lzen: No such file or directory\ncollect2: error: ld returned 1 exit status\n"
    rep, _ = ccdeps.analyze(log, "cpp", None, (), index=ix, extra_files=["tests/test_parser.cpp"], exact_headers=True, toolchain=False)
    assert rep.apt == ["libzen-dev"] and rep.cc == ""


# ---- apt bookkeeping (Opus review 2026-11-09, defects 2 and 4)
MISS_ZEN = "configure: error: libzen configuration is not found\n"


def test_apt_conflict_is_dropped_never_retried_and_not_asked_again(ix):
    """a package apt refused for a conflict (`swemera: apt conflict`) fails the same way every round: a retry only burns rebuilds"""
    rep, _ = run(ix, MISS_ZEN + "swemera: apt failed libzen-dev\n", have={"libzen-dev"})
    assert rep.apt == ["libzen-dev"] and rep.retry == ["libzen-dev"] and rep.drop == [] and not rep.conflict          # a network blip: retried
    rep, _ = run(ix, MISS_ZEN + "swemera: apt conflict libzen-dev\n", have={"libzen-dev"})
    assert rep.apt == [] and rep.retry == [] and rep.drop == ["libzen-dev"] and rep.conflict == ["libzen-dev"]
    assert any("apt conflict" in r for r in rep.reasons)
    # the later rounds do not see the marker any more, but the caller hands the refusal back
    rep, _ = ccdeps.analyze(MISS_ZEN, "cpp", None, (), index=ix, refused=["libzen-dev"])
    assert rep.apt == [] and rep.conflict == ["libzen-dev"] and any("not asked again" in r for r in rep.reasons)
    # a conflict-line in a log that does not concern the plan (the package is not in `have`) changes nothing
    assert not run(ix, MISS_ZEN + "swemera: apt conflict libother-dev\n")[0].conflict


def test_compiler_package_that_failed_to_download_is_retried_and_one_in_conflict_is_reset(ix):
    """clang-19 failed transiently: `ENV CC` would name a missing compiler, so the switch is asked again (kept in the plan);
    clang-19 in conflict: dropped, the compiler switch is cleared (pipeline.cc_repair puts the plan back to the image's gcc)"""
    have = {"clang-19", "cc:clang-19", "libzen-dev"}
    rep, _ = run(ix, "swemera: apt failed clang-19\n", have=have)
    assert rep.apt == ["clang-19"] and rep.retry == ["clang-19"] and rep.cc == "clang-19" and rep.drop == []
    rep, _ = run(ix, "swemera: apt conflict clang-19\n", have=have)
    assert rep.apt == [] and rep.cc == "" and rep.drop == ["clang-19"] and rep.conflict == ["clang-19"]
    # and a refused compiler is not switched to again
    assert ccdeps.analyze(GCC_FAIL, "cpp", None, (), index=ix, refused=["clang-19"])[0].cc == ""


def test_apt_unavailable_is_read_from_the_failed_prelude_step(tmp_path):
    step = ccdeps.prelude(["libzen-dev"], "").splitlines()[0]
    net = "E: Failed to fetch http://deb.debian.org/debian/pool/main/z/zen/libzen-dev.deb  Could not resolve 'deb.debian.org'\n"
    legacy = f"Step 4/12 : {step}\n ---> Running in 0123456789ab\nErr:1 http://deb.debian.org/debian bookworm InRelease\n  Temporary failure resolving 'deb.debian.org'\n" \
             f"The command '/bin/sh -c {step[4:]}' returned a non-zero code: 100\n"
    buildkit = f"#7 [3/9] {step}\n#7 2.1 {net}#7 ERROR: process \"/bin/sh -c {step[4:]}\" did not complete successfully: exit code: 100\n"
    for log in (legacy, buildkit):
        assert ccdeps.apt_unavailable(log), log
    # the step failed for a reason that is not the network (every package conflicts): a repair problem, not an outage
    conflict = f"Step 4/12 : {step}\nE: Unable to locate package libzen-dev\nswemera: apt conflict libzen-dev\nThe command '/bin/sh -c {step[4:]}' returned a non-zero code: 1\n"
    assert not ccdeps.apt_unavailable(conflict)
    # a network word in a log whose failing step is somewhere else (a git clone in the build) is not an apt outage
    assert not ccdeps.apt_unavailable("fatal: unable to access: Could not resolve host: github.com\nThe command '/bin/sh -c ./build.sh' returned a non-zero code: 1\n")
    assert not ccdeps.apt_unavailable("") and not ccdeps.apt_unavailable(None)
    # only the last attempt counts (build_env retries): an outage on attempt 1, a compile error on attempt 2
    assert not ccdeps.apt_unavailable("=== swemera build_env attempt 1\n" + legacy + "=== swemera build_env attempt 2\nFAILED: a.o\n")
    assert ccdeps.apt_unavailable("=== swemera build_env attempt 1\nFAILED: a.o\n=== swemera build_env attempt 2\n" + legacy)
