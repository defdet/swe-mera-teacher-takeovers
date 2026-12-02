"""Unit tests for datagen/ccdeps.py against a small synthetic apt index built here (nothing big is committed)."""
import json
import sqlite3
import sys
import threading
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
import ccdeps  # noqa: E402

FIX = Path(__file__).resolve().parent / "fixtures" / "ccdeps"

CONTENTS = """\
usr/include/apr-1.0/apr.h                       libs/libapr1-dev
usr/include/zlib.h                              libdevel/zlib1g-dev
usr/lib/x86_64-linux-gnu/libz.so                libdevel/zlib1g-dev
usr/lib/x86_64-linux-gnu/libz.a                 libdevel/zlib1g-dev
usr/lib/x86_64-linux-gnu/libapr-1.so            libdevel/libapr1-dev
usr/include/X11/Xlib.h                          x11/libx11-dev
usr/include/x86_64-linux-gnu/gmp.h              libs/libgmp-dev
usr/share/ECM/cmake/ECMConfig.cmake             devel/extra-cmake-modules
usr/lib/x86_64-linux-gnu/cmake/Qt5Widgets/Qt5WidgetsConfig.cmake  libdevel/qtbase5-dev
usr/lib/x86_64-linux-gnu/cmake/Qt5Core/Qt5CoreConfig.cmake        libdevel/qtbase5-dev
usr/lib/x86_64-linux-gnu/cmake/Boost-1.74.0/BoostConfig.cmake     libdevel/libboost1.74-dev
usr/lib/x86_64-linux-gnu/cmake/boost_system-1.74.0/boost_system-config.cmake  libdevel/libboost-system1.74-dev
usr/lib/x86_64-linux-gnu/libboost_system.so     libdevel/libboost-system1.74-dev
usr/lib/x86_64-linux-gnu/libboost_filesystem.so libdevel/libboost-filesystem1.74-dev
usr/lib/x86_64-linux-gnu/pkgconfig/libfoo.pc    libdevel/libfoo-dev
usr/lib/x86_64-linux-gnu/pkgconfig/gnutls.pc    libdevel/libgnutls28-dev
usr/lib/x86_64-linux-gnu/pkgconfig/libblake3.pc libdevel/libblake3-dev
usr/lib/x86_64-linux-gnu/pkgconfig/glib-2.0.pc  libdevel/libglib2.0-dev
usr/bin/bison                                   devel/bison
usr/bin/flex                                    devel/flex
usr/bin/python3                                 python/python3,python/python3-minimal
usr/share/aclocal/ax_check_compile_flag.m4      devel/autoconf-archive
usr/share/aclocal/lib-link.m4                   devel/gettext
usr/lib/python3/dist-packages/yaml/__init__.py  python/python3-yaml
usr/lib/python3/dist-packages/PyYAML-6.0.egg-info/PKG-INFO  python/python3-yaml
usr/include/config.h                            devel/pkga-dev,devel/pkgb-dev,devel/pkgc-dev,devel/pkgd-dev,devel/pkge-dev,devel/pkgf-dev,devel/pkgg-dev
usr/include/c++/12/format                       devel/libstdc++-12-dev
usr/share/doc/foo/README                        doc/foo
usr/lib/x86_64-linux-gnu/wx/include/gtk3-unicode-3.2/wx/setup.h  libdevel/libwxgtk3.2-dev
usr/include/boost/system/result.hpp             libdevel/libboost1.81-dev
usr/lib/x86_64-linux-gnu/pkgconfig/krb5-gssapi.pc  libdevel/heimdal-dev,libdevel/libkrb5-dev
usr/include/crack.h                             libdevel/libcrack2-dev
usr/lib/x86_64-linux-gnu/cmake/Qt6Core/Qt6CoreConfig.cmake        libdevel/qt6-base-dev
usr/lib/x86_64-linux-gnu/cmake/Qt6Svg/Qt6SvgConfig.cmake          libdevel/libqt6svg6-dev
usr/lib/x86_64-linux-gnu/cmake/Qt6Qml/Qt6QmlConfig.cmake          libdevel/qt6-declarative-dev
usr/lib/x86_64-linux-gnu/cmake/Qt6Quick/Qt6QuickConfig.cmake      libdevel/qt6-declarative-dev
usr/share/selinux/devel/Makefile                admin/selinux-policy-dev
usr/lib/postgresql/14/lib/pgxs/src/test/regress/pg_regress        database/postgresql-server-dev-14
usr/lib/postgresql/14/lib/pgxs/src/test/isolation/pg_isolation_regress  database/postgresql-server-dev-14
usr/bin/rustc                                   devel/rustc
usr/bin/cargo                                   devel/cargo
usr/bin/go                                      devel/golang-go,devel/gccgo-go
usr/bin/docker                                  admin/docker.io
usr/lib/x86_64-linux-gnu/cmake/Qt6OpenGL/Qt6OpenGLConfig.cmake  libdevel/libqt6opengl6-dev
usr/include/libelf.h                            libdevel/libelf-dev
usr/lib/x86_64-linux-gnu/libelf.so              libdevel/libelf-dev
usr/bin/pandoc                                  text/pandoc
usr/lib/x86_64-linux-gnu/libhogweed.so          libdevel/nettle-dev
usr/lib/x86_64-linux-gnu/libnettle.so           libdevel/nettle-dev
usr/lib/x86_64-linux-gnu/libidn2.so             libdevel/libidn2-dev
usr/lib/x86_64-linux-gnu/libgit2.so             libdevel/libgit2-dev
usr/include/lapack.h                            libdevel/liblapacke-dev
"""

PACKAGES = """\
Package: libapr1-dev
Version: 1.7

Package: zlib1g-dev
Version: 1.2

Package: libx11-dev
Version: 1.7

Package: libgmp-dev
Version: 6

Package: extra-cmake-modules
Version: 5.92

Package: qtbase5-dev
Version: 5.15

Package: libboost-dev
Version: 1.74
Depends: libboost1.74-dev (= 1.74.0-14)

Package: libboost1.74-dev
Version: 1.74

Package: libboost-system-dev
Version: 1.74
Depends: libboost-system1.74-dev (= 1.74.0-14)

Package: libboost-system1.74-dev
Version: 1.74

Package: libboost-filesystem-dev
Version: 1.74
Depends: libboost-filesystem1.74-dev (= 1.74.0-14)

Package: libboost-filesystem1.74-dev
Version: 1.74

Package: libfoo-dev
Version: 1

Package: libgnutls28-dev
Version: 3.7

Package: libblake3-dev
Version: 1

Package: libglib2.0-dev
Version: 2.72

Package: bison
Version: 3.8

Package: flex
Version: 2.6

Package: python3
Version: 3.10

Package: python3-minimal
Version: 3.10

Package: autoconf-archive
Version: 2021

Package: gettext
Version: 0.21

Package: python3-yaml
Version: 6

Package: libstdc++-12-dev
Version: 12

Package: pkga-dev
Version: 1
Provides: virtual-a

Package: pkgb-dev
Version: 1

Package: pkgc-dev
Version: 1

Package: pkgd-dev
Version: 1

Package: pkge-dev
Version: 1

Package: pkgf-dev
Version: 1

Package: pkgg-dev
Version: 1

Package: libzstd-dev
Version: 1

Package: libfmt-dev
Version: 9

Package: nlohmann-json3-dev
Version: 3

Package: libgtest-dev
Version: 1.11

Package: libssl-dev
Version: 3

Package: libspdlog-dev
Version: 1

Package: libcurl4-openssl-dev
Version: 7

Package: libcurl4-gnutls-dev
Version: 7

Package: libsqlite3-dev
Version: 3

Package: libnotinstalledthing-dev
Version: 1

Package: libwxgtk3.2-dev
Version: 3.2

Package: libboost1.81-dev
Version: 1.81

Package: libboost1.81-all-dev
Version: 1.81

Package: catch2
Version: 2

Package: heimdal-dev
Version: 7

Package: libkrb5-dev
Version: 1.19

Package: libcrack2-dev
Version: 2.9

Package: qt6-base-dev
Version: 6.2

Package: libqt6svg6-dev
Version: 6.2

Package: qt6-declarative-dev
Version: 6.2

Package: selinux-policy-dev
Version: 2

Package: postgresql-server-dev-14
Version: 14

Package: postgresql-server-dev-15
Version: 15

Package: postgresql-server-dev-all
Version: 238

Package: rustc
Version: 1.75

Package: cargo
Version: 1.75

Package: golang-go
Version: 1.18

Package: gccgo-go
Version: 1.18

Package: docker.io
Version: 20

Package: default-jdk-headless
Version: 1.11

Package: libqt6opengl6-dev
Version: 6.2

Package: libelf-dev
Version: 0.186

Package: pandoc
Version: 2.9

Package: nettle-dev
Version: 3.7

Package: libidn2-dev
Version: 2.3

Package: libgit2-dev
Version: 1.1

Package: liblapacke-dev
Version: 3.10
"""

INSTALLED = ["zlib1g-dev-not", "libc6-dev", "gettext-installed"]


@pytest.fixture(scope="module")
def ix(tmp_path_factory):
    d = tmp_path_factory.mktemp("aptindex")
    conn = sqlite3.connect(d / "jammy.sqlite")
    ccdeps.create_schema(conn)
    ccdeps.ingest_contents(conn, CONTENTS.splitlines())
    ccdeps.ingest_packages(conn, PACKAGES)
    conn.executescript(ccdeps.INDEXES)
    conn.commit()
    conn.close()
    (d / "jammy-installed.txt").write_text("\n".join(INSTALLED) + "\n")
    mods = d / "jammy-cmake-modules"
    mods.mkdir()
    (mods / "FindCups.cmake").write_text("find_path(CUPS_INCLUDE_DIR cups/cups.h)\nfind_library(CUPS_LIBRARIES NAMES cups)\n")
    return ccdeps.Index.open("jammy", d)


def read(name):
    return (FIX / name).read_text()


def run(ix, log, have=(), testbed=None, lang="c"):
    return ccdeps.analyze(log, lang, testbed, have, index=ix)


def test_classify():
    assert ccdeps.classify("usr/include/x86_64-linux-gnu/gmp.h") == ("inc", "gmp.h", "gmp.h")
    assert ccdeps.classify("usr/include/c++/12/format") is None
    assert ccdeps.classify("usr/lib/x86_64-linux-gnu/libz.so")[0] == "lib"
    assert ccdeps.classify("usr/lib/x86_64-linux-gnu/libz.so.1") is None
    assert ccdeps.classify("usr/lib/x86_64-linux-gnu/pkgconfig/zlib.pc") == ("pc", "zlib", "usr/lib/x86_64-linux-gnu/pkgconfig/zlib.pc")
    assert ccdeps.classify("usr/share/doc/foo/README") is None
    assert ccdeps.classify("usr/lib/python3/dist-packages/yaml/__init__.py") == ("py", "yaml", "yaml")
    assert ccdeps.classify("usr/lib/python3/dist-packages/PyYAML-6.0.egg-info/PKG-INFO") is None


def test_classify_pgxs_and_system_files():
    assert ccdeps.classify("usr/lib/postgresql/14/lib/pgxs/src/test/regress/pg_regress")[:2] == ("bin", "pg_regress")
    assert ccdeps.classify("usr/share/selinux/devel/Makefile") == ("sys", "Makefile", "usr/share/selinux/devel/Makefile")
    assert ccdeps.classify("usr/share/doc/foo/README") is None and ccdeps.classify("usr/lib/postgresql/14/lib/pgxs/src/Makefile.global") is None


def test_find_module_in_testbed(ix, tmp_path):
    (tmp_path / "cmake").mkdir()
    (tmp_path / "cmake" / "FindAPR.cmake").write_text(read("FindAPR.cmake"))
    rep, unres = run(ix, read("apr.log"), testbed=str(tmp_path))
    assert rep.apt == ["libapr1-dev"], rep
    assert any(r.startswith("Could NOT find APR") and "libapr1-dev" in r for r in rep.reasons)
    assert not unres


def test_find_module_from_image_dir(ix):
    log = "CMake Error at x.cmake:1 (message):\n  Could NOT find Cups (missing: CUPS_LIBRARIES CUPS_INCLUDE_DIR)\n"
    rep, unres = run(ix, log)
    assert rep.apt == [] and unres  # cups.h not in the synthetic index: reported, not guessed


def test_cmake_config_names(ix):
    rep = run(ix, read("ecm.log"))[0]
    assert rep.apt == ["extra-cmake-modules"]
    rep = run(ix, read("qt.log"))[0]
    assert rep.apt == ["qtbase5-dev"]


def test_curated_bison_and_have(ix):
    assert run(ix, read("bison.log"))[0].apt == ["bison"]
    assert run(ix, read("bison.log"), have={"bison"})[0].apt == []


def test_cmake_upgrade(ix):
    rep = run(ix, read("cmakever.log"))[0]
    assert rep.cmake == "3.31.6" and rep.apt == []
    assert run(ix, "CMake Error at x:1 (cmake_minimum_required):\n  CMake 4.1 or higher is required.  You are running version 3.31.6\n")[0].cmake == "4.0.3"
    # already upgraded: the running version is new enough
    assert run(ix, "CMake Error:\n  CMake 3.28 or higher is required.  You are running version 3.31.6\n")[0].cmake == ""


def test_boost(ix):
    rep, unres = run(ix, read("boost_comp.log"))
    assert set(rep.apt) == {"libboost-dev", "libboost-system-dev", "libboost-filesystem-dev"}
    rep, unres = run(ix, read("boost_version.log").replace('"1.80"', '"1.90"'))
    assert rep.apt == [] and any("unsuitable" in u for u in unres)


def test_pkgconfig(ix):
    assert run(ix, read("pkgconfig_soft.log"))[0].apt == []
    assert run(ix, read("pkgconfig_req.log"))[0].apt == ["libfoo-dev"]
    rep = run(ix, read("configure_pc.log"))[0]
    assert set(rep.apt) == {"libfoo-dev", "libglib2.0-dev"}


def test_meson(ix):
    rep = run(ix, read("meson.log"))[0]
    assert set(rep.apt) == {"libgnutls28-dev", "libblake3-dev"}


def test_headers_skip_checkout(ix, tmp_path):
    (tmp_path / "src" / "generated").mkdir(parents=True)
    (tmp_path / "src" / "generated" / "version.h").write_text("")
    rep, unres = run(ix, read("header.log"), testbed=str(tmp_path))
    assert rep.apt == ["libx11-dev"] and not unres  # generated/version.h exists in the checkout: skipped, no signal
    rep, unres = run(ix, read("header.log"))
    assert rep.apt == ["libx11-dev"] and unres == ["header:generated/version.h"]


def test_header_subdir_arch_and_ambiguous(ix):
    assert run(ix, "a.c:1:10: fatal error: gmp.h: No such file or directory\n")[0].apt == ["libgmp-dev"]
    assert run(ix, "a.c:1:10: fatal error: apr.h: No such file or directory\n")[0].apt == ["libapr1-dev"]
    rep, unres = run(ix, "a.c:1:10: fatal error: config.h: No such file or directory\n")
    assert rep.apt == [] and unres  # 7 providers: ambiguous
    assert run(ix, "a.c:1:10: fatal error: format: No such file or directory\n")[0].apt == []


def test_autoreconf_macros(ix):
    rep = run(ix, read("autoreconf.log"))[0]
    assert set(rep.apt) == {"autoconf-archive", "gettext"}  # ax_check_compile_flag.m4 and lib-link.m4


def test_link_and_python(ix):
    rep, unres = run(ix, read("ldlib.log"))
    assert rep.apt == ["zlib1g-dev"] and unres == ["library:nosuchlib"]
    assert run(ix, read("pymod.log"))[0].apt == ["python3-yaml"]


def test_programs_installed_filter(ix):
    log = "bash: line 3: flex: command not found\nmake: gettext: No such file or directory\n"
    rep = run(ix, log)[0]
    assert rep.apt[0] == "flex"
    # python3 is provided by python3 and python3-minimal: shorter name wins, and an installed one suppresses the signal
    ix2 = ccdeps.Index(ix.path, installed=ix.installed | {"python3-minimal"}, modules_dir=ix.modules_dir)
    assert run(ix2, "bash: python3: command not found\n")[0].apt == []
    assert run(ix, "bash: python3: command not found\n")[0].apt == ["python3"]


def test_last_attempt_only(ix):
    rep = run(ix, read("multi_attempt.log"))[0]
    assert rep.apt == ["zlib1g-dev"]


def test_cap_and_ban():
    assert ccdeps.banned("libfoo-dbg") and ccdeps.banned("nvidia-cuda-toolkit") and ccdeps.banned("cuda-toolkit-12")
    assert not ccdeps.banned("libfoo-dev")


def test_promote(ix):
    assert ccdeps._promote(ix, "libboost-system1.74-dev") == "libboost-system-dev"
    assert ccdeps._promote(ix, "libgmp-dev") == "libgmp-dev"


def test_prelude():
    assert ccdeps.prelude([], "") == ""
    p = ccdeps.prelude(["b", "a", "b"], "3.31.6")
    lines = p.rstrip("\n").split("\n")
    o = "-y -qq --no-install-recommends --no-remove -o Acquire::Retries=3"
    assert lines[0].startswith(f"RUN apt-get update -qq && (DEBIAN_FRONTEND=noninteractive apt-get install {o} a b || {{ ok=0; for p in a b;")
    assert lines[0].endswith('then echo "swemera: apt failed $p"; else echo "swemera: apt conflict $p"; fi; }; done; [ $ok = 1 ]; }) && rm -rf /var/lib/apt/lists/*')
    assert lines[1].startswith("RUN curl -fsSL https://github.com/Kitware/CMake/releases/download/v3.31.6/cmake-3.31.6-linux-x86_64.tar.gz")
    assert ccdeps.prelude(["x"], "").count("\n") == 1
    assert ccdeps.prelude([], "4.0.3").startswith("RUN curl")


def test_manifest(ix, tmp_path):
    (tmp_path / "vcpkg.json").write_text(json.dumps({"dependencies": [
        "fmt", {"name": "spdlog"}, {"name": "zlib", "platform": "windows"}, {"name": "nonexistent-thing"},
        {"name": "vcpkg-cmake", "host": True}, "boost-system", "nlohmann-json", "libzstd"]}))
    (tmp_path / "conanfile.txt").write_text("[requires]\ngtest/1.12.1\nopenssl/3.1@user/channel\n[generators]\ncmake\n")
    (tmp_path / "conanfile.py").write_text('class C:\n    requires = "curl/8.0", "sqlite3/3.4"\n    def requirements(self):\n        self.requires("zlib/1.2")\n')
    got = ccdeps.manifest_packages(str(tmp_path), "c", index=ix)
    assert got == sorted(["libfmt-dev", "libspdlog-dev", "libboost-system-dev", "nlohmann-json3-dev", "libzstd-dev",
                          "libgtest-dev", "libssl-dev", "libcurl4-openssl-dev", "libsqlite3-dev", "zlib1g-dev"])


def test_threads_and_readonly(ix):
    out = []

    def work():
        out.append(run(ix, read("ldlib.log"))[0].apt)
    ts = [threading.Thread(target=work) for _ in range(6)]
    [t.start() for t in ts]
    [t.join() for t in ts]
    assert out == [["zlib1g-dev"]] * 6
    with pytest.raises(sqlite3.OperationalError):
        ix._conn().execute("INSERT INTO meta VALUES('x','y')")


def test_no_index_still_answers_cmake(monkeypatch):
    monkeypatch.setattr(ccdeps, "get_index", lambda lang: None)
    rep = ccdeps.resolve(read("cmakever.log"), "c", None, ())
    assert rep.cmake == "3.31.6" and rep.apt == []



def test_arch_include_tree(ix):
    assert run(ix, "a.cpp:1:10: fatal error: wx/setup.h: No such file or directory\n")[0].apt == ["libwxgtk3.2-dev"]


def test_boost_parallel_version(ix):
    log = ("CMake Error at /usr/share/cmake-3.25/Modules/FindPackageHandleStandardArgs.cmake:230 (message):\n"
           '  Could NOT find Boost: Found unsuitable version "1.74.0", but required is at\n  least "1.80" (found /usr/include, )\n')
    rep, unres = run(ix, log)
    assert rep.apt == ["libboost1.81-all-dev"], rep
    rep, _ = run(ix, "x.cpp:1:10: fatal error: boost/system/result.hpp: No such file or directory\n" + read("boost_comp.log"))
    assert rep.apt == ["libboost1.81-all-dev"]  # no mixing with the 1.74 libboost-*-dev


def test_preferred_and_unknown_command(ix):
    assert run(ix, 'Dependency "krb5-gssapi" not found, tried pkgconfig\n')[0].apt == ["libkrb5-dev"]
    assert run(ix, 'CMake Error at CMakeLists.txt:5 (catch_discover_tests):\n  Unknown CMake command "catch_discover_tests".\n')[0].apt == ["catch2"]


def test_configure_probe_needs_error_mention(ix):
    log = "checking for flex... no\nchecking for bison... no\nconfigure: error: bison is required\n"
    assert run(ix, log)[0].apt == ["bison"]
    assert run(ix, "checking for flex... no\n")[0].apt == []


def test_soft_cmake_probe_only_with_project_error(ix):
    soft = "-- Could NOT find BISON (missing: BISON_EXECUTABLE)\n"
    assert run(ix, soft)[0].apt == []
    assert run(ix, soft + "CMake Error at CMakeLists.txt:7 (message):\n  bison not found\n")[0].apt == ["bison"]


# ---------------------------------------------------------------------------------- gaps found by the C/C++ pilot (real log excerpts)
def test_autoconf_required_header(ix):
    """389-ds-base: `configure: error: unable to locate required header crack.h`"""
    rep, unres = run(ix, read("configure_header.log"))
    assert rep.apt == ["libcrack2-dev"] and not unres
    assert run(ix, "configure: error: cannot find header sys/nothere.h\n")[1] == ["header:sys/nothere.h"]


def test_qt_component_failures(ix):
    """chiaki-ng: Qt6Config.cmake found but Svg/Qml/Quick components not: the component dev packages, found through Qt6<Comp>Config.cmake"""
    rep, unres = run(ix, read("qt_component.log"))
    assert set(rep.apt) == {"qt6-base-dev", "libqt6svg6-dev", "qt6-declarative-dev"} and not unres


def test_absolute_system_path(ix):
    """bluechi: `make: /usr/share/selinux/devel/Makefile: No such file or directory`; the index here holds the file as a sys row"""
    rep, unres = run(ix, read("selinux_path.log"))
    assert rep.apt == ["selinux-policy-dev"] and not unres
    rep, unres = run(ix, "make: /usr/share/nothing/here/Makefile: No such file or directory\n")
    assert rep.apt == [] and unres == ["path:/usr/share/nothing/here/Makefile"]
    assert run(ix, "cc: /usr/include/foo.h: No such file or directory\n")[0].apt == []      # headers are the header rule's business


def test_absolute_system_path_curated_table_for_an_older_index(ix, tmp_path):
    """an index built before the sys rule of classify() has no row for the file: the curated table answers"""
    conn = sqlite3.connect(tmp_path / "jammy.sqlite")
    ccdeps.create_schema(conn)
    ccdeps.ingest_contents(conn, [l for l in CONTENTS.splitlines() if "selinux" not in l and "pgxs" not in l])
    ccdeps.ingest_packages(conn, PACKAGES)
    conn.commit()
    conn.close()
    old = ccdeps.Index(tmp_path / "jammy.sqlite")
    assert run(old, read("selinux_path.log"))[0].apt == ["selinux-policy-dev"]
    assert run(old, read("pg_regress.log"))[0].apt == ["postgresql-server-dev-15"]      # newest one the distro has (no pgxs rows either)


def test_optional_meson_programs_are_not_installed(ix):
    """bluechi: `Program clang-tidy found: NO` is an optional probe; the real failure came later"""
    rep, unres = run(ix, read("meson_optional_programs.log") + "meson.build:80:0: ERROR: Subproject exists but has no meson.build file\n")
    assert rep.apt == []
    # ... but it counts when an ERROR names it
    assert run(ix, "Program flex found: NO\nmeson.build:3:0: ERROR: Program 'flex' not found or not executable\n")[0].apt == ["flex"]
    assert run(ix, "Program 'bison' not found or not executable\n")[0].apt == ["bison"]


def test_java_home_and_prelude(ix):
    """jpy: `environment variable "JAVA_HOME" must be set to a JDK` -> default-jdk-headless, and the prelude exports JAVA_HOME"""
    rep, unres = run(ix, read("java_home.log"))
    assert rep.apt == ["default-jdk-headless"] and not unres
    p = ccdeps.prelude(rep.apt, "")
    assert p.splitlines()[-1] == "ENV JAVA_HOME=/usr/lib/jvm/default-java" and p.splitlines()[0].startswith("RUN apt-get")
    assert "JAVA_HOME" not in ccdeps.prelude(["libfoo-dev"], "3.31.6") and "JAVA_HOME" in ccdeps.prelude(["default-jdk"], "")


def test_rust_toolchain(ix):
    """starlingmonkey (corrosion): `The rustc executable was not found`; the rustup warning is not a lookup"""
    rep, unres = run(ix, read("rustc.log"))
    assert set(rep.apt) == {"rustc", "cargo"} and not unres


def test_go_is_golang_go_never_gccgo(ix):
    for name in ("go_make.log", "go_sh.log"):
        rep = run(ix, read(name))[0]
        assert rep.apt[0] == "golang-go" and "gccgo-go" not in rep.apt, name
    assert ccdeps.banned("gccgo-go") and ccdeps.banned("gccgo-12") and not ccdeps.banned("golang-go")
    assert "docker.io" not in run(ix, "make: docker: No such file or directory\n")[0].apt


def test_pg_regress_program(ix):
    """timescaledb: `All tests were required but 'pg_regress' could not be found` -> postgresql-server-dev-NN that ships it"""
    rep, unres = run(ix, read("pg_regress.log"))
    assert rep.apt == ["postgresql-server-dev-14"] and unres == ["perl:IPC::Run"]   # (the log's TAP line names a Perl module this synthetic index lacks; test_ccdeps_triage.py maps it)
    assert run(ix, "CMake Error at CMakeLists.txt:4 (message):\n  x was required but 'nosuchprog' could not be found\n")[1] == ["program:nosuchprog"]


def test_unresolvable_from_the_distro_gives_nothing(ix):
    """Proton (no cmake config in any distro package, and 0.39 > the distro's), liboqs (not packaged), libcrypto >= 3.0.7 (distro 3.0.2)"""
    for name, signal in (("proton.log", "cmake-config:Proton"), ("liboqs.log", "cmake-config:liboqs")):
        rep, unres = run(ix, read(name))
        assert rep.apt == [] and rep.cmake == "" and signal in unres, name
    rep, unres = run(ix, read("libcrypto_version.log"))
    assert rep.apt == [] and rep.cmake == ""


def test_cmake_package_dependency_missing(ix):
    """chiaki-ng: `Qt6Quick could not be found because dependency Qt6OpenGL could not be found.` (wrapped over two lines, a warning)"""
    rep, unres = run(ix, read("cmake_dep_missing.log"))
    assert "libqt6opengl6-dev" in rep.apt and not unres, (rep, unres)
    assert any("Qt6OpenGL" in r and "libqt6opengl6-dev" in r for r in rep.reasons)
    rep, unres = run(ix, "CMake Warning at x.cmake:1 (find_package):\n  Foo could not be found because dependency NoSuchDep could not be\n  found.\n")
    assert rep.apt == [] and unres == ["cmake-dependency:NoSuchDep"]


def test_cmake_notfound_variables(ix):
    """opencpn: the NOTFOUND list names LIBELF_INCLUDE_DIR / LIBELF_LIBRARY -> libelf-dev"""
    rep, unres = run(ix, read("cmake_notfound_vars.log"))
    assert rep.apt == ["libelf-dev"] and not unres, (rep, unres)
    assert ccdeps.notfound_stems(read("cmake_notfound_vars.log")) == [("LIBELF", ["LIBELF_INCLUDE_DIR", "LIBELF_LIBRARY"])]


def test_cmake_notfound_variables_false_positives(ix):
    pre = ("CMake Error: The following variables are used in this project, but they are set to NOTFOUND.\n"
           "Please set them or make sure they are set and tested correctly in the CMake files:\n")
    # no recognised suffix (_DIR, _ROOT, _PATH): not a lookup; project-internal and CMake's own stems; indented context lines
    txt = pre + 'FOO_DIR\nBUILD_LIBRARY\nCMAKE_AR_LIBRARY\nFOO_ROOT\nelf\n   used as include directory in directory /testbed\n    linked by target "libelf" in directory /x\n\n'
    assert ccdeps.notfound_stems(txt) == []
    assert run(ix, txt)[0].apt == []
    # the warning alone (no list) does nothing
    assert ccdeps.notfound_stems("-- Did not found LibELF, plugin compatibility check will be simplified.\n") == []
    # unknown library: reported, nothing guessed
    rep, unres = run(ix, pre + "ZZTOP_LIBRARY\n\n")
    assert rep.apt == [] and unres == ["cmake-notfound:ZZTOP"]
    # already requested: nothing new
    assert run(ix, read("cmake_notfound_vars.log"), have={"libelf-dev"})[0].apt == []


def test_make_program_missing(ix):
    """pgbouncer: `make[1]: pandoc: No such file or directory` (recursive make) -> pandoc; the shells' spellings too"""
    rep, unres = run(ix, read("make_prog_missing.log"))
    assert rep.apt == ["pandoc"], (rep, unres)
    for line in ("make[2]: pandoc: Command not found", "/bin/sh: 1: pandoc: not found", "bash: line 3: pandoc: command not found",
                 "sh: pandoc: command not found", "make: pandoc: No such file or directory", "env: 'pandoc': No such file or directory"):
        assert run(ix, line + "\n")[0].apt == ["pandoc"], line


def test_cmake_notfound_bare_library_variables_and_advanced_marker(ix):
    """pi-hole FTL: LIBHOGWEED / LIBIDN2 / LIBNETTLE / LIBUNISTRING (find_library results, no suffix); caps-log: `LIBGIT2_LIBRARIES (ADVANCED)`"""
    txt = read("cmake_notfound_bare.log")
    assert [s for s, _ in ccdeps.notfound_stems(txt)] == ["LIBHOGWEED", "LIBIDN2", "LIBNETTLE", "LIBUNISTRING"]
    rep, unres = run(ix, txt)
    assert set(rep.apt) == {"nettle-dev", "libidn2-dev"} and unres == ["cmake-notfound:LIBUNISTRING"], (rep, unres)   # libunistring: not in the synthetic index
    assert ccdeps.notfound_stems(read("cmake_notfound_advanced.log")) == [("LIBGIT2", ["LIBGIT2_LIBRARIES"])]
    assert run(ix, read("cmake_notfound_advanced.log"))[0].apt == ["libgit2-dev"]
    assert run(ix, read("cmake_notfound_advanced.log"), have={"libgit2-dev"})[0].apt == []


def test_cmake_notfound_include_dir_prefers_the_header_named_after_the_stem(ix):
    """mlx: `LAPACK_INCLUDE_DIRS` NOTFOUND while liblapack-dev is installed: the header lapack.h comes from liblapacke-dev"""
    txt = ("CMake Error: The following variables are used in this project, but they are set to NOTFOUND.\nPlease set them:\n"
           "/testbed/LAPACK_INCLUDE_DIRS\n   used as include directory in directory /testbed\n\n")
    assert run(ix, txt)[0].apt == ["liblapacke-dev"]
