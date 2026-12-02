"""ccdeps.declared_packages: up-front REQUIRED dependencies of CMake / meson / autoconf files, on a small synthetic jammy index."""
import sqlite3
import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
import ccdeps  # noqa: E402

CONTENTS = """\
usr/lib/x86_64-linux-gnu/pkgconfig/libxml-2.0.pc    libdevel/libxml2-dev
usr/lib/x86_64-linux-gnu/pkgconfig/libpqxx.pc       libdevel/libpqxx-dev
usr/lib/x86_64-linux-gnu/pkgconfig/fmt.pc           libdevel/libfmt-dev
usr/lib/x86_64-linux-gnu/pkgconfig/libfcgi.pc       libdevel/libfcgi-dev
usr/lib/x86_64-linux-gnu/pkgconfig/glib-2.0.pc      libdevel/libglib2.0-dev
usr/lib/x86_64-linux-gnu/pkgconfig/gio-2.0.pc       libdevel/libglib2.0-dev
usr/lib/x86_64-linux-gnu/pkgconfig/libargon2.pc     libdevel/libargon2-dev
usr/lib/x86_64-linux-gnu/pkgconfig/zlib.pc          libdevel/zlib1g-dev
usr/lib/x86_64-linux-gnu/libmemcached.so            libdevel/libmemcached-dev
usr/lib/x86_64-linux-gnu/libz.so                    libdevel/zlib1g-dev
usr/lib/x86_64-linux-gnu/libm.so                    libdevel/libc6-dev
usr/include/zlib.h                                  libdevel/zlib1g-dev
usr/include/fcgiapp.h                               libdevel/libfcgi-dev
usr/include/stdio.h                                 libdevel/libc6-dev
usr/include/libxml2/libxml/parser.h                 libdevel/libxml2-dev
usr/bin/bison                                       devel/bison
usr/bin/gperf                                       devel/gperf
usr/bin/docker                                      admin/docker.io
usr/bin/python3                                     python/python3
usr/bin/glib-mkenums                                libdevel/libglib2.0-dev-bin
usr/share/aclocal/ax_check_compile_flag.m4          devel/autoconf-archive
usr/share/aclocal/pkg.m4                            devel/pkg-config
usr/share/aclocal/libtool.m4                        devel/libtool
usr/lib/x86_64-linux-gnu/libcrypto++.so             libdevel/libcrypto++-dev
usr/bin/pg_config                                   libdevel/libpq-dev
"""
PKGS = ["libxml2-dev", "libpqxx-dev", "libfmt-dev", "libfcgi-dev", "libglib2.0-dev", "libglib2.0-dev-bin", "libargon2-dev", "zlib1g-dev",
        "libmemcached-dev", "libc6-dev", "bison", "gperf", "docker.io", "python3", "autoconf-archive", "pkg-config", "qtbase5-dev",
        "libgtest-dev", "libssl-dev", "libtool", "libtool-bin", "libcrypto++-dev", "libpq-dev", "hugo", "libmimalloc-dev", "doctest-dev", "libboost1.81-all-dev", "libboost1.81-dev", "libcurl4-openssl-dev"]
PACKAGES = "".join(f"Package: {p}\nVersion: 1\n\n" for p in PKGS) + (
    "Package: libboost-dev\nVersion: 1.74.0.3\nDepends: libboost1.74-dev\n\n"
    "Package: libboost1.74-dev\nVersion: 1.74.0\n\n"
    "Package: libboost-system-dev\nVersion: 1.74.0.3\nDepends: libboost-system1.74-dev\n\n"
    "Package: libboost-system1.74-dev\nVersion: 1.74.0\n\n")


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
    (d / "jammy-installed.txt").write_text("libc6-dev\npython3\ngperf\n")
    return ccdeps.Index.open("jammy", d)


def tree(root, files):
    for name, text in files.items():
        p = Path(root) / name
        p.parent.mkdir(parents=True, exist_ok=True)
        p.write_text(text)
    return str(root)


def decl(ix, root, files, subdir="", have=()):
    tree(root, files)
    return ccdeps.declared_packages(str(root), "c", subdir, index=ix, have=have)


def test_cmake_required_multiline_components_and_optional(tmp_path, ix):
    pk, why, unres = decl(ix, tmp_path, {"CMakeLists.txt": """
cmake_minimum_required(VERSION 3.10)
project(app)  # find_package(Commented REQUIRED)
#[[ find_package(Block REQUIRED) ]]
find_package(LibXml2
    REQUIRED)
find_package(fmt 9.0 REQUIRED CONFIG)
find_package(ZLIB QUIET)
find_package(GTest)
find_package(Boost 1.70 COMPONENTS system
             REQUIRED)
find_package(Threads REQUIRED)
find_package(Zork REQUIRED)
find_package(${DYN} REQUIRED)
"""})
    assert sorted(pk) == ["libboost-dev", "libboost-system-dev", "libfmt-dev", "libxml2-dev"]
    assert any("CMakeLists.txt:5" in w and "libxml2-dev" in w for w in why)
    assert unres == ["find_package:Zork (CMakeLists.txt:13)"]


def test_boost_newer_than_distro_picks_parallel_all_dev(tmp_path, ix):
    pk, why, _ = decl(ix, tmp_path, {"CMakeLists.txt": "find_package(Boost 1.81 REQUIRED COMPONENTS system)\n"})
    assert pk == ["libboost1.81-all-dev"]
    assert any("Boost 1.81 required, distro has 1.74" in w for w in why)


def test_pkg_check_modules(tmp_path, ix):
    pk, _, unres = decl(ix, tmp_path, {"CMakeLists.txt": """
find_package(PkgConfig REQUIRED)
pkg_check_modules(PQXX REQUIRED IMPORTED_TARGET libpqxx>=7.0)
pkg_check_modules(GLIB REQUIRED
    glib-2.0 >= 2.40
    gio-2.0)
pkg_check_modules(OPT libfcgi)
pkg_check_modules(OPT2 QUIET libargon2)
pkg_search_module(XML REQUIRED nothere libxml-2.0)
pkg_check_modules(BAD REQUIRED nosuchthing_zz)
"""})
    assert sorted(p for p in pk if p != "pkg-config") == ["libglib2.0-dev", "libpqxx-dev", "libxml2-dev"]
    assert "libfcgi-dev" not in pk and "libargon2-dev" not in pk
    assert unres == ["pkgconfig:nosuchthing_zz (CMakeLists.txt:10)"]


def test_find_program_library_path_required_only(tmp_path, ix):
    pk, _, unres = decl(ix, tmp_path, {"cmake/deps.cmake": """
find_program(BISON_EXE NAMES bison REQUIRED)
find_program(GPERF gperf REQUIRED)
find_program(MAYBE bison)
find_library(MEMCACHED_LIB NAMES memcached REQUIRED)
find_library(ZLIB_LIB z)
find_path(FCGI_INC fcgiapp.h PATH_SUFFIXES fcgi REQUIRED)
find_program(DOCKER docker REQUIRED)
"""})
    assert sorted(pk) == ["bison", "libfcgi-dev", "libmemcached-dev"]
    assert unres == ["program:docker (cmake/deps.cmake:8)"]      # docker.io is banned


def test_platform_guards_and_else_branch(tmp_path, ix):
    pk, _, _ = decl(ix, tmp_path, {"CMakeLists.txt": """
if(WIN32)
  find_package(LibXml2 REQUIRED)
elseif(APPLE)
  pkg_check_modules(P REQUIRED libpqxx)
else()
  find_package(fmt REQUIRED)
endif()
if(CMAKE_SYSTEM_NAME STREQUAL "Windows")
  pkg_check_modules(F REQUIRED libfcgi)
endif()
if(NOT UNIX)
  pkg_check_modules(A REQUIRED libargon2)
endif()
if(BUILD_DOCS)
  find_package(GTest REQUIRED)
endif()
"""})
    assert sorted(p for p in pk if p != "pkg-config") == ["libfmt-dev", "libgtest-dev"]   # an option guard (maybe OFF) does not hide the call


def test_vendored_dirs_only_when_reached_and_own_projects_skipped(tmp_path, ix):
    pk, why, _ = decl(ix, tmp_path, {
        "CMakeLists.txt": "project(Mine)\nadd_subdirectory(third_party/used)\nfind_package(Mine REQUIRED)\nfind_package(fmt REQUIRED)\n",
        "third_party/used/CMakeLists.txt": "find_package(LibXml2 REQUIRED)\n",
        "third_party/unused/CMakeLists.txt": "pkg_check_modules(X REQUIRED libpqxx)\n",
        "external/CMakeLists.txt": "pkg_check_modules(X REQUIRED libfcgi)\n",
        "src/CMakeLists.txt": "find_package(ZLIB REQUIRED)\n",
        "src/third_party/x/CMakeLists.txt": "pkg_check_modules(X REQUIRED libargon2)\n",
    })
    assert sorted(pk) == ["libfmt-dev", "libxml2-dev", "zlib1g-dev"]
    assert any(w.startswith("declared: not scanned") and "third_party/unused" in w for w in why)


def test_subdir_scans_only_the_subproject(tmp_path, ix):
    files = {"CMakeLists.txt": "find_package(fmt REQUIRED)\n", "lib/CMakeLists.txt": "find_package(LibXml2 REQUIRED)\n",
             "lib/third_party/a/CMakeLists.txt": "find_package(ZLIB REQUIRED)\n"}
    pk, _, _ = decl(ix, tmp_path, files, subdir="lib")
    assert pk == ["libxml2-dev"]


def test_meson(tmp_path, ix):
    pk, _, unres = decl(ix, tmp_path, {"meson.build": """
project('x', 'c')
# dependency('commented')
deps = [
  dependency('libxml-2.0', version: '>=2.9'),
  dependency('glib-2.0',
             required: true),
  dependency('libfcgi', required: false),
  dependency('libargon2', required: get_option('argon2')),
  dependency('zlib', fallback: ['zlib', 'zlib_dep']),
  dependency('nosuchdep_zz'),
]
bison = find_program('bison')
opt = find_program('gperf', required : false)
mk = find_program('glib-mkenums', required: true)
m_dep = meson.get_compiler('c').find_library('memcached', required: true)
"""})
    assert sorted(pk) == ["bison", "libglib2.0-dev", "libglib2.0-dev-bin", "libmemcached-dev", "libxml2-dev", "zlib1g-dev"]
    assert unres == ["meson-dep:nosuchdep_zz (meson.build:11)"]


def test_autotools_error_actions_only(tmp_path, ix):
    pk, _, unres = decl(ix, tmp_path, {"configure.ac": """
AC_INIT([x], [1])
dnl PKG_CHECK_MODULES([COMMENTED], [libpqxx])
PKG_CHECK_MODULES([XML], [libxml-2.0 >= 2.9])
PKG_CHECK_MODULES([FMT], [fmt],
  [AC_DEFINE([HAVE_FMT], [1])],
  [AC_MSG_ERROR([fmt is required])])
PKG_CHECK_MODULES([FCGI], [libfcgi], [have_fcgi=yes], [have_fcgi=no])
AC_CHECK_LIB([memcached], [memcached_create], [], [AC_MSG_ERROR([need libmemcached])])
AC_CHECK_LIB([z], [inflate])
AC_CHECK_HEADERS([fcgiapp.h stdio.h], [], [AC_MSG_ERROR([need fcgi])])
AC_CHECK_HEADER([zlib.h])
AC_PATH_PROG([BISON], [bison], [AC_MSG_ERROR([no bison])])
AC_PATH_PROG([GPERF], [gperf])
AC_PATH_PROG([DOCKER], [docker], [no])
AC_SEARCH_LIBS([clock_gettime], [rt m], [], [AC_MSG_ERROR([no clock])])
AX_CHECK_COMPILE_FLAG([-Wall], [], [])
"""})
    # pkg-config comes from the pkg.m4 macro lookup, autoconf-archive from AX_CHECK_COMPILE_FLAG
    assert sorted(p for p in pk if p != "pkg-config") == ["autoconf-archive", "bison", "libfcgi-dev", "libfmt-dev", "libmemcached-dev", "libxml2-dev"]
    assert "libargon2-dev" not in pk and "zlib1g-dev" not in pk and "libpqxx-dev" not in pk
    assert unres == []


def test_autotools_test_z_followed_by_error_and_defined_macros(tmp_path, ix):
    pk, _, _ = decl(ix, tmp_path, {
        "configure.ac": 'AC_PATH_PROG([BISON], [bison])\nif test -z "$BISON"; then\n  AC_MSG_ERROR([bison missing])\nfi\nAX_CHECK_COMPILE_FLAG([-O2])\n',
        "m4/ax_check_compile_flag.m4": "AC_DEFUN([AX_CHECK_COMPILE_FLAG], [])\n"})
    assert pk == ["bison"]


def test_have_installed_banned_and_cap_warning(tmp_path, ix):
    files = {"CMakeLists.txt": "find_package(fmt REQUIRED)\nfind_package(LibXml2 REQUIRED)\nfind_program(P python3 REQUIRED)\n"}
    pk, _, _ = decl(ix, tmp_path, files, have={"libfmt-dev"})
    assert pk == ["libxml2-dev"]                 # have + installed (python3) are never returned
    old = ccdeps.DECLARED_WARN
    ccdeps.DECLARED_WARN = 0
    try:
        pk, why, _ = ccdeps.declared_packages(str(tmp_path), "c", index=ix)
    finally:
        ccdeps.DECLARED_WARN = old
    assert why[0].startswith("ccdeps: 2 declared packages (> 0)")


def test_no_index_and_empty_inputs(tmp_path, monkeypatch):
    monkeypatch.setattr(ccdeps, "get_index", lambda lang: None)
    assert ccdeps.declared_packages(str(tmp_path), "c") == ([], ["ccdeps: no index"], [])
    assert ccdeps.declared_packages("", "c") == ([], [], [])


def test_tokenizer_and_condition_helpers():
    cmds = ccdeps.cmake_commands('find_package(A  # c\n  REQUIRED "B C" [=[x ) y]=])\nfoo (1)\n')
    assert cmds == [(1, "find_package", ["A", "REQUIRED", "B C", "x ) y"]), (3, "foo", ["1"])]
    assert ccdeps._plat(["NOT", "WIN32"]) == "yes" and ccdeps._plat(["WIN32", "OR", "APPLE"]) == "no"
    assert ccdeps._plat(["UNIX", "AND", "NOT", "APPLE"]) == "yes" and ccdeps._plat(["FOO"]) == "?"
    assert ccdeps._find_package(["Qt5", "REQUIRED", "COMPONENTS", "Core", "Widgets", "OPTIONAL_COMPONENTS", "Svg"]) == ("Qt5", ["Core", "Widgets"], "", True)
    assert ccdeps._find_package(["Boost", "1.70.0", "REQUIRED", "system", "filesystem"]) == ("Boost", ["system", "filesystem"], "1.70.0", True)
    assert ccdeps._find_package(["Foo", "QUIET"])[3] is False



def test_cmake_fatal_error_idiom_counts_as_required(tmp_path, ix):
    pk, _, _ = decl(ix, tmp_path, {"CMakeLists.txt": """
find_program(PG_CONFIG pg_config)
if(NOT PG_CONFIG)
  message(FATAL_ERROR "Unable to find 'pg_config'")
endif()
find_program(BISON_EXE bison)
if(NOT BISON_EXE)
  message(STATUS "no bison, skipping")
endif()
pkg_check_modules(FCGI libfcgi)
if(NOT FCGI_FOUND)
  message(SEND_ERROR "fcgi")
endif()
"""})
    assert sorted(p for p in pk if p != "pkg-config") == ["libfcgi-dev", "libpq-dev"]


def test_option_defaulting_off_hides_its_block_unless_test_like_or_set_on(tmp_path, ix):
    pk, _, _ = decl(ix, tmp_path, {"CMakeLists.txt": """
option(BUILD_WEBSITE "site" OFF)
option(WITH_FMT "fmt" OFF)
option(BUILD_TESTS "tests" OFF)
option(USE_XML "xml" OFF)
xoption(USE_MIMALLOC "mimalloc" OFF)
set(USE_XML ON)
if(BUILD_WEBSITE)
  find_program(HUGO_EXE NAMES hugo REQUIRED)
endif()
if(WITH_FMT)
  find_package(fmt REQUIRED)
else()
  find_package(ZLIB REQUIRED)
endif()
if(BUILD_TESTS)
  find_package(GTest REQUIRED)
endif()
if(USE_XML)
  find_package(LibXml2 REQUIRED)
endif()
if(USE_MIMALLOC AND NOT WIN32)
  find_package(mimalloc REQUIRED)
endif()
"""})
    assert sorted(pk) == ["libgtest-dev", "libxml2-dev", "zlib1g-dev"]


def test_project_macros_are_scanned_and_error_messages_name_dev_packages(tmp_path, ix):
    pk, why, _ = decl(ix, tmp_path, {
        "configure.ac": "AC_INIT([x],[1])\nLT_INIT\nREQUIRE_FCGI\nREQUIRE_CRYPTOPP([lib])\nAC_MSG_ERROR([install libargon2-dev first])\n",
        "aclocal/fcgi.m4": "AC_DEFUN([REQUIRE_FCGI],\n[AC_CHECK_HEADERS([fcgiapp.h], [], [AC_MSG_ERROR([no fcgi])])\n])\n",
        "aclocal/crypto.m4": "AC_DEFUN([REQUIRE_CRYPTOPP], [AC_CHECK_LIB([crypto++], [main], [], [AC_MSG_ERROR([no cryptopp])])])\n"})
    assert sorted(p for p in pk if p not in ("pkg-config", "libtool")) == ["libargon2-dev", "libcrypto++-dev", "libfcgi-dev", "libtool-bin"]
    assert any("via REQUIRE_FCGI" in w for w in why)


def test_cmake_fatal_message_dev_hint_and_own_scripts_and_own_projects(tmp_path, ix):
    pk, _, unres = decl(ix, tmp_path, {
        "CMakeLists.txt": """
project(fast_float)
find_package(FastFloat REQUIRED)
find_program(WRAP wrapper.py REQUIRED)
if(NOT TARGET foo)
  message(FATAL_ERROR "please install libfmt-dev")
endif()
""",
        "tests/wrapper.py": "print(1)\n"})
    assert pk == ["libfmt-dev"] and unres == []


def test_declared_cli(tmp_path, ix, capsys, monkeypatch):
    tree(tmp_path, {"CMakeLists.txt": "find_package(fmt REQUIRED)\n"})
    monkeypatch.setattr(ccdeps, "get_index", lambda lang: ix)
    ccdeps.main(["declared", str(tmp_path), "--lang", "c"])
    assert '"libfmt-dev"' in capsys.readouterr().out


def test_macros_that_need_a_library_even_when_the_checkout_defines_them(tmp_path, ix):
    pk, _, _ = decl(ix, tmp_path, {"configure.ac": "AC_INIT([x],[1])\nAX_CHECK_ZLIB\n", "m4/ax_check_zlib.m4": "AC_DEFUN([AX_CHECK_ZLIB], [])\n"})
    assert pk == ["zlib1g-dev"]
