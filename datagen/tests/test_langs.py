"""Adapter detection on synthetic repo trees (no Docker)."""
import os
import shutil
import subprocess
import sys
import xml.etree.ElementTree as ET
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
import langs  # noqa: E402


def _t(plan):
    return plan.test.removeprefix(langs.CLEAN_REPORT)   # (detect() starts every test command with the removal of an old report)


def tree(tmp, files):
    for name, body in files.items():
        p = Path(tmp) / name
        p.parent.mkdir(parents=True, exist_ok=True)
        p.write_text(body, encoding="utf-8")
    return str(tmp)


def test_python_pin_and_fallback(tmp_path):
    root = tree(tmp_path, {"setup.py": "x"})
    pinned = langs.detect("python", root, cutoff="2025-04-30T20:05:04Z")
    assert "UV_EXCLUDE_NEWER" in pinned.build and "2025-04-30T20:05:04Z" in pinned.build and pinned.variant == "pytest+pin"
    assert "uv pip install" in pinned.build and 'PIP="pip install -q"' in pinned.build      # plain pip fallback present
    plain = langs.detect("python", root)
    assert "UV_EXCLUDE_NEWER" not in plain.build and plain.variant == "pytest"
    assert "pytest --junit-xml=/testbed/junit.xml" in plain.test
    assert langs.detect("python", root, ["tests/test_a.py"]).test.endswith("tests/test_a.py")


def test_go_module_in_subdir(tmp_path):
    root = tree(tmp_path, {"go/go.mod": "module x", "go/pkg/a_test.go": "x", "python/setup.py": "x"})
    p = langs.detect("go", root)
    assert _t(p) == "(cd go && gotestsum --junitfile /testbed/junit.xml ./...)"
    assert "(cd go && go mod download)" in p.build
    assert _t(langs.detect("go", root, ["go/pkg/a_test.go"])) == "(cd go && gotestsum --junitfile /testbed/junit.xml -- ./pkg)"
    with pytest.raises(langs.Unsupported):
        langs.detect("go", str(tmp_path / "python"))


def test_go_root_module_unchanged(tmp_path):
    root = tree(tmp_path, {"go.mod": "module x"})
    assert _t(langs.detect("go", root)) == "gotestsum --junitfile /testbed/junit.xml ./..."


def test_rust_workspace_in_subdir(tmp_path):
    root = tree(tmp_path, {"src/Cargo.toml": "[workspace]", "src/a.rs": "x", "docs/Cargo.toml": "[package]"})
    p = langs.detect("rust", root)
    assert "(cd src && cargo nextest run" in p.test and 'cp "$J" /testbed/junit.xml' in p.test
    # the report is found under /testbed whatever the crate directory: a gold patch may turn it into a member of a new root workspace
    assert "-path '*/nextest/ci/junit.xml' -newer \"$T0\"" in p.test and "find /testbed" in p.test
    assert _t(p).startswith("export CARGO_RESOLVER_INCOMPATIBLE_RUST_VERSIONS=fallback") and p.build.startswith("export CARGO_RESOLVER_INCOMPATIBLE_RUST_VERSIONS=fallback")


def test_android_is_unsupported_but_jvm_with_android_library_is_not(tmp_path):
    a = tree(tmp_path / "a", {"build.gradle": "x", "main/build.gradle": "apply plugin: 'com.android.application'"})
    with pytest.raises(langs.Unsupported, match="Android"):
        langs.detect("java", a)
    b = tree(tmp_path / "b", {"build.gradle.kts": 'plugins { id("com.android.library") apply false }', "core/build.gradle.kts": "x"})
    assert langs.detect("kotlin", b).variant == "gradle"


def test_node_install_fallbacks(tmp_path):
    pkg = '{"devDependencies": {"jest": "1"}}'
    root = tree(tmp_path / "n", {"package.json": pkg})
    assert "--legacy-peer-deps" in langs.detect("javascript", root).build
    y = tree(tmp_path / "y", {"package.json": pkg, "yarn.lock": "__metadata:\n  version: 6"})
    assert "--no-immutable" in langs.detect("javascript", y).build
    with pytest.raises(langs.Unsupported):
        langs.detect("javascript", tree(tmp_path / "z", {"package.json": "{}"}))


def test_node_jasmine_workspaces_and_node_test(tmp_path):
    j = tree(tmp_path / "j", {"package.json": '{"scripts": {"test": "npm run build && jasmine --config=jasmine.json"}, "devDependencies": {"jasmine": "5"}}'})
    p = langs.detect("javascript", j)
    assert p.variant == "jasmine" and "SWEMERA_JUNIT=/testbed/junit.xml npm test -- --helper=/opt/swemera/node/jasmine_junit.cjs" in p.test
    assert "node/jasmine_junit.cjs" in langs.OPT_FILES
    n = tree(tmp_path / "t", {"package.json": '{"scripts": {"test": "node --import tsx --test test/**/*.ts"}}'})
    q = langs.detect("typescript", n)
    assert q.variant == "node-test" and "--test-reporter=junit --test-reporter-destination=/testbed/junit.xml test/**/*.ts" in q.test
    w = tree(tmp_path / "w", {"package.json": '{"workspaces": ["packages/*"], "scripts": {"test": "npm run test --workspaces"}}',
                              "packages/core/package.json": '{"scripts": {"test": "vitest run"}, "devDependencies": {"vitest": "1"}}',
                              "packages/cli/package.json": '{"scripts": {"test": "echo no tests"}}'})
    r = langs.detect("typescript", w)
    assert r.variant == "vitest+workspaces" and "cd packages/core && npx vitest run" in r.test and "packages/cli" not in r.test
    assert "merge_junit.py /testbed/junit.xml -" in r.test
    s = langs.detect("typescript", w, ["packages/core/src/a.test.ts"])
    assert "npx vitest run src/a.test.ts" in s.test and s.variant.endswith("+scoped")


def test_monorepo_subroot(tmp_path):
    root = tree(tmp_path / "m", {"plugins/wc/composer.json": "{}", "plugins/wc/phpunit.xml": "x", "plugins/wc/tests/FooTest.php": "x", "README": "x"})
    p = langs.detect("php", root, hint=["plugins/wc/tests/FooTest.php"])
    assert p.variant.endswith("@plugins/wc") and p.build.startswith("cd /testbed/plugins/wc\n") and _t(p).startswith("cd /testbed/plugins/wc\n")
    s = langs.detect("php", root, ["plugins/wc/tests/FooTest.php"])
    assert "tests/FooTest.php" in s.test and "plugins/wc/tests" not in s.test
    with pytest.raises(langs.Unsupported):
        langs.detect("php", root)
    n = tree(tmp_path / "n", {"web/package.json": '{"devDependencies": {"jest": "1"}}'})
    assert langs.detect("javascript", n, hint=["web/a.test.js"]).variant.endswith("@web")


def test_php_scripts_fallback(tmp_path):
    root = tree(tmp_path, {"composer.json": "{}", "phpunit.xml": "x"})
    assert "--no-scripts" in langs.detect("php", root).build


def test_ruby_framework_follows_the_test_patch(tmp_path):
    root = tree(tmp_path, {"Gemfile": 'gem "rspec"', "spec/a_spec.rb": "x", "test/t_test.rb": "x"})
    assert langs.detect("ruby", root).variant == "rspec"
    assert langs.detect("ruby", root, hint=["test/t_test.rb"]).variant == "minitest"
    assert langs.detect("ruby", root, hint=["spec/a_spec.rb"]).variant == "rspec"
    p = langs.detect("ruby", root, ["test/t_test.rb"])
    assert p.variant == "minitest+scoped" and p.test.endswith('"$@" || true') and "test/t_test.rb" in p.test
    with pytest.raises(langs.Unsupported):
        langs.detect("ruby", tree(tmp_path / "x", {"README": "x"}))


def test_ruby_bundler_pin_and_native_gem_libs(tmp_path):
    lock = "GEM\n  specs:\n    pcaprub (0.13.3)\n    rake (13.0)\n\nBUNDLED WITH\n   2.4.1\n"
    root = tree(tmp_path, {"Gemfile": 'source "x"\ngem "pcaprub"\n', "Gemfile.lock": lock, "test/a_test.rb": "x"})
    p = langs.detect("ruby", root)
    assert "gem install bundler -v 2.5.23" in p.build and "libpcap-dev" in p.build
    assert _t(p).startswith("export BUNDLER_VERSION=2.5.23")
    q = langs.detect("ruby", tree(tmp_path / "q", {"Gemfile": 'source "x"\ngem "rake"\n', "test/a_test.rb": "x"}))
    assert "BUNDLER_VERSION" not in q.build and "apt-get" not in q.build


def test_ruby_native_extension_and_redis(tmp_path):
    root = tree(tmp_path, {"Gemfile": 'source "x"\ngem "rake-compiler"\n', "ext/puma_http11/extconf.rb": "x", "test/a_test.rb": "x"})
    assert langs.detect("ruby", root).build.rstrip().endswith("bundle exec rake compile || true")
    root = tree(tmp_path / "r", {"Gemfile": 'source "x"\ngem "redis"\n', "test/a_test.rb": "x"})
    p = langs.detect("ruby", root)
    assert "redis-server" in p.build and "redis-server --daemonize yes" in p.test
    q = langs.detect("ruby", tree(tmp_path / "q", {"Gemfile": 'source "x"\n', "test/a_test.rb": "x"}))
    assert "compile" not in q.build and "redis" not in q.test


def test_ruby_test_unit(tmp_path):
    root = tree(tmp_path, {"Gemfile": 'source "x"\ngem "test-unit"\n', "test/test_a.rb": "x"})
    p = langs.detect("ruby", root)
    assert p.variant == "test-unit" and "-r/opt/swemera/ruby/swemera_testunit.rb" in p.test
    q = langs.detect("ruby", root, ["test/test_a.rb"])
    assert q.variant == "test-unit+scoped" and q.test.rstrip().endswith('"$@" || true') and "test/test_a.rb" in q.test
    both = tree(tmp_path / "b", {"Gemfile": 'gem "test-unit"\ngem "minitest"\n', "test/test_a.rb": "x"})
    assert langs.detect("ruby", both).variant == "minitest"


def test_csharp_build_properties(tmp_path):
    root = tree(tmp_path, {"t/T.csproj": '<PackageReference Include="xunit"/>'})
    p = langs.detect("csharp", root)
    assert "-p:NuGetAudit=false" in p.build and "-p:TreatWarningsAsErrors=false" in p.test


def test_cmake_options_and_unsupported_builds(tmp_path):
    root = tree(tmp_path / "c", {"CMakeLists.txt": "option(FOO_BUILD_TESTS \"t\" OFF)\noption(FOO_BUILD_DOCS \"d\" OFF)\noption(NO_TESTS \"x\" OFF)\n"})
    p = langs.detect("cpp", root)
    assert "-DBUILD_TESTING=ON" in p.build and "-DFOO_BUILD_TESTS=ON" in p.build and "-DFOO_BUILD_DOCS=OFF" in p.build and "FOO_BUILD_DOCS=ON" not in p.build and "NO_TESTS" not in p.build
    assert "--output-junit /opt/swemera/ctest-junit.xml" in p.test and p.build.startswith(langs.OPT_PAST + chr(10) + "sh /opt/swemera/cmake_conf.sh ")
    assert p.test.rstrip().endswith("python3 /opt/swemera/ccjunit.py /testbed/junit.xml --ctest /opt/swemera/ctest-junit.xml --ctest-build /opt/swemera/build")
    assert "CTEST_CUSTOM_MAXIMUM_PASSED_TEST_OUTPUT_SIZE 0)" in p.test and "--test-output-size-passed 0 --test-output-size-failed 0" in p.test   # 0 = no limit
    assert "-DFETCHCONTENT_UPDATES_DISCONNECTED=ON" in p.test and "-DFETCHCONTENT_UPDATES_DISCONNECTED=ON" in p.build   # (build: it lands in the image's cache)
    assert _t(p).startswith("export ") and p.apt == () and p.cmake == ""
    with pytest.raises(langs.Unsupported):
        langs.detect("c", root, ["tests/a.c"])                       # no scoped mode
    with pytest.raises(langs.Unsupported):
        langs.detect("cpp", tree(tmp_path / "m", {"Makefile": "all:\n\tcc x.c\n"}))     # a Makefile without a test target
    with pytest.raises(langs.Unsupported):
        langs.detect("c", tree(tmp_path / "n", {"README": "x"}))


def test_sbt_scala(tmp_path):
    root = tree(tmp_path, {"build.sbt": "x", "src/test/scala/a/B.scala": "x"})
    p = langs.detect("scala", root)
    assert p.variant == "sbt" and "sbt -batch test" in p.test and p.base.endswith("swe-mera-scala:v3")
    assert "sbt -batch 'testOnly a.B'" in langs.detect("scala", root, ["src/test/scala/a/B.scala"]).test
    with pytest.raises(langs.Unsupported, match="mill"):
        langs.detect("scala", tree(tmp_path / "m", {"build.sc": "x"}))


def test_csharp_test_projects(tmp_path):
    root = tree(tmp_path, {"src/A/A.csproj": "<Project/>", "tests/A.Tests/A.Tests.csproj": '<PackageReference Include="xunit"/>'})
    p = langs.detect("csharp", root)
    assert "dotnet build tests/A.Tests/A.Tests.csproj" in p.build and "src/A/A.csproj" not in p.build
    assert "trx2junit.py /testbed/junit.xml" in p.test and "DOTNET_ROLL_FORWARD=Major" in p.test
    s = langs.detect("csharp", root, ["tests/A.Tests/FooTests.cs"])
    assert "--filter 'FullyQualifiedName~FooTests'" in s.test
    with pytest.raises(langs.Unsupported):
        langs.detect("csharp", tree(tmp_path / "n", {"src/A/A.csproj": "<Project/>"}))


def test_csharp_uwp_excluded_and_framework_tfm(tmp_path):
    root = tree(tmp_path, {
        "src/T/T.csproj": '<TargetFrameworks>net8.0;net48</TargetFrameworks><PackageReference Include="xunit"/>',
        "src/Uwp/Uwp.csproj": '<Import Project="Microsoft.Windows.UI.Xaml.CSharp.targets"/><PackageReference Include="xunit"/>',
        "src/Directory.build.props": "<Project/>"})
    p = langs.detect("csharp", root)
    assert "src/Uwp" not in p.build and "dotnet build src/T/T.csproj -c Debug" in p.build and " -f net8.0 &&" in p.build
    assert "dotnet test src/T/T.csproj -c Debug" in p.test and " -f net8.0 " in p.test
    assert "iname directory.build.props" in p.build
    one = langs.detect("csharp", tree(tmp_path / "o", {"src/T/T.csproj": '<TargetFramework>net6.0</TargetFramework><PackageReference Include="xunit"/>'}))
    assert " -f " not in one.build


def test_gradle_jdk_selection(tmp_path):
    wrap = {"gradlew": "x", "gradle/wrapper/gradle-wrapper.properties": "distributionUrl=https://x/gradle-7.6-bin.zip"}
    p = langs.detect("java", tree(tmp_path / "a", {"build.gradle": "x", **wrap}))
    assert p.variant == "gradle+jdk17" and "openjdk-17-jdk-headless" in p.build and _t(p).startswith("export JAVA_HOME=/usr/lib/jvm/java-17")
    t = langs.detect("kotlin", tree(tmp_path / "b", {"build.gradle.kts": "kotlin { jvmToolchain(17) }"}))
    assert "openjdk-17-jdk-headless" in t.build and t.variant == "gradle"
    with pytest.raises(langs.Unsupported, match="IntelliJ"):
        langs.detect("kotlin", tree(tmp_path / "c", {"build.gradle.kts": 'plugins { id("org.jetbrains.intellij") }'}))
    with pytest.raises(langs.Unsupported, match="toolchain"):
        langs.detect("java", tree(tmp_path / "d", {"build.gradle": "languageVersion = JavaLanguageVersion.of(25)"}))


def test_python_application_without_installable_project(tmp_path):
    root = tree(tmp_path, {"pyproject.toml": "[project]\nname='h'", "requirements/tests.txt": "pytest"})
    assert '[ "$HAVE" = 1 ] || return 1' in langs.detect("python", root).build


def test_mocha_reporter_can_find_the_repos_mocha(tmp_path):
    # mocha-junit-reporter lives in /opt/swemera/reporters and requires `mocha` (peer dependency): the directory holding the repo's mocha
    # must be on NODE_PATH (ERR_MOCHA_INVALID_REPORTER broke nock/sequelize/etherpad/zotero)
    root = tree(tmp_path, {"package.json": '{"scripts": {"test": "mocha"}, "devDependencies": {"mocha": "^10"}}'})
    p = langs.detect("javascript", root)
    assert p.variant == "mocha" and 'require.resolve("mocha/package.json")' in p.test and _t(p).startswith("NODE_PATH=/opt/swemera/reporters/node_modules:$(")


def test_python_extra_requirement_locations_and_module_run(tmp_path):
    root = tree(tmp_path, {"pyproject.toml": "[project]\nname='h'", "tests/requirements-tools.txt": "psutil"})
    p = langs.detect("python", root)
    assert "tests/requirements*.txt" in p.build and "--group" in p.build and _t(p).startswith("python -m pytest --junit-xml=")


def test_jest_files_come_before_the_array_option(tmp_path):
    # `--reporters a --reporters b file` makes jest treat the file as another reporter module (webpack: "Could not resolve a module for a custom reporter")
    root = tree(tmp_path, {"package.json": '{"devDependencies": {"jest": "29"}}'})
    p = langs.detect("javascript", root, files=["test/a.test.js"])
    assert p.test.index("test/a.test.js") < p.test.index("--reporters=default")


def test_node_worker_pools_follow_the_task_cpu_allocation(tmp_path):
    # Node <= 20 reports the host's CPUs (48) under a 2-CPU quota: 47 jest workers starved each other and 5 s timeouts failed in the gate
    root = tree(tmp_path / "j", {"package.json": '{"devDependencies": {"jest": "29"}}'})
    p = langs.detect("javascript", root)
    assert "npx jest --ci --maxWorkers=%d " % langs.TASK_CPUS in p.test
    root = tree(tmp_path / "v", {"package.json": '{"devDependencies": {"vitest": "1"}}'})
    p = langs.detect("javascript", root)
    assert _t(p).startswith("export VITEST_MAX_THREADS=2 VITEST_MAX_FORKS=2 VITEST_MAX_WORKERS=2\n") and "npx vitest run" in p.test


def test_ruby_minitest_hook_gem_caps_and_ragel(tmp_path):
    # minitest 6 does not autoload plugins: the hook is loaded through RUBYOPT; a lockfile-less repo is resolved with the era caps
    root = tree(tmp_path / "a", {"Gemfile": 'source "x"\ngem "minitest"\n', "test/a_test.rb": "x", "Rakefile": "task :ragel do sh 'ragel x' end"})
    p = langs.detect("ruby", root)
    assert 'RUBYOPT="-r/opt/swemera/ruby/swemera_minitest.rb' in p.test and "rake test" not in p.test and " MT_COMPAT=1 " in p.test
    assert 'RUBYOPT="-r/opt/swemera/ruby/gemcap.rb" bundle lock' in p.build and "ragel" in p.build
    assert "ruby/swemera_minitest.rb" in langs.OPT_FILES and "ruby/gemcap.rb" in langs.OPT_FILES
    # a committed lockfile is never re-resolved by the caps (the shell test `[ -f Gemfile.lock ] ||` guards it); rspec / test-unit have no hook
    r = langs.detect("ruby", tree(tmp_path / "r", {"Gemfile": 'gem "rspec"', "spec/a_spec.rb": "x"}))
    assert "[ -f Gemfile.lock ] || RUBYOPT" not in r.build and "swemera_minitest" not in r.test   # (gemcap is still the last-resort fallback of the bundle install)
    t = langs.detect("ruby", tree(tmp_path / "t", {"Gemfile": 'gem "test-unit"', "test/test_a.rb": "x"}))
    assert "swemera_minitest" not in t.test and "[ -f Gemfile.lock ] || RUBYOPT" not in t.build


def test_ruby_monorepo_gem_subdirectories(tmp_path):
    # aws-sdk-ruby / sentry-ruby: no spec/ or test/ at the root, one gem (gemspec or Gemfile) per subdirectory
    root = tree(tmp_path / "m", {"Gemfile": 'source "x"', "gems/aws-sdk-s3/aws-sdk-s3.gemspec": "x", "gems/aws-sdk-s3/spec/client_spec.rb": "x", "gems/aws-sdk-s3/lib/a.rb": "x"})
    p = langs.detect("ruby", root, hint=["gems/aws-sdk-s3/spec/client_spec.rb"])
    assert p.variant == "rspec@gems/aws-sdk-s3" and p.build.startswith("cd /testbed/gems/aws-sdk-s3")
    s = tree(tmp_path / "s", {"Gemfile": 'source "x"', "sentry-ruby/Gemfile": "x", "sentry-ruby/spec/a_spec.rb": "x", "sentry-rails/Gemfile": "x", "sentry-rails/spec/b_spec.rb": "x"})
    assert langs.detect("ruby", s, hint=["sentry-rails/spec/b_spec.rb"]).variant == "rspec@sentry-rails"
    with pytest.raises(langs.Unsupported):
        langs.detect("ruby", s)   # no test patch hint: nothing to choose the gem by


def test_sbt_survives_the_sanitizer_that_deletes_root_cache(tmp_path):
    # the image's sbt is a launcher into /root/.cache, which the task Dockerfile deletes: keep sbt and the coursier cache under /opt
    p = langs.detect("scala", tree(tmp_path, {"build.sbt": "x", "src/test/scala/a/B.scala": "x"}))
    assert "cp -a" in p.build and "/opt/swemera/sbt" in p.build and "grep -a -o" in p.build
    assert "COURSIER_CACHE=/opt/swemera/coursier" in p.build and "COURSIER_CACHE=/opt/swemera/coursier" in p.test
    assert "opt/swemera/coursier" in langs.DEPCACHE_ABS_DIRS
    assert "git tag -f v999.0.0" in p.build and "git tag -f v999.0.0" in p.test   # sbt-dynver on the snapshot repository; above every sbt-typelevel tlBaseVersion


def test_scoped_run_skips_test_files_that_do_not_exist_yet(tmp_path):
    # eval-before runs without the test patch: the PR's new test files are missing then (passwordpusher-717: LoadError, no junit)
    root = tree(tmp_path, {"Gemfile": 'gem "rspec"', "spec/a_spec.rb": "x"})
    p = langs.detect("ruby", root, ["spec/a_spec.rb", "spec/new_spec.rb"])
    assert 'if [ -e "$f" ]; then set -- "$@" "$f"; fi' in p.test and p.test.endswith('"$@" || true') and "spec/new_spec.rb" in p.test
    m = langs.detect("ruby", tree(tmp_path / "m", {"Gemfile": 'gem "minitest"', "test/a_test.rb": "x"}), ["test/a_test.rb", "test/new_test.rb"])
    assert "File.exist?(f)" in m.test
    # the Harbor verifier runs command_test with subprocess shell=True, i.e. /bin/sh (dash): no bash arrays anywhere
    for text in (p.test, m.test, langs._existing(["spec/a_spec.rb"], "out.xml")):
        assert "F=(" not in text and "F+=" not in text and "F[@]" not in text
    sh = shutil.which("dash") or shutil.which("sh")
    if sh:
        pre = langs._existing(["spec/a_spec.rb", "spec/new spec.rb"], "out.xml") + 'printf "%s|" "$@"\n'
        (tmp_path / "spec").mkdir(exist_ok=True)
        (tmp_path / "spec" / "a_spec.rb").write_text("x")
        r = subprocess.run([sh, "-c", pre], cwd=tmp_path, capture_output=True, text=True)
        assert r.stdout == "spec/a_spec.rb|", r
        r = subprocess.run([sh, "-c", langs._existing(["spec/none.rb"], "out.xml") + "echo not-reached"], cwd=tmp_path, capture_output=True, text=True)
        assert r.returncode == 0 and "not-reached" not in r.stdout and (tmp_path / "out.xml").read_text().strip() == "<testsuites></testsuites>"


def test_ruby_rails_apps_get_the_stdlib_logger_and_bacon_specs_are_unsupported(tmp_path):
    old = {"Gemfile": 'gem "rails"\ngem "minitest"', "Gemfile.lock": "    activesupport (6.0.6.1)\n", "test/a_test.rb": "x"}
    p = langs.detect("ruby", tree(tmp_path, old))
    assert 'export RUBYOPT="-rlogger${RUBYOPT:+ $RUBYOPT}"' in p.build and 'export RUBYOPT="-rlogger' in p.test
    # not for a lockfile that pins the logger gem (zendesk_api_client_rb) nor for a modern Rails
    pinned = langs.detect("ruby", tree(tmp_path / "pin", {**old, "Gemfile.lock": "    activesupport (6.0.6.1)\n    logger (1.7.0)\n"}))
    assert "-rlogger" not in pinned.build and "-rlogger" not in pinned.test
    new = langs.detect("ruby", tree(tmp_path / "new", {**old, "Gemfile.lock": "    activesupport (7.2.2)\n"}))
    assert "-rlogger" not in new.build
    # the preload is decided on the lockfile as it is when the command runs (the build may have dropped the committed one)
    assert "if grep -qE" in p.test and p.test.index("if grep -qE") < p.test.index("bundle exec")
    # a Rails app's local config templates become real files (tracks: config/site.yml.tmpl)
    assert 'cp "$t" "${t%.*}"' in p.build and 'cp "$t" "${t%.*}"' in p.test
    with pytest.raises(langs.Unsupported, match="bacon"):
        langs.detect("ruby", tree(tmp_path / "b", {"Gemfile": 'gemspec\ngem "bacon"', "spec/a_spec.rb": "x"}))
    assert langs.detect("ruby", tree(tmp_path / "r", {"Gemfile": 'gem "rspec"\ngem "bacon"', "spec/a_spec.rb": "x"})).variant == "rspec"


def test_rust_native_dependencies_and_toolchain_copy_up(tmp_path):
    root = tree(tmp_path, {"Cargo.toml": "[workspace]", "Cargo.lock": 'name = "bindgen"\nname = "serde"\n', "rust-toolchain.toml": 'channel = "stable"'})
    b = langs.detect("rust", root).build
    assert "apt-get install -y -qq --no-install-recommends clang libclang-dev" in b and 'cp -a "$d" "$d.cp"' in b
    plain = tree(tmp_path / "plain", {"Cargo.toml": "[package]", "Cargo.lock": 'name = "serde"\n'})
    b = langs.detect("rust", plain).build
    assert "apt-get" not in b and "cp -a" not in b and b.split(chr(10))[1].startswith("cargo fetch")
    sub = tree(tmp_path / "sub", {"src/Cargo.toml": "[workspace]", "src/a.rs": "x", "src/rust-toolchain.toml": "x"})
    assert 'cp -a "$d"' in langs.detect("rust", sub).build


def test_ruby_bundle_install_updates_only_the_failing_gem_before_dropping_the_lock(tmp_path):
    bash = shutil.which("bash")
    if not bash:
        pytest.skip("bash")
    stub = tmp_path / "bin"
    stub.mkdir()
    (stub / "bundle").write_text(
        '#!/bin/bash\necho "$@" >> "$CALLS"\n'
        'case "$1" in\n'
        '  install) if [ -f "$FIXED" ]; then echo ok; exit 0; fi; echo "An error occurred while installing stringio (3.0.5), and Bundler cannot"; exit 5;;\n'
        '  update) touch "$FIXED"; echo updated; exit 0;;\n'
        '  lock) echo locked; exit 0;;\n'
        'esac\n')
    (stub / "bundle").chmod(0o755)
    env = {**os.environ, "PATH": str(stub) + os.pathsep + os.environ["PATH"], "CALLS": str(tmp_path / "calls"), "FIXED": str(tmp_path / "fixed")}
    work = tmp_path / "w"
    work.mkdir()
    (work / "Gemfile.lock").write_text("x")
    r = subprocess.run([bash, "-c", "set -e\n" + langs.RUBY_BUNDLE_INSTALL + "\necho DONE"], cwd=work, capture_output=True, text=True, env=env)
    calls = (tmp_path / "calls").read_text().split("\n")
    assert r.returncode == 0 and "DONE" in r.stdout, r
    assert "update --conservative stringio" in calls and (work / "Gemfile.lock").exists() and not any(c.startswith("lock") for c in calls)
    # a failure that names no gem (or a repository without a lock) falls back to the lock-free resolution with the era caps
    (tmp_path / "calls").unlink()
    (tmp_path / "fixed").unlink()
    (stub / "bundle").write_text(
        '#!/bin/bash\necho "$@" >> "$CALLS"\n'
        'case "$1" in\n'
        '  install) if [ ! -f "$WORK/Gemfile.lock" ]; then echo ok; exit 0; fi; echo "Could not find gem x"; exit 5;;\n'
        '  lock) echo locked;;\n'
        'esac\n')
    env["WORK"] = str(work)
    env["SWEMERA_GEM_CAPS"] = "minitest=< 5.25"
    r = subprocess.run([bash, "-c", "set -e\n" + langs.RUBY_BUNDLE_INSTALL + "\necho DONE"], cwd=work, capture_output=True, text=True, env=env)
    calls = (tmp_path / "calls").read_text().split("\n")
    assert r.returncode == 0 and "DONE" in r.stdout and not (work / "Gemfile.lock").exists(), r
    assert "lock" in calls and "update" not in " ".join(calls)


def test_ruby_rails_family_is_capped_below_the_first_minor_released_after_the_merge(tmp_path):
    # activeresource-383 (merged 2023-05): without a lockfile bundler took Rails 8, where ActiveSupport::ProxyObject is gone
    assert langs._rails_caps('gem "rails"', "2023-05-10T12:00:00Z") == ["rails=< 7.1"]
    assert langs._rails_caps('gem "rails"', "2023-10-05T00:00:00Z") == ["rails=< 7.2"]   # (a minor released on the merge day is allowed)
    assert langs._rails_caps('gem "rails"', "2018-04-08T23:59:59Z") == ["rails=< 5.2"]
    assert langs._rails_caps('gem "rails"', "2025-05-31T00:00:00Z") == ["rails=< 8.1"]
    assert langs._rails_caps('gem "rails"', None) == [] and langs._rails_caps("gem 'rake'", "2023-05-10T00:00:00Z") == []
    # only the gems the manifests name (gemspec dependency, Gemfile, lockfile entry)
    caps = langs._rails_caps("s.add_dependency 'activesupport', '>= 5'\n    activemodel (6.1.0)\n  railtiesx (1)", "2021-01-01T00:00:00Z")
    assert caps == ["activesupport=< 7.0", "activemodel=< 7.0"]
    gs = {"activeresource.gemspec": "s.add_dependency 'activesupport', '>= 5.0'\n", "Gemfile": 'source "x"\ngemspec\ngem "rspec"\n', "spec/a_spec.rb": "x"}
    p = langs.detect("ruby", tree(tmp_path / "ar", gs), cutoff="2023-05-10T12:00:00Z")
    assert "export SWEMERA_GEM_CAPS='activesupport=< 7.1;concurrent-ruby=< 1.3.5'\n[ -f Gemfile.lock ] || RUBYOPT=\"-r/opt/swemera/ruby/gemcap.rb\" bundle lock" in p.build
    # minitest repositories keep their minitest cap next to the Rails ones; no merge date and no Rails gem: no caps for rspec
    m = langs.detect("ruby", tree(tmp_path / "m", {"Gemfile": 'gem "minitest"\ngem "rails"', "test/a_test.rb": "x"}), cutoff="2022-02-01T00:00:00Z")
    assert "export SWEMERA_GEM_CAPS='minitest=< 5.25;rails=< 7.1;concurrent-ruby=< 1.3.5'" in m.build
    assert "export SWEMERA_GEM_CAPS" not in langs.detect("ruby", tree(tmp_path / "n", gs)).build
    assert "export SWEMERA_GEM_CAPS" not in langs.detect("ruby", tree(tmp_path / "o", {"Gemfile": 'gem "rspec"', "spec/a_spec.rb": "x"}), cutoff="2023-05-10T00:00:00Z").build
    # a committed lock of an old Rails that cannot be installed is dropped for a fresh resolution: concurrent-ruby stays below 1.3.5 then (tracks-2706)
    old = langs.detect("ruby", tree(tmp_path / "old", {"Gemfile": 'gem "rails"', "Gemfile.lock": "    activesupport (6.0.6.1)\n", "spec/a_spec.rb": "x"}), cutoff="2025-03-01T00:00:00Z")
    assert "export SWEMERA_GEM_CAPS='rails=< 8.1;concurrent-ruby=< 1.3.5'" in old.build
    new = langs.detect("ruby", tree(tmp_path / "new", {"Gemfile": 'gem "rails"', "Gemfile.lock": "    activesupport (7.2.2)\n", "spec/a_spec.rb": "x"}), cutoff="2025-03-01T00:00:00Z")
    assert "export SWEMERA_GEM_CAPS='rails=< 8.1'" in new.build


def test_rust_compile_failure_updates_only_the_failing_crate(tmp_path):
    bash = shutil.which("bash")
    if not bash:
        pytest.skip("bash")
    stub = tmp_path / "bin"
    stub.mkdir()
    (stub / "cargo").write_text(
        '#!/bin/bash\necho "$@" >> "$CALLS"\n'
        'case "$1" in\n'
        r'''  test) if grep -q fixed Cargo.lock; then echo ok; exit 0; fi; printf '   Compiling a\n\033[1m\033[91merror\033[0m: could not compile `%s` (lib) due to 1 previous error\n' "$CRATE"; exit 101;;''' "\n"
        '  update) [ -z "$UPDATE_MOVES" ] && exit 0; [ "$UPDATE_MOVES" = allow ] && [ "$CARGO_RESOLVER_INCOMPATIBLE_RUST_VERSIONS" != allow ] && exit 0; echo fixed >> Cargo.lock; exit 0;;\n'
        'esac\n')
    (stub / "cargo").chmod(0o755)
    env = {**os.environ, "PATH": str(stub) + os.pathsep + os.environ["PATH"], "CALLS": str(tmp_path / "calls"), "CRATE": "time", "UPDATE_MOVES": "1"}
    work = tmp_path / "w"
    work.mkdir()
    (work / "Cargo.lock").write_text("x\n")
    script = "set -e\n" + langs.RUST_COMPILE + "\nswemera_cargo\necho DONE"
    r = subprocess.run([bash, "-c", script], cwd=work, capture_output=True, text=True, env=env)
    calls = (tmp_path / "calls").read_text().split("\n")
    assert r.returncode == 0 and "DONE" in r.stdout, r
    assert "update -p time" in calls and calls.count("test --no-run --workspace --all-targets") == 2
    # the repository's rust-version keeps the fallback resolver on the old crate: the update that ignores it is the one that moves
    (tmp_path / "calls").unlink()
    (work / "Cargo.lock").write_text("x\n")
    env["UPDATE_MOVES"] = "allow"
    r = subprocess.run([bash, "-c", script], cwd=work, capture_output=True, text=True, env=env)
    calls = (tmp_path / "calls").read_text().split("\n")
    assert r.returncode == 0 and "DONE" in r.stdout and calls.count("update -p time") == 2 and calls.count("test --no-run --workspace --all-targets") == 2
    # a crate of the repository itself (cargo update changes nothing): one try, then the caller's fallback
    (tmp_path / "calls").unlink()
    (work / "Cargo.lock").write_text("x\n")
    env.pop("UPDATE_MOVES")
    r = subprocess.run([bash, "-c", "set +e\n" + langs.RUST_COMPILE + "\nswemera_cargo; echo rc=$?"], cwd=work, capture_output=True, text=True, env=env)
    calls = (tmp_path / "calls").read_text().split("\n")
    assert "rc=1" in r.stdout and calls.count("test --no-run --workspace --all-targets") == 1 and "update -p time" in calls
    # the plan uses it (also for a workspace in a subdirectory)
    root = tree(tmp_path / "plain", {"Cargo.toml": "[package]", "Cargo.lock": 'name = "serde"\n'})
    assert "swemera_cargo || cargo test --no-run --workspace" in langs.detect("rust", root).build


def test_every_test_command_removes_an_old_report_and_jvm_builds_old_reports(tmp_path):
    # the verifier only checks that /testbed/junit.xml exists: a stale one (the agent's own run) must not be graded
    for lang, files in (("go", {"go.mod": "module x"}), ("php", {"composer.json": "{}", "phpunit.xml": "x"})):
        assert langs.detect(lang, tree(tmp_path / lang, files)).test.startswith("rm -f /testbed/junit.xml\n")
    mv = langs.detect("java", tree(tmp_path / "mv", {"pom.xml": "<project/>", "src/main/A.java": "x"}))
    assert mv.test.startswith("rm -f /testbed/junit.xml\n") and mv.test.index("-delete") < mv.test.index("mvn ")
    gr = langs.detect("java", tree(tmp_path / "gr", {"build.gradle": "x", "src/main/A.java": "x"}))
    assert "-path '*/build/test-results/*' -name 'TEST-*.xml' -delete" in gr.test and gr.test.index("-delete") < gr.test.index("gradle")


def test_merge_junit_repairs_reports_that_sbt_overwrote_without_truncating(tmp_path):
    # chisel-3835: ScalaTest rewrites target/test-reports/TEST-<suite>.xml in place; the tail of the longer first write stays behind
    # the root end tag, so which suites are lost changed from run to run (scala-00005: a listed pass_to_pass test "missing")
    script = tmp_path / "merge_junit.py"
    script.write_text(langs.MERGE_JUNIT)
    good = '<?xml version="1.0"?>\n<testsuite name="A" tests="1">\n  <testcase classname="A" name="t1"/>\n</testsuite>'
    old_tail = '    at java.lang.Thread.run(Thread.java:840)\n]]>\n  </system-err>\n</testsuite>\n'
    (tmp_path / "a.xml").write_text(good + "\n")
    (tmp_path / "b.xml").write_text(good.replace('"A"', '"B"') + old_tail)                      # junk after the document element
    (tmp_path / "c.xml").write_text(good.replace('"A"', '"C"') + "ad.run(Thread.java:840)\n")   # invalid token behind the root
    (tmp_path / "d.xml").write_bytes(good.replace('"A"', '"D"').replace("t1", "t\x1b[31m1").encode())  # control character in a name
    (tmp_path / "e.xml").write_text('<testsuite name="E"><testcase classname="E" name="t1"')    # cut off inside the root: nothing to repair
    (tmp_path / "f.xml").write_text("<testsuites>" + good.partition(chr(10))[2] + "</testsuites>junk")   # nested roots keep their children
    files = [str(tmp_path / n) for n in ("a.xml", "b.xml", "c.xml", "d.xml", "e.xml", "f.xml")]
    r = subprocess.run([sys.executable, str(script), str(tmp_path / "out.xml")] + files, capture_output=True, text=True)
    assert r.returncode == 0, r
    names = sorted(s.get("name") for s in ET.parse(tmp_path / "out.xml").getroot())
    assert names == ["A", "A", "B", "C", "D"]
    assert r.stderr.count("skip") == 1 and "e.xml" in r.stderr


# ----------------------------------------------------------------------------------------------- C / C++ build systems
def test_cc_detection_order_and_variants(tmp_path):
    both = tree(tmp_path / "a", {"CMakeLists.txt": "project(x)", "meson.build": "project('x')", "configure.ac": "x", "Makefile": "test:\n\ttrue\n"})
    assert langs.detect("c", both).variant == "cmake-ctest"
    assert langs.detect("c", tree(tmp_path / "b", {"meson.build": "project('x')", "configure.ac": "x", "Makefile": "test:\n"})).variant == "meson"
    assert langs.detect("c", tree(tmp_path / "c", {"configure.ac": "x", "Makefile": "test:\n"})).variant == "autotools"
    assert langs.detect("c", tree(tmp_path / "d", {"configure": "x", "Makefile.in": "x"})).variant == "autotools"      # committed configure
    assert langs.detect("c", tree(tmp_path / "e", {"Makefile": "check:\n\ttrue\n"})).variant == "make"
    assert langs.detect("cpp", tree(tmp_path / "f", {"CMakeLists.txt": "x", "vcpkg.json": "{}"})).variant == "cmake-ctest+vcpkg"      # no longer refused
    assert langs.detect("cpp", tree(tmp_path / "g", {"meson.build": "x", "conanfile.txt": "[requires]"})).variant == "meson+conan"


def test_cc_every_command_is_posix_sh_and_starts_with_the_report_removal(tmp_path):
    import subprocess
    trees = {"cmake": {"CMakeLists.txt": "project(x)"}, "meson": {"meson.build": "project('x')"}, "at": {"configure.ac": "AC_CONFIG_MACRO_DIRS([m4 m5])", "autogen.sh": "x"},
             "atc": {"configure": "x", "Makefile.in": "x"}, "make": {"Makefile": "test:\n"}, "py": {"setup.py": "x"}}
    for name, files in trees.items():
        p = langs.detect("c", tree(tmp_path / name, files))
        assert p.test.startswith(langs.CLEAN_REPORT), name
        for text in (p.build, p.test):
            assert name == "py" or "[[" not in text and "$'" not in text and "<(" not in text and "source " not in text and "function " not in text, name
            if shutil.which("sh"):
                assert subprocess.run(["sh", "-n"], input=text.encode(), capture_output=True).returncode == 0, (name, text)


def test_cc_autotools_plan(tmp_path):
    root = tree(tmp_path / "t", {"configure.ac": "AC_INIT\nAC_CONFIG_MACRO_DIRS([m4 build-aux/m4])\n", "Makefile.am": "x", "bootstrap": "x", "autogen.sh": "x"})
    p = langs.detect("c", root)
    assert p.variant == "autotools"
    assert p.build.count("python3 /opt/swemera/ccsync.py /testbed /opt/swemera/src") == 1 and "swemera_prep || exit 1" in p.build and "make -j2 -k > /opt/swemera/make-build.log 2>&1 || rc=$?" in p.build and p.build.endswith("--make-log /opt/swemera/make-build.log")
    assert "mkdir -p m4 build-aux/m4" in p.build
    assert p.build.index("autogen.sh") < p.build.index("./bootstrap") < p.build.index("autoreconf -fi")      # the scripts the tree has, then autoreconf
    for opt in ("--enable-tests", "--enable-check", "--with-tests", "--disable-doc", "--disable-gtk-doc"):
        assert opt in p.build
    assert "swemera_prep || [ $? -ne 2 ] || exit 1" in p.test and "make -k $T > /opt/swemera/make-test.log" in p.test
    assert p.test.rstrip().endswith("ccjunit.py /testbed/junit.xml --automake /opt/swemera/src --log /opt/swemera/make-test.log")
    assert "-name '*.trs'" in p.test and p.test.index("-delete") < p.test.index("make -k $T")      # stale results of the earlier run are not collected
    committed = langs.detect("c", tree(tmp_path / "u", {"configure": "x", "Makefile.in": "x"}))
    assert "autoreconf" not in committed.build and "autogen" not in committed.build and "$C --help" in committed.build


def test_cc_autotools_configure_options_follow_the_help_text(tmp_path):
    import subprocess
    if not shutil.which("sh"):
        pytest.skip("needs a POSIX sh")
    root = tree(tmp_path / "src", {"configure": "x", "Makefile.in": "x"})
    mirror = (tmp_path / "mirror").as_posix()
    os.makedirs(mirror)
    Path(mirror, "configure").write_text("#!/bin/sh\nif [ \"$1\" = --help ]; then cat <<'EOF'\n  --enable-tests          build the tests\n  --enable-checks-extra   x\n"
                                         "  --disable-docs          no docs\n  --enable-foo[=ARG]\nEOF\nelse echo \"ARGS:$*\" > ARGS; touch Makefile config.status; fi\n", newline="\n")
    os.chmod(Path(mirror, "configure"), 0o755)
    p = langs.detect("c", root)
    script = p.build.replace("python3 /opt/swemera/ccsync.py /testbed /opt/swemera/src", "true").replace("/opt/swemera/src", mirror)
    r = subprocess.run(["sh", "-c", script.split("swemera_prep || exit 1")[0] + "swemera_prep"], capture_output=True, text=True)
    assert r.returncode == 0, r.stderr
    assert Path(mirror, "ARGS").read_text().strip() == "ARGS:--enable-tests --disable-docs"      # not --enable-check (a prefix of --enable-checks-extra), not --disable-doc


def test_cc_make_plan_picks_the_first_test_target_and_follows_includes(tmp_path):
    p = langs.detect("c", tree(tmp_path / "a", {"Makefile": "all:\n\tcc x.c\n.PHONY: test\ntests test-all:\n\t./t\n"}))
    assert "make -k tests > /opt/swemera/make-test.log" in p.test and p.variant == "make"
    p = langs.detect("c", tree(tmp_path / "b", {"Makefile": "include rules.mk\nall:\n", "rules.mk": "unittest: all\n\t./u\ncheck: x\n"}))
    assert "make -k check >" in p.test                                         # `check` comes before `unittest`
    p = langs.detect("c", tree(tmp_path / "c", {"GNUmakefile": "runtests:\n\ttrue\n", "Makefile": "check:\n\ttrue\n"}))
    assert "make -k runtests >" in p.test                                      # GNUmakefile is the one make reads
    assert "ccjunit.py /testbed/junit.xml --log /opt/swemera/make-test.log" in p.test
    with pytest.raises(langs.Unsupported):
        langs.detect("c", tree(tmp_path / "d", {"Makefile": "CHECK := 1\nfoo_test: x\n\tcc\n"}))


def test_cc_project_in_a_subdirectory(tmp_path):
    # the test patch names the project
    root = tree(tmp_path / "a", {"docs/conf.py": "x", "lib/CMakeLists.txt": "project(lib)", "lib/tests/CMakeLists.txt": "add_executable(t t.c)", "other/CMakeLists.txt": "project(o)"})
    p = langs.detect("cpp", root, hint=["lib/tests/t.c"])
    assert p.variant == "cmake-ctest@lib" and "-S /testbed/lib " in p.build and "-S /testbed/lib " in p.test
    # nothing names it: the only project() at depth 1
    root = tree(tmp_path / "b", {"src/CMakeLists.txt": "project(s)", "third_party/x/CMakeLists.txt": "project(x)", "README": "x"})
    assert langs.detect("c", root, hint=["README"]).variant == "cmake-ctest@src"
    assert langs.detect("c", root).variant == "cmake-ctest@src"
    # two projects at depth 1: ambiguous
    root = tree(tmp_path / "c", {"a/CMakeLists.txt": "project(a)", "b/CMakeLists.txt": "project(b)"})
    with pytest.raises(langs.Unsupported):
        langs.detect("c", root)
    # depth 2
    root = tree(tmp_path / "d", {"x/y/meson.build": "project('y')"})
    assert langs.detect("c", root).variant == "meson@x/y"
    # autotools and Makefile projects build in the mirror's subdirectory
    p = langs.detect("c", tree(tmp_path / "e", {"lib/configure.ac": "x"}), hint=["lib/t.c"])
    assert p.variant == "autotools@lib" and "cd /opt/swemera/src/lib" in p.build and "--automake /opt/swemera/src/lib" in p.test
    p = langs.detect("c", tree(tmp_path / "f", {"tools/Makefile": "test:\n\ttrue\n"}), hint=["tools/t.c"])
    assert p.variant == "make@tools" and "cd /opt/swemera/src/tools" in p.test
    # a weak marker (a Makefile) does not beat a project() above it
    root = tree(tmp_path / "g", {"lib/CMakeLists.txt": "project(l)", "lib/t/Makefile": "test:\n\ttrue\n"})
    assert langs.detect("c", root, hint=["lib/t/a.c"]).variant == "cmake-ctest@lib"
    assert langs.hint_files("c", "--- a/x\n+++ b/lib/t.c\n") == ["lib/t.c"] and langs.hint_files("go", "+++ b/a_test.go\n") == ["a_test.go"]
    assert langs.hint_files("go", "+++ b/a.go\n") == []                          # (the other languages keep their scoped file filter)


def test_cc_python_package_uses_the_python_adapter(tmp_path):
    p = langs.detect("c", tree(tmp_path / "p", {"setup.py": "x", "ext.c": "x"}), cutoff="2025-01-01T00:00:00Z")
    assert p.variant == "pytest+pin+cext" and p.base == langs.BASE_IMAGES["c"]
    assert "PIP_BREAK_SYSTEM_PACKAGES=1" in p.build and "UV_EXCLUDE_NEWER" in p.build
    assert "python3 -m pytest --junit-xml=/testbed/junit.xml" in p.test and "python -m pytest" not in p.test.replace("python3 -m pytest", "")
    assert langs.detect("cpp", tree(tmp_path / "q", {"pyproject.toml": "[project]", "src/x.cpp": "x", "Makefile": "check:\n\ttrue\n"})).variant == "make"      # a Makefile with tests wins


def test_cc_test_env_comes_from_ccjunit_and_helper_files_only_reach_cc_images(tmp_path):
    import importlib.util
    d = tmp_path / "pkg"
    d.mkdir()
    shutil.copy(Path(langs.__file__), d / "langs.py")
    (d / "ccjunit.py").write_text('"""doc"""\nTEST_ENV = "export FOO=1 BAR=2"\nX = 1\n', newline="\n")
    (d / "ccsync.py").write_bytes(b"print(1)\r\n")
    u = importlib.util.spec_from_file_location("langs_copy", d / "langs.py")
    m = importlib.util.module_from_spec(u)
    sys.modules["langs_copy"] = m
    u.loader.exec_module(m)
    assert m.cc_test_env() == "export FOO=1 BAR=2"
    got = m.cc_opt_files()
    assert got.pop("ccw-cc")[1] == 0o755 and got.pop("ccw-cxx")[1] == 0o755          # (the -Wno-error compiler wrappers: always shipped)
    assert got.pop("null-toolchain.cmake") == (m.NULL_TOOLCHAIN_TEXT, 0o644) and m.NULL_TOOLCHAIN == "/opt/swemera/null-toolchain.cmake"
    assert got.pop("enable-testing.cmake") == (m.ENABLE_TESTING_TEXT, 0o644)
    assert got == {"ccjunit.py": ('"""doc"""\nTEST_ENV = "export FOO=1 BAR=2"\nX = 1\n', 0o755), "ccsync.py": ("print(1)\n", 0o755)}
    (d / "ccjunit.py").write_text("TEST_ENV = 'rm -rf /'\n", newline="\n")      # not an `export` line: the default
    assert m.cc_test_env() == m.CC_TEST_ENV_DEFAULT
    os.remove(d / "ccjunit.py")
    assert m.cc_test_env() == m.CC_TEST_ENV_DEFAULT and set(m.cc_opt_files()) == {"ccsync.py", "null-toolchain.cmake", "enable-testing.cmake", "ccw-cc", "ccw-cxx"}


def test_cc_autotools_handwritten_makefile_does_not_count_as_configured(tmp_path):
    """pgbouncer: configure.ac + a handwritten Makefile that includes config.mak (written by configure): config.status is the marker."""
    root = tree(tmp_path / "src", {"configure.ac": "AC_INIT\n", "autogen.sh": "x", "Makefile": "include config.mak\nall:\n"})
    p = langs.detect("c", root)
    assert p.variant == "autotools" and "if [ ! -f config.status ]" in p.build and "-f Makefile" not in p.build


def test_cc_meson_version_from_project(tmp_path):
    f = langs._meson_required
    mk = lambda body: tree(tmp_path / ("m%d" % abs(hash(body))), {"meson.build": body})
    assert f(mk("project('p', 'c',\n  version: '1',\n  meson_version: '>= 1.4.0',\n)\n")) == "1.4.0"
    assert f(mk("project('p', meson_version : \">=0.60\")")) == "0.60"
    assert f(mk("project('p', meson_version: '>=0.50.0, <2.0')")) == "0.50.0"
    assert f(mk("project('p', meson_version: '>1.1')")) == "1.1"
    assert f(mk("project('p', 'c')")) == "" and f(mk("project('p', meson_version: '<2')")) == ""
    p = langs.detect("c", tree(tmp_path / "pk", {"meson.build": "project('p', 'c', meson_version: '>=1.4.0')\n"}))
    assert "--break-system-packages" not in p.build and 'PIP_BREAK_SYSTEM_PACKAGES=1 python3 -m pip install -q -U "meson>=1.4.0"' in p.build
    assert p.build.index("pip install") < p.build.index("meson setup") and "pip install" not in p.test
    q = langs.detect("c", tree(tmp_path / "pq", {"meson.build": "project('p', 'c')\n"}))
    assert '-U "meson"' in q.build


def test_cc_meson_install_is_a_noop_when_satisfied(tmp_path):
    """Run the generated check against a fake `meson` and `python3 -m pip` that log their calls."""
    if not shutil.which("sh") or not shutil.which("python3"):
        pytest.skip("needs sh and python3")
    bindir = tmp_path / "bin"
    bindir.mkdir()
    log = tmp_path / "calls"
    (bindir / "meson").write_text('#!/bin/sh\necho "$MESON_FAKE"\n', newline="\n")
    (bindir / "pip").write_text('#!/bin/sh\necho "pip $PIP_BREAK_SYSTEM_PACKAGES $*" >> %s\n' % log.as_posix(), newline="\n")
    (bindir / "python3").write_text('#!/bin/sh\nif [ "$1" = -m ] && [ "$2" = pip ]; then shift 2; exec pip "$@"; fi\nexec "%s" "$@"\n' % Path(shutil.which("python3")).as_posix(), newline="\n")
    for n in ("meson", "pip", "python3"):
        os.chmod(bindir / n, 0o755)
    script = langs._meson_install("1.4.0")

    def run(ver):
        log.write_text("")
        env = dict(os.environ, PATH=str(bindir) + os.pathsep + os.environ["PATH"], MESON_FAKE=ver)
        r = subprocess.run(["sh", "-c", script], capture_output=True, text=True, env=env)
        assert r.returncode == 0, r.stderr
        return log.read_text()

    assert run("0.61.2") == "pip 1 install -q -U meson>=1.4.0\n"
    assert run("1.3.9") != "" and run("1.4.0") == "" and run("1.10.1") == ""
    assert run("") != ""      # missing


SFS_CMAKE = """cmake_minimum_required(VERSION 3.19)
set(CMAKE_MODULE_PATH "${CMAKE_CURRENT_SOURCE_DIR}/cmake")
include(SFSOptions)
if(SFS_BUILD_TESTS)
    list(APPEND VCPKG_MANIFEST_FEATURES "tests")
endif()

set(CMAKE_TOOLCHAIN_FILE "vcpkg/scripts/buildsystems/vcpkg.cmake")
project(sfsclient VERSION 1.1.0 LANGUAGES CXX)
"""


def test_cc_cmake_vcpkg_toolchain(tmp_path):
    """microsoft/sfs-client: a plain set() of the vcpkg submodule's toolchain shadows a -D (verified with cmake 3.22/3.25: "Could not find toolchain
    file"), so besides the flags the plan puts empty stubs at the relative path inside the build directory (CMake looks there first)."""
    p = langs.detect("cpp", tree(tmp_path / "a", {"CMakeLists.txt": SFS_CMAKE}))
    for cmd in (p.build, p.test):
        assert "-DCMAKE_TOOLCHAIN_FILE=/opt/swemera/null-toolchain.cmake -DVCPKG_MANIFEST_MODE=OFF" in cmd
        assert "mkdir -p /opt/swemera/build/vcpkg/scripts/buildsystems && cp /opt/swemera/null-toolchain.cmake /opt/swemera/build/vcpkg/scripts/buildsystems/vcpkg.cmake\n" in cmd
    assert p.build.index("cp /opt/swemera/null-toolchain.cmake") < p.build.index("cmake_conf.sh")
    assert p.test.index("cp /opt/swemera/null-toolchain.cmake") < p.test.index("cmake -S")
    # a guarded / cached / variable path: the flags (the cache -D wins) but no stub
    for body in ('if(NOT DEFINED CMAKE_TOOLCHAIN_FILE)\n  set(CMAKE_TOOLCHAIN_FILE "$ENV{VCPKG_ROOT}/scripts/buildsystems/vcpkg.cmake" CACHE STRING "")\nendif()\n',
                 'set(CMAKE_TOOLCHAIN_FILE ${CMAKE_SOURCE_DIR}/conan_toolchain.cmake)\n'):
        q = langs.detect("c", tree(tmp_path / ("b%d" % len(body)), {"CMakeLists.txt": body + "project(x)\n"}))
        assert "-DVCPKG_MANIFEST_MODE=OFF" in q.build and "cp /opt/swemera/null-toolchain.cmake" not in q.build
    # no toolchain reference (vcpkg.json alone) or an unrelated toolchain: nothing changes
    for body in ("project(x)\n", 'set(CMAKE_TOOLCHAIN_FILE "cmake/arm-gcc.cmake")\nproject(x)\n'):
        q = langs.detect("c", tree(tmp_path / ("c%d" % len(body)), {"CMakeLists.txt": body, "vcpkg.json": "{}"}))
        assert "TOOLCHAIN" not in q.build and "VCPKG_MANIFEST_MODE" not in q.test


def test_cc_cmake_doc_options_off(tmp_path):
    cm = "".join('option(%s "x" ON)\n' % n for n in ("BUILD_DOCS", "ENABLE_DOC", "WITH_MAN", "FOO_BUILD_MANPAGES", "USE_DOXYGEN", "BUILD_API_DOCS", "BUILD_DOC_TESTS",
                                                    "DISABLE_DOCS", "NO_MAN", "BUILD_DEMAND", "WITH_COMMAND", "BUILD_TESTS", "ENABLE_DOCKER"))
    p = langs.detect("cpp", tree(tmp_path, {"CMakeLists.txt": cm}))
    off = {x[2:-4] for x in p.build.split() if x.endswith("=OFF")}
    assert off == {"BUILD_DOCS", "ENABLE_DOC", "WITH_MAN", "FOO_BUILD_MANPAGES", "USE_DOXYGEN", "BUILD_API_DOCS"}, off
    assert "-DBUILD_TESTS=ON" in p.build and "-DBUILD_DOC_TESTS" not in p.build


POLKIT_OPTS = """option('session_tracking', type: 'combo', choices: ['logind', 'elogind', 'ConsoleKit'], value: 'logind', description: 'session tracking (logind/elogind/ConsoleKit)')
option('examples', type: 'boolean', value: false, description: 'Build example programs')
option('tests', type: 'boolean', value: false, description: 'Build tests')
option('gtk_doc', type: 'boolean', value: false, description: 'use gtk-doc to build documentation')
option('man', type: 'boolean', value: false, description: 'build manual pages')
"""
BLUECHI_OPTS = """option('api_bus', type: 'combo',
    choices: ['user', 'system'], value: 'system',
    description: 'The D-Bus daemon on which the public BlueChi API is provided')
# option('with_docs', type: 'boolean')
option('with_coverage', type : 'boolean', value : false,
    description : 'Enable the code coverage collection')

option('with_man_pages', type : 'boolean', value : true,
    description : 'Build and install man pages')

option('with_selinux', type : 'boolean', value : true,
    description : 'Include the build and install of bluechi-selinux')
"""


def test_cc_meson_option_flags(tmp_path):
    f = langs._meson_option_flags
    assert f(tree(tmp_path / "p", {"meson_options.txt": POLKIT_OPTS})) == "-Dtests=true -Dgtk_doc=false -Dman=false"
    assert f(tree(tmp_path / "b", {"meson_options.txt": BLUECHI_OPTS})) == "-Dwith_man_pages=false -Dwith_selinux=false"
    other = ("option('unit-tests', type: 'feature', value: 'auto')\noption('docs', type: 'feature')\noption('apidoc', type: 'combo', choices: ['none', 'html'])\n"
             "option('selinux', type: 'combo', choices: ['auto', 'yes'])\noption('install-tests', type: 'boolean')\noption('disable_docs', type: 'boolean')\n"
             "option('test_timeout', type: 'integer', value: 30)\noption('build_tests', type: 'array')\noption('manual-pages', type: 'boolean')\n"
             "option('humanize', type: 'boolean')\noption('docker', type: 'boolean')\n")
    assert f(tree(tmp_path / "o", {"meson.options": other})) == "-Dunit-tests=enabled -Ddocs=disabled -Dapidoc=none -Dmanual-pages=false"
    assert f(tree(tmp_path / "n", {"meson.build": "project('x')\n"})) == ""
    p = langs.detect("c", tree(tmp_path / "q", {"meson.build": "project('x')\n", "meson_options.txt": POLKIT_OPTS}))
    assert p.build.count("-Dtests=true -Dgtk_doc=false -Dman=false") == 2 and p.test.count("-Dtests=true -Dgtk_doc=false -Dman=false") == 2


@pytest.mark.skipif(shutil.which("sh") is None, reason="needs a POSIX sh")
def test_cc_meson_empty_testlog_only_for_a_configured_build_without_tests(tmp_path):
    """polkit: `meson test` says "No tests defined." and writes no testlog.json -> an empty one, so ccjunit writes the empty report"""
    p = langs.detect("c", tree(tmp_path / "src", {"meson.build": "project('x')\n"}))
    line = next(l for l in p.test.splitlines() if l.startswith("if [ ! -f /opt/swemera/build/meson-logs/testlog.json ]"))

    def run(build, tests):
        b = tmp_path / build
        (b / "meson-logs").mkdir(parents=True)
        if tests is not None:
            (b / "meson-info").mkdir()
            (b / "meson-info" / "intro-tests.json").write_text(tests)
        subprocess.run(["sh", "-c", line.replace("/opt/swemera/build", b.as_posix())], check=True)
        return (b / "meson-logs" / "testlog.json")

    assert run("none", "[]").read_bytes() == b""                 # configured, no tests
    assert not run("tests", '[{"name": "t"}]').exists()          # tests defined but not run (meson test failed): still no report
    assert not run("unconf", None).exists()                      # configure failed: no meson-info
    assert not run("bad", "{not json").exists()
    kept = tmp_path / "none" / "meson-logs" / "testlog.json"
    kept.write_text('{"name": "a", "result": "OK"}\n')           # an existing log is never truncated
    subprocess.run(["sh", "-c", line.replace("/opt/swemera/build", (tmp_path / "none").as_posix())], check=True)
    assert kept.read_text().startswith('{"name"')


def test_cc_python_tests_choose_the_python_package_route(tmp_path):
    cut = "2025-01-01T00:00:00Z"
    # root CMake project + pyproject at python/: PR changes only pytest files (and data) -> the package route, cd into python/
    r = tree(tmp_path / "a", {"CMakeLists.txt": "project(x)", "python/pyproject.toml": '[build-system]\nrequires=["scikit-build-core"]\nbuild-backend="scikit_build_core.build"\n',
                              "python/tests/test_a.py": "x"})
    p = langs.detect("cpp", r, cutoff=cut, hint=["python/tests/test_a.py", "python/tests/data/x.json", "python/tests/ref.npy"])
    assert p.variant == "pytest+pin+cext@python" and p.base == langs.BASE_IMAGES["cpp"]
    assert p.build.startswith("cd /testbed/python\n") and "swemera_buildreqs || return 1" in p.build and "pipe_e -e " in p.build and "$PIP -e " not in p.build
    assert "SKBUILD_BUILD_DIR=/opt/swemera/pybuild " in p.build and "-Cbuild-dir" not in p.build
    assert "cd /testbed/python\n" in p.test and "python3 -m pytest --junit-xml=/testbed/junit.xml" in p.test and "ctest" not in p.test
    # the same repo, C++ tests (or C++ plus Python, or a CMakeLists.txt in the test patch): the C/C++ route
    for h in (["tests/a_test.cpp"], ["python/tests/test_a.py", "tests/a_test.cpp"], ["python/tests/test_a.py", "tests/CMakeLists.txt"], ["python/tests/test_a.py", "tests/noext"], []):
        assert langs.detect("cpp", r, cutoff=cut, hint=h).variant == "cmake-ctest"
    # a package at the root: no @suffix; meson-python builds outside /testbed; setuptools builds in tree
    m = tree(tmp_path / "m", {"meson.build": "project('x')", "pyproject.toml": '[build-system]\nrequires=["meson-python"]\nbuild-backend = "mesonpy"\n', "tests/test_a.py": "x"})
    p = langs.detect("c", m, cutoff=cut, hint=["tests/test_a.py"])
    assert p.variant == "pytest+pin+cext" and "-Cbuild-dir=/opt/swemera/pybuild" in p.build and not p.build.startswith("cd ")
    s = tree(tmp_path / "s", {"CMakeLists.txt": "project(x)", "setup.py": "x", "bindings/python/t/test_a.py": "x"})
    p = langs.detect("c", s, hint=["bindings/python/t/test_a.py"])
    assert p.variant == "pytest+cext" and "SKBUILD" not in p.build and "-Cbuild-dir" not in p.build and "setuptools" in p.build
    # no Python package above the tests: today's route; vendored directories do not count; the shallowest package wins
    n = tree(tmp_path / "n", {"CMakeLists.txt": "project(x)", "tests/test_a.py": "x", "third_party/p/setup.py": "x"})
    assert langs.detect("c", n, hint=["tests/test_a.py"]).variant == "cmake-ctest"
    assert langs.detect("c", n, hint=["third_party/p/test_a.py"]).variant == "cmake-ctest"
    two = tree(tmp_path / "two", {"CMakeLists.txt": "project(x)", "setup.py": "x", "py/setup.py": "x"})
    assert langs.detect("c", two, hint=["py/tests/test_a.py", "tests/test_b.py"]).variant == "pytest+cext"


def test_cc_python_package_build_script_is_valid_shell_and_has_a_toml_fallback(tmp_path):
    if not shutil.which("sh") or not shutil.which("python3"):
        pytest.skip("needs sh and python3")
    r = tree(tmp_path / "r", {"CMakeLists.txt": "project(x)", "pyproject.toml": '[build-system]\nrequires = [\n  "scikit-build-core>=0.8",\n  "pybind11",\n]\n'})
    p = langs.detect("cpp", r, hint=["t/test_a.py"])
    script = tmp_path / "b.sh"
    script.write_text(p.build, newline="\n")
    assert subprocess.run(["sh", "-n", str(script)]).returncode == 0
    code = p.build.split("<<'PYEOF'\n")[1].split("\nPYEOF")[0]
    for mod in ("tomllib", "tomli"):                       # python 3.10 has neither without tomli: the regex fallback gives the same list
        src = "import sys\nsys.modules[%r] = None\n" % mod + code
        out = subprocess.run([sys.executable, "-c", src, "static"], cwd=r, capture_output=True, text=True).stdout.split()
        assert out == ["scikit-build-core>=0.8", "pybind11"] or mod == "tomllib" and out == ["scikit-build-core>=0.8", "pybind11"]
    legacy = tree(tmp_path / "l", {"setup.py": "x"})
    assert subprocess.run([sys.executable, "-c", code, "static"], cwd=legacy, capture_output=True, text=True).stdout.split() == ["setuptools", "wheel"]


def test_cc_python_package_build_installs_the_backends_dynamic_requirements(tmp_path):
    """scikit-build-core asks for pyproject-metadata (and cmake/ninja) through get_requires_for_build_*: with --no-build-isolation they must be installed."""
    r = tree(tmp_path / "d", {"CMakeLists.txt": "project(x)", "pyproject.toml": '[build-system]\nrequires = []\nbuild-backend = "mybe"\nbackend-path = ["."]\n',
                              "mybe.py": "def get_requires_for_build_wheel(cs=None):\n    return ['pyproject-metadata', 'ninja']\n\ndef get_requires_for_build_editable(cs=None):\n    return ['ninja', 'cmake>=3.15']\n"})
    code = langs.detect("cpp", r, hint=["t/test_a.py"]).build.split("<<'PYEOF'\n")[1].split("\nPYEOF")[0]
    run = lambda m: subprocess.run([sys.executable, "-c", code, m], cwd=r, capture_output=True, text=True).stdout.split()
    assert run("dynamic") == ["pyproject-metadata", "ninja", "cmake>=3.15"] and run("static") == []


# ---- CMake test switches the root option() scan misses, and enable_testing() only in a subdirectory

def test_cmake_switch_set_cache_bool_and_option_macros(tmp_path):
    root = tree(tmp_path / "s", {"CMakeLists.txt": 'set(SNITCH_DO_TEST OFF CACHE BOOL "Build tests.")\nset(SNITCH_MAX_TEST_CASES 5000 CACHE STRING "n")\n'
                                 'option_if_not_defined(UHDR_BUILD_TESTS "Build unit tests" FALSE)\npika_option(PIKA_WITH_TESTS "t" OFF)\n'
                                 'target_compile_options(app PRIVATE -Wall)\n'})
    got = langs._cmake_test_options(root)
    assert {"SNITCH_DO_TEST", "UHDR_BUILD_TESTS", "PIKA_WITH_TESTS", "BUILD_TESTING"} <= set(got)
    assert "SNITCH_MAX_TEST_CASES" not in got and "app" not in got


def test_cmake_switch_in_subdirectory_and_if_condition(tmp_path):
    root = tree(tmp_path / "d", {"CMakeLists.txt": "add_subdirectory(sphericart)\nif(ENABLE_TESTING AND NOT DISABLE_TESTS)\nadd_subdirectory(tests)\nendif()\n",
                                 "sphericart/CMakeLists.txt": 'option(SPHERICART_BUILD_TESTS "t" OFF)\nif (SPHERICART_BUILD_TESTS)\n  add_subdirectory(tests)\nendif()\n',
                                 "sphericart/tests/CMakeLists.txt": "add_test(NAME a COMMAND true)\n", "tests/CMakeLists.txt": "",
                                 "third_party/x/CMakeLists.txt": 'option(X_BUILD_TESTS "t" OFF)\n'})
    got = langs._cmake_test_options(root)
    assert "SPHERICART_BUILD_TESTS" in got and "ENABLE_TESTING" in got
    assert "DISABLE_TESTS" not in got and "X_BUILD_TESTS" not in got             # negated name, vendored directory


def test_cmake_switch_value_names_and_missing_subdirs_are_left_alone(tmp_path):
    root = tree(tmp_path / "v", {"CMakeLists.txt": 'set(SDL_TESTS_TIMEOUT_MULTIPLIER "1" CACHE STRING "m")\nif(SDL_TESTS_TIMEOUT_MULTIPLIER GREATER 1)\nendif()\n'
                                 'if(TEST_DIR)\nendif()\nif(CMAKE_TESTING_ENABLED)\nendif()\nif(GTEST_FOUND)\nendif()\n'
                                 'option(REALM_BUILD_TEST_CLIENT "c" OFF)\nif(REALM_BUILD_TEST_CLIENT)\n  add_subdirectory(test/client)\nendif()\n'})
    got = set(langs._cmake_test_options(root))
    assert got == {"BUILD_TESTING"}


def test_enable_testing_missing_at_the_root(tmp_path):
    kuzu = tree(tmp_path / "k", {"CMakeLists.txt": 'option(BUILD_TESTS "t" FALSE)\nif(BUILD_TESTS)\n  add_subdirectory(test)\nendif()\n',
                                 "test/CMakeLists.txt": "enable_testing()\nadd_subdirectory(a)\n", "test/a/CMakeLists.txt": "add_test(NAME x COMMAND true)\n"})
    assert langs._cmake_enable_testing_missing(kuzu)
    p = langs.detect("cpp", kuzu)
    assert "-DCMAKE_PROJECT_INCLUDE=/opt/swemera/enable-testing.cmake" in p.build and "-DCMAKE_PROJECT_INCLUDE=/opt/swemera/enable-testing.cmake" in p.test
    assert p.build.startswith(langs.OPT_PAST + chr(10)) and langs.OPT_PAST + chr(10) in p.test      # future-dated input timestamps: every /opt/swemera file gets a past mtime first
    assert "enable-testing.cmake" in langs.cc_opt_files() and "enable_testing()" in langs.cc_opt_files()["enable-testing.cmake"][0]
    for body in ("enable_testing()\nadd_subdirectory(test)\n", "include(CTest)\nadd_subdirectory(test)\n"):
        ok = tree(tmp_path / ("r" + str(len(body))), {"CMakeLists.txt": body, "test/CMakeLists.txt": "enable_testing()\n"})
        assert not langs._cmake_enable_testing_missing(ok) and "CMAKE_PROJECT_INCLUDE" not in langs.detect("cpp", ok).build
    none = tree(tmp_path / "n", {"CMakeLists.txt": "project(p)\n", "src/CMakeLists.txt": "add_library(a a.c)\n"})
    assert not langs._cmake_enable_testing_missing(none)


def test_cmake_switch_defaults_and_tested_names(tmp_path):
    root = tree(tmp_path / "t", {"CMakeLists.txt": 'pika_option(PIKA_WITH_TESTS "t" OFF)\npika_option(PIKA_WITH_TESTS_MAX_THREADS "n" 8)\n'
                                 'set_option(SDL_TESTS "Build the test programs" ${DEFAULT})\n'
                                 'if(GTEST_LIBRARY AND TEST_PP_DATA AND ENABLE_TESTING AND DO_API_TESTS AND WITH_UNIT_TESTS)\nendif()\n'
                                 'if(INCLUDED_CHECK_MACROS_ OR TESTVAR OR CHECK_CXXSTD)\nendif()\n'})
    got = set(langs._cmake_test_options(root))
    assert got == {"BUILD_TESTING", "PIKA_WITH_TESTS", "SDL_TESTS", "ENABLE_TESTING", "DO_API_TESTS", "WITH_UNIT_TESTS"}


# ---- review fixes (2026-11-09): vendored / non-test switches, the pytest route, future-dated input timestamps, ctest output size, DejaGnu .sum, _read

def test_cmake_switches_skip_vendored_code_and_non_test_names(tmp_path):
    """The reviewer's tree: static analysis, ABI and run-time-check names, a bundled fmt / Catch2 under third-party/ and lib/ stay OFF."""
    root = tree(tmp_path / "t", {
        "CMakeLists.txt": "project(x)\ninclude(cmake/StaticAnalyzers.cmake)\nadd_subdirectory(src)\nadd_subdirectory(third-party/fmt)\nadd_subdirectory(lib/Catch2)\n",
        "cmake/StaticAnalyzers.cmake": 'option(ENABLE_CPPCHECK "c" OFF)\noption(ENABLE_CLANG_TIDY "t" OFF)\noption(ENABLE_INCLUDE_WHAT_YOU_USE "i" OFF)\n',
        "src/CMakeLists.txt": 'option(MYLIB_ENABLE_RUNTIME_CHECKS "r" OFF)\nif(ENABLE_ABI_CHECK)\n find_program(ABIDIFF abidiff REQUIRED)\nendif()\nset(WITH_TYPE_CHECKS OFF CACHE BOOL "")\n',
        "third-party/fmt/CMakeLists.txt": 'option(FMT_TEST "t" ${FMT_MASTER_PROJECT})\n',
        "lib/Catch2/CMakeLists.txt": 'option(CATCH_BUILD_TESTING "t" ON)\noption(CATCH_BUILD_EXTRA_TESTS "e" OFF)\n',
        "lib/Catch2/tests/CMakeLists.txt": "if(CATCH_ENABLE_CONFIGURE_TESTS)\nendif()\n"})
    assert langs._cmake_test_options(root) == ["BUILD_TESTING"]
    for n in ("ENABLE_CPPCHECK", "ENABLE_ABI_CHECK", "ENABLE_CLANG_TIDY", "ENABLE_LINT_CHECK", "BUILD_FORMAT_CHECK", "WITH_BOUNDS_CHECKING", "ENABLE_ASAN_TESTS",
              "ENABLE_WERROR_CHECKS", "ENABLE_ASSERTIONS_CHECK", "ENABLE_STATIC_ANALYSIS_CHECK", "BUILD_EXAMPLE_TESTS", "ENABLE_RUNTIME_CHECKS", "WITH_TYPE_CHECKS"):
        assert not langs._is_test_switch(n), n
    for n in ("BUILD_TESTS", "ENABLE_CHECK", "FOO_BUILD_CHECKS", "WITH_UNIT_TESTS", "FOO_RUNTIME_TESTS", "snitch_do_test", "TESTS_ENABLE"):
        assert langs._is_test_switch(n), n
    # the root-level option() scan applies the same exclusions (ENABLE_CPPCHECK used to pass there: it contains CHECK)
    p = langs.detect("cpp", tree(tmp_path / "r", {"CMakeLists.txt": 'project(x)\noption(ENABLE_CPPCHECK "c" OFF)\noption(X_BUILD_TESTS "t" OFF)\n'}))
    assert "-DX_BUILD_TESTS=ON" in p.build and "CPPCHECK" not in p.build


def test_cmake_switches_follow_the_build_not_a_depth_limit(tmp_path):
    files = {"CMakeLists.txt": "project(fkYAML)\nadd_subdirectory(a)\nadd_subdirectory(${EXTRA})\ninclude(cmake/Opts.cmake)\ninclude(Mod2)\n# add_subdirectory(commented)\n"
                               "add_subdirectory(.gitmod)\n",
             "a/CMakeLists.txt": "add_subdirectory(b)\n", "a/b/CMakeLists.txt": "add_subdirectory(c)\n", "a/b/c/CMakeLists.txt": "add_subdirectory(d)\n",
             "a/b/c/d/CMakeLists.txt": "add_subdirectory(e)\n", "a/b/c/d/e/CMakeLists.txt": 'option(DEEP_BUILD_TESTS "t" OFF)\n',
             "extra/CMakeLists.txt": 'option(VIA_VARIABLE_BUILD_TESTS "t" OFF)\n',
             "cmake/Opts.cmake": 'option(VIA_INCLUDE_BUILD_TESTS "t" OFF)\n', "cmake/Mod2.cmake": 'option(VIA_MODULE_BUILD_TESTS "t" OFF)\n',
             "orphan/CMakeLists.txt": 'option(ORPHAN_BUILD_TESTS "t" OFF)\n', "commented/CMakeLists.txt": 'option(COMMENTED_BUILD_TESTS "t" OFF)\n',
             ".gitmod/CMakeLists.txt": 'option(SUBMODULE_BUILD_TESTS "t" OFF)\n', ".gitmodules": '[submodule "m"]\n\tpath = .gitmod\n\turl = x\n'}
    got = set(langs._cmake_test_options(tree(tmp_path / "d", files)))
    # (the unresolved add_subdirectory(${EXTRA}) makes the root's child directories reachable: extra, but also orphan and commented)
    assert {"BUILD_TESTING", "DEEP_BUILD_TESTS", "VIA_VARIABLE_BUILD_TESTS", "VIA_INCLUDE_BUILD_TESTS", "VIA_MODULE_BUILD_TESTS"} <= got and "SUBMODULE_BUILD_TESTS" not in got, got
    files.pop("CMakeLists.txt")
    files["CMakeLists.txt"] = "project(fkYAML)\nadd_subdirectory(a)\ninclude(cmake/Opts.cmake)\ninclude(Mod2)\n# add_subdirectory(commented)\n"
    got = set(langs._cmake_test_options(tree(tmp_path / "d2", files)))
    assert got == {"BUILD_TESTING", "DEEP_BUILD_TESTS", "VIA_INCLUDE_BUILD_TESTS", "VIA_MODULE_BUILD_TESTS"}, got          # not reachable: orphan, commented, extra
    # a submodule that has an ordinary name, listed in .gitmodules (also when the project is a sub-root of the repository)
    files = {"CMakeLists.txt": "project(x)\nadd_subdirectory(mylib)\n", "mylib/CMakeLists.txt": 'option(MYLIB_BUILD_TESTS "t" OFF)\n',
             ".gitmodules": '[submodule "mylib"]\n\tpath = mylib\n\turl = x\n'}
    assert langs._cmake_test_options(tree(tmp_path / "g", files)) == ["BUILD_TESTING"]
    assert langs._cmake_test_options(tree(tmp_path / "g2", {k: v for k, v in files.items() if k != ".gitmodules"})) == ["BUILD_TESTING", "MYLIB_BUILD_TESTS"]
    sub = tree(tmp_path / "g3", dict({"proj/" + k: v for k, v in files.items() if k != ".gitmodules"}, **{".gitmodules": '[submodule "m"]\n\tpath = proj/mylib\n'}))
    assert langs._cmake_test_options(os.path.join(sub, "proj"), sub) == ["BUILD_TESTING"]
    p = langs.detect("cpp", tree(tmp_path / "g4", {"CMakeLists.txt": "project(x)\nadd_subdirectory(w)\n", "w/CMakeLists.txt": 'option(W_BUILD_TESTS "t" OFF)\n'}))
    assert "-DW_BUILD_TESTS=ON" in p.build


def test_cmake_switches_own_components_versus_bundled_libraries(tmp_path):
    """Project own components keep the project's name prefix (or the generic names); a bundled library (foreign project(), lib/ ...) does not get through."""
    root = tree(tmp_path / "m", {
        "CMakeLists.txt": "project(sphericart)\nadd_subdirectory(sphericart-torch)\nadd_subdirectory(lib/own)\nadd_subdirectory(lib/catch)\nadd_subdirectory(deps2)\n",
        "sphericart-torch/CMakeLists.txt": 'project(sphericart_torch)\noption(SPHERICART_TORCH_BUILD_TESTS "t" OFF)\n',
        "lib/own/CMakeLists.txt": 'option(SPHERICART_LIB_BUILD_TESTS "t" OFF)\noption(BUILD_TESTS "generic" OFF)\n',
        "lib/catch/CMakeLists.txt": 'project(Catch2)\noption(CATCH_BUILD_TESTING "t" ON)\n',
        "deps2/CMakeLists.txt": 'project(other)\noption(OTHER_BUILD_TESTS "t" OFF)\noption(ENABLE_TESTING "g" OFF)\n'})
    assert set(langs._cmake_test_options(root)) == {"BUILD_TESTING", "SPHERICART_TORCH_BUILD_TESTS", "SPHERICART_LIB_BUILD_TESTS", "ENABLE_TESTING"}


def test_cc_pytest_route_needs_a_python_package_and_defers_to_ctest(tmp_path):
    cut = "2025-01-01T00:00:00Z"
    py = ["tests/test_cli.py"]
    cm = "project(x)\nenable_testing()\nadd_test(NAME py COMMAND python3 -m pytest ${CMAKE_SOURCE_DIR}/tests)\n"
    # [tool.black] only: not a package (the reviewer's repro), whether or not ctest runs pytest
    for name, files in (("a", {"CMakeLists.txt": cm, "pyproject.toml": "[tool.black]\nline-length = 100\n"}),
                        ("b", {"CMakeLists.txt": "project(x)\n", "pyproject.toml": "[tool.pytest.ini_options]\naddopts = '-q'\n"}),
                        ("c", {"CMakeLists.txt": "project(x)\n", "setup.cfg": "[flake8]\nmax-line-length = 100\n"})):
        assert langs.detect("cpp", tree(tmp_path / name, dict(files, **{"tests/test_cli.py": "x"})), cutoff=cut, hint=py).variant == "cmake-ctest", name
    # a real package whose CMake project registers the pytest tests through ctest: the native route builds the project
    for name, extra in (("d", cm), ("e", "project(x)\nenable_testing()\nfind_package(pytest)\npytest_discover_tests(tests)\n")):
        r = tree(tmp_path / name, {"CMakeLists.txt": extra, "pyproject.toml": '[build-system]\nrequires = ["scikit-build-core"]\n', "tests/test_cli.py": "x"})
        assert langs.detect("cpp", r, cutoff=cut, hint=py).variant == "cmake-ctest", name
        assert langs._cmake_registers_pytest(r)
    # ... and without that registration the same package takes the pytest route
    for name, manifest in (("f", {"pyproject.toml": '[build-system]\nrequires = ["scikit-build-core"]\n'}), ("g", {"pyproject.toml": '[project]\nname = "x"\n'}),
                           ("h", {"setup.py": "x"}), ("i", {"setup.cfg": "[metadata]\nname = x\n"}), ("j", {"pyproject.toml": "[project.urls]\nHome = 'x'\n"})):
        r = tree(tmp_path / name, dict(manifest, **{"CMakeLists.txt": "project(x)\nenable_testing()\nadd_test(NAME t COMMAND t)\n", "tests/test_cli.py": "x"}))
        assert langs.detect("cpp", r, cutoff=cut, hint=py).variant.startswith("pytest"), name
    # a repository whose only build file is a [tool.*] pyproject has no build at all
    with pytest.raises(langs.Unsupported):
        langs.detect("cpp", tree(tmp_path / "k", {"pyproject.toml": "[tool.black]\n"}))
    assert langs.detect("cpp", tree(tmp_path / "l", {"pyproject.toml": "[project]\nname='x'\n"}), cutoff=cut).variant.startswith("pytest")


def test_cc_cmake_plan_gives_every_opt_file_a_past_mtime_first(tmp_path):
    """future-dated input timestamps: the toolchain stub, the vcpkg/conan variants and enable-testing.cmake are all read by CMake and recorded as inputs of build.ninja."""
    p = langs.detect("cpp", tree(tmp_path / "a", {"CMakeLists.txt": SFS_CMAKE}))
    for cmd in (p.build, p.test):
        assert cmd.index(langs.OPT_PAST) < cmd.index("-DCMAKE_TOOLCHAIN_FILE=")
        assert cmd.index(langs.OPT_PAST) < cmd.index("cp /opt/swemera/null-toolchain.cmake")
    assert "2020-01-01" in langs.OPT_PAST and "-maxdepth 1 -type f" in langs.OPT_PAST
    if os.name == "posix" and shutil.which("touch"):
        d = tmp_path / "opt"
        d.mkdir()
        for n in ("null-toolchain.cmake", "enable-testing.cmake", "ccjunit.py"):
            (d / n).write_text("x")
            os.utime(d / n, (4102444800, 4102444800))        # the year 2100
        subprocess.run(["sh", "-c", langs.OPT_PAST.replace("/opt/swemera", d.as_posix())], check=True)
        assert all(os.path.getmtime(d / n) < 1600000000 for n in os.listdir(d))


def test_cc_ctest_output_is_not_limited(tmp_path):
    p = langs.detect("cpp", tree(tmp_path, {"CMakeLists.txt": "project(x)\nenable_testing()\n"}))
    assert "--test-output-size-passed 0 --test-output-size-failed 0" in p.test and "67108864" not in p.test and "67108864" not in p.build
    assert "CTEST_CUSTOM_MAXIMUM_PASSED_TEST_OUTPUT_SIZE 0)" in p.test and "CTEST_CUSTOM_MAXIMUM_FAILED_TEST_OUTPUT_SIZE 0)" in p.test


@pytest.mark.skipif(not shutil.which("git") or os.name != "posix", reason="needs git and a POSIX shell")
def test_autotools_clean_keeps_tracked_sum_files(tmp_path):
    for k, sub in enumerate(("", "pkg dir")):
        top = tmp_path / ("t%d" % k)
        proj = top / sub if sub else top
        (proj / "t").mkdir(parents=True)
        (proj / "t" / "fixture.sum").write_text("tracked")
        (proj / "stale.sum").write_text("generated")
        git = ["git", "-c", "user.email=a@b", "-c", "user.name=a", "-C", str(top)]
        subprocess.run(["git", "init", "-q", str(top)], check=True)
        subprocess.run(git + ["add", "-A"], check=True)
        subprocess.run(git + ["commit", "-qm", "x"], check=True)
        (proj / "stale.sum").write_text("generated")
        mirror = tmp_path / ("mirror%d" % k)
        shutil.copytree(proj, mirror)
        (mirror / "stale2.sum").write_text("Test run by root on Mon Jan  1 00:00:00 2024\nNative configuration is x86_64-linux-gnu\n\n\t\t=== x tests ===\n")
        (mirror / "Stale3.sum").write_text("\nTest Run By root on Mon Jan  1 00:00:00 2024\n")          # (older DejaGnu spells it `Test Run By`)
        (mirror / "added.sum").write_text("expected output of a test the test patch adds\n")           # untracked, no DejaGnu header: kept
        (mirror / "t" / "added2.sum").write_text("a fixture\nTest run by is mentioned on line two\n" * 3)
        line = langs._DEJAGNU_SUM_CLEAN.replace("@SUB", langs.shlex.quote(sub + "/" if sub else "")).replace("/testbed", top.as_posix())
        subprocess.run(["sh", "-c", line], cwd=mirror, check=True)
        assert (mirror / "t" / "fixture.sum").exists() and not (mirror / "stale2.sum").exists() and not (mirror / "Stale3.sum").exists(), sub
        assert (mirror / "added.sum").exists() and (mirror / "t" / "added2.sum").exists(), sub
    p = langs.detect("c", tree(tmp_path / "ac", {"configure.ac": "AC_INIT([x],[1])\n"}))
    assert "ls-files --error-unmatch" in p.test and "-name '*.sum' -o" not in p.test


def test_read_keeps_the_previous_behaviour_for_other_languages_and_is_bounded_for_c(tmp_path):
    out = tmp_path / "outside.txt"
    out.write_text("project(secret)\n")
    root = tmp_path / "tb"
    root.mkdir()
    (root / "big.lock").write_text("x" * (langs.READ_MAX + 1000))
    try:
        os.symlink(out, root / "Cargo.toml")
    except (OSError, NotImplementedError):
        pytest.skip("no symlinks")
    assert langs._read(str(root), "Cargo.toml") == "project(secret)\n"                 # a manifest symlinked out of the project is read (as before)
    assert len(langs._read(str(root), "big.lock")) == langs.READ_MAX + 1000             # a Cargo.lock over 4 MB is read whole (as before)
    assert langs._read_bounded(str(root), "Cargo.toml") == ""                           # the C/C++ scans do not follow it
    assert len(langs._read_bounded(str(root), "big.lock")) == langs.READ_MAX


# ---- debug info and example targets (2026-11-09, matplotplusplus-351: 1135 targets, 47 GB Debug build tree)

def test_cc_builds_keep_asserts_and_drop_debug_info(tmp_path):
    p = langs.detect("cpp", tree(tmp_path / "c", {"CMakeLists.txt": "project(x)\nenable_testing()\n"}))
    for cmd in (p.build, p.test):
        assert "-DCMAKE_BUILD_TYPE=Debug -DCMAKE_C_FLAGS_DEBUG=-g0 -DCMAKE_CXX_FLAGS_DEBUG=-g0 " in cmd and "NDEBUG" not in cmd
    m = langs.detect("c", tree(tmp_path / "m", {"meson.build": "project('x', 'c')\n"}))
    assert "--buildtype=debug" in m.build and "--buildtype=debug" in m.test and "-Ddebug" not in m.build + m.test and "b_ndebug" not in m.build
    a = langs.detect("c", tree(tmp_path / "a", {"configure.ac": "AC_INIT([x],[1])\n"}))
    assert 'CFLAGS="${CFLAGS--O2 -g0}" CXXFLAGS="${CXXFLAGS--O2 -g0}" $C $OPTS' in a.build
    if shutil.which("sh"):                  # an environment CFLAGS wins over the default, an unset one gets autoconf's default minus -g
        for env, want in (({}, "-O2 -g0"), ({"CFLAGS": "-O1 -Wall"}, "-O1 -Wall")):
            out = subprocess.run(["sh", "-c", 'CFLAGS="${CFLAGS--O2 -g0}"; echo "$CFLAGS"'], env=dict(os.environ, **env) if env else {k: v for k, v in os.environ.items() if k != "CFLAGS"},
                                 capture_output=True, text=True).stdout.strip()
            assert out == want


def test_cmake_example_switches_are_off_unless_tests_need_the_targets(tmp_path):
    base = 'project(mpp)\nenable_testing()\noption(BUILD_EXAMPLES "e" ON)\noption(MPP_BUILD_BENCHMARKS "b" ON)\noption(BUILD_DEMO "d" ON)\noption(BUILD_TESTS "t" ON)\n'
    plain = tree(tmp_path / "p", {"CMakeLists.txt": base + "if(BUILD_EXAMPLES)\n add_subdirectory(examples)\nendif()\nadd_subdirectory(test)\n",
                                  "examples/CMakeLists.txt": "add_executable(e1 e1.cpp)\n", "test/CMakeLists.txt": "add_test(NAME t COMMAND t)\n"})
    assert langs._cmake_example_options(plain) == ["BUILD_DEMO", "BUILD_EXAMPLES", "MPP_BUILD_BENCHMARKS"]
    p = langs.detect("cpp", plain)
    assert all("-D%s=OFF" % n in p.build and "-D%s=OFF" % n in p.test for n in ("BUILD_EXAMPLES", "MPP_BUILD_BENCHMARKS", "BUILD_DEMO")) and "-DBUILD_TESTS=ON" in p.build
    # the switch guards a directory that registers tests: examples as tests
    reg = tree(tmp_path / "r", {"CMakeLists.txt": base + "if(BUILD_EXAMPLES)\n add_subdirectory(examples)\nendif()\n",
                                "examples/CMakeLists.txt": "add_executable(e1 e1.cpp)\nadd_test(NAME e1 COMMAND e1)\n"})
    assert "BUILD_EXAMPLES" not in langs._cmake_example_options(reg) and "BUILD_DEMO" in langs._cmake_example_options(reg)
    # a test elsewhere runs an example
    run = tree(tmp_path / "x", {"CMakeLists.txt": base + "add_subdirectory(examples)\nadd_subdirectory(test)\n", "examples/CMakeLists.txt": "add_executable(e1 e1.cpp)\n",
                                "test/CMakeLists.txt": "add_test(NAME smoke COMMAND $<TARGET_FILE:e1>)\nadd_test(NAME run_example_1 COMMAND e1)\n"})
    assert langs._cmake_example_options(run) == ["BUILD_DEMO", "MPP_BUILD_BENCHMARKS"]       # (only the examples switch is needed by a test)
    # the project's own name is not the word (google benchmark), test switches and negations are never touched
    gb = tree(tmp_path / "g", {"CMakeLists.txt": 'project(benchmark)\noption(BENCHMARK_ENABLE_TESTING "t" ON)\noption(BENCHMARK_ENABLE_INSTALL "i" ON)\n'
                                                 'option(NO_EXAMPLES "n" OFF)\noption(BUILD_EXAMPLE_TESTS "x" OFF)\n'})
    assert langs._cmake_example_options(gb) == []


def test_example_switches_only_match_names_that_build_examples():
    sw = langs._is_example_switch
    for n in ("BUILD_EXAMPLES", "BUILD_EXAMPLE", "ENABLE_EXAMPLES", "WITH_DEMOS", "BUILD_BENCHMARKS", "ENABLE_BENCH", "BUILD_SAMPLES", "EXAMPLES", "BUILD_TUTORIALS",
              "BUILD_EXAMPLE_PROGRAMS", "BUILD_DEMO"):
        assert sw(n), n
    assert sw("MPP_BUILD_BENCHMARKS", "mpp") and sw("BUILD_MPP_EXAMPLES", "mpp") and sw("MPP_EXAMPLES", "mpp") and sw("MPP_BUILD_BENCHMARKS", "other")
    assert sw("MATPLOTPP_EXAMPLES", "Matplot++") and sw("AUDIO_SAMPLES", "audio") and not sw("MPP_EXAMPLES", "other") and not sw("MPP_EXAMPLES")
    # a verb or a noun in front of the word is something else (data the tests read, a feature), even when the project happens to be called that
    for n in ("INSTALL_EXAMPLES", "DOWNLOAD_SAMPLES", "FETCH_SAMPLES", "COPY_EXAMPLES", "RUN_BENCHMARKS", "SUPPORT_SAMPLES", "AUDIO_SAMPLES", "USE_EXAMPLES"):
        assert not sw(n, "Matplot++"), n
        if not n.startswith("AUDIO"):
            assert not sw(n, n.split("_")[0]), n         # (not even for a project called INSTALL)
    # negations anywhere in the name: setting such an option OFF would build the examples
    for n in ("FOO_DISABLE_BUILD_EXAMPLES", "DISABLE_EXAMPLES", "NO_BENCHMARKS", "SKIP_BUILD_EXAMPLES", "WITHOUT_EXAMPLES", "OMIT_EXAMPLES", "FOO_OMIT_BUILD_DEMOS",
              "BUILD_NO_EXAMPLES", "MPP_NO_EXAMPLES", "MPP_DISABLE_EXAMPLES"):
        assert not sw(n, "mpp"), n
    for n in ("MATPLOTPP_BUILD_EXAMPLES", "CATCH_BUILD_EXAMPLES", "TF_BUILD_EXAMPLES", "TF_BUILD_BENCHMARKS", "JSON_BUILD_EXAMPLES", "CPPHTTPLIB_BUILD_EXAMPLES",
              "A_B_BUILD_DEMOS"):
        assert sw(n, "Matplot++"), n
    # feature switches that only contain the word, test / doc / negated switches
    for n in ("ENABLE_SAMPLE_RATE_CONVERSION", "USE_DEMO_LICENSE", "WITH_BENCH_TIMER", "BUILD_EXAMPLE_TESTS", "NO_EXAMPLES", "DISABLE_EXAMPLES", "BUILD_EXAMPLES_DOCS",
              "USE_EXAMPLES", "HAVE_EXAMPLES", "BENCHMARK_ENABLE_TESTING", "A_B_C_BUILD_EXAMPLES", "ENABLE_SAMPLE_RATE", "BUILD_DEMO_LICENSE"):
        assert not sw(n), n


def _example_tree(tmp_path, name, files):
    base = 'project(mpp)\nenable_testing()\noption(BUILD_EXAMPLES "e" ON)\noption(BUILD_TESTS "t" ON)\n'
    files = dict(files)
    files["CMakeLists.txt"] = base + files["CMakeLists.txt"]
    return tree(tmp_path / name, files)


def test_cmake_example_switch_stays_on_for_wrapper_registered_tests(tmp_path):
    wrap = "function(mpp_add_example n)\n  add_executable(${n} ${n}.cpp)\n  add_test(NAME ${n} COMMAND ${n})\nendfunction()\n"
    t = _example_tree(tmp_path, "w", {"CMakeLists.txt": wrap + "if(BUILD_EXAMPLES)\n add_subdirectory(examples)\nendif()\n",
                                      "examples/CMakeLists.txt": "mpp_add_example(hello)\n"})
    assert langs._cmake_example_options(t) == []
    # the same wrapper without a test inside: examples only
    plain = _example_tree(tmp_path, "p", {"CMakeLists.txt": "function(mpp_add_example n)\n  add_executable(${n} ${n}.cpp)\nendfunction()\nif(BUILD_EXAMPLES)\n add_subdirectory(examples)\nendif()\n",
                                          "examples/CMakeLists.txt": "mpp_add_example(hello)\n"})
    assert langs._cmake_example_options(plain) == ["BUILD_EXAMPLES"]
    # a macro defined in cmake/ and called in the example directory, with the call upper-cased (CMake commands are case-insensitive)
    mac = _example_tree(tmp_path, "m", {"CMakeLists.txt": "include(cmake/ex.cmake)\nif(BUILD_EXAMPLES)\n add_subdirectory(examples)\nendif()\n",
                                        "cmake/ex.cmake": "macro(mpp_example n)\n  add_test(${n} ${n})\nendmacro()\n", "examples/CMakeLists.txt": "MPP_EXAMPLE(hello)\n"})
    assert langs._cmake_example_options(mac) == []


def test_cmake_example_switch_stays_on_when_a_test_uses_an_example_target(tmp_path):
    ex = {"examples/CMakeLists.txt": "add_executable(hello hello.cpp)\nadd_library(exlib STATIC lib.cpp)\n"}
    sub = "if(BUILD_EXAMPLES)\n add_subdirectory(examples)\nendif()\nadd_subdirectory(test)\n"
    run = _example_tree(tmp_path, "r", {"CMakeLists.txt": sub, **ex, "test/CMakeLists.txt": "add_test(NAME smoke COMMAND $<TARGET_FILE:hello>)\n"})
    assert langs._cmake_example_options(run) == []
    cmd = _example_tree(tmp_path, "c", {"CMakeLists.txt": sub, **ex, "test/CMakeLists.txt": "add_test(NAME smoke COMMAND runner hello)\n"})
    assert langs._cmake_example_options(cmd) == []
    old = _example_tree(tmp_path, "o", {"CMakeLists.txt": sub, **ex, "test/CMakeLists.txt": "add_test(smoke hello)\n"})
    assert langs._cmake_example_options(old) == []
    link = _example_tree(tmp_path, "l", {"CMakeLists.txt": sub, **ex, "test/CMakeLists.txt": "add_executable(t t.cpp)\ntarget_link_libraries(t PRIVATE exlib)\nadd_test(NAME t COMMAND t)\n"})
    assert langs._cmake_example_options(link) == []
    dep = _example_tree(tmp_path, "d", {"CMakeLists.txt": sub, **ex, "test/CMakeLists.txt": "add_executable(t t.cpp)\nadd_dependencies(t exlib)\nadd_test(NAME t COMMAND t)\n"})
    assert langs._cmake_example_options(dep) == []
    # a test that only has an example's name in its own NAME / as the target it links, and a target that merely extends an example target, do not count
    no = _example_tree(tmp_path, "n", {"CMakeLists.txt": sub, **ex, "test/CMakeLists.txt": "add_executable(t t.cpp)\ntarget_link_libraries(hello PRIVATE m)\nadd_test(NAME hello_unit COMMAND t)\n"
                                                                                    "add_test(NAME hello COMMAND t)\n"})
    assert langs._cmake_example_options(no) == ["BUILD_EXAMPLES"]


def test_cmake_example_switch_stays_on_when_a_dependent_option_needs_it(tmp_path):
    dep = _example_tree(tmp_path, "d", {"CMakeLists.txt": 'cmake_dependent_option(MPP_BUILD_TESTS "t" ON "BUILD_EXAMPLES;NOT WIN32" OFF)\nif(BUILD_EXAMPLES)\n add_subdirectory(examples)\nendif()\n',
                                        "examples/CMakeLists.txt": "add_executable(hello hello.cpp)\n"})
    assert langs._cmake_example_options(dep) == []
    quoted = _example_tree(tmp_path, "q", {"CMakeLists.txt": 'cmake_dependent_option(FEATURE_X "x" ON BUILD_EXAMPLES OFF)\nif(BUILD_EXAMPLES)\n add_subdirectory(examples)\nendif()\n',
                                           "examples/CMakeLists.txt": "add_executable(hello hello.cpp)\n"})
    assert langs._cmake_example_options(quoted) == []                  # (a feature that depends on it: switching the examples off would switch the feature off)
    both = _example_tree(tmp_path, "b", {"CMakeLists.txt": 'cmake_dependent_option(BUILD_EXAMPLES_GUI "g" ON "BUILD_EXAMPLES" OFF)\nif(BUILD_EXAMPLES)\n add_subdirectory(examples)\nendif()\n',
                                         "examples/CMakeLists.txt": "add_executable(hello hello.cpp)\n"})
    assert langs._cmake_example_options(both) == ["BUILD_EXAMPLES"]    # (the dependent one is an examples switch itself)


def test_cmake_feature_options_with_an_example_word_are_not_switched_off(tmp_path):
    t = tree(tmp_path / "f", {"CMakeLists.txt": 'project(audio)\nenable_testing()\noption(ENABLE_SAMPLE_RATE_CONVERSION "s" ON)\noption(USE_DEMO_LICENSE "l" ON)\n'
                                                'option(WITH_BENCH_TIMER "b" ON)\noption(BUILD_EXAMPLES "e" ON)\n'})
    assert langs._cmake_example_options(t) == ["BUILD_EXAMPLES"]
    p = langs.detect("cpp", t)
    assert "-DBUILD_EXAMPLES=OFF" in p.build and "ENABLE_SAMPLE_RATE_CONVERSION" not in p.build and "USE_DEMO_LICENSE" not in p.build and "WITH_BENCH_TIMER" not in p.build


def test_matplotplusplus_example_switches_are_off_whatever_the_projects_name(tmp_path):
    root = 'cmake_minimum_required(VERSION 3.14)\nproject(Matplot++ VERSION 1.2.0)\noption(MATPLOTPP_BUILD_EXAMPLES "Build examples" ON)\noption(MATPLOTPP_BUILD_TESTS "Build tests" ON)\n' \
           'option(CATCH_BUILD_EXAMPLES "x" ON)\nadd_library(matplot src.cpp)\nif(MATPLOTPP_BUILD_EXAMPLES)\n  add_subdirectory(examples)\nendif()\n' \
           'if(MATPLOTPP_BUILD_TESTS)\n  enable_testing()\n  add_subdirectory(tests)\nendif()\n'
    t = tree(tmp_path / "mpp", {"CMakeLists.txt": root, "examples/CMakeLists.txt": "add_executable(ex1 ex1.cpp)\n", "tests/CMakeLists.txt": "add_executable(t t.cpp)\nadd_test(NAME t COMMAND t)\n"})
    assert langs._cmake_example_options(t) == ["CATCH_BUILD_EXAMPLES", "MATPLOTPP_BUILD_EXAMPLES"]
    p = langs.detect("cpp", t)
    assert "-DMATPLOTPP_BUILD_EXAMPLES=OFF" in p.build and "-DCATCH_BUILD_EXAMPLES=OFF" in p.build and "-DMATPLOTPP_BUILD_TESTS=ON" in p.build
    # a test that needs the examples keeps the one that guards them
    t2 = tree(tmp_path / "mpp2", {"CMakeLists.txt": root, "examples/CMakeLists.txt": "add_executable(ex1 ex1.cpp)\n",
                                  "tests/CMakeLists.txt": "add_test(NAME run COMMAND $<TARGET_FILE:ex1>)\n"})
    assert "MATPLOTPP_BUILD_EXAMPLES" not in langs._cmake_example_options(t2)
    # Taskflow / nlohmann_json / cpp-httplib style names, with a project name that is no prefix of them
    t3 = tree(tmp_path / "tf", {"CMakeLists.txt": 'project(Taskflow)\nenable_testing()\noption(TF_BUILD_EXAMPLES "e" ON)\noption(TF_BUILD_BENCHMARKS "b" ON)\n'
                                                  'option(JSON_BUILD_EXAMPLES "j" ON)\noption(CPPHTTPLIB_BUILD_EXAMPLES "h" ON)\n'})
    assert langs._cmake_example_options(t3) == ["CPPHTTPLIB_BUILD_EXAMPLES", "JSON_BUILD_EXAMPLES", "TF_BUILD_BENCHMARKS", "TF_BUILD_EXAMPLES"]


def test_negated_test_switches_are_never_turned_on(tmp_path):
    for n in ("FOO_DISABLE_TESTS", "DISABLE_TESTING", "NO_TESTS", "SKIP_TESTS", "FOO_SKIP_BUILD_TESTS", "WITHOUT_TESTS", "OMIT_TESTS", "FOO_OMIT_TESTS", "DISABLED_TESTS"):
        assert not langs._is_test_switch(n), n
    assert langs._is_test_switch("FOO_BUILD_TESTS") and langs._is_test_switch("BUILD_TESTING")
    t = tree(tmp_path / "n", {"CMakeLists.txt": 'project(foo)\nenable_testing()\noption(FOO_BUILD_TESTS "t" ON)\noption(FOO_DISABLE_TESTS "d" OFF)\noption(OMIT_TESTS "o" OFF)\n'
                                                'option(NO_TESTS "n" OFF)\nif(FOO_SKIP_TESTS)\nendif()\nadd_subdirectory(sub)\n',
                              "sub/CMakeLists.txt": 'option(FOO_OMIT_BUILD_TESTS "x" OFF)\nset(FOO_DISABLE_UNIT_TESTS OFF CACHE BOOL "x")\n'})
    flags = langs._cmake_test_options(t)
    assert "FOO_BUILD_TESTS" in flags and not [f for f in flags if any(w in f for w in ("DISABLE", "OMIT", "NO_TESTS", "SKIP"))], flags
    p = langs.detect("cpp", t)
    assert "-DFOO_BUILD_TESTS=ON" in p.test and "DISABLE" not in p.test.replace("CMAKE_DISABLE", "") and "-DOMIT_TESTS=ON" not in p.test and "SKIP" not in p.test


# ---- B1: test switches we never set (ccdiag 2026-11-09).  Fixtures: the CMake / CI files of the repositories at their base commits, trimmed to those files
# (tests/fixtures_cc/ci/<key>), plus small synthetic trees for the rules.
CI = Path(__file__).resolve().parent / "fixtures_cc" / "ci"


def test_small_developer_mode_is_taken_from_the_ci(tmp_path):
    """alandefreitas/small-33/43: SMALL_BUILD_TESTS is an option() behind `if(NOT SMALL_DEVELOPER_MODE) return()`; build.yml passes -DSMALL_DEVELOPER_MODE=ON"""
    root = str(CI / "small-33")
    opts = langs._cmake_test_options(root)
    assert "SMALL_DEVELOPER_MODE" in opts and "SMALL_BUILD_TESTS" in opts
    # nothing else of the CI is taken: toolchains, build types, the Windows flags, the install-test switch of another job
    assert not [o for o in opts if o.startswith("CMAKE_") or "COMPILER" in o or "INSTALL" in o], opts
    assert "-DSMALL_DEVELOPER_MODE=ON" in langs.detect("cpp", root).test


def test_building_tests_plain_guard_is_a_test_switch():
    """universal_robots_client_library-172/269: `if (BUILDING_TESTS) enable_testing() add_subdirectory(tests)`; no option(), no BUILD/ENABLE/WITH verb"""
    root = str(CI / "urclient-172")
    assert "BUILDING_TESTS" in langs._cmake_more_switches(root)             # (found without the CI)
    assert "BUILDING_TESTS" in langs._cmake_test_options(root)
    # the CI also passes -DINTEGRATION_TESTS=1 (the suite needs a robot at 192.0.2.10): not taken, so no 300 s ctest test per case that hangs on the network
    assert "INTEGRATION_TESTS" not in langs._cmake_ci_switches(root) and "INTEGRATION_TESTS" not in langs._cmake_test_options(root)
    assert "-DINTEGRATION_TESTS" not in langs.detect("cpp", root).test


def test_plain_guard_rules(tmp_path):
    def t(name, body):
        return langs._cmake_more_switches(tree(tmp_path / name, {"CMakeLists.txt": "project(x)\n" + body, "tests/CMakeLists.txt": "add_test(NAME a COMMAND a)\n"}))
    assert "BUILDING_TESTS" in t("a", "if(BUILDING_TESTS)\n add_subdirectory(tests)\nendif()\n")
    assert "BUILDING_TESTS" in t("b", "if(${BUILDING_TESTS})\n add_subdirectory(tests)\nendif()\n")
    assert "RUN_UNITTESTS" in t("c", "if(RUN_UNITTESTS)\n enable_testing()\n add_subdirectory(src)\nendif()\n")
    assert "MY_TESTS" in t("c2", "if(UNIX)\n if(MY_TESTS)\n  add_subdirectory(tests)\n endif()\nendif()\n")
    # not a test variable: a platform / compiler test, a negated guard, a guard of something else, a dependency probe
    assert not t("d", "if(UNIX)\n add_subdirectory(tests)\nendif()\n")
    assert not t("e", "if(NOT SKIP_TESTS)\n add_subdirectory(tests)\nendif()\n")
    assert not t("f", "if(BUILD_DOCS)\n add_subdirectory(docs)\nendif()\n")
    assert not t("g", "if(HAVE_TESTS)\n add_subdirectory(tests)\nendif()\n")
    assert not t("h", "if(GTEST_FOUND)\n add_subdirectory(tests)\nendif()\n")


def test_sibling_subproject_keeps_its_own_test_switches():
    """sphericart-40: root project(sphericart_meta), add_subdirectory(sphericart) with project(sphericart) and the SPHERICART_BUILD_TESTS option"""
    root = str(CI / "sphericart-40")
    assert "SPHERICART_BUILD_TESTS" in langs._cmake_more_switches(root)
    assert "-DSPHERICART_BUILD_TESTS=ON" in langs.detect("cpp", root).test


def test_vendored_and_foreign_projects_still_do_not_contribute_switches(tmp_path):
    files = {"CMakeLists.txt": "project(sphericart_meta)\nadd_subdirectory(sphericart)\nadd_subdirectory(foo)\nadd_subdirectory(third_party/catch)\nadd_subdirectory(other)\n",
             "sphericart/CMakeLists.txt": "project(sphericart)\noption(SPHERICART_BUILD_TESTS \"t\" OFF)\n",
             "foo/CMakeLists.txt": "project(foo)\noption(FOO_BUILD_TESTS \"t\" OFF)\n",                    # an unrelated name: a component or a bundled library
             "third_party/catch/CMakeLists.txt": "project(Catch2)\noption(CATCH_BUILD_TESTING \"t\" ON)\n",
             "other/CMakeLists.txt": "project(sphericart_meta_extra)\noption(SPHERICART_META_EXTRA_BUILD_TESTS \"t\" OFF)\n"}
    got = langs._cmake_more_switches(tree(tmp_path / "v", files))
    assert "SPHERICART_BUILD_TESTS" in got and "SPHERICARTX_BUILD_TESTS" not in got
    assert "FOO_BUILD_TESTS" not in got and "CATCH_BUILD_TESTING" not in got
    # a repository whose .gitmodules lists the subproject: somebody else's code
    files2 = {"CMakeLists.txt": "project(sphericart_meta)\nadd_subdirectory(sphericart)\n", ".gitmodules": "[submodule \"s\"]\n\tpath = sphericart\n\turl = x\n",
              "sphericart/CMakeLists.txt": "project(sphericart)\noption(SPHERICART_BUILD_TESTS \"t\" OFF)\n"}
    r2 = tree(tmp_path / "v2", files2)
    assert "SPHERICART_BUILD_TESTS" not in langs._cmake_more_switches(r2, r2)


def _ci(tmp_path, name, workflow, cmake="project(x)\nenable_testing()\n", extra=None):
    files = {"CMakeLists.txt": cmake, ".github/workflows/ci.yml": workflow}
    files.update(extra or {})
    return tree(tmp_path / name, files)


def test_ci_flags_rules(tmp_path):
    cm = ('project(x)\noption(X_BUILD_TESTS "t" OFF)\noption(X_ENABLE_COVERAGE "c" OFF)\noption(X_SANITIZE "s" OFF)\noption(X_INSTALL_TESTS "i" OFF)\n'
          'if(X_DEV)\nendif()\nset(X_UNUSED_TESTS 1)\nif(X_BUILD_TESTS)\n add_subdirectory(tests)\nendif()\n')
    wf = ("jobs:\n  b:\n    runs-on: ubuntu-22.04\n    steps:\n"
          "      - run: cmake -S . -B build -DX_BUILD_TESTS=ON -DX_ENABLE_COVERAGE=ON -DX_SANITIZE=ON -DX_INSTALL_TESTS=ON -DCMAKE_BUILD_TYPE=Release -DUNKNOWN_TESTS=ON\n")
    got = langs._cmake_ci_switches(_ci(tmp_path, "a", wf, cm))
    assert got == {"X_BUILD_TESTS"}, got            # (coverage / sanitizers / install / build types / names the build files never mention are not test switches)
    # off in the CI: not taken; a continuation line; a flag spelled `-D NAME:BOOL=1`
    wf2 = ("jobs:\n  b:\n    runs-on: ubuntu-22.04\n    steps:\n      - run: |\n          cmake .. \\\n            -D X_BUILD_TESTS:BOOL=1 \\\n            -DX_OTHER_TESTS=OFF\n")
    assert langs._cmake_ci_switches(_ci(tmp_path, "b", wf2, cm + "option(X_OTHER_TESTS \"o\" ON)\n")) == {"X_BUILD_TESTS"}
    # another file of the CI: .gitlab-ci.yml, a switch the CI gives different values in different jobs: the Linux job wins
    wf3 = ("jobs:\n  w:\n    runs-on: windows-latest\n    steps:\n      - run: cmake -B b -DX_BUILD_TESTS=OFF\n"
           "  l:\n    runs-on: ubuntu-latest\n    steps:\n      - run: cmake -B b -DX_BUILD_TESTS=ON\n")
    assert langs._ci_cmake_flags(wf3) == {"X_BUILD_TESTS": "ON"}
    assert langs._cmake_ci_switches(_ci(tmp_path, "c", wf3, cm)) == {"X_BUILD_TESTS"}
    wf4 = "jobs:\n  w:\n    runs-on: windows-latest\n    steps:\n      - run: cmake -B b -DX_BUILD_TESTS=ON\n"
    assert langs._cmake_ci_switches(_ci(tmp_path, "d", wf4, cm)) == set()      # (only a Windows job sets it)
    gl = tree(tmp_path / "e", {"CMakeLists.txt": cm, ".gitlab-ci.yml": "build:\n  script:\n    - cmake -B b -DX_BUILD_TESTS=ON\n"})
    assert langs._cmake_ci_switches(gl) == {"X_BUILD_TESTS"}
    # a matrix entry names its own platform
    wf5 = ("jobs:\n  b:\n    runs-on: ${{ matrix.os }}\n    strategy:\n      matrix:\n        include:\n"
           "          - os: windows-2019\n            cmake_args: -DX_BUILD_TESTS=OFF -DX_DEV=ON\n"
           "          - os: ubuntu-20.04\n            cmake_args: -DX_BUILD_TESTS=ON\n")
    assert langs._ci_cmake_flags(wf5) == {"X_BUILD_TESTS": "ON"}
    # developer mode and guards of test options are taken from the CI only
    cm2 = 'project(x)\nif(X_DEV)\n option(X_BUILD_TESTS "t" ON)\nendif()\n'
    assert langs._cmake_ci_switches(_ci(tmp_path, "f", "jobs:\n  b:\n    runs-on: ubuntu-latest\n    steps:\n      - run: cmake -B b -DX_DEV=ON\n", cm2)) == {"X_DEV"}
    assert langs._cmake_ci_switches(_ci(tmp_path, "g", "jobs:\n  b:\n    runs-on: ubuntu-latest\n    steps:\n      - run: cmake -B b\n", cm2)) == set()
    # no CI files at all: nothing changes
    assert langs._cmake_ci_switches(tree(tmp_path / "h", {"CMakeLists.txt": cm})) == set()


def test_ci_switches_leave_non_cmake_plans_and_other_languages_alone(tmp_path):
    p = langs.detect("cpp", _ci(tmp_path, "z", "jobs:\n  b:\n    runs-on: ubuntu-latest\n    steps:\n      - run: cmake -B b -DX_BUILD_TESTS=ON\n", 'project(x)\noption(X_BUILD_TESTS "t" OFF)\n'))
    assert "-DX_BUILD_TESTS=ON" in p.build and "-DX_BUILD_TESTS=ON" in p.test


# ---- server routes: PostgreSQL extensions / forks (pg_regress) and Redis modules (Tcl framework)
def _sh_ok(script):
    if os.name == "posix" and shutil.which("sh"):
        r = subprocess.run(["sh", "-n"], input=script, capture_output=True, text=True)
        assert r.returncode == 0, r.stderr


PGXS_MAKEFILE = ("EXTENSION = toy\nDATA = toy--1.0.sql\nMODULES = toy\nREGRESS = toy_basic toy_more\nPG_CONFIG ?= pg_config\n"
                 "PGXS := $(shell $(PG_CONFIG) --pgxs)\ninclude $(PGXS)\n")


def test_pgxs_extension_gets_a_server_and_its_regress_run(tmp_path):
    p = langs.detect("c", tree(tmp_path / "x", {"Makefile": PGXS_MAKEFILE, "toy.c": "x", "sql/toy_basic.sql": "select 1;\n", "expected/toy_basic.out": "x"}))
    assert p.variant == "pgxs" and set(langs.PG_APT) <= set(p.apt)
    assert "make install" in p.build and "ccsync.py" in p.build
    t = p.test
    for want in ("useradd", "initdb -D", "pg_ctl", "-k $PGD/sock", "listen_addresses=localhost", "initdb -D $PGD/data -A trust -U postgres", "export PGHOST=$PGD/sock PGUSER=postgres", "as_pg make -k installcheck > /testbed/.swemera/pg_regress.out",
                 "cp regression.diffs /testbed/.swemera/regression.diffs", "pg_ctl -D $PGD/data -m fast stop"):
        assert want in t, want
    assert t.rstrip().endswith("python3 /opt/swemera/ccjunit.py /testbed/junit.xml --pg-regress /testbed/.swemera/pg_regress.out")
    assert t.index("make install") < t.index("initdb") < t.index("installcheck") < t.index("-m fast stop") < t.index("--pg-regress")
    _sh_ok(p.build)
    _sh_ok(p.test)
    # a Makefile that includes PGXS but has no regression tests is not this route; neither is a plain test target
    assert langs._pg_route(tree(tmp_path / "n", {"Makefile": PGXS_MAKEFILE.replace("REGRESS = toy_basic toy_more\n", "")})) is None
    assert langs._pg_route(tree(tmp_path / "m", {"Makefile": "test:\n\t./run\n"})) is None


def test_pg_fork_runs_make_check_as_a_non_root_user(tmp_path):
    root = tree(tmp_path / "f", {"configure.ac": "AC_INIT([pg],[1])\n", "src/test/regress/pg_regress.c": "x", "src/test/regress/GNUmakefile": "check:\n"})
    assert langs._pg_route(root) == "fork"
    p = langs.detect("c", root)
    assert p.variant == "autotools-pg" and "as_pg make -k -C src/test/regress check > /testbed/.swemera/pg_regress.out" in p.test
    assert "runuser -u $PGU" in p.test and "initdb -D" not in p.test and "chown -R $PGU ." in p.test
    assert p.test.rstrip().endswith("--pg-regress /testbed/.swemera/pg_regress.out")
    _sh_ok(p.build)
    _sh_ok(p.test)
    assert langs._pg_route(tree(tmp_path / "g", {"configure.ac": "AC_INIT([x],[1])\n"})) is None


def test_timescaledb_cmake_extension_installs_and_runs_the_ci_target():
    root = str(CI / "timescaledb-7271")
    assert langs._pg_route(root) == "cmake"
    assert langs._pg_ci_target(root, None, {"regresscheck", "installcheck", "installchecklocal"}) == "installcheck"     # (make -C nossl regresscheck TESTS=telemetry is one job's subset)
    p = langs.detect("c", root)
    assert p.variant == "cmake-ctest+pg" and set(langs.PG_APT) <= set(p.apt)
    assert p.build.rstrip().endswith("cmake --install /opt/swemera/build || true")
    t = p.test
    assert t.index("ctest --output-on-failure") < t.index("cmake --install /opt/swemera/build") < t.index("initdb") < t.index("--target installcheck")
    assert "chown -R $PGU /opt/swemera/build" in t and "as_pg cmake --build . --target installcheck > /testbed/.swemera/pg_regress.out" in t
    assert t.rstrip().endswith("--ctest-build /opt/swemera/build --pg-regress /testbed/.swemera/pg_regress.out")
    _sh_ok(p.build)
    _sh_ok(p.test)


def test_cmake_pg_regress_through_ctest(tmp_path):
    root = tree(tmp_path / "c", {"CMakeLists.txt": "project(x)\nenable_testing()\nfind_package(PostgreSQL)\nadd_test(NAME regress COMMAND ${PG_REGRESS} --inputdir=t toy)\n"})
    p = langs.detect("c", root)
    assert "as_pg ctest -R regress --output-on-failure > /testbed/.swemera/pg_regress.out" in p.test and p.variant == "cmake-ctest+pg"


def test_redis_module_is_tested_with_the_redis_framework():
    root = str(CI / "tairstring-17")
    assert langs._redis_tcl_files(root) == ["tests/tairstring.tcl"] and langs._redis_ci_ref(root, None) == "6.0"
    p = langs.detect("c", root)
    assert p.variant == "cmake-ctest+redis" and set(langs.REDIS_APT) <= set(p.apt)
    assert "git clone -q --filter=blob:none --no-checkout https://github.com/redis/redis /opt/swemera/redis" in p.build and "BUILD_TLS=no" in p.build
    assert "origin/6.0" in p.build and "git rev-parse --verify -q origin/6.0" in p.build and "--before" not in p.build           # (no mergedAt: the tip of the CI's branch)
    t = p.test
    for want in ("./runtest --single $n --clients 1 >> /testbed/.swemera/redis_tests.out", "n=unit/swemera/${t#/testbed/}", "s#your_path#/opt/swemera/lib#g",
                 "/opt/swemera/redis/tests/$n.tcl", "ln -sf", "grep -rl start_server /testbed"):
        assert want in t, want
    assert "runtest --single $n --clients 1 --timeout" not in t                       # (this CI gives none)
    assert t.rstrip().endswith("--redis-tests /testbed/.swemera/redis_tests.out")
    _sh_ok(p.build)
    _sh_ok(p.test)


def test_redis_route_negatives(tmp_path):
    tcl = "start_server {tags {x}} {\n r module load ../lib/m.so\n test {a} {}\n}\n"
    base = {"CMakeLists.txt": "project(m)\nenable_testing()\nadd_library(m SHARED m.c)\n"}
    assert langs.detect("c", tree(tmp_path / "a", {**base, "tests/m.tcl": tcl})).variant.endswith("+redis")
    assert langs.detect("c", tree(tmp_path / "b", {**base, "tests/m.tcl": "puts hi\n"})).variant == "cmake-ctest"                 # no start_server
    assert langs.detect("c", tree(tmp_path / "c", {**base, "tests/m.tcl": "start_server {} {\n test {a} {}\n}\n"})).variant == "cmake-ctest"    # loads no module
    assert langs.detect("c", tree(tmp_path / "d", {**base, "tests/m.tcl": tcl, "tests/test_helper.tcl": "x"})).variant == "cmake-ctest"       # redis' own tree
    assert langs.detect("c", tree(tmp_path / "e", {**base, "third_party/r/tests/m.tcl": tcl})).variant == "cmake-ctest"                      # vendored
    # a CI that clones several redis releases: the newest numeric one, never `unstable`; none named: the default branch
    ci = "steps:\n - run: |\n    git clone https://github.com/redis/redis\n    cd redis\n    git checkout 5.0\n - run: |\n    git clone https://github.com/redis/redis\n    cd redis\n    git checkout 7.2\n - run: |\n    git clone https://github.com/redis/redis\n    cd redis\n    git checkout unstable\n"
    r = tree(tmp_path / "f", {**base, "tests/m.tcl": tcl, ".github/workflows/ci.yml": ci})
    assert langs._redis_ci_ref(r, None) == "7.2"
    assert langs._redis_ci_ref(tree(tmp_path / "g", {**base, "tests/m.tcl": tcl}), None) == "" and "--branch" not in langs.detect("c", tree(tmp_path / "h", {**base, "tests/m.tcl": tcl})).build


def test_server_routes_leave_ordinary_projects_alone(tmp_path):
    for name, files in (("cmake", {"CMakeLists.txt": "project(x)\nenable_testing()\n"}), ("meson", {"meson.build": "project('x','c')\n"}),
                        ("ac", {"configure.ac": "AC_INIT([x],[1])\n"}), ("make", {"Makefile": "test:\n\t./t\n"})):
        p = langs.detect("c", tree(tmp_path / name, files))
        assert "+pg" not in p.variant and "+redis" not in p.variant and "pgxs" not in p.variant and "swemera-pg" not in p.test and "runtest" not in p.test


def test_ci_flags_need_a_guard_and_leave_external_resource_suites_out(tmp_path):
    wf = "jobs:\n  b:\n    runs-on: ubuntu-latest\n    steps:\n      - run: cmake -B b %s\n"
    cm = ('project(x)\nif(%s)\n add_subdirectory(tests)\nendif()\n')
    # a test flag that guards add_subdirectory(<test dir>) is taken ...
    assert langs._cmake_ci_switches(_ci(tmp_path, "a", wf % "-DX_TESTS=ON", cm % "X_TESTS")) == {"X_TESTS"}
    # ... one that is only declared or used somewhere else is not (nothing to enable)
    assert langs._cmake_ci_switches(_ci(tmp_path, "b", wf % "-DX_TESTS=ON", 'project(x)\noption(X_TESTS "t" OFF)\nmessage(STATUS ${X_TESTS})\n')) == set()
    # whole-token external-resource words keep a flag out; the same letters inside another word or the project's name do not
    for name in ("INTEGRATION_TESTS", "X_BUILD_ROBOT_TESTS", "HARDWARE_TESTS", "NETWORK_TESTS", "ONLINE_TESTS", "BUILD_E2E_TESTS", "SLOW_TESTS",
                 "STRESS_TESTS", "MANUAL_TESTS", "LIVE_TESTS", "REMOTE_TESTS", "PERF_TESTS"):
        assert langs._cmake_ci_switches(_ci(tmp_path, "c" + name, wf % ("-D%s=ON" % name), cm % name)) == set(), name
    for name in ("SYSTEMD_TESTS", "ROBOTICS_TESTS", "ALIVE_TESTS", "UNIT_TESTS", "SYSTEM_TESTS", "ACCEPTANCE_TESTS"):       # (ordinary offline suites)
        assert langs._cmake_ci_switches(_ci(tmp_path, "d" + name, wf % ("-D%s=ON" % name), cm % name)) == {name}, name
    # a developer-mode flag counts only where it guards test options (it can bring -Werror, clang-tidy or sanitizers along)
    flag = wf % "-DX_DEVELOPER_MODE=ON"
    assert langs._cmake_ci_switches(_ci(tmp_path, "e", flag, 'project(x)\nif(NOT X_DEVELOPER_MODE)\n return()\nendif()\noption(X_BUILD_TESTS "t" ON)\n')) == {"X_DEVELOPER_MODE"}
    assert langs._cmake_ci_switches(_ci(tmp_path, "f", flag, 'project(x)\nif(X_DEVELOPER_MODE)\n add_compile_options(-Werror)\nendif()\n')) == set()
    assert langs._cmake_ci_switches(_ci(tmp_path, "g", flag, 'project(x)\noption(X_DEVELOPER_MODE "d" OFF)\n')) == set()
    # small / sphericart still get their switch (fixtures)
    assert "SMALL_DEVELOPER_MODE" in langs._cmake_ci_switches(str(CI / "small-33")) and "SPHERICART_BUILD_TESTS" in langs._cmake_ci_switches(str(CI / "sphericart-40"))
    assert langs._cmake_ci_switches(str(CI / "urclient-172")) == {"BUILDING_TESTS"}          # (not INTEGRATION_TESTS)


def test_memcheck_names_are_not_test_switches():
    assert not langs._is_test_switch("BUILD_MEMCHECK_TESTS") and langs._is_test_switch("BUILD_TESTS")


def test_redis_runtest_takes_the_timeout_of_the_ci(tmp_path):
    tcl = "start_server {tags {x}} {\n r module load ../lib/m.so\n test {a} {}\n}\n"
    ci = "jobs:\n  t:\n    steps:\n      - run: ./runtest --single unit/x --timeout 600 --clients 4\n"
    r = tree(tmp_path / "t", {"CMakeLists.txt": "project(m)\nenable_testing()\n", "tests/m.tcl": tcl, ".github/workflows/ci.yml": ci})
    t = langs.detect("c", r).test
    assert "--single $n --clients 1 --timeout 600 >>" in t and "--clients 4" not in t       # (the CI's bound, one client for the id attribution)


# ---- serial tests and no stale test binary after a failed build (gate failures zipsign-11, hiredis-cluster-147: ctest -j2 raced on fixed ports / shared files)
def _all_test_commands(tmp_path):
    out = {}
    out["cmake"] = langs.detect("cpp", tree(tmp_path / "cm", {"CMakeLists.txt": "project(x)\nenable_testing()\n"})).test
    out["meson"] = langs.detect("c", tree(tmp_path / "me", {"meson.build": "project('x','c')\n"})).test
    out["autotools"] = langs.detect("c", tree(tmp_path / "ac", {"configure.ac": "AC_INIT([x],[1])\n"})).test
    out["make"] = langs.detect("c", tree(tmp_path / "mk", {"Makefile": "test:\n\t./t\n"})).test
    out["pgxs"] = langs.detect("c", tree(tmp_path / "pg", {"Makefile": PGXS_MAKEFILE})).test
    out["fork"] = langs.detect("c", tree(tmp_path / "fk", {"configure.ac": "AC_INIT([pg],[1])\n", "src/test/regress/pg_regress.c": "x"})).test
    out["pgcmake"] = langs.detect("c", str(CI / "timescaledb-7271")).test
    out["redis"] = langs.detect("c", str(CI / "tairstring-17")).test
    return out


def test_every_c_cpp_test_command_runs_the_tests_serially(tmp_path):
    cmds = _all_test_commands(tmp_path)
    ctest = [l for l in cmds["cmake"].split("\n") if "ctest --output-on-failure" in l]
    assert len(ctest) == 1 and " -j" not in ctest[0] and "--parallel" not in ctest[0]
    assert "unset CTEST_PARALLEL_LEVEL" in cmds["cmake"] and cmds["cmake"].index("unset CTEST_PARALLEL_LEVEL") < cmds["cmake"].index("ctest --output-on-failure")
    assert "meson test -C /opt/swemera/build --print-errorlogs --no-rebuild --num-processes 1" in cmds["meson"]
    for name in ("autotools", "make"):
        runs = [l for l in cmds[name].split("\n") if " > /opt/swemera/make-test.log" in l]
        assert len(runs) == 1 and " -j" not in runs[0], (name, runs)                 # (`make check -j2` runs the tests in parallel)
    for name in ("pgxs", "fork", "pgcmake", "redis"):
        for l in cmds[name].split("\n"):
            if "installcheck" in l or " check >" in l or "runtest" in l or "ctest" in l:
                assert " -j" not in l and "--parallel" not in l, (name, l)
    # the builds stay parallel (-j2)
    assert "-j2" in langs.detect("cpp", tree(tmp_path / "cm2", {"CMakeLists.txt": "project(x)\n"})).build


def test_make_based_templates_remove_stale_executables_after_a_failed_build(tmp_path):
    cmds = _all_test_commands(tmp_path)
    for name in ("autotools", "make", "pgxs", "fork"):
        c = cmds[name]
        assert "touch /opt/swemera/make-start" in c and "make -j2 -k || { make -q" in c and "! -newer /opt/swemera/make-start" in c, name
        assert c.index("rm -f /opt/swemera/build-graph-failed") < c.index("touch /opt/swemera/make-start") and ": > /opt/swemera/build-graph-failed" in c, name
        assert "make -j2 -k || true" not in c, name                                   # (the old form let a stale binary run)
    for name in ("cmake", "meson", "pgcmake", "redis"):                               # (ninja: FAILED: outputs and their dependents, or every executable when build.ninja failed)
        assert "FAILED: " in cmds[name] and "ninja -t query" in cmds[name] and "^FAILED: build.ninja" in cmds[name], name
    for name, c in cmds.items():
        _sh_ok(c)


@pytest.mark.skipif(not (shutil.which("make") and shutil.which("sh")), reason="needs make and sh")
def test_make_sweep_removes_only_stale_executables(tmp_path, monkeypatch):
    elf = b"\x7fELF" + b"\0" * 12
    d = tmp_path / "m"
    d.mkdir()
    (d / "Makefile").write_text("all: bad good forced keep\nbad: bad.src\n\tfalse\ngood: good.src\n\tcp good.src good\nforced: FORCE good.src\n\tcp good.src forced\n"
                                "keep: keep.src\n\tcp keep.src keep\nFORCE:\n.PHONY: all\n")
    for n in ("bad", "good", "keep"):
        (d / (n + ".src")).write_bytes(elf)
    for n in ("bad", "good", "forced", "keep"):                                       # the binaries of the env image's build
        (d / n).write_bytes(elf)
        os.chmod(d / n, 0o755)
        os.utime(d / n, (1_000_000, 1_000_000))
    for n in ("bad", "good"):                                                        # the test patch changed these sources: bad cannot be rebuilt
        os.utime(d / (n + ".src"), (2_000_000_000, 2_000_000_000))
    os.utime(d / "keep", (3_000_000_000, 3_000_000_000))                              # (newer than its source: up to date)
    monkeypatch.setattr(langs, "MAKE_MARK", str(tmp_path / "mark"))
    cmd = langs.make_keep_going("sleep 0.1; make -k")
    r = subprocess.run(["sh", "-c", cmd], cwd=d, capture_output=True, text=True)
    assert r.returncode == 0 and "swemera: stale ./bad removed" in r.stdout, r.stdout + r.stderr
    assert not (d / "bad").exists()                                                  # failed to rebuild: the old binary is gone
    assert (d / "good").exists() and (d / "forced").exists()                          # rebuilt in this run (forced: `make -q` alone would call it out of date)
    assert (d / "keep").exists()                                                      # untouched and up to date
    # a good build removes nothing
    (d / "Makefile").write_text((d / "Makefile").read_text().replace("\tfalse\n", "\tcp bad.src bad\n"))
    r = subprocess.run(["sh", "-c", cmd], cwd=d, capture_output=True, text=True)
    assert r.returncode == 0 and "stale" not in r.stdout and (d / "bad").exists()


@pytest.mark.skipif(not (shutil.which("cmake") and shutil.which("ninja") and shutil.which("sh") and shutil.which("awk")), reason="needs cmake, ninja, sh and awk")
def test_ninja_sweep_removes_every_executable_when_the_graph_cannot_be_regenerated(tmp_path, monkeypatch):
    """the test patch breaks the configure step: build.ninja cannot be regenerated, so nothing can be queried and the old test binaries must not run"""
    s, b = tmp_path / "s", tmp_path / "b"
    s.mkdir()
    (s / "CMakeLists.txt").write_text("project(p CXX)\nenable_testing()\nadd_executable(alltests t.cpp)\nadd_test(NAME all COMMAND alltests)\n")
    (s / "t.cpp").write_text("int main(){return 0;}\n")
    run = lambda c: subprocess.run(["sh", "-c", c], capture_output=True, text=True)      # noqa: E731
    assert run("cmake -S %s -B %s -G Ninja && cmake --build %s" % (s, b, b)).returncode == 0 and (b / "alltests").exists()
    (s / "CMakeLists.txt").write_text("project(p CXX)\nenable_testing()\nadd_executable(alltests t.cpp new_missing.cpp)\nadd_test(NAME all COMMAND alltests)\n")   # (configure error: no such source)
    monkeypatch.setattr(langs, "NINJA_BUILD_LOG", str(tmp_path / "ninja.log"))
    monkeypatch.setattr(langs, "BUILD_GRAPH_FAILED", str(tmp_path / "graph-failed"))
    r = run(langs.ninja_keep_going("cmake --build %s -j2 -- -k 0" % b, str(b)))
    assert "FAILED: build.ninja" in r.stdout and not (b / "alltests").exists() and (tmp_path / "graph-failed").exists(), r.stdout
    # compile error in the test patch: alltests itself is removed (the zipsign case)
    (s / "CMakeLists.txt").write_text("project(p CXX)\nenable_testing()\nadd_executable(alltests t.cpp)\nadd_test(NAME all COMMAND alltests)\n")
    assert run("cmake --build %s" % b).returncode == 0 and (b / "alltests").exists()
    (s / "t.cpp").write_text("int main(){ return nope; }\n")
    run(langs.ninja_keep_going("cmake --build %s -j2 -- -k 0" % b, str(b)))
    assert not (b / "alltests").exists()


def test_redis_checkout_is_pinned_to_the_commit_of_the_merge_date(tmp_path):
    root = str(CI / "tairstring-17")
    p = langs.detect("c", root, cutoff="2023-04-05T10:00:00Z")
    assert "git rev-list -1 --before=2023-04-05T10:00:00Z $(git rev-parse --verify -q origin/6.0 || echo 6.0)" in p.build            # (the CI's branch as of mergedAt)
    assert "git checkout -q $C && echo $C > /opt/swemera/redis.commit" in p.build and "--depth 1" not in p.build
    assert "redis.commit" in p.test                                                                                         # (the test command repeats it)
    # no ref in the CI: the default branch as of mergedAt
    tcl = "start_server {tags {x}} {\n r module load ../lib/m.so\n test {a} {}\n}\n"
    r = tree(tmp_path / "n", {"CMakeLists.txt": "project(m)\nenable_testing()\n", "tests/m.tcl": tcl})
    b = langs.detect("c", r, cutoff="2024-01-02T03:04:05Z").build
    assert "git rev-list -1 --before=2024-01-02T03:04:05Z origin/HEAD" in b
    assert "git rev-parse origin/HEAD" in langs.detect("c", r).build                    # (no mergedAt known: the tip)
    _sh_ok(b)


def test_redis_so_search_and_tcl_loop_follow_detection(tmp_path):
    t = langs.detect("c", str(CI / "tairstring-17")).test
    assert "find /testbed /opt/swemera/build /opt/swemera/src -name '*.so'" in t                    # (make / autotools variants build in the mirror)
    loop = [l for l in t.split("\n") if l.startswith("for t in $(grep -rl start_server")][0]
    for d in langs.CC_SKIP_DIRS:
        if not d.startswith("."):
            assert "--exclude-dir=" + d + " " in loop
    assert "--exclude-dir='.*'" in loop and "xargs -r grep -lE 'module load|loadmodule'" in loop
    assert "tclx8.4" in langs.REDIS_APT and "tclx" not in langs.REDIS_APT


@pytest.mark.skipif(not (shutil.which("sh") and shutil.which("grep") and shutil.which("xargs")), reason="needs sh, grep, xargs")
def test_redis_tcl_loop_runs_only_the_detected_files(tmp_path):
    tcl = "start_server {tags {x}} {\n r module load ../lib/m.so\n}\n"
    root = tree(tmp_path / "r", {"tests/a.tcl": tcl, "vendor/r/tests/v.tcl": tcl, "tests/plain.tcl": "start_server {} {\n}\n", ".hid/h.tcl": tcl, "third_party/t.tcl": tcl})
    loop = [l for l in langs.detect("c", str(CI / "tairstring-17")).test.split("\n") if l.startswith("for t in $(grep -rl start_server")][0]
    cmd = loop.replace("/testbed", root).replace("; do", "; do echo $t; done; #")
    r = subprocess.run(["sh", "-c", cmd], capture_output=True, text=True)
    assert r.stdout.split() == [root + "/tests/a.tcl"], r.stdout + r.stderr


@pytest.mark.skipif(not (shutil.which("sh") and shutil.which("awk")), reason="needs sh and awk")
def test_ninja_snippet_survives_a_missing_build_dir_and_paths_with_spaces(tmp_path, monkeypatch):
    monkeypatch.setattr(langs, "NINJA_BUILD_LOG", str(tmp_path / "n.log"))
    monkeypatch.setattr(langs, "BUILD_GRAPH_FAILED", str(tmp_path / "graph-failed"))
    (tmp_path / "n.log").write_text("FAILED: nothing\n")
    snippet = langs.NINJA_STALE_RM.replace("@B", langs.shlex.quote(str(tmp_path / "missing dir"))).replace("@LOG", str(tmp_path / "n.log")).replace("@GRAPH", str(tmp_path / "graph-failed"))
    r = subprocess.run(["sh", "-c", snippet], capture_output=True, text=True, timeout=60)         # (used to loop forever)
    assert r.returncode == 0
    # a build.ninja that failed: marker written, and no ninja needed for the executables to go
    b = tmp_path / "b dir"
    b.mkdir()
    exe = b / "alltests"
    exe.write_bytes(b"\x7fELF" + b"\0" * 8)
    os.chmod(exe, 0o755)
    (tmp_path / "n.log").write_text("FAILED: build.ninja\nninja: error: rebuilding 'build.ninja': subcommand failed\n")
    snippet = langs.NINJA_STALE_RM.replace("@B", langs.shlex.quote(str(b))).replace("@LOG", str(tmp_path / "n.log")).replace("@GRAPH", str(tmp_path / "graph-failed"))
    subprocess.run(["sh", "-c", snippet], capture_output=True, text=True, timeout=60)
    assert not exe.exists() and (tmp_path / "graph-failed").exists()


@pytest.mark.skipif(not (shutil.which("make") and shutil.which("sh")), reason="needs make and sh")
def test_make_graph_failure_removes_old_executables_and_writes_the_marker(tmp_path, monkeypatch):
    d = tmp_path / "m"
    d.mkdir()
    (d / "Makefile").write_text("all: prog\nprog: missing.src\n\tcp missing.src prog\nMakefile: Makefile.in\n\tfalse\n")        # (a regeneration rule that fails)
    (d / "Makefile.in").write_text("x\n")
    exe = d / "prog"
    exe.write_bytes(b"\x7fELF" + b"\0" * 8)
    os.chmod(exe, 0o755)
    os.utime(exe, (1_000_000, 1_000_000))
    monkeypatch.setattr(langs, "MAKE_MARK", str(tmp_path / "mark"))
    monkeypatch.setattr(langs, "MAKE_GRAPH_FAILED", str(tmp_path / "graph-failed"))
    r = subprocess.run(["sh", "-c", langs.make_keep_going("sleep 0.1; make -k")], cwd=d, capture_output=True, text=True)
    assert not exe.exists() and (tmp_path / "graph-failed").exists(), r.stdout + r.stderr
