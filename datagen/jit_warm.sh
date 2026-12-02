#!/bin/bash
# JIT warm-up, run inside a JVM task's env image build (datagen/pipeline.py WARM_STEP copies it to /tmp):
# the task's test command once, on the original code, in a throwaway copy of /testbed. The dependency caches it fills
# (~/.m2, ~/.gradle, the coursier and ivy caches) ship in the image; /testbed stays as the build left it, so no output
# of this run (reports, test state under target/ or build/) reaches the agent's base or the verifier's junit.
#   jit_warm.sh <timeout_s> <tries> [pause_s]
# Maven's -Dtest gets one more class: with only the test patch's new classes named, Surefire stops at "No tests to run"
# before it resolves its JUnit provider. An empty swemerawarmup.SwemeraWarmupTest, compiled here, goes into every
# module's target/test-classes of the copy (not as a source: no source check of the build, fmt or license headers, sees
# it; a custom testSourceDirectory gets it too; the compiler's incremental cleanup removes only what it made), and -Dtest
# names it too, so each module's Surefire resolves its provider (chosen by the test classpath, not the class) and runs
# nothing more (the whole suite is hours on mage: java-00001 timed out at 1800 s with no test class done; every scoped
# recipe sets -Dsurefire.failIfNoSpecifiedTests=false). Such a run that tested nothing is "done" only if Surefire ran in
# some module. Gradle's --tests and sbt's testOnly stay as they are: both resolve before they find no test.
# A run that tested nothing, did not time out, and shows a build tool's own resolution failure or the host's inotify
# limit is tried again after pause_s (90 s). The script always exits 0; its last "warm-up:" line is the outcome, which
# pipeline.py reads (it never launches an image that is not "done"), also kept in the image as $OUTCOME (a later build
# that takes this step from the cache prints nothing):
#   done        the test command ran clean of resolution failures and build errors: tests ran, or a build tool said
#               there was none to run (a scoped command on the original code)
#   BLOCKED     a resolution failure (even with tests run: the agent hits it offline), or the limit and nothing tested
#   INCOMPLETE  a Maven build error (not one of Surefire's test goal alone: a crashed test JVM); or nothing tested and a
#               failed run (timeout 124, OOM kill 137), or no build tool's "no tests" line (the recipes end in `|| true`
#               and a merge: a JVM that died exits 0); or no copy of /testbed. A timeout after some tests ran is "done":
#               the modules after the cut are not warmed, but they share the test runner's artifacts
#   TAINTED     a file under /testbed changed during the run (a path test.sh does not name): the task Dockerfile would
#               commit it
# Diagnostics (the log's tail, the first failures) go out as "warm-up| " lines: pipeline.py keeps the build log of an
# image that is not "done", and the JIT log, which `distill_collect.py neterr` reads, gets only the "warm-up: " lines.
# New entries in ~ and /tmp are named (the task Dockerfile then deletes ~/.cache and /tmp's entries but dot ones).
# Opus reviews 2026-11-07/08. Tests: datagen/tests/test_jit_warm.sh.
set -u
cap=$1
tries=$2
pause=${3:-90}
w=/tmp/swemera-warm
# A build tool's own words for a dependency it could not fetch (Gradle, Maven and Surefire 2.x, coursier, sbt's launcher
# and Ivy); test output (stack traces of the code under test) has none of them. Warning lines don't count: Maven and sbt
# prefix them.
RESOLVE="Could not resolve all (files|dependencies|artifacts|task dependencies) for configuration|Could not (GET|HEAD) 'https?://|Could not transfer (artifact|metadata) |Could not find artifact [^ ]+ in |Failure to find |Could not resolve dependencies for project|Failed to (collect dependencies|read artifact descriptor) |Plugin [^ ]+ or one of its dependencies could not be resolved|Plugin \[id: [^]]*\] was not found in any of the following sources|Unable to generate classpath: |download error: Caught |Error downloading [[:alnum:]_.-]+:[[:alnum:]_.-]+|Error fetching artifacts:|sbt\.librarymanagement\.ResolveException|unresolved dependency: "
LIMIT="User limit of inotify (instances|watches) reached"
# a test command that ran and found nothing to run: Gradle (--tests), sbt (testOnly), Surefire (-Dtest; an empty class)
NO_TESTS="No tests found for given includes|No tests to run|No tests were executed|Tests run: 0, Failures: 0, Errors: 0, Skipped: 0"
SUREFIRE_RAN="Using (auto detected|configured) provider |Tests run: [0-9]+, Failures: "
BUILD_ERROR="^\[ERROR\] Failed to execute goal "
# a test JVM that crashed or timed out (System.exit, an OOM kill, the fork timeout) fails Surefire's test goal even under
# -Dmaven.test.failure.ignore (SUREFIRE-1426): its runner was resolved by then, and the verifier grades the junit report
SUREFIRE_TEST_GOAL="Failed to execute goal [^ ]*:maven-surefire-plugin:[^ ]*:test "
FORK_CRASH="The forked VM terminated without (properly saying|saying properly) goodbye|There was an error in the forked process|There was a timeout (or other error )?in the fork|Crashed tests:"
# Maven's last verdict (not a nested build's in test output) is FAILURE (every Maven recipe ignores test failures), from
# another goal than Surefire's test, from no goal named, from Surefire's test goal with no crashed fork in the log, or
# with modules SKIPPED after it (-fae: they fetched nothing)
maven_failed() {
    grep -aE '^\[INFO\] BUILD (SUCCESS|FAILURE)' "$w.log" | tail -n 1 | grep -q FAILURE || return 1
    local goals
    goals=$(grep -aE "$BUILD_ERROR" "$w.log")
    [ -z "$goals" ] || grep -avqE "$SUREFIRE_TEST_GOAL" <<<"$goals" || ! grep -aqE "$FORK_CRASH" "$w.log" ||
        grep -aqE '^\[INFO\] .* SKIPPED$' "$w.log"
}
WARNING='^[[:space:]]*\[(WARNING|WARN|warn)\]'
OUTCOME=/opt/swemera/warm-outcome
count() { grep -aE "$1" "$w.log" | grep -cavE "$WARNING"; }
diag() { sed 's/^/warm-up| /'; }
# the build tools' own report files (Surefire/Failsafe, Gradle, sbt), not junit.xml: test.sh merges that last, so a run
# that timed out or stopped early has none even when tests ran
reports() { find "$w" -not -path '*/.git/*' \( -path '*/surefire-reports/TEST-*.xml' -o -path '*/failsafe-reports/TEST-*.xml' \
                -o -path '*/test-results/*/TEST-*.xml' -o -path '*/test-reports/TEST-*.xml' \) "$@" 2>/dev/null; }
testcases() { reports -exec cat {} + | grep -ao '<testcase' | wc -l; }

rm -rf "$w" "$w.sh" "$w.log" "$w.mark" "$w.cls" "$OUTCOME"
tree_state() { git -C /testbed status --porcelain 2>&1 | md5sum; }
before=$(tree_state)
home_before=$(ls -A "$HOME" 2>/dev/null)
tmp_before=$(ls -A /tmp 2>/dev/null)
mkdir -p "${OUTCOME%/*}"
outcome() { echo "warm-up: $1"; echo "warm-up: $1" > "$OUTCOME"; }
if ! cp -a /testbed "$w"; then
    outcome "INCOMPLETE (copying /testbed failed)"
    rm -rf "$w"
    exit 0
fi
# zinc's analysis (scala-maven-plugin's target/analysis/{compile,test-compile}) names each source and its classes by
# absolute path: zinc in the copy takes /testbed's sources for removed ones and deletes their classes under /testbed
# (scala-00031, full1 2026-11-08: all 394 classes and 115 test classes, TAINTED). Without it, zinc compiles the copy
# from scratch, into the copy. Another store of absolute paths still shows as TAINTED.
find "$w" -path "$w/.git" -prune -o -type d -path '*/target/analysis' -prune -exec rm -rf {} + 2>/dev/null
sed -e "s#/testbed#$w#g" -e 's/\([[:space:]]-Dtest=[^[:space:]]*\)/\1,SwemeraWarmupTest/g' /task/test.sh > "$w.sh"
chmod +x "$w.sh"
injected=0
if grep -q -- '-Dtest=.*SwemeraWarmupTest' "$w.sh"; then
    injected=1
    # in a package (a module with module-info.java tests in the named module, which has no unnamed package), for Java 8
    src="$w.cls/src/swemerawarmup/SwemeraWarmupTest.java"
    mkdir -p "${src%/*}" && printf 'package swemerawarmup;\n\npublic class SwemeraWarmupTest {}\n' > "$src"
    if javac --release 8 -d "$w.cls/out" "$src" > /dev/null 2>&1 || javac -source 8 -target 8 -d "$w.cls/out" "$src" > /dev/null 2>&1; then
        n=0
        while IFS= read -r d; do  # every module: a dir with a pom.xml, not a build output, test resource or IT project
            mkdir -p "$d/target/test-classes" && cp -r "$w.cls/out/swemerawarmup" "$d/target/test-classes/" && n=$((n + 1))
        done < <(find "$w" -name pom.xml -not -path '*/.git/*' -not -path '*/target/*' -not -path '*/src/test/*' \
                      -not -path '*/src/it/*' -not -path '*/src/main/*' -printf '%h\n' 2>/dev/null)
        echo "warm-up: maven -Dtest: SwemeraWarmupTest added to the run and to $n modules' target/test-classes"
    else
        echo "warm-up: maven -Dtest: javac failed, SwemeraWarmupTest not added: $(javac -version 2>&1 | head -n 1)"
    fi
fi
touch "$w.mark"  # files under /testbed newer than this were written by the run (git status hides ignored paths)
i=0
while :; do
    i=$((i + 1))
    reports -delete  # the copy's old reports (a build that ran tests, an earlier try) are not this run's
    (cd "$w" && timeout -k 30 "$cap" "$w.sh") > "$w.log" 2>&1
    rc=$?
    cases=$(testcases)
    res=$(count "$RESOLVE")
    limit=$(count "$LIMIT")
    echo "warm-up: try $i: test command rc=$rc testcases=$cases resolution-errors=$res inotify-limit=$limit"
    if [ "$cases" -gt 0 ] || [ $((res + limit)) -eq 0 ] || [ "$rc" -eq 124 ] || [ "$rc" -eq 137 ] || [ "$i" -ge "$tries" ]; then
        break
    fi
    sleep "$pause"
done
tail -n 5 "$w.log" | cut -c1-300 | diag
# the first failures (Maven puts a whole dependency chain on one line, the cause at its end)
grep -aE "$RESOLVE|$LIMIT|$BUILD_ERROR" "$w.log" | grep -avE "$WARNING" | head -n 10 | cut -c1-1500 | diag
gh=${GRADLE_USER_HOME:-$HOME/.gradle}
rm -rf "$gh"/caches/build-cache-*  # task outputs of this run (org.gradle.caching): the verifier must not replay them
# new entries in ~ and /tmp ship in the image: the build tools' caches, and whatever else the suite wrote there (an
# embedded database's files, downloaded test binaries, Gradle TestKit's /tmp/.gradle-test-kit-<user>). Named for the
# review, not removed: a test's download cache is needed offline.
new_home=$(comm -13 <(echo "$home_before" | sort) <(ls -A "$HOME" 2>/dev/null | sort) | tr '\n' ' ')
[ -n "$new_home" ] && echo "warm-up: new in ~: ${new_home:0:300}"
new_tmp=$(comm -13 <(echo "$tmp_before" | sort) <(ls -A /tmp 2>/dev/null | grep -vxE 'swemera-warm(\.sh|\.log|\.mark|\.cls)?' | sort) | tr '\n' ' ')
[ -n "$new_tmp" ] && echo "warm-up: new in /tmp: ${new_tmp:0:300}"
counts="rc=$rc testcases=$cases resolution-errors=$res inotify-limit=$limit tries=$i"
written=$(find /testbed -path /testbed/.git -prune -o -newer "$w.mark" -print 2>/dev/null | head -n 10)
if [ "$(tree_state)" != "$before" ] || [ -n "$written" ]; then  # written by a path test.sh does not name
    { git -C /testbed status --porcelain 2>&1; echo "$written"; } | grep -v '^$' | head -n 10 | diag
    outcome "TAINTED ($counts; /testbed changed during the run)"
elif [ "$res" -gt 0 ] || { [ "$cases" -eq 0 ] && [ "$limit" -gt 0 ]; }; then
    outcome "BLOCKED ($counts)"
elif maven_failed; then
    outcome "INCOMPLETE ($counts; a Maven build error)"
elif [ "$cases" -eq 0 ] && [ "$rc" -ne 0 ]; then
    outcome "INCOMPLETE ($counts)"
elif [ "$cases" -eq 0 ] && [ "$(count "$NO_TESTS")" -eq 0 ]; then
    outcome "INCOMPLETE ($counts; no test report and no build tool's \"no tests\" line: the run may have died)"
elif [ "$cases" -eq 0 ] && [ "$injected" = 1 ] && [ "$(count "$SUREFIRE_RAN")" -eq 0 ]; then
    outcome "INCOMPLETE ($counts; Surefire ran in no module, SwemeraWarmupTest neither: no provider resolved)"
else
    outcome "done ($counts)"
fi
rm -rf "$w" "$w.sh" "$w.log" "$w.mark" "$w.cls"
exit 0
