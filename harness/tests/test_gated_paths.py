"""Path classification of swemera_agents.gated (looks_like_test, test_marked, is_scratch). Needs harbor and openai
(gated imports them): run in the runner image.

    remote/runner-python.sh harness/tests/test_gated_paths.py
"""

import pathlib
import sys

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[1]))
from swemera_agents import gated  # noqa: E402

TESTS = [
    "tests/test_api.py", "test/foo_test.go", "spec/models/user_spec.rb", "pkg/cache/cache_test.go",
    "src/lib/parser.test.ts", "src/app/button.spec.jsx", "src/test/java/org/x/FooTest.java",
    "packages/core/__tests__/x.js", "app/FooTest.php", "lib/__snapshots__/x.snap", "test_util.py",
    # a templates/ dir outside a generator is an ordinary package (go-00230, go-00363)
    "internal/templates/layout_test.go", "templates/foo_test.go", "src/templates/page.test.js",
    # generator templates below a test dir stay tests
    "tests/templates/page.html", "spec/lib/generators/x/templates/model_spec.rb", "test/fixtures/x_spec.erb",
    # go test compiles *_test.go wherever it is (Opus review 2026-11-07)
    "internal/generator/templates/render_test.go", "pkg/generators/templates/funcs_test.go",
]
NOT_TESTS = [
    "lib/foo.rb", "src/main/java/org/x/FooTest.java", "README.md", "src/latest.c", "cmd/contest/main.go",
    # ruby-00052: generator templates are source, whatever their names
    "lib/generators/active_record/templates/model_spec.rb", "lib/generators/x/templates/models/session_spec.rb",
    "lib/rails/generators/rails/app/templates/test/test_helper.rb",
    # template extensions: a test-like name says nothing
    "lib/generators/x/templates/model_spec.erb", "lib/x/model_spec.erb", "app/views/user_spec.html.erb",
    "stubs/test.stub",
    # cookiecutter/copier project templates
    "{{cookiecutter.slug}}/tests/test_app.py", "template/{{ project_name }}/spec/app_spec.rb",
]
DECLARABLE = ["lib/generators/x/templates/model_spec.rb", "lib/x/model_spec.erb", "test/fixtures/data.json",
              "spec/support/helper.rb"]
NOT_DECLARABLE = ["lib/foo.rb", "src/main/java/org/x/Foo.java", "lib/generators/x/templates/model.rb"]


def test_classification() -> None:
    bad = [p for p in TESTS if not gated.looks_like_test(p)] + [p for p in NOT_TESTS if gated.looks_like_test(p)]
    assert not bad, f"misclassified: {bad}"
    bad = [p for p in DECLARABLE if not gated.test_marked(p)] + [p for p in NOT_DECLARABLE if gated.test_marked(p)]
    assert not bad, f"test_marked wrong: {bad}"


def test_test_side() -> None:
    """The final tree keeps generator templates (they are part of the fix) and drops tests and root scratch."""
    agent = object.__new__(gated.GatedAgent)
    agent.declared = set()
    changes = {"lib/generators/x/templates/model_spec.rb": "A", "lib/generators/x/model_generator.rb": "M",
               "spec/generators/model_generator_spec.rb": "A", "repro_issue.rb": "A", "lib/repro.rb": "A"}
    assert agent.test_side(changes) == ["repro_issue.rb", "spec/generators/model_generator_spec.rb"]
    agent.declared = {"lib/generators/x/templates/model_spec.rb"}  # declared by the model: reverted with the tests
    assert "lib/generators/x/templates/model_spec.rb" in agent.test_side(changes)


def test_scratch_directories() -> None:
    agent = object.__new__(gated.GatedAgent)
    agent.declared = set()
    changes = {"scratch-repro/src/Main.kt": "A", "repro_certs/root.pem": "A",
               "repro/check.py": "A", "scratch/notes.txt": "M",
               "lib/repro/check.py": "A", "reproduction_engine/core.py": "A",
               "reproduction.py": "A"}
    assert agent.test_side(changes) == ["repro/check.py", "repro_certs/root.pem",
                                        "reproduction.py", "scratch-repro/src/Main.kt"]
    assert not gated.is_scratch("src/scratch-repro/Main.kt")
    assert not gated.is_scratch("scratchpad/core.py")


if __name__ == "__main__":
    test_classification()
    test_test_side()
    test_scratch_directories()
    print("ok")
