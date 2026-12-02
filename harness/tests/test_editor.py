"""Tests for swemera_agents.editor (plain python, no dependencies): python harness/tests/test_editor.py"""

import pathlib
import sys

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[1] / "swemera_agents"))
import editor  # noqa: E402
from editor import EditError  # noqa: E402

GO = "package a\n\nfunc f() int {\n\tx := 1\n\treturn x\n}\n\nfunc g() int {\n\tx := 1\n\treturn x + 1\n}\n"


def raises(fn, *args, contains=""):
    try:
        fn(*args)
    except EditError as e:
        assert contains in str(e), (contains, str(e))
        return str(e)
    raise AssertionError(f"no EditError from {fn.__name__}{args}")


def test_exact_unique():
    new, first, last, note = editor.str_replace(GO, "\treturn x + 1", "\treturn x + 2")
    assert "return x + 2" in new and new.count("\n") == GO.count("\n")
    assert (first, last, note) == (10, 10, "")


def test_ambiguous_lists_lines():
    msg = raises(editor.str_replace, GO, "\tx := 1", "\tx := 2", contains="occurs 2 times")
    assert "lines 4, 9" in msg


def test_missing_shows_closest():
    msg = raises(editor.str_replace, GO, "func g() int {\n\ty := 1", "z", contains="not found")
    assert "most similar block" in msg and "func g() int {" in msg


def test_line_number_prefixes_stripped():
    view = editor.view(GO, [10, 10])
    old = view.split("\n")[0]  # "    10\t\treturn x + 1"
    new, _, _, note = editor.str_replace(GO, old, "    10\t\treturn x + 3")
    assert "\treturn x + 3\n" in new and "prefixes were removed" in note


def test_loose_indentation_reindents():
    old = "func g() int {\n    x := 1\n    return x + 1\n}"  # spaces instead of tabs
    new_str = "func g() int {\n    x := 5\n    return x + 1\n}"
    new, first, last, note = editor.str_replace(GO, old, new_str)
    assert "func g() int {\n\tx := 5\n\treturn x + 1\n}" in new, new
    assert (first, last) == (8, 11) and "re-indented" in note


def test_loose_tabs_into_spaces_file():
    php = "<?php\nclass A\n{\n    public function f()\n    {\n        return 1;\n    }\n}\n"
    old = "\tpublic function f()\n\t{\n\t\treturn 1;\n\t}"
    new_str = "\tpublic function f()\n\t{\n\t\tif (true) {\n\t\t\treturn 2;\n\t\t}\n\t}"
    new, _, _, _ = editor.str_replace(php, old, new_str)
    assert "    {\n        if (true) {\n            return 2;\n        }\n    }\n}" in new, new


def test_loose_refuses_structure_change():
    py = "def f():\n    if a:\n        b()\n    c()\n"
    raises(editor.str_replace, py, "if a:\nb()\nc()", "if a:\nb()\nd()\nc()", contains="not found")


def test_partial_prefixes_in_new_str():
    text = "x = 1\ny = 2\n"
    new, _, _, _ = editor.str_replace(text, "     1\tx = 1\n     2\ty = 2", "     1\tx = 10\ny = 2")
    assert new == "x = 10\ny = 2\n", repr(new)


def test_long_lines_cut():
    out = editor.view("a" * 5000 + "\nb\n")
    assert "3000 more characters" in out and len(out) < 2200


def test_crlf_file():
    text = GO.replace("\n", "\r\n")
    new, _, _, _ = editor.str_replace(text, "\treturn x + 1\n}", "\treturn x + 9\n}")
    assert "\treturn x + 9\r\n}" in new and "\r\n" in new and "\n\n" not in new.replace("\r\n", "")


def test_empty_old():
    raises(editor.str_replace, GO, "", "x", contains="old_str is empty")


def test_insert():
    new, first, last = editor.insert(GO, 0, "// header")
    assert new.startswith("// header\npackage a\n") and (first, last) == (1, 1)
    new, _, _ = editor.insert(GO, len(editor.split_lines(GO)), "// tail\n")
    assert new.endswith("}\n// tail\n")
    raises(editor.insert, GO, 99, "x", contains="between 0 and")


def test_view():
    out = editor.view(GO)
    assert out.split("\n")[0] == "     1\tpackage a" and len(out.split("\n")) == 11
    assert editor.view(GO, [3, 4]).endswith("[lines 3-4 of 11]")
    assert editor.view(GO, [10, -1]).split("\n")[0] == "    10\t\treturn x + 1"
    raises(editor.view, GO, [20, 30], contains="outside the file")
    long = "".join(f"l{i}\n" for i in range(1000))
    assert "the file has 1000 lines" in editor.view(long)


def test_snippet():
    s = editor.snippet(GO, 10, 10)
    assert s.split("\n")[0].startswith("     6\t") and s.split("\n")[-1].startswith("    11\t")


if __name__ == "__main__":
    tests = [v for k, v in sorted(globals().items()) if k.startswith("test_")]
    for t in tests:
        t()
    print(f"{len(tests)} tests passed")
