"""Text logic of the str_replace_editor tool: pure functions on file contents, no I/O.

Exact matching first, as in Anthropic's/OpenHands' editor. When old_str does not match, the edit is
retried leniently, as Moatless/Trae do for weaker models:
- line-number prefixes pasted from a view are stripped;
- CRLF files are matched with LF old_str;
- a unique block that matches up to indentation and trailing whitespace is replaced, with new_str re-indented.
Failures raise EditError with guidance: the line numbers of every occurrence, or the closest block.
Tested by tests/test_editor.py (plain python, no dependencies).
"""

import difflib
import re

VIEW_MAX_LINES = 400  # a whole-file view is cut here; the model then asks for view_range
MAX_LINE_CHARS = 2000  # longer lines (minified code, data) are cut in views
SNIPPET_CONTEXT = 4  # lines shown around an edit
LINE_PREFIX = re.compile(r"^ *\d+\t")  # the "%6d\t" prefix of our views (and `cat -n`)


class EditError(Exception):
    pass


def split_lines(text: str) -> list[str]:
    lines = text.split("\n")
    return lines[:-1] if text.endswith("\n") else lines


def numbered(lines: list[str], start: int) -> str:
    return "\n".join(f"{i:6d}\t{cut(line)}" for i, line in enumerate(lines, start))


def cut(line: str) -> str:
    if len(line) <= MAX_LINE_CHARS:
        return line
    return line[:MAX_LINE_CHARS] + f" [... {len(line) - MAX_LINE_CHARS} more characters on this line]"


def view(text: str, view_range: list | None = None) -> str:
    lines = split_lines(text)
    n = len(lines)
    if view_range is not None:
        if not (isinstance(view_range, list) and len(view_range) == 2
                and all(isinstance(v, int) and not isinstance(v, bool) for v in view_range)):
            raise EditError("view_range must be two integers [start, end] (1-based; end -1 = end of file).")
        start, end = view_range
        end = n if end == -1 else end
        if n == 0:
            return "(empty file)"
        if not 1 <= start <= n:
            raise EditError(f"view_range start {start} is outside the file (1-{n}).")
        if end < start:
            raise EditError(f"view_range end {end} is before start {start}.")
        end = min(end, n)
        return numbered(lines[start - 1:end], start) + (f"\n[lines {start}-{end} of {n}]" if (start, end) != (1, n) else "")
    if n > VIEW_MAX_LINES:
        return (numbered(lines[:VIEW_MAX_LINES], 1)
                + f"\n[... the file has {n} lines; shown 1-{VIEW_MAX_LINES}. Use view_range to see the rest, "
                  f"or grep -n to find the place.]")
    return numbered(lines, 1) if lines else "(empty file)"


def line_of(text: str, offset: int) -> int:
    return text.count("\n", 0, offset) + 1


def snippet(text: str, first: int, last: int) -> str:
    lines = split_lines(text)
    start = max(1, first - SNIPPET_CONTEXT)
    end = min(len(lines), last + SNIPPET_CONTEXT)
    return numbered(lines[start - 1:end], start)


def _strip_prefixes(s: str) -> str | None:
    """old_str/new_str copied from a view, with line-number prefixes; None if not every line has one."""
    lines = s.split("\n")
    body = [line for line in lines if line.strip()]
    if not body or not all(LINE_PREFIX.match(line) for line in body):
        return None
    return "\n".join(LINE_PREFIX.sub("", line, count=1) for line in lines)


def _indent(line: str) -> str:
    return line[:len(line) - len(line.lstrip(" \t"))]


def _reindent(new: str, pairs: list[tuple[str, str]]) -> str:
    """Rewrite new's indentation in the file's style, learned from (old line indent, file line indent) pairs."""
    mapping = dict(pairs)
    spaces_per_tab = next((len(o) // len(f) for o, f in pairs
                           if o and f and set(o) == {" "} and set(f) == {"\t"} and len(o) % len(f) == 0), 0)
    tab_as_spaces = next((len(f) // len(o) for o, f in pairs
                          if o and f and set(o) == {"\t"} and set(f) == {" "} and len(f) % len(o) == 0), 0)
    out = []
    for line in new.split("\n"):
        ind, body = _indent(line), line.lstrip(" \t")
        if not body:
            out.append(line)
            continue
        if ind in mapping:
            ind = mapping[ind]
        elif spaces_per_tab and ind and set(ind) == {" "}:
            ind = "\t" * (len(ind) // spaces_per_tab) + " " * (len(ind) % spaces_per_tab)
        elif tab_as_spaces and ind and set(ind) == {"\t"}:
            ind = " " * (len(ind) * tab_as_spaces)
        else:
            key = max((k for k in mapping if k and ind.startswith(k)), key=len, default=None)
            if key is not None:
                ind = mapping[key] + ind[len(key):]
        out.append(ind + body)
    return "\n".join(out)


def _loose_match(text: str, old: str, new: str) -> tuple[str, int, int] | None:
    """Unique block equal to old up to indentation and trailing whitespace. Returns (new text, first, last line)."""
    old_lines = [line for line in old.split("\n")]
    while old_lines and not old_lines[-1].strip():
        old_lines.pop()
    while old_lines and not old_lines[0].strip():
        old_lines.pop(0)
    if not old_lines:
        return None
    lines = text.split("\n")
    key = [line.strip() for line in old_lines]
    hits = [i for i in range(len(lines) - len(key) + 1)
            if all(lines[i + j].strip() == key[j] for j in range(len(key)))]
    if len(hits) != 1:
        return None
    i = hits[0]
    pairs = [(_indent(line), _indent(lines[i + j])) for j, line in enumerate(old_lines) if line.strip()]
    forward, backward = {}, {}
    for o, f in pairs:  # one old indent must map to one file indent and back, or block structure would change
        if forward.setdefault(o, f) != f or backward.setdefault(f, o) != o:
            return None
    new_block = _reindent(new.strip("\n"), pairs)
    out = lines[:i] + new_block.split("\n") + lines[i + len(key):]
    return "\n".join(out), i + 1, i + len(new_block.split("\n"))


def _closest(text: str, old: str) -> str:
    lines = text.split("\n")
    size = max(1, len(old.strip("\n").split("\n")))
    target = old.strip("\n")
    best, best_i = 0.0, 0
    for i in range(0, max(1, len(lines) - size + 1)):
        ratio = difflib.SequenceMatcher(None, "\n".join(lines[i:i + size]), target, autojunk=False).quick_ratio()
        if ratio > best:
            best, best_i = ratio, i
    if best < 0.5:
        return ""
    real = difflib.SequenceMatcher(None, "\n".join(lines[best_i:best_i + size]), target, autojunk=False).ratio()
    if real < 0.5:
        return ""
    return "\nThe most similar block in the file:\n" + numbered(lines[best_i:best_i + size], best_i + 1)


def str_replace(text: str, old: str, new: str) -> tuple[str, int, int, str]:
    """Replace the unique occurrence of old. Returns (new text, first line, last line of the new block, note)."""
    if old == "":
        raise EditError("old_str is empty. To add text use insert, to write a new file use create.")
    attempts = [(old, new, "")]
    stripped_old = _strip_prefixes(old)
    if stripped_old is not None:
        stripped_new = "\n".join(LINE_PREFIX.sub("", line, count=1) for line in new.split("\n"))
        attempts.append((stripped_old, stripped_new, "Line-number prefixes were removed from old_str and new_str. "))
    if "\r\n" in text:
        attempts += [(o.replace("\r\n", "\n").replace("\n", "\r\n"), n.replace("\r\n", "\n").replace("\n", "\r\n"), note)
                     for o, n, note in list(attempts)]
    for o, n, note in attempts:
        count = text.count(o)
        if count == 1:
            at = text.index(o)
            new_text = text[:at] + n + text[at + len(o):]
            first = line_of(new_text, at)
            return new_text, first, first + n.count("\n"), note
        if count > 1:
            where, start = [], 0
            while (at := text.find(o, start)) != -1:
                where.append(line_of(text, at))
                start = at + 1
            raise EditError(f"old_str occurs {count} times (starting at lines {', '.join(map(str, where))}). "
                            f"Include more surrounding lines to make it unique.")
    for o, n, note in attempts:
        loose = _loose_match(text, o, n)
        if loose is not None:
            new_text, first, last = loose
            return new_text, first, last, note + ("old_str matched only up to indentation/whitespace; "
                                                  "new_str was re-indented to the file's indentation. ")
    raise EditError("old_str was not found in the file. It must match exactly, including whitespace "
                    "and indentation; view the file to copy the exact text." + _closest(text, old))


def insert(text: str, insert_line, new: str) -> tuple[str, int, int]:
    lines = split_lines(text)
    if not isinstance(insert_line, int) or isinstance(insert_line, bool) or not 0 <= insert_line <= len(lines):
        raise EditError(f"insert_line must be an integer between 0 and {len(lines)} (0 = before the first line).")
    new_lines = new.split("\n")
    if new.endswith("\n"):
        new_lines = new_lines[:-1]
    out = lines[:insert_line] + new_lines + lines[insert_line:]
    trailing = "\n" if text.endswith("\n") or not text else ""
    return "\n".join(out) + trailing, insert_line + 1, insert_line + len(new_lines)
