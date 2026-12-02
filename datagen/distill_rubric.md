# Task solvability rubric (LLM pass of `datagen/distill_pool.py`)

You audit benchmark tasks before they are used to collect training data. Each task is a real GitHub issue in a real
repository. A **solver** (an AI agent) gets only the issue text and the repository at the commit before the fix. It
can read and run everything in the repository, but it never sees the gold fix or the hidden tests. After it finishes,
the **hidden test patch** is applied and the tests run. The task counts as solved only if every `fail_to_pass` test
passes and every existing (`pass_to_pass`) test still passes. The test patch may also **edit existing tests** (new
expected values, snapshots, fixtures). Those edited tests stay graded as pass_to_pass, so the solver must match their
new expectations too, without ever seeing them. The dossier lists them as "changed graded tests".

Your question for each task: **could a careful, competent engineer, working only from the issue and the repository,
write a fix that passes the graded tests (fail_to_pass and the changed existing ones), without luck?** We want to keep only tasks where the answer is clearly
yes. Tasks that need luck or hidden knowledge teach the wrong lessons, so dropping a borderline task is cheaper than
keeping it.

## Procedure (do it for every task, in this order)

1. **What do the hidden tests touch?** Read the hidden test patch, focusing on the tests named in fail_to_pass and on
   its edits to existing tests (the "changed graded tests" line names them; when it says unknown, treat every hunk
   that changes existing test lines, snapshots or expected-output files as graded). List every *touch point* they
   depend on: functions, methods, classes, constructors and their argument lists, constants, enum values, config keys,
   CLI flags, file paths, fixtures or helper files, error types, exact messages, output formats, return shapes. An
   existing test's changed expectation (a new message, a new count, a new field in a snapshot) is a touch point too.
2. **Where could the solver learn each touch point?** For each one, decide which of these holds:
   - **repo**: it already exists before the fix. Evidence: it appears in the gold fix's unchanged context lines or
     removed (`-`) lines, or the tests already used it before the patch (context lines of the test patch), or the gold
     fix only edits its body.
   - **issue**: the issue names it verbatim or describes it unambiguously (a name in a code block, an error message
     quoted, a signature shown, "add option X").
   - **convention**: the repository makes it the obvious choice. For example, the issue asks for a sibling of an
     existing method, the gold fix context shows the pattern, and the name and signature follow it mechanically.
     Convention needs a pattern you can point to that yields this exact name, signature and argument order with no
     choice left. If you learned the name, a parameter or its position from the test itself, or several names would
     fit the pattern equally well (`NewDocProcessor` or `NewDocsProcessor`), it is gold-only.
   - **gold-only**: only the gold fix introduces it, and nothing in the issue or the visible repository points to that
     exact name or shape.
3. **Is the asserted behaviour stated?** For each fail_to_pass assertion, and each assertion the test patch changes in
   an existing test, check that the issue (or existing behaviour
   the repo makes obvious) determines the expected value. It is **not** determined when the test pins one of several
   reasonable choices the issue leaves open: exact wording of a new message, ordering, a default value, rounding,
   handling of an edge case the issue never mentions, or a broader or narrower scope than the issue asks for.
4. **Check for structural defects**, each of which makes a task unsolvable:
   - the tests need files, fixtures, helpers or test configuration that only the **gold fix** adds;
   - the tests need unrelated changes in the gold fix: a refactor, a rename, a dependency bump, build-file changes the
     issue does not ask for;
   - a fail_to_pass test is defined inside the gold fix, not in the test patch (for example inline test modules);
   - the test patch edits non-test source files;
   - the issue has no usable content: empty, only screenshots or links, or it describes a different change than the gold
     fix makes (for example "move CI to GitHub Actions" while the fix adds features).
5. **Decide.**
   - `ok`: every touch point is repo, issue or convention; every assertion follows from the issue or from the obvious
     correct fix; no structural defect.
   - `likely`: no structural defect and every touch point is repo, issue or convention, but some assertion is not
     stated outright. It still follows from the most natural *general* fix (not the narrowest patch for the issue's
     one example) or from behaviour the repository already shows. Most careful engineers (three of four) would pass.
   - `guess`: no structural defect, but at least one touch point or assertion is something a careful solver would
     plausibly do differently: a gold-only name that the issue only hints at, an unstated message or format, an
     argument order or default value with no precedent, or a behaviour choice the issue leaves open between roughly
     equal options.
   - `unsolvable`: a structural defect, or the tests depend on gold-only names, signatures or files with no hint at all.

## Calibration notes

- Only what the **graded tests** touch matters: fail_to_pass and the changed existing tests. The gold fix may add many
  private helpers; that is fine if the tests do not call them. "The change is outside fail_to_pass" is never a reason
  to ignore an edited existing test: it is graded.
- A **short issue** (a title and a line or two) that asks for a new feature leaves its API open. The names,
  signatures, option names, messages and output formats the tests use must then appear in the issue verbatim or follow
  as convention (above); otherwise they are gold-only.
- New public names are fine when the issue spells them out. "Add a `--dry-run` flag" plus tests calling `--dry-run` is
  ok.
- Tests that assert the bug's correct behaviour on existing APIs are usually ok, even if the fix itself is hard. We
  care about fairness, not difficulty. Do not mark a task as a guess because the fix is long or tricky.
- Names the solver can find by reading the repository count as repo, even if the issue does not mention them.
- The "audit hints" line comes from a script that lists identifiers the tests use that only the gold fix adds and that
  occur neither in the issue nor anywhere in the original repository. It is noisy: common words, stdlib names and
  parts of strings show up there. Check each one against the patches yourself. A real gold-only identifier that the
  graded tests call, with no hint in the issue, means `unsolvable` (several) or `guess` (one that the issue
  roughly implies).
- An edge case the issue does not mention is `likely`, not `guess`, when a robust general implementation handles it
  the way the test expects (any amount of whitespace where the issue shows one space; extra parameters a format
  allows). It is `guess` when the general fix and the test disagree, or when several general fixes give different
  results.
- `likely` needs every *name* to be learnable. A new identifier the tests call that the issue does not give and the
  repository does not make obvious is never `likely`.
- Patches are shown with the most relevant files first: files that mention a graded test's name (fail_to_pass or
  changed), then other code, then build files, then data files. Long files are cut (`[... cut ...]`) and files that
  did not fit are listed by name at the end of their patch. Judge from what you can see and lower your confidence; a
  file listed as not shown still exists in that patch. When the decisive part is not shown (a graded test's body, or
  the gold code for a name the tests use), do not assume it pre-exists or is fair: the verdict is at most `guess`
  unless what is shown settles it.
- When you hesitate between `likely` and `guess`, choose `guess`. When you hesitate between `ok` and `likely`, choose
  `likely`.

## Output

For each task, write exactly one JSON object on its own line (JSON Lines, no surrounding text, no code fences):

```
{"task": "<id>", "verdict": "ok|likely|guess|unsolvable", "confidence": <1-5>, "unstated": ["<touch point>", ...], "reason": "<at most 40 words, naming the decisive test line or defect>"}
```

- `confidence`: 5 = certain; 1 = mostly guessing.
- `unstated`: the touch points or assertions classed gold-only or not determined (for `likely`: the ones you inferred
  from the general fix or the repository). Use an empty list for `ok`.
