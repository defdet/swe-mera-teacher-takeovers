"""Unit tests of sft/ds_identity.py (matcher) and sft/ds_exclusion_check.py on a tiny hand-written world (a temp workdir with the
three config files; no registry content is read by the matcher). Run: python sft/tests/test_ds_identity.py"""
import json
import pathlib
import sys
import tempfile

HERE = pathlib.Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent))
import ds_identity as di  # noqa: E402


def ok(name, repo_id, root=None, fork=False, root_name=None):
    return {"status": "ok", "id": repo_id, "full_name": name, "fork": fork, "root_id": root or repo_id, "root_full_name": root_name or name}


def make_world(tmp: pathlib.Path):
    (tmp / "configs").mkdir()
    (tmp / "configs/swemera-exclusion.json").write_text(json.dumps({
        "public49": [{"task": "go-001", "repo": "spf13/cast", "pr": 273, "instance_id": "spf13__cast-273"}],
        "public49_repos": ["gin-gonic/gin"], "public49_repo_aliases": {"wesm/msgvault": "kenn-io/msgvault"},
        "dockerhub_extra_tags": [{"hub_tag": "dundee-gdu-558", "pr": 558, "owner_repo_slug": "dundee-gdu"}],
        "hf": {"full": ["cyclotruc__gitingest-94", "cyclotruc__gitingest-115"], "dev": [], "lite": [], "multilang": []},
        "hf_repos": {"full": ["cyclotruc/gitingest"], "dev": [], "lite": [], "multilang": []}}))
    (tmp / "configs/heldout-v1.json").write_text(json.dumps({
        "tasks": [{"task_id": "go-00001", "repo": "heldout/repo", "instance_id": "heldout__repo-5"}],
        "alternates": {"go": [{"task_id": "go-00002", "repo": "alt/repo", "instance_id": "alt__repo-6"}]}}))
    idmap = {"repos": {
        "cyclotruc/gitingest": ok("coderamp-labs/gitingest", 100),            # renamed: the old name redirects
        "coderamp-labs/gitingest": ok("coderamp-labs/gitingest", 100),
        "spf13/cast": ok("spf13/cast", 7),
        "gin-gonic/gin": ok("gin-gonic/gin", 8),
        "someone/gin": ok("someone/gin", 9, root=8, fork=True, root_name="gin-gonic/gin"),   # a fork of an excluded repo
        "dundee/gdu": ok("dundee/gdu", 11),
        # a DETACHED fork: GitHub's fork flag is false, only the history (root commit) is shared
        "madzak/python-json-logger": {**ok("madzak/python-json-logger", 21), "root_commit": "c0ffee"},
        "nhairs/python-json-logger": {**ok("nhairs/python-json-logger", 22), "root_commit": "c0ffee"},
        "x/unrelated-same-name": ok("x/unrelated-same-name", 50),
        "heldout/repo": ok("heldout/repo", 31), "alt/repo": ok("alt/repo", 32), "other/thing": ok("other/thing", 40)}}
    (tmp / "ident.json").write_text(json.dumps(idmap))
    return di.IdentityMap(idmap)


def kinds(index, repo, pr):
    return {h["kind"] for h in index.match(repo, pr)}


def main():
    with tempfile.TemporaryDirectory() as d:
        tmp = pathlib.Path(d)
        ident = make_world(tmp)
        ix = di.ExclusionIndex(tmp, ident)
        # the leak this module exists for: renamed repo, same PR as an HF instance
        assert "instance_canonical" in kinds(ix, "coderamp-labs/gitingest", 94), ix.match("coderamp-labs/gitingest", 94)
        assert "instance_canonical" in kinds(ix, "coderamp-labs/gitingest", 115)
        assert "instance_id" in kinds(ix, "cyclotruc/gitingest", 94)
        assert "repo_canonical" in kinds(ix, "coderamp-labs/gitingest", 1)  # hf_repos is repo-level, as in datagen's mining prefilter
        # public 49: instance and repo level, alias, fork of an excluded repo
        assert "instance_id" in kinds(ix, "spf13/cast", 273)
        assert "repo_id" in kinds(ix, "gin-gonic/gin", 1)
        assert "repo_forkroot" in kinds(ix, "someone/gin", 1)
        assert "repo_id" in kinds(ix, "kenn-io/msgvault", 1) and "repo_id" in kinds(ix, "wesm/msgvault", 1)
        # docker hub slug: with and without a GitHub identity
        assert "instance_dockerhub_slug" in kinds(ix, "dundee/gdu", 558)
        assert "instance_canonical" in kinds(ix, "dundee/gdu", 558)
        assert "instance_name_only" in kinds(ix, "unresolvable/cast", 273)  # owner-insensitive fallback
        # heldout-v1 tasks and alternates are repo-level
        assert "repo_id" in kinds(ix, "heldout/repo", 99) and "repo_id" in kinds(ix, "alt/repo", 99)
        # clean
        assert not ix.match("other/thing", 94) and not ix.match("spf13/other", 5)
        # split keys: fork network root; unforked repos keep their own name
        assert ident.split_key("nhairs/python-json-logger") == ident.split_key("madzak/python-json-logger") == "madzak/python-json-logger"
        assert ident.split_key("x/unrelated-same-name") == "x/unrelated-same-name"
        assert ident.split_key("Other/Thing") == "other/thing" and ident.split_key("unknown/x") == "unknown/x"
        assert ident.unresolved(["unknown/x", "other/thing"]) == ["unknown/x"]
        # the independent checker agrees on the same world
        import ds_exclusion_check as chk
        w = chk.World(tmp, tmp / "ident.json")
        for repo, pr, expect in [("coderamp-labs/gitingest", 94, True), ("coderamp-labs/gitingest", 115, True), ("spf13/cast", 273, True),
                                 ("someone/gin", 1, True), ("dundee/gdu", 558, True), ("unresolvable/cast", 273, True),
                                 ("other/thing", 94, False), ("spf13/other", 5, False)]:
            assert bool(w.hits(repo, pr)) == expect and bool(ix.match(repo, pr)) == expect, (repo, pr)
        assert w.network("nhairs/python-json-logger") == w.network("madzak/python-json-logger")
        assert di.hf_instance_repo("cyclotruc__gitingest-94") == ("cyclotruc/gitingest", 94)
        assert di.hf_instance_repo("a__b-c-12") == ("a/b-c", 12)
    print("ok")


if __name__ == "__main__":
    main()
