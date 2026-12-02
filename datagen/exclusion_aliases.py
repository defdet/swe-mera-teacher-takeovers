"""One REST lookup per repository of the public-49 exclusion list: a repository that was renamed or transferred since the
public tasks were made is reachable under its new name (GitHub redirects the old one), and the miner would see the new
name for a candidate PR.  Prints a JSON object {"listed name": "current full_name"} for the repositories whose current
name differs (case-insensitively) from the listed one, plus the ones that no longer resolve.  Read-only; the token stays in
ghapi.  Run in the datagen container:

    docker run --rm -v $W:$W -w $W/datagen -v $W/secrets/github_token:/run/secrets/github_token:ro swemera/datagen:1 \\
        python exclusion_aliases.py [--exclusion-file ../configs/swemera-exclusion.json] [--token-file /run/secrets/github_token]
"""
from __future__ import annotations

import argparse
import json
import os
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import ghapi  # noqa: E402


def lookup(gh, repo: str) -> dict:
    """-> {"full_name", "id"} of the repository now behind `repo`, or {"error": ...}."""
    try:
        r = gh.rest_get("/repos/" + repo)
        j = r.json()
        return {"full_name": j.get("full_name"), "id": j.get("id")}
    except ghapi.NotFound:
        return {"error": "not found (deleted, private or renamed away)"}
    except ghapi.GitHubError as e:
        return {"error": f"HTTP {e.status}"}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--exclusion-file", default=os.path.normpath(os.path.join(HERE, "..", "configs", "swemera-exclusion.json")))
    ap.add_argument("--token-file", default="/run/secrets/github_token")
    a = ap.parse_args()
    data = json.load(open(a.exclusion_file, encoding="utf-8"))
    repos = sorted({r for r in data.get("public49_repos", [])} | {t["repo"] for t in data.get("public49", [])})
    gh = ghapi.GitHub(a.token_file)
    aliases, unresolved = {}, {}
    for repo in repos:
        got = lookup(gh, repo)
        if "error" in got:
            unresolved[repo] = got["error"]
        elif got["full_name"] and got["full_name"].lower() != repo.lower():
            aliases[repo] = got["full_name"]
    print(json.dumps({"checked": len(repos), "aliases": aliases, "unresolved": unresolved}, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
