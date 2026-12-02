"""Read-only GitHub client (GraphQL + REST GET) with shared rate-limit handling.

Rules enforced here (see CLAUDE.md / datagen/README.md):
- The token is read from a file and only ever placed in the Authorization header. It is never logged,
  printed or put in exception text.
- Read-only: GraphQL documents containing a `mutation` are refused, REST has GET only.
- Rate limits: every response updates a per-resource budget (X-RateLimit-* headers); when the remaining
  budget drops below a reserve the client sleeps until the reset time. 403/429 with Retry-After or a
  secondary-limit message pause *all* threads (exponential back-off). 5xx and network errors are retried.
"""
from __future__ import annotations

import logging
import re
import threading
import time
from typing import Any, Dict, List, Optional

import requests

log = logging.getLogger("ghapi")

API = "https://api.github.com"
DIFF_ACCEPT = "application/vnd.github.v3.diff"
JSON_ACCEPT = "application/vnd.github+json"


class GitHubError(Exception):
    """Request failed. `status` is the HTTP status when there was a response, `transient` hints at a retry."""

    def __init__(self, msg: str, status: Optional[int] = None, transient: bool = False, errors: Any = None):
        super().__init__(msg)
        self.status = status
        self.transient = transient
        self.errors = errors


class NotFound(GitHubError):
    pass


_MUTATION_RE = re.compile(r"\bmutation\b", re.I)


def assert_read_only(query: str) -> None:
    """Refuse anything that is not a plain GraphQL query (the token has broad write scopes)."""
    stripped = "\n".join(line.split("#", 1)[0] for line in query.splitlines()).strip()
    if _MUTATION_RE.search(stripped) or re.search(r"\bsubscription\b", stripped, re.I):
        raise ValueError("refusing non-query GraphQL document (datagen is read-only)")
    if not (stripped.startswith("query") or stripped.startswith("{")):
        raise ValueError("GraphQL document must start with `query` or `{`")


class RateGate:
    """Shared by all threads. Tracks the remaining budget per resource and a global pause.

    A resource can have several live windows at once: GitHub answers some GraphQL requests (seen with issue searches,
    2026-10-31) from a counter with its own reset time, 25 s later than the rest, and a lower `used`. Every window
    (resource + reset epoch) is tracked separately, so one's numbers never overwrite another's, and the gate waits
    when ANY live window of the resource is nearly empty."""

    def __init__(self, reserve: Optional[Dict[str, int]] = None):
        self.lock = threading.Lock()
        self.reserve = {"graphql": 300, "core": 300}
        if reserve:
            self.reserve.update(reserve)
        self.windows: Dict[str, Dict[int, tuple]] = {}  # resource -> {reset_epoch: (remaining, limit)}
        self.pause_until = 0.0
        self.pause_steps = 0
        self.calls: Dict[str, int] = {}
        self.cost: Dict[str, int] = {}
        self.slept = 0.0

    def wait(self, resource: str) -> None:
        while True:
            with self.lock:
                now = time.time()
                delay = max(0.0, self.pause_until - now)
                for rst, (rem, _lim) in self.windows.get(resource, {}).items():
                    if rem <= self.reserve.get(resource, 100) and rst > now:
                        delay = max(delay, rst - now + 2.0)
            if delay <= 0:
                return
            chunk = min(delay, 60.0)
            log.warning("rate gate: sleeping %.0fs (%s)", chunk, resource)
            with self.lock:
                self.slept += chunk
            time.sleep(chunk)

    def update(self, resource: str, remaining: Optional[str], reset: Optional[str], limit: Optional[str]) -> None:
        if remaining is None or reset is None:
            return
        try:
            rem, rst = int(remaining), float(reset)
        except ValueError:
            return
        with self.lock:
            self.calls[resource] = self.calls.get(resource, 0) + 1
            wins = self.windows.setdefault(resource, {})
            now = time.time()
            for k in [k for k in wins if k < now - 5]:
                del wins[k]  # expired
            key = int(rst)
            old = wins.get(key)
            # responses can arrive out of order: keep the smaller remaining within one window
            if old and old[0] < rem:
                rem = old[0]
            wins[key] = (rem, int(limit) if limit else 0)

    def remaining_min(self, resource: str) -> Optional[int]:
        """Least remaining budget over the live windows of `resource` (None: nothing known yet / all expired)."""
        with self.lock:
            now = time.time()
            vals = [rem for rst, (rem, _lim) in self.windows.get(resource, {}).items() if rst > now]
        return min(vals) if vals else None

    def pause(self, seconds: float) -> None:
        with self.lock:
            self.pause_until = max(self.pause_until, time.time() + seconds)

    def snapshot(self) -> Dict[str, Any]:
        """Per resource the live window with the least budget left (`windows` = how many live windows were seen)."""
        with self.lock:
            out = {}
            for r, wins in self.windows.items():
                if not wins:
                    continue
                rst, (rem, lim) = min(wins.items(), key=lambda kv: kv[1][0])
                out[r] = {"remaining": rem, "reset_in_s": max(0, int(rst - time.time())), "limit": lim,
                          "calls": self.calls.get(r, 0), "windows": len(wins)}
            return out


class AdaptiveLimiter:
    """Bounds in-flight GraphQL requests. GitHub answers `403 Retry-After: 60` (secondary limit, CPU time) when
    heavy queries pile up, so the limit drops by one on every such answer (min 1) and creeps back up after 60
    clean responses (max `maximum`)."""

    def __init__(self, initial: int, maximum: int):
        self.cv = threading.Condition()
        self.maximum = max(1, maximum)
        self.limit = max(1, min(initial, self.maximum))
        self.active = 0
        self.ok = 0

    def __enter__(self):
        with self.cv:
            while self.active >= self.limit:
                self.cv.wait()
            self.active += 1
        return self

    def __exit__(self, *exc):
        with self.cv:
            self.active -= 1
            self.cv.notify_all()

    def penalize(self) -> None:
        with self.cv:
            self.limit = max(1, self.limit - 1)
            self.ok = 0
            log.warning("graphql concurrency -> %d", self.limit)

    def success(self) -> None:
        with self.cv:
            self.ok += 1
            if self.ok >= 60 and self.limit < self.maximum:
                self.limit += 1
                self.ok = 0
                log.info("graphql concurrency -> %d", self.limit)
                self.cv.notify_all()


class GitHub:
    def __init__(self, token_file: str, gate: Optional[RateGate] = None, timeout: float = 90.0, max_retries: int = 6,
                 graphql_concurrency: int = 3, graphql_start: int = 2):
        with open(token_file) as f:
            token = f.read().strip()
        if not token:
            raise ValueError("empty token file")
        self._headers = {"Authorization": f"Bearer {token}", "User-Agent": "swemera-datagen/1 (read-only)"}
        self.gate = gate or RateGate()
        self.timeout = timeout
        self.max_retries = max_retries
        self._tls = threading.local()
        # GitHub's secondary limit on GraphQL CPU time answers `403 Retry-After: 60` when many heavy queries run at
        # once (seen 2026-10-31 with 8 workers + 13 search threads: a pause every ~75 s). Bound the in-flight queries.
        self._gql_sem = AdaptiveLimiter(graphql_start, graphql_concurrency)
        self._timing: Dict[str, List[float]] = {}  # kind -> [n, total_s, max_s, n_403]
        self._timing_lock = threading.Lock()

    def _record(self, kind: str, dt: float, sc: int) -> None:
        with self._timing_lock:
            t = self._timing.setdefault(kind, [0, 0.0, 0.0, 0])
            t[0] += 1
            t[1] += dt
            t[2] = max(t[2], dt)
            t[3] += sc in (403, 429)

    def timing_snapshot(self) -> dict:
        with self._timing_lock:
            return {k: {"n": int(t[0]), "avg_s": round(t[1] / max(1, t[0]), 2), "max_s": round(t[2], 1), "n403": int(t[3])}
                    for k, t in self._timing.items()}

    # -- plumbing ---------------------------------------------------------------------------------
    def _session(self) -> requests.Session:
        s = getattr(self._tls, "s", None)
        if s is None:
            s = requests.Session()
            s.headers.update(self._headers)
            self._tls.s = s
        return s

    def _note(self, resource: str, r: requests.Response) -> None:
        h = r.headers
        self.gate.update(h.get("x-ratelimit-resource") or resource, h.get("x-ratelimit-remaining"),
                         h.get("x-ratelimit-reset"), h.get("x-ratelimit-limit"))

    def _request(self, method: str, url: str, resource: str, retries: Optional[int] = None, **kw) -> requests.Response:
        assert method in ("GET", "POST")
        if method == "POST":
            assert url == API + "/graphql"  # POST is only used for GraphQL queries
        max_retries = self.max_retries if retries is None else retries
        attempt = 0
        secondary = 0
        while True:
            self.gate.wait(resource)
            try:
                if resource == "graphql":
                    with self._gql_sem:
                        t0 = time.time()
                        r = self._session().request(method, url, timeout=self.timeout, **kw)
                        self._record(getattr(self._tls, "kind", "gql"), time.time() - t0, r.status_code)
                else:
                    t0 = time.time()
                    r = self._session().request(method, url, timeout=self.timeout, **kw)
                    self._record("rest", time.time() - t0, r.status_code)
            except (requests.ConnectionError, requests.Timeout, requests.exceptions.ChunkedEncodingError) as e:
                attempt += 1
                log.warning("network error %s on %s (retry %d/%d)", type(e).__name__, resource, attempt, max_retries)
                if attempt > max_retries:
                    raise GitHubError(f"network error: {type(e).__name__}", transient=True)
                time.sleep(min(60, 2 ** attempt) + 0.1 * attempt)
                continue
            self._note(resource, r)
            sc = r.status_code
            if resource == "graphql" and sc == 200:
                self._gql_sem.success()
            if sc in (500, 502, 503, 504):
                attempt += 1
                log.warning("HTTP %s on %s (retry %d/%d)", sc, resource, attempt, max_retries)
                if attempt > max_retries:
                    raise GitHubError(f"HTTP {sc}", status=sc, transient=True)
                time.sleep(min(60, 2 ** attempt))
                continue
            if sc in (403, 429):
                body = r.text[:600].lower()
                retry_after = r.headers.get("retry-after")
                remaining = r.headers.get("x-ratelimit-remaining")
                reset = r.headers.get("x-ratelimit-reset")
                if retry_after and retry_after.isdigit():
                    wait = int(retry_after) + 2
                    log.warning("HTTP %s Retry-After %ss (%s): %s", sc, retry_after, resource, r.text[:200].replace("\n", " "))
                    if resource == "graphql":
                        self._gql_sem.penalize()
                    self.gate.pause(wait)
                    continue
                if remaining == "0" and reset:
                    wait = max(1.0, float(reset) - time.time()) + 2
                    log.warning("rate limit exhausted (%s): waiting %.0fs", resource, wait)
                    self.gate.pause(wait)
                    continue
                if "secondary" in body or "abuse" in body or "rate limit" in body:
                    secondary += 1
                    wait = min(900, 60 * 2 ** (secondary - 1))
                    log.warning("secondary rate limit (%s): pausing all threads %ss", resource, wait)
                    self.gate.pause(wait)
                    if secondary > 8:
                        raise GitHubError("secondary rate limit persists", status=sc)
                    continue
                return r  # genuine 403 (blocked repo etc.): caller decides
            return r

    # -- GraphQL ----------------------------------------------------------------------------------
    def graphql(self, query: str, variables: Optional[dict] = None, *, retries: Optional[int] = None,
                allow_partial: bool = False) -> dict:
        """Run a read-only query. Returns the decoded JSON ({data, errors?}).

        Raises NotFound when the top-level repository does not exist, GitHubError on other failures.
        With allow_partial=True, field-level errors (NOT_FOUND on an alias) are returned in `errors`
        instead of raising."""
        assert_read_only(query)
        self._tls.kind = (("lsearch" if "type: ISSUE" in query else "search") if "search(" in query
                          else "scan" if "issues(states" in query else "details" if "issue(number" in query else "gql")
        payload = {"query": query, "variables": variables or {}}
        attempt = 0
        max_retries = self.max_retries if retries is None else retries
        while True:
            r = self._request("POST", API + "/graphql", "graphql", retries=retries, json=payload)
            if r.status_code != 200:
                raise GitHubError(f"GraphQL HTTP {r.status_code}", status=r.status_code,
                                  transient=r.status_code >= 500)
            data = r.json()
            errors = data.get("errors")
            if not errors:
                return data
            types = {e.get("type") for e in errors}
            msgs = " | ".join(str(e.get("message", ""))[:160] for e in errors[:3])
            if "RATE_LIMITED" in types:
                self.gate.pause(60)
                attempt += 1
                if attempt > max_retries + 2:
                    raise GitHubError("GraphQL rate limited: " + msgs, errors=errors)
                continue
            if "RESOURCE_LIMITS_EXCEEDED" in types:
                # the query itself is too heavy for GitHub's time/node budget: retrying the same query cannot
                # help (seen 2026-10-31: 100 repos x languages(first:25) in one search page). The caller must
                # shrink its page / batch size.
                raise GitHubError("GraphQL resource limits exceeded: " + msgs, transient=True, errors=errors)
            only_not_found = types <= {"NOT_FOUND"}
            if data.get("data") is not None and (allow_partial and only_not_found):
                return data
            if only_not_found:
                raise NotFound("GraphQL NOT_FOUND: " + msgs, errors=errors)
            transient = any(("went wrong" in str(e.get("message", "")).lower() or "timeout" in str(e.get("message", "")).lower()
                             or e.get("type") in ("RESOURCE_LIMITS_EXCEEDED", "INTERNAL")) for e in errors)
            if transient and attempt < max_retries:
                attempt += 1
                log.warning("GraphQL transient error (retry %d/%d): %s", attempt, max_retries, msgs)
                time.sleep(min(60, 2 ** attempt))
                continue
            raise GitHubError("GraphQL error: " + msgs, transient=transient, errors=errors)

    # -- REST (GET only) --------------------------------------------------------------------------
    def rest_get(self, path: str, accept: str = JSON_ACCEPT, params: Optional[dict] = None,
                 retries: Optional[int] = None) -> requests.Response:
        assert path.startswith("/")
        return self._request("GET", API + path, "core", retries=retries, params=params, headers={"Accept": accept})
