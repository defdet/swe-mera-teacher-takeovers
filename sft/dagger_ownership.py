"""Prove Harbor Docker ownership from correlated main-container bind mounts.

Harbor's Compose config paths are temporary files, not job paths. A main's
three actual /logs binds establish its exact trial; only then may its Compose
project be used to associate mountless sidecars. Never infer ownership from a
name or label substring alone.
"""
import json
from pathlib import Path
import subprocess
import time


class OwnershipError(ValueError):
    pass


def inventory():
    fmt = '{{.Id}}\t{{json .Config.Labels}}\t{{json .Mounts}}\t{{.State.Pid}}\t{{json .State.Running}}'
    for attempt in range(3):
        ids = subprocess.run(['docker', 'ps', '-aq', '--filter', 'label=com.docker.compose.project'],
                             stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True, check=True, timeout=20).stdout.split()
        if not ids:
            return []
        try:
            text = subprocess.run(['docker', 'inspect', '--format', fmt, *ids], stdout=subprocess.PIPE,
                                  stderr=subprocess.PIPE, text=True, check=True, timeout=30).stdout
            break
        except subprocess.CalledProcessError:
            if attempt == 2:
                raise
            # A foreign or completed container may vanish after ps. Re-read the
            # inventory; never silently omit an unresolved inspect error.
            time.sleep(.2)
    rows = []
    for line in text.splitlines():
        parts = line.split('\t')
        if len(parts) != 5:
            raise OwnershipError('malformed Docker ownership inventory')
        cid, labels, mounts, pid, running = parts
        rows.append({'id': cid, 'labels': json.loads(labels) or {}, 'mounts': json.loads(mounts) or [],
                     'pid': int(pid), 'running': json.loads(running)})
    if len(rows) != len(ids):
        raise OwnershipError('incomplete Docker ownership inventory')
    return rows


def main_proof(row, experiments, kind, active=None):
    labels = row.get('labels') or {}
    if labels.get('com.docker.compose.service') != 'main':
        return None
    project = labels.get('com.docker.compose.project')
    if not isinstance(project, str) or not project:
        return None
    binds = {}
    for mount in row.get('mounts') or []:
        dest = mount.get('Destination')
        if dest not in ('/logs/agent', '/logs/artifacts', '/logs/verifier'):
            continue
        if dest in binds or mount.get('Type') != 'bind' or not str(mount.get('Source', '')).startswith('/'):
            raise OwnershipError('duplicate or invalid Harbor log bind')
        binds[dest] = Path(mount['Source']).resolve()
    if set(binds) != {'/logs/agent', '/logs/artifacts', '/logs/verifier'}:
        return None
    trial = binds['/logs/agent'].parent
    root = Path(experiments).resolve()
    if root not in trial.parents:
        return None
    if (binds['/logs/agent'].name != 'agent' or binds['/logs/verifier'] != trial / 'verifier'
            or binds['/logs/artifacts'] != trial / 'artifacts/logs/artifacts'):
        raise OwnershipError('Harbor log binds do not share one trial')
    parts = trial.relative_to(root).parts
    if len(parts) != 4 or parts[1] != 'jobs' or not all(parts):
        return None
    experiment, _, job, trial_name = parts
    if '__' not in trial_name or project != trial_name.lower() + '__env':
        raise OwnershipError('Compose project does not match bound Harbor trial')
    sid, mode = None, None
    if kind == 'dagger':
        hits = [s for s in (active or ()) if experiment.endswith('-dagger-' + s)]
        if len(hits) != 1:
            return None
        sid = hits[0]
    elif kind == 'storage':
        matches = [m for m in ('oracle', 'nop') if experiment.endswith('-storage-' + m)]
        if len(matches) != 1:
            return None
        mode = matches[0]
    else:
        raise ValueError('unknown ownership kind')
    return {'project': project, 'trial_path': str(trial), 'main_id': row['id'],
            'sample_id': sid, 'mode': mode, 'task': trial_name.split('__', 1)[0], 'job': job}


def projects(rows, experiments, kind, active=None, known=None):
    known = dict(known or {})
    grouped = {}
    for row in rows:
        project = (row.get('labels') or {}).get('com.docker.compose.project')
        if project:
            grouped.setdefault(project, []).append(row)
    result = dict(known)
    for project, members in grouped.items():
        mains = [r for r in members if (r.get('labels') or {}).get('com.docker.compose.service') == 'main']
        proofs = [p for p in (main_proof(r, experiments, kind, active) for r in mains) if p is not None]
        if proofs and len(mains) != 1:
            raise OwnershipError('ambiguous Compose project has multiple main containers')
        if project in known and mains:
            if len(mains) != 1 or not proofs or proofs[0] != known[project]:
                raise OwnershipError('persisted Compose ownership conflicts with current main')
        if proofs:
            result[project] = proofs[0]
    return result
