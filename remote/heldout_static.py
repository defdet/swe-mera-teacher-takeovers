#!/usr/bin/env python3
"""Operator-driven, one-attempt Qwen heldout shard. See --help.

Image manifest: JSON object mapping each task name to {"tag": ..., "id": "sha256:..."}.
Dataset tasks must already be staged with exactly that tag in their Dockerfile FROM.
All paths must be under SWE_ROOT, the sole mount of remote/harbor.
"""
import argparse
import fcntl
import hashlib
import json
import os
from pathlib import Path
import re
import shutil
import socket
import subprocess
import sys
from urllib.parse import urlsplit
from urllib.request import urlopen

ROOT = Path(os.environ.get('SWE_ROOT', Path(__file__).resolve().parents[1])).resolve()
DOCKER = os.environ.get('DOCKER', 'docker')
NAME = re.compile(r'^[a-z0-9]+-[0-9]+$')
ID = re.compile(r'^sha256:[0-9a-f]{64}$')


def within(path):
    p = Path(path).resolve(strict=True)
    if not p.is_relative_to(ROOT):
        raise ValueError(f'{p} is outside SWE_ROOT {ROOT}')
    return p


def digest_tree(path):
    h = hashlib.sha256()
    for p in sorted(path.rglob('*')):
        # Harbor may create bytecode in the mounted harness. Source files remain pinned.
        if p.is_file() and p.suffix == '.pyc' and '__pycache__' in p.parts:
            continue
        if p.is_symlink():
            raise ValueError(f'symlink forbidden in frozen inputs: {p}')
        if p.is_file():
            name = p.relative_to(path).as_posix().encode()
            h.update(len(name).to_bytes(8, 'big')); h.update(name)
            h.update(p.stat().st_size.to_bytes(8, 'big'))
            with p.open('rb') as f:
                for chunk in iter(lambda: f.read(1024 * 1024), b''):
                    h.update(chunk)
    return h.hexdigest()


def write_json(path, data):
    temp = path.with_suffix('.tmp')
    with temp.open('x') as f:
        json.dump(data, f, indent=2); f.write('\n'); f.flush(); os.fsync(f.fileno())
    os.replace(temp, path)


def inspect_image(tag):
    return subprocess.check_output([DOCKER, 'image', 'inspect', '--format', '{{.Id}}', tag], text=True).strip()


def check_from(taskdir, tag):
    text = (taskdir / 'environment' / 'Dockerfile').read_text()
    lines = re.findall(r'(?im)^\s*FROM\s+(?:--platform=\S+\s+)?(\S+)(?:\s+AS\s+\S+)?\s*$', text)
    if lines != [tag]:
        raise ValueError(f'{taskdir}: expected one FROM referencing {tag!r}, got {lines!r}')


def init(a):
    dataset, harness = within(a.dataset), within(a.harness)
    taskfile, imagesfile = within(a.tasks), within(a.images)
    rd = Path(a.run_dir).resolve()
    if not rd.is_relative_to(ROOT) or rd.exists():
        raise ValueError('run directory must be a new path under SWE_ROOT')
    tasks = [x.strip() for x in taskfile.read_text().splitlines() if x.strip() and not x.lstrip().startswith('#')]
    if not tasks or len(set(tasks)) != len(tasks) or any(not NAME.fullmatch(t) for t in tasks):
        raise ValueError('task list must contain unique canonical task names, one per line')
    images = json.loads(imagesfile.read_text())
    if set(images) != set(tasks):
        raise ValueError('image manifest must match task list exactly')
    u = urlsplit(a.backend)
    if (u.scheme not in ('http', 'https') or not u.hostname or u.username or u.password
            or u.path not in ('', '/') or u.query or u.fragment or re.search(r'[,@=#\s]', a.backend)):
        raise ValueError('backend must be a credential-free HTTP(S) base URL')
    if not re.fullmatch(r'[A-Za-z0-9_.-]+', a.policy) or not a.model or not 1 <= a.proxy_port <= 65535:
        raise ValueError('invalid policy, model, or proxy port')
    for t in tasks:
        spec = images[t]
        if set(spec) != {'tag', 'id'} or not ID.fullmatch(spec['id']):
            raise ValueError(f'invalid image binding for {t}')
        check_from(dataset / t, spec['tag'])
        if inspect_image(spec['tag']) != spec['id']:
            raise ValueError(f'image identity mismatch: {t}')
    if not (harness / 'swemera_agents' / 'gated.py').is_file():
        raise ValueError('missing GatedAgent harness')
    # Check before copy as copytree would otherwise follow symlinks.
    digest_tree(dataset); digest_tree(harness)
    rd.mkdir(parents=True)
    (rd / 'dataset').mkdir()
    for t in tasks:
        shutil.copytree(dataset / t, rd / 'dataset' / t)
    shutil.copytree(harness, rd / 'harness', ignore=shutil.ignore_patterns('__pycache__', '*.pyc'))
    (rd / 'state').mkdir(); (rd / 'experiments').mkdir()
    config = {'tasks': tasks, 'images': images, 'backend': a.backend.rstrip('/'), 'model': a.model,
              'policy': a.policy, 'proxy_port': a.proxy_port,
              'task_hashes': {t: digest_tree(rd / 'dataset' / t) for t in tasks},
              'harness_hash': digest_tree(rd / 'harness')}
    write_json(rd / 'config.json', config)
    print(f'Initialized {rd}; inspect config.json, then run the shard.')


def validate_result(rd, task, policy, rc):
    """Conservatively classify one actual Harbor trial; preserve failures for review."""
    if rc:
        return {'status': 'unscored', 'reason': f'experiment exited {rc}', 'rc': rc}
    name = f'heldout-{policy}-{task}'
    candidates = []
    for meta_path in (rd / 'experiments').glob('*/meta.json'):
        meta = json.loads(meta_path.read_text())
        if meta.get('name') == name:
            candidates.append(meta_path.parent)
    if len(candidates) != 1:
        return {'status': 'unscored', 'reason': f'expected one experiment, found {len(candidates)}'}
    exp = candidates[0]
    # Job-level result.json is one directory above the trial results.
    results = list((exp / 'jobs').glob('*/*/result.json'))
    if len(results) != 1:
        return {'status': 'unscored', 'reason': f'expected one trial, found {len(results)}', 'experiment': str(exp)}
    trial_file = results[0]
    result = json.loads(trial_file.read_text())
    observed = (result.get('task_name') or '').split('/')[-1]
    if observed != task or result.get('exception_info') or (trial_file.parent / 'exception.txt').exists():
        return {'status': 'unscored', 'reason': 'task mismatch or trial exception', 'experiment': str(exp)}
    reward = ((result.get('verifier_result') or {}).get('rewards') or {}).get('reward')
    if type(reward) not in (int, float) or reward not in (0, 1):
        return {'status': 'unscored', 'reason': 'missing or invalid verifier reward', 'experiment': str(exp)}
    metadata = (result.get('agent_result') or {}).get('metadata') or {}
    reason = metadata.get('exit_reason')
    events = trial_file.parent / 'agent' / 'events.jsonl'
    if events.exists():
        for line in events.read_text(encoding='utf-8').splitlines():
            event = json.loads(line)
            if event.get('event') in {'llm_error', 'llm_real_timeout'}:
                return {'status': 'unscored', 'reason': f"agent event {event['event']}", 'experiment': str(exp)}
            if event.get('event') == 'end':
                reason = event.get('reason') or reason
    if not reason or reason in {'llm_real_timeout', 'llm_bad_request', 'llm_error', 'timeout'}:
        return {'status': 'unscored', 'reason': f'agent exit {reason!r}', 'experiment': str(exp)}
    return {'status': 'scored', 'reward': reward, 'exit_reason': reason, 'experiment': str(exp), 'rc': rc}


def check_proxy(port):
    name = f"llm-proxy-{os.environ['USER']}-{port}"
    if subprocess.run([DOCKER, 'inspect', name], stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL).returncode == 0:
        raise ValueError(f'proxy container already exists: {name}')
    with socket.socket() as s:
        s.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
        s.bind(('0.0.0.0', port))


def run(a):
    rd = within(a.run_dir)
    with (rd / 'worker.lock').open('a') as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        c = json.loads((rd / 'config.json').read_text())
        if digest_tree(rd / 'harness') != c['harness_hash']:
            raise ValueError('frozen harness changed')
        # A host-local advisory lock coordinates separate run directories for this port.
        port_lock_path = Path('/tmp') / f"heldout-static-{os.getuid()}-{c['proxy_port']}.lock"
        with port_lock_path.open('a') as port_lock:
            fcntl.flock(port_lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
            run_tasks(a, rd, c)


def check_backend(c):
    with urlopen(c['backend'] + '/v1/models', timeout=10) as response:
        models = json.load(response).get('data', [])
    matching = [m for m in models if m.get('id') == c['model']]
    if len(matching) != 1:
        raise ValueError(f"backend does not advertise exactly one model {c['model']!r}")
    limit = matching[0].get('max_model_len')
    if limit is not None and (type(limit) is not int or limit < 262144):
        raise ValueError(f'backend max_model_len is insufficient: {limit!r}')
    if limit is None:
        print('Warning: backend did not advertise max_model_len; operator must verify 262144 capacity.', flush=True)


def run_tasks(a, rd, c):
        for task in c['tasks']:
            claim = rd / 'state' / f'{task}.json'
            if claim.exists():
                record = json.loads(claim.read_text())
                if record.get('status') == 'scored':
                    continue
                if record.get('status') == 'unscored' and a.continue_unscored:
                    continue
                raise ValueError(f'{task} already claimed or failed; inspect {claim} and experiment artifacts; no automatic retry')
            taskdir = rd / 'dataset' / task
            if digest_tree(taskdir) != c['task_hashes'][task]:
                raise ValueError(f'frozen task changed: {task}')
            spec = c['images'][task]
            check_from(taskdir, spec['tag'])
            if inspect_image(spec['tag']) != spec['id']:
                raise ValueError(f'image identity changed: {task}')
            check_proxy(c['proxy_port'])
            check_backend(c)
            # Claim before spawning, preserving uncertainty across process/host failure.
            write_json(claim, {'task': task, 'status': 'claimed'})
            env = os.environ.copy()
            for key in ('PROXY_ARGS', 'RECORD_DIR', 'UPSTREAM_AUTH_FILE'):
                env.pop(key, None)
            env.update(SWE_ROOT=str(ROOT), HARNESS_DIR=str(rd / 'harness'),
                       PROXY_HOST='127.0.0.1', PROXY_ARGS='--no-ambiguous-retries',
                       EXPERIMENTS_DIR=str(rd / 'experiments'), N_ATTEMPTS='1', PYTHONDONTWRITEBYTECODE='1')
            cmd = ['bash', str(ROOT / 'remote/experiment.sh'), f"heldout-{c['policy']}-{task}",
                   c['backend'], str(c['proxy_port']), f"heldout-v1 {c['policy']} {task}",
                   '--path', str(rd / 'dataset'), '--include-task-name', task,
                   '--agent', 'swemera_agents.gated:GatedAgent', '--model', 'openai/' + c['model'],
                   '--ak', 'api_base={API_BASE}', '--ak', 'vclock=true', '--ak', 'time_budget_s=1800',
                   '--ak', 'vclock_real_timeout_s=5400', '--ak', 'temperature=1.0',
                   '--ak', 'top_p=0.95', '--ak', 'top_k=20', '--ak', 'preserve_thinking=true',
                   '--ak', 'reasoning_effort=xhigh', '--ak', 'strict_eval_transport=true', '--n-concurrent', '1',
                   '--agent-timeout-multiplier', '12']
            with (rd / 'state' / f'{task}.log').open('x') as log:
                rc = subprocess.call(cmd, env=env, stdout=log, stderr=subprocess.STDOUT)
            try:
                record = validate_result(rd, task, c['policy'], rc)
            except (OSError, ValueError, TypeError) as e:
                record = {'status': 'unscored', 'reason': f'result validation failed: {e}', 'rc': rc}
            record['task'] = task
            write_json(claim, record)
            if record['status'] != 'scored':
                raise ValueError(f'{task} unscored: {record["reason"]}; inspect and clean up, then use --continue-unscored; no retry')
            print(f'{task}: scored reward {record["reward"]}', flush=True)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    subs = p.add_subparsers(dest='action', required=True)
    i = subs.add_parser('init'); i.add_argument('--run-dir', required=True); i.add_argument('--dataset', required=True)
    i.add_argument('--tasks', required=True); i.add_argument('--images', required=True); i.add_argument('--harness', required=True)
    i.add_argument('--backend', required=True); i.add_argument('--model', required=True); i.add_argument('--policy', required=True)
    i.add_argument('--proxy-port', required=True, type=int)
    r = subs.add_parser('run'); r.add_argument('--run-dir', required=True)
    r.add_argument('--continue-unscored', action='store_true', help='after inspecting and cleaning up unscored attempts, continue with other tasks; never retry them')
    args = p.parse_args()
    try:
        {'init': init, 'run': run}[args.action](args)
    except (ValueError, OSError, subprocess.SubprocessError) as e:
        print(f'heldout-static: {e}', file=sys.stderr); return 1
    return 0


if __name__ == '__main__':
    sys.exit(main())
