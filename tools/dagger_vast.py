"""Bounded, exact-ID Vast lifecycle primitives; no credentials in artifacts.

Creation requires an all-in quote and a separately supervised watchdog. A lost create reply is an ambiguous operation requiring reconciliation
against the unique label; never automatically issue a second create.
"""
import json
import math
import os
from pathlib import Path
import argparse
import hashlib
import re
import subprocess
import sys
import time
import urllib.error
import urllib.request

API = 'https://console.vast.ai/api/v0'


class Ambiguous(RuntimeError):
    pass


def request(path, payload=None, method='GET', *, timeout=20):
    key = os.environ.get('VAST_AI_API_KEY') or os.environ.get('VAST_API_KEY')
    if not key:
        raise RuntimeError('Vast key not available in controller environment')
    req = urllib.request.Request(API + path, data=None if payload is None else json.dumps(payload).encode(),
                                 method=method, headers={'Authorization': 'Bearer ' + key,
                                                         'Content-Type': 'application/json'})
    for attempt in range(3 if method == 'GET' else 1):
        try:
            with urllib.request.urlopen(req, timeout=timeout) as response:
                return json.load(response)
        except urllib.error.HTTPError:
            raise
        except (urllib.error.URLError, TimeoutError, ConnectionError, json.JSONDecodeError) as exc:
            if method != 'GET':
                raise Ambiguous('mutation response lost; reconcile exact operation') from exc
            if attempt == 2:
                raise
            time.sleep(attempt + 1)


def deadline(quote, now=None):
    """Quote covers fixed transfer/startup, hourly compute AND storage, reserve.

    The independently measured usable window must fit before a rental is made.
    """
    now = time.time() if now is None else now
    budget = float(quote['budget_usd'])
    fixed = float(quote['fixed_usd'])
    reserve = float(quote['teardown_reserve_usd'])
    rate = float(quote['hourly_all_in_usd'])
    required = float(quote['minimum_useful_seconds'])
    if (not all(math.isfinite(x) for x in (budget, fixed, reserve, rate, required))
            or budget <= 0 or fixed < 0 or reserve <= 0 or rate <= 0 or required <= 0
            or not quote.get('quote_evidence') or not quote.get('transfer_evidence')):
        raise ValueError('incomplete quote or invalid budget')
    window = (budget - fixed - reserve) / rate * 3600
    if window < required:
        raise ValueError('useful smoke cannot fit the all-in budget')
    return now + window


def atomic_state(path, state):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix('.tmp')
    with tmp.open('w', encoding='utf-8') as f:
        json.dump(state, f, sort_keys=True)
        f.flush()
        os.fsync(f.fileno())
    os.replace(tmp, path)


def destroy_exact(instance_id, call=request):
    """Delete once, then verify by GET; unknown response is never success."""
    iid = int(instance_id)
    try:
        call('/instances/%d/' % iid, {}, 'DELETE')
    except Ambiguous:
        pass
    except urllib.error.HTTPError as exc:
        if exc.code != 404:
            raise
    try:
        state = call('/instances/%d/' % iid)
    except urllib.error.HTTPError as exc:
        if exc.code == 404:
            return True
        raise
    # API versions return an absent instance in different envelopes. Only an
    # explicit empty instances object is accepted; unknown schemas block.
    return isinstance(state, dict) and 'instances' in state and state['instances'] in (None, {}, [])


def reconcile_label(label, call=request):
    rows = call('/instances/').get('instances')
    if not isinstance(rows, list):
        raise Ambiguous('unexpected instance list')
    matches = [row for row in rows if row.get('label') == label]
    if len(matches) != 1:
        raise Ambiguous('create outcome unresolved: %d exact label matches' % len(matches))
    return int(matches[0]['id'])


def create(state_path, spec, call=request):
    path = Path(state_path)
    if path.exists():
        raise ValueError('existing lease intent must be reconciled, never recreated')
    label = spec['label']
    if not re.fullmatch(r'dagger-[a-z0-9-]{16,80}', label):
        raise ValueError('unique dagger label required')
    image = spec['image']
    if not re.fullmatch(r'nvcr\.io/nvidia/vllm@sha256:[0-9a-f]{64}', image):
        raise ValueError('pinned NVIDIA image digest required')
    heartbeat = path.with_name(path.name + '.heartbeat')
    if not spec.get('driver_verified') or not heartbeat.exists() or time.time() - heartbeat.stat().st_mtime > 30:
        raise ValueError('driver and live external watchdog heartbeat required')
    stop = deadline(spec['quote'])
    state = {'label': label, 'offer_id': int(spec['offer_id']), 'deadline': stop,
             'quote': spec['quote'], 'create_intent_at': time.time(), 'instance_id': None}
    atomic_state(path, state)
    body = {'client_id': 'me', 'image': image, 'disk': float(spec['disk_gb']),
            'runtype': 'ssh_direct', 'label': label}
    if not math.isfinite(body['disk']) or body['disk'] <= 0:
        raise ValueError('positive disk size required')
    try:
        response = call('/asks/%d/' % state['offer_id'], body, 'PUT')
        instance_id = response.get('new_contract')
        if not instance_id:
            raise Ambiguous('create returned no exact instance id')
    except Ambiguous:
        instance_id = reconcile_label(label, call)
    state['instance_id'] = int(instance_id)
    atomic_state(path, state)
    observed = call('/instances/%d/' % state['instance_id']).get('instances') or {}
    if float(observed.get('dph_total', float('inf'))) > float(spec['quote']['hourly_all_in_usd']):
        if not destroy_exact(state['instance_id'], call):
            raise Ambiguous('actual price too high and deletion not confirmed')
        raise ValueError('actual hourly price exceeds quote; instance destroyed')
    return state


def watchdog(state_path, call=request, poll_seconds=15):
    """Run on a separate supervised controller, not the rented machine."""
    path = Path(state_path)
    while True:
        heartbeat = path.with_name(path.name + '.heartbeat')
        atomic_state(heartbeat, {'time': time.time(), 'pid': os.getpid()})
        if not path.exists():
            time.sleep(poll_seconds)
            continue
        state = json.loads(path.read_text(encoding='utf-8'))
        if time.time() >= state['deadline']:
            break
        time.sleep(min(poll_seconds, max(0, state['deadline'] - time.time())))
    iid = state.get('instance_id') or reconcile_label(state['label'], call)
    # Separate watchdog output avoids clobbering a concurrent creator's state.
    result = path.with_name(path.name + '.watchdog')
    atomic_state(result, {'instance_id': iid, 'destroy_intent_at': time.time()})
    if not destroy_exact(iid, call):
        raise Ambiguous('deletion not confirmed; operator must reconcile instance and storage')
    atomic_state(result, {'instance_id': iid, 'instance_absent_at': time.time(),
                          'persistent_storage_verified_absent': False})


def transfer(manifest_path, host, port, remote_dir, timeout_seconds):
    """Upload an explicit hashed allowlist and independently verify every file."""
    if not re.fullmatch(r'[a-zA-Z0-9.:-]+', host) or not re.fullmatch(r'/[a-zA-Z0-9_./-]+', remote_dir):
        raise ValueError('unsafe SSH endpoint or destination')
    manifest = json.loads(Path(manifest_path).read_text(encoding='utf-8'))
    root = Path(manifest['root']).resolve()
    entries = manifest['files']
    if not entries:
        raise ValueError('empty upload manifest')
    start = time.monotonic()
    env = {k: v for k, v in os.environ.items() if 'KEY' not in k.upper() and 'TOKEN' not in k.upper() and 'SECRET' not in k.upper()}
    opts = ['-o', 'BatchMode=yes', '-o', 'ConnectTimeout=15', '-o', 'ServerAliveInterval=10', '-o', 'ServerAliveCountMax=3']
    for entry in entries:
        name = entry['path']
        if not re.fullmatch(r'[a-zA-Z0-9_./-]+', name) or '..' in Path(name).parts or name.startswith('/'):
            raise ValueError('unsafe manifest path')
        src = root / name
        if src.is_symlink() or not src.is_file() or root not in src.resolve().parents:
            raise ValueError('not a regular file within manifest root')
        lower_parts = [x.lower() for x in Path(name).parts]
        if any(x in ('.env', 'secrets', 'secret', 'id_rsa', 'id_ed25519') or x.endswith(('.pem', '.key')) for x in lower_parts):
            raise ValueError('sensitive filename in transfer manifest')
        with src.open('rb') as f:
            digest = hashlib.file_digest(f, 'sha256').hexdigest()
        if digest != entry['sha256']:
            raise ValueError('local hash mismatch')
        left = timeout_seconds - (time.monotonic() - start)
        if left <= 0:
            raise TimeoutError('upload deadline reached')
        parent = str(Path(remote_dir, name).parent).replace('\\', '/')
        subprocess.run(['ssh', *opts, '-p', str(port), 'root@' + host, 'mkdir -p ' + parent], check=True, timeout=left, env=env)
        left = timeout_seconds - (time.monotonic() - start)
        subprocess.run(['scp', '-O', *opts, '-P', str(port), str(src), 'root@' + host + ':' + remote_dir + '/' + name],
                       check=True, timeout=left, env=env)
        left = timeout_seconds - (time.monotonic() - start)
        output = subprocess.check_output(['ssh', *opts, '-p', str(port), 'root@' + host,
                                          'sha256sum ' + remote_dir + '/' + name], timeout=left, env=env, text=True)
        if output.split()[0] != digest:
            raise ValueError('remote hash mismatch')


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('command', choices=('create', 'watchdog', 'destroy', 'transfer'))
    p.add_argument('state')
    p.add_argument('--spec')
    p.add_argument('--host')
    p.add_argument('--port', type=int)
    p.add_argument('--remote-dir')
    p.add_argument('--timeout', type=float)
    args = p.parse_args()
    if args.command == 'create':
        print(json.dumps(create(args.state, json.loads(Path(args.spec).read_text(encoding='utf-8')))))
    elif args.command == 'watchdog':
        watchdog(args.state)
    elif args.command == 'destroy':
        state = json.loads(Path(args.state).read_text(encoding='utf-8'))
        iid = state.get('instance_id') or reconcile_label(state['label'])
        if not destroy_exact(iid):
            raise Ambiguous('deletion unconfirmed')
        print('instance absent; separately verify persistent storage')
    else:
        transfer(args.state, args.host, args.port, args.remote_dir, args.timeout)


if __name__ == '__main__':
    main()
