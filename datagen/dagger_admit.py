"""Resumable new-task admission stages; reuses the established audit and judge.

Run in CPU Docker. Gold/test material is used for curation only. This never
collects a solver trace, trains a model, or admits a task without a Luna verdict.
"""
import argparse
import concurrent.futures
import datetime
import hashlib
import json
import os
import pathlib
import queue
import sys
import time


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument('stage', choices=('audit', 'judge', 'decide', 'review-queue', 'status'))
    ap.add_argument('--workdir', type=pathlib.Path, required=True)
    ap.add_argument('--run', type=pathlib.Path, required=True)
    ap.add_argument('--watch', action='store_true')
    ap.add_argument('--endpoints', nargs='+', default=[])
    a = ap.parse_args()
    w, run = a.workdir.resolve(), a.run.resolve()
    code = pathlib.Path(__file__).resolve().parent
    sys.path[:0] = [str(code), str(code.parent / 'grpo')]
    import jsonl
    import split
    import audit_tasks
    import distill_pool
    import judge
    # The frozen code tree has no task data: point curation readers at the data.
    audit_tasks.ROOT = w / 'datagen'
    audit_tasks.TASKS = w / 'datagen/tasks'
    audit_tasks.RECIPES = w / 'datagen/recipes'
    distill_pool.ROOT = w / 'datagen'
    distill_pool.W = w
    distill_pool.TASKS = w / 'datagen/tasks'
    judge.ROOT, judge.DG, judge.TASKS = w, w / 'datagen', w / 'datagen/tasks'
    judge.REGISTRY = w / 'datagen/tasks/REGISTRY.jsonl'
    judge.SCORES = run / 'scores.jsonl'
    judge.DOWN_MARK = run / 'ENDPOINT_DOWN'
    baseline = {r['task_id'] for r in split.latest_rows(run.parent / 'registry-before.jsonl')}
    cfg = split.load_config(w / 'configs/grpo-split.json')
    run.mkdir(parents=True, exist_ok=True)
    (run / 'dossiers').mkdir(exist_ok=True)
    (run / 'verdicts').mkdir(exist_ok=True)

    def now():
        return datetime.datetime.now(datetime.timezone.utc).isoformat()

    def write(path, value):
        temp = path.with_suffix(path.suffix + f'.{os.getpid()}.tmp')
        temp.write_text(value, encoding='utf-8')
        temp.replace(path)

    def registry():
        return {r['task_id']: r for r in split.latest_rows(judge.REGISTRY)}

    def candidates():
        rows = registry()
        held = split.heldout_repos(list(rows.values()), cfg)
        # role() excludes eval repositories even before judge scores are present.
        return {t: r for t, r in rows.items() if t not in baseline
                and r['language'].lower() not in ('ruby', 'scala')
                and split.role(r, cfg, set(), held) == 'train'
                and r['status'] in ('validated', 'judge_failed')
                and (r.get('validation') or {}).get('gate', {}).get('oracle') == 1
                and (r.get('validation') or {}).get('gate', {}).get('nop') == 0
                and split.f2p_mode_ok(r, cfg)
                and ((r.get('validation') or {}).get('mode')
                     or (r.get('validation') or {}).get('e2e', {}).get('mode'))
                    in cfg.get('validation_modes', ['full'])}

    def fingerprint(t):
        h = hashlib.sha256()
        for rel in ('instruction.md', 'solution/fix.patch', 'tests/test.patch', 'tests/config.json'):
            h.update(rel.encode())
            h.update((w / 'datagen/tasks' / t / rel).read_bytes())
        return h.hexdigest()

    def prepared():
        return {r['task']: r for r in jsonl.read(run / 'script.jsonl')}

    def status():
        rows, script, scores = registry(), prepared(), judge.read_scores()
        new = {t: r for t, r in rows.items() if t not in baseline}
        verdicts = {}
        for f in sorted((run / 'verdicts').glob('*.jsonl')):
            verdicts.update({v['task']: v for v in jsonl.read(f)})
        result = {'checked_utc': now(), 'new_registered': len(new),
                  'gate_passed': sum((r.get('validation') or {}).get('gate', {}).get('oracle') == 1
                                     and (r.get('validation') or {}).get('gate', {}).get('nop') == 0
                                     for r in new.values()),
                  'audited': len(script), 'script_kept': sum(r['keep'] for r in script.values()),
                  'judge_scored': len(scores),
                  'judge_errors': len({r['task_id'] for r in jsonl.read(judge.SCORES)
                                       if not r.get('scores')} - set(scores)),
                  'judge_passed': sum((r.get('judge') or {}).get('passed') is True for r in new.values()),
                  'luna_reviewed': len(verdicts),
                  'luna_kept': sum(v.get('verdict') in ('ok', 'likely') for v in verdicts.values()),
                  'note': 'Final admission also requires the hash-pinned identity/exposure qualification report.'}
        write(run / 'status.json', json.dumps(result, indent=2) + '\n')
        print(json.dumps(result), flush=True)

    if a.stage == 'status':
        status()
        return
    if a.stage == 'review-queue':
        # Luna is downstream of judge acceptance, never a parallel filter.
        # The preflight additionally excludes prior training/public/heldout
        # identities. Missing/stale evidence leaves a task out of the queue.
        rows, script = registry(), prepared()
        allowed = {'missing or failed solvability rubric',
                   'datagen validation or judge not usable'}
        preflight = {x['task']: x for x in jsonl.read(run / 'preflight-v1/qualification.jsonl')}
        ready = []
        for t, s in sorted(script.items()):
            r, p = rows.get(t), preflight.get(t)
            if (not s['keep'] or not r or not p or set(p['reasons']) - allowed
                    or not (r.get('judge') or {}).get('passed') is True
                    or not split.usable(r, cfg)):
                continue
            if fingerprint(t) != s['task_sha256']:
                raise ValueError(f'{t}: task changed after audit')
            ready.append({'task': t, 'judge': r['judge'], 'registry_ts': r.get('ts'),
                          'task_sha256': s['task_sha256'], 'queued_utc': now()})
        write(run / 'luna-queue.jsonl', ''.join(json.dumps(x) + '\n' for x in ready))
        write(run / 'luna-queue.txt', ''.join(x['task'] + '\n' for x in ready))
        print('Judge-accepted Luna queue:', len(ready), flush=True)
        return
    if a.stage == 'audit':
        while True:
            done = prepared()
            for t, r in sorted(candidates().items()):
                if (run / 'STOP').exists():
                    return
                digest = fingerprint(t)
                if t in done:
                    if done[t]['task_sha256'] != digest:
                        raise ValueError(f'{t}: task changed after audit; inspect before resuming')
                    continue
                if not (audit_tasks.RECIPES / t / 'snapshot.tar.zst').is_file():
                    raise ValueError(f'{t}: original repository snapshot missing')
                findings = audit_tasks.audit(t)
                keep, why = distill_pool.script_verdict(findings)
                if keep:
                    dossier = distill_pool.dossier(t, findings)
                    write(run / 'dossiers' / (t + '.txt'), dossier)
                jsonl.append(run / 'audit.jsonl', {**findings, 'task_sha256': digest, 'ts': now()})
                row = {'task': t, 'language': r['language'].lower(), 'keep': keep, 'why': why,
                       'task_sha256': digest, 'ts': now()}
                jsonl.append(run / 'script.jsonl', row)
                print(t, 'keep' if keep else why, flush=True)
                if len(prepared()) % 10 == 0:
                    status()
            status()
            if not a.watch or (run / 'STOP').exists():
                break
            time.sleep(60)
        return

    if a.stage == 'judge' and not a.endpoints:
        ap.error('--endpoints required for judge')
    threshold_path = run / 'thresholds.json'
    if not threshold_path.exists():
        write(threshold_path, json.dumps(judge.frozen_thresholds(registry()), indent=2) + '\n')
    thresholds = json.loads(threshold_path.read_text())
    # All decisions use the existing thresholds; only tasks from this run are
    # passed to cmd_decide, whose append_if protects concurrent registry changes.
    judge.latest_registry = lambda: {t: r for t, r in registry().items() if t in prepared()}
    judge.frozen_thresholds = lambda rows: thresholds

    def decide():
        judge.cmd_decide(argparse.Namespace(apply=True, freeze=True))

    if a.stage == 'decide':
        decide()
        status()
        return

    while not (run / 'STOP').exists():
        script, eligible, done = prepared(), candidates(), judge.read_scores()
        # A malformed response has exhausted score_one's retries. Keep its
        # append-only evidence and leave that task unaccepted for inspection;
        # it must not stop unrelated tasks or be retried on every watch cycle.
        attempted = {r['task_id'] for r in jsonl.read(judge.SCORES)}
        tasks = [t for t, s in sorted(script.items()) if s['keep'] and t in eligible and t not in attempted]
        pending = queue.Queue()
        for t in tasks:
            if fingerprint(t) != script[t]['task_sha256']:
                raise ValueError(f'{t}: task changed after audit')
            pending.put(t)

        def worker(ep):
            while not (run / 'STOP').exists():
                try:
                    t = pending.get_nowait()
                except queue.Empty:
                    return
                # score_one uses the established prompt, settings, parser and
                # endpoint-recovery behavior and fsyncs every score to this run.
                print(now(), 'judge', t, ep, flush=True)
                tid, ok = judge.score_one(t, ep, 'local', 'EMPTY')
                print(now(), 'scored', tid, ok, flush=True)
                if not ok:
                    print(now(), 'held without acceptance', tid, 'inspect scores.jsonl', flush=True)

        # Four requests per dedicated endpoint, with a shared queue to avoid
        # duplicate scoring and keep both replicas busy.
        with concurrent.futures.ThreadPoolExecutor(4 * len(a.endpoints)) as pool:
            futures = [pool.submit(worker, ep) for ep in a.endpoints for _ in range(4)]
            for f in concurrent.futures.as_completed(futures):
                f.result()
        decide()
        status()
        if not a.watch:
            break
        time.sleep(30)


if __name__ == '__main__':
    main()
