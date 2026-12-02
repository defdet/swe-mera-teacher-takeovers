"""Provisional DAgger qualification report. Reads only; never launches or selects tasks."""
import argparse
import hashlib
import json
import pathlib
import re
import sys

import ds_identity
import ds_records
import ds_split


def sha(p):
    return hashlib.sha256(p.read_bytes()).hexdigest()


def rows(p):
    return [json.loads(x) for x in p.read_text(encoding='utf-8').splitlines() if x.strip()]


def ids(p):
    out = []
    for line in p.read_text(encoding='utf-8').splitlines():
        if not line.strip():
            continue
        x = json.loads(line) if line.lstrip().startswith('{') else line.strip()
        t = x.get('task', x.get('task_id')) if isinstance(x, dict) else x
        if not isinstance(t, str) or not re.fullmatch(r'[a-z0-9]+-[0-9]+', t):
            raise ValueError(f'invalid task in {p}: {t!r}')
        out.append(t)
    if len(out) != len(set(out)):
        raise ValueError(f'duplicate task in {p}')
    return out


def key(row, ident):
    repo = row.get('repo')
    pr = ds_identity.pr_of(row.get('instance_id') or '')
    if not isinstance(repo, str) or not ident.get(repo) or pr is None:
        raise ValueError(f'unresolved repo/PR identity: {repo!r}')
    return ident.root(repo), pr


VERDICTS = {"ok", "likely", "guess", "unsolvable"}


def load_stages(script_path, verdict_dir):
    script = {}
    for row in rows(script_path):
        task = row.get('task')
        if not isinstance(task, str) or task in script or type(row.get('keep')) is not bool or not isinstance(row.get('language'), str):
            raise ValueError(f'invalid or duplicate script row: {row!r}')
        script[task] = row
    verdicts = {}
    files = sorted(verdict_dir.glob('*.jsonl'))
    if not verdict_dir.is_dir():
        raise ValueError(f'verdict directory does not exist: {verdict_dir}')
    for f in files:
        for n, line in enumerate(f.read_text(encoding='utf-8').splitlines(), 1):
            if not line.strip():
                continue
            try:
                row = json.loads(line)
            except ValueError as e:
                raise ValueError(f'{f}:{n}: invalid verdict JSON') from e
            if not isinstance(row, dict) or not isinstance(row.get('task'), str) or not isinstance(row.get('verdict'), str):
                raise ValueError(f'{f}:{n}: invalid verdict row')
            row['verdict'] = row['verdict'].strip().lower()
            if row['verdict'] not in VERDICTS:
                raise ValueError(f'{f}:{n}: invalid verdict')
            verdicts[row['task']] = row
    return script, verdicts, files


def stage_reasons(task, language, script, verdicts, keep):
    reasons = []
    s = script.get(task)
    if not s or s['keep'] is not True or s['language'].lower() != language.lower():
        reasons.append('missing or failed script stage')
    v = verdicts.get(task)
    if not v or v['verdict'] not in keep:
        reasons.append('missing or failed solvability rubric')
    return reasons


def validation_passed(row, cfg, gsplit):
    return gsplit.usable(row, cfg) and (row.get('judge') or {}).get('passed') is True


def old_reasons(task, language, identity, baseline_ids, baseline_keys, old, old_keys):
    reasons = []
    if task in old and identity not in old_keys.get(task, set()):
        reasons.append('audited old task identity changed')
    if task not in old and (task in baseline_ids or identity in baseline_keys):
        reasons.append('old task or baseline identity outside audited 80')
    if language == 'scala' and task not in old:
        reasons.append('new Scala forbidden')
    return reasons


def validate_selection(chosen, report):
    by_task = {r['task']: r for r in report}
    if set(chosen) - set(by_task) or any(not by_task[t]['eligible'] for t in chosen):
        raise ValueError('selection contains absent or ineligible tasks')
    keys = [tuple(by_task[t]['identity']) for t in chosen]
    if len(set(keys)) != len(keys):
        raise ValueError('selection contains duplicate task identities')
    if sum(by_task[t]['language'].lower() == 'scala' for t in chosen) > 5:
        raise ValueError('selection exceeds five Scala tasks')


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    for arg in ('workdir', 'candidates', 'registry-before', 'old80', 'sft', 'out'):
        ap.add_argument('--' + arg, type=pathlib.Path, required=True)
    exposure = ap.add_mutually_exclusive_group(required=True)
    exposure.add_argument('--exposure-data', type=pathlib.Path, action='append', default=[], help='conservative exposure data, not model lineage')
    exposure.add_argument('--no-extra-exposure', action='store_true', help='explicitly assert no additional historical exposures')
    ap.add_argument('--script', type=pathlib.Path, required=True)
    ap.add_argument('--verdicts', type=pathlib.Path, required=True)
    ap.add_argument('--keep', default='ok,likely', help='comma-separated accepted rubric verdicts')
    ap.add_argument('--identity', type=pathlib.Path, default=pathlib.Path(ds_identity.IDENTITY_FILE))
    prior = ap.add_mutually_exclusive_group(required=True)
    prior.add_argument('--no-prior-dagger', action='store_true')
    prior.add_argument('--seen-data', type=pathlib.Path, action='append')
    ap.add_argument('--selected', type=pathlib.Path, help='optional explicit selection to validate')
    a = ap.parse_args()
    w = a.workdir.resolve()
    def path(p):
        return (w / p).resolve()
    candidates, baseline_file, old_file, identity_file = map(path, (a.candidates, a.registry_before, a.old80, a.identity))
    script_file, verdict_dir = path(a.script), path(a.verdicts)
    keep = {x.strip() for x in a.keep.split(',') if x.strip()}
    if not keep or keep - {'ok', 'likely'}:
        raise ValueError('--keep must contain only ok and/or likely')
    script, verdicts, verdict_files = load_stages(script_file, verdict_dir)
    ident = ds_identity.IdentityMap.load(identity_file)
    baseline = rows(baseline_file)
    baseline_ids = {r['task_id'] for r in baseline}
    baseline_keys = {key(r, ident) for r in baseline}
    old_keys = {}
    for r in baseline:
        old_keys.setdefault(r['task_id'], set()).add(key(r, ident))
    old = set(ids(old_file))
    if len(old) != 80 or not old <= baseline_ids:
        raise ValueError('old80 must contain exactly 80 distinct baseline task IDs')
    reg = ds_split.load_repo_map(w)
    roles = ds_records.grpo_roles(w)
    index = ds_identity.ExclusionIndex(w, ident)
    split = json.loads((path(a.sft) / 'split.json').read_text(encoding='utf-8'))
    val = set(split['val_units'])
    seen_ids, seen_keys, sources = set(), set(), []
    for source in [a.sft] + a.exposure_data + (a.seen_data or []):
        train = path(source) / 'train.jsonl'
        data = rows(train)
        if not data:
            raise ValueError(f'empty training manifest: {train}')
        for row in data:
            t = row.get('task')
            info = reg.get(t)
            if not info or not ident.get(row.get('repo', '')) or ident.canon(row['repo']) != ident.canon(info['repo']):
                raise ValueError(f'unresolved training identity: {t!r}')
            seen_ids.add(t)
            seen_keys.add(key(info, ident))
        sources.append({'file': str(train), 'sha256': sha(train), 'rows': len(data)})
    sys.path.insert(0, str(w / 'grpo'))
    import split as gsplit
    cfg = gsplit.load_config(w / 'configs/grpo-split.json')
    report = []
    for task in ids(candidates):
        info, reasons, k = reg.get(task), [], None
        if not info:
            reasons.append('missing registry task')
        else:
            try:
                k = key(info, ident)
            except ValueError:
                reasons.append('unresolved repo/PR identity')
            lang = info['language'].lower()
            if lang == 'ruby' or task.startswith('ruby-'):
                reasons.append('Ruby holdout')
            reasons.extend(old_reasons(task, lang, k, baseline_ids, baseline_keys, old, old_keys))
            reasons.extend(stage_reasons(task, lang, script, verdicts, keep))
            if not validation_passed(info['row'], cfg, gsplit):
                reasons.append('datagen validation or judge not usable')
            if roles['roles'].get(task) != 'train' or task in roles['heldout_tasks']:
                reasons.append('GRPO or heldout role')
            if k and index.match(info['repo'], k[1]):
                reasons.append('public or heldout identity exclusion')
            if task in seen_ids or k in seen_keys:
                reasons.append('prior training identity')
            if ident.get(info['repo']) and ident.split_key(info['repo']) in val:
                reasons.append('SFT validation unit')
            if not (w / 'datagen/tasks' / task).is_dir():
                reasons.append('task directory missing')
        report.append({'task': task, 'identity': list(k) if k else None, 'language': info['language'] if info else None,
                       'eligible': not reasons, 'reasons': reasons, 'script': script.get(task), 'verdict': verdicts.get(task)})
    selection = None
    if a.selected:
        chosen = ids(path(a.selected))
        validate_selection(chosen, report)
        selection = {'file': str(path(a.selected)), 'sha256': sha(path(a.selected)), 'tasks': len(chosen)}
    out = path(a.out)
    out.mkdir(parents=True, exist_ok=False)
    (out / 'qualification.jsonl').write_text(''.join(json.dumps(r, ensure_ascii=False) + '\n' for r in report), encoding='utf-8')
    inputs = [candidates, baseline_file, old_file, identity_file, script_file, *verdict_files]
    meta = {'status': 'provisional; not an approved pool', 'qualification_sha256': sha(out / 'qualification.jsonl'), 'inputs': [{'file': str(p), 'sha256': sha(p)} for p in inputs],
            'exclusion_sources': sources, 'model_lineage': 'sft-step121-mixed-no-dpo', 'verdict_directory': str(verdict_dir), 'accepted_verdicts': sorted(keep), 'no_prior_dagger': a.no_prior_dagger, 'selection': selection,
            'candidates': len(report), 'eligible': sum(r['eligible'] for r in report),
            'note': 'Caller must ensure sources cover model lineage, refreshed identity preserves SFT split, and pipeline artifacts are current.'}
    (out / 'report.json').write_text(json.dumps(meta, indent=2) + '\n', encoding='utf-8')
    print(json.dumps(meta, indent=2))


if __name__ == '__main__':
    main()
