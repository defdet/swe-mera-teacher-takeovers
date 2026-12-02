"""Prepare an immutable DAgger task/sample plan from a user-approved pool.

Run on CPU in the trainer image. This only writes a plan; it launches nothing.
The pool must be the exact approved file (pinned by its user-supplied SHA-256).
"""
import argparse
import ast
import hashlib
import json
import pathlib
import re
import types

import ds_identity
import dagger_freeze
import ds_records
import ds_split


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def check_identity_equivalence(old, new):
    for name in old.repos:
        if name not in new.repos:
            raise ValueError(f'old identity name disappeared: {name}')
        if old.get(name) and (not new.get(name) or any(getattr(old, fn)(name) != getattr(new, fn)(name) for fn in ('canon', 'root', 'split_key'))):
            raise ValueError(f'old resolved identity semantics changed: {name}')


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument('--workdir', type=pathlib.Path, required=True)
    ap.add_argument('--pool', type=pathlib.Path, required=True)
    ap.add_argument('--tasks-file', type=pathlib.Path, help='optional chosen subset of the approved pool, one task id per line')
    ap.add_argument('--approved-pool-sha256', required=True)
    ap.add_argument('--sft', type=pathlib.Path, required=True)
    ap.add_argument('--qualification', type=pathlib.Path, required=True, help='qualification report directory')
    ap.add_argument('--pinned-identity', type=pathlib.Path, default=pathlib.Path(ds_identity.IDENTITY_FILE))
    exposure = ap.add_mutually_exclusive_group(required=True)
    exposure.add_argument('--exposure-data', type=pathlib.Path, action='append', default=[], help='conservative historical exposure manifests; not model lineage')
    exposure.add_argument('--no-extra-exposure', action='store_true', help='explicitly assert no additional historical exposures')
    ap.add_argument('--cutoff-evidence', type=pathlib.Path, required=True, help='training-only cutoff statistics with min_turn and max_turn')
    prior = ap.add_mutually_exclusive_group(required=True)
    prior.add_argument('--seen-data', type=pathlib.Path, action='append', help='each previous DAgger training data directory; repeat for every prior round')
    prior.add_argument('--no-prior-dagger', action='store_true', help='explicitly declare that no DAgger round has trained')
    ap.add_argument('--identity', default=ds_identity.IDENTITY_FILE)
    ap.add_argument('--out', type=pathlib.Path, required=True)
    ap.add_argument('--round', required=True)
    ap.add_argument('--seed', required=True)
    ap.add_argument('--round1-plan', type=pathlib.Path, help='frozen round 1 plan (required in round 2)')
    ap.add_argument('--round1-adapter', type=pathlib.Path)
    ap.add_argument('--round1-adapter-sha256')
    ap.add_argument('--round1-adapter-config-sha256')
    ap.add_argument('--samples-per-task', type=int, default=1)
    ap.add_argument('--switch-min-turn', type=int, required=True)
    ap.add_argument('--switch-max-turn', type=int, required=True)
    a = ap.parse_args()
    if a.samples_per_task != 1 or a.round not in ('1', '2') or a.switch_min_turn < 1 or a.switch_max_turn < a.switch_min_turn:
        ap.error('invalid sample count or switch window')
    w = a.workdir.resolve()
    pool, sft, out, identpath = (w / p for p in (a.pool, a.sft, a.out, pathlib.Path(a.identity)))
    if sha(pool) != a.approved_pool_sha256.lower():
        raise ValueError('pool hash differs from the explicit approved pool hash')
    cutoff_path = (w / a.cutoff_evidence).resolve()
    cutoff = json.loads(cutoff_path.read_text(encoding='utf-8'))
    median = cutoff.get('median')
    if (cutoff.get('train_only') is not True or cutoff.get('train_sha256') != sha(sft / 'train.jsonl')
            or not isinstance(median, (int, float)) or median <= 0
            or a.switch_min_turn != round(median * .25) or a.switch_max_turn != round(median * .50)):
        raise ValueError('cutoffs must be 25%-50% of training-only median, rounded to nearest integer')
    frozen_harness = dagger_freeze.extract(w / 'harness')
    prompt, prompt_hash = frozen_harness['prompt'], frozen_harness['prompt_sha256']
    tools, tools_hash = frozen_harness['tools'], frozen_harness['tools_sha256']
    split = json.loads((sft / 'split.json').read_text(encoding='utf-8'))
    oldpath = (w / a.pinned_identity).resolve()
    if split.get('identity', {}).get('sha256') != sha(oldpath):
        raise ValueError('old identity map differs from pinned SFT split')
    old = ds_identity.IdentityMap.load(oldpath)
    ident = ds_identity.IdentityMap.load(identpath)
    check_identity_equivalence(old, ident)
    val = set(split['val_units'])
    index = ds_identity.ExclusionIndex(w, ident)
    reg, roles = ds_split.load_repo_map(w), ds_records.grpo_roles(w)
    # Only train.jsonl is a training input. Never infer it from all/val/tasks files.
    seen_ids, seen_keys, seen_sources = set(), set(), []
    sources = [('sft', a.sft)] + [('exposure', p) for p in a.exposure_data] + [('dagger', p) for p in (a.seen_data or [])]
    for kind, source in sources:
        train = (w / source / 'train.jsonl').resolve()
        rows = [json.loads(line) for line in train.read_text(encoding='utf-8').splitlines() if line.strip()]
        if not rows:
            raise ValueError(f'empty training manifest: {train}')
        source_ids = set()
        for row in rows:
            task = row.get('task')
            info = reg.get(task)
            if not info or not isinstance(row.get('repo'), str):
                raise ValueError(f'training task has no registry identity: {task!r} in {train}')
            repo, pr = info['repo'], ds_identity.pr_of(info['instance_id'])
            if pr is None or not ident.get(repo) or not ident.get(row['repo']) or ident.canon(repo) != ident.canon(row['repo']):
                raise ValueError(f'unresolved or inconsistent training identity: {task!r} in {train}')
            source_ids.add(task)
            seen_keys.add((ident.canon(repo), pr))
        seen_ids.update(source_ids)
        seen_sources.append({'kind': kind, 'train_manifest': str(train), 'sha256': sha(train), 'rows': len(rows), 'tasks': len(source_ids)})
    tasks = []
    pool_rows = {}
    for line in pool.read_text(encoding='utf-8').splitlines():
        if not line.strip():
            continue
        row = json.loads(line) if line.lstrip().startswith('{') else line.strip()
        task = row.get('task', row.get('task_id')) if isinstance(row, dict) else row
        if not isinstance(task, str) or not re.fullmatch(r'[a-z0-9]+-[0-9]+', task):
            raise ValueError(f'invalid task: {task!r}')
        tasks.append(task)
        pool_rows[task] = row if isinstance(row, dict) else {}
    if len(tasks) != len(set(tasks)):
        raise ValueError('duplicate pool tasks')
    if a.tasks_file:
        chosen_path = w / a.tasks_file
        chosen = [x.strip() for x in chosen_path.read_text(encoding='utf-8').splitlines() if x.strip()]
        if len(chosen) != len(set(chosen)) or set(chosen) - set(tasks):
            raise ValueError('chosen tasks must be unique members of the approved pool')
        tasks = chosen
    qualification = (w / a.qualification).resolve()
    qmeta = json.loads((qualification / 'report.json').read_text(encoding='utf-8'))
    qrows = [json.loads(line) for line in (qualification / 'qualification.jsonl').read_text(encoding='utf-8').splitlines() if line.strip()]
    if qmeta.get('qualification_sha256') != sha(qualification / 'qualification.jsonl'):
        raise ValueError('qualification rows are not pinned by report')
    for item in qmeta.get('inputs', []):
        if sha(pathlib.Path(item['file'])) != item['sha256']:
            raise ValueError('qualification input changed: ' + item['file'])
    qmap = {row['task']: row for row in qrows}
    if len(qmap) != len(qrows):
        raise ValueError('duplicate qualification tasks')
    if not any(x.get('sha256') == sha(identpath) for x in qmeta.get('inputs', [])):
        raise ValueError('qualification used a different identity map')
    qualified_sources = {x['sha256'] for x in qmeta.get('exclusion_sources', [])}
    if not {x['sha256'] for x in seen_sources if x['kind'] in ('sft', 'exposure')} <= qualified_sources:
        raise ValueError('qualification did not include planner SFT/exposure sources')
    for task in tasks:
        q = qmap.get(task)
        info = reg.get(task)
        if not q or q.get('eligible') is not True or not info or q.get('identity') != [ident.root(info['repo']), ds_identity.pr_of(info['instance_id'])]:
            raise ValueError(f'task lacks matching qualified identity: {task}')
    kept, rejected = [], []
    for task in sorted(tasks):
        info = reg.get(task)
        reasons = []
        if not info:
            reasons.append('missing registry task')
        else:
            repo, iid = info['repo'], (info['instance_id'] or '').lower()
            pr = ds_identity.pr_of(iid)
            if pr is None:
                reasons.append('missing PR identity')
            if not ident.get(repo):
                reasons.append('unresolved repository identity')
            if task.startswith('ruby-') or str(info['language']).lower() == 'ruby':
                reasons.append('Ruby holdout')
            if roles['roles'].get(task) != 'train' or task in roles['heldout_tasks']:
                reasons.append('GRPO or heldout role')
            if pr is not None and index.match(repo, pr):
                reasons.append('identity exclusion')
            if task in seen_ids:
                reasons.append('prior training task')
            elif pr is not None and ident.get(repo) and (ident.canon(repo), pr) in seen_keys:
                reasons.append('prior training canonical repo and PR')
            if ident.split_key(repo) in val:
                reasons.append('SFT validation unit')
            if not (w / 'datagen/tasks' / task).is_dir():
                reasons.append('task directory missing')
        if reasons:
            rejected.append({'task': task, 'reasons': reasons})
        else:
            kept.append({'task': task, 'repo': repo, 'instance_id': iid,
                         'language': info['language'], 'split_key': ident.split_key(repo)})
    if not kept:
        raise ValueError('no eligible tasks')
    identities = [(ident.canon(r['repo']), ds_identity.pr_of(r['instance_id'])) for r in kept]
    if len(identities) != len(set(identities)):
        raise ValueError('eligible selection contains duplicate canonical repository and PR identities')
    # Greedy deficit allocation, deterministic within language/repository/difficulty strata.
    strata = {}
    for row in kept:
        difficulty = str(pool_rows[row['task']].get('difficulty', 'unknown'))
        key = (row['language'].lower(), ident.canon(row['repo']), difficulty)
        strata.setdefault(key, []).append(row)
    # Largest-remainder rounding makes the total exactly nearest two thirds;
    # hash tie-breaks prevent sparse strata from always favoring one round.
    quotas = {k: (2 * len(v)) // 3 for k, v in strata.items()}
    target = (2 * len(kept) + 1) // 3
    rank = sorted(strata, key=lambda k: (-(2 * len(strata[k]) % 3),
                  hashlib.sha256((a.seed + repr(k)).encode()).digest()))
    for key in rank[:target - sum(quotas.values())]:
        quotas[key] += 1
    assigned = []
    for key in sorted(strata):
        group = sorted(strata[key], key=lambda r: hashlib.sha256((a.seed + '\0' + r['task']).encode()).digest())
        for i, row in enumerate(group):
            assigned.append({**row, 'round': 1 if i < quotas[key] else 2, 'stratum': list(key)})
    if sum(x['language'].lower() == 'scala' for x in assigned) > 5:
        raise ValueError('selected pool exceeds five Scala tasks')
    adapter = None
    if a.round == '2':
        if not all((a.round1_adapter, a.round1_adapter_sha256, a.round1_adapter_config_sha256)):
            raise ValueError('round 2 requires the pinned round 1 adapter and both hashes')
        adapter_path = (w / a.round1_adapter).resolve()
        adapter = {'path': str(adapter_path), 'weights_sha256': a.round1_adapter_sha256.lower(), 'config_sha256': a.round1_adapter_config_sha256.lower()}
        for filename, key in [('adapter_model.safetensors', 'weights_sha256'), ('adapter_config.json', 'config_sha256')]:
            if not re.fullmatch(r'[0-9a-f]{64}', adapter[key]) or sha(adapter_path / filename) != adapter[key]:
                raise ValueError('round 1 adapter hash mismatch: ' + filename)
        if not a.round1_plan or not a.seen_data or a.no_prior_dagger:
            raise ValueError('round 2 requires round 1 plan and trained aggregate exposure')
        import dagger_freshness
        prior_path = (w / a.round1_plan).resolve()
        prior_meta = dagger_freshness.verify(prior_path)
        if (prior_meta['round'] != '1' or prior_meta['pool_sha256'] != sha(pool) or prior_meta['seed'] != a.seed
                or prior_meta.get('tasks_selection_sha256') != (sha(w / a.tasks_file) if a.tasks_file else None)):
            raise ValueError('round 1 frozen split is from a different pool or seed')
        frozen = [json.loads(line) for line in (prior_path / 'split.jsonl').read_text(encoding='utf-8').splitlines() if line.strip()]
        eligible = {r['task']: r for r in kept}
        expected = [r for r in frozen if r['round'] == 2]
        if any(r['task'] not in eligible or any(eligible[r['task']][k] != r[k] for k in ('repo', 'instance_id', 'language', 'split_key')) for r in expected):
            raise ValueError('a frozen round 2 task is no longer eligible or changed identity')
        assigned = frozen
        kept = expected
    else:
        if a.round1_plan or not a.no_prior_dagger or any((a.round1_adapter, a.round1_adapter_sha256, a.round1_adapter_config_sha256)):
            raise ValueError('round 1 must explicitly declare no prior DAgger')
        kept = [x for x in assigned if x['round'] == 1]
    plans = []
    for row in kept:
        for n in range(a.samples_per_task):
            sample_id = hashlib.sha256(f'{a.round}\0{a.seed}\0{row["task"]}\0{n}'.encode()).hexdigest()
            plans.append({**row, 'sample_id': sample_id, 'switch_seed': sample_id,
                          'switch_min_turn': a.switch_min_turn, 'switch_max_turn': a.switch_max_turn})
    out.mkdir(parents=True, exist_ok=False)
    for name, rows in [('split', assigned), ('tasks', kept), ('excluded', rejected), ('samples', plans)]:
        (out / (name + '.jsonl')).write_text(''.join(json.dumps(x, ensure_ascii=False) + '\n' for x in rows), encoding='utf-8')
    meta = {'round': a.round, 'seed': a.seed, 'pool': str(pool), 'pool_sha256': sha(pool),
            'identity_sha256': sha(identpath), 'pinned_identity_sha256': sha(oldpath), 'qualification_report': str(qualification / 'report.json'), 'qualification_report_sha256': sha(qualification / 'report.json'), 'qualification_rows': str(qualification / 'qualification.jsonl'), 'qualification_rows_sha256': sha(qualification / 'qualification.jsonl'), 'sft_split_sha256': sha(sft / 'split.json'),
            'freshness_policy': 'no-dpo-lineage-v2', 'model_lineage': 'sft-step121-mixed' if a.round == '1' else 'sft-step121-mixed-plus-round1-adapter', 'round1_adapter': adapter, 'prompt': prompt, 'prompt_sha256': prompt_hash, 'tools': tools, 'tools_sha256': tools_hash, 'editor_sha256': frozen_harness['editor_sha256'], 'gated_sha256': frozen_harness['gated_sha256'], **{k: frozen_harness[k] for k in ('dagger_sha256', 'dagger_wire_sha256', 'basic_sha256')}, 'cutoff_evidence': str(cutoff_path), 'cutoff_evidence_sha256': sha(cutoff_path), 'cutoff_derivation': 'uniform integer; inclusive 25%-50% training median; Python nearest-even rounding', 'split_sha256': sha(out / 'split.jsonl'), 'seen_training_sources': seen_sources, 'no_prior_dagger': a.no_prior_dagger,
            'round1_plan': str((w / a.round1_plan).resolve()) if a.round1_plan else None, 'round1_plan_sha256': sha((w / a.round1_plan) / 'plan.json') if a.round1_plan else None, 'samples_sha256': sha(out / 'samples.jsonl'),
            'tasks_selection_sha256': sha(w / a.tasks_file) if a.tasks_file else None,
            'samples_per_task': a.samples_per_task, 'tasks': len(kept), 'samples': len(plans)}
    (out / 'plan.json').write_text(json.dumps(meta, indent=2) + '\n', encoding='utf-8')
    print(json.dumps(meta, indent=2))


if __name__ == '__main__':
    main()
