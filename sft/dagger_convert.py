"""Convert graded, live DAgger trials and aggregate them with a pinned SFT set.

Inputs: sample plan and a manifest with one row per collected sample. Each row
contains sample_id, experiment_dir, teacher_log_dir, job, trial. The experiment
is the student experiment.sh output, and teacher_log_dir is its second proxy's
independently retained llm-logs directory. Trial reward and agent events are
read from Harbor, not accepted from the manifest. Run in trainer image on CPU.
"""
import argparse
import hashlib
import json
import multiprocessing
import os
import pathlib
import re
import shutil

import ds_core
import ds_records
import ds_singlechain
import dpo_build


def read(path):
    with path.open('r', encoding='utf-8') as source:
        return [json.loads(line) for line in source if line.strip()]


def digest(x):
    return hashlib.sha256(x).hexdigest()


def msg_hash(messages):
    return digest(json.dumps(messages, sort_keys=True, ensure_ascii=False, separators=(',', ':')).encode('utf-8'))


def proxy_rows(logdir):
    for path in sorted(logdir.glob('20*.jsonl')):
        with path.open('rb') as log:
            while True:
                offset = log.tell()
                line = log.readline()
                if not line:
                    break
                yield path, offset, json.loads(line)


def tag_prefix(job, trial, role, seed):
    sample_tag = hashlib.sha256(seed.encode()).hexdigest()
    return f'{job}/{trial}~{sample_tag}/{role}/{sample_tag}/step-'


def index_teacher_logs(rows, plans):
    directories = {}
    for row in rows:
        if row.get('integrity_violation'):
            continue
        prefix = tag_prefix(row['job'], row['trial'], 'teacher', plans[row['sample_id']]['switch_seed'])
        directories.setdefault(pathlib.Path(row['teacher_log_dir']), {})[prefix] = []
    for directory, prefixes in directories.items():
        for path, offset, row in proxy_rows(directory):
            tag = row.get('tag')
            if isinstance(tag, str):
                prefix, _, _ = tag.rpartition('/step-')
                if prefix + '/step-' in prefixes:
                    prefixes[prefix + '/step-'].append((path, offset))
    return directories


def indexed_rows(entries):
    for path, offset in entries:
        with path.open('rb') as log:
            log.seek(offset)
            yield json.loads(log.readline())


def answered(logdir, job, trial, role, seed, index=None):
    dc = ds_core._distill_collect()
    records = []
    prefix = tag_prefix(job, trial, role, seed)
    raw = (row for _, _, row in proxy_rows(logdir)) if index is None else indexed_rows(index[logdir][prefix])
    for row in raw:
        tag = row.get('tag')
        if not isinstance(tag, str):
            continue
        match = re.fullmatch(re.escape(prefix) + r'(\d+)', tag)
        if not match:
            continue
        message = dc.answered(row)
        if message is not None:
            records.append({'step': int(match[1]), 'role': role, 'tag': tag, 'message': message,
                            'request': row['request'], 'usage': (row.get('response') or {}).get('usage') or {}})
    return records


def convert(row, sample, out, meta=None, teacher_index=None):
    if row.get('integrity_violation'):
        return {'status': 'integrity_violation', 'sample_id': sample['sample_id']}
    exp = pathlib.Path(row['experiment_dir'])
    trial = exp / 'jobs' / row['job'] / row['trial']
    if not row['trial'].startswith(sample['task'] + '__'):
        raise ValueError('trial task does not match the sample')
    marker = trial / 'agent/provider-grade-0133.jsonl'
    if marker.exists():
        marks = read(marker)
        audit = read(trial / 'agent/dagger-wire.jsonl')
        if len(marks) != 1 or len(audit) < 2:
            raise ValueError('invalid provider-grade marker')
        mark, req, ambiguous = marks[0], audit[-2], audit[-1]
        if not (mark.get('event') == 'provider_incomplete_grade' and mark.get('version') == 1
                and mark.get('error') == 'incomplete response; sample fenced'
                and mark.get('action') == 'return_to_harbor_verifier'
                and req.get('event') == 'request' and ambiguous.get('event') == 'ambiguous'
                and ambiguous.get('error') == 'ValueError'
                and mark.get('role') in ('student', 'teacher')
                and mark.get('role') == req.get('role') == ambiguous.get('role')
                and mark.get('step') == req.get('step') == ambiguous.get('step')
                and mark.get('wire_sha256') == req.get('wire_sha256') == ambiguous.get('wire_sha256')
                and req.get('wire_sha256') == msg_hash(req.get('wire'))):
            raise ValueError('provider-grade marker does not match wire audit')
        return {'status': 'provider_incomplete', 'sample_id': sample['sample_id']}
    reward_path = trial / 'verifier/reward.txt'
    if not reward_path.exists():
        return {'status': 'ungraded', 'sample_id': sample['sample_id']}
    raw = reward_path.read_text(encoding='utf-8').strip()
    try:
        reward = float(raw)
    except ValueError:
        return {'status': 'ungraded', 'sample_id': sample['sample_id'], 'reward_raw': raw}
    if reward not in (0, 1):
        raise ValueError(f'nonbinary reward: {raw!r}')
    if reward == 0:
        return {'status': 'failed', 'sample_id': sample['sample_id'], 'reward': 0}
    events = read(trial / 'agent/events.jsonl')
    plan = [x for x in events if x.get('event') == 'dagger_plan']
    switch = [x for x in events if x.get('event') == 'dagger_switch']
    end = [x for x in events if x.get('event') == 'end']
    if len(plan) == 1 and not switch and len(end) == 1 and end[0].get('reason') in ('submitted', 'llm_error'):
        return {'status': 'no_switch', 'sample_id': sample['sample_id'], 'reward': 1, 'end_reason': end[0]['reason']}
    if len(plan) != 1 or len(switch) != 1 or len(end) != 1 or end[0].get('reason') != 'submitted':
        raise ValueError('successful sample lacks one plan/switch/submitted end')
    pl, sw = plan[0], switch[0]
    if not meta or pl.get('prompt_sha256') != meta.get('prompt_sha256') or pl.get('tools_sha256') != meta.get('tools_sha256'):
        raise ValueError('working prompt does not match frozen plan')
    if pl['seed'] != sample['switch_seed'] or pl['switch_window'] != [sample['switch_min_turn'], sample['switch_max_turn']]:
        raise ValueError('sample plan does not match agent plan')
    calls = answered(exp / 'llm-logs', row['job'], row['trial'], 'student', sample['switch_seed'])
    calls += answered(pathlib.Path(row['teacher_log_dir']), row['job'], row['trial'], 'teacher', sample['switch_seed'], teacher_index)
    calls.sort(key=lambda x: x['step'])
    audit = read(trial / 'agent/dagger-wire.jsonl')
    if len(audit) != 2 * len(calls):
        raise ValueError('incomplete or ambiguous wire audit')
    for i, c in enumerate(calls):
        req, res = audit[2*i:2*i+2]
        if (req.get('event') != 'request' or res.get('event') != 'response'
                or req.get('step') != c['step'] or res.get('step') != c['step']
                or req.get('role') != c['role'] or res.get('role') != c['role']
                or req.get('wire_sha256') != msg_hash(req.get('wire'))
                or res.get('wire_sha256') != req['wire_sha256']
                or res.get('response_sha256') != msg_hash(res.get('response'))
                or req.get('canonical_sha256') != msg_hash(req.get('canonical'))
                or req.get('prompt_sha256') != meta['prompt_sha256']
                or req.get('tools_sha256') != pl.get('tools_sha256')
                or req.get('version') != pl.get('wire_version')):
            raise ValueError('wire audit linkage mismatch')
        wire = req['wire']
        if (wire['messages'] != c['request']['messages'] or wire['tools'] != c['request']['tools']
                or wire['model'] != c['request']['model']
                or req['canonical'][0] != {'role': 'system', 'content': meta['prompt']}):
            raise ValueError('provider request or prompt differs from audit')
        if ds_core.agent_assistant_message((res['response'].get('choices') or [{}])[0].get('message') or {}) != ds_core.agent_assistant_message(c['message']):
            raise ValueError('provider response differs from audit')
        c['request']['messages'] = req['canonical']
    # Render every continuation with the frozen student template options.
    template_kwargs = calls[0]['request'].get('chat_template_kwargs') if calls else None
    for c in calls:
        if template_kwargs is not None:
            c['request']['chat_template_kwargs'] = template_kwargs
    steps = [x['step'] for x in calls]
    if steps != list(range(1, len(calls) + 1)):
        raise ValueError('missing or duplicate answered calls')
    boundary = sw['step']
    if boundary != pl['student_turns'] + 1 or any(c['role'] != ('student' if c['step'] < boundary else 'teacher') for c in calls):
        raise ValueError('invalid role boundary')
    if not calls or calls[-1]['step'] < boundary:
        raise ValueError('missing teacher response')
    em = [x for x in events if x.get('event') == 'llm_call']
    if [x['step'] for x in em] != steps:
        raise ValueError('proxy calls differ from completed agent calls')
    problems = ds_core.check_chain(calls)
    if problems:
        raise ValueError('conversation discontinuity: ' + '; '.join(problems))
    final_messages = json.loads((trial / 'agent/messages.json').read_text(encoding='utf-8'))
    final_prefix = calls[-1]['request']['messages'] + [ds_core.agent_assistant_message(calls[-1]['message'])]
    if final_messages[:len(final_prefix)] != final_prefix:
        raise ValueError('saved agent conversation does not match final proxy call')
    prefix = calls[boundary - 1]['request']['messages']
    if len(prefix) != sw['prefix_messages'] or msg_hash(prefix) != sw['prefix_sha256']:
        raise ValueError('handoff prefix does not match recorded live conversation')
    recs = []
    for i, c in enumerate(calls):
        conv = ds_core.convert_call(ds_records._R, c['request'], c['message'])
        ids = conv['completion_ids']
        if not ids or ids[-1] != ds_core.IM_END_ID or ds_records.CONTROL_IDS & set(ids[:-1]):
            raise ValueError('invalid completion control tokens')
        bad, _ = ds_records.round_trip(ds_records._R, c['request'], conv['completion_text'], ds_core.agent_assistant_message(c['message']), ids)
        if any(k.startswith('parser_exception') for k in bad):
            raise ValueError(f'round trip parser exception: {bad}')
        kinds = sorted(k for k in bad if k in ds_records.ROUND_TRIP_DROP_KINDS)
        if kinds:
            return {'status': 'round_trip_mismatch', 'sample_id': sample['sample_id'],
                    'step': c['step'], 'role': c['role'], 'kinds': kinds}
        recs.append({'v': 1, 'tag': c['tag'], 'trial': sample['sample_id'], 'conversation': 'solver',
                     'role': c['role'], 'call_idx': i, 'step': c['step'], 'http_status': 200,
                     'prompt_ids': conv['prompt_ids'], 'completion_ids': ids, 'completion_logprobs': None,
                     'checks': dict(ds_records.CHECKS), 'sampling': dict(ds_records.SAMPLING),
                     'logprobs_mode': 'raw_logprobs'})
    canon = []
    for i, rec in enumerate(recs):
        canon.append(ds_singlechain.rewrite_call(rec, recs[i + 1]['prompt_ids'] if i + 1 < len(recs) else None)
                     if ds_singlechain.is_empty_think(rec) else rec)
    if len(ds_records.chain_structure(canon)) != 1 or ds_records.chain_break_causes(canon):
        raise ValueError('canonical conversation does not form a single chain')
    teacher = [r for r in canon if r['role'] == 'teacher']
    last = teacher[-1]
    trunk = len(last['prompt_ids']) + len(last['completion_ids'])
    if trunk > ds_records.MAX_SEQ:
        raise ValueError('sequence exceeds model context')
    record = f'dagger/{sample["sample_id"]}.jsonl.gz'
    dst = out / 'records' / record
    dst.parent.mkdir(parents=True, exist_ok=True)
    ds_core.write_records_gz(dst, teacher)
    episode = {'record_file': record, 'task': sample['task'], 'group': sample['sample_id'], 'reward': 1.0,
               'lang': sample['language'], 'repo': sample['repo'], 'instance_id': sample['instance_id'],
               'split_key': sample['split_key'], 'calls': len(teacher), 'chains': 1,
               'loss_tokens': sum(len(r['completion_ids']) for r in teacher),
               'trunk_tokens': trunk, 'max_seq_tokens': trunk, 'sample_id': sample['sample_id'],
               'experiment_dir': str(exp), 'job': row['job'], 'trial': row['trial'], 'switch_step': boundary}
    dpo_build.check_record(dst, episode)
    return {'status': 'ok', 'sample_id': sample['sample_id'], 'episode': episode}


def verify_prior_aggregate(replay, sft, meta):
    prior_meta = json.loads((replay / 'convert.json').read_text(encoding='utf-8'))
    if prior_meta.get('round') != '1' or prior_meta.get('sft_train_sha256') != digest((sft / 'train.jsonl').read_bytes()):
        raise ValueError('prior aggregate is not from this SFT and round 1')
    train_hash = digest((replay / 'train.jsonl').read_bytes())
    planned = [source for source in meta['seen_training_sources'] if source['kind'] == 'dagger']
    if (len(planned) != 1 or planned[0]['sha256'] != train_hash
            or pathlib.Path(planned[0]['train_manifest']).resolve() != (replay / 'train.jsonl').resolve()
            or prior_meta.get('plan_metadata_sha256') != meta.get('round1_plan_sha256')):
        raise ValueError('prior aggregate does not match round 2 plan and round 1 plan')
    if train_hash != prior_meta.get('aggregate_train_sha256'):
        raise ValueError('prior aggregate training manifest changed')


def select_round2_replay(rows, limit=20):
    """Stable per-language sample of SFT training episodes, never DAgger rows."""
    groups = {}
    seen = set()
    for row in rows:
        lang, record = row.get('lang'), row.get('record_file')
        if not isinstance(lang, str) or not lang.strip() or not isinstance(record, str) or not record or record in seen:
            raise ValueError('invalid or duplicate SFT replay episode')
        seen.add(record)
        groups.setdefault(lang.casefold(), []).append(row)
    selected = []
    for lang in sorted(groups):
        selected.extend(sorted(groups[lang], key=lambda row: (digest(('dagger-round2-replay20-v1:' + row['record_file']).encode()), row['record_file']))[:limit])
    return selected


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument('--plan', type=pathlib.Path, required=True)
    ap.add_argument('--manifest', type=pathlib.Path, required=True)
    ap.add_argument('--sft', type=pathlib.Path, required=True)
    ap.add_argument('--out', type=pathlib.Path, required=True)
    ap.add_argument('--prior-aggregate', type=pathlib.Path, help='previous round aggregate, required for round 2')
    ap.add_argument('--workers', type=int, default=1)
    ap.add_argument('--replay-per-language', type=int, default=None,
                    help='cap original SFT episodes per language; defaults to all in round 1 and 20 in round 2')
    ap.add_argument('--stage-receipt', type=pathlib.Path)
    a = ap.parse_args()
    if a.workers < 1:
        ap.error('--workers must be positive')
    if a.replay_per_language is not None and a.replay_per_language < 0:
        ap.error('--replay-per-language must be nonnegative')
    import dagger_freshness
    dagger_freshness.verify(a.plan)
    plans = read(a.plan / 'samples.jsonl')
    by_id = {x['sample_id']: x for x in plans}
    rows = read(a.manifest)
    ids = [x['sample_id'] for x in rows]
    if len(by_id) != len(plans) or len(set(ids)) != len(ids) or set(ids) - set(by_id):
        raise ValueError('duplicate or unplanned samples')
    if not rows:
        raise ValueError('empty collection manifest')
    meta = json.loads((a.plan / 'plan.json').read_text(encoding='utf-8'))
    sft_sources = [source for source in meta.get('seen_training_sources', []) if source.get('kind') == 'sft']
    if len(sft_sources) != 1 or sft_sources[0].get('sha256') != digest((a.sft / 'train.jsonl').read_bytes()):
        raise ValueError('SFT training manifest does not match frozen plan')
    if digest((a.plan / 'samples.jsonl').read_bytes()) != meta['samples_sha256']:
        raise ValueError('sample plan changed after preparation')
    if digest((a.sft / 'split.json').read_bytes()) != meta['sft_split_sha256']:
        raise ValueError('SFT split does not match collection plan')
    a.out.mkdir(parents=True, exist_ok=False)
    (a.out / 'INCOMPLETE').write_text('Do not train: conversion incomplete or failed.\n')
    ds_records.make_renderer()
    ds_singlechain._TOK = ds_records._R.tokenizer
    index = index_teacher_logs(rows, by_id)
    jobs = [(row, by_id[row['sample_id']], a.out, meta, index) for row in rows]
    if a.workers == 1:
        results = [convert(*job) for job in jobs]
    else:
        with multiprocessing.get_context('fork').Pool(a.workers, initializer=ds_records.worker_init) as pool:
            results = pool.starmap(convert, jobs, chunksize=1)
    corrections = [r['episode'] for r in results if r['status'] == 'ok']
    if not corrections and meta['round'] == '1':
        raise ValueError('no successful corrections')
    if meta['round'] == '2' and set(ids) != set(by_id):
        if not a.stage_receipt:
            raise ValueError('round 2 incomplete manifest requires staging receipt')
        stage = json.loads(a.stage_receipt.read_text(encoding='utf-8'))
        missing = set(by_id) - set(ids)
        if (set(stage.get('unattempted_ids', [])) != missing or stage.get('manifest_sha256') != digest(a.manifest.read_bytes())
                or stage.get('plan_sha256') != digest((a.plan / 'plan.json').read_bytes())):
            raise ValueError('unattempted staging receipt mismatch')
    if meta['round'] == '2' and not corrections and any(r['status'] in ('ungraded', 'integrity_violation', 'provider_incomplete') for r in results):
        raise ValueError('zero-correction collection has unresolved samples')
    if meta['round'] == '2' and not a.prior_aggregate:
        raise ValueError('round 2 requires round 1 aggregate')
    if meta['round'] == '1' and a.prior_aggregate:
        raise ValueError('round 1 cannot use prior aggregate')
    if a.prior_aggregate:
        verify_prior_aggregate(a.prior_aggregate, a.sft, meta)
    replay = a.sft
    existing = read(replay / 'train.jsonl')
    replay_limit = a.replay_per_language
    if replay_limit is None and meta['round'] == '2':
        replay_limit = 20
    if replay_limit is not None:
        existing = select_round2_replay(existing, replay_limit)
    if {x['record_file'] for x in existing} & {x['record_file'] for x in corrections}:
        raise ValueError('correction record collides with source SFT record')
    all_rows = read(replay / 'all.jsonl')
    if replay_limit is not None:
        train_records = {x['record_file'] for x in read(replay / 'train.jsonl')}
        chosen_records = {x['record_file'] for x in existing}
        all_rows = [x for x in all_rows if x['record_file'] not in train_records or x['record_file'] in chosen_records]
        needed = {x['record_file'] for x in all_rows}
        for name in ('val', 'val_mini'):
            needed.update(x['record_file'] for x in read(a.sft / f'{name}.jsonl'))
        root = (replay / 'records').resolve()
        sources = []
        for record in sorted(needed):
            src = (root / record).resolve()
            if root not in src.parents or not src.is_file():
                raise ValueError('invalid or missing SFT record: ' + str(record))
            sources.append(src)
    else:
        sources = [p.resolve() for p in sorted((replay / 'records').rglob('*')) if p.is_file()]
    root = (replay / 'records').resolve()
    for src in sources:
        dst = a.out / 'records' / src.relative_to(root)
        dst.parent.mkdir(parents=True, exist_ok=True)
        os.link(src, dst)
    for name in ('val', 'val_mini'):
        shutil.copyfile(a.sft / f'{name}.jsonl', a.out / f'{name}.jsonl')
    shutil.copyfile(a.sft / 'split.json', a.out / 'split.json')
    for name, entries in [('train', existing + corrections), ('all', all_rows + corrections), ('trials', results)]:
        (a.out / f'{name}.jsonl').write_text(''.join(json.dumps(x, ensure_ascii=False) + '\n' for x in entries), encoding='utf-8')
    provenance = {'version': 'dagger-2', 'round': meta['round'], 'aggregate_train_sha256': digest((a.out / 'train.jsonl').read_bytes()), 'prior_aggregate': str(a.prior_aggregate) if a.prior_aggregate else None, 'plan_metadata_sha256': digest((a.plan / 'plan.json').read_bytes()), 'plan_sha256': digest((a.plan / 'samples.jsonl').read_bytes()),
                  'manifest_sha256': digest(a.manifest.read_bytes()), 'sft_train_sha256': digest((a.sft / 'train.jsonl').read_bytes()),
                  'sft_split_sha256': meta['sft_split_sha256'], 'corrections': len(corrections),
                  'replay_policy': f'sft-per-language-{replay_limit}-v1' if replay_limit is not None else 'full-sft', 'replay_rows': len(existing),
                  'round1_adapter': meta.get('round1_adapter'), 'stage_receipt_sha256': digest(a.stage_receipt.read_bytes()) if a.stage_receipt else None}
    (a.out / 'convert.json').write_text(json.dumps(provenance, indent=2) + '\n', encoding='utf-8')
    (a.out / 'INCOMPLETE').unlink()
    print(json.dumps(provenance, indent=2))


if __name__ == '__main__':
    main()
