"""Freeze training-only native-token calibration, without tokenization or reward selection."""
import argparse, collections, gzip, hashlib, json, random, sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from quantization.prepare import sha, atomic_json
from sft.ds_exclusion_check import verify
from sft.ds_identity import IdentityMap


def rows(path):
    with open(path) as f: return [json.loads(s) for s in f if s.strip()]


def sample(workdir, data, identity, out, count=2048, length=2048, seed=1234):
    W, data, identity, out = map(lambda p:Path(p).resolve(), (workdir,data,identity,out))
    if data.name != 'ds-full1-20261110c': raise ValueError('Only approved dataset version accepted')
    if out.exists(): raise ValueError('Calibration output must not exist')
    train, val, mini = (rows(data/f'{s}.jsonl') for s in ('train','val','val_mini'))
    if {e['group'] for e in train} & {e['group'] for e in val+mini}: raise ValueError('Episode split overlap')
    problems = verify(W, identity, train, {'train':train, 'val':val})
    if problems: raise ValueError(f'Exclusion/split failure: {problems[:3]}')
    ident=IdentityMap.load(identity)
    files=[data/n for n in ('train.jsonl','val.jsonl','val_mini.jsonl','split.json','convert.json')]
    files += [identity,W/'configs/swemera-exclusion.json',W/'configs/heldout-v1.json', W/'configs/grpo-split.json',W/'datagen/tasks/REGISTRY.jsonl']
    hashes={str(p.relative_to(W)):sha(p) for p in files}
    dataset_hash=hashlib.sha256(json.dumps(hashes,sort_keys=True).encode()).hexdigest()
    by_task=collections.defaultdict(list)
    for e in train: by_task[e['task']].append(e)
    rng=random.Random(seed); tasks=sorted(by_task); rng.shuffle(tasks)
    selected=[]; seen=set(); record_hashes={}; offsets=collections.defaultdict(list)
    # Balanced task rounds; each task gets at most one extra sample.
    attempts=0
    while len(selected)<count:
        task=tasks[len(selected)%len(tasks)]
        e=rng.choice(by_task[task]); rel=e['record_file']; path=(data/'records'/rel).resolve()
        if not path.is_relative_to(data/'records'): raise ValueError('Record path escapes dataset')
        if rel not in record_hashes: record_hashes[rel]=sha(path)
        # Reservoir selection of eligible calls bounds persistent memory to one call.
        chosen=None; eligible=0
        with gzip.open(path,'rt') as f:
            for line in f:
                r=json.loads(line); ids=r['prompt_ids']+r['completion_ids']
                if len(ids)>=length:
                    eligible+=1
                    if rng.randrange(eligible)==0: chosen=(r,ids)
        if chosen is None: raise ValueError('Episode has no full native-ID window: '+rel)
        r,ids=chosen; maximum=len(ids)-length
        band=len(selected)%3
        lo=maximum*band//3; hi=maximum*(band+1)//3
        offset=rng.randint(lo,hi); window=ids[offset:offset+length]
        digest=hashlib.sha256(json.dumps(window,separators=(',',':')).encode()).hexdigest()
        attempts+=1
        if attempts>count*100: raise ValueError('Insufficient distinct windows')
        if digest in seen: continue
        if len(window)!=length or any(type(x)!=int or x<0 for x in window): raise ValueError('Invalid native IDs')
        seen.add(digest)
        selected.append({'dataset_sha256':dataset_hash,'split':'train','train_sha256':hashes[str((data/'train.jsonl').relative_to(W))], 'task':task,'repo':e['repo'],'repo_canonical':ident.canon(e['repo']),'repo_network':ident.root(e['repo']),'episode':e['group'],'call_idx':r['call_idx'],'source_file':str(path.relative_to(W)),'source_sha256':record_hashes[rel], 'token_offset':offset,'input_ids':window,'input_ids_sha256':digest,'offset_band':band})
        offsets[(rel,r['call_idx'])].append(offset)
    overlaps=sum(abs(a-b)<length for values in offsets.values() for i,a in enumerate(values) for b in values[i+1:])
    prefixes=collections.Counter(tuple(r['input_ids'][:128]) for r in selected)
    out.mkdir(parents=True)
    with open(out/'windows.jsonl','w') as f:
        for r in selected: f.write(json.dumps(r,separators=(',',':'))+'\n')
    atomic_json(out/'manifest.json',{'format':1,'seed':seed,'count':count,'length':length,'inputs':hashes,'dataset_sha256':dataset_hash,'record_hashes':record_hashes,'windows_sha256':sha(out/'windows.jsonl'),'sampler_sha256':sha(Path(__file__)),'task_counts':dict(collections.Counter(r['task'] for r in selected)),'duplicate_windows':0,'duplicate_prefix_extra':sum(v-1 for v in prefixes.values()),'overlapping_same_call_pairs':overlaps,'sampling':'task-balanced rounds; random episode; reservoir-uniform eligible call; rotating early/middle/late offset thirds; reject exact duplicate windows'})
    print(json.dumps({'windows':count,'tasks':len(tasks),'overlap_pairs':overlaps}),flush=True)

if __name__=='__main__':
    p=argparse.ArgumentParser(); p.add_argument('--workdir',required=True); p.add_argument('--data',required=True); p.add_argument('--identity',required=True); p.add_argument('--out',required=True); p.add_argument('--count',type=int,default=2048); p.add_argument('--length',type=int,default=2048); p.add_argument('--seed',type=int,default=1234); a=p.parse_args(); sample(**vars(a))
