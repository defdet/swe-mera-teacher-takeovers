"""Compare full precision per-episode NLL on identical recorded trunks."""
import argparse, hashlib, json, math
from pathlib import Path
p=argparse.ArgumentParser(); p.add_argument('baseline',type=Path);p.add_argument('merged',type=Path);p.add_argument('--beta',type=float,default=.1);a=p.parse_args()
def sha(p):
    h=hashlib.sha256()
    with p.open('rb') as f:
        for b in iter(lambda:f.read(4<<20),b''):h.update(b)
    return h.hexdigest()
def read(d):
    log=json.loads((d/'eval_log.json').read_text()); assert log['status']=='ok' and not log['episodes_incomplete'] and log['data']['drift_tokens']==0
    records={x['id']:x for x in map(json.loads,(d/'rewards.jsonl').read_text().splitlines())}
    trunks={x['id']:x for x in log['trunk_log']}; assert len(trunks)==len(log['trunk_log']) and all(x['ok'] for x in trunks.values())
    return log,records,trunks
l,r,t=read(a.baseline); m,s,u=read(a.merged)
assert set(r)==set(s) and set(t)==set(u)
for ep in r:
    assert r[ep]['reward']==s[ep]['reward'] and r[ep]['loss_tokens']==s[ep]['loss_tokens']
    assert sha(Path(r[ep]['record_file']))==sha(Path(s[ep]['record_file']))
for k in t:
    assert all(t[k][x]==u[k][x] for x in ('ep','N','rows'))
assert all(l['data'][k]==m['data'][k] for k in ('episodes','trunks','loss_tokens','completion_tokens','drift_tokens'))
result={}
for ep in sorted(r):
    x=math.fsum(v['nll_sum'] for v in t.values() if v['ep']==ep); y=math.fsum(v['nll_sum'] for v in u.values() if v['ep']==ep)
    result[ep]={'reward':r[ep]['reward'],'baseline_nll':x,'merged_nll':y,'delta':y-x,'beta_abs_delta':a.beta*abs(y-x),'record_sha256':sha(Path(r[ep]['record_file']))}
pos=next(x for x in result.values() if x['reward']==1); neg=next(x for x in result.values() if x['reward']==0)
margin_delta=-(pos['delta']-neg['delta'])
out={'baseline_eval_sha256':sha(a.baseline/'eval_log.json'),'merged_eval_sha256':sha(a.merged/'eval_log.json'),'episodes':result,'beta':a.beta,'preference_margin_delta':margin_delta,'beta_abs_preference_margin_delta':a.beta*abs(margin_delta),'absolute_gate_0_05':max(x['beta_abs_delta'] for x in result.values())<=.05,'margin_gate_0_05':a.beta*abs(margin_delta)<=.05}
print(json.dumps(out,indent=2));
