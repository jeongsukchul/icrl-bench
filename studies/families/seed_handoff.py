"""E233. Replay only. Use the E214 action tape and original batch order."""
from itertools import product
import json, sys, time
import numpy as np
from cross_suite import A, SPLITS, SEEDS, cell, digest, out, raw, modeldir, ROOT, REPO, write
from cross_recheck import guard as old_guard, training
from cross_success import prefix, stamp

E=233
D=out(E)
PLAN=REPO/'research/protocols/20261221_seed_handoff.md'
M=('DPT',A,'FM')
ES=2026124179
LOG=ROOT.parent/'RESEARCH.log'
F=('reward','success','cost','length')
G=('world','keys','budget')
def log(msg):
    line=time.strftime('%Y-%m-%d %H:%M:%S KST')+' | '+msg
    with LOG.open('a') as f:print(line,file=f)
    print(line,flush=True)

def jobs():
    for s,d in product(SEEDS,M):
        for m in M:yield s,d,m,s
        for t in SEEDS:
            if t!=s:yield s,d,d,t

def tag(s,d,m,t):
    return d+'To'+m+('Same' if s==t else 'Plus'+str((t-s)%3))

def dest(s,d,m,t,sp):
    return raw(E,s,tag(s,d,m,t),sp)

def guard():
    old_guard(214)
    if (D/'PAUSE').exists() or (REPO/'research/PAUSE_AUTONOMY').exists():raise SystemExit(8)
    cfg=json.loads((D/'manifest.json').read_text())
    assert cfg['protocol']==digest(PLAN)==digest(D/'registered.md')
    assert cfg['sources']==[digest(out(214)/x) for x in ('check.json','weights.json')]
    assert cfg['runner']==digest(REPO/'studies/families/seed_handoff.py')
    return cfg['protocol']

def reference(s,d,m,sp):
    p=cell(214,s,d,m,sp)
    assert digest(p)==json.loads((out(214)/'check.json').read_text())['sha256'][p.name]
    with np.load(p) as f:x=dict(f)
    assert (x['seed'],x['donor'],x['method'],x['split'],x['eval_seed'])==(s,d,m,sp,ES)
    np.testing.assert_array_equal(prefix(x['success']),x['common'])
    return x

def save(s,d,m,t,sp,ref,data):
    dst=dest(s,d,m,t,sp)
    write(dst,seed=s,donor=d,method=m,recipient_seed=t,split=sp,eval_seed=ES,protocol=guard(),
          **{k:ref[k] for k in (*G,'stamp','common')},**{k:data[k] for k in F})

def register():
    assert not (D/'manifest.json').exists()
    write(D/'manifest.json',experiment='E233',comparison_suite='DarkPointCorners seed handoff',
          baseline=A,comparison_variable='same method, change recipient training seed',
          methods=M,seeds=SEEDS,attempts=1,eval_seed=ES,K=20,H=75,trials_per_split=256,
          training_budget='E179 frozen; zero updates and labels',retained_history=True,
          protocol=digest(PLAN),runner=digest(REPO/'studies/families/seed_handoff.py'),
          sources=[digest(out(214)/x) for x in ('check.json','weights.json')],
          tags=['paired-eval','frozen','heuristic-switch','seed-crossover'],
          heuristic='[mixed · includes heuristic] [heuristic] switch once after the first successful episode',
          expected=[dest(*j,sp).name for j in jobs() for sp in SPLITS],trigger='90 arrays + 3 identity checks',
          report='E233.md',wandb='http://127.0.0.1:8080/sukchul/icrl-bench')
    for s,d,m,t in jobs():
        if t==s:
            for sp in SPLITS:
                ref=reference(s,d,m,sp)
                save(s,d,m,t,sp,ref,ref)
    log('E233 registered · In E214 the ranking differed by collection history. Tests whether swapping only the model within the same method also makes a difference. 54 existing verified, 36 new pending. No new training.')

def run():
    guard()
    from suite_run import Replay, make, load_model
    import jax
    assert jax.default_backend()=='gpu' and len(jax.devices())==1 and 'V100' in jax.devices()[0].device_kind
    weights=json.loads((out(214)/'weights.json').read_text())
    g=make(179,42)
    for m in M:
        roll=g.make_roll(Replay(g,m),False)
        for t in SEEDS:
            path=modeldir(179,t)/(m+'.msgpack')
            assert digest(path)==weights[f'{t}/{m}']
            params=load_model(path,training(179))
            pairs=([(42,'ID')] if t==42 else [])+[(s,sp) for s,sp in product(SEEDS,SPLITS) if s!=t]
            for s,sp in pairs:
                guard()
                marker=D/('identity-'+m+'.json')
                dst=dest(s,m,m,t,sp)
                if (marker if s==t else dst).exists():continue
                tic=time.monotonic()
                ref=reference(s,m,m,sp)
                for k in G:np.testing.assert_array_equal(ref[k],g.sets[sp][k])
                mask=ref['common']
                assert not ref['actions'][~mask].any()
                a=ref['actions'].reshape(256,1500,2)
                pieces=[]
                for u in (0,128):
                    ix=np.arange(u,u+128)
                    pieces.append(roll((params,a[ix]),sp,ix,20,0,ES+u))
                r,c,y,l,tape,tokens=tuple(map(np.concatenate,zip(*pieces)))
                assert np.isfinite(tape).all() and np.isfinite(tokens).all()
                np.testing.assert_array_equal(tape[mask],ref['actions'][mask])
                tokens[~mask]=0
                np.testing.assert_array_equal(stamp(tokens),ref['stamp'])
                np.testing.assert_array_equal(prefix(y),mask)
                data=dict(reward=r,cost=c,success=y,length=l)
                for k,v in data.items():
                    select=slice(None) if s==t else mask
                    np.testing.assert_array_equal(v[select],ref[k][select])
                if s==t:
                    write(marker,method=m,protocol=guard(),seed=s,split=sp,source=digest(cell(214,s,m,m,sp)))
                    log(f'E233 {m} seed 42 ID 256 maps · all-episode replay of the same model matches')
                else:
                    save(s,m,m,t,sp,ref,data)
                    n=len(list((ROOT/'raw').glob('E233-*Plus*.npz')))
                    log(f'E233 {n}/36 · {m} {s}→{t} {sp} · shared history matches · {time.monotonic()-tic:.1f}Seconds')
if __name__=='__main__':
    if sys.argv[1]=='register':register()
    elif sys.argv[1]=='1':run()
