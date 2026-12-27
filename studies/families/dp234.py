"""E234. Local-to-device capture and paired replay on original DarkPoint."""
import json,os,sys,time
from itertools import product
import numpy as np
from seed_handoff import M,SEEDS,SPLITS,ROOT,REPO,out,modeldir,digest,raw,log,write,prefix,stamp,F,G,tag
from cross_recheck import training
D=out(234)
PLAN=REPO/'research/protocols/20261221_darkpoint_handoff.md'
ES=2026124178
def file(s,d,t,sp):
    return raw(234,s,'Collect'+d if not t else tag(s,d,d,t),sp)
def cases():return product(SEEDS,M,(0,*SEEDS),SPLITS)
def register():
    assert not (D/'manifest.json').exists()
    write(D/'manifest.json',experiment_id='E234',task='DarkPoint',reference=178,methods=M,seeds=SEEDS,baseline='ASTEROID',
          comparison_suite='DarkPoint seed handoff',comparison_variable='recipient training seed',training_budget='frozen',attempts=1,
          eval_seed=ES,K=20,H=75,trials_per_split=256,retained_history=True,protocol=digest(PLAN),runner=digest(__file_path__),
          tags=['paired-eval','frozen','heuristic-switch','seed-crossover'],heuristic='[mixed · includes heuristic] [heuristic] at evaluation, switch once after the first successful episode',
          expected=[file(*j).name for j in cases()],report='E234.md',trigger='72 arrays verified',wandb='http://127.0.0.1:8080/sukchul/icrl-bench',
          weights={f'{s}/{m}':json.loads((out(213)/'weights.json').read_text())[f'{s}/{m}'] for s,m in product(SEEDS,M)})
__file_path__=REPO/'studies/families/dp234.py'
def guard():
    for p in (ROOT,REPO,D,ROOT.parent,ROOT.parent/'transfer_interventions_1217'):
        if (p/'STOP').exists() or (p/'PAUSE').exists():raise SystemExit(8)
    if (REPO/'research/PAUSE_AUTONOMY').exists():raise SystemExit(8)
    cfg=json.loads((D/'manifest.json').read_text())
    assert cfg['protocol']==digest(PLAN)==digest(D/'registered.md') and cfg['runner']==digest(__file_path__)
    return cfg
def worker(methods):
    from suite_run import Replay,Capture,make,load_model
    import jax
    cfg=guard()
    assert jax.default_backend()=='gpu' and len(jax.devices())==1 and 'A6000' in jax.devices()[0].device_kind
    g=make(178,42)
    uuid=os.environ['CUDA_VISIBLE_DEVICES']
    for d in methods:
        assert d in M
        params={}
        for s in SEEDS:
            p=modeldir(178,s)/(d+'.msgpack')
            assert digest(p)==cfg['weights'][f'{s}/{d}']
            params[s]=load_model(p,training(178))
        capture=g.make_roll(Capture(g,d),False)
        replay=g.make_roll(Replay(g,d),False)
        for s,sp in product(SEEDS,SPLITS):
            for t in (0,s,*(v for v in SEEDS if v!=s)):
                guard()
                path=file(s,d,t,sp)
                if path.exists():
                    with np.load(path) as f:assert f['uuid']==uuid and f['protocol']==cfg['protocol']
                    continue
                start=time.monotonic()
                if t:
                    with np.load(file(s,d,0,sp)) as f:ref=dict(f)
                    actions=ref['actions'].reshape(256,1500,2)
                pieces=[]
                for u in (0,128):
                    ix=np.arange(u,u+128)
                    par=(params[t],actions[ix]) if t else params[s]
                    pieces.append((replay if t else capture)(par,sp,ix,20,0,ES+u))
                r,c,y,l,a,tokens=tuple(map(np.concatenate,zip(*pieces)))
                assert np.isfinite(a).all() and np.isfinite(tokens).all()
                mask=prefix(y)
                tokens[~mask]=0
                a[~mask]=0
                data=dict(reward=r,cost=c,success=y,length=l,stamp=stamp(tokens),common=mask,actions=a)
                if t:
                    for k in ('stamp','common','actions'):np.testing.assert_array_equal(data[k],ref[k])
                    for k in F:np.testing.assert_array_equal(data[k][mask],ref[k][mask])
                    del data['actions']
                guard()
                write(path,seed=s,method=d,recipient_seed=t,split=sp,protocol=cfg['protocol'],eval_seed=ES,uuid=uuid,
                      seconds=time.monotonic()-start,**{k:g.sets[sp][k] for k in G},**data)
                log(f'E234 {path.name} {time.monotonic()-start:.1f}s')
if __name__=='__main__':
    if sys.argv[1]=='register':register()
    else:worker(sys.argv[1:])
