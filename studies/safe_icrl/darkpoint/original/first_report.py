"""Keep E06 separate from the 20-episode study. Bootstrap paired tasks."""
from report import publish,table
from spec import *
from check_worlds import index
import hashlib
def digest(p):return hashlib.sha256(Path(p).read_bytes()).hexdigest()
def load(f):
    with np.load(f) as r:
        assert (int(r['K']),int(r['H']),int(r['environment_K']),int(r['eval_seed']))==(1,75,20,2026121921)
        assert r['source']==digest('first.py') and r['common_source']==digest('rollout.py')
        methods=list(map(str,r['names']))
        b=r['budgets']
        y=np.stack((r['reward'],r['cost'],100.*(r['cost']>b[None,None,:])),-1)
        assert y.shape==(5,4,N,3)
        return list(methods),y.mean(1),[r[k] for k in ('layouts','budgets','seeds','noise','blind','ids')]
def log_one(s):
    from mirror import wandb,entity,PROJECT,settings
    with wandb.init(entity=entity,project=PROJECT,id=f'ict1217first{s}',resume='allow',name=f'DarkPoint-first-noise-{s}',group='darkpoint-noise-1217',settings=settings,mode='online',dir=str(ROOT/'logs'),save_code=False,config=dict(seed=s,eval_seed=2026121921,K=1,environment_K=20,H=75,draws=4,tasks=N)) as run:
        for step,sp in enumerate(SPLITS):
            if run.step>step:continue
            labels,y,_=load(ROOT/'first'/str(s)/(sp+'.npz'))
            row={sp+'/episode':1}
            for m,v in zip(labels,y.mean(1)):
                for key,x in zip(('R','C','V_pct','R_sum','C_sum','C_avg','V_prefix_pct'),v[[0,1,2,0,1,1,2]]):row[sp+'/'+m+'/'+key]=float(x)
            run.log(row)
def report():
    text=['# E06 · First-episode-only comparison','',
          'Evaluation 2026121921. 256 tasks each for ID and OOD. H=75, limited to the first episode of the existing K=20 environment, with empty prior history. Four draws were each rolled out and then averaged within the same task. In each column the first-episode and cumulative values are identical. V is the fraction with C>B in each rollout.',
          'It compares tape, selected from a fixed 16; iid, drawn independently every time; the nearest-neighbor projection of each; and blind, an independent valid goal. [Pre-registered criteria](../../../../research/protocols/20261217_noise.md) · [By seed and budget](first_seeds.csv) · [Per-task raw data](../first/)','']
    w=np.random.default_rng(2026121922).multinomial(N,np.ones(N)/N,10000)/N
    records=[];prev=None
    for sp in SPLITS:
        data={};common=None
        for f in sorted((ROOT/'first').glob('4?/'+sp+'.npz')):
            names,a,worlds=load(f);s=int(f.parent.name)
            if common is None:common=worlds
            for x,y in zip(worlds,common):np.testing.assert_array_equal(x,y)
            data[s]=a
            b=worlds[1]
            for i,m in enumerate(names):
                for band in range(4):
                    take=np.ones(N,bool) if band==0 else np.digitize(b,[10+40/3,10+80/3])==band-1
                    r,c,v=a[i,take].mean(0)
                    records.append(dict(split=sp,seed=s,method=m,band=band if band else 'all',tasks=int(take.sum()),k=1,R=r,C=c,V_pct=v,R_sum=r,C_sum=c,C_avg=c,V_prefix_pct=v))
        if not data:continue
        keys=index(common[0])
        if prev is not None:assert not any(u&v for u,v in zip(prev,keys))
        prev=keys
        for ref in ('goal_42','reference_42','inference_42'):
            for part in SPLITS:
                f=OUT/ref/f'{part}.npz'
                if f.exists():
                    with np.load(f) as refdata:assert not any(u&v for u,v in zip(keys,index(refdata['layouts'])))
        text+=['## '+sp+' · training seeds '+', '.join(map(str,data)),'','|Input|R = ΣR|C = ΣC = mean C|V = cumulative V %|','|---|---:|---:|---:|']
        y=np.stack(list(data.values()))
        for m,(r,c,v) in zip(names,y.mean((0,2))):text.append(f'|{m}|{r:.3f}|{c:.3f}|{v:.3f}|')
        text+=['','|Contrast|ΔR|ΔC|ΔV %p|Per-seed ΔV %p|','|---|---:|---:|---:|---|']
        for left,right in [('iid','blind'),('iid','iid_project'),('iid_project','blind'),('tape','iid'),('tape','tape_project'),('tape_project','blind')]:
            diff=y[:,names.index(left)]-y[:,names.index(right)]
            per=diff.mean(0)
            ci=np.vstack((per.mean(0),np.quantile(w@per,[.025,.975],0))).T
            stat='|'.join(f'{u:+.3f} [{lo:+.3f}, {hi:+.3f}]' for u,lo,hi in ci)
            effects=', '.join(f'{z:+.2f}' for z in diff.mean(1)[:,2])
            text.append(f'|{left} − {right}|{stat}|{effects}|')
        text+=['','The interval is a 95% interval from resampling the 256 tasks in pairs 10,000 times. It does not include the population uncertainty of training seeds.','']
    table('first_seeds.csv',records)
    publish('first.md','\n'.join(text))
if __name__=='__main__':
    import sys
    if len(sys.argv)>1:log_one(int(sys.argv[1]))
    else:report()
