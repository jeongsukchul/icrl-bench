"""Episode diagnostics and paired factorial contrasts for E34."""
import sys,csv,hashlib,json
import numpy as np
from common import ROOT,write,note
from e34_data import D,ES,MODELS,NAMES,SEEDS
from results import rid,csvout,LINK
P=ROOT/'reports/E34'
KINDS=('old','future','near','all')
SPLITS=('ID','OOD')
METRICS=('accuracy','brier','risk','safe','ties')
WEIGHTS={'Alignment':[-.5,.5,-.5,.5,0,0,0],'Storage':[-.5,-.5,.5,.5,0,0,0],
         'Interaction':[1,-1,-1,1,0,0,0],'Memory-Centroid':[0,0,1,0,-1,0,0],
         'Memory-Swap':[0,0,1,0,0,0,-1],'Both-Memory':[0,0,-1,1,0,0,0],
         'Both-Base':[-1,0,0,1,0,0,0],'Align-Base':[-1,1,0,0,0,0,0],
         'Memory-Base':[-1,0,1,0,0,0,0]}
def read(n):
    with (P/(n+'.csv')).open() as f:return list(csv.DictReader(f))
def measure(cnt):
    hit,safe=np.moveaxis(cnt.astype('d')/128,-1,0)
    return np.stack([50+50*np.sign(hit-safe),((1-hit)**2+safe**2)*.5,100*hit,100*safe,100*(hit==safe)],-1)
def collect():
    ds=[];hashes={}
    for s in SEEDS:
        p=ROOT/f'raw/E34-{s}.npz'
        hashes[p.name]=hashlib.sha256(p.read_bytes()).hexdigest()
        with np.load(p) as r:ds.append(dict(r))
        assert ds[-1]['seed']==s and list(ds[-1]['methods'])==list(NAMES)
    rows=[];by=[];contr=[]
    for sp in SPLITS:
        for tag in MODELS:
            goals=np.stack([r[sp+'_'+tag+'_goal'].mean(1) for r in ds])
            val=np.stack([r[tag+'_val'] for r in ds])
            end=np.concatenate([val[:,-1],val[:,0,0:1],val[:,-1,2:3]],1)
            for kind in KINDS:
                name=sp+'_'+kind+'_q'
                q=ds[0][name]
                for r in ds:np.testing.assert_array_equal(q,r[name])
                stats=measure(np.stack([r[sp+'_'+tag+'_'+kind] for r in ds]))
                for k in range(20):
                    ids=np.flatnonzero(q[:,1]==k)
                    if not len(ids):continue
                    pairs,beg,count=np.unique(q[ids,0],return_index=True,return_counts=True)
                    assert (np.diff(q[ids,0])>=0).all() and (count%2==0).all()
                    values=np.add.reduceat(stats[:,:,ids,:],beg,axis=2)/count[None,None,:,None]
                    base=dict(split=sp,model=tag,subset=kind,k=k+1,pairs=len(pairs),queries=len(ids))
                    means=values.mean(2)
                    desc=np.concatenate([means,goals[:,:,k,None],end],axis=-1)
                    fields=METRICS+('goal_m','val_original','val_align')
                    for idx,arm in enumerate(NAMES):
                        row=dict(**base,arm=arm)
                        rows.append(dict(**row,**dict(zip(fields,desc[:,idx].mean(0)))))
                        for seed,vec in zip(SEEDS,desc[:,idx]):
                            by.append(dict(**row,seed=seed,**dict(zip(fields,vec))))
                    if (kind,k) not in [('future',5),('near',5),('old',19)]:continue
                    w=np.random.default_rng(ES).multinomial(len(pairs),[1/len(pairs)]*len(pairs),size=5000)/len(pairs)
                    for label,coef in WEIGHTS.items():
                        delta=np.einsum('a,sapv->spv',coef,values)
                        ci=np.quantile(w@delta.mean(0),[.025,.975],axis=0)
                        extra=np.einsum('a,sav->sv',coef,desc[:,:,5:]).mean(0)
                        for metric,v,lo,hi in zip(METRICS,delta.mean(1).T,*ci):
                            contr.append(dict(**base,effect=label,metric=metric,mean=v.mean(),lo=lo,hi=hi,
                                             s42=v[0],s43=v[1],s44=v[2],goal_change=extra[0],loss_change=extra[1]))
    csvout(P/'metrics.csv',rows)
    csvout(P/'by_seed.csv',by)
    csvout(P/'contrasts.csv',contr)
    write(P/'hashes.json',**hashes)
    for r in rows:
        if (r['subset'],r['k']) in [('future',6),('old',20)]:
            print(r['split'],r['model'],r['subset'],r['arm'],*[round(r[k],4) for k in ('accuracy','brier','risk','safe','goal_m','val_original')])

def jobs34():
    data={(r['split'],r['model'],r['arm'],int(r['seed']),r['subset'],int(r['k'])):r for r in read('by_seed')}
    for tag,model in MODELS.items():
        for seed in SEEDS:
            with np.load(ROOT/f'raw/E34-{seed}.npz') as z:
                train=z[tag+'_train'].reshape(12,50,5,2).mean(1)
                val=z[tag+'_val']
            for i,arm in enumerate(NAMES):
                name=tag+arm
                logs=[]
                if i<5:
                    for step in range(13):
                        row={'train/updates':step*50,'val/original':float(val[step,i,0]),'val/alignment':float(val[step,i,1])}
                        if step:row.update({'train/original':float(train[step-1,i,0]),'train/alignment':float(train[step-1,i,1])})
                        logs.append(row)
                for k in range(1,21):
                    row={}
                    for sp in SPLITS:
                        row[sp+'/episode']=k
                        for group in KINDS:
                            r=data.get((sp,tag,arm,seed,group,k))
                            prefix=sp+'/'+group+'_'
                            for field in ('pairs','queries'):row[prefix+field]=int(r[field]) if r else 0
                            if r:
                                for field in METRICS:row[prefix+field]=float(r[field])
                                row[sp+'/goal_error_m']=float(r['goal_m'])
                    logs.append(row)
                cfg=dict(experiment_id='E34',comparison_suite='family-1218-E34',comparison_variable='method',
                         baseline=tag+'Base',method=name,model=model,arm=arm,seed=seed,eval_seed=ES,world_seed=2026122433,
                         task='DarkPoint',retained_history=True,K=20,H=75,attempt=1,pairs_per_split=128,
                         updates=0 if i>=5 else 600,source='Memory' if arm=='Swap' else 'E30',batch=64,
                         alignment_weight=.5 if i in (1,3) else 0.,maps_per_history=128,optimizer='AdamW',lr=.0003,
                         training_budget='E33 replay, no policy updates',data_sha256=hashlib.sha256(json.dumps(logs,sort_keys=True).encode()).hexdigest())
                yield dict(id=rid('E34',name,seed),name=f'E34 · {name} · s{seed}',job_type='diagnostic',
                      group='E34 · DarkPoint observed alignment',config=cfg,
                      tags=['family-1218','observed-alignment','icrl-comparison','E34',name,model]),logs

def upload():
    import publish as wb
    wb.ROOT=ROOT
    wb.DEST=ROOT/'reports/wandb'
    client=wb.connect()
    client[0].require('core')
    for meta,rows in jobs34():wb.publish(client,meta,rows)
if __name__=='__main__':{'upload':upload,'collect':collect}[sys.argv[1]]()
