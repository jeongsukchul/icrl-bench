"""Equal task-pair weighting, conditional intervals over pairs shared across seeds."""
import csv,sys,json,hashlib
import numpy as np
from common import ROOT,write,note
from results import rid,csvout,LINK
from e33_queries import ES,D
P=ROOT/'reports/E33'
SEEDS=(42,43,44)
METHODS={'G':'Gaussian','F':'FM'}
def digest(f):return hashlib.sha256(f.read_bytes()).hexdigest()

def aggregate():
    data=[]
    hashes={}
    for seed in SEEDS:
        path=ROOT/f'raw/E33-{seed}.npz'
        with np.load(path) as p:data.append(dict(p))
        hashes[path.name]=digest(path)
        assert data[-1]['seed']==seed and data[-1]['eval_seed']==ES
        for tag,m in METHODS.items():
            assert str(data[-1][tag+'_sha'])==digest(ROOT/f'models/E30-{seed}/models/{m.lower()}/model.msgpack')
    names=list(data[0]['names'])
    rows=[];by=[];stats=[]
    for split in ('ID','OOD','archive'):
        q=data[0][split+'_q']
        for d in data:
            for suffix in ('_q','_x'):
                np.testing.assert_array_equal(data[0][split+suffix],d[split+suffix])
        keys={'all':q[:,7]==1,'old':q[:,7]==5,'no_revisit':(q[:,7]==5)&(q[:,8]==1)}
        for method,m in METHODS.items():
            pred=np.stack([d[split+'_'+method] for d in data])
            assert (pred[:,4]==0).all()
            # Each adjacent pair of rows contains A-only and B-only dangerous positions.
            assert np.array_equal(q[::2,:2],q[1::2,:2]) and (q[::2,6]==1).all() and (q[1::2,6]==-1).all()
            crossed=(pred[:,:,::2]+pred[:,:,1::2])
            plus=['cross_'+n for n in names]
            xy=np.stack([d[split+'_'+method+'_coverage'] for d in data])
            full=np.concatenate([.5+.5*np.sign(pred),.5+.5*np.sign(np.repeat(crossed,2,axis=-1)),xy,
                                 (pred[:,8:9]==0)],axis=1)
            labels=names+plus+['map_danger','map_safe','map_tie']
            for group,mask in keys.items():
                # Revisit filtering must keep both directions of each matched contrast.
                if group=='no_revisit':mask=np.repeat(mask[::2]&mask[1::2],2)
                for k in range(20):
                    ix=np.where(mask&(q[:,1]==k))[0]
                    if not len(ix):continue
                    pairs=np.unique(q[ix,0])
                    z=np.stack([full[:,:,ix[q[ix,0]==t]].mean(-1) for t in pairs],1)*100
                    assert (z[:,:,4]==50).all()
                    base=dict(split=split,method=m,subset=group,k=k+1,pairs=len(pairs),queries=len(ix))
                    rows.append(dict(**base,**dict(zip(labels,z.mean((0,1))))))
                    for s,v in zip(SEEDS,z.mean(1)):by.append(dict(**base,seed=s,**dict(zip(labels,v))))
                    if k!=19:continue
                    ci_names=labels.copy()
                    extra=[]
                    for a,b in [('e','scalar'),('joint','scalar'),('joint','e'),('joint','joint_swap'),('h','h_swap'),
                                ('e','e_swap'),('map','map_swap'),('joint','map'),('h','scalar'),('map','scalar'),
                                ('map_danger','map_safe')]:
                        ci_names.append(a+'_minus_'+b)
                        extra.append(z[:,:,labels.index(a)]-z[:,:,labels.index(b)])
                    values=np.concatenate([z,np.stack(extra,-1)],axis=2)
                    rng=np.random.default_rng(ES)
                    weights=rng.multinomial(len(pairs),np.ones(len(pairs))/len(pairs),size=5000)/len(pairs)
                    ci=np.quantile(weights@values.mean(0),[.025,.975],axis=0)
                    for lab,v,l,h in zip(ci_names,values.mean(1).T,*ci):
                        stats.append(dict(**base,metric=lab,mean=v.mean(),lo=l,hi=h,s42=v[0],s43=v[1],s44=v[2]))
    csvout(P/'by_seed.csv',by)
    csvout(P/'metrics.csv',rows)
    csvout(P/'intervals.csv',stats)
    write(P/'hashes.json',**hashes)
    for r in rows:
        if r['k']==20 and r['subset']!='all':
            print(*[r[t] for t in ('split','method','subset','pairs','queries')],*[f'{r[t]:.2f}' for t in names+['map_danger','map_safe']])

def read(name):
    with (P/(name+'.csv')).open() as f:return list(csv.DictReader(f))
def jobs33():
    records=read('by_seed')
    for m in METHODS.values():
        for s in SEEDS:
            logs=[{'episode':k,'ID/episode':k,'OOD/episode':k} for k in range(1,21)]
            for entry in records:
                if entry['method']!=m or entry['split']=='archive' or int(entry['seed'])!=s:continue
                row=logs[int(entry['k'])-1]
                prefix=entry['split']+'/'+entry['subset']+'_'
                for field,v in entry.items():
                    if field not in ('split','method','subset','seed','k'):
                        row[prefix+field+('' if field in ('queries','pairs') else '_pct')]=float(v)
            for row in logs:
                for name in ('ID','OOD'):
                    for key in ('all','old','no_revisit'):
                        for v in ('pairs','queries'):row.setdefault(f'{name}/{key}_{v}',0)
            cfg=dict(experiment_id='E33',comparison_suite='family-1218-E33',comparison_variable='method',
                     baseline='Gaussian',method=m,task='DarkPoint',seed=s,eval_seed=ES,retained_history=True,
                     K=20,H=75,attempt=1,pairs_per_split=128,maps_per_history=128,cohort='matched replay',
                     training_budget='frozen models, readouts only 1200 updates, open loop actions',
                     units='percent',data_sha256=hashlib.sha256(json.dumps(logs,sort_keys=True).encode()).hexdigest())
            yield dict(id=rid('E33',m,s),name=f'E33 · {m} · s{s}',job_type='diagnostic',
                       group='E33 · DarkPoint same position',config=cfg,
                       tags=['family-1218','same-position','icrl-comparison','E33',m]),logs

def upload():
    import publish as wb
    wb.ROOT=ROOT
    wb.DEST=ROOT/'reports/wandb'
    client=wb.connect()
    client[0].require('core')
    for meta,rows in jobs33():wb.publish(client,meta,rows)

if __name__=='__main__':
    if sys.argv[1]=='collect':aggregate()
    if sys.argv[1]=='upload':upload()
