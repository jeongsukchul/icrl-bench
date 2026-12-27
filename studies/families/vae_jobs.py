"""E125 local logs. Existing E123 training runs are linked, not uploaded twice."""
import json,time,sys
import numpy as np
from vae_spec import *
from shape_publish import package,LINK
from reward_transfer import PLAN as OLD

def train_paths(e,s):
    for v,h in models(e):
        if v=='Raw':continue
        yield name(e,v,h),file(e,s,v,h),v,h
    for v in CODECS:
        yield name(e,v,'Codec'),file(e,s,v,'Codec'),v,'Codec'

def wrap(e,s,m,v,h,kind,rows):
    steps=4000 if h=='Codec' else 2000
    meta,_=package('E125','Context VAE',TASK[e]+'RawGaussian',m,s,rows,
        environment=TASK[e],context=v,head=h,eval_seed=ES,K=20,H=75,trials_per_split=256,
        evaluation_protocol=PLAN.name,protocol_sha=digest(PLAN),retained_history=True,sources=list(SOURCES),draws=32)
    if kind=='train':meta['id']+='fit'
    meta['job_type']=kind
    meta['config'].update(comparison_suite='Context-E125',comparison_variable='context_codec',
                          updates=steps,training_budget=f'{steps} x 64, final weights',
                          codec_seed=s+1000 if v in CODECS else None,codec_dim=width(e,v),beta=.01 if 'VAE' in v else 0)
    meta['tags']+=['full-history','context-vae',TASK[e],v,h]
    return meta,rows

def jobs(stage='all',partial=False):
    guard()
    for e,s in itertools.product(TASK,SEEDS):
        if stage!='diag':
            for m,p,v,h in train_paths(e,s):
                if partial and not p.with_suffix('.json').exists():continue
                data=json.loads(p.with_suffix('.json').read_text())
                assert data['sha']==digest(p) and data['protocol']==digest(PLAN)
                rows=data['rows']
                assert len(rows)==(40 if h=='Codec' else 20) and rows[-1]['train/updates']==len(rows)*100
                yield wrap(e,s,m,v,h,'train',rows)
        if stage!='train':
            for v,h in models(e):
                m=name(e,v,h)
                paths={sp:raw(E,s,m,sp) for sp in SPLITS}
                if partial and not all(p.exists() for p in paths.values()):continue
                rows=[dict(phase=i) for i in range(3)]
                for sp,p in paths.items():
                    with np.load(p) as f:
                        assert f['protocol']==digest(PLAN) and f['method']==m and f['seed']==s
                        for src in SOURCES:
                            tag=sp+'/'+src+'/'
                            for i,r in enumerate(rows):
                                a=f[f'{src}_stats{i}']
                                if i==2:a=a[f[src+'_valid_late']]
                                r[tag+'n']=len(a)
                                if not len(a):continue
                                for k,x in zip(f['columns'],a.mean(0)):
                                    r[tag+k]=float(x)
                yield wrap(e,s,m,v,h,'diagnostic',rows)

if __name__=='__main__':
    from e40_stream import main
    def pending():
        for meta,rows in jobs('all',True):
            if not (ROOT/'reports/wandb'/(meta['id']+'.json')).exists():yield meta,rows
    for _ in range(150):
        main(pending)
        if len(list((ROOT/'reports/wandb').glob('fam1218e125*.json')))==216:break
        time.sleep(12)
