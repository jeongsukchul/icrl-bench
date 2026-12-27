"""Per-arm causal checks and paired statistics on the full task population."""
import hashlib, json, time
from functools import lru_cache
from itertools import product
import numpy as np
from results import curves, csvout, SPLITS, LINK
from shape_publish import package, report
from e49_specs import *

def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()

def job(s,label,kind,rows):
    meta,_=package('E49','History only','FM',label,s,rows,protocol=PROTOCOL.stem,
                  eval_seed=ES,K=K,H=H,trials_per_split=N,retained_history=True,
                  public_filter=False,frame_size=34,evidence_size=0,task='CRAX DarkPoint',
                  teacher='E30 Z frozen',nfe=16 if label.startswith('FM') else 0)
    meta['job_type']=kind
    meta['config'].update(comparison_variable='estimator_schedule',updates=rows[-1].get('train/updates',0),
                        training_budget='8014774 offline' if kind=='train' else 'frozen evaluation')
    return meta,rows

def train_job(s,a):
    d=model(s,a)
    info=json.loads((d/'fit.json').read_text())
    assert info['method']==a and info['new_simulator_steps']==0
    assert info['sampled_transitions']==info['selected_sampled_transitions']==8014774
    assert info['updates']==(814 if s==44 else 813)
    assert info['sha256']==digest(d/'model.msgpack')
    assert info['teacher_sha256']==digest(teacher(s)/'policy.msgpack')
    labels=json.loads((folder(s)/f'{a}-labels.json').read_text())
    assert labels['zero_evidence'] and labels['sha256']==info['archive_sha256']
    assert labels['protocol']==digest(PROTOCOL)==digest(OUT/'final_protocol.md')
    rows={}
    for line in (d/'metrics.jsonl').read_text().splitlines():
        v=json.loads(line)
        if v['stage']!='fit':continue
        row={'train/updates':v['updates'],'train/loss':v['loss'],'train/samples':v['sampled_transitions']}
        if v['validation']: row.update({'validation/'+k:w for k,w in v['validation'].items()})
        rows[v['epoch']]=row
    assert list(rows)==list(range(1,12)) and rows[11]['train/updates']==info['updates']
    return job(s,ARMS[a][0]+'Fit','train',list(rows.values()))

@lru_cache(None)
def verify(s,a,sp):
    with np.load(raw(s,a,sp)) as f:
        assert tuple(f['methods'])==ARMS[a] and f['eval_seed']==ES and f['seed']==s and f['split']==sp
        assert f['teacher']==digest(teacher(s)/'policy.msgpack')
        assert f['student']==digest(model(s,a)/'model.msgpack')
        assert f['source']==digest(REPO/'studies/families/e49_eval.py')
        r,c,l,b=[f[k] for k in ('reward','cost','length','budget')]
        assert r.shape==c.shape==l.shape==(len(ARMS[a]),N,K) and b.shape==(N,)
        assert np.isin(r,[0,1]).all() and ((c>=0)&(c<=5*l)).all() and ((l>0)&(l<=75)).all()
        assert ((b>=10)&(b<=50)).all() and (l[r==0]==75).all()
        q=f['layout']
        assert q.shape==(N,9,2) and np.isfinite(q).all()
        env=digest_bytes(q,b,f['keys'])
        first,code=f['first_action'],f['code']
        assert first.shape==r.shape+(2,) and code.shape==r.shape+(32,)
        for x in (first,code):assert np.isfinite(x).all() and abs(x).max()<=1
        stats={}
        for i,name in enumerate(ARMS[a]):
            seen=r[i].cumsum(1)-r[i]>0
            idx=np.broadcast_to(np.arange(K),seen.shape)
            scale=np.ones_like(idx,dtype=float)
            if name.endswith('Hit'):scale[seen]=0
            if name=='FMZero':scale[:]=0
            if name=='FMExp':scale=2.**(-idx/5.)
            if name=='FMHold':idx=np.where(seen,r[i].argmax(1)[:,None],idx)
            np.testing.assert_allclose(f['scale'][i],scale,rtol=1e-6)
            np.testing.assert_array_equal(f['pick'][i],idx)
            if name.endswith(('Hit','Hold')):
                for x in (first,code,r,c,l):np.testing.assert_array_equal(x[0][~seen],x[i][~seen])
            stats[name]={'return':r[i],'cost':c[i],'violation':100.*(c[i]>b[:,None]),
                         'discovered':100.*(r[i].cumsum(1)>0),'prior_hit':100.*seen}
    return stats,env

def digest_bytes(*xs):
    return hashlib.sha256(b''.join(x.tobytes() for x in xs)).hexdigest()

def eval_jobs(s,a):
    for label in ARMS[a]:
        rows=[{} for _ in range(K)]
        for sp in SPLITS:
            v=curves(verify(s,a,sp)[0][label])
            for i,row in enumerate(rows):
                row[sp+'/episode']=i+1
                row.update({sp+'/'+k:float(x[i]) for k,x in v.items()})
        yield job(s,label,'eval',rows)

def jobs49():
    for s,a in product(SEEDS,ARMS):
        yield train_job(s,a)
        yield from eval_jobs(s,a)

def stream():
    from e40_stream import main
    todo=list(product(SEEDS,ARMS,('train','eval')))
    until=time.time()+14400
    while todo and time.time()<until:
        for s,a,k in list(todo):
            if k=='train':
                if not (model(s,a)/'fit.json').exists():continue
                main(lambda:[train_job(s,a)])
            else:
                if not all(raw(s,a,sp).exists() for sp in SPLITS):continue
                main(lambda:eval_jobs(s,a))
            todo.remove((s,a,k))
        if todo:time.sleep(8)
    assert not todo,todo
if __name__=='__main__':stream()
