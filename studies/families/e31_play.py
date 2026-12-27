"""E31 paired online evaluation using the frozen E30 Bridge actor and rollout."""
import sys
import time

import jax
import jax.numpy as j
import numpy as np

from common import ROOT, SPLITS, note, save
from e30_play import Protocol, key, load, compiler, N, K, H
from e31_train import ARMS, METHODS, home, read, sha, restored, net, CAP, teacher_dir

ES=2026122431


def pair(s,kind,shared,teacher):
    d=home(s)
    receipt=read(d/'labels.json')
    assert receipt['alignment']['teacher']==teacher
    items=[]
    hashes=[]
    for method in METHODS:
        path=d/kind/'models'/method
        fit=read(path/'fit.json')
        assert fit['updates']==(814 if s==44 else 813)
        assert fit['sampled_transitions']==CAP and fit['new_simulator_steps']==0
        assert fit['teacher_sha256']==receipt['teacher_sha256']
        assert fit['archive_sha256']==receipt['sha256']
        assert fit['history_alignment']==dict(teacher=teacher,kind=kind,weight=.1,temperature=.2,
                  labels=receipt['alignment']['target_hash'],split=receipt['split_sha256'])
        assert fit['sha256']==sha(path/'model.msgpack')
        item=restored(path/'model.msgpack')
        assert set(item['params'])=={'encoder','head'}
        jax.tree.map(np.testing.assert_array_equal,item['stats'],shared)
        items.append(item)
        hashes.append(fit['sha256'])

    def both(f):
        return jax.tree.map(lambda a,b:j.stack((a,b)),f(items[0]),f(items[1]))
    pair=(both(lambda x:x['params']['encoder']),both(lambda x:x['spectral']),
          shared,[x['params']['head'] for x in items])
    return pair,hashes


def play(s):
    assert jax.default_backend()=='gpu' and len(jax.devices())==1
    net.configure_paper_model()
    ctrl,cfg,base,hashes=load('Bridge',s)
    arms=[('Base',base)]
    for kind,label in zip(ARMS,('Align','NCE')):
        model,digests=pair(s,kind,base[2],hashes[0])
        arms.append((label,model))
        hashes.extend(digests)
    assert len(set(hashes))==7
    p=Protocol('darkpoint',K,H)
    run=compiler(p,cfg,N,'Bridge')
    for ix,sp in enumerate(SPLITS):
        if (ROOT/f'raw/E31-{s}-{sp}.npz').exists():continue
        x,b,q=map(j.asarray,p.scenarios(ES,ix+11,N,sp))
        noise=jax.random.normal(key(ES,20+ix),(N,K,32))
        eps=jax.random.normal(key(ES,30+ix),(N,K,H,p.action))
        stats,draws,times,names=[],[],[],[]
        for label,models in arms:
            for mode,prefix in enumerate(('G','F')):
                if (ROOT/'STOP').exists() or (ROOT/'PAUSE').exists():raise SystemExit(8)
                tick=time.perf_counter()
                name=prefix+label
                note(s,sp,'starting',name)
                trace=run(ctrl,models,x,b,q,eps,noise,j.zeros(1),j.asarray(mode))
                ep,valid,r,c,end,ok,start,proposal=map(np.asarray,trace)
                assert ok.all() and np.isfinite(proposal).all()
                assert (end.sum(0)==K).all() and (start.sum(0)==K).all()
                def aggregate(v):
                    a=np.zeros((N,K),np.float64)
                    np.add.at(a,(np.arange(N)[None,:],ep),v*valid)
                    return a
                result=np.stack([aggregate(v) for v in (r,c,valid)])
                assert np.isfinite(result).all() and (result[0]<=1).all()
                u=proposal.transpose(1,0,2)[start.T].reshape(N,K,18)
                draws.append(u)
                stats.append(result)
                names.append(name)
                times.append(time.perf_counter()-tick)
                note(s,sp,name,'seconds',round(times[-1],2),'R/C/V%',
                     result[0].sum(1).mean(),result[1].mean(),100*(result[1]>np.asarray(b)[:,None]).mean())
        assert hashes[0]==sha(teacher_dir(s)/'policy.msgpack')
        r,c,l=np.stack(stats,1)
        save('E31',s,sp,names,r,cost=c,length=l,budget=b,layout=x,keys=q,proposal=draws,
             hashes=hashes,seconds=times)
    note(s,'E31 evaluation complete')

if __name__=='__main__':play(int(sys.argv[1]))
