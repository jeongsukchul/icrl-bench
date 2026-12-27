"""Offline diagnostics only. Recover action at the same public query for each saved training code."""
import msgpack
import numpy as np
import pandas as pd
from audit_cross_task import D,f
def array(code,blob):
    assert code==1
    shape,dt,raw=msgpack.unpackb(blob)
    return np.frombuffer(raw,dtype=dt).reshape(shape)
def predict(s,m,z):
    exp=93 if m=='Adapt' else 103
    q=f.modeldir(exp,s)/(m+'.msgpack')
    assert json_load(q.with_suffix('.json'))['sha']==f.digest(q)
    p=msgpack.unpackb(q.read_bytes(),ext_hook=array)['params']
    # pos=(0,0), last action=(0,0), left=1, t/H=0. Episode index excluded by features().
    x=np.c_[np.tile([0,0,0,0,1,0],(len(z),1)),z].astype('f')
    for j in range(3):
        layer=p['Dense_'+str(j)]
        x=x@layer['kernel']+layer['bias']
        x=np.maximum(0,x) if j<2 else np.tanh(x)
    return x/np.maximum(1,np.linalg.norm(x,axis=1,keepdims=True))
def json_load(p):
    import json
    return json.loads(p.read_text())
rows=[]
for s in f.SEEDS:
    for g in ['Point','Gaussian','FM']:
        src=f.modeldir(103,s)/(g+'-proposals.npz')
        assert f.digest(src)==json_load(f.trainfile(103,s,'Est'+g))['proposal_sha']
        d=np.load(src)
        for e in range(3):
            z=d['z'][:,e]
            closest=np.argmax(z[:,:3],1)
            dist=np.linalg.norm(z[:,:3]-np.eye(3)[closest],axis=1)
            for m in ['Adapt','Visit'+g,'Est'+g]:
                a=predict(s,m,z)
                true=predict(s,m,np.c_[np.eye(3),[0,0,0]])
                rows.append([s,g,e+1,m,dist.mean(),np.mean(dist<.25),(closest==d['truth'][:,:3].argmax(1)).mean(),
                             *np.bincount(closest,minlength=3)/len(z),a[:,1].std(),np.mean(abs(a[:,1])>.5),
                             np.linalg.norm(a,axis=1).mean(),*true[:,1]])
out=pd.DataFrame(rows,columns='seed estimator episode actor nearest_l2 near025 correct lower middle upper lateral_sd abs_lat_gt05 norm y_lower y_middle y_upper'.split())
out.to_csv(D/'route_probe.csv',index=False)
print(out.query('episode==1').groupby(['estimator','actor']).mean().round(3).to_string())
print(out.query('episode==1 and estimator=="FM"').round(3).to_string())
