"""Held-out conditional full context samples, distinct from online performance."""
import sys,os,time,json
from common import ROOT,note,write
from e30_train import dataset,folder,net
from icrl_bench.artifacts import restored,sha
from icrl_bench.context.estimators.native_direct_z import samples
import jax
import jax.numpy as j
import numpy as np

M=['G','FM16','FM64','Moment']
DEST=ROOT/'reports/E30'
DEST.mkdir(exist_ok=True)
def samples_path(s,m):return DEST/f'draws-{m}-{s}.npz'

def estimate(s,m):
    data,parts,rec=dataset()
    ids=parts['test']
    d=folder(s)/'models'/m
    fit=json.loads((d/'fit.json').read_text())
    assert fit['teacher_sha256']==rec['raw_context_sha256'] and sha(d/'model.msgpack')==fit['sha256']
    model=restored(d/'model.msgpack')
    valid=data['valid'][ids]
    assert not (np.diff(valid.astype(int),axis=1)>0).any()
    pos=np.floor((valid.sum(1)-1)[:,None]*np.linspace(0,1,5)).astype('i')
    x=data['frames'][ids]
    e=data['evidence'][ids]
    labels=data['layout'][ids].reshape(-1,18)
    hit=e[np.arange(len(ids))[:,None],pos,0]>0
    np.testing.assert_array_equal(hit, (np.cumsum(x[:,:,27],axis=1)[np.arange(len(ids))[:,None],pos]>0))
    @jax.jit
    def cond(model,x,e,idx):
        h=net.sequence(model['params']['encoder'],model['spectral'],model['stats']['norm'],x,attention='xla')
        return j.concatenate([h,e],-1)[j.arange(len(x))[:,None],idx]
    @jax.jit
    def draw(model,h,n):
        def gen(nfe):
            w=samples(model['params'],m,h,n,nfe)
            return 1.5*(model['stats']['z_mean']+w*model['stats']['z_std'])
        return j.stack([gen(16),gen(64)] if m=='fm' else [gen(16)])
    noise=np.random.default_rng([2026122430,77,s]).standard_normal((len(ids),5,512,18)).astype('f')
    pieces=[]
    for k in range(0,len(ids),2):
        sl=slice(k,k+2)
        h=cond(model,x[sl],e[sl],pos[sl])
        a=np.array(draw(model,h,noise[sl]))
        pieces.append(a)
        if k%20==0:note('diagnostic',s,m,k,len(ids))
    points=np.concatenate(pieces,axis=1)
    assert np.isfinite(points).all() and not hit[:,0].any()
    write(samples_path(s,m),points=points,positions=pos,hit=hit,ids=ids,layout=labels,noise=noise,model=fit['sha256'])
    note(s,m,'saved',points.shape)

if __name__=='__main__':
    net.configure_paper_model()
    s=int(sys.argv[1])
    for m in ('fm','gaussian'):
        if samples_path(s,m).exists():continue
        start=time.monotonic()
        while not (folder(s)/'models'/m/'fit.json').exists():
            if (ROOT/'STOP').exists() or time.monotonic()-start>14400:raise SystemExit(8)
            time.sleep(10)
        estimate(s,m)
