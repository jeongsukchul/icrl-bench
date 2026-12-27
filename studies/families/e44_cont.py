"""Frozen public-prefix replay. No simulator or optimizer."""
from common import ROOT, REPO, note, write
import jax, jax.numpy as j
from icrl_bench.artifacts import restored,sha
from icrl_bench.context import native_latent_teacher as T
from icrl_bench.context.estimators.native_direct_z import samples,decode
from icrl_bench.learners.scared import model as net
import numpy as np, json, sys
D=ROOT/'raw'
OTHER=REPO.parent/'gym-f1/runs/CRAX_MultiTask_Posterior_20261203'
BASE=ROOT.parent/'transfer_interventions_1217'
net.configure_paper_model()
def read(p): return json.loads(p.read_text())

def paths(task,seed):
    if task in ('Goal','Full','Raw'):
        inp=BASE/'estimator/inputs'
        data=REPO/'runs/queue_speed_1215/v100/prep/archive/data.npz'
        assert sha(data)==read(inp/'fit.json')['sha256']
        e=ROOT/f'models/E30-{seed}'
        if task=='Goal':
            return inp/f'goal_s{seed}',BASE/f'out/inference_{seed}',data,inp/'split.json'
        if task=='Full':
            return REPO/f'runs/darkpoint_order_1216/raw_s{seed}/teacher',e/'latent',data,inp/'split.json'
        return e/'teacher',e,data,inp/'split.json'
    base=ROOT/f'models/E25-{seed}' if task=='Car' else OTHER/task/f'seed_{seed}'
    return base/'teacher',base,base/'archive/data.npz',(base/'split.json' if task=='Car' else base/'archive/split.json')

@jax.jit
def encode(p,sp,n,x):
    return net.sequence(p,sp,n,x,attention='xla')
def predict(model,method,x,e,i,noise):
    chunks=[]
    for b in range(0,len(x),2):
        h=encode(model['params']['encoder'],model['spectral'],model['stats']['norm'],j.array(x[b:b+2]))
        chunks.append(np.asarray(h)[np.arange(len(h))[:,None],i[b:b+2]])
    cond=np.concatenate((np.concatenate(chunks),e),-1)
    draw=jax.jit(lambda head,h,w: samples(dict(head=head),method,h,w,16))
    return np.array(decode(draw(model['params']['head'],cond,noise),model['stats'])[0])

def run(task,seed):
    path=D/f'E44-{task}-{seed}.npz'
    if path.exists():return
    tr,root,data,split=paths(task,seed)
    fit=read(tr/'fit.json')
    assert sha(tr/'policy.msgpack')==fit['sha256']
    cfg=T.TaskSettings(**fit['settings'])
    ctrl=restored(tr/'policy.msgpack')
    ids=np.array(read(split)['test'][:16])
    assert not set(ids)&set(read(split)['train'])
    with np.load(data) as d:
        x=d['frames'][ids]
        length=d['valid'][ids].sum(1).astype(int)
        idx=np.stack([np.zeros_like(length),(length-1)//2,length-1],1)
        rows=np.arange(len(ids))[:,None]
        e=d['evidence'][ids][rows,idx]
        layout=d['layout'][ids].copy()
        if task in ('Goal','Car'):layout[:,1:]=0
        y=layout.reshape(len(ids),-1)
        context=y-1 if y.shape[-1]==1 else y/1.5
        true=np.array(T.encode_context(ctrl,j.array(context),cfg))
        if task not in ('Goal','Full','Raw'):np.testing.assert_allclose(true,d['z'][ids],atol=2e-5)
    public=x[rows,idx,:cfg.public_size]
    noise=np.random.default_rng([2026122444,seed]).normal(size=(*idx.shape,64,true.shape[-1])).astype('f')
    act=jax.jit(lambda o,z:j.tanh(T.action_from_code(ctrl,o,z,cfg)[0]))
    def action(z):
        return np.asarray(act(np.broadcast_to(public[:,:,None],(*z.shape[:-1],cfg.public_size)),z))
    z=np.broadcast_to(true[:,None,None,:],(*idx.shape,1,true.shape[-1]))
    d=dict(index=ids,pos=idx,true=true,public=public,evidence=e,layout=layout,oracle=action(z),
           swap=action(np.roll(z,1,axis=0)),teacher=fit['sha256'],archive=sha(data))
    for method in ('gaussian','fm'):
        folder=(root/method if task=='Goal' else root)/'models'/method
        info=read(folder/'fit.json')
        assert sha(folder/'model.msgpack')==info['sha256']
        if task!='Raw':assert info['teacher_sha256']==fit['sha256']
        if 'archive_sha256' in info:assert info['archive_sha256']==d['archive']
        model=restored(folder/'model.msgpack')
        pred=predict(model,method,x,e,idx,noise)
        d[method]=pred
        d[method+'_a']=action(pred)
        d[method+'_sha']=info['sha256']
    write(path,**d)
    note('saved',task,seed,x.shape)

if __name__=='__main__':
    import traceback
    for task in sys.argv[1:]:
        for seed in range(42,47 if task=='Goal' else 45):
            try:run(task,seed)
            except Exception:
                note('failed',task,seed)
                traceback.print_exc()
