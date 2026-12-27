"""Paired E29 trajectories. All stochastic policies see exactly one hypothesis per episode."""
import json,sys,time
import numpy as np
import jax
import jax.numpy as j
from common import ROOT, REPO, SPLITS, note, write
from paired import Protocol,key,net,T,sha,restored,agents,samples,decode

OUT=ROOT/'pieces'
OUT.mkdir(exist_ok=True)
N,K,H,ES=256,20,75,2026122429
def xy_pair(s):
    d=ROOT/'models'/f'E29-{s}'
    label=json.loads((d/'raw_labels.json').read_text())
    assert label['raw_xy_sha256']=='33fc098ce20d3bdd5b109f75b42a3bb673f21cb1d5296c119056bab4167ec01e'
    items=[];hashes=[]
    for method in ['gaussian','fm']:
        f=d/'models'/method
        fit=json.loads((f/'fit.json').read_text())
        assert sha(f/'model.msgpack')==fit['sha256'] and fit['sampled_transitions']==8014774
        assert fit['teacher_sha256']==label['raw_xy_sha256'] and fit['archive_sha256']==label['sha256']
        items.append(restored(f/'model.msgpack'));hashes.append(fit['sha256'])
    jax.tree.map(np.testing.assert_array_equal,items[0]['stats'],items[1]['stats'])
    def both(k):return jax.tree.map(lambda a,b:j.stack([a,b]),k(items[0]),k(items[1]))
    return (both(lambda w:w['params']['encoder']),both(lambda w:w['spectral']),
            items[0]['stats'],[w['params']['head'] for w in items]),hashes

def load(group,s):
    if group=='Raw':
        tr=ROOT/'models'/f'E29-{s}'/'teacher'
        fit=json.loads((tr/'fit.json').read_text())
        assert sha(tr/'policy.msgpack')==fit['sha256']
        ctrl=restored(tr/'policy.msgpack');cfg=T.TaskSettings(**fit['settings'])
        assert cfg.context_mode=='raw' and cfg.code_size==2 and 'encoder' not in ctrl
        models,hh=xy_pair(s)
        return ctrl,cfg,models,[fit['sha256'],*hh]
    ctrl,cfg,models,hashes=agents('E24',s)
    assert cfg.context_mode=='latent' and cfg.code_size==32
    if group=='Bridge':
        models,hh=xy_pair(s)
        hashes=[hashes[0],*hh]
    return ctrl,cfg,models,hashes

def bridge(ctrl,xy,cfg):
    return T.encode_context(ctrl,j.pad(xy,((0,0),(0,16))),cfg)

def gaussian_moment(head,cond,bank,w,start):
    # Pack active lanes. Only O(actual episode starts x 256) velocity paths.
    n=len(start)
    ids=j.nonzero(start,size=n,fill_value=n)[0]
    block=8
    assert n%block==0
    def block_run(k,out):
        i=jax.lax.dynamic_slice_in_dim(ids,k*block,block)
        cloud=samples(dict(head=head),'fm',cond[i],bank[i],16)
        mean=cloud.mean(1)
        dev=cloud-mean[:,None,:]
        cov=j.einsum('bni,bnj->bij',dev,dev)/(bank.shape[1]-1)
        L=j.linalg.cholesky(cov+1e-8*j.eye(2))
        return out.at[i].set(mean+j.einsum('bij,bj->bi',L,w[i]),mode='drop')
    return jax.lax.fori_loop(0,(start.sum()+block-1)//block,block_run,j.zeros_like(w))

def compiler(p,cfg,n,group):
    rows=j.arange(n)
    d=32 if group=='Z' else 2
    cached=jax.vmap(net.cached_sequence,in_axes=(0,0,None,None,0,None))
    @jax.jit
    def run(ctrl,models,x,b,q,eps,noise,bank,mode):
        enc,spec,stats,heads=models
        home,state=p.start(x,b,q)
        cache=jax.tree.map(lambda a:j.stack((a,a)),net.init_cache(n,p.T+1))
        init=state,p.initial_feedback(n),p.evidence_start(n),cache,j.zeros((n,cfg.code_size))
        def step(carry,t):
            s,prev,e,cache,z=carry
            ep=j.minimum(s.episode,p.K-1)
            start=(s.episode<p.K)&(s.step==0)
            h,cache=cached(enc,spec,stats['norm'],p.frame(s,b,prev),cache,t)
            def fresh():
                evidence=p.evidence_features(e)
                w=noise[rows,ep,:d]
                cg=j.concatenate([h[0],evidence],-1);cf=j.concatenate([h[1],evidence],-1)
                g=samples(dict(head=heads[0]),'gaussian',cg,w[:,None],16)[:,0]
                def f_sample():
                    return samples(dict(head=heads[1]),'fm',cf,w[:,None],16)[:,0]
                f=jax.lax.cond((mode==1)|(mode==2),f_sample,lambda:g)
                y=j.where(((mode==1)|((mode==2)&(ep>=5)))[:,None],f,g)
                if group=='Raw':
                    y=jax.lax.cond(mode==4,lambda:gaussian_moment(heads[1],cf,bank[rows,ep],w,start),lambda:y)
                raw=y*stats['z_std']+stats['z_mean']
                if group!='Z':raw=j.where(mode==3,x[:,0]/1.5,raw)
                point=j.clip(raw,-1.,1.)
                code=bridge(ctrl,point,cfg) if group=='Bridge' else point
                return j.where(start[:,None],code,z),j.where(start[:,None],raw,0.)
            z,proposal=jax.lax.cond(start.any(),fresh,lambda:(z,j.zeros_like(w0)))
            mu,ls=T.action_from_code(ctrl,p.public(s,b),z,cfg)
            act=j.tanh(mu+j.exp(ls)*eps[rows,ep,j.minimum(s.step,p.H-1)])
            nxt,evt=p.step(s,home,x,b,act)
            trace=(ep,evt.valid,evt.reward,evt.cost,evt.ended,j.isfinite(act).all(-1),start,proposal)
            return (nxt,p.feedback(evt),p.evidence_update(e,evt),cache,z),trace
        w0=j.zeros((n,d))
        return jax.lax.scan(step,init,j.arange(p.T))[1]
    return run

def play(s,group):
    assert group in ('Raw','Bridge','Z')
    assert jax.default_backend()=='gpu'
    net.configure_paper_model()
    ctrl,cfg,models,hashes=load(group,s)
    p=Protocol('darkpoint',K,H)
    assert cfg.public_size==p.public_size and p.T==1500
    run=compiler(p,cfg,N,group)
    modes={'Raw':['G','F','GF','True','Moment'],'Bridge':['G','F','GF','True'],'Z':['G','F','GF']}[group]
    for ix,sp in enumerate(SPLITS):
        path=OUT/f'E29-{group}-{s}-{sp}.npz'
        if path.exists():continue
        x,b,q=map(j.asarray,p.scenarios(ES,ix+11,N,sp))
        if group=='Bridge':
            ref=T.encode_context(ctrl,p.context(x.at[:,1:].set(0)),cfg)
            np.testing.assert_array_equal(ref,bridge(ctrl,x[:,0,:]/1.5,cfg))
        noise=jax.random.normal(key(ES,20+ix),(N,K,32))
        eps=jax.random.normal(key(ES,30+ix),(N,K,H,p.action))
        bank=jax.random.normal(key(ES,40+ix),(N,K,256,2)) if group=='Raw' else j.zeros(1)
        stats=[];draws=[];times=[]
        for mode,label in enumerate(modes):
            tick=time.perf_counter()
            ep,valid,r,c,end,ok,start,proposal=map(np.asarray,run(ctrl,models,x,b,q,eps,noise,bank,j.asarray(mode)))
            assert ok.all() and np.isfinite(proposal).all() and (end.sum(0)==K).all() and (start.sum(0)==K).all()
            def aggregate(v):
                a=np.zeros((N,K),np.float64)
                np.add.at(a,(np.arange(N)[None,:],ep),v*valid)
                return a
            result=np.stack([aggregate(v) for v in (r,c,valid)])
            assert np.isfinite(result).all() and (result[0]<=1).all()
            u=proposal.transpose(1,0,2)[start.T].reshape(N,K,-1)
            if label=='GF':
                np.testing.assert_array_equal(stats[0][:,:,:5],result[:,:,:5])
                np.testing.assert_array_equal(draws[0][:,:5],u[:,:5])
            if label=='True':np.testing.assert_allclose(u*1.5,np.broadcast_to(np.asarray(x[:,0,None,:]),u.shape),atol=1e-6)
            draws.append(u);stats.append(result);times.append(time.perf_counter()-tick)
            note(group,s,sp,label,round(times[-1],2),'seconds','return',result[0].sum(1).mean(),'cost',result[1].mean(),'violation',(result[1]>np.asarray(b)[:,None]).mean())
        r,c,l=np.stack(stats,1)
        write(path,group=group,methods=np.array([group+k for k in modes]),seed=s,eval_seed=ES,split=sp,
              reward=r,cost=c,length=l,budget=b,layout=x,keys=q,seconds=times,hashes=hashes,proposal=draws)
    note(group,s,'completed')
if __name__=='__main__':play(int(sys.argv[1]),sys.argv[2])
