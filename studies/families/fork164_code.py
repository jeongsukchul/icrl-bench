"""E164. Score the completed prefix; evaluate disjoint one-episode continuations."""
import sys
import jax
import jax.numpy as j
from fork164_spec import *
from fork164_direct import game,replay,Replay,params
from prefix_world import key
from prefix_run import load_model
from event_net import events,Event,loss_per,scores
from partial_agent import Partial,public
from control_run import Controller,features,codes

@jax.jit
def generate(est,net,w,x,l,anchor,truth,wrong,bank,rng):
    b=len(x)
    row=j.arange(b)
    def episode(ep):
        length=j.where(j.arange(K)<ep,l,0)
        past=j.where((j.arange(K)<ep)[None,:,None,None],x,0.)
        data=public(82,past,length,j.full((b,),ep),w,x[:,ep,0,:57])
        fm=Partial('FM',64,True).apply(est,data,1,jax.random.fold_in(rng,ep))
        an=anchor[:,ep]
        def nearest(code):
            return ((bank-code[:,None])**2).sum(-1).argmin(1)
        i,k=nearest(fm),nearest(an)
        z=j.stack((truth,wrong[:,ep],fm,bank[row,i],an,bank[row,k]),1)
        u,y,live=events(82,past,length)
        y=y.reshape(b,-1,3)
        live=live.reshape(b,-1)
        logits=Event(82).apply(net,u.reshape(b,-1,61),z)
        v=scores(loss_per(82,logits,y),live)
        hit=j.where(live[:,None],jax.nn.softplus(logits[...,0]*(1-2*y[:,None,:,0])),0.).sum(-1)
        return z,v[:,3],v[:,2],hit,j.stack((i,k),1)
    return jax.tree.map(lambda a:a.swapaxes(0,1),jax.lax.map(episode,j.arange(K)))

@jax.jit
def check64(net,x,l,anchor):
    b=len(x)
    u,y,live=events(82,x,l)
    def check(ep):
        z=j.broadcast_to(anchor[:,ep,None],(b,64,64))
        logits=Event(82).apply(net,u.reshape(b,-1,61),z)
        nll=loss_per(82,logits,y.reshape(b,-1,3))
        mask=live&(j.arange(K)[None,:,None]<ep)
        return scores(nll,mask.reshape(b,-1))[:,2:,0]
    return jax.lax.map(check,j.arange(K)).swapaxes(0,1)

def branches(g):
    def reset(rs,rk):return g.xl.env.reset(g.xl.p.replace(ruleset=rs),rk)
    def step(rs,ts,a):return g.xl.env.step(g.xl.p.replace(ruleset=rs),ts,a)
    @jax.jit
    def run(actor,rules,keys,code,seed):
        b,_,m,d=code.shape
        size=m*R*b
        def repeat(v):return j.tile(v,(m*R,)+(1,)*(v.ndim-1))
        rs=jax.tree.map(repeat,rules)
        def episode(ep):
            ts=jax.vmap(reset)(rs,repeat(keys[:,ep]))
            z=j.repeat(code[:,ep].swapaxes(0,1),R,axis=0).reshape(size,d)
            def advance(state,t):
                ts,live=state
                q=j.concatenate([ts.observation.reshape(size,-1)/12.,rs.goal/15.,
                                 j.full((size,1),t/H),j.full((size,1),ep/K)],1)
                logits=Controller(82).apply(actor,features(82,q,z))
                ak=jax.random.split(key(seed,ep*H+t))[1]
                ks=j.stack([ak]+[jax.random.fold_in(ak,k) for k in range(1,R)])
                a=jax.vmap(lambda v:jax.vmap(jax.random.categorical)(ks,v))(logits.reshape(m,R,b,6)).reshape(-1)
                nxt=jax.vmap(step)(rs,ts,a)
                return (nxt,live&~nxt.last()),(j.where(live,nxt.reward,0.),live,a)
            _,(r,l,a)=jax.lax.scan(advance,(ts,j.ones(size,bool)),j.arange(H))
            return r.sum(0),l.sum(0),a[0]
        return jax.tree.map(lambda v:v.reshape(K,m,R,b).transpose(3,0,1,2),jax.lax.map(episode,j.arange(K)))
    return run

def signature(r):return sorted(tuple(v) for v in r if v[0]!=0)
def main(s):
    g=game(s)
    from icrl_bench.learners.ppo.xland import Context
    actor=params(94,s,'Adapt')
    ref=g.make_roll(Replay(g,None,65),False)
    est=load_model(modeldir(140,s)/'FitFM.msgpack',EST_PLAN)
    net=load_model(modeldir(163,s)/'EventFit.msgpack',NET_PLAN)
    ctx={'params':g.expert['context']}
    w=ctx['params']['Dense_1']['kernel'][:-48]
    with np.load(REPO/'runs/xland_z64/train.npz') as f:
        go,ru=f['goals'],f['rules']
    train=np.asarray(jax.jit(lambda a,b:Context(64).apply(ctx,a,b))(go,ru))
    np.testing.assert_allclose(train[g.sets['train']['world']],g.target(),atol=2.e-5)
    run=branches(g)
    for sid,sp in enumerate(SPLITS):
        if all(raw(164,s,m,sp).exists() for m in CODES):continue
        x,a=replay(g,ref,actor,sp)
        rs=g.rules[sp]
        truth=np.asarray(codes(g,sp))
        ids=[np.flatnonzero((go==goal).all(-1)) for goal in np.asarray(rs.goal)]
        for r,ii in zip(np.asarray(rs.rules),ids):
            assert signature(r) not in [signature(v) for v in ru[ii]]
        count=np.array(list(map(len,ids)))
        bank_id=np.stack([np.pad(v,(0,max(count)-len(v)),mode='wrap') for v in ids])
        bank=train[bank_id]
        note(s,sp,'support',count.min(),count.max(),'closest',np.linalg.norm(bank-truth[:,None],axis=-1).min())
        blocks=[]
        for b in range(0,N,64):
            guard(s)
            ix=np.arange(b,b+64)
            rand=np.random.default_rng([NEW,s,sid,b,0])
            wi=bank_id[ix[:,None],rand.integers(count[ix,None],size=(64,K))]
            rng=jax.random.PRNGKey(np.random.SeedSequence([NEW,s,sid,b,1]).generate_state(1)[0])
            z,total,peak,hit,which=map(np.asarray,generate(est,net,w,x[ix],a['length'][ix],a['z'][ix],
                                               truth[ix],train[wi],bank[ix],rng))
            for col,v in [(2,peak),(3,total)]:
                prior=np.take_along_axis(a['scores'][ix,:,col],a['ix'][ix,:,3:4],-1)[...,0]
                if not np.allclose(v[:,:,4],prior,rtol=5.e-5,atol=.0001):
                    matched=np.asarray(check64(net,x[ix],a['length'][ix],a['z'][ix]))[:,:,col-2]
                    note('batch width verification',sp,b,col,np.max(abs(v[:,:,4]-prior)),np.max(abs(matched-prior)))
                    np.testing.assert_allclose(matched,v[:,:,4],rtol=5.e-5,atol=.0001)
                    np.testing.assert_allclose(v[:,:,4],prior,rtol=1.e-4,atol=.0001)
                assert (v[:,0]==0).all()
            r,l,act=map(np.asarray,run(actor,jax.tree.map(lambda v:v[ix],rs),a['keys'][ix],z,j.int32(ES+sid+2*b)))
            for name,v in [('reward',r),('length',l),('action',act)]:
                np.testing.assert_allclose(v[:,:,4,0],a[name][ix],atol=1.e-6)
            labels=np.full(total.shape,-1,'i')
            labels[:,:,1]=wi
            labels[:,:,[3,5]]=bank_id[ix[:,None,None],which]
            blocks.append((z,total,peak,hit,labels,r,l,act))
            note(s,sp,b,'matched')
        z,total,peak,hit,labels,r,l,act=[np.concatenate(v) for v in zip(*blocks)]
        for n,m in enumerate(CODES):
            if not raw(164,s,m,sp).exists():
                save(s,m,sp,reward=r[:,:,n],length=l[:,:,n],action=act[:,:,n],world=a['world'],keys=a['keys'],
                     z=z[:,:,n],sum_nll=total[:,:,n],max_nll=peak[:,:,n],success_nll=hit[:,:,n],
                     train_id=labels[:,:,n],support_size=count)
if __name__=='__main__':main(int(sys.argv[1])%100)
