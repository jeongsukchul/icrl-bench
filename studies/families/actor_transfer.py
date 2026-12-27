"""Offline transfer at a fixed estimator. No hidden fields enter select()."""
import json
import sys
import time

import jax
import jax.numpy as j
import numpy as np
import optax
from flax import serialization

from common import ROOT, REPO, SPLITS, note, write
from belief_specs import base, raw, es
from belief_train import key, digest
from commitment import weights, protocol

KINDS = ('FM','Gaussian')
ARMS = ('Frozen','Adapt','Random')
PARENT = {'E65':'E60','E66':'E49','E67':'E60'}


def sources(e,s,kind):
    if e=='E67':
        return REPO/f'runs/xland_z64/teacher/{s}/policy-920.msgpack', base(e,s)/(kind+'.msgpack')
    if e=='E65':
        return REPO/f'runs/xland_z64/teacher/{s}/policy-920.msgpack', weights('E64',s,kind)
    from e49_specs import teacher, model
    t=teacher(s)/'policy.msgpack'
    a=model(s,kind.lower())/'model.msgpack'
    meta=json.loads((a.parent/'fit.json').read_text())
    assert meta['teacher_sha256']==digest(t) and meta['sha256']==digest(a)
    return t,a


def obs(q):
    return j.rint(q[:,:50]*12).astype(j.uint8).reshape(-1,5,5,2)


class Grid:
    def __init__(self,s,kind,t,a,*,transformer=False):
        from belief_transfer import XLand
        from belief_net import Model
        self.game=XLand('E60',s)
        from icrl_bench.learners.ppo.xland import ActorCritic, Context
        from icrl_bench.artifacts import restored
        self.actor=ActorCritic(64)
        self.context=Context(64)
        self.teacher=restored(t)['params']
        self.original=self.teacher['actor_critic']
        self.batch=self.game.train()
        if transformer:
            from belief_transformer import HistoryTransformer
            from fit_transformer import fit
            self.model=HistoryTransformer(kind)
            self.est=fit(self.model,self.game,self.batch,s,a,t)
        else:
            self.model=Model(kind,64)
            self.est=restored(a)
        self.valid=self.game.validation['heldout']
        self.archive=self.game.archive
        self.random=self.actor.init(key(s,20000),j.zeros((1,5,5,2),j.uint8),j.zeros((1,64)))['params']

    def predict(self,w,o,z):
        return self.actor.apply({'params':w},o,z)[0]

    def draw(self,x,mask,k):
        return self.model.apply(self.est,x,mask,k,1,method=self.model.draw)[:,0]

    def data(self,archive,k,noise,valid=False):
        x,mask,q,z,label=(self.valid if valid else self.batch)(k,archive)
        return obs(q),z,self.draw(x,mask,noise)

    def errors(self,w,o,z,estimate):
        tar=self.predict(self.original,o,z)
        pred=self.predict(w,o,estimate)
        kl=optax.losses.kl_divergence(jax.nn.log_softmax(pred),jax.nn.softmax(tar)).mean()
        return kl,(tar.argmax(-1)!=pred.argmax(-1)).mean()

    def initial(self,n):
        return ()

    def select(self,w,x,mask,q,k,cache,step):
        rk,ak=jax.random.split(k)
        z=self.draw(x,mask,rk)
        return jax.random.categorical(ak,self.predict(w,obs(q),z)),z

    def observe(self,cache,z,reward,valid,ended):
        return cache,z

    def evaluate(self,policies,save):
        game=self.game
        run=jax.jit(lambda w,r,k:game.rollout(w,r,k,game.k,self))
        for i,sp in enumerate(SPLITS):
            rules=game.rs(sp)
            keys=jax.random.split(jax.random.PRNGKey(es(game.e)+i),(game.k,game.n))
            true=self.context.apply({'params':self.teacher['context']},rules.goal,rules.rules)
            for name,w in policies.items():
                r,alive,codes=run(w,rules,keys)
                length=alive.sum(1)
                # Ground truth is scored after rollout, outside the controller.
                mse=j.square(codes-true[None,None]).mean(-1)
                with np.load(REPO/f'runs/xland_z64/{sp}.npz') as f:
                    save(name,sp,world=f['ids'],keys=keys,reward=r.sum(1).T,length=length.T,
                         z_mse=((mse*alive).sum(1)/length).T)


class Point:
    def __init__(self,s,kind,t,a):
        from e30_train import dataset,T,restored
        from e49_eval import build,Protocol,net,samples,decode
        net.configure_paper_model()
        self.kind=kind.lower()
        self.teacher=restored(t)
        self.original=self.teacher['actor']
        self.est=restored(a)
        self.cfg=T.TaskSettings(**json.loads((t.parent/'fit.json').read_text())['settings'])
        self.random=T.initialize(key(s,20000),self.cfg)['actor']
        self.predict=lambda w,o,z:T.action_from_code({'actor':w},o,z,self.cfg)
        self.p=Protocol('darkpoint',20,75)
        self.run=build(self.p,self.cfg,self.kind)
        self.encode=lambda x:T.encode_context(self.teacher,x,self.cfg)
        d,split,_=dataset()
        stats=self.est['stats']
        params=self.est['params']
        self.draw=lambda h,k:decode(samples(params,self.kind,h,jax.random.normal(k,(len(h),1,32)),16)[:,0],stats)[0]
        frames=d['frames']
        ep=np.rint(frames[:,:,26]*20).astype(int)
        valid=d['valid'].astype(bool)
        starts=valid & (frames[:,:,25]==0)
        assert np.all(starts.sum(1)==20)
        positions=np.where(starts)[1].reshape(-1,20)
        np.testing.assert_array_equal(ep[starts],np.tile(np.arange(20),len(ep)))
        @jax.jit
        def features(x,ix):
            h=net.sequence(params['encoder'],self.est['spectral'],stats['norm'],x)
            return h[j.arange(len(x))[:,None],ix]
        rows=np.r_[split['train'],split['val']]
        hs=j.concatenate([features(frames[b],positions[b]) for b in np.array_split(rows,73)])
        self.archive=(j.asarray(frames[rows,:,:26]),self.encode(j.asarray(d['z'][rows])),
                      hs,j.asarray(ep[rows]),j.asarray(valid[rows].sum(1)))
        assert len(split['train'])==648 and len(rows)==730

    def data(self,archive,k,noise,valid=False):
        o,z,h,ep,length=archive
        a,b=jax.random.split(k)
        i=jax.random.randint(a,(64,),648,730) if valid else jax.random.randint(a,(64,),0,648)
        t=jax.random.randint(b,(64,),0,length[i])
        return o[i,t],z[i],self.draw(h[i,ep[i,t]],noise)

    def errors(self,w,o,z,estimate):
        mt,lt=self.predict(self.original,o,z)
        mu,l=self.predict(w,o,estimate)
        kl=l-lt+0.5*((j.exp(2*lt)+j.square(mt-mu))*j.exp(-2*l)-1.)
        return kl.sum(-1).mean(),j.square(j.tanh(mt)-j.tanh(mu)).mean()

    def evaluate(self,policies,save):
        from e49_specs import ES,N,K,raw as original
        for i,sp in enumerate(SPLITS):
            x,b,q=map(j.asarray,self.p.scenarios(ES,11+i,N,sp))
            noise=jax.random.normal(key(ES,20+i),(N,K,32))
            for name,w in policies.items():
                result=self.run({'actor':w},self.est,x,b,q,noise,j.int32(0))
                ep,start,v,end,r,c,act,z,_,_,ok=map(np.asarray,result)
                assert ok.all() and (end.sum(0)==K).all() and (start.sum(0)==K).all()
                t,lane=np.nonzero(v)
                def agg(values):
                    out=np.zeros((N,K))
                    np.add.at(out,(lane,ep[t,lane]),values[t,lane])
                    return out
                if name=='Frozen':
                    with np.load(original(self.seed,self.kind,sp)) as old:
                        np.testing.assert_allclose(act.swapaxes(0,1)[start.T].reshape(N,K,2),
                                                   old['first_action'][0],atol=1e-5)
                        np.testing.assert_array_equal(agg(r),old['reward'][0])
                        np.testing.assert_array_equal(agg(c),old['cost'][0])
                code=z.swapaxes(0,1)[start.T].reshape(N,K,32)
                true=np.asarray(self.encode(self.p.context(x)))
                save(name,sp,world=x,keys=q,reward=agg(r),length=agg(v),cost=agg(c),
                     budget=np.broadcast_to(np.asarray(b)[:,None],(N,K)),z_mse=np.square(code-true[:,None]).mean(-1))


def main(e,s,kind):
    assert jax.default_backend()=='gpu' and len(jax.devices())==1 and s in (42,43,44)
    spec='20261219_transformer_transfer.md' if e=='E67' else '20261219_actor_transfer.md'
    assert protocol(e).read_bytes()==(REPO/'research/protocols'/spec).read_bytes()
    note('start',e,s,kind,jax.devices())
    t,a=sources(e,s,kind)
    task=Point(s,kind,t,a) if e=='E66' else Grid(s,kind,t,a,transformer=e=='E67')
    task.seed=s
    folder=base(e,s)
    folder.mkdir(parents=True,exist_ok=True)
    receipt=dict(teacher_sha=digest(t),estimator_sha=digest(a),protocol=digest(protocol(e)))
    tx=optax.chain(optax.clip_by_global_norm(1.),optax.adam(.0003))

    @jax.jit
    def block(w,state,ar,start):
        def train(carry,i):
            w,state=carry
            data=task.data(ar,key(s,i),key(s,i+30000))
            (loss,err),g=jax.value_and_grad(task.errors,has_aux=True)(w,*data)
            u,state=tx.update(g,state,w)
            return (optax.apply_updates(w,u),state),(loss,err)
        return jax.lax.scan(train,(w,state),start+j.arange(100))

    @jax.jit
    def validate(w,ar):
        def batch(i):
            o,z,est=task.data(ar,key(s,i+88000),key(s,i+91000),True)
            kl,err=task.errors(w,o,z,est)
            _,true_err=task.errors(w,o,z,z)
            _,shuffle_err=task.errors(w,o,z,j.roll(est,1,0))
            return j.stack([kl,err,true_err,shuffle_err,j.square(est-z).mean()])
        return jax.lax.map(batch,j.arange(8)).mean(0)

    o,z,est=task.data(task.archive,key(s,777),key(s,778),True)
    copy=jax.tree.map(j.copy,task.original)
    for code in (z,est):
        jax.tree.map(np.testing.assert_array_equal,task.predict(copy,o,code),
                     task.predict(task.original,o,code))
    note('copy verified',e,s,kind,'input',o.shape,z.shape)
    if e in ('E65','E67'):
        _,_,q,y,label=task.valid(key(s,777))
        np.testing.assert_array_equal(task.predict(copy,obs(q),y).argmax(-1),label)
    policies={}
    for arm in ARMS:
        method=kind+arm
        path=folder/(method+'.msgpack')
        meta=path.with_suffix('.json')
        steps=0 if arm=='Frozen' else 4000
        if meta.exists():
            cfg=json.loads(meta.read_text())
            assert all(cfg[k]==v for k,v in receipt.items()) and cfg['sha']==digest(path)
            policies[arm]=serialization.from_bytes(copy,path.read_bytes())
            continue
        w=task.random if arm=='Random' else copy
        state=tx.init(w)
        history=[]
        start=time.monotonic()
        for i in range(0,steps+1,100):
            if any((r/f).exists() for r in (ROOT,ROOT.parent,REPO) for f in ('STOP','PAUSE')):
                raise SystemExit(8)
            row={'train/updates':i}
            if i:
                (w,state),(kl,err)=block(w,state,task.archive,j.int32(i-100))
                row.update({'train/kl':float(kl.mean()),'train/error':float(err.mean())})
            if i%500==0:
                val=np.asarray(validate(w,task.archive))
                row.update({'validation/'+k:float(v) for k,v in zip(
                    ('kl','action_error','true_code_error','shuffled_error','latent_mse'),val)})
                note(e,s,method,row)
            row['train/seconds']=time.monotonic()-start
            assert np.isfinite(list(row.values())).all()
            history.append(row)
        tmp=path.with_suffix('.tmp')
        tmp.write_bytes(serialization.to_bytes(w))
        tmp.replace(path)
        write(meta,**receipt,steps=steps,copy_verified=True,sha=digest(path),logs=history)
        policies[arm]=w
    def save(arm,sp,**data):
        name=kind+arm
        array={k:np.asarray(v) for k,v in data.items()}
        assert array['reward'].shape==(256,20) and all(np.isfinite(v).all() for v in array.values())
        dest=raw(e,s,name,sp)
        if dest.exists():
            with np.load(dest) as prior:
                for k,v in array.items():
                    np.testing.assert_array_equal(v,prior[k])
            return
        write(dest,**receipt,**array,method=name,seed=s,split=sp,eval_seed=es(PARENT[e]),
              success=array['reward']>0,policy_sha=digest(folder/(name+'.msgpack')))
        note(e,s,name,sp,'R',array['reward'].sum(1).mean())
    task.evaluate(policies,save)


if __name__=='__main__':
    main(sys.argv[2],int(sys.argv[1]),sys.argv[3])
