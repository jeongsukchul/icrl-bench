"""Shared, strictly causal short window plus completed episode memory."""
import sys,json,time
import numpy as np
import jax
import jax.numpy as j
from common import ROOT, REPO, note
from belief_specs import SPECS,es,base
from belief_games import append

def create(e,s):
    return {'E59':DarkPoint,'E60':XLand,'E61':Push}[e](e,s)

def empty(n,l,k,d):
    return (j.zeros((n,l,d)),j.zeros((n,l),bool),j.zeros((n,k,d)),
            j.zeros((n,k),bool),j.zeros((n,d)),j.full((n,),-j.inf))

def read(mem):
    x,m,p,pm,_,_=mem
    return j.concatenate([p,x],1),j.concatenate([pm,m],1)

def add(mem,tok,done,active):
    x,m,p,pm,best,score=mem
    # Record only the first maximum of a completed episode.
    best=j.where((tok[:,-1]>score)[:,None],tok,best)
    nxt,nm=append(x,m,tok)
    pp,mask=append(p,pm,best)
    candidate=(nxt,nm,j.where(done[:,None,None],pp,p),j.where(done[:,None],mask,pm),
               j.where(done[:,None],0.,best),j.where(done,-j.inf,j.maximum(score,tok[:,-1])))
    return tuple(j.where(active.reshape((-1,)+(1,)*(v.ndim-1)),v,w) for v,w in zip(candidate,mem))

class Transfer:
    def __init__(self,e,s):
        self.e,self.s=e,s
        _,self.n,self.k,self.h,self.l,self.d,*_=SPECS[e]
    def prepare(self,tokens,query,target,label,valid,episode,train,val):
        # Compact padded time axes before slicing. Prefix excludes entire current transition.
        n,t,f=tokens.shape
        ids=np.arange(n)[:,None]
        idx=np.argsort(~valid,axis=1,kind='stable')
        tok=tokens[ids,idx]
        ep=episode[ids,idx]
        length=valid.sum(1)
        assert np.isfinite(tok).all() and (length>0).all()
        best=np.zeros((n,self.k),np.int32)
        for i in range(n):
            for a in np.unique(ep[i,:length[i]]):
                positions=np.flatnonzero(ep[i,:length[i]]==a)
                best[i,a]=positions[tok[i,positions,-1].argmax()]
        arrays=(tok,query[ids,idx],target,label[ids,idx],ep,length,best)
        self.archive=tuple(map(j.asarray,arrays))
        def make(rows):
            rows=j.asarray(rows)
            def batch(r,archive=None):
                if archive is None:archive=self.archive
                x,q,z,y,ep,length,peaks=archive
                a,b=jax.random.split(r)
                i=rows[jax.random.randint(a,(64,),0,len(rows))]
                t=jax.random.randint(b,(64,),0,length[i])
                offset=ep[i,t][:,None]+j.arange(self.k)-self.k
                steps=t[:,None]+j.arange(self.l)-self.l
                peak=peaks[i[:,None],j.maximum(offset,0)]
                loc=j.concatenate([peak,steps.clip(0)],1)
                mask=j.concatenate([offset>=0,steps>=0],1)
                return x[i[:,None],loc]*mask[...,None],mask,q[i,t],z[i],y[i,t]
            return batch
        self.validation={'heldout':make(val)}
        return make(train)

def eval_cases(act,save):
    """Reuse a compiled rollout across temporal interventions on a frozen policy."""
    if hasattr(act,'cases'):
        yield from act.cases(save)
    else:
        for i,sp in enumerate(('ID','OOD')):
            yield i,sp,act.params,save


class DarkPoint(Transfer):
    def train(self):
        from e30_train import dataset,T,restored,sha
        from e49_specs import teacher
        data,split,_=dataset()
        ck=teacher(self.s)/'policy.msgpack'
        meta=json.loads((ck.parent/'fit.json').read_text())
        assert sha(ck)==meta['sha256']
        cfg=T.TaskSettings(**meta['settings'])
        weights=restored(ck)
        frames=data['frames']
        z=T.encode_context(weights,j.asarray(data['z']),cfg)
        @jax.jit
        def relabel(q,code):
            return j.tanh(T.action_from_code(weights,q,j.broadcast_to(code[:,None],(*q.shape[:2],32)),cfg)[0])
        targets=np.concatenate([np.asarray(relabel(frames[i:i+32,:,:26],z[i:i+32]))
                               for i in range(0,len(z),32)])
        # The next frame carries feedback on this action, never input before it occurs.
        post=np.roll(frames[:,:,27:32],-1,axis=1)
        tok=np.concatenate([frames[:,:,:27],post[:,:,1:],post[:,:,:1]],-1)
        ep=np.rint(frames[:,:,26]*self.k).astype('i')
        return self.prepare(tok,frames[:,:,:27],data['z'],targets,data['valid'].astype(bool),ep,
                            split['train'],split['val'])
    def evaluate(self,act,save):
        from paired import Protocol
        n,k,h=self.n,self.k,self.h
        p=Protocol('darkpoint',k,h)
        temporal=hasattr(act,'select')
        @jax.jit
        def simulate(params,layout,budget,keys):
            home,state=p.start(layout,budget,keys)
            def step(carry,t):
                s,mem,cache=carry
                q=j.concatenate([p.public(s,budget),(s.episode/k)[:,None]],-1)
                key=jax.random.fold_in(jax.random.PRNGKey(es(self.e)),t)
                if temporal:
                    command,proposal=act.select(params,*read(mem),q,key,cache,s.step)
                else:
                    command=act(params,*read(mem),q,key)
                nxt,event=p.step(s,home,layout,budget,command)
                feed=p.feedback(event)
                tok=j.concatenate([q,feed[:,1:5],feed[:,:1]],-1)
                mem=add(mem,tok,event.ended,event.valid)
                if temporal:
                    cache,trace=act.observe(cache,proposal,event.reward,event.valid,event.ended)
                else:
                    trace=command
                return (nxt,mem,cache),(s.episode,event.reward,event.cost,event.ended,event.valid,trace)
            return jax.lax.scan(step,(state,empty(n,self.l,k,32),act.initial(n) if temporal else ()),j.arange(k*h))[1]
        for i,sp,params,record in eval_cases(act,save):
            x,b,q=map(j.asarray,p.scenarios(es(self.e),11+i,n,sp))
            ep,r,c,end,v,u=map(np.asarray,simulate(params,x,b,q))
            assert (end.sum(0)==k).all() and np.isfinite(u).all()
            t,lane=np.nonzero(v)
            def agg(values):
                out=np.zeros((n,k))
                np.add.at(out,(lane,ep[t,lane]),values[t,lane])
                return out
            record(sp,world=np.asarray(x),reward=agg(r),success=agg(r)>0,cost=agg(c),
                 budget=np.broadcast_to(np.asarray(b)[:,None],(n,k)),length=agg(v),keys=np.asarray(q),
                 **(dict(reused=agg(u[...,0]),refreshes=agg(u[...,1])) if temporal else {}))

class XLand(Transfer):
    def __init__(self,e,s):
        super().__init__(e,s)
        sys.path[:0]=[str(ROOT.parent/a) for a in ('src','vendor')]
        import xminigrid
        from icrl_bench.envs.xland import ENV,data
        self.env,self.p=xminigrid.make(ENV)
        self.rs=lambda sp:data(REPO/'runs/xland_z64',sp)
    def rollout(self,params,rs,keys,k,act=None):
        from icrl_bench.learners.ppo.xland import ActorCritic,Context
        env=self.env
        temporal=hasattr(act,"select")
        n=len(rs.goal)
        def reset(rule,key):return env.reset(self.p.replace(ruleset=rule),key)
        def step(rule,state,a):return env.step(self.p.replace(ruleset=rule),state,a)
        if act is None:
            z=Context(64).apply({'params':params['context']},rs.goal,rs.rules)
        def episode(memory,pair):
            ep,reset_keys=pair
            ts=jax.vmap(reset)(rs,reset_keys)
            memory,cache=memory
            def one(carry,i):
                state,alive,mem,cache=carry
                obs=state.observation
                query=j.concatenate([obs.reshape(n,-1)/12.,rs.goal/15.,(i/self.h)*j.ones((n,1))],-1)
                key=jax.random.fold_in(jax.random.PRNGKey(self.s if act is None else es(self.e)),ep*self.h+i)
                if act is None:
                    a=jax.random.randint(key,(n,),0,6)
                    label=ActorCritic(64).apply({'params':params['actor_critic']},obs,z)[0].argmax(-1)
                else:
                    if temporal:
                        a,proposal=act.select(params,*read(mem),query,key,cache,i)
                    else:
                        a=act(params,*read(mem),query,key)
                nxt=jax.vmap(step)(rs,state,a)
                r=nxt.reward*alive
                token=j.concatenate([query,jax.nn.one_hot(a,6),nxt.last()[:,None],r[:,None]],-1)
                if act is None: output=(token,query,label,alive)
                else:
                    mem=add(mem,token,nxt.last(),alive)
                    if temporal:
                        cache,trace=act.observe(cache,proposal,r,alive,nxt.last())
                        output=(r,alive,trace)
                    else:
                        output=(r,alive)
                return (nxt,alive&~nxt.last(),mem,cache),output
            (_,_,memory,cache),out=jax.lax.scan(one,(ts,j.ones(n,bool),memory,cache),j.arange(self.h))
            return (memory,cache),out
        init=empty(n,self.l,self.k,64) if act is not None else ()
        out=jax.lax.scan(episode,(init,act.initial(n) if temporal else ()),(j.arange(k),keys))[1]
        return (z,out) if act is None else out
    def train(self):
        from icrl_bench.artifacts import restored
        params=restored(REPO/f'runs/xland_z64/teacher/{self.s}/policy-920.msgpack')['params']
        idx=np.random.default_rng([self.s,60]).choice(65536,512,replace=False)
        rs=jax.tree.map(lambda v:v[idx],self.rs('train'))
        keys=jax.random.split(jax.random.PRNGKey(self.s+90),(4,512))
        z,seq=jax.jit(lambda w,r,k:self.rollout(w,r,k,4))(params,rs,keys)
        def flatten(v):return np.moveaxis(np.asarray(v),2,0).reshape(512,4*self.h,*v.shape[3:])
        x,q,y,v=map(flatten,seq)
        ep=np.tile(np.repeat(np.arange(4),self.h),(512,1))
        assert x.shape[-1]==64
        return self.prepare(x,q,np.asarray(z),y,v,ep,np.arange(448),np.arange(448,512))
    def evaluate(self,act,save):
        run=jax.jit(lambda w,r,k:self.rollout(w,r,k,self.k,act))
        for i,sp,params,record in eval_cases(act,save):
            rs=self.rs(sp)
            keys=jax.random.split(jax.random.PRNGKey(es(self.e)+i),(self.k,self.n))
            r,v,*audit=run(params,rs,keys)
            extra={}
            if audit:
                trace=np.asarray(audit[0].sum(1))
                extra=dict(reused=trace[...,0].T,refreshes=trace[...,1].T)
            r=np.asarray(r.sum(1).T)
            length=np.asarray(v.sum(1).T)
            np.testing.assert_allclose(r,(r>0)*(1-.9*length/self.h),atol=2e-6)
            record(sp,world=np.load(REPO/f'runs/xland_z64/{sp}.npz')['ids'],reward=r,
                 success=r>0,length=length,keys=np.asarray(keys),**extra)

class Push(Transfer):
    def train(self):
        files=[base(self.e,self.s)/f'data{i}.npz' for i in range(50)]
        for path in files:
            if not path.exists():raise FileNotFoundError(path)
        array=[dict(np.load(f)) for f in files]
        x,y,g=[np.stack([row[k] for row in array]).astype('f') for k in ('x','y','goal')]
        tok=x.reshape(50,-1,41)
        ep=np.tile(np.repeat(np.arange(10),500),(50,1))
        return self.prepare(tok,tok[:,:,:36],g,y.reshape(50,-1,4),np.ones(ep.shape,bool),ep,
                            np.arange(45),np.arange(45,50))
    def evaluate(self,act,save):
        from belief_push import metaworld,setup
        from e51_eval import starts
        tasks=metaworld.ML1('push-v3',seed=es(self.e)).test_tasks
        envs=[setup(t) for t in tasks]
        n,k,h=self.n,self.k,self.h
        def infer(params,mem,q,key):return act(params,*read(mem),q,key)
        infer=jax.jit(infer)
        update=jax.jit(add)
        for i,sp in enumerate(('ID','OOD')):
            poses=[]
            for row,task in enumerate(tasks):
                envs[row].set_task(task)
                p,shift=starts(envs[row]._last_rand_vec,row)
                if i:p[:,3]=shift
                poses.append(p)
            mem=empty(n,self.l,k,41)
            reward=np.zeros((n,k))
            hit=np.zeros((n,k),bool)
            for ep in range(k):
                obs=[]
                for row,env in enumerate(envs):
                    env._last_rand_vec=poses[row][ep].copy()
                    obs.append(env.reset(seed=es(self.e)+100*row+ep)[0])
                    np.testing.assert_allclose(env._target_pos[:2],poses[row][ep,3:5])
                for t in range(h):
                    q=np.asarray(obs,dtype='f')
                    assert not q[:,-3:].any()
                    u=np.asarray(infer(act.params,mem,q[:,:36],jax.random.PRNGKey(es(self.e)+ep*h+t)))
                    assert np.isfinite(u).all()
                    results=[env.step(a.copy()) for env,a in zip(envs,u)]
                    obs,r,done,tr,info=zip(*results)
                    assert not any(done)
                    reward[:,ep]+=r
                    hit[:,ep]|=np.array([bool(v['success']) for v in info])
                    tok=np.column_stack([q[:,:36],u,np.asarray(r)/10]).astype('f')
                    mem=update(mem,tok,j.full((n,),t==h-1),j.ones(n,bool))
                note('Push',sp,ep+1,reward[:,ep].mean())
            save(sp,world=np.asarray(poses),reward=reward,success=hit)
        for env in envs:env.close()
