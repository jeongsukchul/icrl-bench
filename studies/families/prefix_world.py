"""Public observations and expert labels stay separate, including in online collection."""
import numpy as np
import jax
import jax.numpy as j
from prefix_spec import *
from functools import partial

def key(s,i):
    return jax.random.fold_in(jax.random.PRNGKey(s),i)

def grid(e,s,split):
    _,n,k,h,_,_,d,a,_=TASKS[e]
    es=eval_seed(e)
    train=split=='train'
    if not train:
        with np.load(ROOT/f'raw/E{TASKS[e][5]}-42-DPT-{split}.npz') as f:
            return {name:f[name] for name in (['world','starts'] if e in ROOM else ['world','order'])}
    if e in ROOM:
        d=int(TASKS[e][0][4:])
        cells=np.indices((d,d)).reshape(2,-1).T
        np.random.RandomState(0).shuffle(cells)
        goals=cells[:-n]
        # Include repeated histories for small grids.
        goals=goals[np.arange(max(512,len(goals)))%len(goals)]
        return dict(world=goals,starts=np.zeros((len(goals),k,2),'i'))
    rng=np.random.default_rng([s,58])
    return dict(world=rng.integers(48,size=8192),order=rng.integers(3,size=(8192,10)))

class Game:
    def __init__(self,e,s):
        self.e,self.s=e,s
        self.name,self.n,self.k,self.h,self.l,self.old,self.d,self.a,_=TASKS[e]
        self.es=eval_seed(e)
        self.sets={}
        self.paper=e in (86,87,89)
        if e in ROOM or e==90:
            for sp in ('train',*SPLITS):self.sets[sp]=grid(e,s,sp)
            if e==90:
                with np.load(ROOT.parent/'alchemy_p9_1216/control.npz') as f:
                    self.rules,self.reward,self.outcome=[j.asarray(f[x]) for x in ('physics','r','t')]
        elif e in (81,86,87,88):
            from commit_transfer import world
            from screen_world import World
            self.env={}
            for sp in ('train',*SPLITS):
                w=world(self.old,sp) if e in (81,86) else World(self.old,sp)
                self.env[sp]=w
                self.sets[sp]=dict(world=w.task,starts=w.starts)
                if e==88:
                    from prefix_physics import lake_arrays
                    self.sets[sp].update(lake_arrays(w))
        elif e==80:
            from commit_direct import dark_teacher,offline
            from e30_train import ARCHIVE,INPUT
            import json
            self.dp,self.ctrl,self.cfg=dark_teacher(s)
            ids=np.asarray(json.loads((INPUT/'split.json').read_text())['train'])
            with np.load(ARCHIVE) as f:
                self.sets['train']=dict(world=f['layout'][ids],budget=f['budget'][ids],keys=f['seeds'][ids])
            for sp in SPLITS:
                with np.load(ROOT/f'raw/E59-42-DPT-{sp}.npz') as f:
                    self.sets[sp]=dict(world=f['world'],budget=f['budget'][:,0],keys=f['keys'])
        elif e==82:
            from belief_transfer import XLand
            self.xl=XLand('E60',s)
            from icrl_bench.artifacts import restored
            self.expert=restored(REPO/f'runs/xland_z64/teacher/{s}/policy-920.msgpack')['params']
            self.rules={}
            for sp in ('train',*SPLITS):
                ix=(np.random.default_rng([s,60]).choice(65536,512,replace=False)[:448]
                    if sp=='train' else np.arange(self.n))
                self.rules[sp]=jax.tree.map(lambda a:a[ix],self.xl.rs(sp))
                if sp=='train':
                    self.sets[sp]=dict(world=ix,keys=np.asarray(jax.random.split(key(s,90),(len(ix),self.k))))
                else:
                    with np.load(ROOT/f'raw/E60-42-DPT-{sp}.npz') as f:
                        self.sets[sp]=dict(world=f['world'],keys=f['keys'].swapaxes(0,1))
        elif e==89:
            from prefix_physics import push_setup
            push_setup(self)
        self.ntrain=len(self.sets['train']['world'])

    def target(self):
        e=self.e
        w=self.sets['train']['world']
        if e==80:return w.reshape(len(w),18)/1.5
        if e==82:
            from icrl_bench.learners.ppo.xland import Context
            r=self.rules['train']
            return np.asarray(Context(64).apply({'params':self.expert['context']},r.goal,r.rules))
        if e in ROOM:return w*2/(int(self.name[4:])-1)-1
        if e==90:return np.asarray(self.rules)[w]
        if e==89:return self.push_z
        return self.env['train'].z

    def data(self,sp,ix):
        a={k:j.asarray(v[ix]) for k,v in self.sets[sp].items() if not (self.e==88 and k=='world')}
        if self.e==82:a['rs']=jax.tree.map(lambda v:v[ix],self.rules[sp])
        return a

    def make_roll(self,agent,train,random=False):
        e,k,h=self.e,self.k,self.h
        expert_eval = getattr(agent,'expert_eval',False)
        if expert_eval:
            assert not train and not random and e in (80,82)
        if self.paper:
            from prefix_physics import python_roll
            return python_roll(self,agent,train,random)
        if e==80:
            from commit_dark import T
            p=self.dp
        if e==82:
            from icrl_bench.learners.ppo.xland import ActorCritic,Context
            env=self.xl.env
            def xreset(rs,k):return env.reset(self.xl.p.replace(ruleset=rs),k)
            def xstep(rs,ts,a):return env.step(self.xl.p.replace(ruleset=rs),ts,a)

        @jax.jit
        def run(params,w,seed,limit,mode,ood):
            n=len(w['keys'] if e in (80,82) else w['starts'] if e==88 else w['world'])
            goal=w.get('world')
            ids=j.arange(n)
            if e==80:
                home,state=p.start(goal,w['budget'],w['keys'])
                if train or expert_eval:z=T.encode_context(self.ctrl,p.context(goal),self.cfg)
            elif e==82:
                rs=w['rs']
                if train or expert_eval:z=Context(64).apply({'params':self.expert['context']},rs.goal,rs.rules)
                state=()
            else:state=()
            def episode(carry,i):
                st,mem=carry
                if e in ROOM or e==81:
                    pos=w['starts'][:,i]
                    if e==81:
                        pos=j.stack((j.zeros(n),pos[:,0]*j.where(ood,.30,.12)),1)
                        st=(pos,j.zeros_like(pos))
                    else:st=pos.astype(j.int32)
                if e==82:st=jax.vmap(xreset)(rs,w['keys'][:,i])
                if e==88:st=j.zeros((n,2),j.int32)
                def step(c,t):
                    st,mem,live=c
                    rk=key(seed,i*h+t)
                    tm=j.stack((j.full(n,i/k),j.full(n,t/h)),1)
                    if e in ROOM:
                        d=int(self.name[4:])
                        q=j.concatenate((st*2./(d-1)-1,tm),1)
                        dx,dy=(goal-st).T
                        label=j.where(dy!=0,j.where(dy>0,2,3),j.where(dx!=0,(dx<0).astype(j.int32),4))
                    elif e==81:
                        pos,last=st
                        left=pos[:,0]<.5
                        q=j.concatenate((pos,last,left[:,None],tm),1)
                        speed=.055*goal[:,2]
                        dest=j.stack((j.where(left,.5,1.),j.where(left,.6*(goal[:,0]-1),goal[:,1])),1)
                        delta=dest-pos
                        label=delta/j.maximum(speed,j.linalg.norm(delta,axis=1))[:,None]
                    elif e==88:
                        q=j.concatenate((st/6.,tm),1)
                        label=w['oracle'][ids,st[:,0],st[:,1]]
                    elif e==90:
                        axis=w['order'][:,i]
                        q=j.concatenate((jax.nn.one_hot(axis,3),tm),1)
                        label=self.reward[goal,axis].argmax(-1)
                    elif e==80:
                        q=j.concatenate((p.public(st,w['budget']),(st.episode/k)[:,None]),1)
                        if getattr(self,'reveal_corners',False):q=j.concatenate((q,j.abs(goal[:,0])/1.5,goal[:,1:].reshape(n,-1)/1.5),1)
                        if train or expert_eval:label=j.tanh(T.action_from_code(self.ctrl,q[:,:26],z,self.cfg)[0])
                    elif e==82:
                        q=j.concatenate((st.observation.reshape(n,-1)/12.,rs.goal/15.,tm[:,1:],tm[:,:1]),1)
                        if train or expert_eval:label=ActorCritic(64).apply({'params':self.expert['actor_critic']},st.observation,z)[0].argmax(-1)
                    if expert_eval:
                        a,proposal=label,()
                    elif random:
                        if e==81:
                            plan=w['proposal'][:,i]
                            dest=j.stack((j.where(left,.5,1.),j.where(left,.6*(plan[:,0]-1),plan[:,1])),1)
                            delta=dest-pos
                            a=delta/j.maximum(speed,j.linalg.norm(delta,axis=1))[:,None]
                        else:a=jax.random.randint(rk,(n,),0,self.a)
                    else:
                        a,proposal=agent.act(params,mem,q,rk,i,mode)
                        if train:
                            demo = params['demonstrate'] if getattr(agent,'paired_collection',False) else limit==1
                            a=j.where(demo,label,a)
                    cost=j.zeros(n)
                    done=j.full(n,t==h-1)
                    extra=[]
                    if e in ROOM:
                        nxt=(st+j.array([[1,0],[-1,0],[0,1],[0,-1],[0,0]])[a]).clip(0,d-1)
                        r=(nxt==goal).all(1).astype(float)
                        extra=[nxt*2./(d-1)-1]
                    elif e==81:
                        u=a/j.maximum(1,j.linalg.norm(a,axis=1,keepdims=True))
                        step=speed[:,None]*u
                        cross=left&(pos[:,0]+step[:,0]>=.5-1e-7)
                        step*=j.where(cross,(.5-pos[:,0])/j.maximum(1e-12,step[:,0]),1.)[:,None]
                        new=pos+step
                        new=new.at[:,0].set(j.where(cross,.5,new[:,0]))
                        cost=(cross&(j.abs(new[:,1]-.6*(goal[:,0]-1))>.10)).astype(float)
                        r=(j.hypot(new[:,0]-1,new[:,1]-goal[:,1])<.115).astype(float)
                        done=done|(r>0)|(cost>0)
                        extra=[new,cost[:,None]]
                        nxt=(new,u)
                    elif e==88:
                        direct=j.array([[1,0],[-1,0],[0,1],[0,-1]])[a]
                        nxt=(st+direct*(~(ood&w['slip'][:,i,t]))[:,None]).clip(0,5)
                        tile=w['tiles'][ids,nxt[:,0],nxt[:,1]]
                        r=(tile==1).astype(float)
                        done=done|(tile!=0)
                        extra=[nxt/6.]
                    elif e==90:
                        nxt=st
                        r=self.reward[goal,axis,a].astype(float)
                        extra=[jax.nn.one_hot(self.outcome[goal,axis,a],8)]
                    elif e==80:
                        nxt,ev=p.step(st,home,goal,w['budget'],a)
                        nxt=jax.tree.map(lambda x,y:j.where(live.reshape((n,)+(1,)*(x.ndim-1)),x,y),nxt,st)
                        r,cost,done=ev.reward,ev.cost,ev.ended
                        extra=[p.sensor(ev),cost[:,None]]
                    elif e==82:
                        nxt=jax.vmap(xstep)(rs,st,a)
                        r=nxt.reward
                        done=nxt.last()
                    action=a if e in CONT else jax.nn.one_hot(a,self.a)
                    tok=j.concatenate([q,action,*extra,done[:,None],r[:,None]/(15 if e==90 else 1)],1).astype(j.float32)
                    hit=r==(15 if e==90 else 1) if e==90 else r>0
                    if not random:mem=agent.update(params,mem,i,tok,live,hit,proposal)
                    if train and getattr(agent,'record_proposal',False):
                        # Privileged label is retained only as the target. Never append it to memory.
                        trace=(j.concatenate((proposal,action),-1),q,label,live)
                    else:
                        trace=(tok,q,label,live) if train else (r*live,cost*live,hit&live,live)
                    if getattr(agent,'cross_tape',False):
                        assert not train and not random
                        trace=(*trace,a,j.where(live[:,None],tok,0.))
                    if getattr(agent,'noise_probe',False):
                        assert not train and e in (80,81)
                        trace=(*trace,j.where(live[:,None],proposal,0.))
                    if getattr(agent,'attempt_trace',False):
                        assert not train and e in (80,81,82,84,86,90)
                        visible=proposal[0] if getattr(agent,'trace_stats',False) else proposal
                        trace=(*trace,visible,j.where(live[:,None],tok,0.))
                    if getattr(agent,'route_trace',False):
                        assert not train and e==81
                        trace=(*trace,proposal,new,live & cross & (cost==0))
                    return (nxt,mem,live&~done),trace
                def play(args):
                    st,mem=args
                    (st,mem,_),out=jax.lax.scan(step,(st,mem,j.ones(n,bool)),j.arange(h))
                    return (st if e==80 else (),mem),out
                inp=(st,mem)
                if not train:return play(inp)
                trace=jax.eval_shape(step,(st,mem,j.ones(n,bool)),j.int32(0))[1]
                return jax.lax.cond(i<limit,play,lambda args:((args[0] if e==80 else (),args[1]),
                     jax.tree.map(lambda x:j.zeros((h,*x.shape),x.dtype),trace)),inp)
            init=() if random else agent.init(n)
            count=getattr(agent,'collect_episodes',k) if train else k
            if getattr(agent,'compact_attempts',False):
                # One constant proposal per episode. Keep a singleton step dimension.
                def compact(carry,i):
                    carry,trace=episode(carry,i)
                    return carry,(*trace[:4],trace[4][:1],trace[5])
                return jax.lax.scan(compact,(state,init),j.arange(count))[1]
            return jax.lax.scan(episode,(state,init),j.arange(count))[1]
        def collect(params,sp,ix,limit,mode,seed):
            data=self.data(sp,ix)
            if e==81 and random:
                rr=np.random.default_rng(seed)
                data['proposal']=j.asarray(np.stack([rr.integers(3,size=(len(ix),k)),rr.uniform(-.75,.75,(len(ix),k))],-1))
            result=run(params,data,seed,j.int32(limit),j.int32(mode),sp in ('OOD','Slip'))
            if train:
                return tuple(np.moveaxis(np.asarray(a),2,0).reshape(len(ix),a.shape[0]*h,*a.shape[3:]) for a in result)
            if getattr(agent,'cross_tape',False):
                r,c,y,v,a,tok=map(np.asarray,result)
                trans=lambda x:np.moveaxis(x,2,0)
                return r.sum(1).T,c.sum(1).T,y.any(1).T,v.sum(1).T,trans(a),trans(tok)
            if getattr(agent,'attempt_trace',False):
                r,c,y,v,z,tok=map(np.asarray,result)
                return (r.sum(1).T,c.sum(1).T,y.any(1).T,v.sum(1).T,
                        z[:,0].transpose(1,0,2),tok.transpose(2,0,1,3))
            if getattr(agent,'route_trace',False):
                r,c,y,v,z,xy,passed=map(np.asarray,result)
                length=v.sum(1).T
                end=xy[np.arange(k)[None,:],length-1,np.arange(len(ix))[:,None]]
                return r.sum(1).T,c.sum(1).T,y.any(1).T,length,z[:,0].transpose(1,0,2),end,passed.any(1).T
            if getattr(agent,'noise_probe',False):
                r,c,y,v,probe=map(np.asarray,result)
                return r.sum(1).T,c.sum(1).T,y.any(1).T,v.sum(1).T,probe.sum(1).transpose(1,0,2)
            r,c,y,v=map(np.asarray,result)
            return r.sum(1).T,c.sum(1).T,y.any(1).T,v.sum(1).T
        return collect
