"""E79. Reuse identical XLand worlds and test fresh-vs-locked innovations."""
import sys
from commit_specs import *
from commit_direct import fit,apply,empty,add,read,jax,j
from belief_transfer import XLand
from commitment import Controller
import belief_specs as old

def sampler(s):
    game=XLand('E60',s)
    from icrl_bench.artifacts import restored
    from icrl_bench.learners.ppo.xland import ActorCritic,Context
    expert=restored(REPO/f'runs/xland_z64/teacher/{s}/policy-920.msgpack')['params']
    ix=np.random.default_rng([s,60]).choice(65536,512,replace=False)[:448]
    rules=jax.tree.map(lambda x:x[ix],game.rs('train'))
    def reset(rs,key):return game.env.reset(game.p.replace(ruleset=rs),key)
    def step(rs,ts,a):return game.env.step(game.p.replace(ruleset=rs),ts,a)
    @jax.jit
    def run(w,rs,k):
        n=32
        z=Context(64).apply({'params':expert['context']},rs.goal,rs.rules)
        def episode(mem,ep):
            keys=jax.random.split(jax.random.fold_in(jax.random.PRNGKey(s+498),k*20+ep),n+1)
            ts=jax.vmap(reset)(rs,keys[:n])
            def act(state,i):
                ts,live,mem=state
                q=j.concatenate([ts.observation.reshape(n,-1)/12.,rs.goal/15.,j.full((n,1),i/243)],-1)
                label=ActorCritic(64).apply({'params':expert['actor_critic']},ts.observation,z)[0].argmax(-1)
                pred=jax.random.categorical(jax.random.fold_in(keys[-1],i),apply(79,w,*read(mem),q))
                a=j.where(k==1,label,pred)
                nxt=jax.vmap(step)(rs,ts,a)
                tok=j.concatenate([q,jax.nn.one_hot(a,6),nxt.last()[:,None],(nxt.reward*live)[:,None]],-1)
                mem=add(mem,tok,nxt.last(),live)
                return (nxt,live&~nxt.last(),mem),(tok,q,label,live)
            (_,_,mem),v=jax.lax.scan(act,(ts,j.ones(n,bool),mem),j.arange(243))
            return mem,v
        init=empty(n,81,20,64)
        blank=jax.tree.map(lambda a:j.zeros(a.shape,a.dtype),jax.eval_shape(episode,init,j.int32(0))[1])
        def active(mem,i):
            return jax.lax.cond(i<k,lambda:episode(mem,i),lambda:(mem,blank))
        return jax.lax.scan(active,init,j.arange(20))[1]
    def collect(w,idx,k):
        batch=jax.tree.map(lambda v:v[idx],rules)
        seq=run(w,batch,j.int32(k))
        out=[np.moveaxis(np.asarray(a),2,0).reshape(32,4860,*a.shape[3:]) for a in seq]
        return (*out,np.broadcast_to(np.repeat(np.arange(20),243),(32,4860)))
    return collect

class Hold(Controller):
    def select(self,params,x,mask,q,key,cache,step):
        actor,est=params
        prev,saved,found=cache
        rk,ak=jax.random.split(key)
        draw=jax.random.normal(rk,(1,len(x),self.d)).swapaxes(0,1)
        noise=j.where(found[:,None,None],saved,draw)
        z=self.net.apply(est,x,mask,rk,1,noise=noise,method=self.net.draw)
        logits=self.actor.apply(actor,x,mask,q,z)
        return jax.random.categorical(ak,logits),(noise,noise,found,~found)
    def cases(self,save):
        for i,sp in enumerate(SPLITS):
            if not raw(79,self.s,self.kind+'Hold',sp).exists():
                yield i,sp,self.params,save

def main(s):
    check(79)
    assert jax.default_backend()=='gpu' and len(jax.devices())==1
    game=XLand('E60',s)
    for m in ('DPT','Point','FMBase','GaussianBase','FMZ','GaussianZ'):
        source='E60' if m in ('Point','DPT') else 'E64'
        receipt=json.loads((out_old:=ROOT/f'reports/{source}/check.json').read_text())['sha256']
        for sp in SPLITS:
            f=old.raw(source,s,m,sp)
            assert digest(f)==receipt[f.name]
            if raw(79,s,m,sp).exists():continue
            with np.load(f) as d:
                assert int(d['eval_seed'])==2026122460
                save(79,s,m,sp,'commit_xland.py',parent=digest(f),**{k:d[k] for k in ('world','keys','reward','success','length')})
    for kind in ('FM','Gaussian'):
        ctrl=Hold('E64',s,kind)
        def record(sp,**d):
            save(79,s,kind+'Hold',sp,'commit_xland.py',**d,actor=ctrl.hashes[0],estimator=ctrl.hashes[1])
        game.evaluate(ctrl,record)
    w=fit(79,s,'ASTEROID')
    def act(w,x,mask,q,key):
        return jax.random.categorical(jax.random.split(key)[1],apply(79,w,x,mask,q))
    act.params=w
    def store(sp,**d):
        if not raw(79,s,'ASTEROID',sp).exists():
            save(79,s,'ASTEROID',sp,'commit_xland.py',actor=digest(folder(79,s)/'ASTEROID.msgpack'),**d)
    game.evaluate(act,store)
if __name__=='__main__':main(int(sys.argv[1]))
