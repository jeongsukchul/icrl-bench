"""XLand. Intervene after the first solved episode, retaining common random numbers."""
from screen_spec import *
from common import note,write
import sys,json
sys.path[:0]=[str(ROOT.parent/a) for a in ('src','vendor')]
import jax
import jax.numpy as j
import xminigrid as x
from icrl_bench.artifacts import restored
from icrl_bench.envs.xland import BLOCKS,CHUNK,ENV,T,data
from icrl_bench.pipelines.xland import summary,current,encode
from icrl_bench.learners.ppo.xland_joint import ACTOR,code,draw_candidates
from icrl_bench.learners.ppo.xland import ActorCritic
from e53_specs import SRC,model

env,p=x.make(ENV)
_,N,K,H=TASKS[71]
assert (K,CHUNK,BLOCKS,p.max_steps,T)==(20,81,3,243,60)
modes=['Base','True','Swap','Clear']

def build(arm):
    def one(rs,keys,params,root,true,swap,mode):
        args=p.replace(ruleset=rs)
        def block(carry,i):
            ts,alive,prev,tokens,mask,first=carry
            b=i%BLOCKS
            ep=i//BLOCKS
            old=ep>first
            clear=old&(mode==3)&(b==0)
            prev=j.where(clear,0.,prev)
            tokens=j.where(clear,0.,tokens)
            mask=mask&~clear
            token=j.concatenate((prev,current(ts.observation,rs.goal,b)))
            tokens=tokens.at[i].set(j.where(alive,token,0))
            mask=mask.at[i].set(alive)
            h,z,*_=code(params,arm,tokens[None],mask[None],i[None],jax.random.fold_in(root,i)[None])
            z=j.where(old&(mode==1),true,j.where(old&(mode==2),swap,z[0]))
            def step(st,k):
                obs,live=st
                logits=ACTOR.apply(params['actor'],obs.observation,z,rs.goal)[0]
                a=jax.random.categorical(k,logits)
                nxt=env.step(args,obs,a)
                return (nxt,live&~nxt.last()),(obs.observation,a,nxt.observation,nxt.reward*live,live)
            rnd=jax.random.split(keys[ep,1],H).reshape(BLOCKS,CHUNK,2)[b]
            (nxt,live),seq=jax.lax.scan(step,(ts,alive),rnd)
            hit=seq[3].sum()>0
            first=j.where(hit,j.minimum(first,ep),first)
            update=j.concatenate((summary(*seq),(alive & ~live)[None]))
            prev=j.where(alive,update,prev)
            nxt=jax.lax.cond(b==BLOCKS-1,lambda:env.reset(args,keys[j.minimum(ep+1,K-1),0]),lambda:nxt)
            return (nxt,live|(b==BLOCKS-1),prev,tokens,mask,first),(seq[3].sum(),seq[4].sum(),h[0],ts.observation,seq[1],z)
        init=(env.reset(args,keys[0,0]),j.bool_(True),j.zeros(369),j.zeros((T,540)),j.zeros(T,bool),j.int32(K))
        return jax.lax.scan(block,init,j.arange(T))[1]
    return jax.jit(jax.vmap(one,in_axes=(0,0,None,0,0,0,None)))

def main(s,a):
    check(71)
    assert jax.default_backend()=='gpu' and len(jax.devices())==1
    t=SRC/f'teacher/{s}/policy-920.msgpack'
    f=model(s,a)
    config=json.loads((f.parent/'config.json').read_text())
    assert config['encoder']==sha(t) and config['arm']==a and config['steps']==30000000
    assert str(np.load(f.parent/'ID.npz')['model_sha'])==sha(f)
    teacher,params=restored(t)['params'],restored(f)
    run=build(a)
    @jax.jit
    def probe(h,obs,goals,keys):
        z=draw_candidates(params['head'],a,h,keys,32)
        def pair(v):
            logits=ACTOR.apply(params['actor'],obs,v,goals)[0]
            expert=ActorCritic(64).apply({'params':teacher['actor_critic']},obs,v,None)[0]
            return jax.nn.softmax(logits),jax.nn.softmax(expert)
        return z,*jax.vmap(pair,1,1)(z)
    for jx,sp in enumerate(SPLITS):
        check(71)
        rs=data(SRC,sp)
        ids=np.load(SRC/(sp+'.npz'))['ids']
        true=encode(teacher,rs)
        np.testing.assert_allclose(true,np.load(SRC/f'eval-920/{sp}-{s}.npz')['teacher_code'][:,0] if np.load(SRC/f'eval-920/{sp}-{s}.npz')['teacher_code'].ndim==3 else np.load(SRC/f'eval-920/{sp}-{s}.npz')['teacher_code'],atol=2e-5)
        ka,kb,kc=jax.random.split(jax.random.fold_in(jax.random.PRNGKey(es(71)),jx),3)
        keys,noise=jax.random.split(ka,(N,K,2)),jax.random.split(kb,N)
        for i,m in enumerate(modes):
            note(s,sp,a,m)
            r,l,h,obs,cmd,z=jax.tree.map(np.asarray,run(rs,keys,params,noise,true,j.roll(true,1,0),j.int32(i)))
            assert np.isfinite(z).all()
            r,l=(v.reshape(N,K,3).sum(-1) for v in (r,l))
            np.testing.assert_allclose(r,(r>0)*(1-.9*l/H),atol=2e-6)
            if i==0:
                pre=np.cumsum(r>0,1)==(r>0)
                ref=cmd.copy()
                before=r.copy()
                probes=[]
                for k in range(K):
                    y=probe(h[:,3*k],obs[:,3*k],rs.goal,jax.random.split(jax.random.fold_in(kc,k),N))
                    probes.append(diag(*map(np.asarray,y)))
                extra={k:np.stack([v[k] for v in probes],1) for k in probes[0]}
            else:
                np.testing.assert_array_equal(cmd.reshape(N,K,H)[pre],ref.reshape(N,K,H)[pre])
                np.testing.assert_array_equal(r[pre],before[pre])
            write(path(71,s,a+m,sp),reward=r,length=l,success=r>0,ids=ids,keys=keys,noise=noise,
                  seed=s,split=sp,eval_seed=es(71),spec=sha(SPEC),actor=sha(f),teacher=sha(t),
                  **(extra if not i else {}))
if __name__=='__main__':main(int(sys.argv[1])%100,sys.argv[2])
