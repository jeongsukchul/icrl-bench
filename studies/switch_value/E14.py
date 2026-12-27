"""E14. Branch once at chunk 15. Preserve the original public goal and feedback."""
import sys,json
import jax
import jax.numpy as j
import numpy as np
import xminigrid as x
from icrl_bench.artifacts import restored
from icrl_bench.envs.xland import BLOCKS,CHUNK,ENV,K,T,data
from icrl_bench.pipelines.xland import summary,current
from icrl_bench.learners.ppo.xland_joint import ACTOR,code
from common import REPO,SC,SPLITS,write,digest

EXP='E14'
SRC=REPO/'runs/xland_z64'
env,p=x.make(ENV)
assert (K,CHUNK,BLOCKS,p.max_steps)==(20,81,3,243)
def one(rs,keys,params,other,root,mode):
    args=p.replace(ruleset=rs)
    def block(carry,i):
        ts,alive,prev,tokens,mask=carry
        b=i%BLOCKS
        token=j.concatenate((prev,current(ts.observation,rs.goal,b)))
        tokens=tokens.at[i].set(j.where(alive,token,0))
        mask=mask.at[i].set(alive)
        key=jax.random.fold_in(root,i)
        def infer(w,arm):
            return code(w,arm,tokens[None],mask[None],i[None],key[None])[1][0]
        intervene=(i==5*BLOCKS) & (mode>0)
        # mode 2 is an A/A substitution through the same switching path.
        use_alt=intervene & (mode==1)
        z=jax.lax.cond(use_alt,lambda:infer(other,'direct_ip'),lambda:infer(params,'fm'))
        actor=jax.lax.cond(intervene,lambda:jax.lax.cond(mode==2,lambda:params['actor'],lambda:other['actor']),
                           lambda:params['actor'])
        def step(st,k):
            obs,live=st
            logits=ACTOR.apply(actor,obs.observation,z,rs.goal)[0]
            a=jax.random.categorical(k,logits)
            nxt=env.step(args,obs,a)
            return (nxt,live & ~nxt.last()),(obs.observation,a,nxt.observation,nxt.reward*live,live,j.isfinite(logits).all())
        actions=jax.random.split(keys[i//BLOCKS,1],p.max_steps).reshape(BLOCKS,CHUNK,2)[b]
        (nxt,live),seq=jax.lax.scan(step,(ts,alive),actions)
        update=j.concatenate((summary(*seq[:5]),(alive & ~live)[None]))
        prev=j.where(alive,update,prev)
        nxt=jax.lax.cond(b==BLOCKS-1,lambda:env.reset(args,keys[j.minimum(i//BLOCKS+1,K-1),0]),lambda:nxt)
        return (nxt,live | (b==BLOCKS-1),prev,tokens,mask),(seq[3].sum(),seq[4].sum(),seq[5].all())
    ts=env.reset(args,keys[0,0])
    init=(ts,j.bool_(True),j.zeros(369),j.zeros((T,540)),j.zeros(T,bool))
    (_,_,_,tokens,_),(r,l,ok)=jax.lax.scan(block,init,j.arange(T))
    return r.reshape(K,BLOCKS).sum(1),l.reshape(K,BLOCKS).sum(1),ok.all(),tokens[:5*BLOCKS+1]

run=jax.jit(jax.vmap(one,in_axes=(0,0,None,None,0,None)))
def load(seed,arm):
    f=REPO/'runs/xland_joint'/arm/str(seed)
    cfg=json.loads((f/'config.json').read_text())
    assert cfg['steps']==30000000 and cfg['seed']==seed and cfg['arm']==arm
    h=digest(f/'model.msgpack')
    with np.load(f/'ID.npz') as a:
        assert str(a['model_sha'])==h
    return restored(f/'model.msgpack'),h

def main(seed):
    assert jax.default_backend()=='gpu' and len(jax.devices())==1
    a,ha=load(seed,'fm')
    b,hb=load(seed,'direct_ip')
    for sp in SPLITS:
        es=SC[EXP][-1]-100*(sp=='dev')
        tag='valid' if sp=='dev' else sp
        tasks=data(SRC,tag)
        with np.load(SRC/(tag+'.npz')) as file:
            ids=file['ids']
        root=jax.random.fold_in(jax.random.PRNGKey(es),SPLITS.index(sp))
        k1,k2=jax.random.split(root)
        keys=jax.random.split(k1,(256,K,2))
        noise=jax.random.split(k2,256)
        def eval_one(i):
            r,l,ok,history=map(np.asarray,run(tasks,keys,a,b,noise,j.int32(i)))
            assert ok.all()
            np.testing.assert_allclose(r,(r>0)*(1-.9*l/243),atol=2e-6)
            return r,l,history
        base=eval_one(0)
        aa=seed==42 and sp=='dev'
        if aa:
            for v,w in zip(base,eval_one(2)):
                np.testing.assert_array_equal(v,w)
        alt=eval_one(1)
        np.testing.assert_array_equal(base[2],alt[2])
        write(EXP,seed,sp,np.stack([base[0],alt[0]]),np.stack([base[1],alt[1]]),
              dict(base=ha,other=hb,code=digest(__file__),aa=aa,task_sha=digest(SRC/(tag+'.npz'))),
              world=ids,world_key=keys,noise=noise)
if __name__=='__main__':
    main(int(sys.argv[1]))
