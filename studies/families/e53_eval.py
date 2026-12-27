"""Reuse the first successful episode's block-wise inputs in the trained XLand actors."""
import sys,json
import numpy as np
from common import note,write
from e53_specs import *
sys.path[:0]=[str(ROOT.parent/a) for a in ('src','vendor')]
import jax
import jax.numpy as j
import xminigrid as x
from icrl_bench.artifacts import restored
from icrl_bench.envs.xland import BLOCKS,CHUNK,ENV,T,data
from icrl_bench.pipelines.xland import summary,current
from icrl_bench.learners.ppo.xland_joint import ACTOR,code
env,p=x.make(ENV)
assert (K,CHUNK,BLOCKS,p.max_steps,T)==(20,81,3,243,60)

def build(arm):
    def one(rs,keys,params,root,mode):
        args=p.replace(ruleset=rs)
        def block(carry,i):
            ts,alive,prev,tokens,mask,first,size,zmem,tape=carry
            b=i%BLOCKS
            ep=i//BLOCKS
            token=j.concatenate((prev,current(ts.observation,rs.goal,b)))
            tokens=tokens.at[i].set(j.where(alive,token,0))
            mask=mask.at[i].set(alive)
            old=(ep>first)&(mode!=5)
            covered=old&(b*CHUNK<size)
            pick=j.where(covered&(mode==1),first*BLOCKS+b,j.where(covered&(mode==2),T+b,i))
            def infer(key):
                return code(params,arm,tokens[None],mask[None],i[None],key[None])[1][0]
            predicted=infer(jax.random.fold_in(root,pick))
            z=j.where(covered&((mode==3)|(mode==6)),zmem[b],predicted)
            variability=j.float32(0.)
            if arm in ('fm','gaussian'):
                other=infer(jax.random.fold_in(root,T+BLOCKS+i))
                variability=j.square(predicted-other).mean()/2
            zmem=zmem.at[b].set(j.where((first==K)&alive,z,zmem[b]))
            act_ep=j.where(covered&(mode==6),first,ep)
            random=jax.random.split(keys[act_ep,1],H).reshape(BLOCKS,CHUNK,2)[b]
            def step(st,inputs):
                obs,live=st
                k,t=inputs
                logits=ACTOR.apply(params['actor'],obs.observation,z,rs.goal)[0]
                sampled=jax.random.categorical(k,logits)
                replay=(mode==4)&old&(b*CHUNK+t<size)
                a=j.where(replay,tape[b,t],sampled)
                nxt=env.step(args,obs,a)
                return (nxt,live&~nxt.last()),(obs.observation,a,nxt.observation,nxt.reward*live,live,j.isfinite(logits).all(),live&replay)
            (nxt,live),seq=jax.lax.scan(step,(ts,alive),(random,j.arange(CHUNK)))
            tape=tape.at[b].set(j.where(first==K,seq[1],tape[b]))
            hit=seq[3].sum()>0
            size=j.where((first==K)&hit,b*CHUNK+seq[4].sum(),size)
            first=j.where(hit,j.minimum(first,ep),first)
            update=j.concatenate((summary(*seq[:5]),(alive & ~live)[None]))
            prev=j.where(alive,update,prev)
            nxt=jax.lax.cond(b==BLOCKS-1,lambda:env.reset(args,keys[j.minimum(ep+1,K-1),0]),lambda:nxt)
            carry=(nxt,live | (b==BLOCKS-1),prev,tokens,mask,first,size,zmem,tape)
            return carry,dict(reward=seq[3].sum(),length=seq[4].sum(),cmd=j.where(seq[4],seq[1],-1).astype(j.int8),
                   pick=pick,z=z,replay=seq[6].sum(),var=variability,ok=seq[5].all()&j.isfinite(z).all())
        ts=env.reset(args,keys[0,0])
        init=(ts,j.bool_(True),j.zeros(369),j.zeros((T,540)),j.zeros(T,bool),j.int32(K),j.int32(0),
              j.zeros((BLOCKS,64)),j.zeros((BLOCKS,CHUNK),j.int32))
        return jax.lax.scan(block,init,j.arange(T))[1]
    return jax.jit(jax.vmap(one,in_axes=(0,0,None,0,None)))

def main(s,arm):
    assert jax.default_backend()=='gpu' and len(jax.devices())==1
    f=model(s,arm)
    cfg=json.loads((f.parent/'config.json').read_text())
    assert cfg['steps']==30000000 and cfg['seed']==s and cfg['arm']==arm
    with np.load(f.parent/'ID.npz') as a:assert str(a['model_sha'])==sha(f)
    params=restored(f)
    run=build(arm)
    for sp in SPLITS:
        rs=data(SRC,sp)
        with np.load(SRC/(sp+'.npz')) as a:ids=a['ids']
        a,b=jax.random.split(jax.random.fold_in(jax.random.PRNGKey(ES),SPLITS.index(sp)))
        keys=jax.random.split(a,(N,K,2))
        noise=jax.random.split(b,N)
        with np.load(ROOT.parent/f'switch_value_1217/raw/E14-{s}-{sp}.npz') as q:
            np.testing.assert_array_equal(ids,q['world'])
            assert sha(SRC/(sp+'.npz')) in str(q['provenance'])
            assert not (np.all(q['world_key']==keys,-1).any() or np.all(q['noise']==noise,-1).any())
        for case in CASES:
            target=path(s,arm,sp,case)
            if target.exists():continue
            keyset=keys if case=='Fresh' else keys.at[:,:,0].set(keys[:,:1,0])
            def calc(mode):
                note(s,sp,case,arm,mode)
                v=jax.tree.map(np.asarray,run(rs,keyset,params,noise,j.int32(mode)))
                assert v.pop('ok').all()
                return {k:x.reshape(N,K,BLOCKS,*x.shape[2:]) for k,x in v.items()}
            modes=[0,3] if len(ARMS[arm])==2 else range(len(ARMS[arm]))
            results=[calc(i) for i in modes]
            audit=(s==42 and sp=='ID' and arm in ('fm','gaussian'))
            if audit:
                if case=='Fresh':
                    for name,v in calc(5).items():np.testing.assert_array_equal(v,results[0][name])
                else:
                    dup=calc(6)
                    for i,row in enumerate(dup['reward'].sum(-1)):
                        if row.any():
                            ix=row.argmax()
                            assert (row[ix:]==row[ix]).all()
                            assert (dup['cmd'][i,ix:]==dup['cmd'][i,ix]).all()
            vals={k:np.stack([d[k] for d in results]) for k in results[0]}
            write(target,**vals,keys=np.asarray(keyset),noise=np.asarray(noise),ids=ids,methods=ARMS[arm],
                hashes=hashes(s,arm,sp),case=case,split=sp,seed=s,eval_seed=ES,audit=audit)
            note('saved',target)
if __name__=='__main__':main(int(sys.argv[1]),sys.argv[2])
