"""Offline implementation check on the original A6000 histories, no simulation."""
import json
import numpy as np
import jax
import jax.numpy as j

from paths import I, ROOT, sha
from handoff import agents, KINDS, N, H, K, net, decode, samples, key, T


def run():
    assert len(jax.devices())==1 and jax.default_backend()=='gpu'
    ctrl,cfg,models,teacher_sha,_ = agents(42)
    @jax.jit
    def predict(models,frames,evidence,pos,w):
        encoders,spectral,stats,heads = models
        init = jax.tree.map(lambda a:j.stack((a,a)),net.init_cache(N,K*H+1))
        cached = jax.vmap(net.cached_sequence,in_axes=(0,0,None,None,0,None))
        def step(cache,t):
            h,cache=cached(encoders,spectral,stats['norm'],frames[:,t],cache,t)
            return cache,h
        _,hs = jax.lax.scan(step,init,j.arange(K*H))
        proposals=[]
        for i,kind in enumerate(KINDS):
            h=hs[pos,i,j.arange(N)[:,None]]
            cond=j.concatenate([h,evidence],-1)
            pred=samples(dict(head=heads[i]),kind,cond,w[:,:,None,:],16)[:,:,0]
            proposals.append(decode(pred,stats)[0])
        return j.stack(proposals)

    fn=I/'out/inference_42/ID.npz'
    trace=I/'matched/42/trace_ID.npz'
    summary={}
    with np.load(fn) as z,np.load(trace) as record:
        assert z['teacher_sha']==teacher_sha and record['original']==sha(fn)
        assert z['eval_seed']==2026121911
        eps=jax.random.normal(jax.random.split(key(2026121911,201),3)[2],(N,K,H,2))
        w=jax.random.normal(key(2026121911,504),(N,K,32))
        np.testing.assert_allclose(w,z['residual'],atol=1.e-5)
        frames=record['frames']
        for i,idx in enumerate((0,3)):
            pos=record['pos'][idx]
            obs=frames[idx]
            codes=predict(models,obs,record['evidence'][idx],pos,w)[i]
            error=np.asarray(codes)-z['proposals'][idx]
            mu,ls=T.action_from_code(ctrl,obs[np.arange(N)[:,None],pos,:cfg.public_size],codes,cfg)
            actions=np.asarray(j.tanh(mu+j.exp(ls)*eps[:,:,0]))
            lanes,ep=np.where(pos+1<K*H)
            residual=actions[lanes,ep]-obs[lanes,pos[lanes,ep]+1,-2:]
            summary[KINDS[i]]=dict(codes=int(error.size/32),actions=len(residual),code_max=float(abs(error).max()),
                code_mse=float((error**2).mean()),action_max=float(abs(residual).max()),action_mse=float((residual**2).mean()))
            print(summary[KINDS[i]],flush=True)
    ok=all(max(row['code_max'],row['action_max'])<.01 and max(row['code_mse'],row['action_mse'])<=1e-6 for row in summary.values())
    check=ROOT/'checks/E18-replay.json'
    temp=check.with_suffix('.tmp')
    temp.write_text(json.dumps(dict(source=sha(__file__),original=sha(fn),trace=sha(trace),passed=ok,summary=summary),indent=2))
    temp.replace(check)
    assert ok


if __name__=='__main__':
    run()
