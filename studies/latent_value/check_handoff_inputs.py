"""Regenerate seeds, budgets and E05 action noise. Uses no live environments."""
import json
import numpy as np
import jax
import jax.numpy as j
from paths import ROOT,I,ES,sha
from handoff import key,N,K,H,T,teacher
from icrl_bench.envs.crax.scenarios import point_layouts, POINT_BUDGET


def main():
    assert jax.default_backend()=='cpu'
    ctrl,cfg,_=teacher(42)
    @jax.jit
    def policy(obs,codes,w):
        mu,ls=T.action_from_code(ctrl,obs,codes,cfg)
        return j.tanh(mu+j.exp(ls)*w)
    records={}
    for seed in (2026121911,ES['E18']):
        for stream,sp in enumerate(('ID','OOD')):
            rng=np.random.default_rng([seed,101+stream])
            x=point_layouts(rng,N,-.5 if sp=='ID' else .5)
            b=rng.uniform(*POINT_BUDGET,size=N).astype(np.float32)
            q=np.asarray(jax.random.split(key(seed,101+stream),N))
            fields=dict(layouts=x,budgets=b,seeds=q)
            if seed==ES['E18']:
                np.savez(ROOT/'checks'/f'E18-worlds-{sp}.npz',**fields)
                continue
            ref=I/'out/inference_42'/f'{sp}.npz'
            trace=I/'matched/42'/f'trace_{sp}.npz'
            with np.load(ref) as z,np.load(trace) as old:
                assert old['original']==sha(ref)
                for k,v in fields.items():
                    np.testing.assert_array_equal(v,z[k])
                eps=np.asarray(jax.random.normal(jax.random.split(key(seed,201+stream),3)[2],(N,K,H,2)))
                frames=old['frames']
                for i in (0,3):
                    obs=frames[i]
                    pos=old['pos'][i]
                    length=z['length'][i]
                    task,ep,t=np.where(np.arange(H)<length[...,None])
                    step=pos[task,ep]+t
                    keep=step+1<K*H
                    task,ep,t,step=[a[keep] for a in (task,ep,t,step)]
                    code=z['proposals'][i]
                    residual=[]
                    for start in range(0,len(task),8192):
                        sl=slice(start,start+8192)
                        a,k,u,s=task[sl],ep[sl],t[sl],step[sl]
                        pred=policy(obs[a,s,:cfg.public_size],code[a,k],eps[a,k,u])
                        residual.append(np.asarray(pred)-obs[a,s+1,-2:])
                    err=np.concatenate(residual)
                    v=dict(rows=len(err),max=float(abs(err).max()),mse=float((err**2).mean()))
                    print(sp,z['names'][i],v,flush=True)
                    assert v['max']<.01 and v['mse']<=1e-6
                    records[sp+'_'+z['names'][i]]=v
    (ROOT/'checks/E18-action-streams.json').write_text(json.dumps(records,indent=2))


if __name__=='__main__':
    main()
