"""Generate task manifest with CPU PRNGs before loading any policy."""
from config_next import *
import jax
from icrl_bench.envs.crax.scenarios import point_layouts, POINT_BUDGET
from icrl_bench.pipelines.crax_posterior import key

def keys(x):
    assert x.shape[1:]==(9,2)
    return {a.astype('<f4').tobytes() for a in x}

def main():
    assert jax.default_backend()=='cpu'
    prior=set()
    sources={}
    files={}
    old=[(REPO/'runs/queue_speed_1215/v100/prep/archive/data.npz','layout')]
    old += [(p,'layouts') for p in (INTER/'out').glob('*/*.npz') if p.stem in ('ID','OOD')]
    old += [(p,'layouts') for p in (BASE/'raw').glob('E1[08]*.npz')]
    old += [(p,'world') for p in (A/'switch_value_1217/raw').glob('E13*.npz')]
    for p,k in old:
        with np.load(p) as a:
            x=a[k]
            prior.update(keys(x))
            sources[str(p.relative_to(REPO))]=len(x)
    n=len(prior)
    for exp,splits in STREAM.items():
        for sp,streams in splits.items():
            for st in streams:
                es=EVAL[exp]
                rng=np.random.default_rng([es,st])
                x=point_layouts(rng,256,-.5 if sp=='ID' else .5)
                b=rng.uniform(*POINT_BUDGET,size=256).astype(np.float32)
                q=np.asarray(jax.random.split(key(es,st),256))
                candidates=keys(x)
                assert len(candidates)==256 and not candidates.intersection(prior)
                prior.update(candidates)
                path=ROOT/'checks'/f'{exp}-worlds-{st}.npz'
                save(path,layouts=x,budgets=b,seeds=q,split=sp,stream=st,eval_seed=es)
                files[path.name]=sha(path)
    print('distinct reference layouts',n,'new layouts',len(prior)-n)
    store(ROOT/'checks/worlds.json',dict(previous=n,new=len(prior)-n,inputs=sources,files=files))

if __name__=='__main__': main()
