"""Run the original 3D SCARED and h+0 evaluator using its verified 30M-study weights."""
from rollout import *
import os, importlib.util
general=RUNS/'darkpoint_phase3cd_1215/general'
prev=Path.cwd()
os.chdir(general)
try:
    mod=importlib.util.spec_from_file_location('previous_eval',general/'evaluate.py')
    g=importlib.util.module_from_spec(mod)
    mod.loader.exec_module(g)
finally:os.chdir(prev)
assert (g.N,g.K,g.H)==(N,K,H)
def run(s):
    assert jax.default_backend()=='gpu'
    proto=Protocol('darkpoint',K,H)
    d=OUT/f'baseline_{s}'
    d.mkdir(exist_ok=True)
    methods=('scared','history')
    results={sp:[] for sp in SPLITS}
    hashes=[]
    for i,actor in enumerate(methods):
        folder=ROOT/'inputs'/f'{actor}_{s}'
        meta=read(folder/'complete.json')
        ck=folder/meta['checkpoint']
        assert meta['steps']==(30000000 if not i else 27000600) and meta['completed']
        checksum=sha(ck)
        with np.load(general/'eval'/f'{actor}_{s}.npz') as prior:assert prior['checkpoint']==meta['checkpoint_sha256']==checksum
        hashes.append(checksum)
        state=restored(ck)['0']
        weights={k:state[k] for k in ('params','spectral','input_norm')}
        fn=g.build(proto,actor)
        for sp in SPLITS:
            saved=d/f'{actor}_{sp}.npz'
            if not saved.exists():
                stream=101+SPLITS.index(sp)
                note('baseline',actor,s,sp)
                x,b,q=proto.scenarios(ES,stream,N,sp)
                z=np.stack(g.summarize(fn(weights,None,x,b,q,key(ES,stream+100),j.int32(i))))
                save(saved,z=z,x=x,b=b,q=q,eval_seed=ES,sha=checksum)
            with np.load(saved) as f:
                assert f['sha']==checksum and f['eval_seed']==ES
                results[sp].append(f['z'])
    for sp in SPLITS:
        x,b,q=proto.scenarios(ES,101+SPLITS.index(sp),N,sp)
        store(d/f'{sp}.npz',methods,np.stack(results[sp],1),x,b,q,hashes=hashes,source=sha(general/'evaluate.py'))
    note('complete',s)
if __name__=='__main__':run(int(sys.argv[1]))
