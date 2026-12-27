"""E09. Reconstruct the original common draw on each of four recorded histories."""
import csv,sys
from functools import partial
from paths import I,raw,save,sha,read
import numpy as np
import jax
import jax.numpy as j
from rollout import T, net, Protocol, samples, decode, restored
from fit import METHODS, teacher

@partial(jax.jit,static_argnames=('kind',))
def infer(model,frames,idx,evidence,noise,kind):
    p=model['params']
    h=net.sequence(p['encoder'],model['spectral'],model['stats']['norm'],frames,attention='xla_block256',rematerialize=False)
    h=j.concatenate([h[j.arange(len(h))[:,None],idx],evidence],-1)
    codes=samples(p,kind,h.reshape(-1,h.shape[-1]),noise.reshape(-1,1,32),16)
    return decode(codes,model['stats'])[0].reshape(noise.shape)

def run(s):
    assert jax.default_backend()=='gpu' and len(jax.devices())==1
    ctrl,cfg,tc=teacher(s)
    @jax.jit
    def act(z,x):
        return j.tanh(T.action_from_code(ctrl,x,z,cfg)[0])
    folder=I/'out'/f'inference_{s}'
    meta=read(folder/'trained.json')
    models={}
    for m in ['gaussian','fm']:
        f=folder/m/'models'/m/'model.msgpack'
        assert meta[m]['sha256']==sha(f) and meta[m]['teacher_sha256']==tc
        models[m]=restored(f)
    for sp in ['ID','OOD']:
        path=raw('E09',s,sp)
        if path.exists():
            with np.load(path) as v: assert v['source']==sha(__file__)
            continue
        trace=I/'matched'/str(s)/f'trace_{sp}.npz'
        orig=folder/f'{sp}.npz'
        with (I/'synthesis/replay_checks.csv').open() as f:
            row=next(r for r in csv.DictReader(f) if r['seed']==str(s) and r['split']==sp)
        assert sha(trace)==row['trace'] and sha(orig)==row['raw']
        with np.load(orig) as z, np.load(trace) as t:
            assert z['teacher_sha']==tc and tuple(z['names'])==METHODS and z['eval_seed']==2026121911
            assert t['original']==row['raw']
            truth,eps,props=z['true_code'],z['residual'],z['proposals']
            frames,idx,evidence=t['frames'],t['pos'],t['evidence']
        obs=frames[np.arange(4)[:,None,None],np.arange(256)[None,:,None],idx,:cfg.public_size]
        codes=[];checks=[]
        for kind,model in models.items():
            histories=[]
            for i in range(4):
                zz=[]
                for off in range(0,256,16):
                    sl=slice(off,off+16)
                    zz.append(infer(model,frames[i,sl],idx[i,sl],evidence[i,sl],eps[sl],kind))
                histories.append(np.concatenate(zz))
                if METHODS[i]==kind:
                    diff=histories[-1]-props[i]
                    checks.append(float(np.abs(diff).max()))
                    assert checks[-1]<=.01 and (diff**2).mean()<=1e-6,checks
                print(s,sp,kind,i,'encoded',flush=True)
            codes.append(histories)
        save(path,codes=np.asarray(codes),obs=obs,truth=truth,checks=checks,seed=s,split=sp,eval_seed=2026121911,
             source=sha(__file__),teacher=tc,trace=row['trace'],original=row['raw'],sources=METHODS)
        print('saved',path,'max error',checks)
if __name__=='__main__':run(int(sys.argv[1]))
