"""CPU check on all frozen codes and matched action probes, outside model selection."""
from decoder_probe import *
import pathlib

def check(e,s):
    for sp in SPLITS:
        with np.load(modeldir(E,s)/(TASK[e]+sp+'.npz')) as t:
            q,ref=t['query'],t['truth']
            with np.load(raw(125,s,name(e,'VAE','Gaussian'),sp)) as f:
                world=f['ASTEROIDFull_worlds']
                c=f['ASTEROIDFull_context']
                np.testing.assert_array_equal(t['world'],world)
        assert q.shape[0]==16 and ref.shape==(256,16,2)
        if e==81:
            pos=q[None,:,:2]
            dest=np.where(pos[:,:,:1]<.5,np.stack((np.full(256,.5),.6*(world[:,0]-1)),1)[:,None],
                          np.stack((np.ones(256),world[:,1]),1)[:,None])
            delta=dest-pos
            ref2=delta/np.maximum(.055*world[:,None,2:3],np.linalg.norm(delta,axis=2,keepdims=True))
            np.testing.assert_allclose(ref,ref2,atol=2e-6)
        for v in CASES:
            enc,decode,act=transforms(e,s,v)
            z=enc(j.asarray(c))
            recon=np.asarray(decode(z))
            pred=np.asarray(act(z,q))
            sl=slice(3,4) if e==81 else slice(0,2)
            with np.load(raw(125,s,name(e,'Raw','Gaussian'),sp)) as f:
                threshold=.25*f['ASTEROIDFull_stats1'][:,0].mean()
            err=np.abs(recon[:,sl]-c[:,sl]).mean()
            # Pair consecutive held-out worlds purely as an extra diagnostic.
            def diff(a):return a[::2]-a[1::2]
            rel=np.abs(diff(pred)-diff(ref)).mean()
            print(e,s,sp,v,err,threshold,np.abs(pred-ref).mean(),rel,flush=True)
            for h in HEADS:
                path=raw(E,s,name(e,v,h),sp)
                if path.exists():
                    with np.load(path) as f:
                        np.testing.assert_allclose(pred,f['true_action'],atol=5e-5)
                        np.testing.assert_allclose(recon,f['reconstructed'],atol=5e-5)
if __name__=='__main__':
    for e,s in itertools.product(TASK,SEEDS):check(e,s)
