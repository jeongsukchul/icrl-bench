from reward_probe import *
from reward_probe_report import extract,get
def audit(s):
    guard(123)
    assert jax.default_backend()=='gpu' and len(jax.devices())==1
    g=Game(81,s)
    reset_sets(g)
    agent=Agent('DPT',4,2,True,1500)
    roller=g.make_roll(agent,True)
    heads={m:score_fn(81,m,4) for m in HEADS}
    outdata={}
    for sid,sp in enumerate(SPLITS):
        for src in SOURCES:
            seq,meta=collect(g,roller,src,sp)
            for m in HEADS:
                orig=extract(get(81,s,m,sp),src)
                assert meta['prefix_hash']==orig['prefix_hash']
                if len(seq)==0:continue
                xx=np.zeros((len(seq)+31,1500,seq.shape[-1]),'f')
                xx[:len(seq),:seq.shape[1]]=seq
                ts=np.pad(meta['lengths'][:,1].astype('i'),(0,31))
                for seed in SEEDS:
                    p=model(81,seed,m)
                    y=np.concatenate([np.asarray(heads[m](p,xx[i:i+32],ts[i:i+32],
                                      key(ES[0]+sid,i+SOURCES.index(src)*5000))) for i in range(0,len(seq),32)])[:len(seq)]
                    if seed==s:np.testing.assert_allclose(orig['samples_1'],y,atol=1e-6)
                    outdata[f'{sp}_{src}_{m}_{seed}']=measure(y,meta['goal'])
    write(out(123)/f'cross_{s}.npz',**outdata)
if __name__=='__main__':audit(int(sys.argv[1])%100)
