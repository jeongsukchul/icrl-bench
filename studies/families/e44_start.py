"""Post-hoc reproduction excluding all frames beyond t=0, independent larger draws."""
from e44_cont import *
from scipy.ndimage import gaussian_filter1d
from scipy.signal import find_peaks

def inspect():
    out=[]
    for s in range(42,47):
        tr,root,data,split=paths('Goal',s)
        a=np.load(D/f'E44-Goal-{s}.npz')
        prior=np.load(D/f'E44-PriorGoal-{s}.npz')['z']
        mu=prior.mean(0)
        pc=np.linalg.svd(prior-mu,full_matrices=False)[2][0]
        sd=((prior-mu)@pc).std()
        def project(y):return (y-mu)@pc/sd
        rng=np.random.default_rng([2026122444,s,512])
        n=rng.standard_normal((16,1,512,32),dtype='f')
        with np.load(data) as pack:
            x=pack['frames'][a['index'],:1]
            e=pack['evidence'][a['index'],:1]
            assert np.all(e==0) and np.all(x[:,:,26:]==0)
        values={'prior':rng.choice(project(prior),size=(16,512))}
        for method in ('fm','gaussian'):
            model=restored(root/method/'models'/method/'model.msgpack')
            index=np.zeros((16,1),int)
            old=np.random.default_rng([BASE,s]).normal(size=(16,3,64,32)).astype('f')[:,:1]
            check=predict(model,method,x,e,index,old)
            err=np.max(abs(check-a[method][:,:1]))
            print('prefix error',s,method,err,flush=True)
            assert err<.0005
            values[method]=project(predict(model,method,x,e,index,n)[:,0])
        write(D/f'E44-Start-{s}.npz',**values)
        for method,vals in values.items():
            bins=np.linspace(-5,5,1001)
            density=np.stack([np.histogram(v,bins)[0] for v in vals])
            peaks=[]
            for width in (.2,.35,.5):
                smooth=gaussian_filter1d(density.astype(float),width/.01,axis=1,mode='constant')
                peaks.append([len(find_peaks(curve,prominence=curve.max()*.10)[0]) for curve in smooth])
            out.append(dict(seed=s,method=method,peaks=np.mean(np.array(peaks)>1,axis=1).tolist(),
                            spread=float(vals.std(1).mean()),central=float((abs(vals)<.25).mean()),mean_bias=float(abs(vals.mean(1)).mean())))
            print(out[-1],flush=True)
    write(ROOT/'reports/E44/start.json',rows=out)
BASE=2026122444
if __name__=='__main__':inspect()
