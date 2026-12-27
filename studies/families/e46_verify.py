"""Independent verification of E46 arrays, and post-hoc alignment mechanism checks."""
from e46_report import ARM,EST,SEEDS,SP,raw,job,outdir
from e46 import D,SAVE,path,Model,t,original,maps,headings,expand,sep,output
from e45 import rho
from scipy.optimize import linear_sum_assignment
import numpy as np
import csv,sys,time

@t.no_grad()
def geometry(s):
    c,_,o=maps(s,'test')
    yaw=t.tensor(headings(o.numpy(),np.arange(16)*np.pi/8)).transpose(0,1)
    ref=original(s)
    tr,_,_=output(ref,c,yaw)
    responses=sep(tr).mean(1).numpy()
    actual=ref.decode(expand(o),ref.enc(c))[0]
    dist0=sep(actual).numpy()
    np.testing.assert_allclose(actual,np.load(D/f'E44-Corners-{s}.npz')['oracle'],atol=2.e-5)
    for a in ARM:
        m=Model().eval()
        ck=t.load(path(s,a),map_location='cpu',weights_only=True)
        m.load_state_dict(ck['model'])
        z=m.enc(c)
        est,_,u=m.decode(expand(o),z)
        r=sep(z).numpy()
        for n,sp in enumerate(SP):
            ix=np.arange(len(z))//32%2==n
            yield dict(seed=s,arm=a,split=sp,z_vs_16=rho(r[ix],responses[ix]),
                       z_vs_one=rho(r[ix],dist0[ix]),u_vs_one=rho(sep(u).numpy()[ix],dist0[ix]),
                       z_std=float(z[ix].std(0).mean()),actor=float((est[ix]-actual[ix]).square().mean()))

def write(name,rows):
    with (outdir('E46')/name).open('w') as f:
        w=csv.DictWriter(f,list(rows[0]))
        w.writeheader()
        w.writerows(rows)

def check(key,g):
    a,m,s=key
    dst=raw(*key)
    assert (SAVE/(dst.stem+'.pt')).is_file()
    with np.load(dst) as f:
        _,log=job(*key)
        for sp in SP:
            assert abs(log[-1][sp+'/actor_mse']-g[s,a,sp]['actor'])<1e-6
        z=f['draws'].astype('d')
        y=f['truth'].astype('d')
        assert z.shape==(320,6,128,2) and np.isfinite(z).all()
        if m=='Point':assert np.ptp(z,axis=2).max() < 1e-6  # float32 actor roundoff
        ref=np.load(D/f'E44-Corners-{s}.npz')['oracle']
        l,r=np.triu_indices(4,1)
        np.testing.assert_allclose(y,ref[:,np.stack([l,r],1)],atol=2e-5)
        # Compute transport from scratch by projection onto the line connecting both actions.
        v=y[:,:,1]-y[:,:,0]
        order=np.argsort((z*v[:,:,None]).sum(-1),axis=-1)
        aligned=np.take_along_axis(z,order[...,None],axis=2)
        cost=np.square(aligned-y.repeat(64,axis=2)).mean((-2,-1))
        np.testing.assert_allclose(cost,f['score'],atol=1e-12)
        for i in [1,129,302]:
            cm=np.square(z[i,0,:,None]-y[i,0].repeat(64,axis=0)[None]).mean(-1)
            np.testing.assert_allclose(cm[linear_sum_assignment(cm)].mean(),cost[i,0],atol=1e-11)
    return dict(arm=a,estimator=m,seed=s,**log[-1])

if __name__=='__main__':
    t.set_num_threads(1)
    rows=[v for s in SEEDS for v in geometry(s)]
    write('geometry.csv',rows)
    g={(v['seed'],v['arm'],v['split']):v for v in rows}
    remaining=[(a,m,s) for a in ARM for m in EST for s in SEEDS]
    done=[]
    deadline=time.time()+900
    while remaining and time.time()<deadline:
        todo=[k for k in remaining if raw(*k).is_file()]
        for k in todo:
            done.append(check(k,g))
            remaining.remove(k)
            print('checked',len(done),k,flush=True)
        if not todo:time.sleep(3)
    assert not remaining
    write('by_seed.csv',sorted(done,key=lambda r:(r['arm'],r['estimator'],r['seed'])))
