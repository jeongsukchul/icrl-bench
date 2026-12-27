"""E244 technical retry. Pass all nine conditions through one compiled replay."""
from fixed_trial import *
def main(m):
    from suite_run import make,Replay,Capture,load_model
    from prefix_world import Game
    import jax,jax.numpy as j
    i=244;c=guard(i)
    assert m in ARMS and len(jax.devices())==1 and c['gpu'] in jax.devices()[0].device_kind
    class Fixed(Replay):
        def init(self,n):
            mem,_,tick=super().init(n)
            return mem,j.zeros(n,j.int32),tick
    g=Game.__new__(Game)
    g.e,g.d,g.a,g.n,g.k,g.h,g.paper,g.sets=81,4,2,256,20,75,False,{}
    for sp in SPLITS:
        with np.load(out(i)/(sp+'.npz')) as f:g.sets[sp]=dict(f)
    ss=c['seeds'];es=c['eval_seed']
    params={s:load_model(modeldir(189,s)/(m+'.msgpack'),training(189)) for s in ss}
    cap,rep=(g.make_roll(cls(g,m),False) for cls in (Capture,Fixed))
    def call(roll,t,tape=None):
        blocks=[]
        for u in (0,128):
            ix=np.arange(u,u+128)
            par=params[t] if tape is None else (params[t],tape[ix])
            blocks.append(roll(par,sp,ix,20,0,es+u))
        return tuple(map(np.concatenate,zip(*blocks)))
    for s,sp in itertools.product(ss,SPLITS):
        if paused(i):raise SystemExit(8)
        start=time.monotonic()
        orig=call(cap,s)
        actions=orig[4][:,0]
        for t in (s,*(t for t in ss if t!=s)):
            r,cost,y,l,a,tok=call(rep,t,actions)
            assert all(np.isfinite(v).all() for v in (r,cost,y,l,a,tok))
            np.testing.assert_array_equal(a[:,0],actions)
            for v,u in zip((r,cost,y,l),orig):np.testing.assert_array_equal(v[:,0],u[:,0])
            delta=np.max(np.abs(tok[:,0]-orig[5][:,0]))
            print('capture/replay max error',float(delta),flush=True)
            assert delta<1e-5
            if s==t:ref=tok[:,0].copy()
            np.testing.assert_array_equal(stamp(tok[:,0]),stamp(ref))
            dst=path(i,m,s,t,sp)
            assert not dst.exists()
            write(dst,reward=r,success=y,length=l,actions=actions,stamp=stamp(ref),cost=cost,
                  budget=g.sets[sp]['budget'],world=g.sets[sp]['world'],seed=s,recipient=t,method=m,
                  eval_seed=es,split=sp,protocol=c['protocol'],uuid=os.environ['CUDA_VISIBLE_DEVICES'],
                  seconds=time.monotonic()-start,technical_retry=1,runner=digest(P/'fixed_route.py'),capture_error=delta)
            print(time.strftime('%T'),dst.name,flush=True)
            start=time.monotonic()
if __name__=='__main__':main(sys.argv[1])
