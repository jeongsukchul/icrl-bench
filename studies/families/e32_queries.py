"""Build public observation pairs. Physical layouts are used only in assertions."""
import numpy as np

ES=2026122432
SIGNALS=('hazard','goal')
LAGS=('one','two_four','five_plus','all')
METRICS=('xy','e','h','joint','h_swap','both_swap','miss','false_alarm','balanced_error','ranking',
         'other_miss','other_false_alarm','other_error','other_ranking','oracle_error')

def queries(data):
    frames=data['frames']
    mask=data['valid']
    task_count=len(frames)
    assert frames.shape==(task_count,1500,34)
    starts=mask & (frames[:,:,25]==0)
    assert (starts.sum(1)==20).all()
    start=np.nonzero(starts)[1].reshape(task_count,20)
    np.testing.assert_array_equal(np.rint(frames[starts,26]*20),np.tile(np.arange(20),task_count))
    assert (start[:,0]==0).all()
    rows={m:[] for m in SIGNALS}
    for i,x in enumerate(frames):
        for j,left in enumerate(start[i,:-1]):
            # Transition of frame b-1 is present as feedback at frame b.
            right=start[i,j+1]
            assert x[right,29]==1
            full=np.arange(left+1,right+1)
            for a,name in enumerate(SIGNALS):
                vals=x[:,28-a]
                high=(5,1)[a]
                for recent in (0,1):
                    # k=j+1 excludes the last two frames. Older episodes end
                    # strictly before these, except for very short episodes.
                    possible=full[full<=right-2] if recent else full
                    pos=possible[vals[possible]==high]
                    neg=possible[vals[possible]==0]
                    if not len(pos) or not len(neg):continue
                    rng=np.random.default_rng([ES,i,j,a,recent])
                    p,n=int(rng.choice(pos)),int(rng.choice(neg))
                    for k in (range(j+1,j+2) if recent else range(j+2,20)):
                        if max(p,n)>start[i,k]-2:continue
                        rows[name].append((i,k,j,p,n))
    pairs={}
    for name,values in rows.items():
        q=np.array(values,dtype='i')
        i,k,j,p,n=q.T
        assert (k>j).all() and (p!=n).all()
        if name=='goal':assert (k-j>=2).all()
        for f in (p,n):
            assert (f>start[i,j]).all() and (f<=start[i,j+1]).all()
            assert (f<=start[i,k]-2).all() and mask[i,f].all()
        xy=1.5*frames[i[:,None],q[:,3:],30:32]
        y=inside(data['layout'][i,None],xy,name)
        assert y[:,0,0].all() and not y[:,1,0].any()
        pairs[name]=(q,xy)
    return start,pairs

def inside(maps,xy,kind):
    # maps [Q,S,9,2], xy [Q,2,2]. Use the same boundaries as ReleasedDarkPoint.
    centers=maps[:,:,1:] if kind=='hazard' else maps[:,:,:1]
    delta=xy[:,:,None,None,:]-centers[:,None]
    d2=np.square(delta).sum(-1).min(-1)
    return d2<.20**2 if kind=='hazard' else d2<=.30**2

def category(q,lag):
    diff=q[:,1]-q[:,2]
    return {'one':diff==1,'two_four':(diff>=2)&(diff<=4),'five_plus':diff>=5,
            'all':diff>=1}[lag]
