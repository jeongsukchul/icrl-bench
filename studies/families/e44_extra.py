"""Exploratory direct checks after seeing that some room means coincide."""
from e44_stats import *
from fractions import Fraction
from collections import defaultdict
def main():
    out={}
    a=get('RoomZ',42)
    p=a['p'][:384]
    np.testing.assert_allclose(p,a['p'][384:])
    np.testing.assert_allclose((1+(p@a['z'])[:,3])/2,p[:,8:].sum(1))
    groups=defaultdict(list)
    for i,(x,t) in enumerate(zip(a['test'][:384],a['rule'][:384])):
        counts=np.bincount(x,minlength=16)
        w=[(3 if t and j%8<4 else 1)*(Fraction(2,5) if t==2 else Fraction(0))**int(n) for j,n in enumerate(counts)]
        pr=[v/sum(w) for v in w]
        key=tuple(sum(v*int(z) for v,z in zip(pr,col)) for col in a['z'].T)
        groups[key].append(i)
    out['room']=dict(n=len(groups),collision_hist=sum(len(v) for v in groups.values() if len(v)>1),
                     example=next(v for v in groups.values() if len(v)>1),optimal_conflict=int(sum(np.ptp(p[v,8:].sum(1))>1e-9 for v in groups.values())))
    for t in ['Corners','Alchemy','RoomZ','RoomRaw']:
        estimates=[]
        for s in (42,43,44):
            a=get(t,s)
            if t=='Corners':
                a0=a['oracle']
                y=a['z']
                assert np.min([np.linalg.svd(np.c_[np.ones(4),x],compute_uv=False)[-1] for x in y])>1e-6
                estimates.append(float(np.mean(np.linalg.norm(np.ptp(a0,axis=1),axis=-1))))
            elif t=='Alchemy':
                d=np.load(ROOT.parent/'alchemy_p9_1216/control.npz')
                z=a['z'].astype(float)
                h=np.c_[np.ones(48),z]
                proj=np.eye(len(z))-h@np.linalg.pinv(h)
                # Same latent mean, different expected immediate rewards. Synthetic, arbitrary priors only.
                r=d['r'][:,0].astype(float)
                v=proj@(r[:,0]-r[:,1])
                dp=v/(48*np.max(abs(v)))*.95
                pair=1/48+np.array([dp,-dp])
                np.testing.assert_allclose(pair[0]@h,pair[1]@h,atol=1e-8)
                q=pair@r
                estimates.append(dict(actions=q.argmax(1).tolist(),mean_residual=float(abs((pair[0]-pair[1])@h).max()),
                                      gap=float(q.max(1).mean()-q.mean(0).max()),prior=pair.tolist()))
                results=np.load(ROOT.parent/f'alchemy_p9_1216/out/{s}/results.npz')
                x=results['axes']
                ix=np.broadcast_to(d['init'][4],(2,32,48))
                rec=[]
                table=cKDTree((d['mask']/d['mask'].sum(1,keepdims=True))@z)
                for j in range(10):
                    m=d['mask'][ix]
                    assert np.array_equal(m.sum(-1),results['before'][2,3,:,4,:,:,j])
                    recovered=table.query((m/m.sum(-1,keepdims=True))@z)[1]
                    rec.append((recovered==ix).mean((1,2)).tolist())
                    act=results['action'][2,3,:,4,:,:,j]
                    obs=results['outcome'][2,3,:,4,:,:,j]
                    ix=d['nxt'][ix,x[:,:,j,None],act,obs]
                    assert ix.min()>=0
                estimates[-1]['observed_exact_recovery']=rec
            else:
                estimates.append(float(np.mean(np.ptp((a['oracle']>0).astype(int),axis=1))))
        out[t]=estimates
    write(ROOT/'reports/E44/extra.json',**out)
    for v in out['Alchemy']:del v['prior'],v['observed_exact_recovery']
    print(out)
if __name__=='__main__':main()
