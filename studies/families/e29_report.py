"""Verify standalone group shards and export the prespecified E29 tests."""
from common import *
import hashlib,csv,sys
from results import csvout,outdir,rid,LINK
D=outdir('E29')
GROUPS=('Raw','Bridge','Z')
PAIRS=[('RawF','RawMoment'),('BridgeF','ZF'),('RawF','RawG'),('RawGate','RawG'),('BridgeF','BridgeG'),
       ('ZGate','ZG'),('BridgeGate','BridgeG'),('ZF','ZG'),('RawF','RawTrue'),('BridgeF','BridgeTrue'),('ZF','BridgeTrue')]
def digest(p):
    return hashlib.sha256(p.read_bytes()).hexdigest()
def merge():
    timing=[];xy=[];files={}
    for sp in SPLITS:
        for seed in [42,43,44]:
            names=[];results=[];ref=None;model=ROOT/'models'/f'E29-{seed}'
            old=ROOT.parent/'transfer_interventions_1217'
            for group in GROUPS:
                path=ROOT/'pieces'/f'E29-{group}-{seed}-{sp}.npz'
                files[path.name]=digest(path)
                with np.load(path) as z: a=dict(z)
                assert int(a['seed'])==seed and str(a['split'])==sp and int(a['eval_seed'])==2026122429 and str(a['group'])==group
                source=(model/'teacher' if group=='Raw' else old/f'estimator/inputs/goal_s{seed}')
                checks=[digest(source/'policy.msgpack')]
                for h in ('gaussian','fm'):
                    base=old/f'out/inference_{seed}'/h if group=='Z' else model
                    checks.append(digest(base/'models'/h/'model.msgpack'))
                assert list(a['hashes'])==checks
                if ref is not None:
                    for key in ['layout','budget','keys']:np.testing.assert_array_equal(a[key],ref[key])
                else:ref=a
                score=np.stack([a[k] for k in ('reward','cost','length')],axis=1)
                assert list(a['methods'])==[group+code for code in ['G','F','GF','True','Moment'][:{'Raw':5,'Bridge':4,'Z':3}[group]]]
                assert np.isfinite(score).all() and np.isin(score[:,0],[0.,1.]).all()
                np.testing.assert_array_equal(score[0,:,:,:5],score[2,:,:,:5])
                u=a['proposal']
                assert np.isfinite(u).all()
                np.testing.assert_array_equal(u[0,:,:5],u[2,:,:5])
                for i,m in enumerate(a['methods']):
                    timing.append(dict(seed=seed,split=sp,method=m,seconds=a['seconds'][i],steps=int(score[i,2].sum())))
                    if group!='Z':
                        goal=a['layout'][:,0,None,:]
                        pred=u[i]*1.5
                        valid=(np.abs(pred).max(-1)<=1.195001)&(np.linalg.norm(pred,axis=-1)>=.404999)
                        error=np.linalg.norm(np.clip(pred,-1.5,1.5)-goal,axis=-1)
                        if m.endswith('True'):assert error.max()<1e-6
                        for k in range(20):
                            xy.append(dict(seed=seed,split=sp,method=m,episode=k+1,xy_error=error[:,k].mean(),
                            goal_hit=(error[:,k]<=.30).mean(),outside=1.-valid[:,k].mean(),clip=(np.abs(pred[:,k])>1.5).any(-1).mean()))
                gate=score[0,0,:,:5].sum(1)==0
                names.extend([*a['methods'],group+'Gate'])
                results.extend([*score,np.where(gate[None,:,None],score[2],score[0])])
            r,c,l=np.stack(results,axis=1)
            save('E29',seed,sp,names,r,cost=c,length=l,budget=ref['budget'],layout=ref['layout'],keys=ref['keys'])
    write(D/'piece_hashes.json',**files)
    csvout(D/'duration.csv',timing)
    csvout(D/'online_xy.csv',xy)

def diagnostics():
    rows=[]
    for s in [42,43,44]:
        with (D/f'xy-modes-{s}.csv').open() as fp:part=list(csv.DictReader(fp))
        assert len(part)==1640 and all(int(x['seed'])==s for x in part)
        rows.extend(part)
    ls=['# E29 · XY distribution estimated from fixed histories','',
        'Training seeds 42–44 were each applied to 82 common DarkPoint test histories. 512 samples were generated at 0, 25, 50, 75, 100% of each task\'s valid length. The first time point is separated, and later time points are split by whether a public reward had been positive up to then. Several time points come from the same task, so they are distinguished from the number of independent tasks. This is a coordinate diagnostic separate from evaluation rollouts.','',
        'The separation rate is the fraction where, on pre-clip coordinates, both the 10cm and 15cm smoothing widths show two or more peaks at least 45cm apart, the lower one is at least 30% of the maximum density, and the minimum density between the two peaks is at most 80% of the lower one. Because of finite samples, false positives occur even for a unimodal Gaussian. It does not guarantee that the same peaks reproduce across repeated sampling, nor the number of modes of the actual task.','',
        'Moment is a Gaussian built from the FM16 sample mean and full covariance. HDR is the fraction where the true goal lies in the 90% highest-density region under 10cm smoothing. Within radius is the fraction of samples within 30cm of the actual goal. Layout violation is a center distance below 40.5cm or an absolute value above 119.5cm in either coordinate. Full compatibility with the observations is not checked.','',
        '|Time point|Estimator|Histories per seed|Separation rate|Mean coordinate error m|Energy score m|Within radius|HDR 90%|Layout violation|',
        '|---|---|---:|---:|---:|---:|---:|---:|---:|']
    table=[]
    for g,fn in [('initial',lambda r:int(r['step'])==0),('undiscovered',lambda r:int(r['step'])>0 and r['found']=='0'),('after discovery',lambda r:r['found']=='1')]:
        for m in ['G','FM16','FM64','Moment']:
            a=[v for v in rows if v['method']==m and fn(v)]
            def avg(k):return np.mean([float(v[k]) for v in a])
            row={k:avg(k) for k in ['stable','mean_error','energy','in_radius','hdr90','outside','clip']}
            assert np.isfinite(list(row.values())).all()
            table.append(dict(phase=g,method=m,steps_per_seed=len(a)//3,**row))
            ls.append(f"|{g}|{m}|{len(a)//3}|{avg('stable'):.2%}|{avg('mean_error'):.3f}|{avg('energy'):.3f}|{avg('in_radius'):.2%}|{avg('hdr90'):.2%}|{avg('outside'):.2%}|")
    ls+=['','Sample maps for the first 3 pre-specified seed-42 test tasks. Gray is the public path up to that time point. The red star and circle are the actual goal and success radius, for checking.','']
    for i in range(1,4):ls.append(f'![History {i}](goal-map-{i}.png)')
    csvout(D/'diagnostic-summary.csv',table)
    (D/'diagnostic.md').write_text('\n'.join(ls)+'\n')
    print('\n'.join(ls[10:22]))

def decision(find,add):
    status=[]
    for m,base in PAIRS[:2]:
        row=find(m,base)
        yes=row['mean']>=.5 and all(row[f's{s}']>0 for s in [42,43,44]) and all(find(m,base,t)['mean']<=0 for t in ('C','V_pp')) and find(m,base,'R','ID')['mean']>=-.5
        label='replication candidate' if yes else 'registered effect size rejected' if row['high']<.5 else 'on hold'
        status.append(label)
        add(f"**{m} − {base}** {label}. OOD cumulative Return difference {row['mean']:+.3f} [{row['low']:+.3f}, {row['high']:+.3f}], mean Cost difference {find(m,base,'C')['mean']:+.3f}, episode violation rate difference {find(m,base,'V_pp')['mean']:+.3f}%p.",'')
    add('Raw connects the goal coordinates directly to the Actor and both Critics. Bridge sends the XY prediction to the existing Teacher\'s encoder. Z uses the existing 32-dimensional estimator as is. G and F use Gaussian and FM respectively every episode, GF fixes FM from episode 6, and Gate switches to FM from episode 6 only when undiscovered through episode 5. True is a reference given the actual coordinates. Moment draws one Gaussian from the mean and full covariance of 256 separate FM samples for that episode. One hypothesis per episode is used for the rollout.','',
        'Between Raw and Bridge there are differences in policy training and history distribution. The estimators were fit on the existing common archive, and the live history depends on the policy. The three seeds are for screening and do not establish equivalence of the two methods.','',
        '[Fixed-history diagnostics and per-coordinate maps](E29/diagnostic.md) · [Online coordinates](E29/online_xy.csv) · [Wall-clock time and transition count](E29/duration.csv) · [Pre-review](../checks/E29-design.md)','')
    return f'RawF vs Moment {status[0]} · BridgeF vs ZF {status[1]}'
if __name__=='__main__':
    if sys.argv[1]=='diag':diagnostics()
    elif sys.argv[1]=='merge':merge()
