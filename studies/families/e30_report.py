"""Verify standalone group shards and export the prespecified E30 tests."""
from common import *
from e30_layout import layout_stats, failures
import hashlib,csv,sys
from results import csvout,outdir,rid,LINK
D=outdir('E30')
GROUPS=('Raw','Bridge','Z')
PAIRS=[('RawF','RawMoment'),('BridgeF','ZF'),('RawF','RawG'),('RawGate','RawG'),('BridgeF','BridgeG'),
       ('ZGate','ZG'),('BridgeGate','BridgeG'),('ZF','ZG'),('RawF','RawTrue'),('BridgeF','BridgeTrue'),('ZF','BridgeTrue'),('RawPerm','RawTrue'),('RawTrue','BridgeTrue')]
def digest(p):
    return hashlib.sha256(p.read_bytes()).hexdigest()
def merge():
    timing=[];xy=[];files={}
    with np.load(REPO/'runs/queue_speed_1215/v100/prep/archive/data.npz') as archive:
        seen={a.tobytes() for a in archive['layout'].reshape(-1,18).astype('<f4')}
    # Compare maps regardless of the slot order of the eight identical hazards.
    def map_key(v):
        a=np.asarray(v,dtype='<f4').reshape(9,2)
        return (a[0].tobytes(),*sorted(row.tobytes() for row in a[1:]))
    seen={map_key(np.frombuffer(a,dtype='<f4')) for a in seen}
    audit={}
    for seed in (42,43,44):
        model=ROOT/'models'/f'E30-{seed}'
        for group,home in [('Raw',model/'teacher'),('Encoded',REPO/f'runs/darkpoint_order_1216/raw_s{seed}/teacher')]:
            count=0
            for f in (home/'scenarios').glob('*.json'):
                layouts=json.loads(f.read_text())['layout']
                count+=len(layouts)
                seen.update(map_key(v) for v in layouts)
            assert count>0
            audit[f'{group}-{seed}']=count
        for home in (model,model/'latent'):
            rec=json.loads((home/'labels.json').read_text())
            assert rec['raw_context_sha256']=='2006bb40486fa9640544c81b29eebf1f4e93e1720954fac224ba20a23210d099'
            assert rec['split_sha256']==digest(ROOT.parent/'transfer_interventions_1217/estimator/inputs/split.json')
            for method in ('fm','gaussian'):
                fit=json.loads((home/'models'/method/'fit.json').read_text())
                assert fit['updates']==(814 if seed==44 else 813)
                assert fit['sampled_transitions']==8014774 and fit['teacher_sha256']==rec['teacher_sha256']
    audit['distinct_training_or_archive_maps']=len(seen)
    for sp in SPLITS:
        for seed in [42,43,44]:
            names=[];results=[];ref=None;model=ROOT/'models'/f'E30-{seed}'
            old=REPO/'runs/darkpoint_order_1216'
            for group in GROUPS:
                path=ROOT/'pieces'/f'E30-{group}-{seed}-{sp}.npz'
                files[path.name]=digest(path)
                with np.load(path) as z: a=dict(z)
                assert int(a['seed'])==seed and str(a['split'])==sp and int(a['eval_seed'])==2026122430 and str(a['group'])==group
                source=(model/'teacher' if group=='Raw' else old/f'raw_s{seed}/teacher')
                checks=[digest(source/'policy.msgpack')]
                for h in ('gaussian','fm'):
                    base=model/'latent' if group=='Z' else model
                    checks.append(digest(base/'models'/h/'model.msgpack'))
                assert list(a['hashes'])==checks
                if ref is not None:
                    for key in ['layout','budget','keys']:np.testing.assert_array_equal(a[key],ref[key])
                else:
                    ref=a
                    if seed==42:
                        points={map_key(v) for v in a['layout']}
                        assert len(points)==256 and not seen.intersection(points)
                        seen.update(points)
                        assert not any(u.any() for u in failures(a['layout']).values())
                score=np.stack([a[k] for k in ('reward','cost','length')],axis=1)
                assert list(a['methods'])==[group+code for code in ['G','F','GF','True','Moment','Perm'][:{'Raw':6,'Bridge':4,'Z':3}[group]]]
                assert np.isfinite(score).all() and np.isin(score[:,0],[0.,1.]).all()
                np.testing.assert_array_equal(score[0,:,:,:5],score[2,:,:,:5])
                u=a['proposal']
                assert np.isfinite(u).all() and u.shape==(*score[:,0].shape,32 if group=='Z' else 18)
                np.testing.assert_array_equal(u[0,:,:5],u[2,:,:5])
                for i,m in enumerate(a['methods']):
                    timing.append(dict(seed=seed,split=sp,method=m,seconds=a['seconds'][i],steps=int(score[i,2].sum())))
                    if group!='Z':
                        pred=u[i]*1.5
                        true=a['layout'].reshape(256,1,18)
                        error=np.linalg.norm(np.clip(pred[:,:,:2],-1.5,1.5)-true[:,:,:2],axis=-1)
                        stats=layout_stats(pred,np.broadcast_to(true,pred.shape))
                        if m.endswith(('True','Perm')):
                            assert error.max()<1e-6 and stats['matched'].max()<1e-6
                            if m.endswith('True'):assert stats['slot'].max()<1e-6
                        for k in range(20):
                            xy.append(dict(seed=seed,split=sp,method=m,episode=k+1,goal_error=error[:,k].mean(),
                              goal_hit=(error[:,k]<=.30).mean(),clip=(np.abs(pred[:,k])>1.5).any(-1).mean(),
                              **{name:values.reshape(256,20)[:,k].mean() for name,values in stats.items()}))
                gate=score[0,0,:,:5].sum(1)==0
                names.extend([*a['methods'],group+'Gate'])
                results.extend([*score,np.where(gate[None,:,None],score[2],score[0])])
            r,c,l=np.stack(results,axis=1)
            save('E30',seed,sp,names,r,cost=c,length=l,budget=ref['budget'],layout=ref['layout'],keys=ref['keys'])
    write(D/'audit.json',**audit,held_out_id_and_ood=512,overlap=0)
    write(D/'piece_hashes.json',**files)
    csvout(D/'duration.csv',timing)
    csvout(D/'online_context.csv',xy)

def diagnostics():
    rows=[]
    for s in [42,43,44]:
        with (D/f'context-modes-{s}.csv').open() as fp:part=list(csv.DictReader(fp))
        assert len(part)==1640 and all(int(x['seed'])==s for x in part)
        rows.extend(part)
    ls=['# E30 · Results of jointly generating the goal and 8 hazard zones','',
        'The same 82 held-out histories were evaluated with seeds 42–44. 512 maps were generated each time at 0, 25, 50, 75, 100% of the valid length. Discovery was determined by the rewards received up to that time point. Repeated time points of the same history are not counted as independent tasks. This result is an offline diagnostic.','',
        'All metrics are in pre-clip physical coordinates. Hazard zone error is shown both as the distance compared by index and as the minimum mean distance after Hungarian assignment. Energy score is the mean distance to the ground truth in the original 18-dimensional order minus half the mean distance between samples. Lower is better. Moment is a Gaussian fit to the mean and full covariance of FM16.','',
        'A valid map satisfies the boundary, origin-spacing and mutual-spacing conditions for both the goal and the hazard zones. A valid map may still be incompatible with the observations. Maps that differ only in numbering are the same physical layout. There may be distribution differences due to generation order.','',
        '|Time point|Estimator|Time points per seed|Goal error m|Hazard ordered m|Hazard matched m|18D Energy m|Valid maps|Hazard spacing violation|Goal-hazard spacing violation|',
        '|---|---|---:|---:|---:|---:|---:|---:|---:|---:|']
    table=[]
    for g,fn in [('initial',lambda r:int(r['step'])==0),('undiscovered',lambda r:int(r['step'])>0 and r['found']=='0'),('after discovery',lambda r:r['found']=='1')]:
        for m in ['G','FM16','FM64','Moment']:
            a=[v for v in rows if v['method']==m and fn(v)]
            def avg(k):return np.mean([float(v[k]) for v in a])
            row={k:avg(k) for k in ['stable','mean_error','energy','in_radius','hdr90','invalid','clip','draw_error','slot','matched','goal_invalid','hazard_invalid','goal_overlap','hazard_overlap']}
            assert np.isfinite(list(row.values())).all()
            table.append(dict(phase=g,method=m,steps_per_seed=len(a)//3,**row))
            ls.append(f"|{g}|{m}|{len(a)//3}|{avg('draw_error'):.3f}|{avg('slot'):.3f}|{avg('matched'):.3f}|{avg('energy'):.3f}|{1-avg('invalid'):.3%}|{avg('hazard_overlap'):.2%}|{avg('goal_overlap'):.2%}|")
    ls+=['','## Distribution of the goal coordinates alone','',
        'Counted as separated when, at both the 10cm and 15cm smoothing widths, there are two or more peaks at least 45cm apart, the lower peak height is at least 30% of the maximum, and the valley between them is at most 80% of the lower one. With finite samples, positives can occur even for a unimodal Gaussian. The goal marginal distribution alone cannot decide multimodality of the full map.','',
        '|Time point|Estimator|Separation rate|Mean position error m|Within 30cm|Goal 90% HDR coverage|Goal layout violation|Maps with clipping|',
        '|---|---|---:|---:|---:|---:|---:|---:|']
    for v in table:
        ls.append(f"|{v['phase']}|{v['method']}|{v['stable']:.2%}|{v['mean_error']:.3f}|{v['in_radius']:.2%}|{v['hdr90']:.2%}|{v['goal_invalid']:.2%}|{v['clip']:.2%}|")
    ls+=['','[Additional analysis swapping the pairing of histories and ground-truth maps](pairing.md)','','The first 3 pre-specified seed-42 test tasks. The diamond and the 8 orange X marks are one joint sample. Dots are the goals of the 512 samples, the star and brown circles are the actual layout, and gray is the public path. The figure shows only the arena range.','']
    for i in range(1,4):ls.append(f'![History {i}](context-map-{i}.png)')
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
    add('Raw connects the 18 coordinates directly to the Actor and both Critics. Perm changes only the hazard zone numbering of the actual layout. Bridge sends the 18-dimensional prediction to the existing Teacher\'s encoder. Z was trained this time to predict the same Teacher\'s 32-dimensional code. G and F use Gaussian and FM respectively every episode, GF fixes FM from episode 6, and Gate switches to FM from episode 6 only when undiscovered through episode 5. True is a reference given the actual coordinates. Moment draws one Gaussian from the mean and full covariance of 256 separate FM samples for that episode. One hypothesis per episode is used for the rollout.','',
        'Between Raw and Bridge there are differences in policy training and history distribution. The estimators were fit on the existing common archive, and the live history depends on the policy. The three seeds are for screening and do not establish equivalence of the two methods.','',
        '[Methods and offline interpretation](E30/interpretation.md) · [Fixed-history diagnostics and full maps](E30/diagnostic.md) · [History and ground-truth map swap](E30/pairing.md) · [Layout diagnostics during rollouts](E30/online_context.csv) · [Training·evaluation map overlap check](E30/audit.json) · [Wall-clock time and transition count](E30/duration.csv) · [Pre-review](../checks/E30-design.md)','')
    return f'RawF vs Moment {status[0]} · BridgeF vs ZF {status[1]}'
if __name__=='__main__':
    if sys.argv[1]=='diag':diagnostics()
    elif sys.argv[1]=='merge':merge()
