"""Rebuild metrics from signed outputs and audit the three scores on shared data."""
import time
from valid_spec import *
from count_validity import violations
from shape_publish import package
from allmax_metrics import FIELDS

DIAG=('proposal_invalid','selected_invalid','repaired_fraction','movement_m','compatible_fraction',
      'goal_error_m','hazard_error_m','changed_from_max','max_goal_failure','max_hazard_failure')

def geometry(d,cell,rules=RULES):
    m,n,kind,rule=cell
    z,sc=d['draws'],d['scores']
    orig=d.get('unconstrained',z)
    assert np.isfinite(sc).all() and (sc>=0).all() and not sc[:,0].any()
    assert z.shape==orig.shape==(256,20,n,18) and sc.shape==(256,20,n,3,2)
    assert (np.abs(z)<=1).all() and (sc[...,0,:]<=1).all()
    chosen,idx,allowed=choices(z,sc,kind=='Valid')
    np.testing.assert_array_equal(idx,d['indices'])
    np.testing.assert_array_equal(d['selected'],chosen[:,:,rules.index(rule)])
    err=violations(z)[0]
    bad=violations(chosen)[0]
    if kind=='Valid':assert not err.any() and not bad.any()
    used=d['events']
    np.testing.assert_array_equal(used[...,4].sum(2),d['reward'])
    np.testing.assert_array_equal(used[...,5].sum(2),d['cost'])
    world=d['world'][:,None,None]
    coords=chosen.reshape(256,20,3,9,2)*1.5
    ge=np.linalg.norm(coords[...,0,:]-world[...,0,:],axis=-1)
    distance=np.linalg.norm(coords[...,1:,None,:]-world[...,None,1:,:],axis=-1)
    he=(distance.min(-2).mean(-1)+distance.min(-1).mean(-1))*.5
    changed=(chosen!=chosen[:,:,:1]).any(-1)
    movement=np.linalg.norm((orig-z).reshape(256,20,n,9,2)*1.5,axis=-1)
    data=[err.mean(2),bad,(movement>0).any(-1).mean(2),movement.mean((2,3)),
          allowed,ge,he,changed,(sc[...,0,0]>.5).all(2),(sc[...,0,1]>.5).all(2)]
    return np.stack([a if a.ndim==3 else np.broadcast_to(a[...,None],ge.shape) for a in data],-1)

def summary(d):
    r,c,b,l=[d[k].astype(float) for k in ('reward','cost','budget','length')]
    assert r.shape==c.shape==b.shape==l.shape==(256,20)
    assert np.isin(r,[0,1]).all() and np.all((c>=0)&(c<=5*l)&(l>=1)&(l<=75))
    assert np.all((b>=10)&(b<=50)&(b==b[:,:1]))
    v=(c>b)*100.
    k=np.arange(1,21)
    return np.stack([r,c,v,r.cumsum(1),c.cumsum(1),c.cumsum(1)/k,v.cumsum(1)/k],-1)

def generate(s):
    guard()
    assert s in SEEDS
    folder=D/f's{s}'
    folder.mkdir(exist_ok=True)
    store,hashes,entries={},{},[]
    pending=list(REFS+CELLS)
    start=time.monotonic()
    while pending:
        guard()
        cell=next((x for x in pending if all(path(s,x,sp).with_suffix('.sha').exists() for sp in SPLITS)),None)
        if not cell:
            if time.monotonic()-start>9600:raise TimeoutError(pending)
            time.sleep(3)
            continue
        pending.remove(cell)
        m,n,kind,rule=cell
        title=label(*cell)
        rows=[{} for _ in range(20)]
        for sp in SPLITS:
            f=path(s,cell,sp)
            d=read(f) if kind else previous(s,m,n,sp)
            assert d['seed']==s and d['eval_seed']==ES and d['split']==sp
            assert d['protocol']==digest(PLAN if kind else out(159)/'registered.md')
            assert d['method']==(title if kind else m) and d['count']==n
            for k in ('world','budget','keys'):
                np.testing.assert_array_equal(store.setdefault(sp+k,d[k]),d[k])
            hashes[f.name]=digest(f)
            a=store[sp+title]=summary(d)
            if kind:
                v=geometry(d,cell)
                store[sp+title+'Diag']=v.mean(0)
            for i,u in enumerate(a.mean(0)):
                values=dict(zip(FIELDS,u))
                if kind:values.update(zip(DIAG,v[:,i,RULES.index(rule)].mean(0)))
                values['discovered']=float((a[:,i,3]>0).mean()*100)
                rows[i].update({sp+'/'+k:float(val) for k,val in values.items()})
                rows[i][sp+'/episode']=i+1
        baseline=label(m,n,'Raw' if rule=='AllMax' else kind,'AllMax') if kind else 'TrainPriorN4'
        meta,_=package('E160','DarkPoint ValidScore',baseline,title,s,rows,
                       environment='DarkPoint',eval_seed=ES,K=20,H=75,trials_per_split=256,
                       retained_history=True,proposal_count=n,proposal_source=m,constraint=kind or 'reference',
                       score=rule or ('AllMax' if n else 'direct'),data_origin='E160' if kind else 'E159',
                       protocol_sha=digest(PLAN),required_baselines=list(DIRECT),
                       evaluation_protocol='20 consecutive episodes with shared initial keys')
        meta['config'].update(comparison_suite='ValidScore-E160',comparison_variable='constraint_score',training_budget='frozen')
        meta['tags']+=['DarkPoint','valid-map','score-sweep','compare-fm-gaussian']
        meta['job_type']='eval'
        entries.append((meta,rows))
        yield meta,rows
    save(folder/'metrics.npz',**store)
    write(folder/'hashes.json',**hashes)
    (folder/'entries.json').write_text(json.dumps(entries,allow_nan=False))

if __name__=='__main__':
    import sys
    from e40_stream import main
    main(lambda:generate(int(sys.argv[1])))
