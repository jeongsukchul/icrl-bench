"""Validate paired arrays and send only completed split pairs to local W&B."""
import time
from rank_spec import *
from valid_metrics import summary,geometry,DIAG,FIELDS,package

def diagnostics(d,cell):
    v=geometry(d,cell,RULES)
    z=d['draws']
    e=d['scores'][...,0,:]
    np.testing.assert_array_equal(e,d['scores'][...,2,:])
    g,h=np.moveaxis(d['indices'][...,2,:],-1,0)
    xy=np.take_along_axis(z[...,:2],g[...,None,None],axis=2)
    hazards=z[...,2:].reshape(256,20,-1,8,2)
    ok=(((hazards-xy[...,None,:])**2).sum(-1)>=(.485/1.5)**2).all(-1)
    allowed=np.where(ok,e[...,1],np.inf)
    np.testing.assert_array_equal(e[...,0].argmin(-1),g)
    np.testing.assert_array_equal(allowed.argmin(-1),h)
    def ties(x):return ((x==x.min(-1,keepdims=True)).sum(-1)>1).mean(0)
    return v,np.stack((ties(e[...,0]),ties(allowed)),-1)

def generate(s):
    guard()
    assert s in SEEDS
    folder=D/f's{s}'
    folder.mkdir(exist_ok=True)
    store,hashes,entries={},{},[]
    pending=list(CELLS+REFS)
    start=time.monotonic()
    while pending:
        guard()
        cell=next((x for x in pending if all(path(s,x,sp).with_suffix('.sha').exists() for sp in SPLITS)),None)
        if not cell:
            if time.monotonic()-start>9600:raise TimeoutError(pending)
            time.sleep(4)
            continue
        pending.remove(cell)
        m,n,kind,rule=cell
        title=label(*cell)
        rows=[{} for _ in range(20)]
        for sp in SPLITS:
            f=path(s,cell,sp)
            d=read(f)
            assert d['seed']==s and d['eval_seed']==ES and d['split']==sp and d['protocol']==digest(PLAN)
            assert d['method']==title and d['count']==n
            for k in ('world','budget','keys'):
                np.testing.assert_array_equal(store.setdefault(sp+k,d[k]),d[k])
            hashes[f.name]=digest(f)
            a=store[sp+title]=summary(d)
            if kind:
                v,ties=diagnostics(d,cell)
                store[sp+title+'Diag']=v.mean(0)
                store[sp+title+'Ties']=ties
            for i,u in enumerate(a.mean(0)):
                values=dict(zip(FIELDS,u))
                if kind:
                    values.update(zip(DIAG,v[:,i,RULES.index(rule)].mean(0)))
                    values.update(zip(('minmax_goal_tie','minmax_hazard_tie'),ties[i]))
                values['discovered']=float((a[:,i,3]>0).mean()*100)
                rows[i].update({sp+'/'+k:float(val) for k,val in values.items()})
                rows[i][sp+'/episode']=i+1
        baseline=label(m,n,kind,'AllMax') if kind else 'DPTFull'
        meta,_=package('E161','DarkPoint RankScore',baseline,title,s,rows,
                       environment='DarkPoint',eval_seed=ES,K=20,H=75,trials_per_split=256,
                       retained_history=True,proposal_count=n,proposal_source=m,constraint=kind or 'direct',
                       score=rule or 'direct',data_origin='E161',protocol_sha=digest(PLAN),required_baselines=list(DIRECT),
                       evaluation_protocol='20 episodes, 256 tasks per split, matched batch 768')
        meta['config'].update(comparison_suite='RankScore-E161',comparison_variable='source_score',training_budget='frozen')
        meta['tags']+=['DarkPoint','valid-map','new-maps','score-sweep']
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
