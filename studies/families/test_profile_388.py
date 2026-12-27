import numpy as np
import profile_gpu_388 as gpu

def test_loss():
    import torch
    torch.set_num_threads(1)
    fail=torch.tensor([0,0,1,1,1,1],dtype=torch.long)
    seen=torch.tensor([0,0,0,0,1,1],dtype=torch.long)
    x=torch.tensor([0.0001,0.0002,0.3,0.4,4.,5.],dtype=torch.double,requires_grad=True)
    for m in gpu.PROFILES:
        group=gpu.group_ids(m,fail,seen)
        loss,sq,var=gpu.profile_loss(x,torch.zeros_like(x),group)
        ref=0.
        for j in group.unique():
            ix=group==j
            v=x[ix].square().mean().clamp(np.exp(-8),np.exp(2))
            ref+=.5*(v.log()+x[ix].square()/v).sum()/len(x)
            torch.testing.assert_close(var[j],v)
        torch.testing.assert_close(loss,ref)
        torch.testing.assert_close(torch.autograd.grad(loss,x)[0],torch.autograd.grad(ref,x)[0])
        assert not var.requires_grad
    print('clipping, empty groups, values and autograd OK')

def test_cpu_audit():
    import profile_report_388 as r
    assert r.PROFILES==gpu.PROFILES==r.METHODS[-3:]
    d={sp+'/VisibilityProfile-'+m:dict(mean=3.,lo=.01,hi=4.) for sp in r.SPLITS for m in ('GaussianMean','GlobalProfile')}
    assert r.decision(d).endswith('supported')
    d['ID/VisibilityProfile-GaussianMean'].update(mean=-1.,lo=-2.)
    assert r.decision(d).endswith('on hold')
    d['ID/VisibilityProfile-GaussianMean'].update(mean=-2.2,lo=-3.,hi=-2.01)
    assert r.decision(d).endswith('rejected')
    d['ID/VisibilityProfile-GaussianMean'].update(mean=0.,lo=-1.9,hi=2.)
    d['OOD/VisibilityProfile-GlobalProfile'].update(mean=2.,hi=3.)
    assert r.decision(d).endswith('on hold')
    d['OOD/VisibilityProfile-GlobalProfile'].update(hi=2.99)
    assert r.decision(d).endswith('rejected')
    r.parent.verify()
    with np.load(r.parent.FIT) as b:failed=b['failed']
    for s in r.SEEDS:
        with np.load(r.parent.trained(s)) as old:
            f={k:old[k] for k in ('batches','flags')}
        fail=failed[f['batches']].astype(int)
        visible=fail*f['flags']
        sq=np.exp(np.random.default_rng(s).normal(size=fail.shape))
        for m in gpu.PROFILES:
            grp=gpu.group_ids(m,fail,visible)
            sizes=np.stack([(grp==j).sum(1) for j in range(3)],1)
            var=np.stack([(sq*(grp==j)).sum(1) for j in range(3)],1)/sizes.clip(1)
            var=var.clip(np.exp(-8),np.exp(2))
            weights=np.take_along_axis(var,grp,axis=1)
            losses=.5*np.mean(np.log(weights)+sq/weights,axis=1)
            f[m+'_squared']=sq
            f[m+'_variances']=var
            f[m+'_logs']=np.c_[np.arange(50,1201,50),losses[49::50]]
        info=r.verify_profiles(f,failed)
        print(s,[x['min_size'] for x in info['FailureProfile']])
        f['VisibilityProfile_variances'][0,0]*=2
        try:r.verify_profiles(f,failed)
        except AssertionError:pass
        else:raise AssertionError('corrupt scale accepted')
    used=set()
    targets=set()
    for sp in ['train','ID','OOD']:
        others=[] if sp=='train' else [r.out(i) for i in (*range(312,321),363,364,365,385,386,387)]
        for d in [r.src.D,*others]:
            with np.load(d/(sp+'.npz')) as a:
                used.update(map(tuple,a['q']))
                targets.update(a['z'])
    for sp in r.SPLITS:
        zs,qs=zip(*(r.inputs(sp,i) for i in range(1024)))
        q=set(map(tuple,qs))
        assert len(q)==256 and not used.intersection(q)
        assert len(set(zs))==1024 and not targets.intersection(zs)
        used.update(q)
    assert len(r.METHODS)==22 and 'ASTEROID' in r.METHODS and 'DPT' in r.METHODS
    print('rules, 7200 batches, tamper detection, independent worlds OK')

if __name__=='__main__':
    import sys
    if sys.argv[1]=='loss':test_loss()
    else:test_cpu_audit()
