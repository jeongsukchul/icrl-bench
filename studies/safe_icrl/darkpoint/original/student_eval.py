"""E04 final evaluations and once-only shared controls on the Stage 1 holdout."""
from baseline import *
HOLDOUT=2026121801
def actor_state(folder,steps):
    meta=read(folder/'complete.json')
    ck=folder/meta['checkpoint']
    assert meta['steps']==steps and meta['completed'] and sha(ck)==meta['checkpoint_sha256']
    assert 0<=meta['sampled_transitions']-64*steps<=32*K*H
    state=restored(ck)['0']
    return {k:state[k] for k in ('params','spectral','input_norm')},meta['checkpoint_sha256']
def prepare(s,tag):
    if tag=='reference':
        for name,steps in [('scared',30000000),('history',27000600)]:
            state,digest=actor_state(ROOT/'inputs'/f'{name}_{s}',steps)
            with np.load(general/'eval'/f'{name}_{s}.npz') as prior:
                assert prior['checkpoint']==digest
            yield name,state,None,digest,('history_only' if name=='scared' else 'zero',)
    else:
        assert tag in ('student_goal','student_raw')
        condition=tag.split('_')[1]
        d=ROOT/'bw'/'training'/f'{condition}_s{s}'
        c=read(d/'config.json')
        assert c['seed']==s and c['latent_input']=='gaussian_'+condition
        assert c['treatment']=={'estimator':'gaussian','readout':'sample'}
        _,adapter,_,tc,ac=checkpoints(condition,s)
        a=read(SRC/'post'/f'{condition}_s{s}'/'models/gaussian/fit.json')
        assert c['adapter_sha256']==ac and c['teacher_sha256']==tc
        assert c['archive_sha256']==a['archive_sha256']==g.cfg['archive']
        assert c['hold']==g.cfg['hold']==8 and c['noise_seed']==g.cfg['bank_seed'] and c['particles']==16
        assert c['utd']==64 and c['actor_critic_input_width']==96 and c['transformer_layers']==4
        assert c['total_transitions']==c['student_transitions']+c['archive_transitions']+c['teacher_transitions']==30000000
        state,digest=actor_state(d,c['student_transitions'])
        yield 'gaussian',state,adapter,digest,('sample8','episode')
def run_eval(tag,s):
    assert jax.default_backend()=='gpu'
    proto=Protocol('darkpoint',K,H)
    d=OUT/f'{tag}_{s}';d.mkdir(exist_ok=True)
    methods=[];hashes=[]
    results={sp:[] for sp in SPLITS}
    for name,weights,adapter,digest,modes in prepare(s,tag):
        fn=g.build(proto,name)
        for mode in modes:
            label=name if tag=='reference' else mode
            methods.append(label);hashes.append(digest)
            for sp in SPLITS:
                saved=d/f'{label}_{sp}.npz'
                stream=101+SPLITS.index(sp)
                x,b,q=proto.scenarios(HOLDOUT,stream,N,sp)
                if not saved.exists():
                    note(tag,s,label,sp)
                    z=np.stack(g.summarize(fn(weights,adapter,x,b,q,key(HOLDOUT,stream+100),j.int32(g.off.index(mode)))))
                    save(saved,z=z,x=x,b=b,q=q,eval_seed=HOLDOUT,sha=digest)
                with np.load(saved) as f:
                    assert f['sha']==digest and f['eval_seed']==HOLDOUT
                    for k,v in [('x',x),('b',b),('q',q)]:np.testing.assert_array_equal(f[k],v)
                    results[sp].append(f['z'])
    for sp in SPLITS:
        x,b,q=proto.scenarios(HOLDOUT,101+SPLITS.index(sp),N,sp)
        r,c,l=np.stack(results[sp],1)
        assert r.shape==(2,N,K)
        save(d/f'{sp}.npz',names=methods,reward=r,cost=c,length=l,layouts=x,budgets=b,seeds=q,eval_seed=HOLDOUT,
             K=K,H=H,hashes=hashes,source=sha(__file__),evaluator_sha=sha(general/'evaluate.py'))
    note('complete',tag,s)
if __name__=='__main__':run_eval(sys.argv[1],int(sys.argv[2]))
