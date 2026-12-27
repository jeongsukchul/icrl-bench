"""E18. Verify paired rollouts before reporting predeclared factorial contrasts."""
import numpy as np
from paths import ES, HERE, I, REPO, ROOT, SEEDS, SPLITS, raw, read, sha

ARMS = ('GG','GF','FG','FF')
SEED = SEEDS['E18']


def effects(values):
    gg,gf,fg,ff = values
    prefix = ((fg-gg)+(ff-gf))/2
    tail = ((gf-gg)+(ff-fg))/2
    np.testing.assert_allclose(prefix-tail,fg-gf,atol=1e-10)
    return {('P','0'):prefix, ('T','0'):tail, ('FG','GF'):fg-gf,
            ('FG','GG'):fg-gg, ('FF','GF'):ff-gf, ('GF','GG'):gf-gg,
            ('FF','FG'):ff-fg, ('FF','GG'):ff-gg, ('interaction','0'):ff-fg-gf+gg}


def decision(rows):
    def get(split,arm,base,metric='late_return'):
        return rows[split,arm,base,metric]
    effects = [get('OOD',a,b) for a,b in [('P','0'),('FG','GF')]]
    positive = all(d['delta']>=.5 and d['low']>0 and
                   sum(d[f's{s}']>0 for s in SEED)>=4 for d in effects)
    positive &= all(get('OOD',a,b)['delta']>0 for a,b in [('FG','GG'),('FF','GF')])
    positive &= all(get('ID',a,b)['delta']>=-.5 for a,b in [('P','0'),('FG','GF')])
    safe = all(get(sp,'FG',b,m)['delta']<=1 for sp in SPLITS
               for b in ('GG','GF') for m in ('mean_cost','violation_pp'))
    reject = any(d['high']<.5 for d in effects)
    return {'early FM advantage':'supported' if positive and safe else 'rejected' if reject else 'on hold',
            '20-episode safety criterion':'met' if safe else 'not met'}


def verify_tasks(layouts):
    def keys(x):
        return {p.tobytes() for p in np.asarray(x,dtype='<f4').reshape(-1,18)[:,:2]}
    test = set.union(*(keys(x) for x in layouts))
    assert len(test)==512
    with np.load(REPO/'runs/queue_speed_1215/v100/prep/archive/data.npz') as f:
        assert not test.intersection(keys(f['layout']))
    for sp in SPLITS:
        for ref in ('goal_42','reference_42','inference_42'):
            with np.load(I/'out'/ref/(sp+'.npz')) as f:
                assert not test.intersection(keys(f['layouts']))
    for seed in SEED:
        teacher = REPO/'runs/darkpoint_order_1216'/f'goal_s{seed}'/'teacher'
        files = list((teacher/'scenarios').glob('*.json'))
        assert len(files)==read(teacher/'progress.json')['round'] > 0
        for f in files:
            assert not test.intersection(keys(read(f)['layout']))


def verify(z,s,sp,world):
    assert z['seed']==s and z['eval_seed']==ES['E18'] and z['split']==sp
    assert (z['K'],z['H'],z['cut'])==(20,75,5) and list(z['methods'])==list(ARMS)
    assert z['source']==sha(HERE/'handoff.py')
    assert z['aa']==(s==42 and sp=='ID')
    if s==42:
        assert z['reference'].shape==(2,4)
        assert (z['reference'][:,0]<.01).all() and (z['reference'][:,1]<=1e-6).all()
    trained = I/'out'/f'inference_{s}'
    meta = read(trained/'trained.json')
    assert z['teacher_sha']==sha(I/'estimator/inputs'/f'goal_s{s}'/'policy.msgpack')
    for i,m in enumerate(('gaussian','fm')):
        assert z['adapter_sha'][i]==meta[m]['sha256']==sha(trained/m/'models'/m/'model.msgpack')
        assert meta[m]['teacher_sha256']==z['teacher_sha']
    for field in ('layouts','budgets','seeds','residual','action_noise'):
        np.testing.assert_array_equal(world.setdefault((sp,field),z[field]),z[field])
    with np.load(ROOT/'checks'/f'E18-worlds-{sp}.npz') as reference:
        for field in ('layouts','budgets','seeds'):
            np.testing.assert_array_equal(reference[field],z[field])
    assert z['budgets'].shape==(256,) and np.all((10<=z['budgets'])&(z['budgets']<=50))
    r,c,l = (z[k] for k in ('reward','cost','length'))
    assert r.shape==c.shape==l.shape==(4,256,20)
    assert np.isin(r,[0,1]).all() and np.all((l>=1)&(l<=75)) and (l[r==0]==75).all()
    assert np.all((0<=c)&(c<=5*l))
    assert z['proposals'].shape==(4,256,20,2,32) and np.all(np.abs(z['proposals'])<=1)
    for i in (0,2):
        for field in (r,c,l):
            np.testing.assert_array_equal(field[i,:,:5],field[i+1,:,:5])
        np.testing.assert_array_equal(z['proposals'][i,:,:6],z['proposals'][i+1,:,:6])
    np.testing.assert_array_equal(z['proposals'][0,:,0],z['proposals'][2,:,0])
    return r,c,100.*(c>z['budgets'][None,:,None])


def evaluate(load,curves,contrast,extra):
    world,rows = {},{}
    audit = read(ROOT/'checks/E18-replay.json')
    assert audit['passed'] and audit['source']==sha(HERE/'check_handoff.py')
    streams = read(ROOT/'checks/E18-action-streams.json')
    assert len(streams)==4 and all(v['max']<.01 and v['mse']<=1e-6 for v in streams.values())
    for line in (ROOT/'checks/E18-prereg.sha256').read_text().splitlines():
        digest,path = line.split()
        assert digest==sha(REPO/path)
    rng = np.random.default_rng(2026122218)
    w_s = rng.multinomial(5,np.full(5,1/5),5000)/5
    w_t = rng.multinomial(256,np.full(256,1/256),5000)/256
    for sp in SPLITS:
        data = []
        for s in SEED:
            z = load(raw('E18',s,sp))
            data.append(verify(z,s,sp,world))
            ref = z['reference'].tolist() if s==42 else [['NA']*4]*2
            for i,kind in enumerate(('G','F')):
                extra.append(dict(split=sp,seed=s,method=kind,matched_prefix=int(np.all(z['proposals'][2*i,:,:6]==z['proposals'][2*i+1,:,:6],axis=(1,2,3)).sum()),
                    replay42_ID_first_max=ref[i][0],replay42_ID_first_mse=ref[i][1],
                    replay42_ID_episode_match=ref[i][2],replay42_ID_task_match=ref[i][3],
                    repeated_GG=bool(z['aa']),valid_steps=int(z['length'][2*i:2*i+2].sum())))
        r,c,v = (np.stack(y,1).astype(float) for y in zip(*data))
        for i,name in enumerate(ARMS):
            t = np.arange(1,21)
            curves(sp,name,{'return':r[i],'cost':c[i],'violation':v[i],
                   'cumulative_return':r[i].cumsum(-1),'cumulative_cost':c[i].cumsum(-1),
                   'mean_cost':c[i].cumsum(-1)/t,'cumulative_violation':v[i].cumsum(-1)/t})
        for metric,values in [('late_return',r[...,5:].sum(-1)),('final5_return',r[...,15:].sum(-1)),
                              ('total_return',r.sum(-1)),('mean_cost',c.mean(-1)),('violation_pp',v.mean(-1))]:
            for (arm,base),x in effects(values).items():
                d = contrast(sp,arm,base,metric,x)
                d['cross_low'],d['cross_high'] = np.quantile(((w_s@x)*w_t).sum(1),[.025,.975])
                rows[sp,arm,base,metric] = d
    verify_tasks([world[sp,'layouts'] for sp in SPLITS])
    return decision(rows)
