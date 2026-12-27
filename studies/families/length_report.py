"""Validate arrays, pair worlds and implement registered E173–E176 contrasts."""
import numpy as np
from length_spec import *
from commit_report import metrics
from results import curves
from shape_publish import report,package
from outcome_report import fmt

def job(i,s,m,rows,kind,**kw):
    task,es,n,k,h,base,var=DESIGN[i]
    updates=rows[-1].get('train/updates',0)
    meta,_=package(f'E{i}',task+' '+var,base,m,s,rows,environment=task,eval_seed=es,K=k,H=h,
                   trials_per_split=n,retained_history=True,protocol_sha=digest(PLAN),evaluation_protocol=PLAN.name,**kw)
    meta['config'].update(comparison_suite=f'Length-E{i}',comparison_variable=var,updates=updates,
                          training_budget=f'{updates} x 64' if updates else 'frozen')
    if i==173:meta['config'].update(command_length=int(m.removeprefix('Fit')[1:3]))
    meta['job_type']=kind
    meta['tags']+=['paired-eval',var,'memory',task]
    return meta,rows

def training(i,m,s):
    d=modeldir(i,s)
    path=d/(m+'.json')
    if not path.exists():return None
    cfg=json.loads(path.read_text())
    assert cfg['protocol']==digest(PLAN) and cfg['sha']==digest(d/(m+('.pt' if i==173 else '.msgpack')))
    assert cfg['rows'][-1]['train/updates']==(1200 if i==173 else 4000)
    return job(i,s,'Fit'+m,cfg['rows'],'train')

def validate(i,m,s,anchors):
    task,es,n,k,h,*_=DESIGN[i]
    rows=[{'episode':t+1} for t in range(k)]
    both={}
    for sp in SPLITS:
        with np.load(raw(i,s,m,sp),allow_pickle=False) as f:
            assert f['method']==m and f['seed']==s and f['eval_seed']==es and f['split']==sp and f['protocol']==digest(PLAN)
            assert f['reward'].shape==(n,k)
            assert all(np.isfinite(f[a]).all() for a in f.files if f[a].dtype.kind=='f')
            for key in ('world','order' if i==176 else 'wind' if i==173 else 'starts'):
                arr=f[key]
                np.testing.assert_array_equal(anchors.setdefault((sp,key,arr.shape),arr),arr)
            if i==174:
                assert f['base_sha']==digest(raw(169,s,m,sp))
                a={x[7:]:f[x] for x in f.files if x.startswith('metric_')}
                a.update(active=100*f['active'])
                np.testing.assert_allclose(a['violation'],100*f['cost'])
            else:
                assert np.isin(f['success'],[0,1]).all() and ((f['length']>=1)&(f['length']<=h)).all()
                a=metrics(f)
            if i!=176:
                assert not f['budget'].any() and ((f['cost']+f['reward'])<=1.000001).all()
            if i==173:
                assert (f['length']==int(m[1:3])).all()
                a.update(gate_switch=100.*f['switch'],target_miss=100.*(1-f['reward']-f['cost']))
            assert all(x.shape==(n,k) for x in a.values())
            both[sp]=a
            for key,vals in curves(a).items():
                for t,v in enumerate(vals):rows[t][sp+'/'+key]=float(v)
            for t in range(k):rows[t][sp+'/episode']=t+1
    return job(i,s,m,rows,'diagnostic' if i==174 else 'eval'),both

def build(i):
    check(i)
    task,es,n,k,h,_,var=DESIGN[i]
    folder=out(i)
    jobs=[]; paths=[]; anchors={}; data={}
    train=['|Method|Seed|Updates|Seconds|Labels used|Unique tasks|Memory exposure|Expert label computations|New transitions|','|---|---|---|---|---|---|---|---|---|']
    if i in (175,176):
        for s in SEEDS:
            for level in ['Low','High']:
                def exposure(m):return json.loads((modeldir(i,s)/(m+'.coverage')).read_text())
                u,v=[exposure(name+level) for name in BASE]
                assert u['index']==v['index'] and u['labels']==v['labels']==k*(32 if level=='Low' else 128 if i==175 else 512)
    for m in fits(i):
        for s in SEEDS:
            entry=training(i,m,s)
            jobs.append(entry)
            row=entry[1][-1]
            a=json.loads((modeldir(i,s)/(m+'.coverage')).read_text()) if i!=173 else {}
            train.append(f"|{m}|{s}|{row['train/updates']}|{row['train/seconds']:.1f}|"+'|'.join(str(a.get(x,'—')) for x in ['labels','unique','known','calculated'])+f"|{row.get('train/fresh_steps','—')}|")
    if i==174:train=['No additional training; the [existing training amount of E169](../E169/training.md) and the original evaluation arrays were used.']
    if i==173:train.extend(['','The training batch of each model is 64. The ASTEROID-style scheme drew command time points from 640 histories in total, 32 per stage. The other models sampled the supervision signal from 1024 fixed tasks.'])
    if i in (175,176):train.extend(['','Unique tasks are counted by world. The expert label computation column counts the existing full data for DPT and the collected data for the ASTEROID-style scheme. Replay reuses the ASTEROIDHigh data, so only its own additional collection is 0. Visit history and interaction cost differ.'])
    follow=['|Split|Method|Cumulative Return|Mean Cost|Violation %|First discovery %|Success % after discovery|Opportunities after discovery|','|---'*8+'|']
    ep=['|Split|Method|k|Return|Cost|Violation %|Cumulative Return|Cumulative Cost|Mean Cost|Cumulative episode violation %|Success %|Succeeded at least once %|Corridor changed %|Position failure %|Active %|','|---'*15+'|']
    top=['|Split|Method|Cumulative Return|Mean Cost|Episode violation %|Success %|Succeeded at least once %|','|---'*7+'|']
    seeds=['|Split|Method|Seed|Cumulative Return|Mean Cost|Episode violation %|Success %|Succeeded at least once %|','|---'*8+'|']
    prefix=['|Split|Method|Episodes completed within 75 commands|Cumulative Return|Mean Cost|Episode violation %|','|---'*6+'|']
    def cols(d,fields,t=-1):return fmt(d[key][t] if key in d else np.nan for key in fields.split())
    main='cumulative_return mean_cost cumulative_violation mean_success discovered'
    for m in methods(i):
        group=[]
        for s in SEEDS:
            entry,arr=validate(i,m,s,anchors)
            jobs.append(entry)
            group.append(arr)
            for sp in SPLITS:
                paths.append(raw(i,s,m,sp))
                seeds.append(f'|{sp}|{m}|{s}|'+cols(curves(arr[sp]),main)+'|')
        for sp in SPLITS:
            stack={key:np.stack([a[sp][key] for a in group]) for key in group[0][sp]}
            r=stack['return'].sum(-1)
            c=stack.get('cost',np.zeros_like(stack['return'])).mean(-1)
            data[sp,m]=np.array([r,c])
            cv=curves({key:x.mean(0) for key,x in stack.items()})
            top.append(f'|{sp}|{m}|'+cols(cv,main)+'|')
            if i==173:
                denom=stack['post_opportunities'].sum()
                rate=f"{100*stack['post_successes'].sum()/denom:.3f}" if denom else '—'
                follow.append(f'|{sp}|{m}|'+cols(cv,'cumulative_return mean_cost cumulative_violation discovered')+f'|{rate}|{denom}|')
                tick=min(20,75//int(m[1:3]))
                prefix.append(f'|{sp}|{m}|{tick}|'+cols(cv,'cumulative_return mean_cost cumulative_violation',tick-1)+'|')
            for t in range(k):
                ep.append(f'|{sp}|{m}|{t+1}|'+cols(cv,'return cost violation cumulative_return cumulative_cost mean_cost cumulative_violation success discovered gate_switch target_miss active',t)+'|')
    if i==173:
        for sp in SPLITS:
            full=anchors[sp,'wind',(n,k,75)]
            for l in LENS:np.testing.assert_array_equal(anchors[sp,'wind',(n,k,l)],full[:,:,:l])
            for m in (*BASE,*HEADS,*[x+'Step' for x in DIST]):
                np.testing.assert_array_equal(data[sp,'L01'+m],data[sp,'L01'+m+'Last'])
            for m in DIST:np.testing.assert_array_equal(data[sp,'L01'+m],data[sp,'L01'+m+'Step'])
        (folder/'repeat.md').write_text('Opportunities of the 3 seeds were summed from the episode after the first success. The set of discovered tasks differs per method.\n\n'+'\n'.join(follow)+'\n')
        (folder/'commands.md').write_text('\n'.join(prefix)+'\n')
    contrasts=['|Split|Contrast|Δ Return|95%|Seed 42 / 43 / 44|Δ Cost|Δ violation %p|','|---'*7+'|']
    primary={}; safes=[]
    for sp in SPLITS:
        def val(m):return data[sp,m]
        def avg(names):return np.mean([val(x) for x in names],0)
        blocks=48 if i==176 else n
        bw=np.random.default_rng(es).multinomial(blocks,np.full(blocks,1/blocks),4000)/blocks
        def delta(title,d,main=False):
            a=d[0].mean(0)
            if i==176:
                ix=anchors[sp,'world',(n,)].astype(int)
                np.testing.assert_array_equal(np.bincount(ix),np.full(48,32))
                a=np.bincount(ix,weights=a)/32
            lo,hi=np.quantile(bw@a,[.025,.975])
            mean=a.mean();sd=d[0].mean(1)
            valid=True
            if i==174:
                rec=json.loads((folder/(sp+'.json')).read_text())
                valid=rec['mean'] is not None and rec['valid']>=3800
                if rec['mean'] is not None:np.testing.assert_allclose(rec['mean'],mean)
                lo,hi=rec['low'],rec['high']
            ci=f'{lo:+.3f} ~ {hi:+.3f}' if valid else 'risk matching not possible'
            effect=f'{mean:+.3f}' if valid else '—'
            costs=f"{d[1].mean():+.4f}|{100*d[1].mean():+.3f}" if i!=176 else '—|—'
            contrasts.append(f'|{sp}|{title}|{effect}|{ci}|'+ ' / '.join(f'{x:+.3f}' for x in sd)+'|'+costs+'|')
            if main:primary[sp]=(mean,lo,hi,sd,valid)
        if i==173:
            def gap(l,suffix=''):
                p=f'L{l:02d}'
                return avg([p+m+suffix for m in DIST])-val(p+'Point'+suffix)
            delta('length interaction 75−1',gap(75)-gap(1),True)
            delta('last-only scoring 75−1',gap(75,'Last')-gap(1,'Last'))
            for l in sorted(LENS):
                p=f'L{l:02d}'
                delta(p+' distribution−Point',gap(l))
                safes.append(gap(l)[1].mean()<=.01)
                for b in BASE:delta(p+' distribution−'+b,avg([p+x for x in DIST])-val(p+b))
                delta(p+' fixed−redraw',avg([p+x for x in DIST])-avg([p+x+'Step' for x in DIST]))
        elif i==174:delta('distribution−Point',avg(['Write'+x for x in DIST])-val('WritePoint'),True)
        else:
            old=val('DPTMemory')-val('ASTEROIDMemory')
            high=val('DPTHigh')-val('ASTEROIDHigh')
            delta('existing gap−high-budget gap',old-high,True)
            delta('existing DPT−ASTEROID',old)
            delta('low-budget DPT−ASTEROID',val('DPTLow')-val('ASTEROIDLow'))
            delta('high-budget DPT−ASTEROID',high)
            delta('Replay−ASTEROID',val('DPTReplay')-val('ASTEROIDHigh'))
            for m in BASE:
                diff=val(m+'High')-val(m+'Memory')
                delta(m+' high-budget−existing',diff)
                safes.append(diff[1].mean()<=.01)
    mean,lo,hi,sd,valid=primary['OOD']
    margin=1.5 if i==176 else .5
    good=valid and mean>=margin and lo>0 and min(sd)>0
    status='support candidate' if good else 'expansion stopped' if valid and hi<margin else 'on hold'
    if i==173 and (min(data[sp,f'L{l:02d}Oracle'][0].mean()/20 for sp in SPLITS for l in LENS)<.95 or primary['ID'][0]<-.5):
        status='on hold (ground-truth controller or ID criterion)'
    if i in (175,176) and (data['OOD','DPTMemory'][0]-data['OOD','ASTEROIDMemory'][0]).mean()<=0:
        status='on hold (existing gap not positive)'
    verdict=f'{status} · OOD {mean:+.3f} [{lo:+.3f}, {hi:+.3f}]' if valid else 'on hold · OOD risk matching not possible'
    if safes and i!=176:verdict+=' · relative safety limit '+('met' if all(safes) else 'exceeded in some conditions')
    notes={173:'L75−L1 of the distribution−Point difference. A terminal-feedback task separate from the original. Fixed is one hypothesis per episode, Step redraws at every command, and Last scores only the last command. [75-command budget](E173/commands.md) · [Discovery and repeat success](E173/repeat.md)',
           174:'Three-distribution mean−Point. E169 retrospective diagnostic, the mixture expectation of adjacent stopping thresholds matched to an overall episode violation rate of 15%. Episodes after stopping are also in the denominator. Methods that do not reach it keep their original values. [Active violation rate and full curves](E174/frontier.md)',
           175:'The high-budget gap was subtracted from the existing DPT−ASTEROID gap. Same number of map labels; visit history and interaction cost differ.',
           176:'The high-budget gap was subtracted from the existing DPT−ASTEROID gap. Resampling over 48 rule units. There is 1 valid choice per episode.'}
    lines=[f'# E{i} · {task} · {var}','',verdict,'',notes[i],
        f'Training 42·43·44, evaluation {es}, {n} each for ID and OOD, K={k}, H={h if i!=173 else "1·5·10·25·50·75"}. History kept across episodes. '+('No cost or budget.' if i==176 else 'Budget 0 restored every episode.'),
        'The paired 4,000-draw 95% interval does not include training-seed variation. These are development-task exploration results.',
        f'[All episodes](E{i}/episodes.md) · [Per seed](E{i}/seeds.md) · [Training amount](E{i}/training.md). In W&B, group by config.method and compare cumulative_return, mean_cost, cumulative_violation on OOD/episode. ID is the same. Use job_type=eval for rollouts, train for training, and diagnostic for E174.','']
    if i==174:lines.append('On ID some methods are originally below 15%, so they cannot be compared at the same risk. OOD valid resamples '+str(json.loads((folder/'OOD.json').read_text())['valid'])+'/4000.')
    for name,table in [('episodes',ep),('seeds',seeds),('training',train)]:
        (folder/(name+'.md')).write_text('\n'.join(table)+'\n')
    (folder/'entries.json').write_text(json.dumps(jobs,allow_nan=False))
    assert len(paths)==json.loads((folder/'manifest.json').read_text())['expected_split_files']
    report('E'+str(i),lines+['']+contrasts+['']+top,verdict,paths,lambda:jobs)
    if i!=174:
        draft=folder/'draft.md'
        draft.write_text(draft.read_text().replace(f'config.experiment_id=E{i}, train,',f'config.experiment_id=E{i}, eval or train,'))
