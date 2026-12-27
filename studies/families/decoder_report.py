"""Paired E126 offline diagnostics, restricted to the registered contrasts."""
from decoder_spec import *
import numpy as np
import json
from functools import lru_cache
from decoder_jobs import jobs,LINK
import vae_report as anchor
from shape_publish import report
AST='ASTEROIDFull'
def fmt(row):
    return '|'.join(f'{x:.4f}' if np.isfinite(x) else '—' for x in row)
def path(e,s,v,h,sp):return raw(E,s,name(e,v,h),sp)

@lru_cache(maxsize=320)
def read(e,s,v,h,sp):
    with np.load(path(e,s,v,h,sp)) as f:
        a=dict(f)
    assert a['protocol']==digest(PLAN) and a['eval_seed']==ES and a['method']==name(e,v,h)
    assert a['task']==e and a['seed']==s and a['split']==sp
    sl=slice(3,4) if e==81 else slice(0,2)
    assert np.isfinite(a['reconstructed']).all()
    c=a[AST+'_context']
    assert c.shape==(256,width(e,'Raw'))
    a['oracle']=np.abs(a['reconstructed'][:,sl]-c[:,sl]).mean(1)
    a['refaux']=((a['reconstructed'][:,:3].argmax(1)==c[:,:3].argmax(1)) if e==81 else
                 np.abs(a['reconstructed'][:,2:]-c[:,2:]).mean(1))
    with np.load(raw(124,s,name(e,'Full',h),sp)) as baseline:
        for src in SOURCES:
            tag=src+'_'
            for field in ('goal','index','prefix_hash','first_episode','valid_late','lengths','reward','worlds','length'):
                np.testing.assert_array_equal(a[tag+field],baseline[tag+field])
            np.testing.assert_array_equal(c,a[tag+'context'])
            ix=a[tag+'index']
            np.testing.assert_allclose(c[ix,sl],a[tag+'goal'],atol=1.e-6)
            assert np.isfinite(a[tag+'step1500']).all()
            np.testing.assert_array_equal(a[tag+'step2000'],a[tag+'stats1'])
            for phase in range(3):
                x=a.pop(tag+f'draws{phase}')
                assert x.shape==(len(ix),2,32,c.shape[1]) and np.isfinite(x).all()
                if phase==0:np.testing.assert_array_equal(x[:,0],x[:,1])
                a0=a[tag+f'stats{phase}']
                assert a0.shape==(len(ix),11) and np.isfinite(a0).all()
                if not len(ix):continue
                truth=c[ix,None,None,:].astype(float)
                x=x.astype(float)
                err=np.abs(x-truth)
                y=x[...,sl]
                mae=err[...,sl].mean((2,3))
                penalty=sum(np.abs(y-y[:,:,i:i+1]).mean((2,3)) for i in range(32))/64
                aa=((x[...,:3].argmax(-1)==truth[...,:3].argmax(-1)).mean(2) if e==81 else err[...,2:].mean((2,3)))
                rebuilt=np.c_[mae,mae[:,1]-mae[:,0],mae-penalty,y[:,0].std(1).mean(1),
                              np.abs(y[:,0].mean(1)-c[ix,sl]).mean(1),aa,err[:,0].mean((1,2))]
                np.testing.assert_allclose(rebuilt,a0[:,:10],atol=4e-6)
                if phase==1:
                    action=a.pop(tag+'actions')
                    assert action.shape==(len(ix),32,16,2)
                    np.testing.assert_allclose(np.abs(action-a['teacher'][ix,None]).mean((1,2,3)),a0[:,10],atol=1e-6)
    if (v,h)!=('Coord','Gaussian'):
        ref=read(e,s,'Coord','Gaussian',sp)
        for k in ('query','teacher'):
            np.testing.assert_array_equal(a[k],ref[k])
    a['true_mae']=np.abs(a['true_action']-a['teacher']).mean((1,2))
    assert np.isfinite(a['true_mae']).all()
    if h!='Gaussian':
        np.testing.assert_array_equal(a['reconstructed'],read(e,s,v,'Gaussian',sp)['reconstructed'])
    return a

def cell(e,s,v,h,sp,src=AST,phase=1,late=False):
    a=read(e,s,v,h,sp)
    x=a[src+('_stats' if phase<3 else '_step')+str(phase)]
    if late or phase==2:x=x[a[src+'_valid_late']]
    return len(x),x.mean(0) if len(x) else np.full(11,np.nan)

def mean(e,v,h,sp,src=AST,phase=1,late=False):
    cells=[cell(e,s,v,h,sp,src,phase,late) for s in SEEDS]
    rows=[r for n,r in cells if n]
    return '/'.join(str(n) for n,r in cells),np.mean(rows,0) if rows else np.full(11,np.nan)

def oracle(e,v,sp):
    return np.array([[read(e,s,v,'Gaussian',sp)[k].mean() for k in ('oracle','refaux')] for s in SEEDS])

def gate(e,v,sp):
    threshold=np.array([anchor.cell(e,s,'Raw','Gaussian',sp)[1][0] for s in SEEDS])*.25
    return bool((oracle(e,v,sp)[:,0]<=threshold).all() and min(active(e,s,v) for s in SEEDS)>0)

@lru_cache(None)
def active(e,s,v):
    with np.load(file(e,s,v,'Norm').with_suffix('.npz')) as f:return int(f['active'].sum())

def pair(e,sp,h,v1,v2,src=AST):
    w=np.random.default_rng(ES).multinomial(256,np.full(256,1/256),size=3000)
    pro=[]; boots=[]
    for s in SEEDS:
        left,right=[read(e,s,v,h,sp) for v in (v1,v2)]
        ix=left[src+'_index']
        diff=left[src+'_stats1'][:,0]-right[src+'_stats1'][:,0]
        pro.append(diff.mean() if len(ix) else np.nan)
        if len(ix):
            b=w[:,ix]
            boots.append(b@diff/np.where(b.sum(1)>0,b.sum(1),np.nan))
    return np.array(pro),np.nanquantile(np.mean(boots,axis=0),[.025,.975])

def decision(e):
    d,ci=pair(e,'OOD','Gaussian','Act','Delta')
    def metric(v,t=1):return mean(e,v,'Gaussian','OOD',phase=t)[1]
    ref,v=metric('Act'),metric('Delta')
    delta=d.mean()
    guardrail=ref[7]-v[7]<=.05 if e==81 else v[7]-ref[7]<=.02
    slow=any(abs(metric(k)[0]/metric(k,1500)[0]-1)>.20 for k in ('Act','Delta'))
    small=any(cell(e,s,'Delta','Gaussian','OOD')[0]<10 for s in SEEDS)
    bad=[k for k in ('Act','Delta') if not gate(e,k,'OOD')]
    if small:verdict='on hold (case count)'
    elif bad:verdict='on hold (coordinate decoding or inactive '+','.join(bad)+')'
    elif slow:verdict='on hold (training speed)'
    elif (d>0).all() and delta>=.1*ref[0] and v[10]<=ref[10]+.01 and guardrail:
        verdict='candidate'
    elif ci[1]<.1*ref[0]:verdict='practical improvement rejected'
    else:verdict='on hold'
    text=(f"**{TASK[e]} · {verdict}**. OOD Gaussian Act → Delta goal MAE {ref[0]:.4f} → {v[0]:.4f}. "
          f"Improvement {delta:+.4f} ({delta/ref[0]:+.1%}), world-level 95% interval [{ci[0]:+.4f}, {ci[1]:+.4f}]. "
          f"Action MAE {ref[10]:.4f} → {v[10]:.4f}. By seed {', '.join(f'{x:+.4f}' for x in d)}. "
          f"{'Corridor accuracy' if e==81 else 'Hazard MAE'} {ref[7]:.4f} → {v[7]:.4f}.")
    return verdict,text

def audit_models():
    detail=['# Estimator training data and save points','',
            '1,500 and 2,000 updates are sample MAEs on the same success histories. The Coord model was reused from E125.','',
            '|Task|Seed|Representation|Estimator|ID 1500|ID 2000|OOD 1500|OOD 2000|','|'+'---|'*8]
    for e,s in itertools.product(TASK,SEEDS):
        base=json.loads(file(e,s,'Raw','Gaussian').with_suffix('.input.json').read_text())
        for v,h in models(e):
            meta=json.loads(file(e,s,v,h).with_suffix('.input.json').read_text())
            assert meta['targets']==width(e,v) and meta['sha256']==base['sha256']
            assert meta['shared_init']==base['shared_init']
            if v!='Coord':
                with np.load(file(e,s,v,'Norm').with_suffix('.npz')) as f:
                    assert f['protocol']==digest(PLAN) and f['sha']==base['sha256'] and np.min(f['scale'])>=.0000999
            for i in [500,1000,1500,2000]:
                fp=file(e,s,v,h,i)
                j=json.loads(fp.with_suffix('.json').read_text())
                assert j['protocol']==digest(previous.PLAN if v=='Coord' else PLAN) and j['sha']==digest(fp) and j['rows'][-1]['train/updates']==i
            vals=[cell(e,s,v,h,sp,phase=t)[1][0] for sp,t in itertools.product(SPLITS,(1500,1))]
            detail.append(f'|{TASK[e]}|{s}|{v}|{h}|{fmt(vals)}|')
    return detail

def verify_cpu():
    lines=['# CPU decoding contrast and secondary diagnostics','','Teacher actions decoded from the ground-truth code were paired two consecutive worlds at a time on the same queries. Δ MAE is the per-pair action difference error. These are post hoc descriptive statistics. They were not used for actual actions.','','|Task|Split|Representation|Seed|Goal MAE|Action MAE|Δ MAE|','|'+'---|'*7]
    rows=set()
    for row in (ROOT/'checks/E126-cpu.log').read_text().splitlines():
        if not row.startswith(('80 ','81 ')):continue
        e,s,sp,v,rec,limit,act,rel=row.split()
        e,s=int(e),int(s)
        assert (e,s,sp,v) not in rows
        rows.add((e,s,sp,v))
        for h in HEADS:
            a=read(e,s,v,h,sp)
            np.testing.assert_allclose([a['oracle'].mean(),a['true_mae'].mean()],[float(rec),float(act)],atol=1e-5)
            np.testing.assert_allclose(float(limit),anchor.cell(e,s,'Raw','Gaussian',sp)[1][0]*.25,atol=1e-5)
        lines.append(f'|{TASK[e]}|{sp}|{v}|{s}|'+fmt(list(map(float,[rec,act,rel])))+'|')
    assert rows==set(itertools.product(TASK,SEEDS,SPLITS,CASES))
    (D/'cpu.md').write_text('\n'.join(lines)+'\n')

def build():
    guard()
    results=[decision(e) for e in TASK]
    verdict=' · '.join(f'{TASK[e]} {v}' for e,(v,t) in zip(TASK,results))
    lines=['# E126 · What is estimated from the history when the VAE reconstruction target changes','',
           *[t+'\n' for _,t in results],
           'Evaluation 2026123124, 256 worlds each for ID/OOD per task, K20 H75, history kept between episodes. Training 42·43·44, encoders 1042·1043·1044. Frozen ASTEROIDFull is the primary analysis, DPTFull secondary. This is a diagnostic of history estimation at the end of the first success episode. Actions were not replaced. Only successful worlds are diagnosed, and HiddenRoute DPTFull seed 43 has no success. Intervals fix the training seeds and pair-resample only the evaluation worlds 3000 times.','',
           'Coord re-decodes the coordinate VAE of E125 with the common architecture. Var reconstructs the next position and success, and Event adds cost occurrence to that. Act reconstructs two absolute actions at the same observation, and Delta their difference. Joint is Event and Delta, and JointC adds coordinate reconstruction to that. For every representation, a separately trained measurement MLP of identical architecture decodes the 32 samples one by one. The auxiliary metric is HiddenRoute corridor accuracy or DarkPoint hazard position MAE. Masked Δ is the error increase when only the success reward is removed. Action is the MAE against the Teacher on 16 training observations, and there is no guarantee that the counterfactual queries are reachable states.','',
           '[Design](E126/registered.md) · [Ground-truth code decoding and KL](E126/codec.md) · [By seed](E126/seeds.md) · [5-episode follow-up](E126/followup.md) · [Paired differences](E126/paired.md) · [Training speed](E126/training.md) · [Baselines](E126/anchors.md) · [Action difference and CPU check](E126/cpu.md) · [Design review](../checks/E126-design.md)','']
    verify_cpu()
    anchors=['# E125 fixed baselines','','The original E125 decoding scheme was used. Coord and the E125 VAE have the same encoder and history model and differ only in the decoder. Each number is the goal MAE.','','|Task|Split|History|Estimator|Raw|Std|AE|VAE|Coord|','|'+'---|'*9]
    for e,sp,src,h in itertools.product(TASK,SPLITS,SOURCES,HEADS):
        rows=[anchor.mean(e,v,h,sp,src)[1][0] for v in ('Raw','Std','AE','VAE')]
        anchors.append(f'|{TASK[e]}|{sp}|{src}|{h}|'+fmt(rows+[mean(e,'Coord',h,sp,src)[1][0]])+'|')
    (D/'anchors.md').write_text('\n'.join(anchors)+'\n')
    seeds=['# Original and success-reward-masked results by training seed','',
           'Time point 0 is just before the first success transition, 1 is the end of the first success episode, 2 is 5 episodes later. The auxiliary metric is corridor accuracy or hazard MAE.','',
           '|Task|Split|History|Representation|Estimator|Seed|Time point|n|MAE|Masked|Δ|CRPS|Masked CRPS|SD|Mean-value error|Auxiliary|Masked auxiliary|Overall MAE|Action MAE|','|'+'---|'*19]
    code=['# Ground-truth reconstruction and learned code','',
          'The ground-truth encoder mean was reconstructed. It is computed over all worlds of the split, with 25% of the success-cohort goal error of the same-seed Raw Gaussian as the limit. The active dimension criterion is a standard deviation of μ above 0.1 on the training data.','',
          '|Task|Split|Representation|Seed|Dimensions|Active|Goal MAE|Limit|Auxiliary|Reconstruction|Action MAE|KL per dimension|','|'+'---|'*12]
    pairs=['# Paired sample error differences','',
           'Left − right; positive means the right side is better. 3000 paired resamples at the evaluation world level. Additional contrasts are not corrected for multiple testing.','',
           '|Task|Split|History|Method|Left|Right|42|43|44|Mean|Lower|Upper|','|'+'---|'*12]
    follow=['# Same cohort that can be followed for five episodes after success','',
            'Sample MAE and reward-masking Δ just before the first success, at the end of the first success episode, and 5 episodes later. Rewards of additional successes were also masked.','',
            '|Task|Split|History|Representation|Method|n|Just before|Just after|5 episodes later|Just-after Δ|5-episodes-later Δ|','|'+'---|'*11]
    for e,sp,v in itertools.product(TASK,SPLITS,CASES):
        for s,(err,aux) in zip(SEEDS,oracle(e,v,sp)):
            cutoff=.25*anchor.cell(e,s,'Raw','Gaussian',sp)[1][0]
            with np.load(file(e,s,v,'Norm').with_suffix('.npz')) as f:
                n_active=f['active'].sum()
                kl=', '.join(f'{x:.4f}' for x in f['kl'])
            code.append(f"|{TASK[e]}|{sp}|{v}|{s}|{width(e,v)}|{n_active}|{err:.4f}|{cutoff:.4f}|{aux:.4f}|{'pass' if err<=cutoff and n_active else 'on hold'}|{read(e,s,v,'Gaussian',sp)['true_mae'].mean():.4f}|{kl}|")
    for src,e,sp in itertools.product(reversed(SOURCES),TASK,SPLITS):
        lines.extend([f'## {TASK[e]} · {sp} · {src}','','|Representation|Estimator|n|MAE|Masked Δ|CRPS|Auxiliary|Action MAE|Ground-truth reconstruction MAE|MAE−same-cohort reconstruction|Reconstruction check|','|'+'---|'*10])
        for v,h in models(e):
            n,x=mean(e,v,h,sp,src)
            err=oracle(e,v,sp)[:,0].mean()
            matched=[]
            for s in SEEDS:
                a=read(e,s,v,h,sp)
                ix=a[src+'_index']
                if len(ix):matched.append(a['oracle'][ix].mean())
            extra=x[0]-np.mean(matched) if matched else np.nan
            ok='pass' if gate(e,v,sp) else 'on hold'
            lines.append(f"|{v}|{h}|{n}|{fmt([x[0],x[2],x[3],x[7],x[10],err,extra])}|{ok}|")
            prefix=f'|{TASK[e]}|{sp}|{src}|{v}|{h}|'
            for s,t in itertools.product(SEEDS,range(3)):
                count,row=cell(e,s,v,h,sp,src,t)
                seeds.append(prefix+f'{s}|{t}|{count}|{fmt(row)}|')
            late=[mean(e,v,h,sp,src,t,True) for t in range(3)]
            follow.append(prefix+late[0][0]+'|'+fmt([a[0] for n,a in late]+[a[2] for n,a in late[1:]])+'|')
        lines.append('')
        for h in HEADS:
            for a,b in [('Act','Delta'),('Var','Event'),('Delta','Joint'),('Joint','JointC')]+[('Coord',v) for v in CODECS]:
                ds,ci=pair(e,sp,h,a,b,src)
                pairs.append(f'|{TASK[e]}|{sp}|{src}|{h}|{a}|{b}|{fmt([*ds,np.nanmean(ds),*ci])}|')
    lines+=['In local icrl-bench, select config.experiment_id=E126, job_type=diagnostic, phase=1 and group by config.method. Check OOD/ASTEROIDFull/mae, mask_delta, crps and aux. 0 is just before success, 2 is 5 episodes later. For training, train/loss versus train/updates; for the encoder, train/reconstruction and train/kl. Action is action_mae. The original Coord training is E125.']
    for tag,body in [('seeds',seeds),('followup',follow),('paired',pairs),('codec',code),('training',audit_models())]:
        (D/(tag+'.md')).write_text('\n'.join(body)+'\n')
    paths=[path(e,s,v,h,sp) for e,s,v,h,sp in itertools.product(TASK,SEEDS,CASES,HEADS,SPLITS)]
    from decoder_summary import summary
    summary()
    entries=list(jobs())
    assert len(entries)==312 and len(set(paths))==252
    report('E126',lines,verdict,paths,lambda:entries)
    text=(D/'draft.md').read_text().replace('E126, train,','E126, diagnostic or train,')
    for m,_ in entries:
        text=text.replace(f"[{m['name']}]",f"[{m['name']} · {m['job_type']}]",1)
    (D/'draft.md').write_text(text)
if __name__=='__main__':build()
