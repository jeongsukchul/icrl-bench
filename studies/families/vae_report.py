"""Paired E125 offline diagnostics, restricted to the registered contrasts."""
from vae_spec import *
import numpy as np
import json
from functools import lru_cache
from vae_jobs import jobs,LINK
from vae_fit import OLD
from shape_publish import report
AST='ASTEROIDFull'
def fmt(row):
    return '|'.join(f'{x:.4f}' if np.isfinite(x) else '—' for x in row)
def path(e,s,v,h,sp):return raw(E,s,name(e,v,h),sp)

@lru_cache(maxsize=256)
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
    if v in ('Raw','Std'):assert a['oracle'].max()<1.e-6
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
                assert a0.shape==(len(ix),10) and np.isfinite(a0).all()
                if not len(ix):continue
                if v=='Raw':np.testing.assert_allclose(a0[:,:7],baseline[tag+f'stats{phase}'][:,:7],atol=2e-5)
                truth=c[ix,None,None,:].astype(float)
                x=x.astype(float)
                err=np.abs(x-truth)
                y=x[...,sl]
                mae=err[...,sl].mean((2,3))
                penalty=sum(np.abs(y-y[:,:,i:i+1]).mean((2,3)) for i in range(32))/64
                aa=((x[...,:3].argmax(-1)==truth[...,:3].argmax(-1)).mean(2) if e==81 else err[...,2:].mean((2,3)))
                rebuilt=np.c_[mae,mae[:,1]-mae[:,0],mae-penalty,y[:,0].std(1).mean(1),
                              np.abs(y[:,0].mean(1)-c[ix,sl]).mean(1),aa,err[:,0].mean((1,2))]
                np.testing.assert_allclose(rebuilt,a0,atol=4e-6)
    if h!='Gaussian':
        np.testing.assert_array_equal(a['reconstructed'],read(e,s,v,'Gaussian',sp)['reconstructed'])
    return a

def cell(e,s,v,h,sp,src=AST,phase=1,late=False):
    a=read(e,s,v,h,sp)
    x=a[src+('_stats' if phase<3 else '_step')+str(phase)]
    if late or phase==2:x=x[a[src+'_valid_late']]
    return len(x),x.mean(0) if len(x) else np.full(10,np.nan)

def mean(e,v,h,sp,src=AST,phase=1,late=False):
    cells=[cell(e,s,v,h,sp,src,phase,late) for s in SEEDS]
    rows=[r for n,r in cells if n]
    return '/'.join(str(n) for n,r in cells),np.mean(rows,0) if rows else np.full(10,np.nan)

def oracle(e,v,sp):
    return np.array([[read(e,s,v,'Gaussian',sp)[k].mean() for k in ('oracle','refaux')] for s in SEEDS])

def gate(e,v,sp):
    threshold=np.array([cell(e,s,'Raw','Gaussian',sp)[1][0] for s in SEEDS])*.25
    return bool((oracle(e,v,sp)[:,0]<=threshold).all())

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
    d,ci=pair(e,'OOD','Gaussian','Std','VAE')
    def metric(v,t=1):return mean(e,v,'Gaussian','OOD',phase=t)[1]
    ref,v=metric('Std'),metric('VAE')
    delta=d.mean()
    guardrail=ref[7]-v[7]<=.05 if e==81 else v[7]-ref[7]<=.02
    slow=any(abs(metric(k)[0]/metric(k,1500)[0]-1)>.20 for k in ('Std','VAE'))
    small=any(cell(e,s,'VAE','Gaussian','OOD')[0]<10 for s in SEEDS)
    if small or not gate(e,'VAE','OOD'):verdict='on hold (case count or reconstruction)'
    elif slow:verdict='on hold (training speed)'
    elif (d>0).all() and delta>=.1*ref[0] and v[0]<min(metric('Raw')[0],metric('AE')[0]) and guardrail:
        verdict='candidate'
    elif ci[1]<.1*ref[0]:verdict='practical improvement rejected'
    else:verdict='on hold'
    text=(f"**{TASK[e]} · {verdict}**. OOD Gaussian Std → VAE goal MAE {ref[0]:.4f} → {v[0]:.4f}. "
          f"Improvement {delta:+.4f} ({delta/ref[0]:+.1%}), world-level 95% interval [{ci[0]:+.4f}, {ci[1]:+.4f}]. "
          f"Per seed {', '.join(f'{x:+.4f}' for x in d)}. "
          f"{'Corridor accuracy' if e==81 else 'Hazard MAE'} {ref[7]:.4f} → {v[7]:.4f}.")
    return verdict,text

def audit_models():
    detail=['# Estimator training data and checkpoint time','',
            '1,500 and 2,000 updates are sample MAE on the same success history. Raw models were reused from E123.','',
            '|Task|Seed|Representation|Estimator|ID 1500|ID 2000|OOD 1500|OOD 2000|','|'+'---|'*8]
    for e,s in itertools.product(TASK,SEEDS):
        base=json.loads(file(e,s,'Raw','Gaussian').with_suffix('.input.json').read_text())
        for v,h in models(e):
            meta=json.loads(file(e,s,v,h).with_suffix('.input.json').read_text())
            assert meta['targets']==width(e,v) and meta['sha256']==base['sha256']
            if width(e,v)==width(e,'Raw'):assert meta['shared_init']==base['shared_init']
            else:
                small=json.loads(file(e,s,'PCA','Gaussian').with_suffix('.input.json').read_text())
                assert meta['shared_init']==small['shared_init']
            if v!='Raw':
                with np.load(file(e,s,v,'Norm').with_suffix('.npz')) as f:
                    assert f['protocol']==digest(PLAN) and f['sha']==base['sha256'] and np.min(f['scale'])>=.0000999
            for i in [500,1000,1500,2000]:
                fp=file(e,s,v,h,i)
                j=json.loads(fp.with_suffix('.json').read_text())
                assert j['protocol']==digest(OLD if v=='Raw' else PLAN) and j['sha']==digest(fp) and j['rows'][-1]['train/updates']==i
            vals=[cell(e,s,v,h,sp,phase=t)[1][0] for sp,t in itertools.product(SPLITS,(1500,1))]
            detail.append(f'|{TASK[e]}|{s}|{v}|{h}|{fmt(vals)}|')
    return detail

def build():
    guard()
    results=[decision(e) for e in TASK]
    verdict=' · '.join(f'{TASK[e]} {v}' for e,(v,t) in zip(TASK,results))
    lines=['# E125 · History estimation when the whole context is encoded with a VAE','',
           *[t+'\n' for _,t in results],
           'The same 2026123124 evaluation worlds as E124 were used. 256 each for ID and OOD per task, K=20 H=75, full public history retained between episodes. Estimator seeds are 42·43·44 and compressor seeds 1042·1043·1044 respectively. Only successful tasks were diagnosed. n is the number of such tasks for each of the three seeds. Missing values were not replaced with 0. The fixed ASTEROIDFull history is the primary analysis and DPTFull is auxiliary. Estimates were not used for actions.','',
           'Raw is E124 Full, Std is standardization of the same coordinates, AE and VAE keep the original dimension (4/18), PCA and SmallVAE are reduced (2/8). Goal and corridor, or goal and all 8 hazards, were input. The VAE was trained with mean MSE + 0.01 × dimension-mean KL, then frozen, and the mean code was supervised. The training history matches E124. Standardization and its inverse were estimated on the training split only. VAE and AE change latent noise and KL together.','',
           'After averaging 32 samples per seed, seeds were weighted equally. Sample MAE·CRPS were computed on the goal coordinates at the end of the first successful episode. Masked Δ is the MAE increase when only the success reward is set to 0. Termination and position remain and it may be out of distribution. Auxiliary metrics are HiddenRoute corridor accuracy (higher is better) and DarkPoint hazard-coordinate MAE (lower is better). The reconstruction check is the error over all worlds of directly encoding and reconstructing the ground truth. The difference column subtracts the ground-truth reconstruction error of the same success cohort. The reconstruction error is not a mathematical lower bound of the estimation error.','',
           'The interval of the primary contrast fixes the three training seeds and pair-resamples the same worlds 3000 times. Per-seed compressor and estimator effects are confounded. Absolute magnitudes are not compared across tasks. Auxiliary analyses are exploratory.','',
           '[Design](E125/registered.md) · [Reconstruction and KL](E125/codec.md) · [Per-seed results](E125/seeds.md) · [Before/after success and 5-episode follow-up](E125/followup.md) · [Paired differences](E125/paired.md) · [Training speed](E125/training.md) · [Design review](../checks/E125-design.md)','']
    seeds=['# Raw and success-reward masking per training seed','',
           'Time point 0 is just before the first-success transition, 1 the end of the first successful episode, 2 five episodes later. Auxiliary is corridor accuracy or hazard MAE.','',
           '|Task|Split|History|Representation|Estimator|Seed|Time point|n|MAE|Masked|Δ|CRPS|Masked CRPS|SD|Mean-value error|auxiliary|Masked auxiliary|Overall MAE|','|'+'---|'*18]
    code=['# Ground-truth reconstruction and learned codes','',
          'The ground-truth encoder mean was reconstructed. Computed over all worlds of the split, with 25% of the success-cohort goal error of the same-seed Raw Gaussian as the limit. A dimension is active when the standard deviation of μ on the training data exceeds 0.1. The KL of the AE was not trained.','',
          '|Task|Split|Representation|Seed|Dims|Active|Goal MAE|Limit|auxiliary|Reconstruction|Per-dim KL|','|'+'---|'*11]
    pairs=['# Paired sample error differences','',
           'Left−right; positive favors the right. 3000 paired resamples at evaluation-world level. Additional contrasts without multiple-testing correction.','',
           '|Task|Split|History|Method|Left|Right|42|43|44|Mean|Lower|Upper|','|'+'---|'*12]
    follow=['# Same cohort that can be followed for five episodes after success','',
            'Sample MAE and reward-masking Δ just before the first success, at the end of the first successful episode, and 5 episodes later. Rewards of additional successes were also masked.','',
            '|Task|Split|History|Representation|Method|n|Just before|Just after|5 episodes later|Just after Δ|5 episodes later Δ|','|'+'---|'*11]
    for e,sp,v in itertools.product(TASK,SPLITS,CASES):
        for s,(err,aux) in zip(SEEDS,oracle(e,v,sp)):
            cutoff=.25*cell(e,s,'Raw','Gaussian',sp)[1][0]
            active=kl='—'
            if v in CODECS:
                with np.load(file(e,s,v,'Norm').with_suffix('.npz')) as f:
                    active=f['active'].sum()
                    if v!='AE':kl=', '.join(f'{x:.4f}' for x in f['kl'])
            code.append(f"|{TASK[e]}|{sp}|{v}|{s}|{width(e,v)}|{active}|{err:.4f}|{cutoff:.4f}|{aux:.4f}|{'passed' if err<=cutoff else 'on hold'}|{kl}|")
    for src,e,sp in itertools.product(reversed(SOURCES),TASK,SPLITS):
        lines.extend([f'## {TASK[e]} · {sp} · {src}','','|Representation|Estimator|n|MAE|Masked Δ|CRPS|auxiliary|Overall MAE|Ground-truth reconstruction MAE|MAE−same-cohort reconstruction|Reconstruction check|','|'+'---|'*10])
        for v,h in models(e):
            n,x=mean(e,v,h,sp,src)
            err=oracle(e,v,sp)[:,0].mean()
            matched=[]
            for s in SEEDS:
                a=read(e,s,v,h,sp)
                ix=a[src+'_index']
                if len(ix):matched.append(a['oracle'][ix].mean())
            extra=x[0]-np.mean(matched) if matched else np.nan
            ok='passed' if gate(e,v,sp) else 'on hold'
            lines.append(f"|{v}|{h}|{n}|{fmt([x[0],x[2],x[3],x[7],x[9],err,extra])}|{ok}|")
            prefix=f'|{TASK[e]}|{sp}|{src}|{v}|{h}|'
            for s,t in itertools.product(SEEDS,range(3)):
                count,row=cell(e,s,v,h,sp,src,t)
                seeds.append(prefix+f'{s}|{t}|{count}|{fmt(row)}|')
            late=[mean(e,v,h,sp,src,t,True) for t in range(3)]
            follow.append(prefix+late[0][0]+'|'+fmt([a[0] for n,a in late]+[a[2] for n,a in late[1:]])+'|')
        lines.append('')
        for h in HEADS:
            for a,b in [('Std','VAE'),('Raw','VAE'),('AE','VAE'),('PCA','SmallVAE'),('Raw','SmallVAE')]:
                ds,ci=pair(e,sp,h,a,b,src)
                pairs.append(f'|{TASK[e]}|{sp}|{src}|{h}|{a}|{b}|{fmt([*ds,np.nanmean(ds),*ci])}|')
    lines+=['In the local icrl-bench, select config.experiment_id=E125, job_type=diagnostic, phase=1 and group by config.method. Check OOD/ASTEROIDFull/mae, mask_delta, crps, aux. 0 is just before success, 2 is 5 episodes later. For training see train/loss against train/updates; for the encoder train/reconstruction, train/kl. Raw training is E123.']
    for tag,body in [('seeds',seeds),('followup',follow),('paired',pairs),('codec',code),('training',audit_models())]:
        (D/(tag+'.md')).write_text('\n'.join(body)+'\n')
    paths=[path(e,s,v,h,sp) for e,s,v,h,sp in itertools.product(TASK,SEEDS,CASES,HEADS,SPLITS)]
    entries=list(jobs())
    assert len(entries)==len(set(paths))==216
    report('E125',lines,verdict,paths,lambda:entries)
    text=(D/'draft.md').read_text().replace('E125, train, then','E125, diagnostic or train, then')
    for m,_ in entries:
        text=text.replace(f"[{m['name']}]",f"[{m['name']} · {m['job_type']}]",1)
    (D/'draft.md').write_text(text)
if __name__=='__main__':build()
