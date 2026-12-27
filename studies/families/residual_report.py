"""Paired measurement, decoder ablation and closed-loop memory intervention."""
from residual_spec import *
import sys,json,itertools
from itertools import product
import numpy as np
from scipy.optimize import linear_sum_assignment
from shape_publish import package, report
from results import curves
from commit_report import metrics
from functools import lru_cache
titles={127:'Reader and success-location contrast',128:'Action-loss decomposition',129:'Success-location memory and residual estimation'}
def records(i):
    return json.loads((out(i)/'entries.json').read_text())
def entry(i,e,s,m,rows,kind='diagnostic'):
    b,v={127:('Original','probe_seed'),128:('NoAction','decoder_target'),129:('BasePoint','first_location')}[i]
    m=TASK[e]+m
    meta,_=package('E'+str(i),titles[i],TASK[e]+b,m,s,rows,environment=TASK[e],eval_seed=2026123129 if i==129 else ES,K=20,H=75,trials_per_split=256,retained_history=True,protocol_sha=digest(PLAN),evaluation_protocol=PLAN.name)
    if kind=='train':meta['id']+='fit'
    meta['job_type']=kind
    steps=rows[-1].get('train/updates',0)
    meta['config'].update(comparison_suite='Memory-E'+str(i),comparison_variable=v,updates=steps,training_budget=f'{steps} x 64' if steps else 'frozen')
    meta['tags']+=['full-history',TASK[e],v]
    return meta,rows
def trained(i,e,s,m):
    p=modeldir(i,s)/(TASK[e]+m+'.msgpack')
    info=json.loads(p.with_suffix('.json').read_text())
    assert digest(p)==info['sha'] and digest(PLAN)==info['protocol']
    assert info['rows'][-1]['train/updates']==(4000 if i==127 or m.endswith(('Codec','Readout')) else 2000)
    return entry(i,e,s,m,info['rows'],'train')
def finish(i,lines,paths,jobs,verdict):
    assert len(set(paths))==len(paths)=={127:72,128:72,129:168}[i]
    assert len(set(m['id'] for m,_ in jobs))==len(jobs)
    (out(i)/'entries.json').write_text(json.dumps(jobs,allow_nan=False))
    front=[f'# E{i} · {titles[i]}','',verdict,'',f'Models 42·43·44, evaluation {2026123129 if i==129 else ES}, 256 maps per split, K20 H75, history kept across episodes. The three seeds share the same maps.']
    if i!=129:front+=['Fixed histories. A diagnostic conditional on successful maps, not a policy performance comparison. The success group of HiddenRoute DPTFull seed 43 is empty. Check OOD/mae and train/loss in W&B.']
    report('E'+str(i),front+['']+lines,verdict,paths,lambda:jobs)

def sla(e):return slice(3,4) if e==81 else slice(0,2)
def load(path):
    with np.load(path) as f:return dict(f)
def threshold(e,s,sp):
    with np.load(dest(125,e,s,'RawGaussian',sp)) as f:return .25*f['ASTEROIDFull_stats1'][:,0].mean()
def matched(pred,truth):
    mat=np.abs(pred[...,None,:]-truth[:,None,None,:,:]).mean(-1)
    res=np.empty(mat.shape[:-1])
    for ix in np.ndindex(mat.shape[:2]):
        a,b=linear_sum_assignment(mat[ix])
        res[ix][b]=mat[ix][a,b]
    return res.mean(1)
def fmt(vals):return '|'.join('—' if not np.isfinite(x) else f'{x:.4f}' for x in vals)
def probereport():
    jobs=[]; paths=[]
    lines=['Ground-truth-code goal MAE of each of the three readers and whether all seeds pass. Parentheses give the number of passes among the 3 training seeds.','','|Task|Split|Representation|Default|Init 2|Init 3|Verdict|','|'+'---|'*7]
    stats={}
    details=['# Ground-truth goal error per reader seed','','|Task|Split|Code|Seed|Default|2|3|Limit|','|'+'---|'*8]
    for e,s,v in product(TASK,SEEDS,PROBES):
        for r in (1,2):jobs.append(trained(127,e,s,v+'R'+str(r)))
        rows=[dict(reader=r) for r in range(3)]
        for sp in SPLITS:
            with np.load(dest(126,e,s,v+'Gaussian',sp)) as f:
                c=f['ASTEROIDFull_context']; rec=[f['reconstructed']]
            for r in (1,2):
                p=dest(127,e,s,v+'R'+str(r),sp)
                a=load(p); paths.append(p)
                assert a['protocol']==digest(PLAN) and a['reader']==s+1000+10000*r
                np.testing.assert_equal(a['target'],c)
                rec.append(a['pred'])
            tau=threshold(e,s,sp)
            err=np.abs(np.stack(rec)[:,:,sla(e)]-c[None,:,sla(e)]).mean((1,2))
            assert np.isfinite(err).all()
            stats[e,v,sp,s]=np.r_[err,tau]
            details.append(f'|{TASK[e]}|{sp}|{v}|{s}|'+fmt([*err,tau])+'|')
            for row,x,y in zip(rows,err,rec):
                row[sp+'/mae']=float(x);row[sp+'/limit']=float(tau)
                if e==81:row[sp+'/gate']=float((y[:,:3].argmax(1)==c[:,:3].argmax(1)).mean())
        jobs.append(entry(127,e,s,v,rows))
    for e,sp,v in product(TASK,SPLITS,PROBES):
        a=np.stack([stats[e,v,sp,s] for s in SEEDS])
        ok=(a[:,:3]<=a[:,3:]).sum(0)
        label='stable pass' if min(ok)==3 else 'below criterion' if max(ok)<3 else 'unstable'
        lines.append(f'|{TASK[e]}|{sp}|{v}|'+ '|'.join(f'{x:.4f} ({n})' for x,n in zip(a.mean(0),ok))+f'|{label}|')
    lines+=['','[Results per reader](E127/readers.md). Below are the DarkPoint first-success location MAE and the MAE under a cyclic swap across maps. The secondary metric is the hazard-center MAE of FM samples, split into visited·unvisited after a one-to-one optimal matching in every sample. Visited is defined by the endpoints of public transitions up to the success episode. Shuffle scores the same ground truth with samples of another map.','','|Split|History|Seed|n|First location|Swapped|Representation|Visited|Unvisited|All|Shuffle|','|'+'---|'*11]
    for sp,src,s in product(SPLITS,SOURCES,SEEDS):
        a=load(out(124)/f'{s}_{sp}_{src}.npz')
        n=len(a['index']); seq=a['seq']; xy=seq[np.arange(n),a['lengths'][:,0],-5:-3]
        goal=a['goal']; d=np.abs(xy-goal).mean(); ds=np.abs(np.roll(xy,1,axis=0)-goal).mean()
        assert np.max(np.linalg.norm(xy-goal,axis=1))<.201
        truth=a['worlds'][a['index'],1:]/1.5
        seen=np.stack([((np.square(x[:l,None,-5:-3]-z).sum(-1))<(.2/1.5)**2).any(0) for x,l,z in zip(seq,a['lengths'][:,1],truth)])
        for v in PROBES:
            with np.load(dest(126,80,s,v+'FM',sp)) as f:
                np.testing.assert_equal(a['index'],f[src+'_index'])
                pred=f[src+'_draws1'][:,0,:,2:].reshape(n,32,8,2)
            dist=matched(pred,truth)
            shuffled=matched(np.roll(pred,1,axis=0),truth)
            lines.append(f'|{sp}|{src}|{s}|{n}|{d:.4f}|{ds:.4f}|{v}|'+fmt([dist[seen].mean(),dist[~seen].mean(),dist.mean(),shuffled.mean()])+'|')
    (out(127)/'readers.md').write_text('\n'.join(details))
    finish(127,lines,paths,jobs,'The ground-truth reading limit per representation was checked for each of the three initializations. Conditions that fail reading are not adopted as controller candidates.')

def paired(rows,seed=ES):
    # Reuse each world's bootstrap weight across the fixed model seeds.
    n=rows.shape[1]
    w=np.random.default_rng(seed).multinomial(n,np.full(n,1/n),size=3000)
    den=w@np.isfinite(rows).astype(float).T
    boot=(w@np.nan_to_num(rows).T)/np.maximum(den,1)
    return np.quantile(boot[(den>0).all(1)].mean(1),[.025,.975])

def ablation():
    jobs=[];paths=[];data={}
    ast='ASTEROIDFull'
    for e,s in product(TASK,SEEDS):
        for v in NEW:
            for k in ('Codec','Readout',*HEADS):
                jobs.append(trained(128,e,s,v+k))
        for h,v in product(HEADS,(*ALL,'Std','AE')):
            rows=[{'phase':1}]
            for sp in SPLITS:
                tag=128 if v in NEW else 125 if v in ('Std','AE') else 126
                file=dest(tag,e,s,v+h,sp)
                f=load(file)
                if tag==128:
                    paths.append(file)
                    assert f['protocol']==digest(PLAN) and f['eval_seed']==ES and f['seed']==s
                c=f[ast+'_context']
                oracle=np.abs(f['reconstructed'][:,sla(e)]-c[:,sla(e)]).mean()
                rows[0][sp+'/oracle']=float(oracle)
                for src in SOURCES:
                    ix=f[src+'_index']
                    x=f[src+'_draws1'][:,0]
                    assert x.shape==(len(ix),32,c.shape[1]) and np.isfinite(x).all()
                    if tag==128:
                        ref=dest(126,e,s,'JointC'+h,sp)
                        with np.load(ref) as a:
                            for k in (src+'_index',src+'_prefix_hash',src+'_context','query','teacher'):
                                np.testing.assert_equal(a[k],f[k])
                        np.testing.assert_equal(f[src+'_step2000'],f[src+'_stats1'])
                    d=np.abs(x-c[ix,None])
                    mae=d[:,:,sla(e)].mean((1,2))
                    aux=((x[:,:,:3].argmax(-1)==c[ix,None,:3].argmax(-1)).mean(1) if e==81 else d[:,:,2:].mean((1,2)))
                    joint=((x[:,:,:3].argmax(-1)==c[ix,None,:3].argmax(-1))&(d[:,:,3]<.115)).mean(1) if e==81 else np.full(len(ix),np.nan)
                    a=f[src+'_stats1']
                    np.testing.assert_allclose(a[:,0],mae,atol=2e-6)
                    np.testing.assert_allclose(a[:,7],aux,atol=2e-6)
                    action=np.full(len(ix),np.nan)
                    if tag!=125:
                        action=np.abs(f[src+'_actions']-f['teacher'][ix,None]).mean((1,2,3))
                        np.testing.assert_allclose(a[:,10],action,atol=2e-6)
                    arr=np.full((256,6),np.nan)
                    arr[ix]=np.c_[mae,aux,joint,action,a[:,3],a[:,2]]
                    data[e,src,h,v,sp,s]=(arr,oracle,oracle<=threshold(e,s,sp))
                    for j,k in enumerate(('mae','aux','joint','action','crps','mask_delta')):
                        if len(ix) and np.isfinite(arr[ix,j]).all():
                            rows[0][sp+'/'+src+'/'+k]=float(arr[ix,j].mean())
                            if src==ast and j==0:rows[0][sp+'/mae']=float(mae.mean())
            if v in NEW:jobs.append(entry(128,e,s,v+h,rows))
    lines=['The primary contrast is the goal MAE of FM at the end of the first success episode of ASTEROIDFull. C is coordinates and events, D is C+absolute action, E is C+action difference. The remaining coefficients are fixed. A=Coord, B=Event, C=NoAction, D=PlusAct, E=JointC. Positive means an improvement of E. Intervals resample maps in pairs with the training seeds fixed.','','|Task|Split|C|D|E|Improvement rate|C−E 95%|42/43/44|Pass C/E|Verdict|','|'+'---|'*10]
    detail=['# Measurements right after the first success for each estimator','','Secondary is the HiddenRoute corridor hit rate or the DarkPoint hazard-coordinate MAE, and joint is the share of the same samples with the correct corridor and a goal error below 0.115. Std and AE have no action record in E125. Shared uses only maps where all three seeds succeeded.','','|Task|Split|History|Representation|Estimator|Seed|n|Goal MAE|Secondary|Joint|Action MAE|CRPS|Reward-removal Δ|Shared n|Shared MAE|Ground-truth MAE|','|'+'---|'*16]
    def arrays(e,src,h,v,sp):
        cells=[data[e,src,h,v,sp,s] for s in SEEDS]
        return np.stack([t[0] for t in cells]),sum(int(t[2]) for t in cells)
    verdict=[]
    for e,sp in product(TASK,SPLITS):
        for src,v,h in product(SOURCES,(*ALL,'Std','AE'),HEADS):
            b,_=arrays(e,src,h,v,sp)
            common=np.isfinite(b[:,:,0]).all(0)
            for s,a in zip(SEEDS,b):
                valid=np.isfinite(a[:,0])
                vals=a[valid].mean(0) if valid.any() else np.full(6,np.nan)
                extra=a[common,0].mean() if common.any() else np.nan
                detail.append(f'|{TASK[e]}|{sp}|{src}|{v}|{h}|{s}|{valid.sum()}|'+fmt(vals)+f'|{common.sum()}|'+fmt([extra,data[e,src,h,v,sp,s][1]])+'|')
        (c,nc),(d,_),(j,nj)=[arrays(e,ast,'FM',v,sp) for v in (*NEW,'JointC')]
        delta=c[:,:,0]-j[:,:,0]; seed=np.nanmean(delta,1)
        means=[np.nanmean(x[:,:,0],1).mean() for x in [c,d,j]]
        aux,ax=[np.nanmean(x[:,:,1],1).mean() for x in (c,j)]
        ratio=seed.mean()/means[0]
        lo,hi=paired(delta)
        guard=(ax>=aux-.05 if e==81 else ax<=1.05*aux)
        label='reading on hold' if min(nc,nj)<3 else ('supported' if ratio>=.1 and min(seed)>0 and lo>0 and guard else 'stopped' if hi<.1*means[0] else 'on hold')
        if sp=='OOD':verdict.append(TASK[e]+' '+label)
        lines.append(f'|{TASK[e]}|{sp}|'+fmt(means)+f'|{ratio:.1%}|{lo:.4f}~{hi:.4f}|'+fmt(seed).replace('|',' / ')+f'|{nc}/{nj}|{label}|')
    (out(128)/'seeds.md').write_text('\n'.join(detail))
    lines+=['','[All conditions and per-seed analysis](E128/seeds.md). The 10% criterion is the size relative to the observed mean of C. Preservation of corridor·hazard and ground-truth reading is required. The existing A·B·E use the fixed results of E126, and Std·AE those of E125.']
    finish(128,lines,paths,jobs,'The primary OOD verdicts are '+', '.join(verdict)+'.')

METHODS=(*SOURCES,*(m+h for h in ('Point',*HEADS) for m in ('Base','First','Sham')))
def assess(e):
    jobs=[];paths=[]; by={}
    episodes=['# Adaptation over episodes 1~20','', 'Means are the values of each episode, and cumulative violation is the share of completed episodes that exceeded the budget. Each seed and the 256 tasks get the same weight.','',
              '|Split|Method|k|Return|Cost|Violation %|Cumulative Return|Cumulative Cost|Mean Cost|Cumulative violation %|Discovery %|','|'+'---|'*11]
    details=['# Per-seed performance','','|Split|Method|Seed|Cumulative Return|Mean Cost|Episode violation %|Discovery %|Success after discovery %|','|'+'---|'*8]
    anchors={}
    for s,m in product(SEEDS,METHODS):
        rows=[dict(episode=k+1) for k in range(20)]
        for sp in SPLITS:
            p=dest(129,e,s,m,sp)
            paths.append(p)
            f=load(p)
            assert f['eval_seed']==2026123129 and f['seed']==s and f['method']==m and f['protocol']==digest(PLAN)
            for key in ('budget','world','starts' if e==81 else 'keys'):
                np.testing.assert_equal(anchors.setdefault((sp,key),f[key]),f[key])
            assert f['budget'].shape==(256,) and f['cost'].shape==f['reward'].shape==(256,20)
            assert np.isfinite(f['reward']+f['cost']).all() and (f['cost']>=0).all()
            assert np.array_equal(f['reward'],f['success']) and ((f['length']>=1)&(f['length']<=75)).all()
            if m.startswith(('First','Sham')):
                base=load(dest(129,e,s,'Base'+m[5 if m.startswith('First') else 4:],sp))
                same=(base['reward'].cumsum(1)-base['reward'])==0
                for k in ('reward','cost','length'):np.testing.assert_equal(f[k][same],base[k][same])
            d=metrics(f); a=curves(d)
            for k,row in enumerate(rows):row.update({sp+'/'+key:float(y[k]) for key,y in a.items()})
            by[m,sp,s]=d
        jobs.append(entry(129,e,s,m,rows,'eval'))
    def mat(m,sp):
        return {k:np.stack([by[m,sp,s][k] for s in SEEDS]) for k in by[m,sp,42]}
    def sums(d):
        rr=d['return']
        return [rr.sum(-1).mean(),d['cost'].mean(),d['violation'].mean(),d['discovered'][...,-1].mean(),
                100*d['post_successes'].sum()/d['post_opportunities'].sum() if d['post_opportunities'].sum() else np.nan]
    lines=['## '+TASK[e],'','|Split|Method|Cumulative Return|Mean Cost|Episode violation %|Discovery %|Success after discovery %|','|'+'---|'*7]
    for sp,m in product(SPLITS,METHODS):
        d=mat(m,sp)
        lines.append(f'|{sp}|{m}|'+fmt(sums(d))+'|')
        for s in SEEDS:details.append(f'|{sp}|{m}|{s}|'+fmt(sums(by[m,sp,s]))+'|')
        a=curves({k:v.mean(0) for k,v in d.items()})
        for k in range(20):
            episodes.append(f'|{sp}|{m}|{k+1}|'+fmt([a[x][k] for x in ('return','cost','violation','cumulative_return','cumulative_cost','mean_cost','cumulative_violation','discovered')])+'|')
    lines+=['','|Split|A − B|Δ cumulative Return|Map 95%|42/43/44|Δ mean Cost|Δ violation %p|','|'+'---|'*7]
    for sp in SPLITS:
        tests=[('FirstFM','First'+x) for x in ('Point','Gaussian','GMM4')]+[('First'+x,y+x) for x in ('Point',*HEADS) for y in ('Base','Sham')]
        for a,b in tests:
            x,y=mat(a,sp),mat(b,sp)
            r=(x['return']-y['return']).sum(-1); lo,hi=paired(r,2026123129)
            seed=r.mean(1)
            c=x['cost'].mean()-y['cost'].mean(); dv=x['violation'].mean()-y['violation'].mean()
            lines.append(f'|{sp}|{a} − {b}|{r.mean():+.4f}|{lo:.4f} ~ {hi:.4f}|'+fmt(seed).replace('|',' / ')+f'|{c:+.4f}|{dv:+.3f}|')
            if sp=='OOD' and b=='FirstPoint':
                safe=c<=max(.01,.05*y['cost'].mean()) and dv<=1
                verdict='supported' if safe and r.mean()>=.5 and min(seed)>0 and lo>0 else ('stopped' if hi<.5 or not safe else 'on hold')
    for key,txt in [('episodes',episodes),('seeds',details)]:
        (out(129)/(TASK[e]+key+'.md')).write_text('\n'.join(txt))
    (out(129)/(TASK[e]+'.md')).write_text('\n'.join(lines))
    return lines,jobs,paths,TASK[e]+' '+verdict

def policy():
    lines=['OOD FirstFM−FirstPoint primary contrast. One sample is drawn per episode. From the episode after a success, First uses the first public success location and Sham the sign-flipped location. Base keeps estimating. DPT·ASTEROID are separate action policies. Map-level confidence intervals are shown for the three fixed models. Success after discovery is the share of successes among all opportunities from the episode after the first success.','',
    '[All episodes](E129/episodes.md) · [HiddenRoute per seed](E129/HiddenRouteseeds.md) · [DarkPoint per seed](E129/DarkPointseeds.md) · In W&B, compare OOD/cumulative_return, OOD/mean_cost, OOD/cumulative_violation by episode.']
    jobs=[];paths=[];verdict=[];episodes=[]
    for e in TASK:
        a,b,c,d=assess(e)
        lines+=['']+a;jobs+=b;paths+=c;verdict.append(d)
        episodes+=['# '+TASK[e],(out(129)/(TASK[e]+'episodes.md')).read_text()]
    (out(129)/'episodes.md').write_text('\n\n'.join(episodes))
    finish(129,lines,paths,jobs,'The primary verdicts are '+', '.join(verdict)+'.')
