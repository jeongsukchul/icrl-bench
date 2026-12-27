"""Paired E164 fork analysis. Rule clusters and seed clusters are crossed."""
import json
from itertools import combinations
from fork164_spec import *
from shape_publish import report,package
from event_report import table,row
rng=np.random.default_rng(2026125164)
sw=rng.multinomial(3,[1/3]*3,8000)/3
mw=rng.multinomial(N,[1/N]*N,8000)/N
weights=(sw[:,:,None]*mw[:,None,:]).reshape(8000,-1)

def stat(a,b=None):
    if b is None:b=np.ones_like(a)
    assert a.shape==b.shape==(3,N)
    q=(weights@a.ravel())/(weights@b.ravel())
    low,high=np.quantile(q,[.0125,.9875])
    seed=a.sum(1)/b.sum(1)
    return a.sum()/b.sum(),low,high,seed

def show(v):
    a,l,h,s=v
    return f'{a:.5f}',f'[{l:.5f}, {h:.5f}]',' · '.join(f'{i:.5f}' for i in s)

def verdict(v,cut,null):
    a,l,h,s=v
    return 'support candidate' if a>=cut and l>null and min(s)>null else 'practical-advantage expansion stopped' if h<cut else 'on hold'

def order(r,score,pairs,mask):
    a,b=np.array(pairs).T
    d=r[...,a]-r[...,b]
    side=np.sign(score[...,b]-score[...,a])
    diff=(abs(d)>1.e-6)&mask[...,None]
    correct=.5*(1+np.sign(d)*side)*diff
    return stat(correct.sum((2,3)),diff.sum((2,3))),diff.sum(),1-diff.sum()/(mask.sum()*len(pairs))

def measure(x):
    res=x['reward'].astype('d')
    return res.mean(-1),(res>0).mean(-1)

def collect(sp,paths):
    saved={m:[] for m in METHODS}
    prev=[]
    place=[]
    match=[]
    for s in SEEDS:
        guard(s)
        a=anchor(s,sp)
        if s==42:base=a
        for col in ('keys','world'):np.testing.assert_array_equal(a[col],base[col])
        prev.append(a['success'].cumsum(1)-a['success'].astype(int))
        for m in METHODS:
            path=raw(164,s,m,sp)
            assert digest(path)==path.with_suffix('.sha').read_text()
            paths.append(path)
            with np.load(path) as f:v=dict(f)
            assert v['method']==m and v['seed']==s and v['split']==sp and v['protocol']==digest(PLAN)
            assert v['eval_seed']==ES
            for col in ('keys','world'):np.testing.assert_array_equal(a[col],v[col])
            assert v['reward'].shape==v['length'].shape==(N,K,R)
            np.testing.assert_allclose(v['reward'],np.where(v['reward']>0,1-.9*v['length']/H,0),atol=1.e-6)
            if m in DIRECT:
                with np.load(raw(163,s,m,sp)) as original:
                    for key in ('length','reward'):np.testing.assert_allclose(v[key][:,0,0],original[key][:,0],atol=1.e-6)
            else:
                assert np.all(v['sum_nll']>=v['max_nll']-1e-5) and np.all(v['sum_nll'][:,0]==0)
                if m=='Selected':
                    for name in ('length','reward','action'):np.testing.assert_allclose(v[name][...,0],a[name],atol=1.e-6)
                    np.testing.assert_array_equal(v['z'],a['z'])
                    for i,name in [(2,'max_nll'),(3,'sum_nll')]:
                        prior=np.take_along_axis(a['scores'][:,:,i],a['ix'][:,:,3:4],-1)[...,0]
                        np.testing.assert_allclose(v[name],prior,rtol=1.e-4,atol=.0001)
            saved[m].append(v)
        placebo=D/f'placebo-{s}-{sp}.npz'
        assert digest(placebo)==placebo.with_suffix('.sha').read_text()
        with np.load(placebo) as f:
            place.append(f['total'])
            match.append(f['idx']!=np.arange(N))
    assert len(np.unique(base['world']))==N
    stacked={m:{k:np.stack([v[k] for v in seq]) for k in seq[0]} for m,seq in saved.items()}
    return stacked,np.stack(prev),np.stack(place),np.stack(match)

def build():
    paths=[];jobs=[];dec=[]
    rows={(m,s):[{} for k in range(K)] for m in METHODS for s in SEEDS}
    perf=table('Split|Code·policy|Fork Return sum|Success rate %|Mean cumulative NLL|Mean max single NLL|42 · 43 · 44 fork sum')
    paired=table('Split|Difference|Fork-sum difference|97.5% interval|42 · 43 · 44')
    rank=table('Split|Comparison|Cumulative agreement rate|97.5% interval|42 · 43 · 44|Max agreement rate|Valid pairs|Reward tie %')
    pref=table('Split|Front candidate vs back candidate|Front NLL lower %|Front reward higher %|Back reward higher %|Score tie %|Code match %')
    origin=table('Split|Rule|Agreement rate|97.5% interval|42 · 43 · 44')
    aux=table('Split|Ranked candidates|Scoring|Agreement rate|97.5% interval|42 · 43 · 44')
    top=table('Split|Candidate set|Episodes 2~20 uniform choice sum|Lowest cumulative NLL choice sum|Lowest max NLL choice sum|Post-hoc best reward choice sum')
    episodes=['# E164 results of forking only the next episode from a common history','','The baseline history is E163 FMN64SumNLL, K20 H243, training 42·43·44, evaluation 2026123163, 256 rules per split, 4 action random draws per fork. The fork sum is the sum of the conditional rewards of each episode and differs from an autonomous adaptation curve. Cost and budget are not defined.']
    for sp in SPLITS:
        data,prev,alt,same=collect(sp,paths)
        returns={}
        for m,v in data.items():
            r,hit=measure(v)
            returns[m]=r.sum(-1)
            sums=returns[m].mean(1)
            nll=[v[n][:,:,1:].mean() for n in ('sum_nll','max_nll')] if m in CODES else ['—','—']
            perf.append(row(sp,m,sums.mean(),hit.mean()*100,*nll,' · '.join(f'{t:.4f}' for t in sums)))
            episodes+=['',f'## {sp} {m}','']+table('Seed|k|Return|Fork sum|Success rate %|Mean success rate up to k %|Cumulative NLL|Max NLL|Cost|Violation rate')
            for i,s in enumerate((*SEEDS,'All')):
                ix=slice(None) if i==3 else slice(i,i+1)
                a=r[ix].mean((0,1));h=hit[ix].mean((0,1))
                for k in range(K):
                    z={name:float(v[name][ix,:,k].mean()) for name in ('sum_nll','max_nll','success_nll') if m in CODES}
                    episodes.append(row(s,k+1,a[k],a[:k+1].sum(),h[k]*100,h[:k+1].mean()*100,z.get('sum_nll','—'),z.get('max_nll','—'),'—','—'))
                    if i<3:
                        metrics=dict(episode=k+1,**{'return':a[k]},fork_sum=a[:k+1].sum(),success=h[k],mean_success=h[:k+1].mean(),**z)
                        rows[m,s][k].update({sp+'/'+name:float(u) for name,u in metrics.items()})
        for u,v in [('Project','FM'),('Project','Wrong'),('Truth','Wrong'),('Truth','Project'),('Selected','FM'),('SelectedProject','Selected'),('SelectedProject','Wrong')]+[(m,b) for b in DIRECT for m in CODES]:
            val=stat(returns[u]-returns[v])
            paired.append(row(sp,u+' − '+v,*show(val)))
            if sp=='OOD' and (u,v)==('Project','FM'):B=val

        r=np.stack([measure(data[m])[0] for m in CODES],-1)
        def arr(name):return np.stack([data[m][name] for m in CODES],-1)
        total,peak,success=map(arr,('sum_nll','max_nll','success_nll'))
        mask=np.broadcast_to(np.arange(K)>0,prev.shape)
        six=list(combinations(range(4),2));three=list(combinations(range(1,4),2))
        for name,pairs,sel in [('four codes',six,mask),('answer excluded',three,mask),('before success',six,mask&(prev==0)),('after success',six,mask&(prev>0))]+[(CODES[i]+' vs '+CODES[j],[(i,j)],mask) for i,j in six+[(4,5),(2,4)]]:
            val,num,ties=order(r,total,pairs,sel)
            rank.append(row(sp,name,*show(val),order(r,peak,pairs,sel)[0][0],num,ties*100))
            if sp=='OOD' and name=='four codes':A=val
            if len(pairs)==1:
                i,j=pairs[0]
                dr=(r[...,i]-r[...,j])[mask];dn=(total[...,i]-total[...,j])[mask]
                same_z=(data[CODES[i]]['z']==data[CODES[j]]['z']).all(-1)[mask]
                pref.append(row(sp,name,*[v.mean()*100 for v in (dn<0,dr>1e-6,dr< -1e-6,dn==0,same_z)]))
        actual=list(combinations((0,1,3),2))
        origin.append(row(sp,'Cumulative NLL on the 3 Teacher codes only',*show(order(r,total,actual,mask)[0])))
        dummy=np.broadcast_to(np.array([0,0,1,0,1,0]),total.shape)
        origin.append(row(sp,'Only the raw FM sample last, the rest tied',*show(order(r,dummy,six,mask)[0])))
        origin.append(row(sp,'Cumulative NLL on the 3 pairs against the new FM only',*show(order(r,total,[(0,2),(1,2),(2,3)],mask)[0])))
        for title,pairs,ix in [('four codes',six,slice(0,4)),('answer excluded',three,slice(1,4))]:
            for condition,score,sel in [('success NLL',success,mask),('view-change NLL',total-success,mask),('duplicate goal, actual history',total,mask&same[...,None]),('duplicate goal, swapped history',alt,mask&same[...,None])]:
                aux.append(row(sp,title,condition,*show(order(r,score,pairs,sel)[0])))
            v=r[:,:,1:,ix]
            def choose(score):
                sc=score[:,:,1:,ix]
                best=sc==sc.min(-1,keepdims=True)
                return ((v*best).sum(-1)/best.sum(-1)).sum(-1).mean()
            top.append(row(sp,title,v.mean(-1).sum(-1).mean(),choose(total),choose(peak),v.max(-1).sum(-1).mean()))
    for label,value,threshold,null in [('A cumulative NLL and next-reward ranking',A,.55,.5),('B Project − FM',B,.20,0)]:
        a,ci,seed=show(value)
        dec.append(f'{label} {a} {ci} · {seed} · {verdict(value,threshold,null)}')
    (D/'episodes.md').write_text('\n'.join(episodes)+'\n')
    for (m,s),history in rows.items():
        meta,_=package('E164','XLand matched histories','FM',m,s,history,environment='XLand',eval_seed=ES,K=K,H=H,trials_per_split=N,retained_history=True,protocol_sha=digest(PLAN),evaluation_protocol=PLAN.name,required_baselines=list(DIRECT))
        meta['config'].update(comparison_suite='XLand-Fork-E164',comparison_variable='code_source',training_budget='frozen',repeats=R,proposal_seed=NEW,anchor='E163 FMN64SumNLL')
        meta['job_type']='eval'
        if s==44 and m in CODES: meta['config']['attempt']=3
        meta['tags']+=['frozen','paired','matched-history','code_source']
        jobs.append((meta,history))
    (D/'entries.json').write_text(json.dumps(jobs,allow_nan=False))
    lines=['# E164 XLand-MiniGrid · Event-likelihood ranking and next-episode reward on the same history','',
           *['- OOD '+v for v in dec],'',
           'Training 42·43·44, evaluation 2026123163, new proposals 2026123164. 256 rules each for ID/OOD. K20 H243, full history of previous episodes kept. At each episode start, a single episode was forked from the E163 FMN64SumNLL history with the same initial layout and 4 common action random draws. Afterwards only the original rollout remains in the baseline history. The sum of the expected reward of each fork differs from the autonomous 20-episode cumulative Return of an independent policy. With no cost or budget, Cost and violation rate are not defined.',
           '', '[Episodes 1~20 · overall and per seed](E164/episodes.md) · [Auxiliary control design](E164/placebo-plan.md) · [Design review](../checks/E164-design.md)','',
           'Truth is the Teacher code of the actual rule. Wrong is a random one of the training tasks with the same 5 public goal tokens and a different hidden rule. FM is one Euler16 sample newly generated from E140 Whole. Project replaces this sample with the L2-nearest value among the training Teacher codes of the same public goal. Selected is the existing E163 FM sample with the lowest cumulative NLL (one of 64), and SelectedProject is its projection. The 6 kinds of codes share the frozen E94 Adapt controller. DPTFull and ASTEROIDFull are E82 direct policies and use their own history within the fork.',
           '', '## Fork performance and scores','',*perf,'',
           'NLL is the prediction error of the E163 event network on past successes and on view changes at unrewarded manipulations. Smaller means higher likelihood. The first episode, with an empty history, was excluded from score means and rankings. Reward sum and success rate use all 20 episodes. Even Truth, which encodes the real rule, is not a guaranteed upper bound on control performance.',
           '', '## Fraction where low NLL and high reward agree','',
           'Episodes 2~20, expected reward is the mean over 4 common random draws. Absolute reward differences of 0.000001 or less are excluded as ties, and score ties count half. When combining the 6 pairs, they are weighted by the number of valid comparisons. Whether the history has a success uses only the past of the baseline rollout. 97.5% intervals from 8,000 paired resamples over the two axes of training seeds and rules. With 3 seeds it is hard to estimate the full training variation. Intervals other than OOD A and B are descriptive statistics.','',*rank,'',
           '## Direction of the ranking','', 'Fractions computed over all histories. Reward is tied to the extent that the two reward-advantage fractions sum to less than 100%.','',*pref,'',
           '## Fork reward sum differences between codes','',*paired,'',
           '## When selecting by lowest NLL','', 'Per-candidate rewards of the same episode were aggregated post hoc. Score ties are chosen uniformly. The post-hoc best reward also exploits repeat noise and cannot be regarded as deployable performance.','',*top,'',
           '## Post-hoc decomposition','', 'Compared with the ranking accuracy obtainable from the code source alone. Not used for the primary verdict.', '',*origin,'','## Auxiliary check','', 'Only when the same public goal appears under several rules was the history swapped for that of another rule in the same episode. The original candidates and actual rewards were fixed. Sparse reward and history length can change together.','',*aux,'',
           'In W&B, look at return, fork_sum, success, sum_nll, max_nll with episode on the x-axis for ID and OOD respectively. Direct policies have no event score.']
    assert len(paths)==48 and len(jobs)==24
    report('E164',lines,' / '.join(dec),paths,lambda:jobs)

if __name__=='__main__':build()
