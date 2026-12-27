"""E383. Realized cost of restricting co-MAP representatives."""
import fcntl, itertools, json, os, subprocess, sys, time, traceback
from pathlib import Path
from concurrent.futures import ProcessPoolExecutor, as_completed
import numpy as np
from fixed_trial import REPO, ROOT, P, read, digest, write, raw, out, paused, SPLITS
from shape_publish import report, package

D=out(383)
PLAN=REPO/'research/protocols/20261224_alchemy_representative.md'
N,BATCH=4096,32
SEEDS=(2041810000,2041820000)
BS=2041840000
METH=('Union','Response','Score','Matched','Full')
KEYS=(*METH,'gain','score_gain','matched_response','score_response','full_union',
      'strict','strict_score','loss','loss_score','win','win_score','pred','pred_score',
      'support','leaders','responses','scores')
JOBS=list(itertools.product(SPLITS,range(N//BATCH)))
def dst(sp,i):return raw(383,i,'Representative',sp)
def log(msg):
    line=time.strftime('%F %T KST | E383 ')+msg
    with (ROOT.parent/'RESEARCH.log').open('a') as f:print(line,file=f)
    print(line,flush=True)

def meta():
    v=ROOT.parent/'dp9_1216/vendor/dm_alchemy-master/dm_alchemy'
    files=[PLAN,Path(__file__),P/'alchemy_public_ties.py',P/'alchemy_feedback.py',
           P/'official_bank.py',P/'fixed_trial.py',P/'shape_publish.py',P/'test_alchemy_representative_383.py',
           v/'symbolic_alchemy.py',v/'types/graphs.py',v/'types/stones_and_potions.py']
    return dict(experiment_id='E383',baseline='Response',comparison_suite='alchemy_representative',
        comparison_variable='representative_constraint',methods=METH,seeds=[383],eval_seed=SEEDS,
        bootstrap_seed=BS,K=10,H=20,groups=N,trials_per_split=N,retained_history=True,
        attempt=1,protocol=digest(PLAN),training_budget='CPU 0 updates',
        tags=['E383','alchemy-representative','icrl-comparison'],primary='OOD Union minus Response, then Union minus Score',
        threshold=.05,min_switches=20,expected=len(JOBS),trigger='256 checked arrays, 8192 new draws',
        evaluation_protocol='offline one pour in third inventory after two public probes of 12 actions each',
        template='paired intervals, cells, links',sha256={str(f.relative_to(REPO)):digest(f) for f in files})

def guard(full=False):
    if paused(383):raise SystemExit(8)
    assert os.environ['CUDA_VISIBLE_DEVICES']=='' and os.environ['JAX_PLATFORMS']=='cpu'
    if full:
        assert read(D/'manifest.json')==json.loads(json.dumps(meta()))
        assert digest(D/'registered.md')==digest(PLAN)

def matched(score,size):
    # Probability of each maximum score level among uniform subsets,
    # divided equally among all hypotheses at that level by exchangeability.
    from math import comb
    prob=np.zeros(len(score))
    for s in np.unique(score):
        lo=int((score<s).sum()); tied=score==s; count=int(tied.sum())
        prob[tied]=(comb(lo+count,size)-comb(lo,size))/comb(len(score),size)/count
    return prob

def choose(p,h,pots,q):
    from alchemy_public_ties import lookup
    m,w,v,st=p.condition(h[1],pots[1],q)
    matches=v[:,:,None]==h[0]
    decoded=matches.argmax(1)
    agrees=m[np.arange(len(w))[:,None],decoded[:,:12],pots[0]]==decoded[:,3:]
    ok=matches.any(1).all(1)&agrees.all(1)
    assert ok.any() and w.min()>0
    stock=np.bincount(pots[2],minlength=6)
    points=lookup(p.pay,m,st,stock)
    totals=w[ok]@points[ok]
    top=np.flatnonzero(ok&(w==w[ok].max()))
    k=len(top)
    dest=m[top[:,None],st[top],:][:,:,stock>0].reshape(k,-1)
    tokens=v[top[:,None],dest]
    agree=sum(np.bincount(col)[col] for col in tokens.T)
    response=agree==agree.max()
    x=points[top]
    # Submission and unavailable columns are constant across hypotheses.
    assert 19*(45*k)**2 < 2**63
    distance=((x*k-x.sum(0))**2).sum(1)
    score=distance==distance.min()
    actions=x==x.max(1,keepdims=True)
    best=np.where(actions,totals,-1).max(1)
    local=actions&(totals==best[:,None])
    local=local/local.sum(1,keepdims=True)
    def pick(keep):
        return local[keep&(best==best[keep].max())].mean(0)
    full=totals==totals.max()
    prob=np.stack([pick(np.ones(k,bool)),pick(response),pick(score),
                   matched(best,int(response.sum()))@local,full/full.sum()])
    return prob,np.array([ok.sum(),k,response.sum(),score.sum()]),totals/w[ok].sum()

def summarize(prob,counts,actual,predicted):
    assert prob.shape==(5,19) and (prob>=0).all() and (actual[prob.any(0)]>=0).all()
    np.testing.assert_allclose(prob.sum(1),1,atol=1e-12,rtol=0)
    val=prob@actual
    diff=val[0]-val[1:3]
    forecast=prob@predicted
    return np.r_[val,diff,val[3]-val[1],val[2]-val[1],val[4]-val[0],
                 ~((prob[0]>0)&(prob[1:3]>0)).any(1),diff< -1e-9,diff>1e-9,
                 forecast[0]-forecast[1:3],counts]

def evaluate(p,r):
    from alchemy_public_ties import observe,lookup
    _,a,_=observe(p,r)
    _,b,q=observe(p,dict(r,stones=r['stones'][1:],pots=r['pots'][1:]))
    h=np.stack([a,b]); pots=r['pots'][:3]
    opt,counts,predicted=choose(p,h,pots,q)
    actual=lookup(r['pay'].clip(min=0),r['moves'][None],r['stones'][2:3],np.bincount(pots[2],minlength=6))[0]
    return dict(world=r['world'],moves=r['moves'],pay=r['pay'],obs=r['obs'],stones=r['stones'][:3],
                pots=pots,history=h,start=q,opt=opt,versions=counts,actual=actual,predicted=predicted,metrics=summarize(opt,counts,actual,predicted))

def verify(p,r):
    # Rebuild the public record and optimize under all compatible perceptions
    # by filtering rotation and transition-table indices directly.
    labels=[p.tokens.index(tuple(np.rint(t[:4]*[1,1,1,3]).astype(int))) for t in r['obs'][:8]]
    h=r['history']; q=r['start']; pots=r['pots']
    for j in range(2):
        stones=list(r['stones'][j])
        history=[labels[t] for t in stones]
        for i,c in enumerate(pots[j]):
            stones[i%3]=r['moves'][stones[i%3],c]
            history.append(labels[stones[i%3]])
        assert history==list(h[j])
    assert list(q)==[labels[t] for t in r['stones'][2]]
    acts=[(s,c) for s in range(3) for c in sorted(set(pots[2]))]
    ids=[0]+[1+6*s+c for s,c in acts]
    from math import comb
    slots,cols=np.array(acts).T
    weights=[];points=[];tokens=[]
    for inv in p.inv.T:
        if min(inv[np.r_[h.ravel(),q]])<0:continue
        choices=np.arange(len(p.moves))
        for hist,colors in zip(h,pots):
            for x,c,y in zip(hist,colors,hist[3:]):
                choices=choices[p.moves[choices,inv[x],c]==inv[y]]
                if not len(choices):break
        if not len(choices):continue
        state=inv[q[slots]]
        dest=p.moves[choices[:,None],state,cols]
        tokens.extend(np.where(inv>=0)[0][inv[inv>=0].argsort()][dest])
        points.extend(np.column_stack([np.zeros(len(choices),int),p.pay[dest]-p.pay[state]]))
        weights.extend(p.mass[choices])
    w=np.array(weights); d=np.array(points); top=w==max(w)
    total=(w[:,None]*d).sum(0)
    v=np.array(tokens)[top]; x=d[top]
    # Direct pairwise distances, independent of column counts and centroid.
    hamming=np.array([(v!=row).sum() for row in v])
    squared=np.array([((x-row)**2).sum() for row in x])
    keep=hamming==min(hamming); near=squared==min(squared)
    num=np.array([len(w),len(x),sum(keep),sum(near)])
    np.testing.assert_array_equal(num,r['versions'])
    winners=[];values=[]
    for row in x:
        a=np.flatnonzero(row==max(row))
        values.append(max(total[a]))
        winners.append(a[total[a]==values[-1]])
    vals=np.array(values)
    check=np.zeros((5,19))
    for i,group in enumerate((np.arange(len(x)),np.flatnonzero(keep),np.flatnonzero(near))):
        js=group[vals[group]==max(vals[group])]
        for j in js:
            check[i,np.array(ids)[winners[j]]]+=1/(len(js)*len(winners[j]))
    # Enumerate the rank of the last selected member and randomize tied order.
    k=len(x); b=int(sum(keep))
    for rank,value in enumerate(sorted(values)):
        if rank<b-1:continue
        js=np.flatnonzero(vals==value)
        for j in js:
            check[3,np.array(ids)[winners[j]]]+=comb(rank,b-1)/comb(k,b)/len(js)/len(winners[j])
    full=total==max(total)
    check[4,ids]=full/full.sum()
    np.testing.assert_array_equal(check>0,r['opt']>0)
    np.testing.assert_allclose(check,r['opt'],atol=1e-12,rtol=0)
    expected=np.full(19,-1.)
    expected[ids]=total/sum(w)+sum(p.pay[p.inv[t][p.inv[t]>=0][0]] for t in q)
    np.testing.assert_allclose(expected,r['predicted'],atol=1e-12,rtol=0)
    a=np.full(19,-1)
    for code in ids:
        st=r['stones'][2].copy()
        if code:
            s,c=divmod(code-1,6)
            st[s]=r['moves'][st[s],c]
        a[code]=sum(max(0,r['pay'][n]) for n in st)
    assert np.array_equal(a,r['actual'])
    np.testing.assert_allclose(summarize(check,num,a,expected),r['metrics'],atol=1e-10,rtol=0)

def setup():
    global prior
    import alchemy_public_ties as public
    public.setup()
    prior=public.prior

def batch(sp,j):
    from official_bank import tables,native
    guard()
    path=dst(sp,j)
    k=SPLITS.index(sp)
    seeds=SEEDS[k]+j*BATCH+np.arange(BATCH)
    level='rotation_and_'+('bottleneck3' if k else 'random_bottleneck')
    if not path.exists():
        rows=[]
        for s in seeds:
            guard()
            rows.append(evaluate(prior,tables(native(level,s))))
        write(path,source=seeds,protocol=digest(PLAN),split=sp,
              **{key:np.stack([a[key] for a in rows]) for key in rows[0]})
    with np.load(path) as data:z=dict(data)
    assert np.array_equal(z['source'],seeds) and z['protocol']==digest(PLAN) and z['split']==sp
    assert z['metrics'].shape==(BATCH,len(KEYS))
    for i in range(BATCH):
        verify(prior,{k:v[i] for k,v in z.items() if v.ndim})
    return (sp,j),z['metrics']

def aggregate(rows):
    t={}
    for k,sp in enumerate(SPLITS):
        x=np.concatenate([rows[sp,j] for j in range(N//BATCH)])
        ids=np.random.default_rng(BS+k).integers(N,size=(10000,N),dtype=np.int32)
        t[sp]={}
        for name,col in zip(KEYS,x.T):
            lo,hi=np.quantile(np.concatenate([col[part].mean(1) for part in np.split(ids,40)]),[.025,.975])
            t[sp][name]=dict(mean=float(col.mean()),lo=float(lo),hi=float(hi))
    return t

def decide(t):
    def call(key):
        o=t['OOD'][key]
        if t['OOD']['strict' if key=='gain' else 'strict_score']['mean']*N<20:return 'on hold'
        if o['hi']<.05:return 'practical size below threshold'
        if o['mean']>=.05 and min(o['lo'],t['ID'][key]['mean'])>0:return 'supported'
        return 'on hold'
    x=call('gain')
    y=call('score_gain') if x=='supported' else 'test not entered'
    return f'realized loss of the reaction-representative restriction {x} · realized loss of the score-representative restriction {y}'

def clustered(rows):
    # Descriptive sensitivity only. Entire rules resampled with all their draws.
    result={}
    for k,sp in enumerate(SPLITS):
        groups={}
        for j in range(N//BATCH):
            guard()
            with np.load(dst(sp,j)) as z:
                for o,m,r in zip(z['obs'],z['moves'],rows[sp,j]):
                    v=np.rint(o[:8,:4]*[1,1,1,3]).astype('i1')
                    order=np.lexsort(v[:,::-1].T)
                    key=(v[order].tobytes(),np.argsort(order)[m[order]].astype('i1').tobytes())
                    groups.setdefault(key,np.zeros(3))[:] += [1,r[5],r[6]]
        g=np.stack(list(groups.values()))
        assert g[:,0].sum()==N
        rng=np.random.default_rng(2041850000+k)
        draws=[]
        for _ in range(100):
            sample=g[rng.integers(len(g),size=(100,len(g)))].sum(1)
            draws.append(sample[:,1:]/sample[:,:1])
        result[sp]=dict(rules=len(g),intervals=np.quantile(np.concatenate(draws),[.025,.975],axis=0).T.tolist())
    return result

def publish(rows):
    t=aggregate(rows)
    write(D/'statistics.json',**t)
    for sp in SPLITS:
        for key,col in zip(KEYS,np.concatenate([rows[sp,j] for j in range(N//BATCH)]).T):
            assert abs(t[sp][key]['mean']-float(sum(col)/N))<1e-10
    dec=decide(t)
    rules=PLAN.read_text().split('## Conditions')[1].split('## Verdict')[0].strip()
    lines=['# E383 · Choosing representatives among jointly top hypotheses in Alchemy · offline diagnostic','',dec,'',rules,'',
           '10,000 paired resamples of 4,096 per split. [All draws](E383/cells.md). Realized differences: gain Union−Response, score_gain Union−Score, matched_response Matched−Response, score_response Score−Response, full_union Full−Union. strict is disjoint final action sets, loss·win are the fractions with an actual drop·rise, pred is the expected difference. _score refers to the second contrast. support·leaders·responses·scores are the counts of all·jointly top·reaction representatives·score representatives. Rules repeat and intervals are per generation draw. Verified with no excluded seeds; review of the interpretation of results is pending.', '',
           PLAN.read_text().split('## Verdict')[1].strip().split('\n\n')[0],'',
           '|Split|Metric|Mean|95% interval|','|---|---|---:|---|']
    for sp in SPLITS:
        for k,v in t[sp].items():
            lines.append(f"|{sp}|[heuristic] {k}|{v['mean']:.6f}|[{v['lo']:.6f}, {v['hi']:.6f}]|")
    sensitivity=clustered(rows)
    write(D/'clustered.json',**sensitivity)
    lines.extend(['','[ground-truth reference] Cluster-resampled 95% intervals per actual rule are used only for auxiliary interpretation.'])
    for sp,row in sensitivity.items():
        for key,(lo,hi) in zip(('gain','score_gain'),row['intervals']):
            lines.append(f"- {sp} {row['rules']} rules [heuristic] {key} [{lo:.6f}, {hi:.6f}]")
    cells=['# E383 · Per-draw values','',rules,'','|Split|Generation seed|'+'|'.join('[heuristic] '+k for k in KEYS)+'|','|---|---|'+'---:|'*len(KEYS)]
    for sp,j in JOBS:
        for i,row in enumerate(rows[sp,j]):
            s=SEEDS[SPLITS.index(sp)]+BATCH*j+i
            cells.append(f'|{sp}|{s}|'+''.join(f'{x:.6f}|' for x in row))
    (D/'cells.md').write_text('\n'.join(cells)+'\n')
    jobs=[]
    for m in METH:
        vals={sp+'/value':t[sp][m]['mean'] for sp in SPLITS}
        if m=='Union':
            vals.update({sp+'/'+k:v['mean'] for sp in SPLITS for k,v in t[sp].items() if k not in METH})
        md,series=package('E383','Alchemy representative','Response',m,383,[vals],eval_seed=list(SEEDS),K=10,H=20,
            history='first two inventories retained for third query',trials_per_split=N,rules=rules,bootstrap_seed=BS,attempts=1)
        md['config'].update(comparison_suite='alchemy_representative',comparison_variable='representative_constraint')
        jobs.append((md,series))
    (D/'entries.json').write_text(json.dumps(jobs,ensure_ascii=False,allow_nan=False))
    report('E383',lines,dec,[dst(*j) for j in JOBS],lambda:jobs)
    log(dec)

def pipeline():
    guard(True)
    rows={}
    with ProcessPoolExecutor(6,initializer=setup) as pool:
        pending=[pool.submit(batch,*j) for j in JOBS]
        for job in as_completed(pending):
            cell,val=job.result()
            rows[cell]=val
            if len(rows)%4==0:log(f'{len(rows)}/{len(JOBS)} checked')
    assert set(rows)==set(JOBS)
    guard(True)
    assert set((ROOT/'raw').glob('E383-*.npz'))==set(dst(*j) for j in JOBS)
    if not (D/'check.json').exists():publish(rows)
    else:assert read(D/'check.json')['sha256']=={dst(*j).name:digest(dst(*j)) for j in JOBS}
    try:subprocess.run([sys.executable,__file__,'sync'],timeout=300,check=True)
    except Exception:
        traceback.print_exc()
        log('W&B sync error. The verification report is published and only the missing records are recovered.')
    guard(True)
    from finalize import finalize
    finalize('E383','E383')
    log('publication complete')
if __name__=='__main__':
    guard()
    os.sched_setaffinity(0,sorted(os.sched_getaffinity(0))[:6])
    if sys.argv[1]=='register':
        assert not list((ROOT/'raw').glob('E383-*.npz'))
        cfg=meta()
        D.mkdir(exist_ok=False)
        (D/'registered.md').write_bytes(PLAN.read_bytes())
        write(D/'manifest.json',**cfg)
    elif sys.argv[1]=='pipeline':
        with (D/'lock').open('a') as f:
            fcntl.flock(f,fcntl.LOCK_EX|fcntl.LOCK_NB)
            pipeline()
    elif sys.argv[1]=='sync':
        guard(True)
        assert read(D/'check.json')['sha256']=={dst(*j).name:digest(dst(*j)) for j in JOBS}
        from length_finish import pending,publish as send
        send([entry for entry in read(D/'entries.json') if pending(entry)])
    else:raise ValueError
