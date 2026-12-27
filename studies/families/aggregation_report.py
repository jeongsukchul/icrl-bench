"""Paired map and seed summaries. No selection by test performance."""
from aggregation_results import *

def estimate(v,i):
    # [seed, map, metric]. The paired spatial bootstrap shares map counts by seed.
    ok=np.isfinite(v[:,:,0])
    rng=np.random.default_rng(2026124000+i)
    sw=rng.multinomial(9,[1/9]*9,4000)/9.
    mw=rng.multinomial(256,[1/256]*256,4000).astype(float)
    den=mw@ok.T
    assert den.min()>0
    samples=np.stack([((mw@np.nan_to_num(a).T/den)*sw).sum(1) for a in v.transpose(2,0,1)],1)
    vals=np.nanmean(v,1)
    lo,hi=np.quantile(samples,[.0125,.9875],axis=0)
    return vals.mean(0),lo,hi,vals

def build(i):
    guard(i)
    d=out(i)
    loop=i==155
    cols=(3,4,5,6) if loop else (0,1,1,2)
    heads=HEADS[1:]
    modes=RUN if loop else FORK
    names=methods(i)
    entries=[]; parts=[];paths=[]
    for s in SEEDS:
        a=d/f's{s}'
        f=read(a/'summary.npz')
        parts.append(f)
        entries+=json.loads((a/'jobs.json').read_text())['records']
        for sp in SPLITS:
            path=raw(i,s,'Loop' if loop else 'Fork',sp)
            assert digest(path)==f[sp+'sha']
            paths.append(path)
    assert len(entries)==9*(len(names)+int(not loop))
    absolute=table('Split|Method|Return|Cost sum|Mean Cost|Episode violation %')
    deltas=table('Split|Contrast|Δ Return|97.5% interval|Δ Cost sum|Δ mean Cost|97.5% interval|Δ violation %p|Positive seeds|Per-seed Return difference')
    seeds=table('Split|Method|Seed|Return|Cost sum|Mean Cost|Episode violation %')
    header='k|Maps|Episode Return|Cost|Violation %|Cumulative Return|Cumulative Cost|Mean Cost|Cumulative episode violation %|Corridor change %|Goal change %|Fallback failure %|Cost on failure'
    curves=table('Split|Method|'+header)
    episodes=table('Split|Method|Seed|'+header)
    diag=table('Split|Method|Found within 5 episodes %|Found within 20 episodes %|Success after discovery %|Upper bound on discovery time|Failures after discovery|Fallback failure %|Cost on failure') if loop else table('Split|Method|k|Corridor true-value false rejection %|Goal true-value false rejection %')
    effects={}
    def ratio(a,b):
        return a/b if b else '—'
    def curve(tab,prefix,n,c):
        tab.append(row(*prefix,n,*c[:7],100*c[7],100*c[8],100*c[10],ratio(c[11],c[10])))
    info=[]
    for sp in SPLITS:
        def get(field):return np.stack([p[sp+field] for p in parts])
        counts=get('n')
        assert (counts>0).all()
        if not loop:
            info.append(f'{sp} after the first failure {counts[:,1:].sum()} cases, eligible map·seed pairs {counts[:,1].sum()}/2304.')
            f=get('false')
            for ix,m in enumerate(SCORES):
                for t in [0,*range(1,21)]:
                    take=np.arange(20)>=1 if not t else np.arange(20)==t-1
                    u=np.average(f[:,take][:,:,:,ix].reshape(-1,2),0,weights=counts[:,take].ravel())
                    diag.append(row(sp,m,t or 'all',*list(100*u)))
        def expand(field):
            vals=dict(zip(names,get(field).swapaxes(0,1)))
            for m in modes:vals[m]=np.mean([vals[m+h] for h in heads],0)
            return vals
        v=expand('maps')
        cc=expand('curves')
        if loop: discovery,fb=expand('discovery'),expand('diag')
        for m in (*modes,*names):
            a=np.nanmean(v[m],1)[:,cols]
            absolute.append(row(sp,m,*a.mean(0)))
            for sid,s in enumerate(SEEDS):
                seeds.append(row(sp,m,s,*a[sid]))
                for t in range(20):curve(episodes,[sp,m,s,t+1],counts[sid,t],cc[m][sid,t])
            for t in range(20):curve(curves,[sp,m,t+1],counts[:,t].sum(),cc[m][:,t].mean(0))
            if loop:
                b=discovery[m].mean(0)
                fa,fc=fb[m].mean(0)
                diag.append(row(sp,m,b[0]*100,b[1]*100,ratio(100*b[3],b[2]),b[4],b[5],100*fa/5120,ratio(fc,fa)))
        def contrast(label,z):
            key=(sp,label)
            if key in effects:return
            avg,lo,hi,sign=estimate(z[:,:,cols],i)
            effects[key]=(avg,lo,hi,sign)
            deltas.append(row(sp,label,avg[0],f'[{lo[0]:+.5f}, {hi[0]:+.5f}]',avg[1],avg[2],
                              f'[{lo[2]:+.5f}, {hi[2]:+.5f}]',avg[3],int((sign[:,0]>1e-10).sum()),
                              ', '.join(f'{x:+.4f}' for x in sign[:,0])))
        for m in SCORES:
            for h in ('',*HEADS):
                a=m+h
                if not loop:
                    b=m+'Shuffle'+h
                    gap=v[a]-v[b]
                    contrast(a+' − '+b,gap)
                    if m!='Max':contrast('gain '+a+' − Max'+h,gap-(v['Max'+h]-v['MaxShuffle'+h]))
                refs=['Base'+h,'Max'+h,*DIRECT]
                if loop:refs+=['Write'+h,'All'+m]
                for b in refs:
                    if a!=b:contrast(a+' − '+b,v[a]-v[b])
        for m in names:
            for b in DIRECT:
                if m!=b:contrast(m+' − '+b,v[m]-v[b])
    decisions=[];primary=[]
    for m in SCORES[1:]:
        label=('' if loop else 'gain ')+m+' − Max'
        r,lo,hi,se=effects['OOD',label]
        risk=[effects[sp,label if loop else m+' − '+m+'Shuffle'] for sp in SPLITS]
        safe=max(z[2 if loop else 0][2] for z in risk)<=.01+1.e-10
        unsafe=max(z[0][2] for z in risk)>.01+1.e-10
        ok=safe and lo[0]>0 and (se[:,0]>0).all() and (not loop or r[0]>=.5)
        verdict='keep candidate' if ok else 'stop scaling up' if hi[0]<=0 or unsafe else 'on hold'
        decisions.append(m+' '+verdict)
        primary.append(f'{label} OOD ΔReturn {r[0]:+.5f} [{lo[0]:+.5f}, {hi[0]:+.5f}], Δ mean Cost {r[2]:+.5f}, Δ violation {r[3]:+.3f}%p, positive {(se[:,0]>0).sum()}/9. {verdict}.')
    title='20 consecutive episodes on own history' if loop else 'Selection effect on the same failure history'
    caption=('The own rollout history is carried across episodes. Return and cost sum are cumulative over 20 episodes; mean Cost and violation rate are per episode. One proposal is used per episode and updating continues after success. All replaces every axis each time. Write fixes the publicly confirmed values.' if loop else
        'An exploratory diagnostic that branches only the next single episode from the same failure history of the existing E153. The cost sum counts only the single branched episode. Cumulative values in the episode table include the original failure history. Different branches cannot be summed. Shuffle is a permutation mean that preserves the actual replacement amount, axes and fallback values. gain is each selection−Shuffle difference minus the same Max difference. DPTFull and ASTEROIDFull receive the history of another policy as input.')
    intro=[f'Seeds 42~50, evaluation {ES[i]}, 256 maps each for ID·OOD, K20 H75, history kept, budget 0 per episode.',caption,
           'Aggregators without a suffix are the equal-weight mean over Gaussian·GMM4·FM. Point is separate. The corridor and goal axes are evaluated separately. With budget 0, cost and violation are the same binary event. Intervals use 4000 crossed resamples preserving map×training-seed pairs, 97.5% two-sided for each of the two primary comparisons.',
           'Max is the maximum absolute error, Likelihood compares the cumulative likelihood with the arithmetic-mean likelihood of the 32 codes, and Learned is a classifier separating the true code from random codes using per-episode error summaries. All use the same frozen reward and cost models.',
           f'[Episode means](E{i}/curves.md) · [All episodes](E{i}/episodes.md) · [Seeds](E{i}/seeds.md) · [Diagnostics](E{i}/diagnostics.md) · [Paired differences](E{i}/deltas.md)']
    desc=('A fallback failure is an episode in which all 32 were rejected on at least one axis. The lowest-risk value is then used. Success rate after discovery and cost on failure are weighted by the number of such episodes. The upper bound on discovery time assumes success in every episode from the first success.' if loop else
          'The fraction of histories in which the actual code was rejected is weighted by the number of prefixes. "all" covers episode 2 onward. No correction is applied to empty histories. The same maps are used, and toward later episodes only undiscovered maps remain.')
    for file,data in [('episodes',episodes),('curves',curves),('seeds',seeds),('deltas',deltas),('diagnostics',diag)]:
        (d/(file+'.md')).write_text('\n'.join([f'# E{i} · '+title,'',*intro[:3],desc,'',*data])+'\n')
    write(d/'jobs.json',records=entries)
    (d/'entries.json').write_text(json.dumps(entries,allow_nan=False))
    lines=[f'# E{i} · HiddenRoute '+title,'',' · '.join(decisions),'',*primary,'',*intro,*info,'',*absolute,'',*deltas]
    report(f'E{i}',lines,' · '.join(decisions),paths,lambda:entries)
if __name__=='__main__':build(int(sys.argv[1]))
