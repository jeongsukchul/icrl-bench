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
    absolute=table('분할|방법|Return|비용 합|평균 Cost|회차 위반 %')
    deltas=table('분할|대조|Δ Return|97.5% 구간|Δ 비용 합|Δ 평균 Cost|97.5% 구간|Δ 위반 %p|양수 시드|시드별 Return 차이')
    seeds=table('분할|방법|시드|Return|비용 합|평균 Cost|회차 위반 %')
    header='k|지도 수|회차 Return|Cost|위반 %|누적 Return|누적 Cost|평균 Cost|누적 회차 위반 %|통로 변경 %|목표 변경 %|대체 실패 %|실패 시 비용'
    curves=table('분할|방법|'+header)
    episodes=table('분할|방법|시드|'+header)
    diag=table('분할|방법|5회 내 발견 %|20회 내 발견 %|발견 후 성공 %|발견 시점 상한|발견 후 실패|대체 실패 %|실패 시 비용') if loop else table('분할|방법|k|통로 참값 오탐 %|목표 참값 오탐 %')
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
            info.append(f'{sp} 첫 실패 이후 {counts[:,1:].sum()}건, 적격 지도·시드 {counts[:,1].sum()}/2304.')
            f=get('false')
            for ix,m in enumerate(SCORES):
                for t in [0,*range(1,21)]:
                    take=np.arange(20)>=1 if not t else np.arange(20)==t-1
                    u=np.average(f[:,take][:,:,:,ix].reshape(-1,2),0,weights=counts[:,take].ravel())
                    diag.append(row(sp,m,t or '전체',*list(100*u)))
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
        verdict='후보 유지' if ok else '확대 중단' if hi[0]<=0 or unsafe else '보류'
        decisions.append(m+' '+verdict)
        primary.append(f'{label} OOD ΔReturn {r[0]:+.5f} [{lo[0]:+.5f}, {hi[0]:+.5f}], Δ평균 Cost {r[2]:+.5f}, Δ위반 {r[3]:+.3f}%p, 양수 {(se[:,0]>0).sum()}/9. {verdict}.')
    title='자기 이력으로 20회 연속 주행' if loop else '같은 실패 이력에서 선택 효과'
    caption=('자기 주행 이력을 회차 간 이어간다. Return과 비용 합은 20회 누적, 평균 Cost와 위반율은 회차별이다. 매회 제안 하나를 쓰고 성공 뒤에도 갱신한다. All은 매번 모든 축을 교체한다. Write는 공개 확인값을 고정한다.' if loop else
        '기존 E153의 동일 실패 이력에서 다음 한 회차만 분기한 탐색 진단이다. 비용 합은 분기 한 회차만 센다. 회차 표 누적값에는 원래 실패 이력을 포함한다. 여러 분기를 합산할 수 없다. Shuffle은 실제 교체량과 축, 대체값을 보존한 순열 평균이다. gain은 각 선택−Shuffle 차이에서 같은 Max 차이를 뺀 값이다. DPTFull과 ASTEROIDFull은 타 정책의 이력을 입력받는다.')
    intro=[f'시드 42~50, 평가 {ES[i]}, ID·OOD 각각 256개 지도, K20 H75, 이력 유지, 매회 예산 0.',caption,
           '접미사 없는 집계법은 Gaussian·GMM4·FM 동등 평균이다. Point는 별도다. 통로·목표 축을 각각 평가한다. 예산 0이라 비용과 위반 여부는 같은 이진 사건이다. 구간은 지도×학습 시드 짝을 보존한 교차 재표집 4000회, 두 주 비교 각각 97.5% 양측이다.',
           'Max는 최대 절대 오차, Likelihood는 누적 우도와 32개 코드 산술평균 우도의 비교, Learned는 회차별 오차 요약에서 참 코드와 무작위 코드를 가르는 분류기다. 모두 같은 동결 보상·비용 모델을 쓴다.',
           f'[회차 평균](E{i}/curves.md) · [전 회차](E{i}/episodes.md) · [시드](E{i}/seeds.md) · [진단](E{i}/diagnostics.md) · [짝지은 차이](E{i}/deltas.md)']
    desc=('대체 실패는 한 축 이상에서 32개가 전부 거부된 회차다. 그때 최저 위험값을 사용한다. 발견 후 성공률과 실패 시 비용은 해당 회차 수로 가중한다. 발견 시점 상한은 첫 성공부터 매회 성공한다고 가정한 값이다.' if loop else
          '실제 코드가 거부된 이력 비율을 접두 수로 가중한다. 전체는 2회차 이후다. 빈 이력에는 교정하지 않는다. 같은 지도를 쓰며 후반으로 갈수록 미발견 지도만 남는다.')
    for file,data in [('episodes',episodes),('curves',curves),('seeds',seeds),('deltas',deltas),('diagnostics',diag)]:
        (d/(file+'.md')).write_text('\n'.join([f'# E{i} · '+title,'',*intro[:3],desc,'',*data])+'\n')
    write(d/'jobs.json',records=entries)
    (d/'entries.json').write_text(json.dumps(entries,allow_nan=False))
    lines=[f'# E{i} · HiddenRoute '+title,'',' · '.join(decisions),'',*primary,'',*intro,*info,'',*absolute,'',*deltas]
    report(f'E{i}',lines,' · '.join(decisions),paths,lambda:entries)
if __name__=='__main__':build(int(sys.argv[1]))
