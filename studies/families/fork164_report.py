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
    return '지지 후보' if a>=cut and l>null and min(s)>null else '실용 우위 확대 중단' if h<cut else '보류'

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
    perf=table('분할|코드·정책|분기 Return 합|성공률 %|평균 누적 NLL|최대 단일 NLL 평균|42 · 43 · 44 분기합')
    paired=table('분할|차이|분기합 차이|97.5% 구간|42 · 43 · 44')
    rank=table('분할|비교|누적 일치율|97.5% 구간|42 · 43 · 44|최대 일치율|유효 쌍 수|보상 동률 %')
    pref=table('분할|앞 후보 vs 뒤 후보|앞 NLL 더 낮음 %|앞 보상 더 높음 %|뒤 보상 더 높음 %|점수 동률 %|코드 일치 %')
    origin=table('분할|규칙|일치율|97.5% 구간|42 · 43 · 44')
    aux=table('분할|순위 후보|채점|일치율|97.5% 구간|42 · 43 · 44')
    top=table('분할|후보집합|회차 2~20 균일 선택 합|최저 누적 NLL 선택 합|최저 최대 NLL 선택 합|사후 최고 보상 선택 합')
    episodes=['# E164 공통 이력에서 다음 회차만 분기한 결과','','기준 이력은 E163 FMN64SumNLL, K20 H243, 학습 42·43·44, 평가 2026123163, 분할당 256개 규칙, 분기당 행동 난수 4회. 분기합은 각 회차별 조건부 보상의 합이며 자율 적응 곡선과 다르다. 비용과 예산은 정의되지 않는다.']
    for sp in SPLITS:
        data,prev,alt,same=collect(sp,paths)
        returns={}
        for m,v in data.items():
            r,hit=measure(v)
            returns[m]=r.sum(-1)
            sums=returns[m].mean(1)
            nll=[v[n][:,:,1:].mean() for n in ('sum_nll','max_nll')] if m in CODES else ['—','—']
            perf.append(row(sp,m,sums.mean(),hit.mean()*100,*nll,' · '.join(f'{t:.4f}' for t in sums)))
            episodes+=['',f'## {sp} {m}','']+table('시드|k|Return|분기합|성공률 %|k까지 평균 성공률 %|누적 NLL|최대 NLL|비용|위반율')
            for i,s in enumerate((*SEEDS,'전체')):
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
        for name,pairs,sel in [('네 코드',six,mask),('정답 제외',three,mask),('성공 전',six,mask&(prev==0)),('성공 후',six,mask&(prev>0))]+[(CODES[i]+' vs '+CODES[j],[(i,j)],mask) for i,j in six+[(4,5),(2,4)]]:
            val,num,ties=order(r,total,pairs,sel)
            rank.append(row(sp,name,*show(val),order(r,peak,pairs,sel)[0][0],num,ties*100))
            if sp=='OOD' and name=='네 코드':A=val
            if len(pairs)==1:
                i,j=pairs[0]
                dr=(r[...,i]-r[...,j])[mask];dn=(total[...,i]-total[...,j])[mask]
                same_z=(data[CODES[i]]['z']==data[CODES[j]]['z']).all(-1)[mask]
                pref.append(row(sp,name,*[v.mean()*100 for v in (dn<0,dr>1e-6,dr< -1e-6,dn==0,same_z)]))
        actual=list(combinations((0,1,3),2))
        origin.append(row(sp,'Teacher 코드 3종만 누적 NLL',*show(order(r,total,actual,mask)[0])))
        dummy=np.broadcast_to(np.array([0,0,1,0,1,0]),total.shape)
        origin.append(row(sp,'FM 원표본만 최하위, 나머지 동률',*show(order(r,dummy,six,mask)[0])))
        origin.append(row(sp,'새 FM에 대한 3쌍만 누적 NLL',*show(order(r,total,[(0,2),(1,2),(2,3)],mask)[0])))
        for title,pairs,ix in [('네 코드',six,slice(0,4)),('정답 제외',three,slice(1,4))]:
            for condition,score,sel in [('성공 NLL',success,mask),('시야 변화 NLL',total-success,mask),('중복 목표 실제 이력',total,mask&same[...,None]),('중복 목표 교체 이력',alt,mask&same[...,None])]:
                aux.append(row(sp,title,condition,*show(order(r,score,pairs,sel)[0])))
            v=r[:,:,1:,ix]
            def choose(score):
                sc=score[:,:,1:,ix]
                best=sc==sc.min(-1,keepdims=True)
                return ((v*best).sum(-1)/best.sum(-1)).sum(-1).mean()
            top.append(row(sp,title,v.mean(-1).sum(-1).mean(),choose(total),choose(peak),v.max(-1).sum(-1).mean()))
    for label,value,threshold,null in [('A 누적 NLL과 다음 보상 순위',A,.55,.5),('B Project − FM',B,.20,0)]:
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
    lines=['# E164 XLand-MiniGrid · 동일 이력에서 사건 우도 순위와 다음 회차 보상','',
           *['- OOD '+v for v in dec],'',
           '학습 42·43·44, 평가 2026123163, 새 제안 2026123164. ID/OOD 각 256개 규칙. K20 H243, 이전 회차 전체 이력 유지. 회차 시작마다 E163 FMN64SumNLL 이력에서 같은 초기 배치와 공통 행동 난수 4회로 한 회차만 분기했다. 이후 기준 이력에는 원래 주행만 남는다. 각 분기 기대 보상의 합은 독립 정책의 자율 20회 누적 Return과 다르다. 비용과 예산이 없어 Cost·위반율은 정의되지 않는다.',
           '', '[회차 1~20 · 전체 및 시드별](E164/episodes.md) · [보조 대조 설계](E164/placebo-plan.md) · [설계 검토](../checks/E164-design.md)','',
           'Truth는 실제 규칙의 Teacher 코드다. Wrong은 공개 목표 5토큰이 같고 숨은 규칙이 다른 학습 과제 중 무작위 한 개다. FM은 E140 Whole에서 새로 생성한 Euler16 표본 한 개다. Project는 이 표본을 같은 공개 목표의 학습 Teacher 코드 중 L2 최근접 값으로 바꾼다. Selected는 기존 E163 누적 NLL 최저 FM 표본(64개 중 하나), SelectedProject는 그것의 투영이다. 코드 6종은 동결 E94 Adapt 제어기를 공유한다. DPTFull과 ASTEROIDFull은 E82 직접 정책으로 분기 안에서 자기 이력을 쓴다.',
           '', '## 분기 성능과 점수','',*perf,'',
           'NLL은 과거의 성공 및 무보상 조작 시 시야 변화에 대한 E163 사건망의 예측 오차다. 작을수록 높은 우도다. 이력이 빈 첫 회차는 점수 평균과 순위에서 제외했다. 보상 합과 성공률은 20회 전체를 사용한다. 진짜 규칙을 인코딩한 Truth도 제어 성능의 보장된 상한은 아니다.',
           '', '## 낮은 NLL과 높은 보상이 일치하는 비율','',
           '회차 2~20, 기대 보상은 공통 난수 4회 평균. 보상 차이 절댓값 0.000001 이하는 동률로 제외하고 점수 동률은 절반을 센다. 6쌍을 합칠 때 유효 비교 횟수로 가중한다. 이력 성공 여부는 기준 주행의 과거만 쓴다. 학습 시드와 규칙을 두 축으로 대응 재표집한 8,000회 97.5% 구간이다. 시드 3개로는 학습 변동 전체를 추정하기 어렵다. OOD A와 B 외 구간은 기술 통계다.','',*rank,'',
           '## 순위의 방향','', '모든 이력에서 계산한 비율이다. 두 보상 우위 비율의 합이 100%보다 작은 만큼 보상이 동률이다.','',*pref,'',
           '## 코드 간 분기 보상 합 차이','',*paired,'',
           '## 최저 NLL로 선택했을 때','', '같은 회차의 후보별 보상을 사후 집계했다. 점수 동률은 균등 선택이다. 사후 최고 보상은 반복 잡음까지 활용하므로 배포 가능 성능으로 볼 수 없다.','',*top,'',
           '## 사후 분해','', '코드 출처만으로 얻을 수 있는 순위 정확도와 비교했다. 주 판정에 사용하지 않는다.', '',*origin,'','## 보조 검산','', '같은 공개 목표가 여러 규칙에서 등장할 때만 같은 회차의 타 규칙 이력으로 교체했다. 원래 후보와 실제 보상은 고정했다. 희소 보상과 이력 길이가 함께 바뀔 수 있다.','',*aux,'',
           'W&B에서 ID와 OOD 각각 episode를 가로축으로 return, fork_sum, success, sum_nll, max_nll을 본다. 직접 정책에는 사건 점수가 없다.']
    assert len(paths)==48 and len(jobs)==24
    report('E164',lines,' / '.join(dec),paths,lambda:jobs)

if __name__=='__main__':build()
