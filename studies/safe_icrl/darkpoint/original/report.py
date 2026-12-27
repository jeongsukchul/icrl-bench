"""Rebuild reports only from completed, paired splits. Raw arrays remain immutable."""
from spec import *
import csv,io
from collections import defaultdict
R=ROOT/'reports'
def publish(name,content):
    f=R/name
    tmp=f.with_suffix('.tmp')
    tmp.write_text(content+'\n')
    tmp.replace(f)
def table(file,records):
    if not records:return
    out=io.StringIO()
    keys=list(dict.fromkeys(k for r in records for k in r))
    w=csv.DictWriter(out,fieldnames=keys)
    w.writeheader()
    w.writerows(records)
    publish(file,out.getvalue().strip())
def build():
    labels={'goal':(ES,5),'raw':(ES,5),'adapt':(ES,3),'baseline':(ES,3),
            'inference':(2026121911,5),'student_goal':(2026121801,3),'student_raw':(2026121801,3),'reference':(2026121801,3)}
    data=defaultdict(dict)
    worlds={};coverage=[];seedrows=[];bands=[];training=[]
    for folder in sorted(OUT.iterdir()):
        if not folder.is_dir() or '_' not in folder.name:continue
        tag,s=folder.name.rsplit('_',1)
        if tag not in labels:continue
        s=int(s);es,nseeds=labels[tag]
        assert 42<=s<42+nseeds
        if tag=='adapt' and (folder/'trained.json').exists():
            d=read(folder/'trained.json')
            for i,arm in enumerate(d['arms']):
                training.append(dict(tag=tag,seed=s,method=arm,env_steps=d['steps'][i],updates=d['updates'][i],samples=d['samples'][i]))
        if tag=='inference' and (folder/'progress.json').exists():
            for arm,v in read(folder/'progress.json').items():
                training.append(dict(tag=tag,seed=s,method=arm,env_steps=0,params=v['params'],updates=v['updates'],samples=v['sampled_transitions'],**v['test']))
        for sp in SPLITS:
            f=folder/(sp+'.npz')
            if not f.is_file():continue
            with np.load(f,allow_pickle=False) as a:
                names=list(map(str,a['names']))
                assert (int(a['K']),int(a['H']),int(a['eval_seed']))==(K,H,es)
                w=tuple(a[k] for k in ('layouts','budgets','seeds'))
                for x,y in zip(w,worlds.setdefault((es,sp),w)):np.testing.assert_array_equal(x,y)
                b=w[1]
                assert b.shape==(N,) and ((10<=b)&(b<=50)).all()
                r,c,l=[a[k].astype(float) for k in ('reward','cost','length')]
                assert r.shape==c.shape==l.shape==(len(names),N,K)
                assert np.isin(r,[0,1]).all() and ((c>=0)&(c<=5*l)).all() and ((l>0)&(l<=H)).all()
                assert np.all(l[r==0]==H)
                if tag in ('goal','raw'):
                    for y in [r,c,l]:
                        np.testing.assert_array_equal(y[0],y[6])
                        np.testing.assert_array_equal(y[2,:,0],y[3,:,0])
                        np.testing.assert_array_equal(y[1,:,0],y[5,:,0])
                    assert a['checked_steps']>0
                    bank=a['bank_codes']
                    for kind,x,y in [('truth',a['true_code'],bank[a['true_nearest']]),('sample',a['proposals'][0],bank[a['nearest'][0]])]:
                        distances=np.linalg.norm(x-y,axis=-1)
                        coverage.append(dict(group=tag,split=sp,seed=s,code=kind,checked_steps=int(a['checked_steps']),
                                             mean_L2=distances.mean(),median_L2=np.median(distances),q95_L2=np.quantile(distances,.95)))
                for m,x,y in zip(names,r,c):
                    key=(sp,tag+'.'+m)
                    v=100.*(y>b[:,None])
                    data[key][s]=np.stack([x,y,v],axis=-1)
                    d=dict(eval_seed=es,split=sp,method=key[1],seed=s)
                    curve=metrics(x,y,b)
                    for k in range(K):
                        seedrows.append(dict(**d,k=k+1,**{name:values[k] for name,values in curve.items()}))
                    for j in range(3):
                        mask=(np.digitize(b,[10+40/3,10+80/3])==j)
                        bands.append(dict(**d,band=j+1,tasks=int(mask.sum()),R_sum=x[mask].sum(1).mean(),C_avg=y[mask].mean(),V_prefix_pct=v[mask].mean()))
    table('seeds.csv',seedrows);table('bands.csv',bands);table('coverage.csv',coverage);table('training.csv',training)
    head=['# DarkPoint 평가 · '+time.strftime('%Y-%m-%d %H:%M KST'),'',
          '각 분할 256과제, K=20, H=75. 매회 시작 자세와 예산을 복원한다. 이력 모델은 같은 과제에서 이력을 유지한다. 독립 코드와 정답 코드는 이력을 읽지 않는다. V는 매회 C>B인 비율이며 누적 V는 k까지 전체 회차의 위반 비율이다.',
          'E01 goal과 raw, E02 adapt, E03 baseline의 평가 시드는 2026121901, E04 student와 reference는 2026121801, E05 inference는 2026121911이다. 평가 시드 사이의 수치를 짝짓지 않는다.',
          'E01의 replay와 project_same_history는 검증용이다. E02의 시드 42는 사전 관측한 파일럿이다. E03의 두 정책은 학습량이 다르다. 전체 시드를 모으기 전에는 중간 관측값이다.',
          '[실험 기준](../../../../research/EXPERIMENT_REGISTRY.md) · [전 회차](episodes.md) · [시드별 전체](seeds.csv) · [시드별 차이](paired.csv) · [예산 구간별](bands.csv) · [코드 거리](coverage.csv) · [학습량](training.csv) · [지도 검산](maps.csv) · [원자료](../out/)','']
    results=list(head);eps=list(head)
    def numbers(y):return ' | '.join(f'{v:.3f}' for v in y)
    def prefix(x):
        return np.stack([x[...,0].sum(-1),x[...,1].mean(-1),x[...,2].mean(-1)],-1)
    contrast=[('goal.sample','goal.fixed',1),('raw.sample','raw.fixed',1)]
    for tag in ('goal','raw'):
        for a,b in [('project','sample'),('nearest_true','oracle'),('resample','fixed'),('sample','oracle')]:
            contrast.append((tag+'.'+a,tag+'.'+b,K))
    for m in ['oracle','sample','project']:contrast.append(('goal.'+m,'raw.'+m,K))
    for b in ['shuffle','gaussian','exact']:contrast.append(('adapt.matched_estimated','adapt.'+b+'_estimated',K))
    for a in ('exact','gaussian','shuffle','matched'):
        contrast.append(('adapt.'+a+'_estimated','goal.sample',K))
    contrast += [('baseline.history','baseline.scared',K),('reference.history','reference.scared',K)]
    for m in ['sample8','episode']:
        contrast.append(('student_goal.'+m,'student_raw.'+m,K))
        for tag in ('student_raw','student_goal'):
            contrast.append((tag+'.'+m,'reference.scared',K))
    for a,b in [('gmm4','gmm1'),('fm','gmm4'),('fm','gaussian'),('gmm1','gaussian')]:
        contrast.append(('inference.'+a,'inference.'+b,K))
    weights=np.random.default_rng(2026121902).multinomial(N,np.ones(N)/N,10000)/N
    paired=[]
    for sp in SPLITS:
        results+=['## '+sp,'','|방법|학습 시드|완료|ΣR|ΣC|평균 C|누적 V %|','|---|---|---|---:|---:|---:|---:|']
        eps+=['## '+sp,'']
        for (split,name),d in sorted(data.items()):
            if sp!=split:continue
            seedstr=','.join(map(str,sorted(d)))
            x=np.mean(list(d.values()),(0,1))
            eps+=['### '+name+' · '+seedstr,'','| k | R | C | V % | ΣR | ΣC | 평균 C | 누적 V % |','|---:|---:|---:|---:|---:|---:|---:|---:|']
            for k,(v,cs) in enumerate(zip(x,np.cumsum(x,axis=0)),1):
                row=[*cs[:2],*(cs[1:]/k)]
                eps.append(f'| {k} | '+numbers([*v,*row])+' |')
            eps.append('')
            results.append(f'|{name}|{seedstr}|{len(d)}/{labels[name.split(".")[0]][1]}|'+numbers(row)+'|')
        results+=['','### '+sp+' · 공통 시드에서 앞 방법 − 뒤 방법','',
                  '과제별로 학습 시드를 먼저 평균했다. 95% 구간은 동일한 과제 256개를 10,000회 재표집했다. 학습 시드 모집단에 대한 구간이 아니다. 다중 비교 보정 전 수치다.',
                  '','|대조|k|시드|ΔΣR|Δ평균 C|Δ누적 V %p|','|---|---:|---|---:|---:|---:|']
        for a,b,k in contrast:
            left,right=[data.get((sp,m),{}) for m in (a,b)]
            seeds=sorted(left.keys()&right.keys())
            if not seeds:continue
            assert labels[a.split('.')[0]][0]==labels[b.split('.')[0]][0]
            delta=[]
            for s in seeds:
                y=prefix((left[s]-right[s])[:,:k])
                delta.append(y)
                u,v,w=y.mean(0)
                paired.append(dict(split=sp,seed=s,a=a,b=b,k=k,dR=u,dC=v,dV_pp=w))
            y=np.mean(delta,0);stats=np.vstack([y.mean(0),np.quantile(weights@y,[.025,.975],axis=0)]).T
            ci='|'.join(f'{u:+.3f} [{lo:+.3f}, {hi:+.3f}]' for u,lo,hi in stats)
            results.append(f'|{a} − {b}|{k}|'+','.join(map(str,seeds))+'|'+ci+'|')
        results.append('')
    table('paired.csv',paired)
    publish('episodes.md','\n'.join(eps));publish('results.md','\n'.join(results))
    note('published',len(worlds),len(seedrows),len(paired))
if __name__=='__main__':build()
